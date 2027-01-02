"""Ch06-L3-01: 로컬 파일 기반 MLflow(MLFLOW_DIR.as_uri()) 연동 CNN 실험 추적 파이프라인."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

# 스크립트 직접 실행 시에도 저장소 루트의 shared 패키지를 임포트하도록 sys.path 등록
_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import matplotlib

matplotlib.use("Agg", force=False)
import matplotlib.pyplot as plt
import mlflow
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from shared.config import (
    CHECKPOINT_DIR,
    DEFAULT_SEED,
    MLFLOW_DIR,
    OUTPUT_DIR,
    ensure_output_dirs,
    get_device,
)
from shared.metrics import compute_classification_metrics
from shared.utils import (
    get_logger,
    make_surface_defect_dataset,
    plot_confusion_matrix,
    plot_training_curves,
    save_and_maybe_show,
    set_seed,
    timer,
)


class TrackedDefectCNN(nn.Module):
    """MLflow 실험 추적 및 Grad-CAM 로깅용 외관 결함 분류기."""

    def __init__(self, num_classes: int = 4, base_channels: int = 16) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(3, base_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(base_channels),
            nn.ReLU(inplace=False),
            nn.MaxPool2d(2),
            nn.Conv2d(base_channels, base_channels * 2, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(base_channels * 2),
            nn.ReLU(inplace=False),
            nn.MaxPool2d(2),
        )
        self.last_conv = nn.Conv2d(
            base_channels * 2,
            base_channels * 4,
            kernel_size=3,
            padding=1,
            bias=False,
        )
        self.last_bn = nn.BatchNorm2d(base_channels * 4)
        self.last_relu = nn.ReLU(inplace=False)
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(base_channels * 4, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """순전파를 수행합니다."""
        # x: (B, 3, 32, 32)
        h = self.stem(x)  # h: (B, 2C, 8, 8)
        fmap = self.last_relu(self.last_bn(self.last_conv(h)))  # fmap: (B, 4C, 8, 8)
        return self.head(fmap)  # logits: (B, num_classes)


def create_gradcam_sample_panel(
    model: TrackedDefectCNN,
    val_images: torch.Tensor,
    val_labels: torch.Tensor,
    class_names: list[str],
    device: torch.device,
) -> Path:
    """검증 샘플 4장의 Grad-CAM 히트맵 패널을 생성해 아티팩트용 PNG로 저장합니다."""
    captured: dict[str, torch.Tensor] = {}

    def _fwd(_m: nn.Module, _i: tuple[torch.Tensor, ...], out: torch.Tensor) -> None:
        captured["act"] = out.detach()

    def _bwd(
        _m: nn.Module,
        _gi: tuple[torch.Tensor | None, ...],
        go: tuple[torch.Tensor | None, ...],
    ) -> None:
        if go[0] is not None:
            captured["grad"] = go[0].detach()

    h_f = model.last_relu.register_forward_hook(_fwd)
    h_b = model.last_relu.register_full_backward_hook(_bwd)
    fig, axes = plt.subplots(2, 4, figsize=(11.0, 5.2))
    model.eval()
    try:
        for col in range(min(4, len(val_images))):
            model.zero_grad(set_to_none=True)
            img = val_images[col : col + 1].to(device)  # img: (1, 3, 32, 32)
            with torch.enable_grad():
                logits = model(img)  # logits: (1, 4)
                pred_cls = int(logits.argmax(dim=1).item())
                logits[0, pred_cls].backward()

            weights = captured["grad"].mean(dim=(2, 3), keepdim=True)
            cam = F.relu((weights * captured["act"]).sum(dim=1, keepdim=True))
            cam = F.interpolate(cam, size=(32, 32), mode="bilinear", align_corners=False)
            cam = cam[0, 0].cpu().numpy()
            cam = (cam - cam.min()) / max(float(cam.max() - cam.min()), 1e-8)

            rgb = val_images[col].permute(1, 2, 0).numpy()
            t_name = class_names[int(val_labels[col].item())]
            p_name = class_names[pred_cls]
            axes[0, col].imshow(rgb)
            axes[0, col].set_title(f"True: {t_name}", fontsize=9)
            axes[0, col].axis("off")
            axes[1, col].imshow(rgb)
            axes[1, col].imshow(cam, cmap="jet", alpha=0.45)
            axes[1, col].set_title(f"Pred: {p_name}", fontsize=9)
            axes[1, col].axis("off")
    finally:
        h_f.remove()
        h_b.remove()

    fig.suptitle("MLflow Artifact: Validation Grad-CAM Samples")
    fig.tight_layout()
    return save_and_maybe_show(fig, "ch06_l3_gradcam_panel.png")


def run_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None = None,
) -> tuple[float, float, list[int], list[int]]:
    """단일 학습 또는 검증 에폭을 실행합니다."""
    is_train = optimizer is not None
    model.train(mode=is_train)
    total_loss, total_count = 0.0, 0
    y_true: list[int] = []
    y_pred: list[int] = []

    ctx = torch.enable_grad() if is_train else torch.no_grad()
    with ctx:
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)  # xb: (B, 3, 32, 32)
            if is_train and optimizer is not None:
                optimizer.zero_grad()
            logits = model(xb)  # logits: (B, 4)
            loss = criterion(logits, yb)
            if is_train and optimizer is not None:
                loss.backward()
                optimizer.step()
            bs = int(xb.size(0))
            total_loss += float(loss.item()) * bs
            total_count += bs
            y_true.extend(yb.cpu().tolist())
            y_pred.extend(logits.argmax(dim=1).cpu().tolist())

    acc = sum(int(t == p) for t, p in zip(y_true, y_pred)) / max(len(y_true), 1)
    return total_loss / max(total_count, 1), acc, y_true, y_pred


def parse_args() -> argparse.Namespace:
    """CLI 인자를 파싱합니다."""
    parser = argparse.ArgumentParser(description="Ch06-L3 로컬 MLflow CNN 실험 추적")
    parser.add_argument("--epochs", type=int, default=5, help="학습 에폭 수")
    parser.add_argument("--lr", type=float, default=2e-3, help="학습률")
    parser.add_argument("--base-channels", type=int, default=16, help="초기 Conv 채널 수")
    parser.add_argument(
        "--experiment-name", type=str, default="ch06_defect_cnn_xai", help="MLflow 실험 이름"
    )
    parser.add_argument("--run-name", type=str, default="", help="MLflow Run 이름")
    parser.add_argument("--dry-run", action="store_true", help="1에폭 스모크 실행")
    return parser.parse_args()


def main() -> None:
    """로컬 파일 기반 MLflow 트래킹과 XAI 아티팩트 로깅을 실행합니다."""
    args = parse_args()
    logger = get_logger("ch06.mlflow_exp")
    set_seed(DEFAULT_SEED)
    ensure_output_dirs()
    device = get_device()

    n_samples = 64 if args.dry_run else 240
    epochs = 1 if args.dry_run else max(1, args.epochs)
    images, labels, class_names = make_surface_defect_dataset(
        n_samples=n_samples,
        image_size=32,
        seed=DEFAULT_SEED,
    )
    split = int(0.8 * len(images))
    train_loader = DataLoader(
        TensorDataset(images[:split], labels[:split]), batch_size=24, shuffle=True
    )
    val_loader = DataLoader(
        TensorDataset(images[split:], labels[split:]), batch_size=24, shuffle=False
    )

    model = TrackedDefectCNN(
        num_classes=len(class_names), base_channels=args.base_channels
    ).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    # 외부 MLflow 서버 없이도 로컬 SQLite 백엔드와 아티팩트 폴더로 실험을 추적
    tracking_uri = f"sqlite:///{(MLFLOW_DIR / 'mlflow.db').as_posix()}"
    mlflow.set_tracking_uri(tracking_uri)
    if mlflow.get_experiment_by_name(args.experiment_name) is None:
        mlflow.create_experiment(
            args.experiment_name,
            artifact_location=(MLFLOW_DIR / "artifacts").as_uri(),
        )
    mlflow.set_experiment(args.experiment_name)
    run_name = args.run_name or f"cnn_ch{args.base_channels}_ep{epochs}"

    train_losses, val_losses, train_accs, val_accs = [], [], [], []
    last_true: list[int] = []
    last_pred: list[int] = []

    with mlflow.start_run(run_name=run_name) as run:
        mlflow.log_params(
            {
                "epochs": epochs,
                "lr": args.lr,
                "base_channels": args.base_channels,
                "n_samples": n_samples,
                "device": device.type,
                "seed": DEFAULT_SEED,
                "dry_run": args.dry_run,
            }
        )
        with timer("mlflow_cnn_train") as t_stats:
            for epoch in range(1, epochs + 1):
                tr_loss, tr_acc, _, _ = run_epoch(model, train_loader, criterion, device, optimizer)
                va_loss, va_acc, y_true, y_pred = run_epoch(
                    model, val_loader, criterion, device, None
                )
                train_losses.append(tr_loss)
                val_losses.append(va_loss)
                train_accs.append(tr_acc)
                val_accs.append(va_acc)
                last_true, last_pred = y_true, y_pred

                mlflow.log_metrics(
                    {
                        "train_loss": tr_loss,
                        "val_loss": va_loss,
                        "train_acc": tr_acc,
                        "val_acc": va_acc,
                    },
                    step=epoch,
                )

        metrics = compute_classification_metrics(
            last_true,
            last_pred,
            num_classes=len(class_names),
            class_names=class_names,
        )
        mlflow.log_metrics(
            {
                "final_accuracy": metrics["accuracy"],
                "final_macro_precision": metrics["macro_precision"],
                "final_macro_recall": metrics["macro_recall"],
                "final_macro_f1": metrics["macro_f1"],
                "elapsed_ms": t_stats["elapsed_ms"],
            }
        )

        curves_path = plot_training_curves(
            train_losses,
            val_losses,
            train_accs,
            val_accs,
            out_name="ch06_l3_curves.png",
            title="Ch06 MLflow Tracked CNN Curves",
        )
        cm_path = plot_confusion_matrix(
            metrics["confusion_matrix"],
            class_names=class_names,
            out_name="ch06_l3_cm.png",
            title="Ch06 MLflow Tracked Confusion Matrix",
        )
        gradcam_path = create_gradcam_sample_panel(
            model,
            images[split:],
            labels[split:],
            class_names,
            device,
        )
        ckpt_path = CHECKPOINT_DIR / "ch06_mlflow_cnn.pt"
        torch.save({"model_state_dict": model.state_dict(), "metrics": metrics}, ckpt_path)

        mlflow.log_artifact(str(curves_path), artifact_path="plots")
        mlflow.log_artifact(str(cm_path), artifact_path="plots")
        mlflow.log_artifact(str(gradcam_path), artifact_path="xai")
        mlflow.log_artifact(str(ckpt_path), artifact_path="checkpoints")

        summary = {
            "tracking_uri": tracking_uri,
            "experiment_name": args.experiment_name,
            "run_id": run.info.run_id,
            "run_name": run_name,
            "metrics": metrics,
            "artifacts": {
                "curves": str(curves_path),
                "confusion_matrix": str(cm_path),
                "gradcam_panel": str(gradcam_path),
                "checkpoint": str(ckpt_path),
            },
        }
        summary_path = OUTPUT_DIR / "ch06_l3_mlflow_summary.json"
        summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
        mlflow.log_artifact(str(summary_path), artifact_path="reports")
        logger.info(
            "MLflow Run 완료: run_id=%s, macro_f1=%.4f, uri=%s",
            run.info.run_id,
            metrics["macro_f1"],
            tracking_uri,
        )


if __name__ == "__main__":
    main()
