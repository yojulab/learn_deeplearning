"""Ch05-L2-01: Conv-BN-ReLU-Pool 모듈화 블록 기반 커스텀 CNN 분류기 학습·평가 파이프라인."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

# 스크립트 직접 실행 시에도 저장소 루트의 shared 패키지를 임포트하도록 sys.path 등록
_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from shared.config import CHECKPOINT_DIR, DEFAULT_SEED, OUTPUT_DIR, ensure_output_dirs, get_device
from shared.metrics import compute_classification_metrics
from shared.utils import (
    get_logger,
    make_surface_defect_dataset,
    plot_confusion_matrix,
    plot_training_curves,
    set_seed,
    timer,
)


class ConvBNReLU(nn.Module):
    """Conv2d -> BatchNorm2d -> ReLU 표준 특징 추출 모듈."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 3,
        stride: int = 1,
        padding: int = 1,
    ) -> None:
        super().__init__()
        self.block = nn.Sequential(
            # 뒤에 BatchNorm2d(이동/스케일 파라미터 포함)가 이어지므로 Conv2d bias=False로 중복 제거
            nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size=kernel_size,
                stride=stride,
                padding=padding,
                bias=False,
            ),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """순전파를 수행합니다."""
        # x: (B, C_in, H, W)
        return self.block(x)  # out: (B, C_out, H_out, W_out)


class CustomDefectCNN(nn.Module):
    """3단계 Conv-BN-ReLU-MaxPool 블록과 GAP 헤드로 구성된 외관 결함 분류기."""

    def __init__(self, in_channels: int = 3, num_classes: int = 4, base_width: int = 16) -> None:
        super().__init__()
        self.stage1 = nn.Sequential(
            ConvBNReLU(in_channels, base_width),
            nn.MaxPool2d(kernel_size=2, stride=2),
        )
        self.stage2 = nn.Sequential(
            ConvBNReLU(base_width, base_width * 2),
            nn.MaxPool2d(kernel_size=2, stride=2),
        )
        self.stage3 = nn.Sequential(
            ConvBNReLU(base_width * 2, base_width * 4),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(p=0.15),
            nn.Linear(base_width * 4, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """입력 이미지 배치를 로짓으로 변환합니다."""
        # x: (B, 3, 32, 32)
        h1 = self.stage1(x)  # h1: (B, 16, 16, 16)
        h2 = self.stage2(h1)  # h2: (B, 32, 8, 8)
        h3 = self.stage3(h2)  # h3: (B, 64, 1, 1)
        logits = self.classifier(h3)  # logits: (B, num_classes)
        return logits


def run_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None = None,
) -> tuple[float, float, list[int], list[int]]:
    """단일 에폭 학습 또는 검증을 수행합니다."""
    is_train = optimizer is not None
    model.train(mode=is_train)

    total_loss = 0.0
    total_count = 0
    y_true: list[int] = []
    y_pred: list[int] = []

    context = torch.enable_grad() if is_train else torch.no_grad()
    with context:
        for xb, yb in loader:
            xb = xb.to(device)  # xb: (B, 3, 32, 32)
            yb = yb.to(device)  # yb: (B,)
            if is_train and optimizer is not None:
                optimizer.zero_grad()
            logits = model(xb)  # logits: (B, C)
            loss = criterion(logits, yb)
            if is_train and optimizer is not None:
                loss.backward()
                optimizer.step()

            batch_size = int(xb.size(0))
            total_loss += float(loss.item()) * batch_size
            total_count += batch_size
            preds = logits.argmax(dim=1)
            y_true.extend(yb.cpu().tolist())
            y_pred.extend(preds.cpu().tolist())

    avg_loss = total_loss / max(total_count, 1)
    acc = sum(int(t == p) for t, p in zip(y_true, y_pred)) / max(len(y_true), 1)
    return avg_loss, acc, y_true, y_pred


def parse_args() -> argparse.Namespace:
    """CLI 인자를 파싱합니다."""
    parser = argparse.ArgumentParser(description="Ch05-L2 커스텀 CNN 분류기 학습·평가")
    parser.add_argument("--epochs", type=int, default=8, help="학습 에폭 수")
    parser.add_argument("--batch-size", type=int, default=32, help="미니배치 크기")
    parser.add_argument("--lr", type=float, default=1e-3, help="Adam 학습률")
    parser.add_argument("--n-samples", type=int, default=240, help="합성 데이터셋 샘플 수")
    parser.add_argument("--dry-run", action="store_true", help="1에폭 스모크 실행")
    return parser.parse_args()


def main() -> None:
    """커스텀 CNN 학습, 평가, 시각화 및 체크포인트 저장을 실행합니다."""
    args = parse_args()
    logger = get_logger("ch05.custom_cnn")
    set_seed(DEFAULT_SEED)
    ensure_output_dirs()
    device = get_device()

    n_samples = 64 if args.dry_run else args.n_samples
    epochs = 1 if args.dry_run else max(1, args.epochs)
    images, labels, class_names = make_surface_defect_dataset(
        n_samples=n_samples,
        image_size=32,
        seed=DEFAULT_SEED,
    )
    split = int(0.8 * len(images))
    train_ds = TensorDataset(images[:split], labels[:split])
    val_ds = TensorDataset(images[split:], labels[split:])
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False)

    model = CustomDefectCNN(in_channels=3, num_classes=len(class_names), base_width=16).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    train_losses: list[float] = []
    val_losses: list[float] = []
    train_accs: list[float] = []
    val_accs: list[float] = []
    last_true: list[int] = []
    last_pred: list[int] = []

    with timer("custom_cnn_train") as t_stats:
        for epoch in range(1, epochs + 1):
            tr_loss, tr_acc, _, _ = run_epoch(model, train_loader, criterion, device, optimizer)
            va_loss, va_acc, y_true, y_pred = run_epoch(model, val_loader, criterion, device, None)
            train_losses.append(tr_loss)
            val_losses.append(va_loss)
            train_accs.append(tr_acc)
            val_accs.append(va_acc)
            last_true, last_pred = y_true, y_pred
            logger.info(
                "Epoch %d/%d | train_loss=%.4f acc=%.3f | val_loss=%.4f acc=%.3f",
                epoch,
                epochs,
                tr_loss,
                tr_acc,
                va_loss,
                va_acc,
            )

    metrics = compute_classification_metrics(
        last_true,
        last_pred,
        num_classes=len(class_names),
        class_names=class_names,
    )
    curves_path = plot_training_curves(
        train_losses,
        val_losses,
        train_accs,
        val_accs,
        out_name="ch05_l2_cnn_curves.png",
        title="Ch05 CustomDefectCNN Learning Curves",
    )
    cm_path = plot_confusion_matrix(
        metrics["confusion_matrix"],
        class_names=class_names,
        out_name="ch05_l2_cnn_cm.png",
        title="Ch05 CustomDefectCNN Confusion Matrix",
    )

    ckpt_path = CHECKPOINT_DIR / "ch05_custom_cnn.pt"
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "class_names": class_names,
            "metrics": metrics,
        },
        ckpt_path,
    )

    report = {
        "device": device.type,
        "epochs": epochs,
        "dry_run": args.dry_run,
        "elapsed_ms": t_stats["elapsed_ms"],
        "param_count": sum(p.numel() for p in model.parameters()),
        "metrics": metrics,
        "artifacts": {
            "curves": str(curves_path),
            "confusion_matrix": str(cm_path),
            "checkpoint": str(ckpt_path),
        },
    }
    report_path = OUTPUT_DIR / "ch05_l2_cnn_metrics.json"
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    logger.info("평가 완료: macro_f1=%.4f, 리포트=%s", metrics["macro_f1"], report_path)


if __name__ == "__main__":
    main()
