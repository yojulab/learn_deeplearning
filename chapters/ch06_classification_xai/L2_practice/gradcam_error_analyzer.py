"""Ch06-L2-01: Hook(register_full_backward_hook) 기반 Grad-CAM 및 오분류 Top-N 에러 분석기."""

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
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from shared.config import CHECKPOINT_DIR, DEFAULT_SEED, OUTPUT_DIR, ensure_output_dirs, get_device
from shared.metrics import compute_classification_metrics
from shared.utils import (
    get_logger,
    make_surface_defect_dataset,
    plot_confusion_matrix,
    save_and_maybe_show,
    set_seed,
)


class DefectXAINet(nn.Module):
    """마지막 합성곱 특징 맵(target_conv)을 노출하는 외관 결함 분류 CNN."""

    def __init__(self, num_classes: int = 4) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=False),
            nn.MaxPool2d(2),
            nn.Conv2d(16, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=False),
            nn.MaxPool2d(2),
        )
        # Grad-CAM 타겟 계층: (B, 64, 8, 8) 공간 해상도 유지
        self.target_conv = nn.Conv2d(32, 64, kernel_size=3, padding=1, bias=False)
        self.target_bn = nn.BatchNorm2d(64)
        self.target_relu = nn.ReLU(inplace=False)
        self.gap = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(64, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """순전파를 수행합니다."""
        # x: (B, 3, 32, 32)
        h = self.stem(x)  # h: (B, 32, 8, 8)
        fmap = self.target_relu(self.target_bn(self.target_conv(h)))  # fmap: (B, 64, 8, 8)
        pooled = self.gap(fmap).flatten(1)  # pooled: (B, 64)
        logits = self.fc(pooled)  # logits: (B, num_classes)
        return logits


class GradCAM:
    """register_forward_hook + register_full_backward_hook 기반 Grad-CAM 추출기."""

    def __init__(self, model: nn.Module, target_layer: nn.Module) -> None:
        self.model = model
        self.activations: torch.Tensor | None = None
        self.gradients: torch.Tensor | None = None
        self._fwd_handle = target_layer.register_forward_hook(self._forward_hook)
        self._bwd_handle = target_layer.register_full_backward_hook(self._backward_hook)

    def _forward_hook(
        self,
        _module: nn.Module,
        _inp: tuple[torch.Tensor, ...],
        output: torch.Tensor,
    ) -> None:
        self.activations = output.detach()  # activations: (B, C, H, W)

    def _backward_hook(
        self,
        _module: nn.Module,
        _grad_input: tuple[torch.Tensor | None, ...],
        grad_output: tuple[torch.Tensor | None, ...],
    ) -> None:
        if grad_output[0] is not None:
            self.gradients = grad_output[0].detach()  # gradients: (B, C, H, W)

    def generate(
        self, image: torch.Tensor, class_idx: int | None = None
    ) -> tuple[np.ndarray, int, float]:
        """단일 이미지 (1, 3, H, W)에 대한 Grad-CAM 히트맵과 예측 정보를 반환합니다."""
        self.model.eval()
        self.model.zero_grad(set_to_none=True)

        with torch.enable_grad():
            logits = self.model(image)  # logits: (1, num_classes)
            probs = F.softmax(logits, dim=1)  # probs: (1, num_classes)
            pred_cls = int(probs.argmax(dim=1).item())
            target_cls = pred_cls if class_idx is None else int(class_idx)
            conf = float(probs[0, pred_cls].item())
            score = logits[0, target_cls]
            score.backward()

        if self.activations is None or self.gradients is None:
            raise RuntimeError("Grad-CAM Hook이 활성화 맵 또는 기울기를 포착하지 못했습니다.")

    # weights: (1, C, 1, 1) — 채널별 공간 평균 기울기를 중요도 가중치로 사용
        weights = self.gradients.mean(dim=(2, 3), keepdim=True)
        cam = (weights * self.activations).sum(dim=1, keepdim=True)  # cam: (1, 1, h, w)
        cam = F.relu(cam)  # 예측을 지지하는 양(+)의 기여 영역만 유지
        # 저해상도 CAM(8x8)을 입력 이미지 해상도(32x32)로 이중선형 보간
        cam = F.interpolate(
            cam,
            size=image.shape[2:],
            mode="bilinear",
            align_corners=False,
        )
        cam_np = cam[0, 0].cpu().numpy()
        cam_min, cam_max = float(cam_np.min()), float(cam_np.max())
        if cam_max - cam_min > 1e-8:
            cam_np = (cam_np - cam_min) / (cam_max - cam_min)
        else:
            cam_np = np.zeros_like(cam_np)
        return cam_np, pred_cls, conf

    def close(self) -> None:
        """등록한 Forward/Backward Hook을 해제해 메모리 누수를 방지합니다."""
        self._fwd_handle.remove()
        self._bwd_handle.remove()


def select_top_error_samples(
    model: nn.Module,
    val_images: torch.Tensor,
    val_labels: torch.Tensor,
    device: torch.device,
    top_n: int,
) -> tuple[list[dict[str, object]], list[int], list[int]]:
    """오분류(확신도 높은 오답 우선) 및 부족 시 최저 마진 샘플 Top-N을 선별합니다."""
    model.eval()
    with torch.no_grad():
        logits = model(val_images.to(device))  # logits: (N_val, C)
        probs = F.softmax(logits, dim=1).cpu()  # probs: (N_val, C)

    preds = probs.argmax(dim=1)
    y_true = val_labels.tolist()
    y_pred = preds.tolist()

    errors: list[dict[str, object]] = []
    correct_low_conf: list[dict[str, object]] = []
    for idx in range(len(val_images)):
        t_cls = int(y_true[idx])
        p_cls = int(y_pred[idx])
        conf = float(probs[idx, p_cls].item())
        record = {
            "val_index": idx,
            "true_cls": t_cls,
            "pred_cls": p_cls,
            "confidence": round(conf, 4),
            "is_error": t_cls != p_cls,
        }
        if t_cls != p_cls:
            errors.append(record)
        else:
            correct_low_conf.append(record)

    # 고신뢰 오분류(High-Confidence Error)를 최우선으로 정렬
    errors.sort(key=lambda r: float(r["confidence"]), reverse=True)
    correct_low_conf.sort(key=lambda r: float(r["confidence"]))
    selected = (errors + correct_low_conf)[: min(top_n, len(val_images))]
    return selected, y_true, y_pred


def save_gradcam_error_grid(
    gradcam: GradCAM,
    val_images: torch.Tensor,
    selected: list[dict[str, object]],
    class_names: list[str],
    device: torch.device,
) -> Path:
    """선별된 Top-N 샘플의 원본 이미지와 Grad-CAM 오버레이 그리드를 저장합니다."""
    n_items = max(1, len(selected))
    cols = min(4, n_items)
    rows = (n_items + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols * 2, figsize=(3.1 * cols * 2, 3.1 * rows), squeeze=False)

    for ax in axes.ravel():
        ax.axis("off")

    for i, item in enumerate(selected):
        r = i // cols
        c = (i % cols) * 2
        idx = int(item["val_index"])
        img_tensor = val_images[idx : idx + 1].to(device)  # img_tensor: (1, 3, 32, 32)
        cam_np, _, _ = gradcam.generate(img_tensor, class_idx=int(item["pred_cls"]))
        rgb = val_images[idx].permute(1, 2, 0).numpy()

        t_name = class_names[int(item["true_cls"])]
        p_name = class_names[int(item["pred_cls"])]
        tag = "ERR" if item["is_error"] else "LOW-CONF"

        ax_orig = axes[r, c]
        ax_orig.imshow(rgb)
        ax_orig.set_title(f"#{idx} [{tag}]\nT:{t_name} / P:{p_name}", fontsize=8)

        ax_cam = axes[r, c + 1]
        ax_cam.imshow(rgb)
        ax_cam.imshow(cam_np, cmap="jet", alpha=0.45)
        ax_cam.set_title(f"Grad-CAM (conf={item['confidence']:.2f})", fontsize=8)

    fig.suptitle("Ch06 Top-N Misclassified / Low-Confidence Grad-CAM Analysis")
    fig.tight_layout()
    return save_and_maybe_show(fig, "ch06_l2_gradcam_errors.png")


def parse_args() -> argparse.Namespace:
    """CLI 인자를 파싱합니다."""
    parser = argparse.ArgumentParser(description="Ch06-L2 Grad-CAM 기반 오분류 분석기")
    parser.add_argument("--epochs", type=int, default=6, help="분류기 학습 에폭 수")
    parser.add_argument("--top-n", type=int, default=4, help="시각화할 Top-N 샘플 수")
    parser.add_argument("--dry-run", action="store_true", help="1에폭 스모크 테스트 실행")
    return parser.parse_args()


def main() -> None:
    """외관 결함 분류기 학습 후 Hook 기반 Grad-CAM 오분류 그리드와 리포트를 저장합니다."""
    args = parse_args()
    logger = get_logger("ch06.gradcam_xai")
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
    split = int(0.75 * len(images))
    train_loader = DataLoader(
        TensorDataset(images[:split], labels[:split]), batch_size=24, shuffle=True
    )
    val_images, val_labels = images[split:], labels[split:]

    model = DefectXAINet(num_classes=len(class_names)).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=2e-3)
    criterion = nn.CrossEntropyLoss()

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)  # xb: (B, 3, 32, 32)
            optimizer.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            optimizer.step()
            total_loss += float(loss.item()) * xb.size(0)
        logger.info("Epoch %d/%d | train_loss=%.4f", epoch, epochs, total_loss / max(split, 1))

    selected, y_true, y_pred = select_top_error_samples(
        model,
        val_images,
        val_labels,
        device=device,
        top_n=args.top_n,
    )
    metrics = compute_classification_metrics(
        y_true,
        y_pred,
        num_classes=len(class_names),
        class_names=class_names,
    )
    cm_path = plot_confusion_matrix(
        metrics["confusion_matrix"],
        class_names=class_names,
        out_name="ch06_l2_cm.png",
        title="Ch06 DefectXAINet Confusion Matrix",
    )

    gradcam = GradCAM(model, model.target_relu)
    try:
        grid_path = save_gradcam_error_grid(gradcam, val_images, selected, class_names, device)
    finally:
        gradcam.close()

    ckpt_path = CHECKPOINT_DIR / "ch06_defect_cnn.pt"
    torch.save({"model_state_dict": model.state_dict(), "class_names": class_names}, ckpt_path)

    n_errors = sum(1 for item in selected if item["is_error"])
    report = {
        "device": device.type,
        "epochs": epochs,
        "dry_run": args.dry_run,
        "metrics": metrics,
        "selected_top_n": selected,
        "actual_errors_in_selection": n_errors,
        "artifacts": {
            "gradcam_grid": str(grid_path),
            "confusion_matrix": str(cm_path),
            "checkpoint": str(ckpt_path),
        },
    }
    report_path = OUTPUT_DIR / "ch06_l2_error_report.json"
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    logger.info("Grad-CAM 분석 완료: macro_f1=%.4f, 그리드=%s", metrics["macro_f1"], grid_path)


if __name__ == "__main__":
    main()
