# %% [markdown]
# # Ch06-L1-02: 혼동행렬(Confusion Matrix)과 클래스별 Precision·Recall·F1
#
# 정상(`normal`) 비율이 압도적인 제조 불균형 데이터에서는 전체 정확도(Accuracy)만으로
# 불량 미검출(False Negative) 위험을 포착하기 어렵습니다. 혼동행렬과 클래스별
# Precision·Recall·F1-score를 산출해 결함 유형별 취약점을 정량 진단합니다.

# %%
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

# 헤드리스(GUI 없는) 환경에서도 그래프를 PNG로 저장하기 위해 Agg 백엔드 사용
matplotlib.use("Agg", force=False)
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support

CLASS_NAMES = ["normal", "scratch", "dent", "stain"]


def generate_imbalanced_defects(
    counts: tuple[int, int, int, int] = (90, 25, 20, 25),
    image_size: int = 32,
    seed: int = 42,
) -> tuple[torch.Tensor, torch.Tensor]:
    """정상 샘플 비중이 높은 불균형 4클래스 외관 결함 데이터를 생성합니다."""
    rng = np.random.default_rng(seed)
    total = sum(counts)
    images = np.zeros((total, 3, image_size, image_size), dtype=np.float32)
    labels = np.zeros((total,), dtype=np.int64)
    yy, xx = np.mgrid[0:image_size, 0:image_size].astype(np.float32)

    cursor = 0
    for cls, count in enumerate(counts):
        for _ in range(count):
            grad = 0.50 + 0.08 * (xx / max(image_size - 1, 1))
            img = np.stack([grad, grad * 1.02, grad * 1.05], axis=0)  # img: (3, H, W)
            if cls == 1:
                offset = float(rng.uniform(-4.5, 4.5))
                line = np.abs((yy - 16.0) - 0.9 * (xx - 16.0) - offset) < 1.3
                scratch_color = np.array([[0.95], [0.22], [0.20]], dtype=np.float32)
                img[:, line & (xx >= 5) & (xx <= 26)] = scratch_color
            elif cls == 2:
                cy, cx = float(rng.uniform(9, 23)), float(rng.uniform(9, 23))
                mask = (yy - cy) ** 2 + (xx - cx) ** 2 <= 18.0
                img[:, mask] = np.array([[0.12], [0.14], [0.18]], dtype=np.float32)
            elif cls == 3:
                cy, cx = float(rng.uniform(9, 23)), float(rng.uniform(9, 23))
                mask = ((yy - cy) / 5.0) ** 2 + ((xx - cx) / 7.0) ** 2 <= 1.0
                img[:, mask] = np.array([[0.85], [0.72], [0.18]], dtype=np.float32)

            img += rng.normal(0.0, 0.04, size=img.shape).astype(np.float32)
            images[cursor] = np.clip(img, 0.0, 1.0)
            labels[cursor] = cls
            cursor += 1

    perm = rng.permutation(total)
    return torch.from_numpy(images[perm]), torch.from_numpy(labels[perm])


class CompactDefectNet(nn.Module):
    """혼동행렬 실습용 2단 CNN 분류기."""

    def __init__(self, num_classes: int = 4) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(32, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """순전파를 수행합니다."""
        # x: (B, 3, 32, 32)
        return self.net(x)  # logits: (B, 4)


def plot_cm_and_prf(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    out_dir: Path,
) -> Path:
    """혼동행렬 히트맵과 클래스별 Precision/Recall/F1 막대 그래프를 저장합니다."""
    labels_idx = list(range(len(CLASS_NAMES)))
    cm = confusion_matrix(y_true, y_pred, labels=labels_idx)
    prec, rec, f1, sup = precision_recall_fscore_support(
        y_true,
        y_pred,
        labels=labels_idx,
        zero_division=0,
    )

    print("=== 클래스별 분류 성능 리포트 ===")
    for idx, name in enumerate(CLASS_NAMES):
        print(
            f"{name:8s} | P={prec[idx]:.3f} R={rec[idx]:.3f} "
            f"F1={f1[idx]:.3f} (support={sup[idx]})"
        )
    print(f"Macro-F1={float(np.mean(f1)):.3f}")

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4))
    ax_cm, ax_bar = axes
    im = ax_cm.imshow(cm, cmap="Blues")
    fig.colorbar(im, ax=ax_cm, fraction=0.046, pad=0.04)
    ax_cm.set_xticks(labels_idx, labels=CLASS_NAMES, rotation=25, ha="right")
    ax_cm.set_yticks(labels_idx, labels=CLASS_NAMES)
    ax_cm.set_xlabel("Predicted")
    ax_cm.set_ylabel("Actual")
    ax_cm.set_title("Confusion Matrix")
    thresh = cm.max() * 0.5 if cm.size else 0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            color = "white" if cm[i, j] > thresh else "black"
            ax_cm.text(j, i, str(cm[i, j]), ha="center", va="center", color=color)

    x_pos = np.arange(len(CLASS_NAMES))
    width = 0.25
    ax_bar.bar(x_pos - width, prec, width, label="Precision")
    ax_bar.bar(x_pos, rec, width, label="Recall")
    ax_bar.bar(x_pos + width, f1, width, label="F1-Score")
    ax_bar.set_xticks(x_pos, labels=CLASS_NAMES)
    ax_bar.set_ylim(0.0, 1.1)
    ax_bar.set_title("Per-Class Precision / Recall / F1")
    ax_bar.grid(axis="y", alpha=0.3)
    ax_bar.legend()

    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "ch06_l1_cm_f1.png"
    fig.tight_layout()
    fig.savefig(out_path, dpi=110, bbox_inches="tight")
    plt.close(fig)
    return out_path


# %%
def parse_args() -> argparse.Namespace:
    """Colab/노트북 호환 인자 파싱."""
    parser = argparse.ArgumentParser(description="Ch06-L1-02 혼동행렬 및 Precision/Recall/F1")
    parser.add_argument("--epochs", type=int, default=5, help="학습 에폭 수")
    parser.add_argument("--dry-run", action="store_true", help="1에폭 스모크 실행")
    args, _ = parser.parse_known_args()
    return args


def main() -> None:
    """불균형 결함 데이터셋에서 모델 학습 후 혼동행렬과 F1을 분석합니다."""
    args = parse_args()
    torch.manual_seed(42)

    counts = (32, 12, 10, 12) if args.dry_run else (96, 28, 24, 28)
    images, labels = generate_imbalanced_defects(counts=counts, image_size=32, seed=42)
    split = int(0.75 * len(images))
    x_tr, y_tr = images[:split], labels[:split]  # x_tr: (N_tr, 3, 32, 32)
    x_va, y_va = images[split:], labels[split:]  # x_va: (N_va, 3, 32, 32)

    model = CompactDefectNet(num_classes=len(CLASS_NAMES))
    optimizer = torch.optim.Adam(model.parameters(), lr=3e-3)
    criterion = nn.CrossEntropyLoss()

    epochs = 1 if args.dry_run else max(1, args.epochs)
    for epoch in range(1, epochs + 1):
        model.train()
        optimizer.zero_grad()
        loss = criterion(model(x_tr), y_tr)
        loss.backward()
        optimizer.step()
        if epoch == 1 or epoch == epochs:
            print(f"[CompactDefectNet] epoch={epoch}/{epochs}, train_loss={loss.item():.4f}")

    model.eval()
    with torch.no_grad():
        preds = model(x_va).argmax(dim=1).numpy()

    out_path = plot_cm_and_prf(y_va.numpy(), preds, Path("outputs"))
    print(f"혼동행렬·지표 저장 완료: {out_path}")


if __name__ == "__main__":
    main()
