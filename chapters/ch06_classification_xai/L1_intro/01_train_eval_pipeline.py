# %% [markdown]
# # Ch06-L1-01: 제조 외관 결함 분류 CNN 기본 학습·검증 파이프라인
#
# 실제 산업 현장의 금속 표면 외관 검사(`normal`, `scratch`, `dent`, `stain`)를 모사한
# 합성 RGB 이미지 데이터셋을 생성하고, `model.train()`과 `model.eval()` 모드를
# 명확히 분리한 기본 학습·검증 파이프라인을 구현합니다.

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
from torch.utils.data import DataLoader, TensorDataset

CLASS_NAMES = ["normal", "scratch", "dent", "stain"]


def generate_defect_dataset(
    n_samples: int = 200,
    image_size: int = 32,
    seed: int = 42,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Colab 독립 실행용 4클래스 제조 외관 결함 RGB 합성 데이터를 생성합니다."""
    rng = np.random.default_rng(seed)
    images = np.zeros((n_samples, 3, image_size, image_size), dtype=np.float32)
    labels = np.zeros((n_samples,), dtype=np.int64)
    yy, xx = np.mgrid[0:image_size, 0:image_size].astype(np.float32)

    for i in range(n_samples):
        cls = int(i % len(CLASS_NAMES))
        grad = 0.50 + 0.08 * (xx / max(image_size - 1, 1))
        img = np.stack([grad, grad * 1.02, grad * 1.05], axis=0)  # img: (3, H, W)

        if cls == 1:  # scratch
            offset = float(rng.uniform(-4.5, 4.5))
            line = np.abs((yy - image_size * 0.5) - 0.9 * (xx - image_size * 0.5) - offset) < 1.3
            span = (xx >= 5) & (xx <= image_size - 6)
            img[:, line & span] = np.array([[0.95], [0.22], [0.20]], dtype=np.float32)
        elif cls == 2:  # dent
            cy = float(rng.uniform(9, image_size - 9))
            cx = float(rng.uniform(9, image_size - 9))
            rad = float(rng.uniform(3.5, 5.5))
            mask = (yy - cy) ** 2 + (xx - cx) ** 2 <= rad * rad
            img[:, mask] = np.array([[0.12], [0.14], [0.18]], dtype=np.float32)
        elif cls == 3:  # stain
            cy = float(rng.uniform(9, image_size - 9))
            cx = float(rng.uniform(9, image_size - 9))
            mask = ((yy - cy) / 5.5) ** 2 + ((xx - cx) / 7.5) ** 2 <= 1.0
            img[:, mask] = np.array([[0.85], [0.72], [0.18]], dtype=np.float32)

        img += rng.normal(0.0, 0.035, size=img.shape).astype(np.float32)
        images[i] = np.clip(img, 0.0, 1.0)
        labels[i] = cls

    perm = rng.permutation(n_samples)
    return torch.from_numpy(images[perm]), torch.from_numpy(labels[perm])


class SurfaceDefectCNN(nn.Module):
    """4클래스 외관 결함 분류용 경량 CNN."""

    def __init__(self, num_classes: int = 4) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(16, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(32, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """순전파를 수행합니다."""
        # x: (B, 3, 32, 32)
        feat = self.features(x)  # feat: (B, 32, 1, 1)
        logits = self.classifier(feat)  # logits: (B, 4)
        return logits


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> tuple[float, float]:
    """단일 학습 에폭을 실행하고 평균 손실과 정확도를 반환합니다."""
    model.train()
    total_loss, correct, total = 0.0, 0, 0
    for xb, yb in loader:
        xb, yb = xb.to(device), yb.to(device)  # xb: (B, 3, 32, 32), yb: (B,)
        optimizer.zero_grad()
        logits = model(xb)  # logits: (B, 4)
        loss = criterion(logits, yb)
        loss.backward()
        optimizer.step()

        total_loss += float(loss.item()) * xb.size(0)
        correct += int((logits.argmax(dim=1) == yb).sum().item())
        total += int(xb.size(0))
    return total_loss / max(total, 1), correct / max(total, 1)


def evaluate(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> tuple[float, float]:
    """검증 세트에서 그래디언트 없이 손실과 정확도를 평가합니다."""
    model.eval()
    total_loss, correct, total = 0.0, 0, 0
    with torch.no_grad():
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)  # xb: (B, 3, 32, 32)
            logits = model(xb)  # logits: (B, 4)
            loss = criterion(logits, yb)
            total_loss += float(loss.item()) * xb.size(0)
            correct += int((logits.argmax(dim=1) == yb).sum().item())
            total += int(xb.size(0))
    return total_loss / max(total, 1), correct / max(total, 1)


def save_pipeline_summary(
    train_losses: list[float],
    val_losses: list[float],
    val_accs: list[float],
    sample_imgs: torch.Tensor,
    sample_preds: list[int],
    sample_labels: list[int],
    out_dir: Path,
) -> Path:
    """학습 곡선과 검증 샘플 4장 예측 결과를 한 그림으로 저장합니다."""
    fig = plt.figure(figsize=(11.5, 4.2))
    ax1 = fig.add_subplot(1, 2, 1)
    epochs = list(range(1, len(train_losses) + 1))
    ax1.plot(epochs, train_losses, marker="o", label="Train Loss")
    ax1.plot(epochs, val_losses, marker="s", label="Val Loss")
    ax1.plot(epochs, val_accs, marker="^", linestyle="--", label="Val Acc")
    ax1.set_title("Defect CNN Training & Validation")
    ax1.set_xlabel("Epoch")
    ax1.grid(alpha=0.3)
    ax1.legend()

    for idx in range(min(4, len(sample_imgs))):
        ax = fig.add_subplot(2, 4, 3 + idx + (2 if idx >= 2 else 0))
        ax.imshow(sample_imgs[idx].permute(1, 2, 0).numpy())
        p_name = CLASS_NAMES[sample_preds[idx]]
        t_name = CLASS_NAMES[sample_labels[idx]]
        ax.set_title(f"P:{p_name}\nT:{t_name}", fontsize=8)
        ax.axis("off")

    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "ch06_l1_train_eval.png"
    fig.tight_layout()
    fig.savefig(out_path, dpi=110, bbox_inches="tight")
    plt.close(fig)
    return out_path


# %%
def parse_args() -> argparse.Namespace:
    """Colab/노트북 호환 인자 파싱."""
    parser = argparse.ArgumentParser(description="Ch06-L1-01 외관 결함 분류 파이프라인")
    parser.add_argument("--epochs", type=int, default=6, help="학습 에폭 수")
    parser.add_argument("--dry-run", action="store_true", help="1에폭 스모크 실행")
    args, _ = parser.parse_known_args()
    return args


def main() -> None:
    """제조 외관 결함 CNN 학습 및 검증을 수행합니다."""
    args = parse_args()
    torch.manual_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    n_samples = 64 if args.dry_run else 200
    epochs = 1 if args.dry_run else max(1, args.epochs)
    images, labels = generate_defect_dataset(n_samples=n_samples, image_size=32, seed=42)
    split = int(0.8 * len(images))
    train_loader = DataLoader(
        TensorDataset(images[:split], labels[:split]), batch_size=24, shuffle=True
    )
    val_ds = TensorDataset(images[split:], labels[split:])
    val_loader = DataLoader(val_ds, batch_size=24, shuffle=False)

    model = SurfaceDefectCNN(num_classes=len(CLASS_NAMES)).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=2e-3)

    tr_losses, va_losses, va_accs = [], [], []
    for epoch in range(1, epochs + 1):
        tr_loss, tr_acc = train_one_epoch(model, train_loader, criterion, optimizer, device)
        va_loss, va_acc = evaluate(model, val_loader, criterion, device)
        tr_losses.append(tr_loss)
        va_losses.append(va_loss)
        va_accs.append(va_acc)
        print(
            f"Epoch {epoch}/{epochs} | train_loss={tr_loss:.4f} acc={tr_acc:.3f} | "
            f"val_loss={va_loss:.4f} acc={va_acc:.3f}"
        )

    model.eval()
    with torch.no_grad():
        val_x = images[split : split + 4].to(device)  # val_x: (4, 3, 32, 32)
        val_preds = model(val_x).argmax(dim=1).cpu().tolist()

    out_path = save_pipeline_summary(
        tr_losses,
        va_losses,
        va_accs,
        images[split : split + 4],
        val_preds,
        labels[split : split + 4].tolist(),
        Path("outputs"),
    )
    print(f"파이프라인 요약 저장 완료: {out_path}")


if __name__ == "__main__":
    main()
