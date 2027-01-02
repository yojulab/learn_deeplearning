# %% [markdown]
# # Ch04 L1-03: `nn.Module` 기반 MNIST 분류 MLP 최소 학습 루프
#
# PyTorch `nn.Module`로 2층 MLP 분류기를 정의하고, 오프라인 합성 MNIST(또는 `--download` 시 실제 MNIST)로
# 표준 학습/검증 루프(`zero_grad -> forward -> loss -> backward -> step`)를 완주합니다.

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


def _resolve_output_dir() -> Path:
    """실행 환경에 맞는 산출물 저장 경로를 반환합니다."""
    if "__file__" in globals():
        out_dir = Path(__file__).resolve().parents[3] / "data" / "outputs"
    else:
        out_dir = Path("outputs")
    out_dir.mkdir(parents=True, exist_ok=True)
    return out_dir


def _digit_bitmap_7x5(digit: int) -> np.ndarray:
    """0~9 숫자에 대응하는 7x5 바이너리 비트맵을 반환합니다."""
    patterns = {
        0: ["01110", "10001", "10011", "10101", "11001", "10001", "01110"],
        1: ["00100", "01100", "00100", "00100", "00100", "00100", "01110"],
        2: ["01110", "10001", "00001", "00110", "01000", "10000", "11111"],
        3: ["11110", "00001", "00001", "01110", "00001", "00001", "11110"],
        4: ["00010", "00110", "01010", "10010", "11111", "00010", "00010"],
        5: ["11111", "10000", "11110", "00001", "00001", "10001", "01110"],
        6: ["00110", "01000", "10000", "11110", "10001", "10001", "01110"],
        7: ["11111", "00001", "00010", "00100", "01000", "01000", "01000"],
        8: ["01110", "10001", "10001", "01110", "10001", "10001", "01110"],
        9: ["01110", "10001", "10001", "01111", "00001", "00010", "01100"],
    }
    rows = [[1.0 if ch == "1" else 0.0 for ch in row] for row in patterns[digit]]
    return np.asarray(rows, dtype=np.float32)


def make_offline_mnist(
    n_samples: int = 500,
    image_size: int = 28,
    seed: int = 42,
) -> tuple[torch.Tensor, torch.Tensor]:
    """네트워크 없이 실행 가능한 10클래스 합성 MNIST 텐서 ``(N, 1, 28, 28)``를 생성합니다."""
    rng = np.random.default_rng(seed)
    images = np.zeros((n_samples, 1, image_size, image_size), dtype=np.float32)  # (N, 1, 28, 28)
    labels = np.zeros((n_samples,), dtype=np.int64)  # (N,)
    scale = max(1, (image_size - 8) // 7)

    for i in range(n_samples):
        cls = int(i % 10)
        glyph = np.kron(_digit_bitmap_7x5(cls), np.ones((scale, scale), dtype=np.float32))
        gh, gw = glyph.shape
        y0 = int(np.clip((image_size - gh) // 2 + rng.integers(-2, 3), 0, image_size - gh))
        x0 = int(np.clip((image_size - gw) // 2 + rng.integers(-2, 3), 0, image_size - gw))
        canvas = np.zeros((image_size, image_size), dtype=np.float32)
        canvas[y0 : y0 + gh, x0 : x0 + gw] = glyph
        canvas += rng.normal(0.0, 0.08, size=(image_size, image_size)).astype(np.float32)
        images[i, 0] = np.clip(canvas, 0.0, 1.0)
        labels[i] = cls

    perm = rng.permutation(n_samples)
    return torch.from_numpy(images[perm]), torch.from_numpy(labels[perm])


def load_dataloaders(batch_size: int, download: bool) -> tuple[DataLoader, DataLoader]:
    """학습/검증용 DataLoader를 구성합니다 (기본 오프라인 합성, --download 시 torchvision)."""
    if download:
        from torchvision import datasets, transforms

        tfm = transforms.ToTensor()
        data_dir = _resolve_output_dir().parent / "mnist_raw"
        train_ds = datasets.MNIST(root=str(data_dir), train=True, download=True, transform=tfm)
        val_ds = datasets.MNIST(root=str(data_dir), train=False, download=True, transform=tfm)
    else:
        images, labels = make_offline_mnist(n_samples=500, image_size=28, seed=42)
        split = 400
        train_ds = TensorDataset(images[:split], labels[:split])
        val_ds = TensorDataset(images[split:], labels[split:])

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)
    return train_loader, val_loader


# %%
class MNISTMLP(nn.Module):
    """28x28 흑백 손글씨 숫자 분류를 위한 경량 MLP 모델."""

    def __init__(self, hidden_dim: int = 128, num_classes: int = 10, dropout: float = 0.2) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Flatten(),
            nn.Linear(28 * 28, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """순전파: x ``(B, 1, 28, 28)`` -> logits ``(B, 10)``."""
        return self.net(x)


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> tuple[float, float]:
    """단일 학습 에폭을 수행하고 평균 손실과 정확도를 반환합니다."""
    model.train()  # Dropout 등 학습 전용 동작을 활성화
    total_loss = 0.0
    correct = 0
    total = 0

    for x, y in loader:
        x = x.to(device)  # (B, 1, 28, 28)
        y = y.to(device)  # (B,)
        optimizer.zero_grad()          # 1) 이전 배치 기울기 초기화
        logits = model(x)              # 2) 순전파: (B, 10)
        loss = criterion(logits, y)    # 3) CrossEntropy 손실 계산
        loss.backward()                # 4) 역전파로 기울기 계산
        optimizer.step()               # 5) 가중치 업데이트

        batch_n = int(y.size(0))
        total_loss += float(loss.item()) * batch_n
        correct += int((logits.argmax(dim=1) == y).sum().item())
        total += batch_n

    return total_loss / max(total, 1), correct / max(total, 1)


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> tuple[float, float]:
    """검증 데이터셋에 대해 손실과 정확도를 평가합니다."""
    model.eval()  # 평가 시 Dropout 비활성화 (torch.no_grad로 기울기 추적도 중단)
    total_loss = 0.0
    correct = 0
    total = 0

    for x, y in loader:
        x = x.to(device)  # (B, 1, 28, 28)
        y = y.to(device)  # (B,)
        logits = model(x)  # (B, 10)
        loss = criterion(logits, y)

        batch_n = int(y.size(0))
        total_loss += float(loss.item()) * batch_n
        correct += int((logits.argmax(dim=1) == y).sum().item())
        total += batch_n

    return total_loss / max(total, 1), correct / max(total, 1)


def plot_curves(
    train_losses: list[float],
    val_losses: list[float],
    train_accs: list[float],
    val_accs: list[float],
    out_path: Path,
) -> None:
    """학습/검증 손실 및 정확도 곡선을 저장합니다."""
    epochs = list(range(1, len(train_losses) + 1))
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.0))

    axes[0].plot(epochs, train_losses, marker="o", label="Train Loss")
    axes[0].plot(epochs, val_losses, marker="s", label="Val Loss")
    axes[0].set_title("MNIST MLP Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("CrossEntropyLoss")
    axes[0].grid(alpha=0.3)
    axes[0].legend()

    axes[1].plot(epochs, train_accs, marker="o", label="Train Acc")
    axes[1].plot(epochs, val_accs, marker="s", label="Val Acc")
    axes[1].set_title("MNIST MLP Accuracy")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy")
    axes[1].set_ylim(0.0, 1.05)
    axes[1].grid(alpha=0.3)
    axes[1].legend()

    fig.tight_layout()
    fig.savefig(out_path, dpi=110, bbox_inches="tight")
    plt.close(fig)


# %%
def parse_args() -> argparse.Namespace:
    """CLI 인자를 파싱합니다."""
    parser = argparse.ArgumentParser(description="PyTorch nn.Module 기반 MNIST MLP 최소 학습 루프")
    parser.add_argument("--epochs", type=int, default=5, help="학습 에폭 수")
    parser.add_argument("--batch-size", type=int, default=32, help="미니배치 크기")
    parser.add_argument("--lr", type=float, default=1e-3, help="학습률")
    parser.add_argument("--download", action="store_true", help="실제 torchvision MNIST 다운로드 사용")
    parser.add_argument("--dry-run", action="store_true", help="빠른 스모크 검증 실행")
    args, _ = parser.parse_known_args()
    return args


def main() -> None:
    """MNIST MLP 학습·검증 루프를 실행합니다."""
    args = parse_args()
    torch.manual_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_loader, val_loader = load_dataloaders(args.batch_size, download=args.download)
    model = MNISTMLP(hidden_dim=128, num_classes=10, dropout=0.2).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    epochs = 2 if args.dry_run else max(1, args.epochs)
    tr_losses, va_losses, tr_accs, va_accs = [], [], [], []

    for epoch in range(1, epochs + 1):
        tr_loss, tr_acc = train_one_epoch(model, train_loader, criterion, optimizer, device)
        va_loss, va_acc = evaluate(model, val_loader, criterion, device)
        tr_losses.append(tr_loss)
        va_losses.append(va_loss)
        tr_accs.append(tr_acc)
        va_accs.append(va_acc)
        msg = (
            f"[Epoch {epoch}/{epochs}] "
            f"train_loss={tr_loss:.4f}, train_acc={tr_acc:.4f} | "
            f"val_loss={va_loss:.4f}, val_acc={va_acc:.4f}"
        )
        print(msg)

    out_path = _resolve_output_dir() / "ch04_l1_mnist_mlp_curve.png"
    plot_curves(tr_losses, va_losses, tr_accs, va_accs, out_path)
    print(f"[저장 완료] {out_path}")


if __name__ == "__main__":
    main()
