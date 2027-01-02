# %% [markdown]
# # Ch04 L1-02: 커스텀 `Dataset` 및 `DataLoader` 미니배치 순회 실습
#
# 외부 데이터셋 다운로드 없이도 독립 실행(Colab-standalone) 가능하도록 경량 합성 숫자 이미지를 생성하고,
# `torch.utils.data.Dataset`과 `DataLoader`로 배치(Batch)를 구성·순회하는 표준 패턴을 익힙니다.

# %%
from __future__ import annotations

import argparse
from collections import Counter
from collections.abc import Callable
from pathlib import Path

import matplotlib

# 헤드리스(GUI 없는) 환경에서도 그래프를 PNG로 저장하기 위해 Agg 백엔드 사용
matplotlib.use("Agg", force=False)
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset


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


def make_offline_digits(
    n_samples: int = 200,
    image_size: int = 28,
    seed: int = 42,
) -> tuple[torch.Tensor, torch.Tensor]:
    """오프라인 실습용 합성 손글씨 숫자 텐서 ``(N, 1, 28, 28)``과 레이블 ``(N,)``을 생성합니다."""
    rng = np.random.default_rng(seed)
    images = np.zeros((n_samples, 1, image_size, image_size), dtype=np.float32)  # (N, 1, H, W)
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


# %%
class SyntheticDigitDataset(Dataset[tuple[torch.Tensor, torch.Tensor]]):
    """이미지/레이블 텐서를 감싸고 선택적 전처리(transform)를 적용하는 커스텀 Dataset."""

    def __init__(
        self,
        images: torch.Tensor,
        labels: torch.Tensor,
        transform: Callable[[torch.Tensor], torch.Tensor] | None = None,
    ) -> None:
        if len(images) != len(labels):
            raise ValueError("images와 labels의 샘플 수가 일치해야 합니다.")
        self.images = images  # (N, 1, 28, 28)
        self.labels = labels  # (N,)
        self.transform = transform

    def __len__(self) -> int:
        """전체 데이터셋 샘플 수를 반환합니다."""
        return int(self.images.size(0))

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        """단일 샘플 (image: (1, 28, 28), label: ())을 반환합니다."""
        img = self.images[idx].clone()  # (1, 28, 28)
        if self.transform is not None:
            img = self.transform(img)
        return img, self.labels[idx]


def standardize_digit(img: torch.Tensor) -> torch.Tensor:
    """평균 0.1307, 표준편차 0.3081 기준으로 단일 이미지 텐서 ``(1, 28, 28)``를 정규화합니다."""
    return (img - 0.1307) / 0.3081


def save_sample_grid(dataset: SyntheticDigitDataset, out_path: Path) -> None:
    """클래스별 대표 샘플 10개를 2x5 그리드로 시각화해 저장합니다."""
    fig, axes = plt.subplots(2, 5, figsize=(8.5, 3.8))
    seen: dict[int, torch.Tensor] = {}
    for idx in range(len(dataset)):
        img, lbl = dataset[idx]
        cls = int(lbl.item())
        if cls not in seen:
            seen[cls] = img.squeeze(0)  # (28, 28)
        if len(seen) == 10:
            break

    for digit in range(10):
        ax = axes[digit // 5, digit % 5]
        ax.imshow(seen[digit].numpy(), cmap="gray")
        ax.set_title(f"Label: {digit}")
        ax.axis("off")

    fig.suptitle("Custom Dataset Sample Grid (0-9)")
    fig.tight_layout()
    fig.savefig(out_path, dpi=110, bbox_inches="tight")
    plt.close(fig)


# %%
def parse_args() -> argparse.Namespace:
    """CLI 인자를 파싱합니다."""
    parser = argparse.ArgumentParser(description="커스텀 Dataset 및 DataLoader 순회 실습")
    parser.add_argument("--epochs", type=int, default=3, help="DataLoader 순회 에폭 수")
    parser.add_argument("--batch-size", type=int, default=32, help="미니배치 크기")
    parser.add_argument("--dry-run", action="store_true", help="빠른 스모크 검증 실행")
    args, _ = parser.parse_known_args()
    return args


def main() -> None:
    """커스텀 Dataset 생성과 DataLoader 미니배치 순회를 검증합니다."""
    args = parse_args()
    torch.manual_seed(42)

    images, labels = make_offline_digits(n_samples=200, image_size=28, seed=42)
    split = 160
    train_ds = SyntheticDigitDataset(images[:split], labels[:split], transform=standardize_digit)
    val_ds = SyntheticDigitDataset(images[split:], labels[split:], transform=standardize_digit)

    # 학습용 DataLoader는 매 에폭 순서를 섞고(shuffle=True), 검증용은 재현성을 위해 고정(False)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, drop_last=False)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False)

    epochs = 1 if args.dry_run else max(1, args.epochs)
    for epoch in range(1, epochs + 1):
        label_counts: Counter[int] = Counter()
        batch_shapes: list[tuple[int, ...]] = []
        for step, (bx, by) in enumerate(train_loader):
            # bx: (B, 1, 28, 28), by: (B,)
            assert bx.ndim == 4 and bx.shape[1:] == (1, 28, 28)
            assert by.ndim == 1 and by.shape[0] == bx.shape[0]
            batch_shapes.append(tuple(bx.shape))
            label_counts.update(by.tolist())
            if args.dry_run and step >= 1:
                break
        print(
            f"[Epoch {epoch}/{epochs}] batches={len(batch_shapes)}, "
            f"first_shape={batch_shapes[0]}, last_shape={batch_shapes[-1]}"
        )

    val_x, val_y = next(iter(val_loader))
    n_unique = len(set(val_y.tolist()))
    print(f"[Val Batch] x={tuple(val_x.shape)}, y={tuple(val_y.shape)}, unique_labels={n_unique}")

    raw_ds = SyntheticDigitDataset(images[:split], labels[:split])
    out_path = _resolve_output_dir() / "ch04_l1_sample_digits.png"
    save_sample_grid(raw_ds, out_path)
    print(f"[저장 완료] {out_path}")


if __name__ == "__main__":
    main()
