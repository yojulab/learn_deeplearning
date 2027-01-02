# %% [markdown]
# # Ch05-L1-03: 중간 레이어 Feature Map 추출 및 채널 그리드 시각화
#
# CNN의 초기 계층은 에지·색상 등 저수준 특징을, 깊은 계층은 패턴 조합 등 고수준 특징을
# 포착합니다. Forward Hook(`register_forward_hook`)으로 중간 Feature Map을 추출하고
# 채널별 그리드로 시각화합니다.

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


def generate_shape_dataset(
    n_samples: int = 80,
    image_size: int = 32,
    seed: int = 42,
) -> tuple[torch.Tensor, torch.Tensor]:
    """원(0)과 대각선 스크래치(1) 2클래스 합성 RGB 이미지를 생성합니다."""
    rng = np.random.default_rng(seed)
    images = np.zeros((n_samples, 3, image_size, image_size), dtype=np.float32)
    labels = np.zeros((n_samples,), dtype=np.int64)
    yy, xx = np.mgrid[0:image_size, 0:image_size].astype(np.float32)

    for i in range(n_samples):
        cls = i % 2
        canvas = np.full((3, image_size, image_size), 0.2, dtype=np.float32)
        if cls == 0:
            mask = (yy - 16.0) ** 2 + (xx - 16.0) ** 2 <= 42.0
            canvas[:, mask] = np.array([[0.2], [0.8], [0.9]], dtype=np.float32)
        else:
            mask = np.abs((yy - 16.0) - 0.8 * (xx - 16.0)) < 1.5
            canvas[:, mask] = np.array([[0.95], [0.3], [0.2]], dtype=np.float32)
        canvas += rng.normal(0.0, 0.04, size=canvas.shape).astype(np.float32)
        images[i] = np.clip(canvas, 0.0, 1.0)
        labels[i] = cls

    return torch.from_numpy(images), torch.from_numpy(labels)


class TinyFeatureCNN(nn.Module):
    """중간 Feature Map 관찰용 3단계 경량 CNN."""

    def __init__(self, num_classes: int = 2) -> None:
        super().__init__()
        self.conv1 = nn.Sequential(
            nn.Conv2d(3, 8, kernel_size=3, padding=1),
            nn.ReLU(),
        )
        self.pool1 = nn.MaxPool2d(2)
        self.conv2 = nn.Sequential(
            nn.Conv2d(8, 16, kernel_size=3, padding=1),
            nn.ReLU(),
        )
        self.pool2 = nn.MaxPool2d(2)
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(16, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """순전파를 수행합니다."""
        # x: (B, 3, 32, 32)
        f1 = self.pool1(self.conv1(x))  # f1: (B, 8, 16, 16)
        f2 = self.pool2(self.conv2(f1))  # f2: (B, 16, 8, 8)
        logits = self.head(f2)  # logits: (B, num_classes)
        return logits


def extract_and_plot_feature_maps(
    model: TinyFeatureCNN,
    sample: torch.Tensor,
    out_dir: Path,
) -> Path:
    """Forward Hook으로 conv1/conv2 Feature Map을 추출하고 채널 그리드를 저장합니다."""
    activations: dict[str, torch.Tensor] = {}

    def _make_hook(name: str):
        def _hook(_module: nn.Module, _inp: tuple[torch.Tensor, ...], out: torch.Tensor) -> None:
            activations[name] = out.detach().cpu()

        return _hook

    # Forward Hook을 등록해 모델을 수정하지 않고도 순전파 중간 출력을 가로챔
    h1 = model.conv1.register_forward_hook(_make_hook("conv1"))
    h2 = model.conv2.register_forward_hook(_make_hook("conv2"))

    model.eval()
    with torch.no_grad():
        _ = model(sample)  # sample: (1, 3, 32, 32)

    # 메모리 누수 방지를 위해 사용이 끝난 Hook은 반드시 remove()로 해제
    h1.remove()
    h2.remove()

    f1 = activations["conv1"][0]  # f1: (8, 32, 32)
    f2 = activations["conv2"][0]  # f2: (16, 16, 16)
    print(f"추출 완료 -> conv1: {tuple(f1.shape)}, conv2: {tuple(f2.shape)}")

    fig, axes = plt.subplots(3, 8, figsize=(13.5, 5.2))
    axes[0, 0].imshow(sample[0].permute(1, 2, 0).numpy())
    axes[0, 0].set_title("Input")
    for c in range(8):
        axes[0, c].axis("off")
        axes[1, c].imshow(f1[c].numpy(), cmap="magma")
        axes[1, c].set_title(f"c1_ch{c}", fontsize=8)
        axes[1, c].axis("off")
        axes[2, c].imshow(f2[c].numpy(), cmap="viridis")
        axes[2, c].set_title(f"c2_ch{c}", fontsize=8)
        axes[2, c].axis("off")

    fig.suptitle("Intermediate Feature Map Grid (conv1 & conv2 first 8 channels)")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "ch05_l1_feature_maps.png"
    fig.tight_layout()
    fig.savefig(out_path, dpi=110, bbox_inches="tight")
    plt.close(fig)
    return out_path


# %%
def parse_args() -> argparse.Namespace:
    """Colab/노트북 호환 인자 파싱."""
    parser = argparse.ArgumentParser(description="Ch05-L1-03 Feature Map 추출 및 시각화")
    parser.add_argument("--epochs", type=int, default=5, help="특징 학습 에폭 수")
    parser.add_argument("--dry-run", action="store_true", help="1에폭 스모크 테스트 실행")
    args, _ = parser.parse_known_args()
    return args


def main() -> None:
    """경량 CNN 학습 후 중간 Feature Map 그리드를 생성합니다."""
    args = parse_args()
    torch.manual_seed(42)
    images, labels = generate_shape_dataset(n_samples=64 if args.dry_run else 120)
    model = TinyFeatureCNN(num_classes=2)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-2)
    criterion = nn.CrossEntropyLoss()

    epochs = 1 if args.dry_run else max(1, args.epochs)
    for epoch in range(1, epochs + 1):
        model.train()
        optimizer.zero_grad()
        logits = model(images)  # images: (N, 3, 32, 32)
        loss = criterion(logits, labels)
        loss.backward()
        optimizer.step()
        if epoch == 1 or epoch == epochs:
            acc = float((logits.argmax(dim=1) == labels).float().mean().item())
            print(f"[TinyFeatureCNN] epoch={epoch}/{epochs}, loss={loss.item():.4f}, acc={acc:.3f}")

    out_path = extract_and_plot_feature_maps(model, images[1:2], Path("outputs"))
    print(f"Feature Map 시각화 저장 완료: {out_path}")


if __name__ == "__main__":
    main()
