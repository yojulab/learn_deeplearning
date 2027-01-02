# %% [markdown]
# # Ch05-L1-01: Conv2d 연산과 출력 공간 크기 공식
#
# `nn.Conv2d`의 커널 크기(`kernel_size`), 스트라이드(`stride`), 패딩(`padding`),
# 팽창(`dilation`)에 따라 Feature Map의 공간 해상도 `(H_out, W_out)`가 어떻게 변하는지
# 수식과 실제 텐서 연산으로 확인하고, 에지 검출 필터 및 1-레이어 학습을 실습합니다.

# %%
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

# 헤드리스(GUI 없는) 환경에서도 그래프를 PNG로 저장하기 위해 Agg 백엔드 사용
matplotlib.use("Agg", force=False)
import matplotlib.pyplot as plt
import torch
import torch.nn as nn


def compute_conv2d_output_size(
    in_size: int,
    kernel_size: int,
    stride: int = 1,
    padding: int = 0,
    dilation: int = 1,
) -> int:
    """Conv2d 출력 공간 크기(H_out 또는 W_out)를 수식으로 계산합니다."""
    # dilation은 커널 원소 사이 간격(팽창률)이며 유효 커널 크기를 dilation*(k-1)+1로 넓힘
    return (in_size + 2 * padding - dilation * (kernel_size - 1) - 1) // stride + 1


def make_synthetic_pattern(image_size: int = 32) -> torch.Tensor:
    """수직·수평·대각선 경계가 포함된 1채널 합성 패턴 이미지를 생성합니다."""
    img = torch.zeros((1, 1, image_size, image_size), dtype=torch.float32)  # img: (1, 1, H, W)
    img[:, :, 6:26, 6:14] = 1.0
    for idx in range(16, 28):
        img[:, :, idx, idx] = 1.0
    img[:, :, 10:12, 18:28] = 0.8
    return img


def run_conv_shape_experiments(in_size: int = 32) -> list[dict[str, int]]:
    """다양한 Conv2d 하이퍼파라미터 조합의 이론 출력 크기와 실제 텐서 Shape를 비교합니다."""
    x = torch.randn(2, 3, in_size, in_size)  # x: (B, C_in, H, W)
    configs = [
        {"kernel_size": 3, "stride": 1, "padding": 0, "dilation": 1},
        {"kernel_size": 3, "stride": 1, "padding": 1, "dilation": 1},
        {"kernel_size": 3, "stride": 2, "padding": 1, "dilation": 1},
        {"kernel_size": 5, "stride": 2, "padding": 2, "dilation": 1},
        {"kernel_size": 3, "stride": 1, "padding": 2, "dilation": 2},
    ]
    results: list[dict[str, int]] = []
    for cfg in configs:
        conv = nn.Conv2d(in_channels=3, out_channels=16, bias=False, **cfg)
        y = conv(x)  # y: (B, 16, H_out, W_out)
        expected_hw = compute_conv2d_output_size(in_size, **cfg)
        assert y.shape[2] == expected_hw and y.shape[3] == expected_hw
        results.append({**cfg, "in_hw": in_size, "out_hw": int(y.shape[2])})
    return results


def visualize_edge_filters(epochs: int, dry_run: bool, out_dir: Path) -> Path:
    """고정 Sobel 커널 응답과 학습된 3x3 커널의 에지 복원 결과를 시각화합니다."""
    x = make_synthetic_pattern(image_size=32)  # x: (1, 1, 32, 32)
    sobel_x = torch.tensor(
        [[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]],
        dtype=torch.float32,
    ).view(1, 1, 3, 3)  # sobel_x: (1, 1, 3, 3)
    sobel_y = sobel_x.transpose(2, 3).contiguous()  # sobel_y: (1, 1, 3, 3)

    fixed_conv = nn.Conv2d(1, 2, kernel_size=3, padding=1, bias=False)
    with torch.no_grad():
        fixed_conv.weight.copy_(torch.cat([sobel_x, sobel_y], dim=0))
        target_edges = fixed_conv(x)  # target_edges: (1, 2, 32, 32)

    # 단일 3x3 커널이 수직 에지 응답을 모방하도록 경량 학습
    learner = nn.Conv2d(1, 1, kernel_size=3, padding=1, bias=False)
    optimizer = torch.optim.SGD(learner.parameters(), lr=0.05)
    criterion = nn.MSELoss()
    steps = 1 if dry_run else max(1, epochs)
    for epoch in range(1, steps + 1):
        optimizer.zero_grad()
        pred = learner(x)  # pred: (1, 1, 32, 32)
        loss = criterion(pred, target_edges[:, 0:1])
        loss.backward()
        optimizer.step()
        if epoch == 1 or epoch == steps:
            print(f"[Conv2d Fit] epoch={epoch}/{steps}, mse={loss.item():.5f}")

    with torch.no_grad():
        learned_map = learner(x)  # learned_map: (1, 1, 32, 32)

    fig, axes = plt.subplots(1, 4, figsize=(12.0, 3.2))
    panels = [
        ("Input (32x32)", x[0, 0].numpy(), "gray"),
        ("Sobel-X (Vertical)", target_edges[0, 0].numpy(), "coolwarm"),
        ("Sobel-Y (Horizontal)", target_edges[0, 1].numpy(), "coolwarm"),
        ("Learned 3x3 Kernel", learned_map[0, 0].numpy(), "coolwarm"),
    ]
    for ax, (title, arr, cmap) in zip(axes, panels):
        ax.imshow(arr, cmap=cmap)
        ax.set_title(title)
        ax.axis("off")

    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "ch05_l1_conv2d_operation.png"
    fig.tight_layout()
    fig.savefig(out_path, dpi=110, bbox_inches="tight")
    plt.close(fig)
    return out_path


# %%
def parse_args() -> argparse.Namespace:
    """Colab/노트북 환경에서도 안전하게 동작하도록 parse_known_args를 사용합니다."""
    parser = argparse.ArgumentParser(description="Ch05-L1-01 Conv2d 출력 크기 및 필터 실습")
    parser.add_argument("--epochs", type=int, default=5, help="경량 필터 학습 스텝 수")
    parser.add_argument("--dry-run", action="store_true", help="1스텝 스모크 테스트 실행")
    args, _ = parser.parse_known_args()
    return args


def main() -> None:
    """Conv2d 공식 검증 및 에지 필터 시각화를 실행합니다."""
    args = parse_args()
    torch.manual_seed(42)

    print("=== Conv2d 출력 크기 검증 (입력 32x32) ===")
    for row in run_conv_shape_experiments(in_size=32):
        print(
            f"k={row['kernel_size']} s={row['stride']} p={row['padding']} "
            f"d={row['dilation']} -> out={row['out_hw']}x{row['out_hw']}"
        )

    out_path = visualize_edge_filters(
        epochs=args.epochs,
        dry_run=args.dry_run,
        out_dir=Path("outputs"),
    )
    print(f"시각화 저장 완료: {out_path}")


if __name__ == "__main__":
    main()
