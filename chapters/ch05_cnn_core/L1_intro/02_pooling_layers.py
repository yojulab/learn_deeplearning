# %% [markdown]
# # Ch05-L1-02: MaxPool2d vs AvgPool2d & AdaptiveAvgPool2d 비교
#
# 풀링 계층은 공간 해상도를 축소(Downsampling)해 연산량을 줄이고 위치 이동에 대한
# 강건성(Translation Invariance)을 부여합니다. 본 실습에서는 미세 결함 피크가 있는
# 활성화 맵에 `MaxPool2d`, `AvgPool2d`, `AdaptiveAvgPool2d`를 적용해 결과를 비교합니다.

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


def make_activation_with_defect(size: int = 16) -> torch.Tensor:
    """국소 고강도 결함 피크와 약한 배경 노이즈가 섞인 활성화 맵을 생성합니다."""
    torch.manual_seed(42)
    fmap = torch.rand((1, 1, size, size), dtype=torch.float32) * 0.15  # fmap: (1, 1, 16, 16)
    fmap[:, :, 3:5, 4:6] = 0.95  # 결함 영역 A
    fmap[:, :, 11, 12] = 1.00  # 1픽셀 점 결함 B
    return fmap


def compare_pooling_operations(fmap: torch.Tensor) -> dict[str, torch.Tensor]:
    """MaxPool2d, AvgPool2d, AdaptiveAvgPool2d 연산 결과를 비교합니다."""
    # MaxPool은 가장 강한 국소 반응(결함 피크)을 보존하고, AvgPool은 평균값으로 평활화함
    max_pool = nn.MaxPool2d(kernel_size=2, stride=2)
    avg_pool = nn.AvgPool2d(kernel_size=2, stride=2)
    # AdaptiveAvgPool2d는 입력 H, W와 무관하게 목표 출력 해상도((4,4), (1,1))를 고정
    adap_4x4 = nn.AdaptiveAvgPool2d((4, 4))
    adap_gap = nn.AdaptiveAvgPool2d((1, 1))

    out_max = max_pool(fmap)  # out_max: (1, 1, 8, 8)
    out_avg = avg_pool(fmap)  # out_avg: (1, 1, 8, 8)
    out_adap = adap_4x4(fmap)  # out_adap: (1, 1, 4, 4)
    out_gap = adap_gap(fmap)  # out_gap: (1, 1, 1, 1)

    return {
        "input": fmap,
        "max_pool": out_max,
        "avg_pool": out_avg,
        "adaptive_4x4": out_adap,
        "global_avg": out_gap,
    }


def verify_adaptive_pooling_resolution_invariance(epochs: int, dry_run: bool) -> None:
    """서로 다른 입력 해상도에서도 AdaptiveAvgPool2d가 고정 차원을 보장함을 확인합니다."""
    head = nn.Sequential(
        nn.Conv2d(3, 8, kernel_size=3, padding=1),
        nn.ReLU(),
        nn.AdaptiveAvgPool2d((1, 1)),
        nn.Flatten(),
        nn.Linear(8, 2),
    )
    optimizer = torch.optim.Adam(head.parameters(), lr=1e-2)
    criterion = nn.CrossEntropyLoss()
    steps = 1 if dry_run else max(1, epochs)

    for res in (24, 32, 48):
        x = torch.randn(4, 3, res, res)  # x: (B, 3, res, res)
        logits = head(x)  # logits: (B, 2)
        print(f"입력 ({res}x{res}) -> GAP 헤드 출력: {tuple(logits.shape)}")

    # 경량 스텝 학습으로 역전파 연결 검증
    x_train = torch.randn(8, 3, 32, 32)  # x_train: (8, 3, 32, 32)
    y_train = torch.randint(0, 2, (8,))  # y_train: (8,)
    for epoch in range(1, steps + 1):
        optimizer.zero_grad()
        loss = criterion(head(x_train), y_train)
        loss.backward()
        optimizer.step()
        if epoch == 1 or epoch == steps:
            print(f"[AdaptiveHead] epoch={epoch}/{steps}, loss={loss.item():.4f}")


def save_pooling_figure(outputs: dict[str, torch.Tensor], out_dir: Path) -> Path:
    """원본 및 풀링 결과 히트맵을 저장합니다."""
    fig, axes = plt.subplots(1, 4, figsize=(12.5, 3.2))
    items = [
        ("Input (16x16)", outputs["input"][0, 0].numpy()),
        ("MaxPool2d (8x8)", outputs["max_pool"][0, 0].numpy()),
        ("AvgPool2d (8x8)", outputs["avg_pool"][0, 0].numpy()),
        ("AdaptiveAvg (4x4)", outputs["adaptive_4x4"][0, 0].numpy()),
    ]
    for ax, (title, arr) in zip(axes, items):
        im = ax.imshow(arr, cmap="viridis", vmin=0.0, vmax=1.0)
        ax.set_title(f"{title}\nmax={arr.max():.2f}")
        ax.axis("off")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "ch05_l1_pooling_compare.png"
    fig.tight_layout()
    fig.savefig(out_path, dpi=110, bbox_inches="tight")
    plt.close(fig)
    return out_path


# %%
def parse_args() -> argparse.Namespace:
    """Colab/노트북 환경 호환 인자 파싱."""
    parser = argparse.ArgumentParser(description="Ch05-L1-02 Pooling 계층 비교 실습")
    parser.add_argument("--epochs", type=int, default=5, help="경량 GAP 헤드 학습 스텝 수")
    parser.add_argument("--dry-run", action="store_true", help="1스텝 스모크 테스트 실행")
    args, _ = parser.parse_known_args()
    return args


def main() -> None:
    """풀링 결과 비교 및 해상도 독립성 검증을 실행합니다."""
    args = parse_args()
    fmap = make_activation_with_defect(size=16)
    outputs = compare_pooling_operations(fmap)
    print(
        f"MaxPool max={outputs['max_pool'].max():.3f}, "
        f"AvgPool max={outputs['avg_pool'].max():.3f}, "
        f"GAP val={outputs['global_avg'].item():.3f}"
    )
    verify_adaptive_pooling_resolution_invariance(epochs=args.epochs, dry_run=args.dry_run)
    out_path = save_pooling_figure(outputs, Path("outputs"))
    print(f"시각화 저장 완료: {out_path}")


if __name__ == "__main__":
    main()
