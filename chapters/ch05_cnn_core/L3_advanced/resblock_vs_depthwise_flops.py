"""Ch05-L3-01: Standard Conv vs Residual Block vs Depthwise-Separable Conv 비교 분석."""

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
import torch
import torch.nn as nn

from shared.config import DEFAULT_SEED, OUTPUT_DIR, ensure_output_dirs, get_device
from shared.utils import (
    get_logger,
    make_surface_defect_dataset,
    save_and_maybe_show,
    set_seed,
    timer,
)


class StandardConvBlock(nn.Module):
    """표준 3x3 Conv2d + BatchNorm2d + ReLU 블록."""

    def __init__(self, in_ch: int, out_ch: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=False),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """순전파를 수행합니다."""
        # x: (B, C, H, W)
        return self.net(x)  # out: (B, C_out, H, W)


class ResidualBlock(nn.Module):
    """Skip Connection이 포함된 2단 3x3 Residual 블록."""

    def __init__(self, in_ch: int, out_ch: int) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_ch)
        self.relu = nn.ReLU(inplace=False)
        self.conv2 = nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_ch)
        # 채널 수가 달라지면 덧셈을 위해 1x1 Conv 투영(projection shortcut)으로 차원 정렬
        self.shortcut = (
            nn.Identity()
            if in_ch == out_ch
            else nn.Sequential(
                nn.Conv2d(in_ch, out_ch, kernel_size=1, bias=False),
                nn.BatchNorm2d(out_ch),
            )
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """잔차 연결을 더해 순전파를 수행합니다."""
        # x: (B, C_in, H, W)
        identity = self.shortcut(x)  # identity: (B, C_out, H, W)
        out = self.relu(self.bn1(self.conv1(x)))  # out: (B, C_out, H, W)
        out = self.bn2(self.conv2(out))
        return self.relu(out + identity)  # out: (B, C_out, H, W)


class DepthwiseSeparableBlock(nn.Module):
    """Depthwise(3x3, groups=C) + Pointwise(1x1) 분리형 경량 합성곱 블록."""

    def __init__(self, in_ch: int, out_ch: int) -> None:
        super().__init__()
        self.depthwise = nn.Sequential(
            nn.Conv2d(in_ch, in_ch, kernel_size=3, padding=1, groups=in_ch, bias=False),
            nn.BatchNorm2d(in_ch),
            nn.ReLU(inplace=False),
        )
        self.pointwise = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=False),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Depthwise와 Pointwise 연산을 순차 적용합니다."""
        # x: (B, C_in, H, W)
        dw = self.depthwise(x)  # dw: (B, C_in, H, W)
        pw = self.pointwise(dw)  # pw: (B, C_out, H, W)
        return pw


def compute_conv2d_macs(module: nn.Module, input_shape: tuple[int, int, int, int]) -> int:
    """Forward Hook을 이용해 모듈 내 모든 Conv2d 계층의 MACs를 합산합니다."""
    total_macs = 0
    hooks = []

    def _hook(mod: nn.Module, _inp: tuple[torch.Tensor, ...], out: torch.Tensor) -> None:
        nonlocal total_macs
        if isinstance(mod, nn.Conv2d):
            _, c_out, h_out, w_out = out.shape
            k_h, k_w = mod.kernel_size
            macs = h_out * w_out * c_out * (mod.in_channels // mod.groups) * k_h * k_w
            total_macs += int(macs)

    for sub in module.modules():
        if isinstance(sub, nn.Conv2d):
            hooks.append(sub.register_forward_hook(_hook))

    sample = torch.randn(*input_shape)  # sample: (1, C, H, W)
    with torch.no_grad():
        _ = module(sample)
    for h in hooks:
        h.remove()
    return total_macs


def measure_deep_stack_gradients(
    block_factory,
    channels: int,
    depth: int,
    spatial_size: int,
    device: torch.device,
) -> list[float]:
    """동일 블록을 depth층으로 쌓아 첫 층~마지막 층까지 입력 방향 기울기 L2 노름을 측정합니다."""
    layers = [block_factory(channels, channels) for _ in range(depth)]
    stack = nn.Sequential(*layers).to(device)
    stack.train()

    x = torch.randn(4, channels, spatial_size, spatial_size, device=device, requires_grad=True)
    out = stack(x)  # out: (4, C, H, W)
    loss = out.pow(2).mean()
    loss.backward()

    grad_norms: list[float] = []
    for layer in layers:
        first_conv = next(m for m in layer.modules() if isinstance(m, nn.Conv2d))
        g_norm = (
            float(first_conv.weight.grad.norm().item())
            if first_conv.weight.grad is not None
            else 0.0
        )
        grad_norms.append(round(g_norm, 6))
    return grad_norms


def evaluate_classification_speed(
    block_factory,
    epochs: int,
    channels: int,
    device: torch.device,
    dry_run: bool,
) -> dict[str, float]:
    """동일 외관 결함 데이터셋에서 블록별 경량 분류기 학습 손실·정확도·시간을 비교합니다."""
    n_samples = 48 if dry_run else 160
    images, labels, class_names = make_surface_defect_dataset(
        n_samples=n_samples,
        image_size=32,
        seed=DEFAULT_SEED,
    )
    images, labels = images.to(device), labels.to(device)
    model = nn.Sequential(
        nn.Conv2d(3, channels, kernel_size=3, padding=1, bias=False),
        nn.BatchNorm2d(channels),
        nn.ReLU(inplace=False),
        block_factory(channels, channels),
        nn.AdaptiveAvgPool2d((1, 1)),
        nn.Flatten(),
        nn.Linear(channels, len(class_names)),
    ).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=2e-3)
    criterion = nn.CrossEntropyLoss()

    steps = 1 if dry_run else max(1, epochs)
    with timer("block_train") as t_stats:
        for _ in range(steps):
            model.train()
            optimizer.zero_grad()
            logits = model(images)  # logits: (N, 4)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()

    model.eval()
    with torch.no_grad():
        preds = model(images).argmax(dim=1)
        acc = float((preds == labels).float().mean().item())
    return {
        "final_loss": round(float(loss.item()), 4),
        "train_acc": round(acc, 4),
        "elapsed_ms": t_stats["elapsed_ms"],
    }


def parse_args() -> argparse.Namespace:
    """CLI 인자를 파싱합니다."""
    parser = argparse.ArgumentParser(description="Ch05-L3 Conv 블록 효율·기울기 전파 비교")
    parser.add_argument("--epochs", type=int, default=5, help="비교 학습 에폭 수")
    parser.add_argument("--channels", type=int, default=64, help="비교 블록 채널 폭")
    parser.add_argument("--spatial-size", type=int, default=32, help="입력 공간 해상도")
    parser.add_argument("--depth", type=int, default=8, help="기울기 노름 측정 스택 깊이")
    parser.add_argument("--dry-run", action="store_true", help="경량 스모크 테스트 실행")
    return parser.parse_args()


def main() -> None:
    """3종 Conv 블록의 파라미터·MACs·깊은 스택 기울기 노름을 비교하고 저장합니다."""
    args = parse_args()
    logger = get_logger("ch05.arch_compare")
    set_seed(DEFAULT_SEED)
    ensure_output_dirs()
    device = get_device()

    channels = 32 if args.dry_run else args.channels
    depth = 4 if args.dry_run else args.depth
    factories = {
        "StandardConv": StandardConvBlock,
        "ResidualBlock": ResidualBlock,
        "DepthwiseSep": DepthwiseSeparableBlock,
    }

    summary: dict[str, dict[str, object]] = {}
    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.2))
    ax_macs, ax_grad = axes

    names: list[str] = []
    macs_k: list[float] = []
    params_k: list[float] = []

    for name, factory in factories.items():
        block = factory(channels, channels)
        n_params = sum(p.numel() for p in block.parameters())
        macs = compute_conv2d_macs(block, (1, channels, args.spatial_size, args.spatial_size))
        grad_norms = measure_deep_stack_gradients(
            factory,
            channels=channels,
            depth=depth,
            spatial_size=args.spatial_size,
            device=device,
        )
        train_stats = evaluate_classification_speed(
            factory,
            epochs=args.epochs,
            channels=channels,
            device=device,
            dry_run=args.dry_run,
        )
        summary[name] = {
            "params": n_params,
            "macs_per_image": macs,
            "grad_norms_layer1_to_N": grad_norms,
            "train_benchmark": train_stats,
        }
        names.append(name)
        macs_k.append(macs / 1e3)
        params_k.append(n_params / 1e3)
        ax_grad.plot(range(1, depth + 1), grad_norms, marker="o", label=name)
        logger.info(
            "%s | params=%d | MACs=%.1fK | layer1_grad=%.5f | acc=%.3f",
            name,
            n_params,
            macs / 1e3,
            grad_norms[0],
            train_stats["train_acc"],
        )

    ax_macs.bar(names, macs_k, color=["#4C78A8", "#F58518", "#54A24B"])
    ax_macs.set_title(
        f"Single Block MACs (K) @ C={channels}, {args.spatial_size}x{args.spatial_size}"
    )
    ax_macs.set_ylabel("MACs (x 1,000)")
    for idx, val in enumerate(macs_k):
        ax_macs.text(
            idx,
            val,
            f"{val:.1f}K\n({params_k[idx]:.1f}K p)",
            ha="center",
            va="bottom",
            fontsize=8,
        )

    ax_grad.set_title(f"Gradient L2 Norm Across {depth}-Block Stack")
    ax_grad.set_xlabel("Block Depth Index (1 = Closest to Input)")
    ax_grad.set_ylabel("Weight Grad L2 Norm")
    ax_grad.grid(alpha=0.3)
    ax_grad.legend()

    fig.tight_layout()
    chart_path = save_and_maybe_show(fig, "ch05_l3_flops_grad_comparison.png")

    report = {
        "device": device.type,
        "channels": channels,
        "spatial_size": args.spatial_size,
        "depth": depth,
        "results": summary,
        "chart": str(chart_path),
    }
    report_path = OUTPUT_DIR / "ch05_l3_arch_comparison.json"
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    logger.info("비교 분석 저장 완료: %s", report_path)


if __name__ == "__main__":
    main()
