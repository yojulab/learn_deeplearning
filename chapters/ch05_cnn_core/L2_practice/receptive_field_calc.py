"""Ch05-L2-02: 레이어 구성 기반 파라미터 수·출력 Shape·수용영역(Receptive Field) 자동 계산기."""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict, dataclass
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

from shared.config import OUTPUT_DIR, ensure_output_dirs
from shared.utils import get_logger, save_and_maybe_show


@dataclass(frozen=True)
class LayerSpec:
    """CNN 아키텍처 단일 계층 명세."""

    name: str
    kind: str  # "conv", "maxpool", "avgpool", "adaptive_avgpool"
    out_channels: int
    kernel_size: int = 3
    stride: int = 1
    padding: int = 0
    dilation: int = 1
    groups: int = 1
    bias: bool = True
    output_hw: int | None = None


@dataclass
class LayerStats:
    """계층별 계산된 출력 Shape, 파라미터 수 및 수용영역(RF) 통계."""

    name: str
    kind: str
    in_shape: tuple[int, int, int]
    out_shape: tuple[int, int, int]
    params: int
    receptive_field: int
    effective_stride: int


def calculate_architecture_stats(
    specs: list[LayerSpec],
    in_channels: int = 3,
    input_hw: int = 32,
) -> list[LayerStats]:
    """레이어 명세 리스트로부터 수용영역(RF), 출력 Shape, 파라미터 수를 순차 계산합니다."""
    cur_c = in_channels
    cur_hw = input_hw
    rf = 1
    jump = 1
    results: list[LayerStats] = []

    for spec in specs:
        in_shape = (cur_c, cur_hw, cur_hw)
        if spec.kind == "adaptive_avgpool":
            target_hw = spec.output_hw or 1
            eff_k = max(1, cur_hw // target_hw)
            rf = rf + (eff_k - 1) * jump
            jump = jump * max(1, cur_hw // target_hw)
            out_hw = target_hw
            out_c = cur_c
            params = 0
        else:
            # 수용영역(RF) 점화식: RF_new = RF + (k_eff - 1) * jump, jump_new = jump * stride
            k_eff = spec.dilation * (spec.kernel_size - 1) + 1
            out_hw = (cur_hw + 2 * spec.padding - k_eff) // spec.stride + 1
            if out_hw <= 0:
                raise ValueError(f"{spec.name} 출력 해상도가 0 이하가 됩니다: out_hw={out_hw}")
            rf = rf + (k_eff - 1) * jump
            jump = jump * spec.stride

            if spec.kind == "conv":
                out_c = spec.out_channels
                weight_params = (
                    (cur_c // spec.groups) * out_c * spec.kernel_size * spec.kernel_size
                )
                bias_params = out_c if spec.bias else 0
                params = weight_params + bias_params
            else:
                out_c = cur_c
                params = 0

        out_shape = (out_c, out_hw, out_hw)
        results.append(
            LayerStats(
                name=spec.name,
                kind=spec.kind,
                in_shape=in_shape,
                out_shape=out_shape,
                params=params,
                receptive_field=rf,
                effective_stride=jump,
            )
        )
        cur_c, cur_hw = out_c, out_hw

    return results


def build_torch_model_from_specs(specs: list[LayerSpec], in_channels: int = 3) -> nn.Sequential:
    """LayerSpec 명세를 실제 PyTorch nn.Sequential 모듈로 변환해 형상을 교차 검증합니다."""
    layers: list[nn.Module] = []
    cur_c = in_channels
    for spec in specs:
        if spec.kind == "conv":
            layers.append(
                nn.Conv2d(
                    cur_c,
                    spec.out_channels,
                    kernel_size=spec.kernel_size,
                    stride=spec.stride,
                    padding=spec.padding,
                    dilation=spec.dilation,
                    groups=spec.groups,
                    bias=spec.bias,
                )
            )
            cur_c = spec.out_channels
        elif spec.kind == "maxpool":
            layers.append(
                nn.MaxPool2d(kernel_size=spec.kernel_size, stride=spec.stride, padding=spec.padding)
            )
        elif spec.kind == "avgpool":
            layers.append(
                nn.AvgPool2d(kernel_size=spec.kernel_size, stride=spec.stride, padding=spec.padding)
            )
        elif spec.kind == "adaptive_avgpool":
            target = spec.output_hw or 1
            layers.append(nn.AdaptiveAvgPool2d((target, target)))
        else:
            raise ValueError(f"지원하지 않는 레이어 종류입니다: {spec.kind}")
    return nn.Sequential(*layers)


def default_architectures() -> dict[str, list[LayerSpec]]:
    """비교 분석용 대표 3종 CNN 백본 구성을 반환합니다."""
    return {
        "shallow_large_7x7": [
            LayerSpec("conv1_7x7", "conv", 32, kernel_size=7, stride=2, padding=3),
            LayerSpec("pool1", "maxpool", 32, kernel_size=2, stride=2),
            LayerSpec("conv2_5x5", "conv", 64, kernel_size=5, stride=1, padding=2),
        ],
        "stacked_3x3_vgg": [
            LayerSpec("conv1_3x3", "conv", 32, kernel_size=3, stride=1, padding=1),
            LayerSpec("conv2_3x3", "conv", 32, kernel_size=3, stride=1, padding=1),
            LayerSpec("pool1", "maxpool", 32, kernel_size=2, stride=2),
            LayerSpec("conv3_3x3", "conv", 64, kernel_size=3, stride=1, padding=1),
            LayerSpec("conv4_3x3", "conv", 64, kernel_size=3, stride=1, padding=1),
            LayerSpec("pool2", "maxpool", 64, kernel_size=2, stride=2),
        ],
        "dilated_strided": [
            LayerSpec("conv1_s2", "conv", 32, kernel_size=3, stride=2, padding=1),
            LayerSpec("conv2_d2", "conv", 64, kernel_size=3, stride=1, padding=2, dilation=2),
            LayerSpec("conv3_d4", "conv", 64, kernel_size=3, stride=1, padding=4, dilation=4),
        ],
    }


def verify_and_plot(
    architectures: dict[str, list[LayerSpec]],
    in_channels: int,
    input_hw: int,
) -> tuple[dict[str, dict[str, object]], Path]:
    """이론 RF·파라미터 계산과 실제 PyTorch 텐서 Shape를 검증하고 차트를 저장합니다."""
    summary: dict[str, dict[str, object]] = {}
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2))
    ax_rf, ax_param = axes

    names: list[str] = []
    total_params_list: list[int] = []
    final_rfs: list[int] = []

    x = torch.randn(1, in_channels, input_hw, input_hw)  # x: (1, C_in, H, W)
    for arch_name, specs in architectures.items():
        stats = calculate_architecture_stats(specs, in_channels=in_channels, input_hw=input_hw)
        model = build_torch_model_from_specs(specs, in_channels=in_channels)
        with torch.no_grad():
            y = model(x)  # y: (1, C_out, H_out, W_out)
        expected_shape = (1, *stats[-1].out_shape)
        actual_shape = tuple(int(d) for d in y.shape)
        assert actual_shape == expected_shape, f"{arch_name}: {actual_shape} != {expected_shape}"

        total_params = sum(s.params for s in stats)
        assert total_params == sum(p.numel() for p in model.parameters())

        rf_curve = [s.receptive_field for s in stats]
        ax_rf.plot(range(1, len(rf_curve) + 1), rf_curve, marker="o", label=arch_name)

        names.append(arch_name)
        total_params_list.append(total_params)
        final_rfs.append(stats[-1].receptive_field)
        summary[arch_name] = {
            "total_params": total_params,
            "final_receptive_field": stats[-1].receptive_field,
            "final_output_shape": list(expected_shape),
            "layers": [asdict(s) for s in stats],
        }

    ax_rf.set_title(f"Receptive Field Growth (Input {input_hw}x{input_hw})")
    ax_rf.set_xlabel("Layer Index")
    ax_rf.set_ylabel("Receptive Field (px)")
    ax_rf.grid(alpha=0.3)
    ax_rf.legend()

    bars = ax_param.bar(names, total_params_list, color=["#4C78A8", "#F58518", "#54A24B"])
    ax_param.set_title("Total Conv Parameters vs Final RF")
    ax_param.set_ylabel("Parameter Count")
    ax_param.tick_params(axis="x", rotation=15)
    for bar, rf_val in zip(bars, final_rfs):
        ax_param.text(
            bar.get_x() + bar.get_width() / 2.0,
            bar.get_height(),
            f"RF={rf_val}",
            ha="center",
            va="bottom",
            fontsize=9,
        )

    fig.tight_layout()
    chart_path = save_and_maybe_show(fig, "ch05_l2_rf_growth.png")
    return summary, chart_path


def parse_args() -> argparse.Namespace:
    """CLI 인자를 파싱합니다."""
    parser = argparse.ArgumentParser(description="Ch05-L2 CNN 수용영역 및 파라미터 자동 계산기")
    parser.add_argument("--epochs", type=int, default=1, help="통합 실행 인터페이스 호환용(미사용)")
    parser.add_argument("--input-size", type=int, default=32, help="입력 정방 해상도")
    parser.add_argument("--in-channels", type=int, default=3, help="입력 채널 수")
    parser.add_argument("--dry-run", action="store_true", help="경량 검증 모드 실행")
    return parser.parse_args()


def main() -> None:
    """3종 CNN 아키텍처의 수용영역·출력 Shape·파라미터 수를 계산하고 교차 검증합니다."""
    args = parse_args()
    logger = get_logger("ch05.rf_calc")
    ensure_output_dirs()

    input_hw = 32 if args.dry_run else args.input_size
    summary, chart_path = verify_and_plot(
        default_architectures(),
        in_channels=args.in_channels,
        input_hw=input_hw,
    )
    for name, info in summary.items():
        logger.info(
            "%s | params=%d | final_RF=%d | out=%s",
            name,
            info["total_params"],
            info["final_receptive_field"],
            info["final_output_shape"],
        )

    out_json = OUTPUT_DIR / "ch05_l2_rf_report.json"
    out_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    logger.info("RF 리포트 저장: %s, 차트: %s", out_json, chart_path)


if __name__ == "__main__":
    main()
