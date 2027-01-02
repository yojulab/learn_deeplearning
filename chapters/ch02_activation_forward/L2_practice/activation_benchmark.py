"""Ch02 L2-01: 활성화 함수별 다층 순전파 분포 및 Dead ReLU 비율 벤치마크 리포트."""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg", force=False)
import matplotlib.pyplot as plt
import numpy as np

# 스크립트 직접 실행 시에도 저장소 루트의 shared 패키지를 임포트하도록 sys.path 등록
_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from shared.config import DEFAULT_SEED, OUTPUT_DIR, ensure_output_dirs
from shared.utils import get_logger, make_synthetic_mnist, save_and_maybe_show, set_seed, timer

logger = get_logger("ch02.activation_benchmark")


def _sigmoid(x: np.ndarray) -> np.ndarray:
    """수치 안정화 Sigmoid."""
    return 1.0 / (1.0 + np.exp(-np.clip(x, -60.0, 60.0)))


def _tanh(x: np.ndarray) -> np.ndarray:
    """Tanh 활성화."""
    return np.tanh(x)


def _relu(x: np.ndarray) -> np.ndarray:
    """ReLU 활성화."""
    return np.maximum(0.0, x)


def _leaky_relu(x: np.ndarray, alpha: float = 0.05) -> np.ndarray:
    """LeakyReLU 활성화."""
    return np.where(x >= 0.0, x, alpha * x)


def _gelu(x: np.ndarray) -> np.ndarray:
    """정확한 erf 기반 GELU 활성화."""
    erf_vec = np.frompyfunc(math.erf, 1, 1)
    return x * 0.5 * (1.0 + erf_vec(x / math.sqrt(2.0)).astype(np.float64))


def _silu(x: np.ndarray) -> np.ndarray:
    """SiLU(Swish) 활성화."""
    return x * _sigmoid(x)


ACTIVATION_SPECS: dict[str, tuple[Callable[[np.ndarray], np.ndarray], str]] = {
    "sigmoid": (_sigmoid, "xavier"),
    "tanh": (_tanh, "xavier"),
    "relu": (_relu, "he"),
    "leaky_relu": (_leaky_relu, "he"),
    "gelu": (_gelu, "he"),
    "silu": (_silu, "he"),
}


def compute_dead_or_saturated_ratio(name: str, act: np.ndarray) -> float:
    """활성화 종류에 따라 Dead Unit(0 고정) 또는 포화(Saturation) 비율을 계산합니다."""
    if name in {"relu", "leaky_relu"}:
        return float(np.mean(act <= 1e-6))
    if name == "sigmoid":
        return float(np.mean((act < 0.02) | (act > 0.98)))
    if name == "tanh":
        return float(np.mean(np.abs(act) > 0.98))
    return float(np.mean(np.abs(act) < 1e-4))


def run_deep_forward_benchmark(
    x_init: np.ndarray,
    depth: int = 6,
    width: int = 128,
    seed: int = DEFAULT_SEED,
) -> dict[str, list[dict[str, float]]]:
    """동일 입력 배치(B, D_in)를 depth개 은닉층에 통과시키며 층별 분포 통계를 수집합니다."""
    results: dict[str, list[dict[str, float]]] = {}
    in_dim = x_init.shape[1]

    for act_name, (act_fn, init_mode) in ACTIVATION_SPECS.items():
        rng = np.random.default_rng(seed)
        h = x_init.astype(np.float64)  # h: (B, D_in)
        layer_stats: list[dict[str, float]] = []

        cur_dim = in_dim
        for layer_idx in range(1, depth + 1):
            # ReLU 계열은 He(sqrt(2/fan_in)), Sigmoid/Tanh는 Xavier(sqrt(1/fan_in)) 초기화 사용
            gain = 2.0 if init_mode == "he" else 1.0
            scale = math.sqrt(gain / cur_dim)
            w = rng.normal(0.0, scale, size=(cur_dim, width))  # w: (cur_dim, width)
            b = np.zeros((width,), dtype=np.float64)  # b: (width,)
            z = h @ w + b  # z: (B, width)
            h = act_fn(z)  # h: (B, width)

            layer_stats.append(
                {
                    "layer": float(layer_idx),
                    "mean": round(float(np.mean(h)), 5),
                    "std": round(float(np.std(h)), 5),
                    "dead_or_sat_ratio": round(compute_dead_or_saturated_ratio(act_name, h), 5),
                }
            )
            cur_dim = width

        results[act_name] = layer_stats
    return results


def plot_benchmark_results(results: dict[str, list[dict[str, float]]]) -> Path:
    """활성화 함수별 깊이(Layer)에 따른 출력 표준편차와 Dead/포화 비율을 저장합니다."""
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.3))
    for act_name, stats in results.items():
        layers = [int(item["layer"]) for item in stats]
        stds = [item["std"] for item in stats]
        dead_ratios = [item["dead_or_sat_ratio"] for item in stats]
        axes[0].plot(layers, stds, marker="o", label=act_name)
        axes[1].plot(layers, dead_ratios, marker="s", label=act_name)

    axes[0].set_title("Activation Std Across Depth")
    axes[0].set_xlabel("Layer Index")
    axes[0].set_ylabel("Output Std")
    axes[0].grid(alpha=0.3)
    axes[0].legend(fontsize=8)

    axes[1].set_title("Dead / Saturated Unit Ratio Across Depth")
    axes[1].set_xlabel("Layer Index")
    axes[1].set_ylabel("Ratio")
    axes[1].set_ylim(-0.02, 1.05)
    axes[1].grid(alpha=0.3)
    axes[1].legend(fontsize=8)

    fig.suptitle("Ch02 Activation Forward Benchmark (Depth=6)")
    fig.tight_layout()
    return save_and_maybe_show(fig, "ch02_activation_benchmark.png")


def parse_args() -> argparse.Namespace:
    """CLI 실행 인자를 파싱합니다."""
    parser = argparse.ArgumentParser(description="Ch02 L2-01: 활성화 함수별 다층 순전파 벤치마크")
    parser.add_argument("--epochs", type=int, default=1, help="벤치마크 반복 횟수")
    parser.add_argument("--depth", type=int, default=6, help="은닉층 깊이")
    parser.add_argument("--width", type=int, default=128, help="은닉층 너비")
    parser.add_argument("--dry-run", action="store_true", help="빠른 스모크 실행 모드")
    return parser.parse_args()


def main() -> None:
    """합성 MNIST 배치로 다층 순전파 분포 벤치마크를 실행하고 JSON/PNG를 저장합니다."""
    args = parse_args()
    set_seed(DEFAULT_SEED)
    ensure_output_dirs()

    n_samples = 24 if args.dry_run else 64
    depth = 4 if args.dry_run else max(2, args.depth)
    images, _ = make_synthetic_mnist(n_samples=n_samples, image_size=28, seed=DEFAULT_SEED)
    # 평균 0 근처로 정규화해 다층 분산 변화가 명확히 드러나도록 전처리: (B, 784)
    x_flat = images.numpy().reshape(n_samples, -1) - 0.5

    results: dict[str, list[dict[str, float]]] = {}
    with timer("activation_benchmark") as timing:
        for _ in range(max(1, args.epochs)):
            results = run_deep_forward_benchmark(
                x_flat, depth=depth, width=args.width, seed=DEFAULT_SEED
            )

    plot_path = plot_benchmark_results(results)
    report: dict[str, Any] = {
        "n_samples": n_samples,
        "depth": depth,
        "width": args.width,
        "elapsed_ms": timing["elapsed_ms"],
        "plot_path": str(plot_path),
        "activations": results,
    }
    json_path = OUTPUT_DIR / "ch02_activation_benchmark.json"
    json_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    for act_name, stats in results.items():
        last = stats[-1]
        logger.info(
            "%-10s | final_layer=%d std=%.4f dead_or_sat=%.4f",
            act_name,
            int(last["layer"]),
            last["std"],
            last["dead_or_sat_ratio"],
        )
    logger.info("Saved benchmark JSON -> %s", json_path)


if __name__ == "__main__":
    main()
