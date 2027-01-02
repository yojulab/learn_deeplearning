# %% [markdown]
# # 02. ReLU 계열 활성화 함수(ReLU · LeakyReLU · GELU · SiLU) 비교
#
# - **학습 목표**: 포화 구간 문제를 완화한 `ReLU`와 음수 영역 기울기 소실(Dead ReLU)을 개선한
#   `LeakyReLU`, 현대 트랜스포머·CNN에서 표준으로 쓰이는 부드러운 비선형 `GELU`, `SiLU(Swish)`의
#   출력 곡선과 정규분포 입력에 대한 활성값 분포를 비교합니다.
# - **실습 환경**: Colab/로컬 독립 실행 가능 (`shared` 모듈 의존성 없음).

# %%
from __future__ import annotations

import argparse
import math
from pathlib import Path

import matplotlib

# 헤드리스(GUI 없는) 환경에서도 그래프를 PNG로 안전하게 저장하기 위해 Agg 백엔드 사용
matplotlib.use("Agg", force=False)
import matplotlib.pyplot as plt
import numpy as np


def get_output_dir() -> Path:
    """실행 환경에 맞는 결과 저장 디렉터리를 반환합니다."""
    base = (
        Path(__file__).resolve().parent / "outputs"
        if "__file__" in globals()
        else Path("outputs")
    )
    base.mkdir(parents=True, exist_ok=True)
    return base


# %% [markdown]
# ## 1. ReLU, LeakyReLU, GELU, SiLU 수식 구현
#
# - $\text{ReLU}(x) = \max(0, x)$
# - $\text{LeakyReLU}(x) = \max(\alpha x, x)$ ($\alpha = 0.1$)
# - $\text{GELU}(x) = x \cdot \Phi(x)$ (정규분포 누적분포함수 $\Phi(x)$ 기반)
# - $\text{SiLU}(x) = x \cdot \sigma(x)$


# %%
def relu(x: np.ndarray) -> np.ndarray:
    """표준 ReLU 활성화 함수."""
    return np.maximum(0.0, x)  # out: (B, ...)


def leaky_relu(x: np.ndarray, alpha: float = 0.1) -> np.ndarray:
    """음수 영역에 작은 기울기 alpha를 유지하는 LeakyReLU 함수."""
    return np.where(x >= 0.0, x, alpha * x)  # out: (B, ...)


def gelu(x: np.ndarray) -> np.ndarray:
    """표준정규분포 누적분포함수(erf) 기반 정확한 GELU 활성화 함수."""
    # SciPy 없이도 동작하도록 표준 라이브러리 math.erf를 벡터화
    erf_vec = np.frompyfunc(math.erf, 1, 1)
    cdf = 0.5 * (1.0 + erf_vec(x / math.sqrt(2.0)).astype(np.float64))  # cdf: (B, ...)
    return x * cdf


def silu(x: np.ndarray) -> np.ndarray:
    """Swish로도 불리는 SiLU(x * sigmoid(x)) 활성화 함수."""
    clipped = np.clip(x, -60.0, 60.0)
    sig = 1.0 / (1.0 + np.exp(-clipped))  # sig: (B, ...)
    return x * sig


# %% [markdown]
# ## 2. 출력 곡선 및 정규분포 입력에 대한 활성값 분포 비교
#
# 표준정규분포 배치 `batch_x: (2000,)`를 각 활성화 함수에 통과시켜
# 평균, 표준편차, 0으로 죽는 비율(`zero_frac`)을 정량 비교하고 시각화합니다.


# %%
def plot_relu_variants(x_grid: np.ndarray, batch_x: np.ndarray, save_path: Path) -> None:
    """4종 ReLU 계열 활성화 함수의 곡선과 출력 분포를 나란히 저장합니다."""
    fns = {
        "ReLU": (relu, "#1f77b4"),
        "LeakyReLU(0.1)": (leaky_relu, "#ff7f0e"),
        "GELU": (gelu, "#2ca02c"),
        "SiLU": (silu, "#d62728"),
    }

    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.2))
    for name, (fn, color) in fns.items():
        y_grid = fn(x_grid)  # y_grid: (M,)
        y_dist = fn(batch_x)  # y_dist: (N,)
        axes[0].plot(x_grid, y_grid, label=name, linewidth=2.0, color=color)
        axes[1].hist(y_dist, bins=35, histtype="step", linewidth=1.8, label=name, color=color)

    axes[0].axhline(0.0, color="gray", linestyle="--", linewidth=0.8)
    axes[0].axvline(0.0, color="gray", linestyle="--", linewidth=0.8)
    axes[0].set_title("Activation Curves on [-4, 4]")
    axes[0].set_xlabel("Input x")
    axes[0].set_ylabel("f(x)")
    axes[0].grid(alpha=0.3)
    axes[0].legend(fontsize=8)

    axes[1].set_title("Post-Activation Distribution (Input ~ N(0, 1))")
    axes[1].set_xlabel("Output f(x)")
    axes[1].set_ylabel("Frequency")
    axes[1].grid(alpha=0.3)
    axes[1].legend(fontsize=8)

    fig.suptitle("ReLU vs LeakyReLU vs GELU vs SiLU")
    fig.tight_layout()
    fig.savefig(save_path, dpi=120, bbox_inches="tight")
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    """Jupyter/Colab 환경과 CLI 모두 호환되는 인자 파서입니다."""
    parser = argparse.ArgumentParser(description="Ch02 L1-02: ReLU 계열 활성화 함수 비교")
    parser.add_argument("--epochs", type=int, default=1, help="반복 비교 횟수")
    parser.add_argument("--dry-run", action="store_true", help="빠른 스모크 검증 모드")
    args, _ = parser.parse_known_args()
    return args


def main() -> None:
    """4종 활성화 함수의 출력 통계를 출력하고 비교 그래프를 저장합니다."""
    args = parse_args()
    rng = np.random.default_rng(42)
    n_samples = 400 if args.dry_run else 2000
    x_grid = np.linspace(-4.0, 4.0, 201)  # x_grid: (201,)
    batch_x = rng.normal(0.0, 1.0, size=(n_samples,))  # batch_x: (N,)

    fns = {
        "ReLU": relu,
        "LeakyReLU": leaky_relu,
        "GELU": gelu,
        "SiLU": silu,
    }
    for _ in range(max(1, args.epochs)):
        for name, fn in fns.items():
            out = fn(batch_x)  # out: (N,)
            zero_frac = float(np.mean(np.abs(out) < 1e-8))
            print(
                f"[{name:<9s}] mean={np.mean(out):+.4f}, std={np.std(out):.4f}, "
                f"min={np.min(out):+.4f}, zero_frac={zero_frac:.3f}"
            )

    out_path = get_output_dir() / "ch02_02_relu_variants.png"
    plot_relu_variants(x_grid, batch_x, out_path)
    print(f"Saved ReLU variants plot -> {out_path}")


if __name__ == "__main__":
    main()
