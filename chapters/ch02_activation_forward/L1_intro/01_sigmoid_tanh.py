# %% [markdown]
# # 01. Sigmoid와 Tanh 활성화 함수 및 기울기 소실(Vanishing Gradient) 구간 분석
#
# - **학습 목표**: Sigmoid와 Tanh의 출력 범위·중심성(Zero-Centered 여부) 차이를 이해하고,
#   도함수 $\sigma'(z), \tanh'(z)$가 포화 구간($|z| > 4$)에서 0에 수렴해
#   기울기 소실을 유발하는 원인을 시각화합니다.
# - **실습 환경**: Colab/로컬 독립 실행 가능 (`shared` 모듈 의존성 없음).

# %%
from __future__ import annotations

import argparse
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
# ## 1. 수치 안정성을 고려한 Sigmoid / Tanh 및 도함수 구현
#
# - $\sigma(z) = \frac{1}{1 + e^{-z}}$, $\sigma'(z) = \sigma(z)(1 - \sigma(z)) \le 0.25$
# - $\tanh(z) = \frac{e^z - e^{-z}}{e^z + e^{-z}}$, $\tanh'(z) = 1 - \tanh^2(z) \le 1.0$


# %%
def sigmoid(x: np.ndarray) -> np.ndarray:
    """수치 오버플로우를 방지하여 Sigmoid를 계산합니다."""
    # exp(-x)가 float64 한계를 넘지 않도록 입력을 [-60, 60]으로 클리핑
    clipped = np.clip(x, -60.0, 60.0)  # x: (N,) -> clipped: (N,)
    return 1.0 / (1.0 + np.exp(-clipped))


def sigmoid_grad(x: np.ndarray) -> np.ndarray:
    """Sigmoid 도함수 sigma(x) * (1 - sigma(x))를 반환합니다."""
    s = sigmoid(x)  # s: (N,)
    return s * (1.0 - s)


def tanh_fn(x: np.ndarray) -> np.ndarray:
    """하이퍼볼릭 탄젠트(Tanh) 출력을 반환합니다."""
    return np.tanh(x)  # out: (N,)


def tanh_grad(x: np.ndarray) -> np.ndarray:
    """Tanh 도함수 1 - tanh(x)^2를 반환합니다."""
    t = tanh_fn(x)  # t: (N,)
    return 1.0 - t * t


# %% [markdown]
# ## 2. 출력 곡선 및 기울기 소실 포화 구간 시각화
#
# 입력 구간 `x: (401,)` in `[-6, 6]`에 대해 활성화 출력과 도함수 크기를 비교하고,
# $|x| \ge 4$ 포화 영역에서 도함수가 0에 가까워짐을 음영으로 강조합니다.


# %%
def plot_sigmoid_tanh(x: np.ndarray, save_path: Path) -> None:
    """Sigmoid/Tanh 곡선과 도함수(기울기 소실 구간 포함)를 2패널로 저장합니다."""
    sig_y = sigmoid(x)  # sig_y: (401,)
    sig_dy = sigmoid_grad(x)  # sig_dy: (401,)
    tanh_y = tanh_fn(x)  # tanh_y: (401,)
    tanh_dy = tanh_grad(x)  # tanh_dy: (401,)

    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.1))

    axes[0].plot(x, sig_y, label="Sigmoid [0, 1]", linewidth=2.0, color="#1f77b4")
    axes[0].plot(x, tanh_y, label="Tanh [-1, 1]", linewidth=2.0, color="#d62728")
    axes[0].axhline(0.0, color="gray", linestyle="--", linewidth=0.8)
    axes[0].axvline(0.0, color="gray", linestyle="--", linewidth=0.8)
    axes[0].set_title("Activation Outputs")
    axes[0].set_xlabel("Input z")
    axes[0].set_ylabel("f(z)")
    axes[0].grid(alpha=0.3)
    axes[0].legend()

    axes[1].plot(x, sig_dy, label="Sigmoid' (max=0.25)", linewidth=2.0, color="#1f77b4")
    axes[1].plot(x, tanh_dy, label="Tanh' (max=1.00)", linewidth=2.0, color="#d62728")
    axes[1].axvspan(-6.0, -4.0, color="#ffcccc", alpha=0.4, label="Saturation (|z| >= 4)")
    axes[1].axvspan(4.0, 6.0, color="#ffcccc", alpha=0.4)
    axes[1].set_title("Derivatives & Vanishing Gradient Zone")
    axes[1].set_xlabel("Input z")
    axes[1].set_ylabel("f'(z)")
    axes[1].grid(alpha=0.3)
    axes[1].legend(fontsize=8)

    fig.suptitle("Sigmoid vs Tanh: Output Range & Derivative Saturation")
    fig.tight_layout()
    fig.savefig(save_path, dpi=120, bbox_inches="tight")
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    """Jupyter/Colab 환경과 CLI 모두 호환되는 인자 파서입니다."""
    parser = argparse.ArgumentParser(description="Ch02 L1-01: Sigmoid/Tanh 및 도함수 시각화")
    parser.add_argument("--epochs", type=int, default=1, help="반복 실행 확인 횟수")
    parser.add_argument("--dry-run", action="store_true", help="빠른 스모크 검증 모드")
    args, _ = parser.parse_known_args()
    return args


def main() -> None:
    """주요 포인트(|z|=0, 2, 4, 6)에서 출력·도함수 값을 출력하고 플롯을 저장합니다."""
    args = parse_args()
    n_pts = 81 if args.dry_run else 401
    x = np.linspace(-6.0, 6.0, n_pts)  # x: (N,)

    for _ in range(max(1, args.epochs)):
        probe = np.array([-6.0, -4.0, 0.0, 4.0, 6.0], dtype=np.float64)  # probe: (5,)
        for val, sy, sdy, ty, tdy in zip(
            probe,
            sigmoid(probe),
            sigmoid_grad(probe),
            tanh_fn(probe),
            tanh_grad(probe),
        ):
            print(
                f"z={val:5.1f} | sigmoid={sy:.4f} (grad={sdy:.5f}) | "
                f"tanh={ty:+.4f} (grad={tdy:.5f})"
            )

    out_path = get_output_dir() / "ch02_01_sigmoid_tanh.png"
    plot_sigmoid_tanh(x, out_path)
    print(f"Saved Sigmoid/Tanh plot -> {out_path}")


if __name__ == "__main__":
    main()
