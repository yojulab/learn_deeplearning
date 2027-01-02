# %% [markdown]
# # 03. 수치 안정화(Max Subtraction) Softmax와 오버플로우 방지
#
# - **학습 목표**: 지수 함수 $e^{z_k}$를 그대로 계산하는 Naive Softmax가 큰 로짓에서
#   `inf / inf -> NaN` 오버플로우를 일으킴을 확인하고, $\max(z)$를 빼주는 이동 불변성(Shift Invariance)
#   기반의 수치 안정화 Softmax와 온도(Temperature) 스케일링 효과를 실습합니다.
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
# ## 1. Naive Softmax vs 수치 안정화 Softmax
#
# $\text{softmax}(z_i) = \frac{e^{z_i - c}}{\sum_j e^{z_j - c}}$에서 $c = \max_j z_j$를 선택하면
# 지수의 최댓값이 항상 $0$이 되어 $e^{z_i - c} \in (0, 1]$ 범위로 오버플로우가 원천 차단됩니다.


# %%
def naive_softmax(logits: np.ndarray) -> np.ndarray:
    """수치 안정화 없이 지수 합으로 나누는 Naive Softmax (오버플로우 위험)."""
    with np.errstate(over="ignore", invalid="ignore"):
        exp_vals = np.exp(logits)  # exp_vals: (B, C)
        return exp_vals / np.sum(exp_vals, axis=-1, keepdims=True)


def stable_softmax(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    """Max Subtraction과 Temperature 스케일링을 적용한 수치 안정화 Softmax."""
    if temperature <= 0.0:
        raise ValueError(f"temperature must be positive, got {temperature}")
    # temperature가 낮을수록 확률이 뾰족(확신↑), 높을수록 평탄(불확실성↑)해집니다.
    scaled = logits / temperature  # scaled: (B, C)
    max_per_row = np.max(scaled, axis=-1, keepdims=True)  # max_per_row: (B, 1)
    shifted = scaled - max_per_row  # 최댓값을 0으로 평행 이동해 exp 오버플로우 차단
    exp_vals = np.exp(shifted)  # exp_vals: (B, C)
    return exp_vals / np.sum(exp_vals, axis=-1, keepdims=True)


# %% [markdown]
# ## 2. 극단적 로짓 오버플로우 비교 및 온도(Temperature) 확률 분포 시각화
#
# `[1000.0, 1001.0, 999.0]`처럼 큰 로짓에서는 Naive Softmax가 `NaN`을 반환하지만,
# Stable Softmax는 `[0.2447, 0.6652, 0.0900]`을 정확히 산출합니다.


# %%
def plot_softmax_temperatures(sample_logits: np.ndarray, save_path: Path) -> None:
    """동일 로짓에 대해 Temperature(0.5, 1.0, 2.0)별 확률 분포 변화를 시각화합니다."""
    classes = [f"Class {i}" for i in range(sample_logits.shape[-1])]
    temps = [0.5, 1.0, 2.0]
    x_pos = np.arange(len(classes))
    width = 0.25

    fig, ax = plt.subplots(figsize=(8.2, 4.2))
    for idx, temp in enumerate(temps):
        probs = stable_softmax(sample_logits[np.newaxis, :], temperature=temp)[0]  # probs: (C,)
        ax.bar(x_pos + (idx - 1) * width, probs, width=width, label=f"T={temp}")

    ax.set_xticks(x_pos, labels=classes)
    ax.set_ylim(0.0, 1.0)
    ax.set_ylabel("Probability")
    ax.set_title("Stable Softmax Probability Distribution by Temperature")
    ax.grid(axis="y", alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(save_path, dpi=120, bbox_inches="tight")
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    """Jupyter/Colab 환경과 CLI 모두 호환되는 인자 파서입니다."""
    parser = argparse.ArgumentParser(description="Ch02 L1-03: 수치 안정화 Softmax 실습")
    parser.add_argument("--epochs", type=int, default=1, help="검증 반복 횟수")
    parser.add_argument("--dry-run", action="store_true", help="빠른 스모크 검증 모드")
    args, _ = parser.parse_known_args()
    return args


def main() -> None:
    """오버플로우 재현·해결 비교와 이동 불변성 검증 후 그래프를 저장합니다."""
    args = parse_args()
    extreme_logits = np.array([[1000.0, 1001.0, 999.0]], dtype=np.float64)  # (1, 3)
    small_logits = np.array([[0.0, 1.0, -1.0]], dtype=np.float64)  # (1, 3)

    for _ in range(max(1, args.epochs)):
        naive_out = naive_softmax(extreme_logits)
        stable_out = stable_softmax(extreme_logits)
        shifted_ref = stable_softmax(small_logits)
        max_diff = float(np.max(np.abs(stable_out - shifted_ref)))

        print(f"Naive Softmax([1000, 1001, 999])  : {naive_out[0].tolist()}")
        print(f"Stable Softmax([1000, 1001, 999]) : {np.round(stable_out[0], 6).tolist()}")
        print(f"Shift-invariance diff vs [0,1,-1] : {max_diff:.2e} (sum={stable_out.sum():.6f})")

    demo_logits = np.array([2.5, 1.2, 0.4, -0.8], dtype=np.float64)  # (4,)
    out_path = get_output_dir() / "ch02_03_softmax_stability.png"
    plot_softmax_temperatures(demo_logits, out_path)
    print(f"Saved Softmax temperature plot -> {out_path}")


if __name__ == "__main__":
    main()
