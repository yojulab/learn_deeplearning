# %% [markdown]
# # 02. XOR 선형 분리 불가 한계와 2층 은닉층(NAND + OR → AND) 해결
#
# - **학습 목표**: 단층 퍼셉트론이 XOR 문제를 단일 직선으로 분리할 수 없음을 확인하고,
#   은닉층에서 `NAND`와 `OR` 특징으로 비선형 변환한 뒤 출력층 `AND`로 결합해 해결하는 원리를 익힙니다.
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
    """결과 그래프를 저장할 outputs 디렉터리를 반환합니다."""
    base = (
        Path(__file__).resolve().parent / "outputs"
        if "__file__" in globals()
        else Path("outputs")
    )
    base.mkdir(parents=True, exist_ok=True)
    return base


def step_activation(z: np.ndarray) -> np.ndarray:
    """계단 활성화 함수: z >= 0이면 1, 아니면 0을 반환합니다."""
    return (z >= 0.0).astype(np.int64)


# %% [markdown]
# ## 1. 단층 퍼셉트론의 XOR 한계 실험
#
# XOR 진리표 `{(0,0)->0, (0,1)->1, (1,0)->1, (1,1)->0}`은 2차원 평면에서
# 대각선 쌍이 같은 클래스를 가지므로 어떠한 단일 직선으로도 100% 분류할 수 없습니다.


# %%
def train_single_perceptron_on_xor(
    x: np.ndarray,
    y: np.ndarray,
    epochs: int,
) -> tuple[np.ndarray, float, float]:
    """단층 퍼셉트론으로 XOR 학습을 시도하고 최종 가중치·편향·최고 정확도를 반환합니다."""
    weights = np.zeros(2, dtype=np.float64)  # weights: (2,)
    bias = 0.0
    best_acc = 0.0
    lr = 0.1

    for _ in range(epochs):
        for xi, target in zip(x, y):  # xi: (2,)
            pred = int((xi @ weights + bias) >= 0.0)
            diff = int(target) - pred
            weights += lr * diff * xi
            bias += lr * diff
        acc = float(np.mean(step_activation(x @ weights + bias) == y))
        best_acc = max(best_acc, acc)
    return weights, bias, best_acc


# %% [markdown]
# ## 2. 2층 퍼셉트론(NAND + OR → AND) 구성
#
# - 은닉 뉴런 1 (`NAND`): $w_1 = [-0.5, -0.5], b_1 = 0.7$
# - 은닉 뉴런 2 (`OR`): $w_2 = [0.5, 0.5], b_2 = -0.2$
# - 출력 뉴런 (`AND`): $w_{out} = [0.5, 0.5], b_{out} = -0.7$
#
# 은닉층 출력 $H \in \mathbb{R}^{B \times 2}$ 공간에서는
# `(0, 0)`과 `(1, 1)`이 각각 `(1, 0)`, `(0, 1)`로 매핑되고,
# XOR 정답 `1`인 `(0, 1)`과 `(1, 0)`이 모두 `(1, 1)`로 모여 단일 직선으로 분리 가능해집니다.


# %%
def forward_xor_two_layer(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """NAND + OR 은닉층과 AND 출력층 결합으로 XOR 순전파를 수행합니다."""
    # x: (B, 2), w_hidden: (2, 2), b_hidden: (2,)
    w_hidden = np.array([[-0.5, 0.5], [-0.5, 0.5]], dtype=np.float64)
    b_hidden = np.array([0.7, -0.2], dtype=np.float64)
    h_pre = x @ w_hidden + b_hidden  # h_pre: (B, 2)
    h = step_activation(h_pre).astype(np.float64)  # h: (B, 2) -> [NAND, OR]

    # w_out: (2, 1), b_out: (1,)
    w_out = np.array([[0.5], [0.5]], dtype=np.float64)
    b_out = np.array([-0.7], dtype=np.float64)
    out_pre = h @ w_out + b_out  # out_pre: (B, 1)
    y_hat = step_activation(out_pre).ravel()  # y_hat: (B,)
    return h, y_hat


def plot_xor_comparison(
    x: np.ndarray,
    y_xor: np.ndarray,
    single_w: np.ndarray,
    single_b: float,
    hidden_pts: np.ndarray,
    save_path: Path,
) -> None:
    """단층 실패, 은닉 공간 선형 분리, 2층 비선형 결정 영역을 3패널로 시각화합니다."""
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.1))
    grid_vals = np.linspace(-0.25, 1.25, 140)
    gx1, gx2 = np.meshgrid(grid_vals, grid_vals)
    grid_pts = np.c_[gx1.ravel(), gx2.ravel()]  # grid_pts: (19600, 2)

    # Panel 1: 단층 퍼셉트론 한계 (어떤 단일 직선으로도 XOR 대각선 쌍을 분리할 수 없음)
    zz_single = step_activation(grid_pts @ single_w + single_b).reshape(gx1.shape)
    axes[0].contourf(
        gx1,
        gx2,
        zz_single,
        levels=[-0.5, 0.5, 1.5],
        colors=["#e8f1fa", "#fde8e4"],
        alpha=0.8,
    )
    for cls_val, marker, color in [(0, "o", "#1f77b4"), (1, "s", "#d62728")]:
        mask = y_xor == cls_val
        axes[0].scatter(x[mask, 0], x[mask, 1], marker=marker, c=color, s=85, edgecolors="k")
    axes[0].set_title("1. Single Layer (Linear Limit)")
    axes[0].set_xlabel("x1")
    axes[0].set_ylabel("x2")

    # Panel 2: 은닉층 변환 공간 (h_NAND, h_OR)
    for cls_val, marker, color in [(0, "o", "#1f77b4"), (1, "s", "#d62728")]:
        mask = y_xor == cls_val
        axes[1].scatter(
            hidden_pts[mask, 0],
            hidden_pts[mask, 1],
            marker=marker,
            c=color,
            s=95,
            edgecolors="k",
            label=f"XOR={cls_val}",
        )
    hx = np.linspace(-0.2, 1.2, 50)
    hy = 1.4 - hx  # 0.5*h1 + 0.5*h2 - 0.7 = 0 -> h2 = 1.4 - h1
    axes[1].plot(hx, hy, "k--", linewidth=1.6, label="AND Boundary")
    axes[1].set_title("2. Hidden Space (NAND, OR)")
    axes[1].set_xlabel("h1 (NAND)")
    axes[1].set_ylabel("h2 (OR)")
    axes[1].set_xlim(-0.2, 1.25)
    axes[1].set_ylim(-0.2, 1.25)
    axes[1].legend(fontsize=8)

    # Panel 3: 2층 MLP 비선형 결정 영역
    _, zz_two = forward_xor_two_layer(grid_pts)
    axes[2].contourf(
        gx1,
        gx2,
        zz_two.reshape(gx1.shape),
        levels=[-0.5, 0.5, 1.5],
        colors=["#e8f1fa", "#fde8e4"],
        alpha=0.85,
    )
    for cls_val, marker, color in [(0, "o", "#1f77b4"), (1, "s", "#d62728")]:
        mask = y_xor == cls_val
        axes[2].scatter(x[mask, 0], x[mask, 1], marker=marker, c=color, s=85, edgecolors="k")
    axes[2].set_title("3. Two-Layer MLP (Solved)")
    axes[2].set_xlabel("x1")
    axes[2].set_ylabel("x2")

    for ax in axes:
        ax.grid(alpha=0.3)
    fig.suptitle("XOR Linear Inseparability & Hidden-Layer Resolution")
    fig.tight_layout()
    fig.savefig(save_path, dpi=120, bbox_inches="tight")
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    """Jupyter/Colab 환경과 CLI 모두 호환되는 인자 파서입니다."""
    parser = argparse.ArgumentParser(description="Ch01 L1-02: XOR 선형 분리 불가 및 2층 해결")
    parser.add_argument("--epochs", type=int, default=20, help="단층 퍼셉트론 시도 에폭 수")
    parser.add_argument("--dry-run", action="store_true", help="빠른 스모크 검증 모드")
    args, _ = parser.parse_known_args()
    return args


def main() -> None:
    """단층 한계와 2층 해결 결과를 출력하고 시각화 파일을 저장합니다."""
    args = parse_args()
    epochs = 2 if args.dry_run else max(1, args.epochs)
    x = np.array([[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]], dtype=np.float64)  # x: (4, 2)
    y_xor = np.array([0, 1, 1, 0], dtype=np.int64)  # y_xor: (4,)

    single_w, single_b, single_best_acc = train_single_perceptron_on_xor(x, y_xor, epochs=epochs)
    hidden_pts, y_two = forward_xor_two_layer(x)  # hidden_pts: (4, 2), y_two: (4,)
    two_acc = float(np.mean(y_two == y_xor))

    print(f"[Single Perceptron XOR] best_acc={single_best_acc:.2f} (cannot reach 1.00)")
    print(f"[Two-Layer NAND+OR->AND] acc={two_acc:.2f}, preds={y_two.tolist()}")
    for row_x, row_h, row_y in zip(x, hidden_pts, y_two):
        print(
            f"  input={row_x.astype(int).tolist()} -> "
            f"hidden={row_h.astype(int).tolist()} -> out={row_y}"
        )

    out_path = get_output_dir() / "ch01_02_xor_solution.png"
    plot_xor_comparison(x, y_xor, single_w, single_b, hidden_pts, out_path)
    print(f"Saved XOR comparison plot -> {out_path}")


if __name__ == "__main__":
    main()
