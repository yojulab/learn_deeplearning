# %% [markdown]
# # 01. 단층 퍼셉트론(Single Perceptron)과 AND/OR 게이트 학습
#
# - **학습 목표**: 생물학적 뉴런을 모사한 단층 퍼셉트론의 수식 $y = \mathbb{I}(w^T x + b \ge 0)$을
#   NumPy로 직접 구현하고, AND/OR 논리 게이트 학습 및 결정 경계(Decision Boundary)를 시각화합니다.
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
    """실행 환경(__file__ 유무)에 맞춰 결과 이미지 저장 경로를 반환합니다."""
    base = (
        Path(__file__).resolve().parent / "outputs"
        if "__file__" in globals()
        else Path("outputs")
    )
    base.mkdir(parents=True, exist_ok=True)
    return base


# %% [markdown]
# ## 1. 단층 퍼셉트론 모델 정의
#
# 입력 텐서 $X \in \mathbb{R}^{B \times D}$에 대해 가중치 $w \in \mathbb{R}^{D}$와 편향 $b \in \mathbb{R}$로
# 선형 결합 $z = Xw + b$를 계산한 뒤, 계단 함수(Step Function)로 0 또는 1을 출력합니다.
# 오분류가 발생하면 퍼셉트론 학습 규칙 $\Delta w = \eta X^T (y - \hat{y})$로 갱신합니다.


# %%
class SinglePerceptron:
    """NumPy 기반 이진 분류 단층 퍼셉트론."""

    def __init__(self, input_dim: int, lr: float = 0.1) -> None:
        """가중치 벡터와 편향 스칼라를 0으로 초기화합니다."""
        self.weights: np.ndarray = np.zeros(input_dim, dtype=np.float64)  # w: (D,)
        self.bias: float = 0.0
        self.lr: float = lr
        self.error_history: list[int] = []

    def net_input(self, x: np.ndarray) -> np.ndarray:
        """선형 결합 z = X @ w + b를 계산합니다."""
        # x: (B, D), self.weights: (D,) -> z: (B,)
        return x @ self.weights + self.bias

    def predict(self, x: np.ndarray) -> np.ndarray:
        """계단 함수를 적용해 0 또는 1 예측 벡터를 반환합니다."""
        z = self.net_input(x)  # z: (B,)
        return (z >= 0.0).astype(np.int64)  # y_hat: (B,)

    def fit(self, x: np.ndarray, y: np.ndarray, epochs: int = 20) -> list[int]:
        """퍼셉트론 학습 규칙으로 가중치와 편향을 반복 갱신합니다."""
        self.error_history.clear()
        for _ in range(epochs):
            errors = 0
            for xi, target in zip(x, y):  # xi: (D,), target: ()
                xi_batch = xi[np.newaxis, :]  # predict가 2D 배치를 기대하므로 (1, D)로 차원 확장
                pred = int(self.predict(xi_batch)[0])
                # 오차(diff): +1이면 가중치를 입력 방향으로, -1이면 반대 방향으로 이동
                diff = int(target) - pred
                if diff != 0:
                    self.weights += self.lr * diff * xi  # self.weights: (D,)
                    self.bias += self.lr * diff
                    errors += 1
            self.error_history.append(errors)
            # 한 에폭 동안 오분류가 0건이면 선형 분리에 성공했으므로 조기 종료
            if errors == 0:
                break
        return self.error_history


# %% [markdown]
# ## 2. AND / OR 게이트 학습 및 결정 경계 시각화
#
# 2차원 진리표 입력 `X: (4, 2)`에 대해 AND 게이트와 OR 게이트를 각각 학습하고,
# 직선 결정 경계 $w_1 x_1 + w_2 x_2 + b = 0$이 두 클래스를 완벽히 분리함을 확인합니다.


# %%
def build_logic_gates() -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """AND, OR 논리 게이트 진리표 데이터를 생성합니다."""
    x = np.array([[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]], dtype=np.float64)  # x: (4, 2)
    targets = {
        "AND": np.array([0, 0, 0, 1], dtype=np.int64),  # y: (4,)
        "OR": np.array([0, 1, 1, 1], dtype=np.int64),  # y: (4,)
    }
    return x, targets


def plot_gate_boundaries(
    x: np.ndarray,
    results: dict[str, tuple[SinglePerceptron, np.ndarray]],
    save_path: Path,
) -> None:
    """AND 및 OR 게이트의 결정 경계와 데이터 포인트를 나란히 저장합니다."""
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.2))
    grid_vals = np.linspace(-0.3, 1.3, 120)
    gx1, gx2 = np.meshgrid(grid_vals, grid_vals)  # gx1, gx2: (120, 120)
    grid_points = np.c_[gx1.ravel(), gx2.ravel()]  # grid_points: (14400, 2)

    for ax, (gate_name, (model, y)) in zip(axes, results.items()):
        # 격자 전체를 예측해 클래스별 결정 영역(색상 배경)을 그립니다.
        zz = model.predict(grid_points).reshape(gx1.shape)  # zz: (120, 120)
        ax.contourf(
            gx1,
            gx2,
            zz,
            levels=[-0.5, 0.5, 1.5],
            colors=["#e8f1fa", "#fde8e4"],
            alpha=0.85,
        )
        for cls_val, marker, color in [(0, "o", "#1f77b4"), (1, "s", "#d62728")]:
            mask = y == cls_val
            ax.scatter(
                x[mask, 0],
                x[mask, 1],
                marker=marker,
                c=color,
                s=90,
                edgecolors="black",
                label=f"Class {cls_val}",
            )
        if abs(model.weights[1]) > 1e-8:
            x1_line = np.array([-0.25, 1.25])
            x2_line = -(model.weights[0] * x1_line + model.bias) / model.weights[1]
            ax.plot(x1_line, x2_line, "k--", linewidth=1.6, label="Boundary")
        ax.set_title(f"{gate_name} Gate (epochs={len(model.error_history)})")
        ax.set_xlabel("x1")
        ax.set_ylabel("x2")
        ax.set_xlim(-0.3, 1.3)
        ax.set_ylim(-0.3, 1.3)
        ax.grid(alpha=0.3)
        ax.legend(loc="upper left", fontsize=8)

    fig.suptitle("Single Perceptron Decision Boundaries (AND / OR)")
    fig.tight_layout()
    fig.savefig(save_path, dpi=120, bbox_inches="tight")
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    """Jupyter/Colab 환경과 CLI 모두 호환되는 인자 파서입니다."""
    parser = argparse.ArgumentParser(description="Ch01 L1-01: 단층 퍼셉트론 AND/OR 게이트")
    parser.add_argument("--epochs", type=int, default=20, help="최대 학습 에폭 수")
    parser.add_argument("--lr", type=float, default=0.1, help="학습률")
    parser.add_argument("--dry-run", action="store_true", help="빠른 스모크 검증 모드")
    args, _ = parser.parse_known_args()
    return args


def main() -> None:
    """AND/OR 게이트 학습을 수행하고 정확도와 결정 경계 이미지를 저장합니다."""
    args = parse_args()
    epochs = 2 if args.dry_run else max(1, args.epochs)
    x, targets = build_logic_gates()  # x: (4, 2)
    results: dict[str, tuple[SinglePerceptron, np.ndarray]] = {}

    for gate_name, y in targets.items():
        model = SinglePerceptron(input_dim=2, lr=args.lr)
        history = model.fit(x, y, epochs=epochs)
        preds = model.predict(x)  # preds: (4,)
        acc = float(np.mean(preds == y))
        print(
            f"[{gate_name}] acc={acc:.2f}, w={np.round(model.weights, 3).tolist()}, "
            f"b={model.bias:.3f}, error_history={history}"
        )
        results[gate_name] = (model, y)

    out_path = get_output_dir() / "ch01_01_and_or_perceptron.png"
    plot_gate_boundaries(x, results, out_path)
    print(f"Saved decision boundary plot -> {out_path}")


if __name__ == "__main__":
    main()
