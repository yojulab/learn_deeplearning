# %% [markdown]
# # Ch03 L1-03: Chain Rule 기반 2층 MLP 역전파 수동 구현
#
# Autograd 없이 순수 NumPy 행렬 연산만으로 `Linear -> ReLU -> Linear -> Softmax Cross-Entropy`
# 순전파(Forward)와 연쇄 법칙(Chain Rule) 기반 역전파(Backward)를 구현해
# 비선형 나선(Spiral) 데이터를 분류합니다.

# %%
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

# 헤드리스(GUI 없는) 환경에서도 그래프를 PNG로 저장하기 위해 Agg 백엔드 사용
matplotlib.use("Agg", force=False)
import matplotlib.pyplot as plt
import numpy as np


def _resolve_output_dir() -> Path:
    """실행 환경에 맞는 산출물 저장 경로를 반환합니다."""
    if "__file__" in globals():
        out_dir = Path(__file__).resolve().parents[3] / "data" / "outputs"
    else:
        out_dir = Path("outputs")
    out_dir.mkdir(parents=True, exist_ok=True)
    return out_dir


def make_spiral_data(
    n_per_class: int = 80,
    num_classes: int = 3,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """외부 의존성 없이 2차원 나선형(Spiral) 다중 클래스 데이터를 생성합니다.

    Returns:
        X: 입력 좌표 배열 ``(N, 2)``
        y: 정수 클래스 레이블 ``(N,)``
    """
    rng = np.random.default_rng(seed)
    n_total = n_per_class * num_classes
    x_arr = np.zeros((n_total, 2), dtype=np.float64)  # (N, 2)
    y_arr = np.zeros((n_total,), dtype=np.int64)  # (N,)

    for cls in range(num_classes):
        idx = slice(cls * n_per_class, (cls + 1) * n_per_class)
        r = np.linspace(0.15, 1.0, n_per_class)
        theta = np.linspace(cls * 4.0, (cls + 1) * 4.0, n_per_class)
        theta += rng.normal(0.0, 0.22, size=n_per_class)
        x_arr[idx, 0] = r * np.sin(theta)
        x_arr[idx, 1] = r * np.cos(theta)
        y_arr[idx] = cls

    perm = rng.permutation(n_total)
    return x_arr[perm], y_arr[perm]


class ManualTwoLayerMLP:
    """Chain Rule 역전파를 수동으로 구현한 NumPy 2층 MLP 분류기."""

    def __init__(self, in_dim: int, hidden_dim: int, num_classes: int, seed: int = 42) -> None:
        rng = np.random.default_rng(seed)
        # He(Kaiming) 초기화: ReLU 활성화 함수에 적합한 분산 스케일링
        self.w1 = rng.normal(0.0, np.sqrt(2.0 / in_dim), size=(in_dim, hidden_dim))  # (D, H)
        self.b1 = np.zeros((1, hidden_dim), dtype=np.float64)  # (1, H)
        self.w2 = rng.normal(
            0.0, np.sqrt(2.0 / hidden_dim), size=(hidden_dim, num_classes)
        )  # (H, C)
        self.b2 = np.zeros((1, num_classes), dtype=np.float64)  # (1, C)

    def forward(self, x: np.ndarray) -> tuple[np.ndarray, dict[str, np.ndarray]]:
        """순전파를 수행하고 역전파에 필요한 중간 텐서를 캐시합니다.

        Args:
            x: 입력 배치 ``(B, D)``
        """
        z1 = x @ self.w1 + self.b1  # (B, H)
        a1 = np.maximum(0.0, z1)  # ReLU: (B, H)
        logits = a1 @ self.w2 + self.b2  # (B, C)
        cache = {"x": x, "z1": z1, "a1": a1, "logits": logits}
        return logits, cache

    @staticmethod
    def softmax_ce_loss_and_grad(
        logits: np.ndarray,
        targets: np.ndarray,
    ) -> tuple[float, np.ndarray]:
        """Softmax + Cross-Entropy 손실과 로짓 기울기 dL/dlogits를 반환합니다."""
        batch_size = logits.shape[0]
        shifted = logits - np.max(logits, axis=1, keepdims=True)  # (B, C)
        exp_scores = np.exp(shifted)  # (B, C)
        probs = exp_scores / np.sum(exp_scores, axis=1, keepdims=True)  # (B, C)

        nll = -np.log(np.clip(probs[np.arange(batch_size), targets], 1e-12, 1.0))  # (B,)
        loss = float(np.mean(nll))

        # 정답 클래스 위치의 확률에서만 1을 빼고 배치 크기 B로 나눠 평균 손실의 기울기 산출
        d_logits = probs.copy()  # (B, C)
        d_logits[np.arange(batch_size), targets] -= 1.0
        d_logits /= float(batch_size)
        return loss, d_logits

    def backward(
        self,
        cache: dict[str, np.ndarray],
        d_logits: np.ndarray,
    ) -> dict[str, np.ndarray]:
        """Chain Rule로 파라미터별 기울기를 수동 계산합니다."""
        x = cache["x"]  # (B, D)
        z1 = cache["z1"]  # (B, H)
        a1 = cache["a1"]  # (B, H)

        # 2층 기울기: dL/dW2 = a1^T @ d_logits
        dw2 = a1.T @ d_logits  # (H, C)
        db2 = np.sum(d_logits, axis=0, keepdims=True)  # (1, C)

        # 은닉층으로 역전파 및 ReLU 국소 미분 곱하기
        da1 = d_logits @ self.w2.T  # (B, H)
        dz1 = da1 * (z1 > 0.0)  # (B, H)

        # 1층 기울기
        dw1 = x.T @ dz1  # (D, H)
        db1 = np.sum(dz1, axis=0, keepdims=True)  # (1, H)
        dx = dz1 @ self.w1.T  # (B, D)

        return {"w1": dw1, "b1": db1, "w2": dw2, "b2": db2, "x": dx}

    def step(self, grads: dict[str, np.ndarray], lr: float) -> None:
        """SGD 파라미터 업데이트를 수행합니다."""
        self.w1 -= lr * grads["w1"]
        self.b1 -= lr * grads["b1"]
        self.w2 -= lr * grads["w2"]
        self.b2 -= lr * grads["b2"]

    def predict(self, x: np.ndarray) -> np.ndarray:
        """배치 입력 x ``(B, D)``에 대한 예측 클래스 인덱스 ``(B,)``를 반환합니다."""
        logits, _ = self.forward(x)
        return np.argmax(logits, axis=1)


# %%
def plot_decision_boundary(
    model: ManualTwoLayerMLP,
    x_data: np.ndarray,
    y_data: np.ndarray,
    losses: list[float],
    out_path: Path,
) -> None:
    """학습된 결정 경계와 손실 곡선을 시각화해 저장합니다."""
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.3))
    ax0, ax1 = axes

    x_min, x_max = x_data[:, 0].min() - 0.25, x_data[:, 0].max() + 0.25
    y_min, y_max = x_data[:, 1].min() - 0.25, x_data[:, 1].max() + 0.25
    xx, yy = np.meshgrid(np.linspace(x_min, x_max, 140), np.linspace(y_min, y_max, 140))
    grid = np.stack([xx.ravel(), yy.ravel()], axis=1)  # (M, 2)
    zz = model.predict(grid).reshape(xx.shape)

    ax0.contourf(xx, yy, zz, cmap="RdYlBu", alpha=0.55)
    ax0.scatter(x_data[:, 0], x_data[:, 1], c=y_data, cmap="RdYlBu", s=18, edgecolor="black")
    ax0.set_title("2-Layer Manual Backprop Decision Boundary")
    ax0.set_xlabel("x1")
    ax0.set_ylabel("x2")

    ax1.plot(range(1, len(losses) + 1), losses, color="tab:blue")
    ax1.set_title("Training Loss (Manual Chain Rule)")
    ax1.set_xlabel("Step")
    ax1.set_ylabel("Cross-Entropy Loss")
    ax1.grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(out_path, dpi=110, bbox_inches="tight")
    plt.close(fig)


# %%
def parse_args() -> argparse.Namespace:
    """CLI 인자를 파싱합니다."""
    parser = argparse.ArgumentParser(description="Chain Rule 기반 2층 MLP 역전파 수동 구현")
    parser.add_argument("--epochs", type=int, default=5, help="에폭 수 (1에폭=40 스텝)")
    parser.add_argument("--dry-run", action="store_true", help="빠른 스모크 검증 실행")
    args, _ = parser.parse_known_args()
    return args


def main() -> None:
    """합성 나선형 데이터로 2층 MLP 수동 역전파 학습을 수행합니다."""
    args = parse_args()
    x_data, y_data = make_spiral_data(n_per_class=80, num_classes=3, seed=42)
    model = ManualTwoLayerMLP(in_dim=2, hidden_dim=48, num_classes=3, seed=42)

    steps_per_epoch = 2 if args.dry_run else 40
    total_epochs = 1 if args.dry_run else max(1, args.epochs)
    loss_history: list[float] = []

    for epoch in range(1, total_epochs + 1):
        for _ in range(steps_per_epoch):
            logits, cache = model.forward(x_data)
            loss, d_logits = model.softmax_ce_loss_and_grad(logits, y_data)
            grads = model.backward(cache, d_logits)
            model.step(grads, lr=0.45)
            loss_history.append(loss)
        acc = float(np.mean(model.predict(x_data) == y_data))
        print(f"[Epoch {epoch}/{total_epochs}] loss={loss_history[-1]:.4f}, acc={acc:.4f}")

    out_path = _resolve_output_dir() / "ch03_l1_manual_backprop.png"
    plot_decision_boundary(model, x_data, y_data, loss_history, out_path)
    print(f"[저장 완료] {out_path}")


if __name__ == "__main__":
    main()
