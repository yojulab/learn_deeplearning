# %% [markdown]
# # Ch03 L1-01: MSE vs Cross-Entropy 손실 함수 비교 및 시각화
#
# 분류 문제에서 왜 MSE(Mean Squared Error) 대신 Cross-Entropy(교차 엔트로피)를 사용하는지
# NumPy 수식 구현과 PyTorch `Autograd` 검증, 그리고 기울기 포화(Gradient Saturation) 시각화로 확인합니다.

# %%
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

# 헤드리스(GUI 없는) 환경에서도 그래프를 PNG로 저장하기 위해 Agg 백엔드 사용
matplotlib.use("Agg", force=False)
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F


def _resolve_output_dir() -> Path:
    """실행 환경(로컬 저장소 vs Colab)에 맞는 출력 디렉터리를 반환합니다."""
    if "__file__" in globals():
        repo_root = Path(__file__).resolve().parents[3]
        out_dir = repo_root / "data" / "outputs"
    else:
        out_dir = Path("outputs")
    out_dir.mkdir(parents=True, exist_ok=True)
    return out_dir


def sigmoid_np(z: np.ndarray) -> np.ndarray:
    """수치 안정성을 고려한 NumPy 시그모이드 함수."""
    clipped = np.clip(z, -60.0, 60.0)
    return 1.0 / (1.0 + np.exp(-clipped))


def binary_losses_and_grads_np(
    logits: np.ndarray,
    targets: np.ndarray,
) -> dict[str, np.ndarray]:
    """이진 분류 로짓 z에 대해 MSE와 BCE 손실 및 해석적 기울기(dL/dz)를 계산합니다.

    Args:
        logits: 모델 출력 로짓 배열 ``(N,)``
        targets: 정답 이진 레이블 배열 ``(N,)`` (0 또는 1)
    """
    # probs: (N,)
    probs = sigmoid_np(logits)
    # 로그 확률 계산 시 log(0) -> -inf 발산을 막기 위해 [eps, 1-eps] 범위로 안전하게 클리핑
    eps = 1e-7
    probs_safe = np.clip(probs, eps, 1.0 - eps)

    # MSE: L = (p - y)^2 -> dL/dz = 2 * (p - y) * p * (1 - p)
    # p가 0이나 1에 가까우면 p*(1-p)가 0에 수렴해 크게 틀려도 학습이 느려짐(기울기 소실)
    mse_loss = (probs - targets) ** 2
    mse_grad = 2.0 * (probs - targets) * probs * (1.0 - probs)

    # BCE: L = -(y * log(p) + (1 - y) * log(1 - p)) -> dL/dz = p - y
    # 기울기가 오차(p - y)에 정비례하므로 크게 틀릴수록 강하게 가중치를 수정함
    bce_loss = -(
        targets * np.log(probs_safe) + (1.0 - targets) * np.log(1.0 - probs_safe)
    )
    bce_grad = probs - targets

    return {
        "probs": probs,
        "mse_loss": mse_loss,
        "mse_grad": mse_grad,
        "bce_loss": bce_loss,
        "bce_grad": bce_grad,
    }


def softmax_cross_entropy_np(logits: np.ndarray, targets: np.ndarray) -> float:
    """Log-Sum-Exp 트릭 기반 다중 클래스 Cross-Entropy 평균 손실을 계산합니다.

    Args:
        logits: 클래스 로짓 텐서 ``(B, C)``
        targets: 정수 클래스 인덱스 배열 ``(B,)``
    """
    # shifted: (B, C)
    shifted = logits - np.max(logits, axis=1, keepdims=True)
    log_sum_exp = np.log(np.sum(np.exp(shifted), axis=1, keepdims=True))
    log_probs = shifted - log_sum_exp  # (B, C)
    batch_idx = np.arange(logits.shape[0])
    nll = -log_probs[batch_idx, targets]  # (B,)
    return float(np.mean(nll))


def verify_with_pytorch() -> None:
    """NumPy 손실/기울기 계산 결과를 PyTorch Autograd와 대조 검증합니다."""
    # 이진 로짓 비교: z_np: (4,), y_np: (4,)
    z_np = np.array([-3.0, -0.5, 0.8, 2.5], dtype=np.float64)
    y_np = np.array([1.0, 1.0, 0.0, 0.0], dtype=np.float64)
    np_res = binary_losses_and_grads_np(z_np, y_np)

    z_t = torch.tensor(z_np, dtype=torch.float64, requires_grad=True)  # (4,)
    y_t = torch.tensor(y_np, dtype=torch.float64)  # (4,)
    mse_t = F.mse_loss(torch.sigmoid(z_t), y_t, reduction="sum")
    (mse_grad_t,) = torch.autograd.grad(mse_t, z_t)

    bce_t = F.binary_cross_entropy_with_logits(z_t, y_t, reduction="sum")
    (bce_grad_t,) = torch.autograd.grad(bce_t, z_t)

    assert np.allclose(np_res["mse_grad"], mse_grad_t.detach().numpy(), atol=1e-6)
    assert np.allclose(np_res["bce_grad"], bce_grad_t.detach().numpy(), atol=1e-6)

    # 다중 클래스 Softmax CE 비교: multi_logits: (3, 4), multi_targets: (3,)
    # float64(배정밀도)로 계산해 NumPy와 PyTorch Autograd 간 반올림 오차를 최소화
    rng = np.random.default_rng(42)
    multi_logits = rng.normal(0.0, 2.0, size=(3, 4))
    multi_targets = np.array([0, 2, 3], dtype=np.int64)
    ce_np = softmax_cross_entropy_np(multi_logits, multi_targets)
    ce_pt = float(
        F.cross_entropy(
            torch.tensor(multi_logits, dtype=torch.float64),
            torch.tensor(multi_targets, dtype=torch.long),
        ).item()
    )
    assert np.isclose(ce_np, ce_pt, atol=1e-7)
    print(f"[검증 통과] MSE/BCE grad max diff=0, Multi-CE={ce_pt:.6f}")


# %%
def simulate_bad_init_convergence(epochs: int, lr: float = 0.8) -> dict[str, list[float]]:
    """잘못된 초기 로짓(z=-4.0, 정답 y=1.0)에서 MSE vs BCE 수렴 속도를 비교합니다."""
    z_mse = -4.0
    z_bce = -4.0
    target = np.array([1.0], dtype=np.float64)
    history: dict[str, list[float]] = {"mse_loss": [], "bce_loss": [], "p_mse": [], "p_bce": []}

    for _ in range(epochs):
        res_mse = binary_losses_and_grads_np(np.array([z_mse]), target)
        res_bce = binary_losses_and_grads_np(np.array([z_bce]), target)

        history["mse_loss"].append(float(res_mse["mse_loss"][0]))
        history["bce_loss"].append(float(res_bce["bce_loss"][0]))
        history["p_mse"].append(float(res_mse["probs"][0]))
        history["p_bce"].append(float(res_bce["probs"][0]))

        z_mse -= lr * float(res_mse["mse_grad"][0])
        z_bce -= lr * float(res_bce["bce_grad"][0])

    return history


def plot_comparison(history: dict[str, list[float]], out_path: Path) -> None:
    """로짓 대비 손실/기울기 곡선과 에폭별 수렴 곡선을 그려 저장합니다."""
    z_grid = np.linspace(-6.0, 6.0, 241)  # (241,)
    y_ones = np.ones_like(z_grid)  # (241,)
    grid_res = binary_losses_and_grads_np(z_grid, y_ones)

    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.2))
    ax0, ax1 = axes

    ax0.plot(z_grid, grid_res["mse_loss"], label="MSE Loss", linestyle="--")
    ax0.plot(z_grid, np.abs(grid_res["mse_grad"]), label="|dMSE/dz|", color="tab:orange")
    ax0.plot(z_grid, grid_res["bce_loss"], label="BCE Loss", linestyle="-.")
    ax0.plot(z_grid, np.abs(grid_res["bce_grad"]), label="|dBCE/dz|", color="tab:green")
    ax0.set_title("Target y=1: Loss & Gradient Magnitude vs Logit z")
    ax0.set_xlabel("Logit z")
    ax0.set_ylabel("Value")
    ax0.set_ylim(0.0, 4.5)
    ax0.grid(alpha=0.3)
    ax0.legend(fontsize=8)

    steps = list(range(1, len(history["mse_loss"]) + 1))
    ax1.plot(steps, history["p_mse"], marker="o", label="Prob (MSE update)")
    ax1.plot(steps, history["p_bce"], marker="s", label="Prob (BCE update)")
    ax1.axhline(1.0, color="gray", linestyle=":", label="Target y=1")
    ax1.set_title("Recovery from Bad Init (z0=-4.0)")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Predicted Probability")
    ax1.set_ylim(-0.05, 1.08)
    ax1.grid(alpha=0.3)
    ax1.legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(out_path, dpi=110, bbox_inches="tight")
    plt.close(fig)


# %%
def parse_args() -> argparse.Namespace:
    """CLI 인자를 파싱합니다 (Colab 환경 호환)."""
    parser = argparse.ArgumentParser(description="MSE vs Cross-Entropy 손실 함수 비교")
    parser.add_argument("--epochs", type=int, default=8, help="수렴 비교 시뮬레이션 에폭 수")
    parser.add_argument("--dry-run", action="store_true", help="빠른 스모크 검증 모드")
    args, _ = parser.parse_known_args()
    return args


def main() -> None:
    """검증 및 시각화 파이프라인을 실행합니다."""
    args = parse_args()
    verify_with_pytorch()

    epochs = 2 if args.dry_run else max(2, args.epochs)
    history = simulate_bad_init_convergence(epochs=epochs, lr=0.8)
    print(
        "[수렴 비교] "
        f"epochs={epochs} | "
        f"최종 확률 MSE={history['p_mse'][-1]:.4f}, BCE={history['p_bce'][-1]:.4f}"
    )

    out_path = _resolve_output_dir() / "ch03_l1_mse_vs_ce.png"
    plot_comparison(history, out_path)
    print(f"[저장 완료] {out_path}")


if __name__ == "__main__":
    main()
