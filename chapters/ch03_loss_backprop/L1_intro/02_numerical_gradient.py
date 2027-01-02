# %% [markdown]
# # Ch03 L1-02: 수치 미분 기반 1D/2D 경사하강법 궤적 시각화
#
# 중앙 차분(Central Difference) 수치 미분과 해석적 미분의 오차를 비교하고,
# 1차원 비볼록 함수와 2차원 비등방성 손실 곡면 위에서 경사하강법(GD) 궤적을 추적합니다.

# %%
from __future__ import annotations

import argparse
from collections.abc import Callable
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


def numerical_gradient_1d(fn: Callable[[float], float], x: float, h: float = 1e-5) -> float:
    """중앙 차분 (f(x+h) - f(x-h)) / (2h) 로 1D 수치 미분을 계산합니다."""
    # 전방 차분보다 2차 오차항이 상쇄되어 훨씬 정확한 기울기 근사를 제공
    return float((fn(x + h) - fn(x - h)) / (2.0 * h))


def numerical_gradient_nd(
    fn: Callable[[np.ndarray], float],
    params: np.ndarray,
    h: float = 1e-5,
) -> np.ndarray:
    """다변수 함수 f(w)에 대해 각 좌표축별 중앙 차분 기울기 벡터를 계산합니다.

    Args:
        fn: 스칼라 손실을 반환하는 목적 함수
        params: 파라미터 벡터 ``(D,)``
    """
    grad = np.zeros_like(params, dtype=np.float64)  # (D,)
    for i in range(params.size):
        orig = float(params[i])
        params[i] = orig + h
        fx_plus = float(fn(params))
        params[i] = orig - h
        fx_minus = float(fn(params))
        params[i] = orig  # 다음 좌표 계산을 위해 원래 값으로 반드시 복원
        grad[i] = (fx_plus - fx_minus) / (2.0 * h)
    return grad


def func_1d(x: float) -> float:
    """1D 테스트 목적 함수: f(x) = (x - 1.2)^2 + 0.6 * sin(2x)."""
    return float((x - 1.2) ** 2 + 0.6 * np.sin(2.0 * x))


def analytical_grad_1d(x: float) -> float:
    """1D 테스트 함수의 해석적 도함수: f'(x) = 2(x - 1.2) + 1.2 * cos(2x)."""
    return float(2.0 * (x - 1.2) + 1.2 * np.cos(2.0 * x))


def func_2d(w: np.ndarray) -> float:
    """2D 비등방성 타원형 손실 함수: L(w1, w2) = 0.5 * w1^2 + 4.0 * w2^2."""
    # w: (2,)
    return float(0.5 * (w[0] ** 2) + 4.0 * (w[1] ** 2))


# %%
def run_gd_1d(x0: float, lr: float, steps: int) -> tuple[np.ndarray, np.ndarray]:
    """1D 경사하강법 궤적(x_hist, loss_hist)을 반환합니다."""
    x = float(x0)
    xs = [x]
    losses = [func_1d(x)]
    for _ in range(steps):
        g_num = numerical_gradient_1d(func_1d, x)
        x -= lr * g_num
        xs.append(x)
        losses.append(func_1d(x))
    return np.asarray(xs, dtype=np.float64), np.asarray(losses, dtype=np.float64)


def run_gd_2d(w0: tuple[float, float], lr: float, steps: int) -> tuple[np.ndarray, np.ndarray]:
    """2D 경사하강법 궤적 path: (T+1, 2) 와 손실 이력을 반환합니다."""
    w = np.array(w0, dtype=np.float64)  # (2,)
    path = [w.copy()]
    losses = [func_2d(w)]
    for _ in range(steps):
        grad = numerical_gradient_nd(func_2d, w)  # (2,)
        w = w - lr * grad  # (2,)
        path.append(w.copy())
        losses.append(func_2d(w))
    return np.stack(path, axis=0), np.asarray(losses, dtype=np.float64)


def plot_trajectories(
    xs_1d: np.ndarray,
    losses_1d: np.ndarray,
    path_2d: np.ndarray,
    out_path: Path,
) -> None:
    """1D 곡선 위 GD 궤적과 2D 등고선 위 GD 궤적을 나란히 저장합니다."""
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.3))
    ax0, ax1 = axes

    grid_x = np.linspace(-2.5, 3.5, 240)
    grid_y = np.array([func_1d(float(val)) for val in grid_x])
    ax0.plot(grid_x, grid_y, color="steelblue", label="f(x)")
    ax0.plot(xs_1d, losses_1d, marker="o", color="crimson", markersize=4, label="GD Path")
    ax0.set_title("1D Numerical Gradient Descent")
    ax0.set_xlabel("x")
    ax0.set_ylabel("f(x)")
    ax0.grid(alpha=0.3)
    ax0.legend(fontsize=8)

    w1_grid = np.linspace(-4.2, 4.2, 120)
    w2_grid = np.linspace(-2.5, 2.5, 120)
    ww1, ww2 = np.meshgrid(w1_grid, w2_grid)
    zz = 0.5 * (ww1 ** 2) + 4.0 * (ww2 ** 2)
    ax1.contour(ww1, ww2, zz, levels=18, cmap="viridis")
    ax1.plot(
        path_2d[:, 0],
        path_2d[:, 1],
        marker="o",
        color="crimson",
        markersize=4,
        label="GD Trajectory",
    )
    ax1.scatter([0.0], [0.0], marker="*", s=120, color="gold", edgecolor="black", label="Minima")
    ax1.set_title("2D Anisotropic Contour & GD Path")
    ax1.set_xlabel("w1")
    ax1.set_ylabel("w2")
    ax1.grid(alpha=0.3)
    ax1.legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(out_path, dpi=110, bbox_inches="tight")
    plt.close(fig)


# %%
def parse_args() -> argparse.Namespace:
    """CLI 인자를 파싱합니다."""
    parser = argparse.ArgumentParser(description="수치 미분 기반 1D/2D 경사하강법")
    parser.add_argument("--epochs", type=int, default=8, help="경사하강법 스텝 배수 (스텝=epochs*2)")
    parser.add_argument("--dry-run", action="store_true", help="빠른 스모크 검증 실행")
    args, _ = parser.parse_known_args()
    return args


def main() -> None:
    """수치 미분 정확도 확인 및 1D/2D 경사하강법을 실행합니다."""
    args = parse_args()

    # 수치 미분 vs 해석적 미분 정밀도 확인
    test_x = -0.8
    g_num = numerical_gradient_1d(func_1d, test_x)
    g_ana = analytical_grad_1d(test_x)
    err = abs(g_num - g_ana)
    assert err < 1e-8, f"수치 미분 오차 초과: {err}"
    print(f"[미분 검증] x={test_x} | num={g_num:.8f}, ana={g_ana:.8f}, diff={err:.2e}")

    steps = 3 if args.dry_run else max(2, args.epochs * 2)
    xs_1d, losses_1d = run_gd_1d(x0=-2.0, lr=0.18, steps=steps)
    path_2d, losses_2d = run_gd_2d(w0=(-3.6, 1.8), lr=0.18, steps=steps)
    print(
        "[수렴 결과] "
        f"steps={steps} | "
        f"1D final f(x)={losses_1d[-1]:.4f}, 2D final L(w)={losses_2d[-1]:.4f}"
    )

    out_path = _resolve_output_dir() / "ch03_l1_numerical_gd.png"
    plot_trajectories(xs_1d, losses_1d, path_2d, out_path)
    print(f"[저장 완료] {out_path}")


if __name__ == "__main__":
    main()
