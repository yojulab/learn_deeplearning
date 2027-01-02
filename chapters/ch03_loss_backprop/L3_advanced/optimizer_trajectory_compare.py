"""비등방성 손실 곡면 위에서 SGD vs Momentum vs AdamW 수렴 궤적 비교."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

# 스크립트 직접 실행 시에도 저장소 루트의 shared 패키지를 임포트하도록 sys.path 등록
_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import matplotlib

matplotlib.use("Agg", force=False)
import matplotlib.pyplot as plt
import numpy as np
import torch

from shared.config import DEFAULT_SEED, OUTPUT_DIR
from shared.utils import get_logger, save_and_maybe_show, set_seed, timer

logger = get_logger("ch03.optimizer_trajectory_compare")


def anisotropic_loss(w: torch.Tensor) -> torch.Tensor:
    """조건수(condition number)=100인 비등방성 손실 곡면 L(w) = 0.05*w0^2 + 5.0*w1^2.

    Args:
        w: 2차원 파라미터 텐서 ``(2,)``
    """
    return 0.05 * (w[0] ** 2) + 5.0 * (w[1] ** 2)


def run_optimizer_trace(
    opt_name: str,
    init_point: tuple[float, float],
    steps: int,
) -> dict[str, Any]:
    """단일 옵티마이저의 파라미터 궤적 및 손실 이력을 기록합니다."""
    w = torch.tensor(init_point, dtype=torch.float32, requires_grad=True)  # (2,)
    if opt_name == "SGD":
        optimizer: torch.optim.Optimizer = torch.optim.SGD([w], lr=0.18)
    elif opt_name == "Momentum":
        optimizer = torch.optim.SGD([w], lr=0.06, momentum=0.9)
    elif opt_name == "AdamW":
        optimizer = torch.optim.AdamW([w], lr=0.22, weight_decay=1e-2)
    else:
        raise ValueError(f"알 수 없는 옵티마이저: {opt_name}")

    coords: list[list[float]] = [w.detach().tolist()]
    losses: list[float] = [float(anisotropic_loss(w).item())]

    for _ in range(steps):
        optimizer.zero_grad()  # 이전 스텝의 기울기가 누적되지 않도록 초기화
        loss = anisotropic_loss(w)
        loss.backward()        # Autograd로 현재 위치의 기울기(grad) 계산
        optimizer.step()       # 옵티마이저 규칙(SGD/Momentum/AdamW)에 따라 w 갱신
        coords.append(w.detach().tolist())
        losses.append(float(anisotropic_loss(w).item()))

    return {
        "name": opt_name,
        "coords": coords,
        "losses": losses,
        "final_loss": losses[-1],
        "final_point": coords[-1],
    }


def plot_optimizer_comparison(traces: dict[str, dict[str, Any]], out_name: str) -> Path:
    """2D 등고선 궤적(좌)과 로그 스케일 손실 수렴 곡선(우)을 시각화합니다."""
    fig, axes = plt.subplots(1, 2, figsize=(11.4, 4.4))
    ax_contour, ax_loss = axes

    w0_grid = np.linspace(-4.5, 4.5, 160)
    w1_grid = np.linspace(-2.2, 2.2, 160)
    ww0, ww1 = np.meshgrid(w0_grid, w1_grid)
    zz = 0.05 * (ww0 ** 2) + 5.0 * (ww1 ** 2)
    levels = np.geomspace(0.02, 22.0, 14)
    ax_contour.contour(ww0, ww1, zz, levels=levels, cmap="Greys", alpha=0.75)

    colors = {"SGD": "tab:red", "Momentum": "tab:blue", "AdamW": "tab:green"}
    for name, trace in traces.items():
        pts = np.asarray(trace["coords"], dtype=np.float64)  # (T+1, 2)
        ax_contour.plot(
            pts[:, 0],
            pts[:, 1],
            marker="o",
            markersize=3,
            linewidth=1.6,
            color=colors.get(name, "black"),
            label=f"{name} (final={trace['final_loss']:.3e})",
        )
        steps = list(range(len(trace["losses"])))
        ax_loss.plot(
            steps,
            trace["losses"],
            linewidth=1.8,
            color=colors.get(name, "black"),
            label=name,
        )

    ax_contour.scatter([0.0], [0.0], marker="*", s=130, color="gold", edgecolor="black", zorder=5)
    ax_contour.set_title("Anisotropic Ravine Trajectory (0.05*x^2 + 5.0*y^2)")
    ax_contour.set_xlabel("w0 (flat axis)")
    ax_contour.set_ylabel("w1 (steep axis)")
    ax_contour.grid(alpha=0.25)
    ax_contour.legend(fontsize=8)

    ax_loss.set_yscale("log")
    ax_loss.set_title("Loss Convergence (Log Scale)")
    ax_loss.set_xlabel("Step")
    ax_loss.set_ylabel("L(w)")
    ax_loss.grid(True, which="both", alpha=0.3)
    ax_loss.legend(fontsize=8)

    fig.tight_layout()
    return save_and_maybe_show(fig, out_name)


def parse_args() -> argparse.Namespace:
    """CLI 인자를 파싱합니다."""
    parser = argparse.ArgumentParser(description="SGD vs Momentum vs AdamW 궤적 비교")
    parser.add_argument("--epochs", type=int, default=5, help="에폭 수 (총 스텝 = epochs * 10)")
    parser.add_argument("--dry-run", action="store_true", help="빠른 4스텝 검증 실행")
    return parser.parse_args()


def main() -> None:
    """3종 옵티마이저를 동일 초기점에서 실행하고 수렴 성능을 비교 저장합니다."""
    args = parse_args()
    set_seed(DEFAULT_SEED)
    steps = 4 if args.dry_run else max(5, args.epochs * 10)
    init_point = (-4.0, 1.8)

    traces: dict[str, dict[str, Any]] = {}
    with timer("optimizer_trajectory_compare") as stats:
        for opt_name in ("SGD", "Momentum", "AdamW"):
            trace = run_optimizer_trace(opt_name, init_point=init_point, steps=steps)
            traces[opt_name] = trace
            logger.info(
                "%s | steps=%d | final_loss=%.6e | final_w=%s",
                opt_name,
                steps,
                trace["final_loss"],
                [round(v, 4) for v in trace["final_point"]],
            )

    fig_path = plot_optimizer_comparison(traces, "ch03_l3_optimizer_trajectories.png")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    summary_path = OUTPUT_DIR / "ch03_l3_optimizer_summary.json"
    summary_payload = {
        "steps": steps,
        "elapsed_ms": stats["elapsed_ms"],
        "results": {
            k: {"final_loss": v["final_loss"], "final_point": v["final_point"]}
            for k, v in traces.items()
        },
    }
    summary_path.write_text(json.dumps(summary_payload, indent=2), encoding="utf-8")
    logger.info("궤적 이미지=%s, 요약=%s", fig_path, summary_path)


if __name__ == "__main__":
    main()
