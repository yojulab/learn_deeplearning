# %% [markdown]
# # 03. 행렬 곱 기반 2층 MLP 순전파와 텐서 Shape 추적
#
# - **학습 목표**: 미니배치 행렬 곱 `X @ W1 + b1`을 통해 `(B, D_in) -> (B, H) -> (B, C)` 차원 변화를
#   직접 추적하고, 레이어별 파라미터 수와 출력 분포를 확인합니다.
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
# ## 1. He 초기화 기반 2층 MLP 파라미터 생성 및 순전파
#
# - 입력 `x: (B, D_in)`
# - 은닉 선형 변환 `z1 = x @ W1 + b1` (`W1: (D_in, H)`, `b1: (H,)` → `z1: (B, H)`)
# - ReLU 활성화 `a1 = np.maximum(0.0, z1)` (`a1: (B, H)`)
# - 출력 로짓 `logits = a1 @ W2 + b2` (`W2: (H, C)`, `b2: (C,)` → `logits: (B, C)`)


# %%
def init_two_layer_params(
    d_in: int,
    hidden_dim: int,
    num_classes: int,
    seed: int = 42,
) -> dict[str, np.ndarray]:
    """ReLU 은닉층에 적합한 He 초기화 파라미터 딕셔너리를 생성합니다."""
    rng = np.random.default_rng(seed)  # 난수 시드 고정으로 초기화 결과 재현
    # He 초기화 표준편차 sqrt(2 / d_in): ReLU 통과 후 분산이 급격히 줄어드는 현상을 완화
    w1 = rng.normal(0.0, np.sqrt(2.0 / d_in), size=(d_in, hidden_dim)).astype(
        np.float32
    )  # w1: (D_in, H)
    b1 = np.zeros((hidden_dim,), dtype=np.float32)  # b1: (H,)
    w2 = rng.normal(0.0, np.sqrt(2.0 / hidden_dim), size=(hidden_dim, num_classes)).astype(
        np.float32
    )  # w2: (H, C)
    b2 = np.zeros((num_classes,), dtype=np.float32)  # b2: (C,)
    return {"W1": w1, "b1": b1, "W2": w2, "b2": b2}


def forward_two_layer_mlp(
    x: np.ndarray,
    params: dict[str, np.ndarray],
    verbose: bool = True,
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """배치 입력에 대해 2층 MLP 순전파를 수행하고 중간 텐서를 반환합니다."""
    w1, b1 = params["W1"], params["b1"]
    w2, b2 = params["W2"], params["b2"]

    z1 = x @ w1 + b1  # x: (B, D_in), w1: (D_in, H) -> z1: (B, H)
    a1 = np.maximum(0.0, z1)  # a1: (B, H)
    logits = a1 @ w2 + b2  # a1: (B, H), w2: (H, C) -> logits: (B, C)

    if verbose:
        print(
            f"Forward Trace | x={x.shape} -> z1={z1.shape} "
            f"-> a1={a1.shape} -> logits={logits.shape}"
        )

    cache = {"z1": z1, "a1": a1, "logits": logits}
    return logits, cache


# %% [markdown]
# ## 2. 배치 크기별 Shape 검증 및 중간 활성값 분포 시각화
#
# 단일 샘플 `(1, 784)`과 미니배치 `(16, 784)`, `(64, 784)`를 통과시키며
# 가중치 크기는 배치 크기 `B`와 무관하게 고정됨을 확인합니다.


# %%
def plot_forward_distributions(cache: dict[str, np.ndarray], save_path: Path) -> None:
    """은닉층 활성값(a1)과 출력 로짓(logits)의 히스토그램을 저장합니다."""
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.8))
    axes[0].hist(cache["a1"].ravel(), bins=30, color="#2ca02c", alpha=0.8)
    axes[0].set_title("Hidden ReLU Activation (a1)")
    axes[0].set_xlabel("Value")
    axes[0].set_ylabel("Count")
    axes[0].grid(alpha=0.3)

    axes[1].hist(cache["logits"].ravel(), bins=30, color="#1f77b4", alpha=0.8)
    axes[1].set_title("Output Logits Distribution")
    axes[1].set_xlabel("Logit")
    axes[1].set_ylabel("Count")
    axes[1].grid(alpha=0.3)

    fig.suptitle("Two-Layer NumPy MLP Forward Distributions")
    fig.tight_layout()
    fig.savefig(save_path, dpi=120, bbox_inches="tight")
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    """Jupyter/Colab 환경과 CLI 모두 호환되는 인자 파서입니다."""
    parser = argparse.ArgumentParser(description="Ch01 L1-03: 2층 NumPy MLP 순전파 Shape 추적")
    parser.add_argument("--epochs", type=int, default=1, help="순전파 반복 확인 횟수")
    parser.add_argument("--batch-size", type=int, default=16, help="시각화용 배치 크기 B")
    parser.add_argument("--dry-run", action="store_true", help="빠른 스모크 검증 모드")
    args, _ = parser.parse_known_args()
    return args


def main() -> None:
    """다양한 배치 크기에 대해 2층 MLP 순전파 Shape과 파라미터 수를 출력합니다."""
    args = parse_args()
    d_in, hidden_dim, num_classes = 784, 128, 10
    params = init_two_layer_params(
        d_in=d_in, hidden_dim=hidden_dim, num_classes=num_classes, seed=42
    )
    total_params = sum(arr.size for arr in params.values())
    print(f"Total parameters: {total_params:,} (D_in={d_in}, H={hidden_dim}, C={num_classes})")

    rng = np.random.default_rng(42)
    batch_sizes = [args.batch_size] if args.dry_run else [1, args.batch_size, 64]
    last_cache: dict[str, np.ndarray] = {}

    for _ in range(max(1, args.epochs)):
        for bs in batch_sizes:
            # dtype float32는 딥러닝 표준 정밀도(메모리·속도 균형)
            x_batch = rng.normal(0.0, 1.0, size=(bs, d_in)).astype(np.float32)  # (B, 784)
            logits, last_cache = forward_two_layer_mlp(x_batch, params, verbose=True)
            assert logits.shape == (bs, num_classes)

    out_path = get_output_dir() / "ch01_03_mlp_forward_shapes.png"
    plot_forward_distributions(last_cache, out_path)
    print(f"Saved forward distribution plot -> {out_path}")


if __name__ == "__main__":
    main()
