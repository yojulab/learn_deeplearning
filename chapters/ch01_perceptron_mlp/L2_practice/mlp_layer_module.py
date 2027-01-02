"""Ch01 L2-01: LinearLayer와 MLPSequential 모듈화 및 배치 단위 순전파 실습."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Protocol

import matplotlib

matplotlib.use("Agg", force=False)
import matplotlib.pyplot as plt
import numpy as np

# 스크립트 직접 실행 시에도 저장소 루트의 shared 패키지를 임포트하도록 sys.path 등록
_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from shared.config import DEFAULT_SEED, OUTPUT_DIR, ensure_output_dirs
from shared.metrics import compute_classification_metrics
from shared.utils import get_logger, make_synthetic_mnist, save_and_maybe_show, set_seed, timer

logger = get_logger("ch01.mlp_layer_module")


class LayerProtocol(Protocol):
    """순전파 계층이 구현해야 하는 공통 인터페이스."""

    name: str

    def forward(self, x: np.ndarray) -> np.ndarray:
        """입력 텐서 x를 받아 변환된 출력 텐서를 반환합니다."""
        ...

    def num_params(self) -> int:
        """학습 가능한 파라미터 개수를 반환합니다."""
        ...


class LinearLayer:
    """He/Xavier 초기화와 Shape 검증을 포함한 NumPy 선형 계층."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        name: str = "Linear",
        seed: int = DEFAULT_SEED,
    ) -> None:
        """가중치 (D_in, D_out)와 편향 (D_out,)을 초기화합니다."""
        if in_features <= 0 or out_features <= 0:
            raise ValueError(
                f"Feature dimensions must be positive, got ({in_features}, {out_features})"
            )
        self.in_features = in_features
        self.out_features = out_features
        self.name = name

        rng = np.random.default_rng(seed)
        scale = np.sqrt(2.0 / in_features)
        self.weight = rng.normal(0.0, scale, size=(in_features, out_features)).astype(
            np.float32
        )  # weight: (D_in, D_out)
        self.bias = np.zeros((out_features,), dtype=np.float32)  # bias: (D_out,)

    def forward(self, x: np.ndarray) -> np.ndarray:
        """2D 배치 입력 x: (B, D_in)에 대해 y = x @ W + b -> (B, D_out)를 계산합니다."""
        if x.ndim != 2 or x.shape[1] != self.in_features:
            raise ValueError(
                f"[{self.name}] Expected input shape (B, {self.in_features}), got {x.shape}"
            )
        # x: (B, D_in), self.weight: (D_in, D_out) -> out: (B, D_out)
        return x @ self.weight + self.bias

    def num_params(self) -> int:
        """가중치와 편향의 총 원소 수를 반환합니다."""
        return int(self.weight.size + self.bias.size)

    def __call__(self, x: np.ndarray) -> np.ndarray:
        """호출 문법 layer(x)를 지원합니다."""
        return self.forward(x)


class ReLULayer:
    """파라미터가 없는 ReLU 비선형 활성화 계층."""

    def __init__(self, name: str = "ReLU") -> None:
        self.name = name

    def forward(self, x: np.ndarray) -> np.ndarray:
        """음수 성분을 0으로 절단합니다(x와 동일 Shape 유지)."""
        return np.maximum(0.0, x)

    def num_params(self) -> int:
        """활성화 계층의 파라미터 수는 0입니다."""
        return 0

    def __call__(self, x: np.ndarray) -> np.ndarray:
        """호출 문법 layer(x)를 지원합니다."""
        return self.forward(x)


class MLPSequential:
    """여러 계층을 순차 연결해 배치 순전파와 Shape 추적을 수행하는 컨테이너."""

    def __init__(self, layers: list[LayerProtocol]) -> None:
        if not layers:
            raise ValueError("MLPSequential requires at least one layer.")
        self.layers = layers

    def forward(
        self, x: np.ndarray, trace: bool = False
    ) -> tuple[np.ndarray, list[dict[str, object]]]:
        """모든 계층을 순차 통과하며 필요 시 계층별 Shape·통계 로그를 수집합니다."""
        out = x
        records: list[dict[str, object]] = []
        for idx, layer in enumerate(self.layers):
            in_shape = list(out.shape)
            out = layer.forward(out)
            if trace:
                records.append(
                    {
                        "layer_idx": idx,
                        "name": layer.name,
                        "in_shape": in_shape,
                        "out_shape": list(out.shape),
                        "params": layer.num_params(),
                        "mean": round(float(np.mean(out)), 5),
                        "std": round(float(np.std(out)), 5),
                    }
                )
        return out, records

    def predict_classes(self, x: np.ndarray) -> np.ndarray:
        """로짓 (B, C)에서 최대값 인덱스를 추출해 예측 클래스 (B,)를 반환합니다."""
        logits, _ = self.forward(x, trace=False)  # logits: (B, C)
        return np.argmax(logits, axis=1).astype(np.int64)

    def total_params(self) -> int:
        """네트워크 전체 파라미터 수를 합산합니다."""
        return sum(layer.num_params() for layer in self.layers)


def plot_layer_norms(records: list[dict[str, object]]) -> Path:
    """계층별 출력 표준편차(std)를 막대그래프로 시각화하여 저장합니다."""
    names = [f"{r['layer_idx']}:{r['name']}" for r in records]
    stds = [float(r["std"]) for r in records]

    fig, ax = plt.subplots(figsize=(7.2, 4.0))
    colors = ["#1f77b4", "#2ca02c", "#1f77b4", "#2ca02c", "#ff7f0e"][: len(names)]
    bars = ax.bar(names, stds, color=colors)
    ax.set_title("MLPSequential Layer Output Std")
    ax.set_ylabel("Activation Std")
    ax.grid(axis="y", alpha=0.3)
    for bar, val in zip(bars, stds):
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            val + 0.01,
            f"{val:.3f}",
            ha="center",
            fontsize=8,
        )
    fig.tight_layout()
    return save_and_maybe_show(fig, "ch01_mlp_layer_summary.png")


def parse_args() -> argparse.Namespace:
    """CLI 실행 인자를 파싱합니다."""
    parser = argparse.ArgumentParser(description="Ch01 L2-01: MLPSequential 모듈화 배치 순전파")
    parser.add_argument("--epochs", type=int, default=1, help="순전파 점검 반복 횟수")
    parser.add_argument("--batch-size", type=int, default=16, help="미니배치 크기")
    parser.add_argument("--dry-run", action="store_true", help="최소 샘플 스모크 실행")
    return parser.parse_args()


def main() -> None:
    """합성 MNIST 배치를 MLPSequential에 통과시키고 지표와 산출물을 저장합니다."""
    args = parse_args()
    set_seed(DEFAULT_SEED)
    ensure_output_dirs()

    n_samples = 32 if args.dry_run else 96
    images, labels = make_synthetic_mnist(n_samples=n_samples, image_size=28, seed=DEFAULT_SEED)
    x_all = images.numpy().reshape(n_samples, -1)  # x_all: (N, 784)
    y_all = labels.numpy()  # y_all: (N,)

    model = MLPSequential(
        [
            LinearLayer(784, 128, name="fc1", seed=DEFAULT_SEED),
            ReLULayer(name="relu1"),
            LinearLayer(128, 64, name="fc2", seed=DEFAULT_SEED + 1),
            ReLULayer(name="relu2"),
            LinearLayer(64, 10, name="head", seed=DEFAULT_SEED + 2),
        ]
    )
    logger.info("Initialized MLPSequential | total_params=%d", model.total_params())

    trace_records: list[dict[str, object]] = []
    all_preds: list[np.ndarray] = []

    with timer("mlp_batch_forward") as timing:
        for _ in range(max(1, args.epochs)):
            all_preds.clear()
            for start in range(0, n_samples, args.batch_size):
                x_batch = x_all[start : start + args.batch_size]  # x_batch: (B, 784)
                logits, recs = model.forward(x_batch, trace=(start == 0))
                if start == 0:
                    trace_records = recs
                all_preds.append(np.argmax(logits, axis=1))

    y_pred = np.concatenate(all_preds, axis=0)  # y_pred: (N,)
    metrics = compute_classification_metrics(y_all, y_pred, num_classes=10)
    plot_path = plot_layer_norms(trace_records)

    summary = {
        "total_params": model.total_params(),
        "batch_size": args.batch_size,
        "n_samples": n_samples,
        "elapsed_ms": timing["elapsed_ms"],
        "untrained_baseline_accuracy": metrics["accuracy"],
        "layer_trace": trace_records,
        "plot_path": str(plot_path),
    }
    json_path = OUTPUT_DIR / "ch01_mlp_layer_summary.json"
    json_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    logger.info(
        "Forward pass complete in %.2f ms | baseline_acc=%.4f | json=%s",
        timing["elapsed_ms"],
        metrics["accuracy"],
        json_path,
    )


if __name__ == "__main__":
    main()
