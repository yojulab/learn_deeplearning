"""Ch02 L2-02: Logit (B, C) -> Temperature Softmax -> Top-K 다중분류 예측 모듈."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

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
from shared.utils import (
    get_logger,
    make_surface_defect_dataset,
    save_and_maybe_show,
    set_seed,
    timer,
)

logger = get_logger("ch02.multiclass_predictor")


def temperature_softmax(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    """수치 안정화(Max Subtraction) 및 Temperature 스케일링이 적용된 Softmax."""
    if logits.ndim != 2:
        raise ValueError(f"Expected 2D logits (B, C), got shape {logits.shape}")
    if temperature <= 0.0:
        raise ValueError(f"Temperature must be positive, got {temperature}")

    scaled = logits.astype(np.float64) / temperature  # scaled: (B, C)
    shifted = scaled - np.max(scaled, axis=1, keepdims=True)  # shifted: (B, C)
    exp_vals = np.exp(shifted)  # exp_vals: (B, C)
    return exp_vals / np.sum(exp_vals, axis=1, keepdims=True)  # probs: (B, C)


class MulticlassPredictor:
    """다중분류 로짓 (B, C)을 확률, 신뢰도, 엔트로피 및 Top-K 결과로 변환하는 추론기."""

    def __init__(self, class_names: list[str], temperature: float = 1.0) -> None:
        if not class_names:
            raise ValueError("class_names must not be empty.")
        self.class_names = class_names
        self.num_classes = len(class_names)
        self.temperature = temperature

    def predict_proba(self, logits: np.ndarray, temperature: float | None = None) -> np.ndarray:
        """로짓 (B, C)을 클래스 확률 분포 (B, C)로 변환합니다."""
        if logits.ndim != 2 or logits.shape[1] != self.num_classes:
            raise ValueError(
                f"Expected logits shape (B, {self.num_classes}), got {logits.shape}"
            )
        temp = self.temperature if temperature is None else temperature
        return temperature_softmax(logits, temperature=temp)

    def predict_top_k(
        self,
        logits: np.ndarray,
        k: int = 3,
        temperature: float | None = None,
    ) -> list[dict[str, Any]]:
        """배치 내 각 샘플에 대해 Top-K 예측 클래스, 확률, 엔트로피를 산출합니다."""
        k_clamped = max(1, min(k, self.num_classes))
        probs = self.predict_proba(logits, temperature=temperature)  # probs: (B, C)
        sorted_indices = np.argsort(-probs, axis=1)[:, :k_clamped]  # sorted_indices: (B, K)

        eps = 1e-12
        entropies = -np.sum(probs * np.log(probs + eps), axis=1)  # entropies: (B,)

        records: list[dict[str, Any]] = []
        for row_idx in range(probs.shape[0]):
            top_items = [
                {
                    "rank": rank + 1,
                    "class_idx": int(cls_idx),
                    "class_name": self.class_names[int(cls_idx)],
                    "prob": round(float(probs[row_idx, cls_idx]), 5),
                }
                for rank, cls_idx in enumerate(sorted_indices[row_idx])
            ]
            records.append(
                {
                    "sample_idx": row_idx,
                    "pred_idx": top_items[0]["class_idx"],
                    "pred_name": top_items[0]["class_name"],
                    "confidence": top_items[0]["prob"],
                    "entropy": round(float(entropies[row_idx]), 5),
                    "top_k": top_items,
                }
            )
        return records


def build_prototype_logits(
    images: np.ndarray, labels: np.ndarray, num_classes: int
) -> np.ndarray:
    """표면 결함 이미지 (B, 3, H, W)와 클래스 프로토타입 내적으로 로짓 (B, C)을 생성합니다."""
    batch_size = images.shape[0]
    flat = images.reshape(batch_size, -1).astype(np.float64)  # flat: (B, D)
    flat_centered = flat - np.mean(flat, axis=1, keepdims=True)
    norms = np.linalg.norm(flat_centered, axis=1, keepdims=True) + 1e-8
    flat_normed = flat_centered / norms  # flat_normed: (B, D)

    prototypes = np.zeros((flat.shape[1], num_classes), dtype=np.float64)  # prototypes: (D, C)
    for cls_idx in range(num_classes):
        mask = labels == cls_idx
        if np.any(mask):
            proto = np.mean(flat_normed[mask], axis=0)
            prototypes[:, cls_idx] = proto / (np.linalg.norm(proto) + 1e-8)

    # 스케일 8.0을 곱해 실전 분류기 로짓 범위를 모사: logits: (B, C)
    return (flat_normed @ prototypes) * 8.0


def plot_temperature_confidence(
    logits: np.ndarray,
    predictor: MulticlassPredictor,
    temps: list[float],
) -> Path:
    """Temperature 변화에 따른 배치 Top-1 신뢰도 및 엔트로피 변화를 시각화합니다."""
    mean_confs: list[float] = []
    mean_ents: list[float] = []

    for temp in temps:
        recs = predictor.predict_top_k(logits, k=2, temperature=temp)
        mean_confs.append(float(np.mean([r["confidence"] for r in recs])))
        mean_ents.append(float(np.mean([r["entropy"] for r in recs])))

    fig, axes = plt.subplots(1, 2, figsize=(9.4, 3.8))
    axes[0].plot(temps, mean_confs, marker="o", color="#1f77b4", linewidth=2.0)
    axes[0].set_title("Mean Top-1 Confidence vs Temperature")
    axes[0].set_xlabel("Temperature T")
    axes[0].set_ylabel("Mean Confidence")
    axes[0].set_ylim(0.0, 1.05)
    axes[0].grid(alpha=0.3)

    axes[1].plot(temps, mean_ents, marker="s", color="#d62728", linewidth=2.0)
    axes[1].set_title("Mean Predictive Entropy vs Temperature")
    axes[1].set_xlabel("Temperature T")
    axes[1].set_ylabel("Entropy (nats)")
    axes[1].grid(alpha=0.3)

    fig.suptitle("Temperature Scaling & Top-K Multiclass Prediction")
    fig.tight_layout()
    return save_and_maybe_show(fig, "ch02_multiclass_topk.png")


def parse_args() -> argparse.Namespace:
    """CLI 실행 인자를 파싱합니다."""
    parser = argparse.ArgumentParser(description="Ch02 L2-02: Temperature Softmax Top-K 예측기")
    parser.add_argument("--epochs", type=int, default=1, help="추론 검증 반복 횟수")
    parser.add_argument("--temperature", type=float, default=1.0, help="기본 Softmax 온도 T")
    parser.add_argument("--top-k", type=int, default=3, help="출력할 상위 클래스 수")
    parser.add_argument("--dry-run", action="store_true", help="빠른 스모크 실행 모드")
    return parser.parse_args()


def main() -> None:
    """합성 표면 결함 데이터로 Top-K 다중분류 예측 및 지표 리포트를 생성합니다."""
    args = parse_args()
    set_seed(DEFAULT_SEED)
    ensure_output_dirs()

    n_samples = 24 if args.dry_run else 64
    images_t, labels_t, class_names = make_surface_defect_dataset(
        n_samples=n_samples, image_size=32, seed=DEFAULT_SEED
    )
    images = images_t.numpy()  # images: (B, 3, 32, 32)
    labels = labels_t.numpy()  # labels: (B,)

    logits = build_prototype_logits(
        images, labels, num_classes=len(class_names)
    )  # logits: (B, 4)
    predictor = MulticlassPredictor(class_names=class_names, temperature=args.temperature)

    top_k_results: list[dict[str, Any]] = []
    with timer("multiclass_topk_predict") as timing:
        for _ in range(max(1, args.epochs)):
            top_k_results = predictor.predict_top_k(logits, k=args.top_k)

    y_pred = [item["pred_idx"] for item in top_k_results]
    metrics = compute_classification_metrics(labels, y_pred, class_names=class_names)
    plot_path = plot_temperature_confidence(logits, predictor, temps=[0.5, 1.0, 1.5, 2.0])

    for item in top_k_results[:3]:
        summary_str = ", ".join(f"{t['class_name']}:{t['prob']:.3f}" for t in item["top_k"])
        logger.info(
            "Sample %d | pred=%s (conf=%.3f, H=%.3f) | top-%d=[%s]",
            item["sample_idx"],
            item["pred_name"],
            item["confidence"],
            item["entropy"],
            args.top_k,
            summary_str,
        )

    out_json = OUTPUT_DIR / "ch02_multiclass_predictions.json"
    payload = {
        "temperature": args.temperature,
        "top_k": args.top_k,
        "elapsed_ms": timing["elapsed_ms"],
        "metrics": metrics,
        "plot_path": str(plot_path),
        "sample_predictions": top_k_results[:5],
    }
    out_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    logger.info("Accuracy=%.4f | Saved JSON -> %s", metrics["accuracy"], out_json)


if __name__ == "__main__":
    main()
