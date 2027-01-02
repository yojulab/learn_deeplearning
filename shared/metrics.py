"""딥러닝 기초 & CNN 원리 (learn_dl_cnn_core) 분류 성능 지표 및 혼동행렬 계산 헬퍼."""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support


def compute_classification_metrics(
    y_true: np.ndarray | list[int],
    y_pred: np.ndarray | list[int],
    num_classes: int | None = None,
    class_names: list[str] | None = None,
) -> dict[str, Any]:
    """정확도, 매크로/클래스별 Precision·Recall·F1, 혼동행렬을 일괄 산출합니다.

    Args:
        y_true: 정답 클래스 인덱스 배열 ``(N,)``.
        y_pred: 예측 클래스 인덱스 배열 ``(N,)``.
        num_classes: 전체 클래스 수(None이면 데이터/class_names 기준 자동 추론).
        class_names: 클래스 이름 리스트.

    Returns:
        직렬화 가능한 지표 딕셔너리.
    """
    # 입력을 1차원 int64 배열 (N,)으로 정규화하여 shape 불일치를 조기 탐지
    yt = np.asarray(y_true, dtype=np.int64).ravel()
    yp = np.asarray(y_pred, dtype=np.int64).ravel()
    if yt.shape != yp.shape:
        raise ValueError(f"y_true shape {yt.shape} != y_pred shape {yp.shape}")

    if num_classes is None:
        if class_names is not None:
            num_classes = len(class_names)
        else:
            num_classes = int(max(yt.max(), yp.max()) + 1) if yt.size else 1

    labels = list(range(num_classes))
    names = (
        class_names
        if (class_names and len(class_names) == num_classes)
        else [str(i) for i in labels]
    )

    # 전체 정확도(Accuracy) 계산
    acc = float(accuracy_score(yt, yp))
    # 클래스 불균형 영향을 줄여 비교하기 위해 매크로 평균(Precision/Recall/F1) 산출
    p_macro, r_macro, f1_macro, _ = precision_recall_fscore_support(
        yt, yp, labels=labels, average="macro", zero_division=0
    )
    # 클래스별 정밀도·재현율·F1·샘플 수(support) 산출
    p_cls, r_cls, f1_cls, sup_cls = precision_recall_fscore_support(
        yt, yp, labels=labels, average=None, zero_division=0
    )
    # 혼동행렬 shape: (num_classes, num_classes) — 행=정답(Actual), 열=예측(Predicted)
    cm = confusion_matrix(yt, yp, labels=labels)

    per_class = {
        names[i]: {
            "precision": round(float(p_cls[i]), 4),
            "recall": round(float(r_cls[i]), 4),
            "f1": round(float(f1_cls[i]), 4),
            "support": int(sup_cls[i]),
        }
        for i in range(num_classes)
    }

    return {
        "accuracy": round(acc, 4),
        "macro_precision": round(float(p_macro), 4),
        "macro_recall": round(float(r_macro), 4),
        "macro_f1": round(float(f1_macro), 4),
        "per_class": per_class,
        "confusion_matrix": cm.astype(int).tolist(),
    }
