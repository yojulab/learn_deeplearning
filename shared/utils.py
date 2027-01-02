"""learn_dl_cnn_core 공통 유틸리티: 시드 고정, 타이머, 로거, 시각화 및 합성 데이터."""

from __future__ import annotations

import logging
import os
import random
import socket
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import matplotlib

# 헤드리스(GUI 없는) 서버/컨테이너 환경에서도 오류 없이 PNG 저장하도록 Agg 백엔드 지정
matplotlib.use("Agg", force=False)
import matplotlib.pyplot as plt
import numpy as np
import torch

from shared.config import DEFAULT_SEED, OUTPUT_DIR

try:
    import cv2 as _cv2  # type: ignore[import-not-found]
except ImportError:
    _cv2 = None

_GUI_PROBE_CACHE: bool | None = None


def set_seed(seed: int = DEFAULT_SEED) -> int:
    """Python, NumPy, PyTorch(CPU/CUDA) 난수 시드를 일괄 고정합니다.

    가중치 초기화·배치 셔플·데이터 생성 등 확률적 요소를 통제해
    실습 결과를 동일하게 재현할 수 있도록 합니다.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    return seed


def get_logger(name: str = "learn_dl_cnn_core", level: int = logging.INFO) -> logging.Logger:
    """표준 포맷의 콘솔 로거를 반환합니다."""
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter("[%(levelname)s] %(name)s: %(message)s"))
        logger.addHandler(handler)
    logger.setLevel(level)
    return logger


@contextmanager
def timer(label: str = "task") -> Iterator[dict[str, Any]]:
    """코드 블록 실행 시간(ms)을 측정하는 컨텍스트 매니저."""
    stats: dict[str, Any] = {"label": label, "elapsed_ms": 0.0}
    start = time.perf_counter()
    try:
        yield stats
    finally:
        stats["elapsed_ms"] = round((time.perf_counter() - start) * 1000.0, 3)


def can_use_gui_display(refresh: bool = False) -> bool:
    """X11 디스플레이 연결 가능 여부를 안전하게 확인합니다(헤드리스/pytest에서는 False)."""
    global _GUI_PROBE_CACHE
    if os.getenv("PYTEST_CURRENT_TEST"):
        return False
    mode = os.getenv("LECTURE_VISUAL_MODE", "auto").strip().lower()
    if mode in {"off", "0", "false", "headless", "save"}:
        return False
    if _GUI_PROBE_CACHE is not None and not refresh:
        return _GUI_PROBE_CACHE

    disp = os.getenv("DISPLAY", "").strip()
    if not disp:
        _GUI_PROBE_CACHE = False
        return False
    try:
        host, rest = disp.split(":", 1)
        disp_num = int(rest.split(".", 1)[0])
        if not host:
            ok = Path(f"/tmp/.X11-unix/X{disp_num}").exists()
        else:
            with socket.create_connection((host, 6000 + disp_num), timeout=0.15):
                ok = True
    except (OSError, ValueError):
        ok = False

    _GUI_PROBE_CACHE = ok
    return ok


def save_and_maybe_show(fig: plt.Figure, out_name: str, wait_ms: int | None = None) -> Path:
    """Matplotlib Figure를 ``data/outputs/``에 저장하고 X11 연결 시 ``cv2.imshow``로 띄웁니다."""
    # 저장할 출력 디렉터리 생성 후 PNG 파일로 저장하고 메모리 누수 방지를 위해 fig 닫기
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUTPUT_DIR / out_name
    fig.savefig(out_path, dpi=110, bbox_inches="tight")
    plt.close(fig)

    if can_use_gui_display() and _cv2 is not None and hasattr(_cv2, "imshow"):
        delay = int(os.getenv("LECTURE_WAITKEY_MS", "1500")) if wait_ms is None else int(wait_ms)
        img_bgr = _cv2.imread(str(out_path))
        if img_bgr is not None:
            try:
                _cv2.imshow(out_name, img_bgr)
                _cv2.waitKey(delay)
                _cv2.destroyAllWindows()
            except Exception:
                pass
    return out_path


def plot_training_curves(
    train_losses: list[float],
    val_losses: list[float],
    train_accs: list[float] | None = None,
    val_accs: list[float] | None = None,
    out_name: str = "training_curves.png",
    title: str = "Training & Validation Curves",
) -> Path:
    """에폭별 손실·정확도 학습 곡선을 그려 저장합니다."""
    epochs = list(range(1, len(train_losses) + 1))
    cols = 2 if (train_accs is not None and val_accs is not None) else 1
    fig, axes = plt.subplots(1, cols, figsize=(5.4 * cols, 4.0), squeeze=False)

    ax_loss = axes[0, 0]
    ax_loss.plot(epochs, train_losses, marker="o", label="Train Loss")
    ax_loss.plot(epochs, val_losses, marker="s", label="Val Loss")
    ax_loss.set_title("Loss")
    ax_loss.set_xlabel("Epoch")
    ax_loss.set_ylabel("Loss")
    ax_loss.grid(alpha=0.3)
    ax_loss.legend()

    if cols == 2 and train_accs is not None and val_accs is not None:
        ax_acc = axes[0, 1]
        ax_acc.plot(epochs, train_accs, marker="o", label="Train Acc")
        ax_acc.plot(epochs, val_accs, marker="s", label="Val Acc")
        ax_acc.set_title("Accuracy")
        ax_acc.set_xlabel("Epoch")
        ax_acc.set_ylabel("Accuracy")
        ax_acc.set_ylim(0.0, 1.05)
        ax_acc.grid(alpha=0.3)
        ax_acc.legend()

    fig.suptitle(title)
    fig.tight_layout()
    return save_and_maybe_show(fig, out_name)


def plot_confusion_matrix(
    cm: np.ndarray | list[list[int]],
    class_names: list[str],
    out_name: str = "confusion_matrix.png",
    title: str = "Confusion Matrix",
) -> Path:
    """혼동행렬 히트맵을 생성해 저장합니다."""
    mat = np.asarray(cm, dtype=np.int64)
    fig, ax = plt.subplots(figsize=(5.5, 4.8))
    im = ax.imshow(mat, cmap="Blues")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    ticks = np.arange(len(class_names))
    ax.set_xticks(ticks, labels=class_names, rotation=30, ha="right")
    ax.set_yticks(ticks, labels=class_names)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title(title)

    thresh = mat.max() * 0.5 if mat.size else 0
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            color = "white" if mat[i, j] > thresh else "black"
            ax.text(j, i, str(mat[i, j]), ha="center", va="center", color=color, fontsize=9)
    fig.tight_layout()
    return save_and_maybe_show(fig, out_name)


def _digit_bitmap_7x5(digit: int) -> np.ndarray:
    """외부 다운로드 없이 결정론적으로 0~9 숫자 비트맵(7x5)을 반환합니다."""
    patterns = {
        0: ["01110", "10001", "10011", "10101", "11001", "10001", "01110"],
        1: ["00100", "01100", "00100", "00100", "00100", "00100", "01110"],
        2: ["01110", "10001", "00001", "00110", "01000", "10000", "11111"],
        3: ["11110", "00001", "00001", "01110", "00001", "00001", "11110"],
        4: ["00010", "00110", "01010", "10010", "11111", "00010", "00010"],
        5: ["11111", "10000", "11110", "00001", "00001", "10001", "01110"],
        6: ["00110", "01000", "10000", "11110", "10001", "10001", "01110"],
        7: ["11111", "00001", "00010", "00100", "01000", "01000", "01000"],
        8: ["01110", "10001", "10001", "01110", "10001", "10001", "01110"],
        9: ["01110", "10001", "10001", "01111", "00001", "00010", "01100"],
    }
    rows = [[1.0 if ch == "1" else 0.0 for ch in line] for line in patterns[digit]]
    return np.asarray(rows, dtype=np.float32)


def make_synthetic_mnist(
    n_samples: int = 400,
    image_size: int = 28,
    seed: int = DEFAULT_SEED,
) -> tuple[torch.Tensor, torch.Tensor]:
    """오프라인 스모크/강의용 10클래스 합성 MNIST 텐서를 생성합니다.

    Returns:
        images: ``(N, 1, H, W)`` float32 텐서 (범위 [0, 1])
        labels: ``(N,)`` int64 텐서 (0~9)
    """
    # shape: (N, 1, H, W) float32 이미지, (N,) int64 정답 레이블
    rng = np.random.default_rng(seed)
    images = np.zeros((n_samples, 1, image_size, image_size), dtype=np.float32)
    labels = np.zeros((n_samples,), dtype=np.int64)
    scale = max(1, (image_size - 8) // 7)

    for i in range(n_samples):
        cls = int(i % 10)
        bm = _digit_bitmap_7x5(cls)
        # 크로네커 곱으로 7x5 비트맵을 정수 배율 확대하여 숫자 글리프 생성
        glyph = np.kron(bm, np.ones((scale, scale), dtype=np.float32))
        gh, gw = glyph.shape
        # 숫자 위치에 미세한 무작위 이동을 주어 위치 불변성 학습 유도
        y0 = max(0, (image_size - gh) // 2 + int(rng.integers(-2, 3)))
        x0 = max(0, (image_size - gw) // 2 + int(rng.integers(-2, 3)))
        y0 = min(y0, image_size - gh)
        x0 = min(x0, image_size - gw)
        canvas = np.zeros((image_size, image_size), dtype=np.float32)
        canvas[y0 : y0 + gh, x0 : x0 + gw] = glyph
        # 가우시안 노이즈를 소량 섞어 과적합 방지 및 일반화 학습 유도
        canvas += rng.normal(0.0, 0.08, size=(image_size, image_size)).astype(np.float32)
        images[i, 0] = np.clip(canvas, 0.0, 1.0)
        labels[i] = cls

    # 클래스가 순서대로 정렬되어 있지 않도록 전체 샘플을 무작위 셔플
    perm = rng.permutation(n_samples)
    return torch.from_numpy(images[perm]), torch.from_numpy(labels[perm])


def make_surface_defect_dataset(
    n_samples: int = 240,
    image_size: int = 32,
    seed: int = DEFAULT_SEED,
) -> tuple[torch.Tensor, torch.Tensor, list[str]]:
    """제조 외관 검사 도메인 4클래스 합성 RGB 이미지 데이터셋을 생성합니다.

    클래스:
        0: normal  (균일 금속 표면)
        1: scratch (대각선/수평 미세 스크래치)
        2: dent    (원형 어두운 찍힘)
        3: stain   (국소 노란/갈색 얼룩)

    Returns:
        images: ``(N, 3, H, W)`` float32 텐서 (범위 [0, 1])
        labels: ``(N,)`` int64 텐서
        class_names: 클래스 이름 리스트
    """
    class_names = ["normal", "scratch", "dent", "stain"]
    rng = np.random.default_rng(seed)
    images = np.zeros((n_samples, 3, image_size, image_size), dtype=np.float32)
    labels = np.zeros((n_samples,), dtype=np.int64)
    yy, xx = np.mgrid[0:image_size, 0:image_size].astype(np.float32)

    for i in range(n_samples):
        cls = int(i % len(class_names))
        grad = 0.50 + 0.08 * (xx / max(image_size - 1, 1))
        img = np.stack([grad, grad * 1.02, grad * 1.05], axis=0)  # (3, H, W)

        if cls == 1:  # scratch: 밝은 대각선 긁힘
            offset = float(rng.uniform(-5.0, 5.0))
            line = np.abs((yy - image_size * 0.5) - 0.9 * (xx - image_size * 0.5) - offset) < 1.3
            span = (xx >= 5) & (xx <= image_size - 6)
            mask = line & span
            img[:, mask] = np.array([[0.95], [0.22], [0.20]], dtype=np.float32)
        elif cls == 2:  # dent: 어두운 원형 찍힘
            cy = float(rng.uniform(9, image_size - 9))
            cx = float(rng.uniform(9, image_size - 9))
            rad = float(rng.uniform(3.5, 5.5))
            mask = (yy - cy) ** 2 + (xx - cx) ** 2 <= rad * rad
            img[:, mask] = np.array([[0.12], [0.14], [0.18]], dtype=np.float32)
        elif cls == 3:  # stain: 사각/타원형 국소 얼룩
            cy = float(rng.uniform(9, image_size - 9))
            cx = float(rng.uniform(9, image_size - 9))
            mask = ((yy - cy) / 5.5) ** 2 + ((xx - cx) / 7.5) ** 2 <= 1.0
            img[:, mask] = np.array([[0.85], [0.72], [0.18]], dtype=np.float32)

        img += rng.normal(0.0, 0.035, size=img.shape).astype(np.float32)
        images[i] = np.clip(img, 0.0, 1.0)
        labels[i] = cls

    perm = rng.permutation(n_samples)
    return torch.from_numpy(images[perm]), torch.from_numpy(labels[perm]), class_names
