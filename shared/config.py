"""Book 1 (learn_dl_cnn_core / learn_deeplearning) 전역 설정 및 경로 상수."""

from __future__ import annotations

import os
from pathlib import Path

import torch

# 저장소 루트 및 표준 디렉터리 경로
REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = REPO_ROOT / "data"
OUTPUT_DIR = DATA_DIR / "outputs"
CHECKPOINT_DIR = OUTPUT_DIR / "checkpoints"
MLFLOW_DIR = OUTPUT_DIR / "mlruns"

# 재현성을 위한 기본 난수 시드
DEFAULT_SEED = int(os.getenv("RANDOM_SEED", "42"))


def get_device(prefer: str | None = None) -> torch.device:
    """실행 환경에 맞는 연산 디바이스(cuda -> mps -> cpu)를 자동 선택합니다.

    Args:
        prefer: 'auto', 'cuda', 'mps', 'cpu' 중 선택. None이면 DL_DEVICE 환경 변수를 따릅니다.

    Returns:
        선택된 ``torch.device`` 객체.
    """
    choice = (prefer or os.getenv("DL_DEVICE", "auto")).strip().lower()
    if choice != "auto":
        return torch.device(choice)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def ensure_output_dirs() -> None:
    """실행 산출물 저장 디렉터리를 생성합니다."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    MLFLOW_DIR.mkdir(parents=True, exist_ok=True)
