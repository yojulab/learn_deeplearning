"""실행 환경(.env), 난수 시드 재현성, 지연 시간 측정 및 리포트 출력 헬퍼."""

from __future__ import annotations

import functools
import json
import os
import random
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Callable, Iterator, TypeVar

import numpy as np

try:
    from dotenv import load_dotenv
except ImportError:  # pragma: no cover
    load_dotenv = None

F = TypeVar("F", bound=Callable[..., Any])


def load_lecture_env() -> Path | None:
    """python-dotenv가 설치된 경우 가장 가까운 .env 파일을 자동으로 로드합니다."""
    cwd = Path.cwd()
    candidates = [cwd / ".env", Path(__file__).resolve().parent.parent / ".env"]
    for path in candidates:
        if path.exists():
            if load_dotenv is not None:
                # 이미 셸에 설정된 환경 변수는 덮어쓰지 않음(override=False)
                load_dotenv(dotenv_path=path, override=False)
            return path
    return None


def get_random_seed(default: int = 42) -> int:
    """환경 변수 RANDOM_SEED를 읽어 정수로 반환하며, 실패 시 기본값을 사용합니다."""
    raw = os.getenv("RANDOM_SEED", str(default)).strip()
    try:
        return int(raw)
    except ValueError:
        return default


def is_offline_mode() -> bool:
    """오프라인 폴백 모드(외부 다운로드 차단 시 합성 데이터 사용) 활성화 여부를 반환합니다."""
    return os.getenv("LECTURE_OFFLINE_FALLBACK", "true").strip().lower() in {
        "1",
        "true",
        "yes",
        "on",
    }


def seed_everything(seed: int = 42) -> int:
    """Python random 및 NumPy 난수 시드를 고정하여 실험 재현성을 확보합니다."""
    random.seed(seed)
    np.random.seed(seed)
    return seed


class _LatencyTracker:
    """경과 시간(밀리초)을 저장하는 내부 상태 객체."""

    def __init__(self) -> None:
        self.start_ns: int = 0
        self.elapsed_ms: float = 0.0


@contextmanager
def measure_latency() -> Iterator[_LatencyTracker]:
    """코드 블록의 벽시계(wall-clock) 실행 시간을 밀리초(ms) 단위로 측정합니다."""
    tracker = _LatencyTracker()
    tracker.start_ns = time.perf_counter_ns()
    try:
        yield tracker
    finally:
        tracker.elapsed_ms = (time.perf_counter_ns() - tracker.start_ns) / 1_000_000.0


def timed(fn: F) -> F:
    """함수의 직전 실행 시간(ms)을 ``last_latency_ms`` 속성에 기록하는 데코레이터."""

    @functools.wraps(fn)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        with measure_latency() as timer:
            result = fn(*args, **kwargs)
        wrapper.last_latency_ms = timer.elapsed_ms  # type: ignore[attr-defined]
        return result

    wrapper.last_latency_ms = 0.0  # type: ignore[attr-defined]
    return wrapper  # type: ignore[return-value]


def print_report(title: str, data: dict[str, Any]) -> None:
    """딕셔너리 결과를 읽기 쉬운 JSON 요약 리포트로 출력합니다."""
    print(f"\n=== {title} ===")
    print(json.dumps(data, ensure_ascii=False, indent=2, default=str))


# 모듈 임포트 시점에 .env를 미리 로드해 하위 모듈이 환경 변수를 즉시 참조하게 함
load_lecture_env()
