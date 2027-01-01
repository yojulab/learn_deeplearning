# `shared/` — Book 1 공통 설정 · 유틸리티 · 지표 모듈

`L2_practice/` 및 `L3_advanced/` 스크립트가 공통으로 `import`해 사용하는 재사용 모듈 패키지입니다(`L1_intro/`는 Colab 단독 실행을 위해 의존하지 않습니다).

## 1. 모듈 의존 관계

```mermaid
flowchart TD
    CFG["shared/config.py (경로 · 디바이스 · 시드 상수)"] --> UTL["shared/utils.py (시드 · 타이머 · 시각화 · 합성 데이터)"]
    MET["shared/metrics.py (Accuracy · Macro P/R/F1 · 혼동행렬)"]
    CFG --> INIT["shared/__init__.py"]
    UTL --> INIT
    MET --> INIT
    INIT --> L2["chapters/*/L2_practice/*.py"]
    INIT --> L3["chapters/*/L3_advanced/*.py"]
```

## 2. 공개 API 및 출력 텐서 Shape 명세

| 모듈 | 주요 심볼 | 반환값 / Shape | 용도 |
| :--- | :--- | :--- | :--- |
| [`config.py`](./config.py) | `REPO_ROOT`, `DATA_DIR`, `OUTPUT_DIR`, `CHECKPOINT_DIR`, `MLFLOW_DIR` | `Path` | 저장소 및 산출물 표준 경로 |
| [`config.py`](./config.py) | `get_device(prefer="auto")` | `torch.device` | `cuda -> mps -> cpu` 자동 선택 |
| [`utils.py`](./utils.py) | `set_seed(seed=42)` | `int` | Python/NumPy/PyTorch 난수 시드 고정 |
| [`utils.py`](./utils.py) | `timer(label)`, `get_logger(name)` | `dict` / `Logger` | 실행 시간(ms) 측정 및 표준 로깅 |
| [`utils.py`](./utils.py) | `save_and_maybe_show(fig, out_name)` | `Path` | PNG 저장 + X11 연결 시 `cv2.imshow()` |
| [`utils.py`](./utils.py) | `plot_training_curves(...)`, `plot_confusion_matrix(...)` | `Path` | 학습 곡선 및 혼동행렬 히트맵 생성 |
| [`utils.py`](./utils.py) | `make_synthetic_mnist(n_samples, image_size, seed)` | `images (N, 1, 28, 28)`, `labels (N,)` | 오프라인 10클래스 숫자 합성 데이터 |
| [`utils.py`](./utils.py) | `make_surface_defect_dataset(n_samples, image_size, seed)` | `images (N, 3, 32, 32)`, `labels (N,)`, `names` | 오프라인 제조 결함 4클래스 RGB 데이터 |
| [`metrics.py`](./metrics.py) | `compute_classification_metrics(y_true, y_pred, ...)` | `dict` (`accuracy`, `macro_f1`, `per_class`, `confusion_matrix`) | 분류 성능 및 혼동행렬 산출 |

## 3. 사용 예시

```python
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[3]  # chapters/chXX/L2_practice/*.py 기준
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from shared import compute_classification_metrics, get_device, make_surface_defect_dataset, set_seed
```
