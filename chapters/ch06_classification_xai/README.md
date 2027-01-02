# Ch06. 이미지 분류 파이프라인 · XAI(Grad-CAM) & MLflow 실험 추적

> **상위 허브**: [chapters/README.md](../README.md) · **전체 교안**: [docs/ch06_classification_xai.md](../../docs/ch06_classification_xai.md)

본 챕터는 4클래스 제조 외관 결함(`normal`, `scratch`, `dent`, `stain`) 분류를 중심으로 `train()`/`eval()` 분리 및 불균형 데이터 혼동행렬·F1 평가(`L1_intro`), `register_full_backward_hook` 기반 **Grad-CAM** 및 고신뢰 오분류 Top-N 에러 분석(`L2_practice`), 그리고 로컬 **MLflow 3.x SQLite(`mlflow.db`)** 백엔드 기반 실험·아티팩트 추적(`L3_advanced`)을 단계별로 구축합니다.

---

## 1. 전체 학습 및 XAI · MLOps 파이프라인

```mermaid
flowchart LR
    L1["L1_intro: train/eval 분리 & 혼동행렬/Macro-F1"] --> L2["L2_practice: Grad-CAM(inplace=False) & 오분류 Top-N"]
    L2 --> L3["L3_advanced: MLflow SQLite(mlflow.db) 추적 & 아티팩트 로깅"]
    L1 -. "독립 실행 (Colab/단독)" .-> OUT1["outputs/*.png"]
    L2 -. "shared/ 연동" .-> OUT2["data/outputs/ Grad-CAM & 리포트"]
    L3 -. "MLFLOW_DIR/mlflow.db" .-> OUT3["data/outputs/mlruns/artifacts/"]
```

---

### 왜 배우는가 · 현업 적용 예시 · 이전 한계와 해결

| 기법/기능 | 사용 이유 & 업무 예시 | 이전 방식의 한계 → 해결점 | 부족한 점(주의/보완) |
| :--- | :--- | :--- | :--- |
| **`train()`/`eval()` & 혼동행렬/F1** | 불균형 제조 결함(`normal`/`scratch`/`dent`/`stain`)의 정밀 품질 평가 | Accuracy 단독 평가는 다수 클래스 쏠림에 취약 → 클래스별 Precision/Recall/Macro-F1로 오탐·미탐 분리 | 정량 지표만으로는 모델이 **어디를 보고 오판했는지** 알 수 없음 |
| **Grad-CAM XAI & 오분류 Top-N** | 품질 엔지니어 납득용 판정 근거 시각화 및 배경 노이즈(Shortcut) 탐지 | CNN 블랙박스 오분류 원인 불명 → 마지막 Conv 기울기 가중 히트맵으로 결함 집중 여부 확인 | 해상도가 낮아 미세 다중 결함 위치가 뭉개질 수 있으며 **`ReLU(inplace=False)` 필수** |
| **MLflow SQLite 실험 추적** | 모델 버전·파라미터·곡선·Grad-CAM·체크포인트 감사(재현성·규제 대응) | 로컬 파일명 수동 관리(`final_v2.pt`)는 비교·롤백 불가 → SQLite 메타스토어+아티팩트 통합 추적 | 단일 파일 SQLite는 다중 사용자 동시 쓰기에 취약 → 실운영 시 PostgreSQL·객체 스토리지 분리 |

---

## 2. 단계별 폴더 및 파일 구성

| 단계 | 디렉터리 / 안내 | 핵심 파일 | 주요 학습 내용 | 산출물 경로 |
| :--- | :--- | :--- | :--- | :--- |
| **L1 입문** | [L1_intro/README.md](./L1_intro/README.md) | [01_train_eval_pipeline.py](./L1_intro/01_train_eval_pipeline.py), [02_confusion_matrix_f1.py](./L1_intro/02_confusion_matrix_f1.py) (+ `.ipynb` 2개) | `SurfaceDefectCNN` 학습·검증 분리, 불균형 결함 `CompactDefectNet` 혼동행렬 및 클래스별 Precision·Recall·F1 | `outputs/ch06_l1_*.png` |
| **L2 실전** | [L2_practice/README.md](./L2_practice/README.md) | [gradcam_error_analyzer.py](./L2_practice/gradcam_error_analyzer.py) | `DefectXAINet`(`ReLU(inplace=False)`) + `GradCAM` Hook 추출기, 고신뢰 오분류 우선 Top-N 오버레이 그리드 | `data/outputs/ch06_l2_*`, `data/outputs/checkpoints/ch06_defect_cnn.pt` |
| **L3 심화** | [L3_advanced/README.md](./L3_advanced/README.md) | [mlflow_cnn_experiment.py](./L3_advanced/mlflow_cnn_experiment.py) | `TrackedDefectCNN`, SQLite `mlflow.db` 트래킹 URI, 에폭 지표·곡선·혼동행렬·Grad-CAM·체크포인트 로깅 | `data/outputs/mlruns/mlflow.db`, `data/outputs/ch06_l3_*`, `data/outputs/checkpoints/ch06_mlflow_cnn.pt` |

---

## 3. 실무 핵심 설계 원칙 (Grad-CAM & MLflow 3.x)

| 영역 | 주의 사항 / 핵심 구현 | 적용 이유 | 관련 파일 |
| :--- | :--- | :--- | :--- |
| **Grad-CAM Hook 호환성** | `nn.ReLU(inplace=False)` 고정 | `register_full_backward_hook`은 순전파 출력을 제자리(in-place) 덮어쓰는 `inplace=True` 연산과 역전파 시 충돌하므로 반드시 `inplace=False` 사용 | [gradcam_error_analyzer.py](./L2_practice/gradcam_error_analyzer.py), [mlflow_cnn_experiment.py](./L3_advanced/mlflow_cnn_experiment.py) |
| **그래디언트 & 메모리 안전성** | `with torch.enable_grad():` + `try ... finally: handle.remove()` | `eval()`/검증 문맥에서 역전파 허용 보장 및 반복 호출 시 Hook 참조 누수 방지 | [gradcam_error_analyzer.py](./L2_practice/gradcam_error_analyzer.py) |
| **MLflow 3.x 로컬 백엔드** | `sqlite:///{MLFLOW_DIR / 'mlflow.db'}` + `artifact_location=(MLFLOW_DIR / 'artifacts').as_uri()` | 별도 추적 서버 없이 로컬 파일시스템에서 SQLite 메타스토어와 아티팩트 디렉터리를 안정적으로 분리 관리 | [mlflow_cnn_experiment.py](./L3_advanced/mlflow_cnn_experiment.py) |

---

## 4. 빠른 실행 (스모크 테스트)

```bash
# L1 입문 (학습·검증 파이프라인 & 혼동행렬/F1)
python chapters/ch06_classification_xai/L1_intro/01_train_eval_pipeline.py --dry-run
python chapters/ch06_classification_xai/L1_intro/02_confusion_matrix_f1.py --dry-run

# L2 실전 (Grad-CAM 기반 오분류 Top-N 분석)
python chapters/ch06_classification_xai/L2_practice/gradcam_error_analyzer.py --dry-run

# L3 심화 (MLflow SQLite 실험 추적 & XAI 아티팩트 로깅)
python chapters/ch06_classification_xai/L3_advanced/mlflow_cnn_experiment.py --dry-run
```
