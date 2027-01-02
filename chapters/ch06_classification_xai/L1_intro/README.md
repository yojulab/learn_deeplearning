# Ch06-L1 입문: 학습·검증 분리 & 혼동행렬 · Precision · Recall · F1

> **상위 챕터**: [ch06_classification_xai/README.md](../README.md) · **전체 교안**: [docs/ch06_classification_xai.md](../../../docs/ch06_classification_xai.md) · **다음 단계**: [L2_practice/README.md](../L2_practice/README.md)

`L1_intro/`는 `shared/` 의존성 없이 단독 실행 가능한 2쌍의 `.py` / `.ipynb` 실습으로 구성되어 있습니다. 제조 외관 4클래스(`normal`, `scratch`, `dent`, `stain`) 합성 이미지를 대상으로 `model.train()`과 `model.eval()` + `torch.no_grad()` 분리를 익히고, 정상 비중이 큰 불균형 데이터에서 혼동행렬과 클래스별 Precision·Recall·F1을 해석합니다.

> **왜 `L1_intro` 단계가 필요한가?**: 정상품이 대부분인 제조 현장에서 Accuracy만 보면 모든 제품을 정상으로 찍어도 높은 점수가 나옵니다. `train/eval` 분리와 클래스별 Precision(과검)/Recall(미검)/Macro-F1 해석이 필수입니다. (한계: 정량 지표만으로는 오분류 원인이 결함인지 배경 노이즈인지 알 수 없음 → `L2_practice`)

---

## 1. L1 학습·평가 흐름

```mermaid
flowchart LR
    D1["01_train_eval: 균형 4클래스 (N, 3, 32, 32)"] --> M1["SurfaceDefectCNN -> train_one_epoch / evaluate"]
    M1 --> O1["outputs/ch06_l1_train_eval.png"]
    D2["02_cm_f1: 불균형 4클래스 (96, 28, 24, 28)"] --> M2["CompactDefectNet -> confusion_matrix & P/R/F1"]
    M2 --> O2["outputs/ch06_l1_cm_f1.png"]
```

---

## 2. 파일 목록 및 모델·텐서 명세

| 스크립트 (`.py`) | 노트북 (`.ipynb`) | 주요 클래스 / 함수 | 텐서 Shape 흐름 | 저장 산출물 |
| :--- | :--- | :--- | :--- | :--- |
| [01_train_eval_pipeline.py](./01_train_eval_pipeline.py) | [01_train_eval_pipeline.ipynb](./01_train_eval_pipeline.ipynb) | `generate_defect_dataset`, `SurfaceDefectCNN`, `train_one_epoch`, `evaluate`, `save_pipeline_summary` | 입력 `(B, 3, 32, 32)` -> `features (B, 32, 1, 1)` -> `classifier (B, 4)` (80/20 분할, `batch_size=24`) | `outputs/ch06_l1_train_eval.png` |
| [02_confusion_matrix_f1.py](./02_confusion_matrix_f1.py) | [02_confusion_matrix_f1.ipynb](./02_confusion_matrix_f1.ipynb) | `generate_imbalanced_defects`, `CompactDefectNet`, `plot_cm_and_prf` | 입력 `(B, 3, 32, 32)` -> `Conv(16)+Pool -> Conv(32)+GAP -> Linear(32, 4)` -> `(B, 4)` (75/25 분할) | `outputs/ch06_l1_cm_f1.png` |

---

## 3. CLI 옵션 및 불균형 평가 포인트

| 스크립트 | CLI 플래그 | 기본값 | `--dry-run` 동작 | 핵심 관찰 포인트 |
| :--- | :--- | :---: | :--- | :--- |
| [01_train_eval_pipeline.py](./01_train_eval_pipeline.py) | `--epochs`, `--dry-run` | `epochs=6`, `n_samples=200` | `n_samples=64`, `epochs=1` | `train()` 시 BatchNorm 배치 통계 갱신 vs `eval()` + `torch.no_grad()` 검증 분리 및 샘플 4장 예측 시각화 |
| [02_confusion_matrix_f1.py](./02_confusion_matrix_f1.py) | `--epochs`, `--dry-run` | `epochs=5`, `counts=(96, 28, 24, 28)` | `counts=(32, 12, 10, 12)`, `epochs=1` | `sklearn.metrics` 기반 클래스별 Precision(과검 방지), Recall(미검/불량 유출 방지), Macro-F1 산출 |

---

## 4. 실행 예시

```bash
python chapters/ch06_classification_xai/L1_intro/01_train_eval_pipeline.py --epochs 6
python chapters/ch06_classification_xai/L1_intro/02_confusion_matrix_f1.py --epochs 5
```
