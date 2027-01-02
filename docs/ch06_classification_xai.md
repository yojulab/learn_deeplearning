# Ch06. 이미지 분류 파이프라인 · XAI(Grad-CAM) & MLflow 실험 추적

```mermaid
flowchart LR
    L1["L1 입문: train/eval 분리 & 혼동행렬/F1"] --> L2["L2 실전: Hook 기반 Grad-CAM & 오분류 Top-N"]
    L2 --> L3["L3 심화: MLflow SQLite(mlflow.db) 추적 & XAI 로깅"]
```

## 기술 사용 이유 · 실무 업무 예시 · 한계와 보완

| 기법/기능 | 사용 이유 & 실무 업무 예시 | 이전 방식의 한계 → 본 기술 해결점 | 부족한 점(한계) & 보완 방향 |
| :--- | :--- | :--- | :--- |
| **`train/eval` & 혼동행렬/F1** | 불균형 제조 결함(`normal`/`scratch`/`dent`/`stain`) 품질 평가 | Accuracy 단독 평가는 다수 클래스 쏠림에 취약 → P/R/Macro-F1 분리 | 정량 지표만으로는 오분류 원인 부위 파악 불가 |
| **Grad-CAM XAI & Top-N 분석** | 품질 엔지니어 납득용 근거 제시·배경 노이즈(Shortcut) 탐지 | 블랙박스 오분류 원인 불명 → 마지막 Conv 기울기 가중 히트맵 오버레이 | 저해상도 뭉개짐 가능, **`ReLU(inplace=False)` 필수** |
| **MLflow SQLite 실험 추적** | 모델 버전·파라미터·XAI 패널·체크포인트 통합 감사(재현성) | 수동 파일명 관리는 비교·롤백 불가 → SQLite 메타스토어+아티팩트 | 단일 SQLite 동시 쓰기 취약 → 실운영 시 PostgreSQL/S3 |

## 1. 학습 목표 & 현장 문제

### 학습 목표
- 제조 외관 결함(`normal`, `scratch`, `dent`, `stain`) 분류 모델의 `train()` / `eval()` 파이프라인을 구축하고 불균형 데이터에서 혼동행렬과 클래스별 Precision·Recall·F1-score를 해석한다.
- PyTorch Forward/Backward Hook(`register_full_backward_hook`)을 이용해 **Grad-CAM** 공간 중요도 히트맵을 직접 구현하고, 오분류(High-Confidence Error) 샘플을 자동 진단한다.
- 로컬 파일 기반 **MLflow**(`MLFLOW_DIR.as_uri()`)를 연동해 하이퍼파라미터, 에폭별 지표, 혼동행렬·Grad-CAM·체크포인트 아티팩트를 재현 가능하게 추적한다.

### 현장 문제 (품질 검사 XAI & MLOps 시나리오)
> **현장 상황**: 공장에 납품한 외관 검사 모델이 검증 Accuracy 96%를 달성했으나, 실제 라인 투입 후 미세 스크래치(`scratch`)를 정상(`normal`)으로 놓치는 불량 유출이 발생했다. 설비 엔지니어는 "모델이 정말 스크래치 결함 부위를 보고 판단했는지, 아니면 배경 조명 노이즈를 보고 찍었는지" 시각적 근거(XAI)와 실험 이력(MLflow)을 요구한다.

---

## 2. 핵심 원리 & `[L1]` 기능별 코드 안내

### 2.1 학습·검증 모드 분리 파이프라인
- **`model.train()`**: `BatchNorm`이 미니배치 통계($\mu_B, \sigma_B^2$)를 사용하고 `Dropout`이 활성화됩니다.
- **`model.eval()` + `with torch.no_grad():`**: `BatchNorm`이 누적 이동평균을 사용하고 그래프 추적과 그래디언트 저장을 꺼 검증 메모리와 시간을 절약합니다.

👉 실습 파일: [`01_train_eval_pipeline.py`](../chapters/ch06_classification_xai/L1_intro/01_train_eval_pipeline.py)

### 2.2 불균형 데이터와 혼동행렬 · Precision · Recall · F1
제조 현장에서는 정상이 대다수(90% 이상)이므로 전체 Accuracy가 높더라도 소수 결함 클래스의 **Recall(재현율 = 불량 검출력)**이 낮으면 치명적인 불량 유출로 이어집니다.
- **Precision**: 불량으로 예측한 것 중 실제 불량 비율(과검/오탐 비용과 직결)
- **Recall**: 실제 불량 중 모델이 놓치지 않고 잡아낸 비율(미검/유출 리스크와 직결)
- **Macro-F1**: 클래스 샘플 수와 무관하게 모든 결함 유형을 동등 가중치로 평가하는 핵심 지표

👉 실습 파일: [`02_confusion_matrix_f1.py`](../chapters/ch06_classification_xai/L1_intro/02_confusion_matrix_f1.py)

---

## 3. 실무 모듈화 & `[L2]` 통합 구현

### 3.1 `register_full_backward_hook` 기반 Grad-CAM & 오분류 Top-N 그리드
Grad-CAM은 마지막 합성곱 계층의 출력 활성화 맵 $A^k \in \mathbb{R}^{H \times W}$에 대해 타겟 클래스 로짓 $y^c$의 기울기를 공간 평균(GAP)하여 채널 가중치 $\alpha_k^c$를 산출합니다.

$$\alpha_k^c = \frac{1}{H \cdot W} \sum_{i=1}^{H} \sum_{j=1}^{W} \frac{\partial y^c}{\partial A_{i,j}^k}, \qquad L_{\text{Grad-CAM}}^c = \text{ReLU}\left(\sum_k \alpha_k^c A^k\right)$$

실무 분석기 [`gradcam_error_analyzer.py`](../chapters/ch06_classification_xai/L2_practice/gradcam_error_analyzer.py)는 다음을 자동화합니다:
1. `register_forward_hook` + `register_full_backward_hook`으로 활성화 맵과 기울기를 포착하고, 사용 후 반드시 `handle.remove()`로 해제합니다.
2. 검증 세트에서 **고신뢰 오분류(High-Confidence Error)** 우선으로 Top-N 샘플을 선별합니다.
3. 원본 이미지와 Bilinear 업샘플링된 Grad-CAM 오버레이 그리드(`ch06_l2_gradcam_errors.png`) 및 JSON 리포트를 `data/outputs/`에 저장합니다.

```bash
python chapters/ch06_classification_xai/L2_practice/gradcam_error_analyzer.py --epochs 6 --top-n 4
```

---

## 4. 트러블슈팅 Top 3 & `[L3]` 확장

### 트러블슈팅 Top 3
1. **Grad-CAM 실행 시 `gradients is None` 또는 `RuntimeError: element 0 of tensors does not require grad`**
   - **원인**: 검증 루프의 `with torch.no_grad():` 블록 안에서 Grad-CAM `score.backward()`를 호출했거나, deprecated `register_backward_hook` 대신 모듈 내부 `inplace=True` 연산과 충돌한 경우.
   - **해결**: `GradCAM.generate()` 내부를 `with torch.enable_grad():`로 감싸고, 반드시 `register_full_backward_hook`을 사용하며 타겟 레이어는 순전파 텐서 출력이 명확한 마지막 Conv/ReLU 블록으로 지정합니다.
2. **Hook 미해제로 인한 메모리 누수 및 OOM**
   - **원인**: 요청마다 Hook을 새로 등록하고 `remove()`를 호출하지 않아 이전 그래프 텐서 참조가 누적됨.
   - **해결**: `try ... finally: gradcam.close()` 패턴으로 Hook 핸들을 항상 해제하고, Hook 콜백 내부에서는 `.detach()`를 호출합니다.
3. **MLflow 로컬 실행 시 서버 연결 실패 (`ConnectionRefusedError`)**
   - **원인**: 별도 MLflow Tracking Server(`http://localhost:5000`)가 실행되지 않은 오프라인/컨테이너 환경에서 URI를 미지정.
   - **해결**: `mlflow.set_tracking_uri(MLFLOW_DIR.as_uri())`로 `file://.../data/outputs/mlruns` 로컬 파일 백엔드를 지정합니다.

### `[L3]` 로컬 파일 기반 MLflow 실험 추적 파이프라인
하이퍼파라미터(`lr`, `base_channels`, `epochs`), 에폭별 학습/검증 손실·정확도, 최종 `macro_f1`, 그리고 시각적 근거 아티팩트(학습 곡선, 혼동행렬, Grad-CAM 패널, 체크포인트)를 한 번의 Run에 통합 기록합니다.

👉 심화 파이프라인: [`mlflow_cnn_experiment.py`](../chapters/ch06_classification_xai/L3_advanced/mlflow_cnn_experiment.py)

```bash
python chapters/ch06_classification_xai/L3_advanced/mlflow_cnn_experiment.py --epochs 5 --lr 0.002
```

---

## 5. 심화 과제 & 기술 면접 질문 2개

### 심화 과제
1. [`gradcam_error_analyzer.py`](../chapters/ch06_classification_xai/L2_practice/gradcam_error_analyzer.py)에서 예측 클래스(`pred_cls`) 대신 정답 클래스(`true_cls`)에 대한 Grad-CAM을 함께 생성해 "모델이 정답 근거를 얼마나 놓쳤는지" 비교해 보세요.
2. [`mlflow_cnn_experiment.py`](../chapters/ch06_classification_xai/L3_advanced/mlflow_cnn_experiment.py)를 서로 다른 `--lr` (`0.001` vs `0.005`)과 `--base-channels` (`16` vs `32`)로 2회 이상 실행하고, `data/outputs/mlruns`에 기록된 Run들의 `final_macro_f1`과 Grad-CAM 아티팩트를 비교하세요.

### 기술 면접 질문 & 모범 답변 키워드
1. **Q1. 불균형 제조 결함 분류에서 Accuracy 대신 Macro-F1과 Confusion Matrix를 확인해야 하는 이유는?**
   - **모범 답변 키워드**: **Accuracy 역설(정상 다수 클래스 편향)**, **False Negative(불량 유출) vs False Positive(과검) 비용 비대칭**, **소수 결함 클래스의 Recall 확보**, **Macro-F1의 클래스 균등 가중 평가**.
2. **Q2. Grad-CAM이 CAM(Class Activation Mapping)의 한계를 어떻게 개선했으며, PyTorch Hook 구현 시 주의점은?**
   - **모범 답변 키워드**: **GAP+FC 구조 강제 없이 임의의 CNN 아키텍처에 적용 가능**(기울기 공간 평균 $\alpha_k^c$로 대체), **마지막 Conv 공간 해상도 유지**, **`register_full_backward_hook` 사용 및 `.detach()`·`handle.remove()` 메모리 관리**, **`torch.enable_grad()` 보장**.
