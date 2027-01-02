# Chapter 01. 퍼셉트론 한계와 MLP 순전파(Forward Propagation)

> **과정**: 딥러닝 기초 & CNN 원리 | **실습 환경**: NumPy 기반 순수 구현 & `shared` 공통 모듈 연동

```mermaid
flowchart LR
    L1A["L1-01 단층 퍼셉트론 (AND/OR)"] --> L1B["L1-02 XOR 한계 (NAND+OR -> AND)"]
    L1B --> L1C["L1-03 2층 MLP 순전파 (B, 784) -> (B, 10)"]
    L1C --> L2A["L2-01 MLPSequential 모듈화"]
    L1C --> L2B["L2-02 Shape 계약 검증 (DimensionMismatchError)"]
```

---

## 기술 사용 이유 · 실무 업무 예시 · 한계와 보완

| 기법/기능 | 사용 이유 & 실무 업무 예시 | 이전 방식의 한계 → 본 기술 해결점 | 부족한 점(한계) & 보완 방향 |
| :--- | :--- | :--- | :--- |
| **단층 퍼셉트론** | 센서 임계치 조합·정형 양불 판정(설비 경보, 1차 심사) | 수동 `if-else` 규칙 하드코딩 → 가중치로 선형 경계 자동 학습 | 직선 1개로만 분리 가능 → **XOR 비선형 문제 불가** |
| **다층 퍼셉트론(MLP)** | 복합 센서/정형 특성 상호작용 학습(이상 징후 다중 판정) | 단층의 선형 분리 한계 → 은닉층+비선형 변환으로 XOR 해결 | 활성화 포화·학습 자동화 미해결 → **Ch.2, Ch.3** |
| **Shape 계약 검증기** | 배치 추론 연동 시 차원 불일치 사전 차단(장애 예방) | NumPy 브로드캐스팅으로 버그 은폐 → 명시적 예외(`DimensionMismatchError`)로 즉시 실패 | 값 분포/NaN 이상은 별도 데이터 검증 로직 필요 |

---

## ① 학습 목표 & 현장 문제

### 학습 목표
- 단층 퍼셉트론(Single Perceptron)의 선형 결합 $z = Xw + b$와 퍼셉트론 학습 규칙을 NumPy로 구현합니다.
- XOR 논리 게이트를 통해 단일 초평면(직선)의 **선형 분리 불가 한계**를 확인하고, 2층 은닉층 결합(`NAND + OR -> AND`)으로 비선형 공간 변환이 일어나는 원리를 이해합니다.
- 배치 단위 행렬 곱 `(B, D_in) -> (B, H) -> (B, C)`의 텐서 차원을 추적하고, 실무에서 빈번한 차원 불일치(`DimensionMismatchError`)를 사전 검증하는 방어 코드를 작성합니다.

### 현장 문제 시나리오
> 제조 라인의 초기 불량 탐지 모델 프로토타입을 `torch.nn` 없이 경량 임베디드 NumPy 추론기로 이식하던 중,
> 두 가지 현업 이슈가 발생했습니다.
> 1. 단일 임계치 선형 판별기만으로는 두 센서 값이 교차(XOR 형태)할 때 정상/불량을 분리하지 못해 정확도가 50~75%에 정체됩니다.
> 2. 전처리 파이프라인이 `(B, 1, 28, 28)` 이미지 텐서를 평탄화하지 않거나, 전치된 가중치 `(H, D_in)`를 그대로 곱해 런타임 `ValueError: matmul: Input operand 1 has a mismatch` 장애가 발생합니다.

---

## ② 핵심 원리 & [L1] 기능별 코드 안내

모든 `[L1]` 스크립트는 Colab/로컬에서 `shared` 의존성 없이 독립 실행되며, `--epochs`, `--dry-run` 플래그와 Jupytext(`# %%`) 셀 구조를 지원합니다.

| 단계 | 파일 | 핵심 원리 | 주요 확인 포인트 |
| :--- | :--- | :--- | :--- |
| L1-01 | [01_single_perceptron.py](../chapters/ch01_perceptron_mlp/L1_intro/01_single_perceptron.py) | 단층 퍼셉트론과 결정 경계 | AND/OR 게이트 오분류 0회 수렴 및 직선 경계 |
| L1-02 | [02_xor_limitation.py](../chapters/ch01_perceptron_mlp/L1_intro/02_xor_limitation.py) | XOR 한계와 은닉 공간 변환 | `(NAND, OR)` 은닉 투영 후 `AND` 선형 분리 |
| L1-03 | [03_numpy_mlp_forward.py](../chapters/ch01_perceptron_mlp/L1_intro/03_numpy_mlp_forward.py) | 행렬 곱 2층 MLP 순전파 | `(B, 784) -> (B, 128) -> (B, 10)` Shape 추적 |

### 핵심 수식 요약
1. **단층 퍼셉트론 갱신**: 예측 $\hat{y} = \mathbb{I}(x^T w + b \ge 0)$에 대해 오차가 0이 아니면
   $$w \leftarrow w + \eta (y - \hat{y}) x, \quad b \leftarrow b + \eta (y - \hat{y})$$
2. **2층 MLP 배치 순전파**: 입력 $X \in \mathbb{R}^{B \times D_{in}}$에 대해
   $$Z_1 = X W_1 + b_1 \in \mathbb{R}^{B \times H}, \quad A_1 = \text{ReLU}(Z_1), \quad \text{Logits} = A_1 W_2 + b_2 \in \mathbb{R}^{B \times C}$$

```bash
python chapters/ch01_perceptron_mlp/L1_intro/01_single_perceptron.py --epochs 20
python chapters/ch01_perceptron_mlp/L1_intro/02_xor_limitation.py --epochs 20
python chapters/ch01_perceptron_mlp/L1_intro/03_numpy_mlp_forward.py --batch-size 16
```

---

## ③ 실무 모듈화 & [L2] 통합 구현

`[L2]` 단계에서는 계층 추상화(`LinearLayer`, `MLPSequential`)와 차원 계약 검증(`DimensionMismatchError`)을 분리하고, [shared/utils.py](../shared/utils.py) 및 [shared/metrics.py](../shared/metrics.py)와 연동해 `data/outputs/`에 정량 리포트(JSON·PNG)를 생성합니다.

- **[mlp_layer_module.py](../chapters/ch01_perceptron_mlp/L2_practice/mlp_layer_module.py)**
  - `LinearLayer(in_features, out_features)`: He 초기화(`sqrt(2 / D_in)`)와 입력 차원 `(B, D_in)` 검증 내장.
  - `MLPSequential(layers)`: 순전파와 동시에 계층별 `in_shape`, `out_shape`, `params`, 출력 `mean/std`를 추적하고 `ch01_mlp_layer_summary.png` 및 `ch01_mlp_layer_summary.json`을 저장합니다.
- **[shape_validator.py](../chapters/ch01_perceptron_mlp/L2_practice/shape_validator.py)**
  - `DimensionMismatchError`: 단순 NumPy `ValueError` 대신 계층명, 기대 Shape, 실제 Shape, 수정 힌트(예: `x.reshape(B, -1)`, `weight.T`, `x[np.newaxis, :]`)를 구조화하여 보고합니다.
  - 정상 배치 1종 + 대표 오류 4종(미평탄화 4D, 배치 축 누락 1D, 전치 가중치, 편향 불일치)을 자동 검증하고 `ch01_shape_validation_report.json`을 생성합니다.

```bash
python chapters/ch01_perceptron_mlp/L2_practice/mlp_layer_module.py --epochs 1 --batch-size 16
python chapters/ch01_perceptron_mlp/L2_practice/shape_validator.py --epochs 1 --dry-run
```

---

## ④ 트러블슈팅 Top 3 & [L3] 확장

### 트러블슈팅 Top 3

| 순위 | 증상 / 에러 | 근본 원인 | 해결 전략 |
| :---: | :--- | :--- | :--- |
| **1** | `matmul: Input operand 1 has a mismatch` | `(B, 1, 28, 28)` 4D 이미지 텐서를 평탄화하지 않고 `LinearLayer`에 직접 전달 | 선형 계층 진입 전 `x.reshape(B, -1)` 적용 및 `x.ndim == 2` 사전 단언 |
| **2** | 가중치 Shape 오류 (`(H, D_in)` vs `(D_in, H)`) | 프레임워크(`nn.Linear`는 `(out, in)`)와 NumPy(`x @ W`는 `(in, out)`) 규약 혼동 | 모듈 생성자에서 `(in_features, out_features)` 규약 고정 및 `validate_linear_shapes`로 전치 여부 진단 |
| **3** | 단일 샘플 추론 시 브로드캐스팅 오작동 | `(784,)` 1D 벡터와 `(784, 128)`을 곱해 배치 축이 사라지거나 편향 가산 오류 발생 | 추론 API 입구에서 `if x.ndim == 1: x = x[np.newaxis, :]` 또는 명시적 `DimensionMismatchError` 발생 |

### [L3] 확장 설계 포인트
- **Pydantic Config 기반 동적 MLP 빌더**: `hidden_dims: list[int]`와 `dropout_rate`를 YAML/Pydantic 스키마로 받아 임의 깊이의 `MLPSequential`을 생성하고, 각 계층에 `BatchNorm` / `LayerNorm` 훅을 삽입할 수 있습니다.
- **MLflow / JSON 아티팩트 로깅**: 순전파 레이어별 활성화 분포(`mean`, `std`)와 총 파라미터 수, 추론 지연 시간(`timer`)을 자동 로깅해 양자화·경량화 전후 회귀 테스트 기준으로 활용합니다.

---

## ⑤ 심화 과제 & 기술 면접 질문 2개

### 심화 과제
1. `02_xor_limitation.py`의 은닉층 게이트 조합을 `(OR + NAND -> AND)` 대신 `(AND + NOR -> NOR)` 또는 **XNOR** 진리표가 되도록 가중치와 편향을 수정하고 결정 경계 PNG를 비교해 보세요.
2. `mlp_layer_module.py`에 `TanhLayer`를 추가하고, `make_surface_defect_dataset(n_samples=64)`의 RGB 이미지 `(B, 3, 32, 32)`를 평탄화(`3072`차원)해 통과시키는 3층 MLP 순전파를 실행해 보세요.

### 기술 면접 질문 & 모범 답변 키워드

1. **Q1. 단층 퍼셉트론으로 XOR 문제를 풀 수 없는 기하학적 이유와 MLP가 이를 해결하는 원리는 무엇인가요?**
   - **모범 답변 키워드**: `선형 분리 불가(Linear Inseparability)`, `단일 초평면(Hyperplane)`, `은닉층 비선형 특징 공간 변환(Feature Space Transformation)`, `비선형 활성화 함수(Step/ReLU/Sigmoid)` — 은닉층이 두 개의 선형 결정 경계(예: NAND, OR)를 조합해 입력 좌표를 선형 분리 가능한 새로운 표현 공간으로 사상(Mapping)하기 때문이며, 비선형 활성화가 없으면 다층 행렬 곱도 단일 선형 변환($W_{eff} = W_1 W_2$)으로 붕괴함을 설명할 수 있어야 합니다.

2. **Q2. 배치 순전파에서 `X @ W + b`의 텐서 Shape 규약과 `b`가 더해질 때 동작하는 브로드캐스팅 메커니즘을 설명하세요.**
   - **모범 답변 키워드**: `X: (B, D_in)`, `W: (D_in, D_out)`, `X @ W: (B, D_out)`, `b: (D_out,)` 또는 `(1, D_out)`, `NumPy Broadcasting(후행 축 정렬 및 크기 1 축 복제 확장)` — 배치 크기 `B`가 1에서 64로 변해도 가중치와 편향의 파라미터 수는 불변임을 짚어야 합니다.
