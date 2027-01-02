# Chapter 02. 활성화 함수(Activation Functions) & 다중분류 순전파

> **과정**: 딥러닝 기초 & CNN 원리 | **실습 환경**: NumPy 기반 순수 구현 & `shared` 공통 모듈 연동

```mermaid
flowchart LR
    L1A["L1-01 Sigmoid/Tanh 포화 분석"] --> L1B["L1-02 ReLU/LeakyReLU/GELU/SiLU"]
    L1B --> L1C["L1-03 Stable Softmax (Max Subtraction)"]
    L1B --> L2A["L2-01 다층 순전파 벤치마크 (Depth=6)"]
    L1C --> L2B["L2-02 MulticlassPredictor (Top-K · 엔트로피)"]
```

---

## 기술 사용 이유 · 실무 업무 예시 · 한계와 보완

| 기법/기능 | 사용 이유 & 실무 업무 예시 | 이전 방식의 한계 → 본 기술 해결점 | 부족한 점(한계) & 보완 방향 |
| :--- | :--- | :--- | :--- |
| **Sigmoid / Tanh** | 이진 확률(`0~1`)·양음(`-1~1`) 게이트 출력(불량 위험 점수화) | 계단 함수 미분 불가 → 매끄러운 도함수 확보 | 포화 구간(`|z| >= 4`) 기울기 소실로 깊은 은닉층 부적합 |
| **ReLU / LeakyReLU / GELU / SiLU** | 깊은 은닉층의 비선형 표현력 및 기울기 유지 | Sigmoid 포화·선형 누적 붕괴 → 양수 기울기 보존·음수 완화 | ReLU는 **Dead ReLU** 위험 → He 초기화·LeakyReLU/GELU |
| **Stable Softmax & Temperature** | 다중 결함(`normal`/`scratch`/`dent`/`stain`) 확률·신뢰도 산출 | 단순 `exp(z)` 오버플로우(`NaN`) → `z - max(z)` 수치 안정화 | 과도한 확신 가능 → Temperature 보정·Calibration 병행 |

---

## ① 학습 목표 & 현장 문제

### 학습 목표
- `Sigmoid`와 `Tanh`의 출력 범위, Zero-Centered 특성, 포화 구간($|z| > 4$)에서의 **기울기 소실(Vanishing Gradient)** 원인을 도함수와 함께 분석합니다.
- `ReLU`, `LeakyReLU`, `GELU`, `SiLU(Swish)`의 음수 영역 처리 방식과 다층 순전파 시 출력 분산·**Dead ReLU** 비율 차이를 정량 비교합니다.
- **Max Subtraction($z - \max(z)$)** 으로 수치 오버플로우(`inf / inf -> NaN`)를 방지하는 Stable Softmax를 구현하고, `Temperature` 스케일링과 `Top-K` 예측기 파이프라인을 모듈화합니다.

### 현장 문제 시나리오
> 6층 이상 깊이의 결함 분류 모델을 학습·서빙하던 중 두 가지 장애가 보고되었습니다.
> 1. **학습 정체**: Sigmoid 은닉층을 깊게 쌓자 마지막 층 직전 활성값 표준편차가 0에 가깝게 붕괴하거나, 반대로 ReLU 층에서 음수 편향으로 뉴런의 60% 이상이 항상 `0`만 출력하는 Dead ReLU 현상이 발생했습니다.
> 2. **서빙 NaN 장애**: 학습된 분류기에서 특정 이상 샘플이 들어와 로짓 값이 `[1000.0, 1001.0, 999.0]`처럼 커지자 `np.exp(logits)`가 `inf`로 넘치면서 예측 확률이 전부 `NaN`으로 반환되었습니다.

---

## ② 핵심 원리 & [L1] 기능별 코드 안내

모든 `[L1]` 스크립트는 `shared` 의존성 없이 Colab/로컬에서 독립 실행되며, Jupytext(`# %%`) 마커와 `--epochs`, `--dry-run` 옵션을 제공합니다.

| 단계 | 파일 | 핵심 원리 | 주요 확인 포인트 |
| :--- | :--- | :--- | :--- |
| L1-01 | [01_sigmoid_tanh.py](../chapters/ch02_activation_forward/L1_intro/01_sigmoid_tanh.py) | Sigmoid/Tanh 출력 & 도함수 | $\sigma'_{\max}=0.25$ vs $\tanh'_{\max}=1.0$, $|z|\ge 4$ 포화 |
| L1-02 | [02_relu_variants.py](../chapters/ch02_activation_forward/L1_intro/02_relu_variants.py) | ReLU·LeakyReLU·GELU·SiLU | 음수 영역 기울기 유지와 정규분포 출력 분포 |
| L1-03 | [03_softmax_probability.py](../chapters/ch02_activation_forward/L1_intro/03_softmax_probability.py) | Stable Softmax & Temperature | Max subtraction 오버플로우 방지 및 $T$별 분포 |

### 핵심 수식 요약
1. **Sigmoid vs Tanh 도함수**:
   $$\sigma'(z) = \sigma(z)(1 - \sigma(z)) \le 0.25, \qquad \tanh'(z) = 1 - \tanh^2(z) \le 1.0$$
2. **수치 안정화 + Temperature Softmax**:
   $$\text{softmax}(z_i; T) = \frac{\exp\left(\frac{z_i - \max_j z_j}{T}\right)}{\sum_k \exp\left(\frac{z_k - \max_j z_j}{T}\right)}$$

```bash
python chapters/ch02_activation_forward/L1_intro/01_sigmoid_tanh.py
python chapters/ch02_activation_forward/L1_intro/02_relu_variants.py
python chapters/ch02_activation_forward/L1_intro/03_softmax_probability.py
```

---

## ③ 실무 모듈화 & [L2] 통합 구현

`[L2]` 단계에서는 다층 신경망 깊이별 활성화 분포를 측정하는 벤치마크 도구와, 실전 분류기 로짓 `(B, C)`를 확률·신뢰도·엔트로피·Top-K로 변환하는 예측기 모듈을 [shared/utils.py](../shared/utils.py), [shared/metrics.py](../shared/metrics.py)와 연동해 구현합니다.

- **[activation_benchmark.py](../chapters/ch02_activation_forward/L2_practice/activation_benchmark.py)**
  - `make_synthetic_mnist()` 배치 `(B, 784)`를 `depth=6, width=128` 네트워크에 통과시키며 6종 활성화 함수(`sigmoid`, `tanh`, `relu`, `leaky_relu`, `gelu`, `silu`)별 출력 표준편차(`std`)와 Dead/Saturation 비율을 비교합니다.
  - 결과는 `data/outputs/ch02_activation_benchmark.png` 및 `ch02_activation_benchmark.json`으로 저장됩니다.
- **[multiclass_predictor.py](../chapters/ch02_activation_forward/L2_practice/multiclass_predictor.py)**
  - `MulticlassPredictor(class_names, temperature)`: 로짓 `(B, C)`에 `temperature_softmax`를 적용해 `predict_proba`, `predict_top_k(k=3)`, 예측 엔트로피 $H(p) = -\sum p \log(p + \epsilon)$를 산출합니다.
  - `make_surface_defect_dataset()`(`normal`, `scratch`, `dent`, `stain` 4클래스) 기반으로 `ch02_multiclass_topk.png` 및 `ch02_multiclass_predictions.json`을 생성합니다.

```bash
python chapters/ch02_activation_forward/L2_practice/activation_benchmark.py --epochs 1 --dry-run
python chapters/ch02_activation_forward/L2_practice/multiclass_predictor.py --temperature 1.0 --top-k 3
```

---

## ④ 트러블슈팅 Top 3 & [L3] 확장

### 트러블슈팅 Top 3

| 순위 | 증상 / 에러 | 근본 원인 | 해결 전략 |
| :---: | :--- | :--- | :--- |
| **1** | Softmax 출력이 `NaN`으로 반환됨 | 큰 양수 로짓(`z > 709`)에 `np.exp(z)`를 직접 호출해 `float64` `inf / inf` 발생 | 행 단위 최댓값 `np.max(z, axis=-1, keepdims=True)`을 뺀 뒤 지수 연산 수행 |
| **2** | 깊은 ReLU 층에서 특정 채널 출력이 전부 `0` | 큰 음수 편향 또는 Xavier 초기화 사용으로 모든 입력이 0 이하 영역에 갇힘(Dead ReLU) | ReLU 계열에는 **He 초기화**(`sqrt(2 / fan_in)`)를 적용하고, `LeakyReLU`/`GELU`/`SiLU`로 대체 |
| **3** | Temperature `T=0` 또는 음수 입력 시 `ZeroDivisionError` | `logits / T` 전 유효성 검사 누락 | 진입부에서 `if temperature <= 0: raise ValueError(...)` 가드 강제 |

### [L3] 확장 설계 포인트
- **Temperature Scaling 기반 신뢰도 보정(Confidence Calibration)**: 검증 세트에서 NLL(Negative Log-Likelihood)을 최소화하는 최적 온도 $T^*$를 탐색하면 모델의 Top-1 정확도를 유지하면서도 과신(Overconfidence)을 줄여 ECE(Expected Calibration Error)를 개선할 수 있습니다.
- **불확실성 기반 휴먼 인 더 루프(HITL) 라우팅**: `MulticlassPredictor`가 계산한 예측 엔트로피가 임계치를 초과하는 샘플만 자동 판정에서 제외해 검사자 재검토 큐로 라우팅할 수 있습니다.

---

## ⑤ 심화 과제 & 기술 면접 질문 2개

### 심화 과제
1. `activation_benchmark.py`에서 `relu`의 초기화 방식을 `he` 대신 `xavier`(`gain=1.0`)로 변경해 `depth=8`로 실행한 뒤, 마지막 층의 출력 `std`가 어떻게 감소하는지 JSON 리포트로 비교하세요.
2. `multiclass_predictor.py`를 `--temperature 0.3`과 `--temperature 2.5`로 각각 실행해 Top-1 신뢰도(`confidence`)와 엔트로피(`entropy`) 변화를 기록하고, 저신뢰 샘플 필터링 임계값을 제안해 보세요.

### 기술 면접 질문 & 모범 답변 키워드

1. **Q1. Softmax 계산 시 `logits - max(logits)`를 빼도 확률 결과가 수학적으로 동일한 이유와, 이를 적용하지 않았을 때 발생하는 문제는 무엇인가요?**
   - **모범 답변 키워드**: `지수 함수의 이동 불변성(Shift Invariance)`, `분자·분모 공통 인수 exp(-c) 상쇄`, `부동소수점 오버플로우(Overflow -> inf/inf = NaN)`, `언더플로우(Underflow -> 0/0)` — $\frac{e^{z_i - c}}{\sum_j e^{z_j - c}} = \frac{e^{-c}e^{z_i}}{e^{-c}\sum_j e^{z_j}}$로 수학적으로 항등이며, $c = \max(z)$를 쓰면 지수의 최댓값이 0이 되어 `exp(0) = 1.0`으로 안정화됨을 설명해야 합니다.

2. **Q2. Sigmoid 대신 ReLU나 GELU/SiLU를 깊은 신경망 은닉층에 사용하는 이유와, 각 함수의 트레이드오프를 설명하세요.**
   - **모범 답변 키워드**: `기울기 소실(Vanishing Gradient)`, `Sigmoid 최대 도함수 0.25 & Non-Zero-Centered`, `ReLU 양수 영역 기울기 1 (비포화)`, `Dead ReLU(음수 기울기 0)`, `GELU/SiLU의 부드러운(Smooth) 음수 곡률 및 확률적 게이팅` — ReLU는 계산이 빠르고 양수 영역 기울기 소실이 없으나 Dead ReLU 위험이 있으며, GELU/SiLU는 0 부근에서 미분 가능하고 음수 정보도 일부 보존해 현대 심층 모델에 유리하다는 점을 대비해야 합니다.
