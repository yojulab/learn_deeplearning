# Chapter 03. 손실 함수, 수치 미분 & 역전파 (Loss Functions & Backpropagation)

```mermaid
flowchart LR
    L1["L1 직관: MSE vs BCE · 수치 미분 · 2층 수동 역전파"] --> L2["L2 검증: Autograd 3자 대조 · 5층 vs 20층 기울기 소실"]
    L2 --> L3["L3 최적화: 비등방성 곡면 SGD · Momentum · AdamW 궤적"]
```

---

## 기술 사용 이유 · 실무 업무 예시 · 한계와 보완

| 기법/기능 | 사용 이유 & 실무 업무 예시 | 이전 방식의 한계 → 본 기술 해결점 | 부족한 점(한계) & 보완 방향 |
| :--- | :--- | :--- | :--- |
| **MSE vs Cross-Entropy** | 분류 오답에 강한 페널티 부여(불량 오탐·미탐 비용 최소화) | Sigmoid+MSE 기울기 포화 → CE 로그 손실로 큰 오차에 큰 기울기 유지 | 원-핫 과신 과적합 가능 → Label Smoothing·가중치 적용 |
| **연쇄법칙 역전파 & 3자 검증** | 커스텀 레이어/손실 기울기 정확성 확보(코어 엔진 디버깅) | 수치 미분 $O(P)$ 비용 폭증 → 역전파 1회 패스 + `float64` Autograd 대조 | 수동 구현은 계층 변경 시 실수 위험 → **Ch.4 Autograd** |
| **Grad Norm & Optimizer** | 20층 기울기 소실 진단 및 협곡 곡면 수렴 가속 | 바닐라 SGD 진동·정체 → Momentum/AdamW로 방향성·적응 보폭 확보 | AdamW 메모리 증가·LR/Weight Decay 튜닝 필요 |

---

## 1. 학습 목표 & 현장 문제

### 학습 목표
- 분류 문제에서 MSE 대비 Cross-Entropy 손실 함수가 기울기 포화(Gradient Saturation) 없이 빠르게 수렴하는 수학적 이유를 설명할 수 있다.
- 중앙 차분(Central Difference) 수치 미분을 구현하고, 연쇄 법칙(Chain Rule) 기반 2층 MLP 수동 역전파 기울기를 PyTorch `Autograd`와 정량적으로(`allclose`) 대조 검증할 수 있다.
- 신경망 깊이(5층 vs 20층)와 활성화 함수(Sigmoid vs ReLU)에 따른 레이어별 Gradient Norm 소실 현상을 진단하고, 비등방성 손실 곡면에서 SGD·Momentum·AdamW의 수렴 거동을 비교할 수 있다.

### 현장 문제 시나리오
> **"분류 모델의 학습 초기 Loss가 꼼짝도 하지 않거나, 20층 이상 깊은 모델을 쌓았을 때 앞단 레이어 가중치가 전혀 업데이트되지 않습니다. Autograd를 신뢰하기 전, 기울기가 실제로 올바르게 역전파되고 있는지 어떻게 검증하고 진단할 수 있을까요?"**
>
> 실무에서 커스텀 손실 함수·커스텀 레이어·새 활성화 함수를 작성할 때 가장 흔한 버그는 **역전파 부호/차원 오류**와 **초기화·활성화 불일치로 인한 기울기 소실(Vanishing Gradient)** 입니다. 본 챕터에서는 수식 → 수치 검증 → 레이어별 Gradient Norm 로깅 → 옵티마이저 궤적 분석으로 문제를 체계적으로 해결합니다.

---

## 2. 핵심 원리 & `[L1]` 기능별 코드 안내

### 2.1 MSE vs Cross-Entropy & Log-Sum-Exp 안정화
- 시그모이드 출력 $p = \sigma(z)$에 MSE를 적용하면 $\frac{\partial L_{\text{MSE}}}{\partial z} = 2(p - y)p(1 - p)$가 되어, 예측이 크게 틀렸더라도($z = -4, y = 1$) $p(1-p) \approx 0$ 때문에 기울기가 소실됩니다.
- 반면 Binary Cross-Entropy는 $\frac{\partial L_{\text{BCE}}}{\partial z} = p - y$로 오차에 선형 비례해 즉시 복구됩니다.
- 다중 클래스 Softmax Cross-Entropy는 $\max(z)$를 빼주는 Log-Sum-Exp 트릭으로 `exp` 오버플로를 방지합니다.
- 실습 코드: [01_mse_cross_entropy.py](../chapters/ch03_loss_backprop/L1_intro/01_mse_cross_entropy.py)

### 2.2 수치 미분 기반 1D/2D 경사하강법
- 중앙 차분 $\frac{f(x+h) - f(x-h)}{2h}$ ($h = 10^{-5}$)은 전방 차분($O(h)$)보다 정밀한 $O(h^2)$ 근사 오차를 제공합니다.
- 파라미터가 $D$개일 때 수치 미분은 $2D$번의 순전파가 필요하므로 학습용이 아닌 **검증(Gradient Checking)** 용도로 사용합니다.
- 실습 코드: [02_numerical_gradient.py](../chapters/ch03_loss_backprop/L1_intro/02_numerical_gradient.py)

### 2.3 Chain Rule 기반 2층 MLP 수동 역전파
- `Linear(2, H) -> ReLU -> Linear(H, C) -> Softmax Cross-Entropy` 구조에서 순전파 시 중간 텐서(`x`, `z1`, `a1`)를 캐시합니다.
- 역전파에서는 $\frac{\partial L}{\partial \text{logits}} = \frac{1}{B}(P - Y_{\text{onehot}})$에서 출발해 행렬 전치 곱(`a1.T @ d_logits`, `d_logits @ w2.T`)과 ReLU 마스크(`z1 > 0`)를 순차 전파해 비선형 나선(Spiral) 데이터를 분류합니다.
- 실습 코드: [03_manual_backprop_2layer.py](../chapters/ch03_loss_backprop/L1_intro/03_manual_backprop_2layer.py)

---

## 3. 실무 모듈화 & `[L2]` 통합 구현

### 3.1 수동 역전파 vs Autograd 자동 검증기 (`autograd_verifier.py`)
- 실무에서는 커스텀 연산이나 최적화 커널을 작성할 때 **수동 기울기 vs `torch.autograd.grad` vs 중앙 차분 수치 미분** 3자 일치를 `float64` 정밀도(`torch.allclose(atol=1e-7, rtol=1e-5)`)로 자동 테스트합니다.
- 실행 및 산출물: `data/outputs/ch03_l2_autograd_verify.json`
- 실습 코드: [autograd_verifier.py](../chapters/ch03_loss_backprop/L2_practice/autograd_verifier.py)

```bash
python chapters/ch03_loss_backprop/L2_practice/autograd_verifier.py --epochs 5
```

### 3.2 깊이별 레이어 Gradient Norm 로거 (`gradient_vanishing_logger.py`)
- 5층 vs 20층 MLP에서 `Sigmoid + Xavier`와 `ReLU + Kaiming` 조합을 비교해 입력 측 첫 번째 레이어부터 출력 헤드까지 `weight.grad.norm(2)`를 수집합니다.
- 20층 Sigmoid 모델에서는 Sigmoid 도함수 최댓값이 $0.25$이기 때문에 층이 깊어질수록 입력 측 기울기가 지수적으로 급감(소실)함을 로그 스케일 그래프(`data/outputs/ch03_l2_gradient_vanishing.png`)와 JSON으로 확인합니다.
- 실습 코드: [gradient_vanishing_logger.py](../chapters/ch03_loss_backprop/L2_practice/gradient_vanishing_logger.py)

```bash
python chapters/ch03_loss_backprop/L2_practice/gradient_vanishing_logger.py --epochs 5
```

---

## 4. 트러블슈팅 Top 3 & `[L3]` 확장

### 트러블슈팅 Top 3
1. **Gradient Check가 `float32`에서 `allclose` 실패하는 현상**
   - 원인: 단정밀도(`float32`) 유효숫자(~7자리) 한계로 차분 폭 $h=10^{-5} \sim 10^{-6}$에서 반올림 오차(Cancellation Error)가 지배적이 됩니다.
   - 해결: 기울기 검증 전용 테스트에서는 반드시 `float64` 정밀도로 변환하고 ReLU 꺾임점($z_1 \approx 0$) 근방을 피해서 검증합니다.
2. **Sigmoid/Tanh 기반 깊은 신경망의 초기 학습 정체**
   - 원인: 20층 이상 직렬 연결 시 $\sigma'(z) \le 0.25$가 누적 곱셈되어 앞단 레이어 Gradient Norm이 $10^{-10}$ 이하로 붕괴합니다.
   - 해결: `ReLU/GELU + Kaiming 초기화`, `LayerNorm/BatchNorm`, 그리고 `Residual Connection(y = x + F(x))`를 적용합니다.
3. **비등방성 손실 곡면(조건수 큰 계곡)에서의 진동·발산**
   - 원인: 가파른 축($w_1$)과 완만한 축($w_0$)의 곡률 차이가 크면 일반 SGD는 가파른 축을 따라 진동하면서 완만한 축으로 전진하지 못합니다.
   - 해결: Momentum(관성 누적) 또는 AdamW(축별 적응적 학습률 스케일링 + Decoupled Weight Decay)를 사용합니다.

### `[L3]` 확장: 비등방성 손실 곡면 옵티마이저 궤적 비교
- 조건수 $\kappa = 100$인 $L(w_0, w_1) = 0.05 w_0^2 + 5.0 w_1^2$ 곡면 위에서 동일 시작점 `(-4.0, 1.8)`로부터 **SGD**, **Momentum**, **AdamW**의 2D 궤적과 로그 스케일 수렴 곡선을 비교합니다.
- 실습 코드: [optimizer_trajectory_compare.py](../chapters/ch03_loss_backprop/L3_advanced/optimizer_trajectory_compare.py)

```bash
python chapters/ch03_loss_backprop/L3_advanced/optimizer_trajectory_compare.py --epochs 5
```

---

## 5. 심화 과제 & 기술 면접 질문 2개

### 심화 과제
1. `03_manual_backprop_2layer.py`의 ReLU 활성화를 LeakyReLU(`alpha=0.01`)로 교체하고, `autograd_verifier.py`에 동일 수식을 반영해 `atol=1e-7` 검증을 통과시키세요.
2. `gradient_vanishing_logger.py`에 Residual Connection이 포함된 `20L_ResReLU` 구성을 추가해 첫 번째 레이어와 마지막 레이어의 Gradient Norm 비율(`L1/Last`) 변화를 비교 리포트로 작성하세요.

### 기술 면접 질문 & 모범 답변 키워드

#### Q1. 분류 문제에서 Sigmoid 출력에 MSE 손실 대신 Binary Cross-Entropy(BCE)를 쓰는 이유를 미분식 관점에서 설명하세요.
- **모범 답변 키워드**:
  - **기울기 포화(Gradient Saturation)**: MSE를 로짓 $z$로 미분하면 $2(\sigma(z) - y)\sigma(z)(1 - \sigma(z))$가 되어 예측 확률이 0이나 1에 가까울수록 $\sigma'(z) \to 0$ 때문에 오차가 커도 업데이트가 멈춤.
  - **선형 오차 비례 기울기**: BCE(또는 `BCEWithLogitsLoss`)는 로그와 시그모이드가 상쇄되어 $\frac{\partial L}{\partial z} = \sigma(z) - y$로 정리되므로 오차가 클수록 큰 기울기를 유지함.
  - **볼록성(Convexity)**: 로지스틱 회귀 기준 BCE는 전역 최솟값이 보장되는 볼록 함수이나 MSE는 비볼록(Non-convex) 형태가 됨.

#### Q2. PyTorch에서 커스텀 역전파(`torch.autograd.Function`)를 구현했을 때 올바르게 동작하는지 어떻게 검증하며, 왜 `float64`를 사용하나요?
- **모범 답변 키워드**:
  - **중앙 차분 수치 미분(Finite Difference)**: $\frac{f(x+h) - f(x-h)}{2h}$로 구한 수치 기울기와 해석적 역전파 기울기를 `torch.allclose` / `torch.autograd.gradcheck`로 비교.
  - **부동소수점 정밀도(`float64`)**: `float32`는 가수가 23비트로 $h=10^{-6}$ 수준 차분 시 감산 소거(Catastrophic Cancellation) 오차가 발생하므로, `float64`에서 `atol=1e-6 ~ 1e-7` 수준으로 검증해야 신뢰 가능.
  - **비미분점 회피**: ReLU처럼 0에서 미분 불가능한 연산은 입력을 0 근방에서 피하거나 임계값을 고려해야 함.
