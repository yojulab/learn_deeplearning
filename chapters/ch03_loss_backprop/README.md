# Chapter 03. 손실 함수, 수치 미분 & 역전파 (`ch03_loss_backprop`)

> 상위 허브: [chapters/README.md](../README.md) | 공식 교안: [docs/ch03_loss_backprop.md](../../docs/ch03_loss_backprop.md)

이 챕터에서는 분류 손실 함수(MSE vs Cross-Entropy)의 기울기 포화 특성부터 중앙 차분 수치 미분, 연쇄 법칙(Chain Rule) 기반 2층 MLP 수동 역전파, PyTorch `Autograd` 3자 정밀 검증, 깊이별(5층 vs 20층) 기울기 소실 진단, 비등방성 손실 곡면에서의 옵티마이저 수렴 궤적 비교까지 단계별로 학습합니다.

## 1. 챕터 학습 흐름 (`L1` → `L2` → `L3`)

```mermaid
flowchart LR
    L1_1["01_mse_cross_entropy.py (MSE vs BCE/CE)"] --> L1_2["02_numerical_gradient.py (중앙 차분 GD)"]
    L1_2 --> L1_3["03_manual_backprop_2layer.py (2층 수동 역전파)"]
    L1_3 --> L2_1["autograd_verifier.py (수동 vs Autograd vs 수치)"]
    L2_1 --> L2_2["gradient_vanishing_logger.py (5L vs 20L Norm)"]
    L2_2 --> L3_1["optimizer_trajectory_compare.py (SGD/Momentum/AdamW)"]
```

## 2. 난이도별 하위 디렉터리 구성

### 왜 배우는가 · 현업 적용 예시 · 이전 한계와 해결

| 기법/기능 | 사용 이유 & 업무 예시 | 이전 방식의 한계 → 해결점 | 부족한 점(주의/보완) |
| :--- | :--- | :--- | :--- |
| **MSE vs Cross-Entropy(CE)** | 분류 오답에 강한 페널티 부여(불량 오탐·미탐 비용 최소화) | Sigmoid+MSE는 정답에서 멀어도 기울기가 포화 → CE 로그 손실로 큰 오차에 큰 기울기 유지 | 원-핫 과신 시 과적합 가능 → Label Smoothing·클래스 가중치로 보완 |
| **수치 미분 & 수동 역전파** | 커스텀 연산·오류 진단 시 기울기 정확성 검증(연구/코어 엔진 디버깅) | 수치 미분은 파라미터마다 순전파 필요($O(P)$) → 연쇄법칙 역전파로 1회 패스에 전체 기울기 산출 | 수동 구현은 계층 변경 시 실수 위험 높음 → Autograd + 3자 검증기로 방어 |
| **Gradient Norm 로거 & Optimizer** | 20층 이상 깊은 망 기울기 소실 진단 및 비등방성 곡면 수렴 가속 | 바닐라 SGD는 협곡 곡면에서 진동·정체 → Momentum/AdamW로 방향성·적응형 보폭 확보 | AdamW는 메모리 사용량 증가 및 하이퍼파라미터(LR, Weight Decay) 튜닝 필요 |

| 단계 | 디렉터리 | 학습 초점 | `shared/` 의존성 | 대표 산출물 (`data/outputs/`) |
| :--- | :--- | :--- | :---: | :--- |
| **`L1_intro`** | [L1_intro/README.md](./L1_intro/README.md) | MSE vs CE, 수치 미분, Chain Rule 2층 MLP 수동 역전파 | 없음 (Colab 단독) | `ch03_l1_mse_vs_ce.png`, `ch03_l1_numerical_gd.png`, `ch03_l1_manual_backprop.png` |
| **`L2_practice`** | [L2_practice/README.md](./L2_practice/README.md) | `float64` 3자 기울기 검증기, 5층/20층 레이어 Gradient Norm 로거 | 사용 | `ch03_l2_autograd_verify.json`, `ch03_l2_gradient_vanishing.png`, `ch03_l2_grad_norms.json` |
| **`L3_advanced`** | [L3_advanced/README.md](./L3_advanced/README.md) | 조건수 100 비등방성 곡면 위 SGD · Momentum · AdamW 비교 | 사용 | `ch03_l3_optimizer_trajectories.png`, `ch03_l3_optimizer_summary.json` |

## 3. 전체 실습 파일 및 텐서 규격 요약

| 단계 | 스크립트 / 노트북 | 핵심 심볼 | 주요 텐서 Shape | 실행 예시 |
| :--- | :--- | :--- | :--- | :--- |
| `L1` | [01_mse_cross_entropy.py](./L1_intro/01_mse_cross_entropy.py) · [ipynb](./L1_intro/01_mse_cross_entropy.ipynb) | `binary_losses_and_grads_np`, `softmax_cross_entropy_np` | `logits (N,)` / `(B, C)` | `python chapters/ch03_loss_backprop/L1_intro/01_mse_cross_entropy.py --dry-run` |
| `L1` | [02_numerical_gradient.py](./L1_intro/02_numerical_gradient.py) · [ipynb](./L1_intro/02_numerical_gradient.ipynb) | `numerical_gradient_1d`, `numerical_gradient_nd` | `w (2,)`, `path_2d (T+1, 2)` | `python chapters/ch03_loss_backprop/L1_intro/02_numerical_gradient.py --dry-run` |
| `L1` | [03_manual_backprop_2layer.py](./L1_intro/03_manual_backprop_2layer.py) · [ipynb](./L1_intro/03_manual_backprop_2layer.ipynb) | `ManualTwoLayerMLP`, `make_spiral_data` | `x (B, 2)` → `logits (B, 3)` | `python chapters/ch03_loss_backprop/L1_intro/03_manual_backprop_2layer.py --dry-run` |
| `L2` | [autograd_verifier.py](./L2_practice/autograd_verifier.py) | `manual_forward_backward`, `verify_trial` | `x (8, 6)` → `logits (8, 4)` | `python chapters/ch03_loss_backprop/L2_practice/autograd_verifier.py --epochs 5` |
| `L2` | [gradient_vanishing_logger.py](./L2_practice/gradient_vanishing_logger.py) | `DeepProbeMLP`, `measure_gradient_norms` | `x (32, 64)` → `logits (32, 10)` | `python chapters/ch03_loss_backprop/L2_practice/gradient_vanishing_logger.py --epochs 5` |
| `L3` | [optimizer_trajectory_compare.py](./L3_advanced/optimizer_trajectory_compare.py) | `anisotropic_loss`, `run_optimizer_trace` | `w (2,)`, `pts (T+1, 2)` | `python chapters/ch03_loss_backprop/L3_advanced/optimizer_trajectory_compare.py --epochs 5` |
