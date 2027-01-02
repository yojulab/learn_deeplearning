# Chapter 03 `L1_intro` — 손실 함수 · 수치 미분 · 수동 역전파 입문

> 상위 챕터: [ch03_loss_backprop/README.md](../README.md) | 공식 교안: [docs/ch03_loss_backprop.md](../../../docs/ch03_loss_backprop.md)

`L1_intro`는 `shared/` 모듈 의존성 없이 Colab 및 로컬 환경에서 단독 실행되는 3쌍의 `.py`/`.ipynb` 실습으로 구성됩니다. 손실 함수의 기울기 포화, 중앙 차분 수치 미분, 연쇄 법칙(Chain Rule) 기반 2층 MLP 수동 역전파를 순차적으로 구현합니다.

> **왜 `L1_intro` 단계가 필요한가?**: 프레임워크의 `loss.backward()`만 호출하면 MSE 포화나 연쇄법칙 부호 실수 같은 학습 정체 원인을 놓치기 쉽습니다. 소형 NumPy 모델로 수동 미분과 수치 미분을 직접 대조해 원리를 체득합니다. (한계: 수동 구현의 정밀 검증 자동화와 깊은 망 기울기 추적이 없음 → `L2_practice`)

## 1. 수동 역전파 텐서 흐름 (`03_manual_backprop_2layer.py`)

```mermaid
flowchart LR
    X["입력 x (B, 2)"] --> Z1["z1 = x @ W1 + b1 (B, 48)"]
    Z1 --> A1["a1 = ReLU(z1) (B, 48)"]
    A1 --> LOG["logits = a1 @ W2 + b2 (B, 3)"]
    LOG --> CE["Softmax Cross-Entropy Loss"]
    CE -. "d_logits = (P - Y) / B" .-> DW2["dW2 = a1.T @ d_logits"]
    CE -. "da1 = d_logits @ W2.T" .-> DZ1["dz1 = da1 * (z1 > 0)"]
    DZ1 -. "dW1 = x.T @ dz1" .-> UPD["SGD Step (lr=0.45)"]
```

## 2. 파일 목록 및 핵심 함수·클래스

| 파일 (`.py` / `.ipynb`) | 주요 함수 · 클래스 | 핵심 Tensor / Array Shape | 생성 산출물 (`data/outputs/` 또는 `outputs/`) |
| :--- | :--- | :--- | :--- |
| [01_mse_cross_entropy.py](./01_mse_cross_entropy.py) · [ipynb](./01_mse_cross_entropy.ipynb) | `sigmoid_np`, `binary_losses_and_grads_np`, `softmax_cross_entropy_np`, `verify_with_pytorch` | `logits (N,)`, `multi_logits (B, C)` | `ch03_l1_mse_vs_ce.png` |
| [02_numerical_gradient.py](./02_numerical_gradient.py) · [ipynb](./02_numerical_gradient.ipynb) | `numerical_gradient_1d`, `numerical_gradient_nd`, `run_gd_1d`, `run_gd_2d` | `w (2,)`, `path_2d (T+1, 2)` | `ch03_l1_numerical_gd.png` |
| [03_manual_backprop_2layer.py](./03_manual_backprop_2layer.py) · [ipynb](./03_manual_backprop_2layer.ipynb) | `make_spiral_data`, `ManualTwoLayerMLP` (`forward`, `softmax_ce_loss_and_grad`, `backward`, `step`, `predict`) | `x (B, 2)`, `w1 (2, 48)`, `w2 (48, 3)`, `logits (B, 3)` | `ch03_l1_manual_backprop.png` |

## 3. CLI 옵션 및 실행 방법

| 스크립트 | 지원 CLI 플래그 | 기본값 / `--dry-run` 동작 | 실행 명령 예시 |
| :--- | :--- | :--- | :--- |
| `01_mse_cross_entropy.py` | `--epochs`, `--dry-run` | `epochs=8` / `--dry-run` 시 `epochs=2` (`z0=-4.0, y=1.0` 수렴 비교) | `python chapters/ch03_loss_backprop/L1_intro/01_mse_cross_entropy.py --epochs 8` |
| `02_numerical_gradient.py` | `--epochs`, `--dry-run` | `steps=epochs*2` (`epochs=8`) / `--dry-run` 시 `steps=3` (`h=1e-5`) | `python chapters/ch03_loss_backprop/L1_intro/02_numerical_gradient.py --dry-run` |
| `03_manual_backprop_2layer.py` | `--epochs`, `--dry-run` | `epochs=5` (`40 steps/epoch`) / `--dry-run` 시 `1 epoch × 2 steps` | `python chapters/ch03_loss_backprop/L1_intro/03_manual_backprop_2layer.py --epochs 5` |
