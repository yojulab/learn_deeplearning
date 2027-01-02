# Chapter 03 `L2_practice` — Autograd 정밀 검증기 & 기울기 소실 로거

> 상위 챕터: [ch03_loss_backprop/README.md](../README.md) | 공식 교안: [docs/ch03_loss_backprop.md](../../../docs/ch03_loss_backprop.md)

`L2_practice`에서는 수동 구현한 역전파가 PyTorch `Autograd` 및 수치 미분과 정확히 일치하는지 `float64` 정밀도로 자동 검증하고, 5층과 20층 MLP에서 활성화 함수·초기화 조합(`Sigmoid + Xavier` vs `ReLU + Kaiming`)에 따른 레이어별 Gradient Norm 변화를 정량 로깅합니다.

> **왜 `L1_intro` 이후 `L2_practice`가 필요한가?**: `L1`의 2층 수동 역전파는 눈으로 확인되지만, 실무 커스텀 연산에서는 `float64` 자동 검증기(`allclose`)로 버그를 잡아야 하며 20층 이상 깊은 망의 기울기 소실을 정량 진단해야 합니다. (한계: 기울기 계산 자체를 넘은 최적화기 선택·수렴 속도 비교가 필요 → `L3_advanced`)

## 1. 검증 및 기울기 진단 파이프라인

```mermaid
flowchart TD
    IN["난수 배치 x (8, 6), y (8,)"] --> MAN["manual_forward_backward (NumPy float64)"]
    IN --> AUTO["autograd_forward_backward (PyTorch float64)"]
    IN --> NUM["numerical_grad_tensor (중앙 차분 eps=1e-6)"]
    MAN --> CHK["torch.allclose 검증 (atol=1e-7, rtol=1e-5)"]
    AUTO --> CHK
    NUM --> CHK
    CHK --> JSON1["ch03_l2_autograd_verify.json"]
    PROBE["DeepProbeMLP (5L/20L × Sigmoid/ReLU)"] --> NORM["collect_weight_grad_norms (L2 Norm)"]
    NORM --> OUT2["ch03_l2_gradient_vanishing.png & ch03_l2_grad_norms.json"]
```

## 2. 스크립트 구성 및 핵심 심볼

| 파일 | 핵심 클래스 · 함수 | 실험 구성 및 텐서 Shape | 산출물 (`data/outputs/`) |
| :--- | :--- | :--- | :--- |
| [autograd_verifier.py](./autograd_verifier.py) | `manual_forward_backward`, `autograd_forward_backward`, `numerical_grad_tensor`, `verify_trial` | `x (8, 6)`, `w1 (6, 10)`, `b1 (10,)`, `w2 (10, 4)`, `b2 (4,)` | `ch03_l2_autograd_verify.json` |
| [gradient_vanishing_logger.py](./gradient_vanishing_logger.py) | `DeepProbeMLP`, `measure_gradient_norms`, `plot_grad_norms` | `5L_Sigmoid`, `20L_Sigmoid`, `5L_ReLU`, `20L_ReLU`, `x (32, 64)` → `logits (32, 10)` | `ch03_l2_gradient_vanishing.png`, `ch03_l2_grad_norms.json` |

## 3. CLI 옵션 및 검증 기준

| 스크립트 | CLI 플래그 | 기본값 / `--dry-run` 동작 | 검증 기준 / 비교 포인트 |
| :--- | :--- | :--- | :--- |
| `autograd_verifier.py` | `--epochs`, `--dry-run` | `epochs=5` (5개 시드 라운드) / `--dry-run` 시 `rounds=1` | 손실 오차 `<= 1e-10`, Autograd `atol=1e-7, rtol=1e-5`, 수치 미분 `atol=1e-6, rtol=1e-4` |
| `gradient_vanishing_logger.py` | `--epochs`, `--dry-run` | `epochs=5` (평균 스텝 수) / `--dry-run` 시 `steps=1` | `20L_Sigmoid`의 입력층/출력층 비율(`L1/Last`) 급감 vs `20L_ReLU`의 기울기 유지 |

```bash
python chapters/ch03_loss_backprop/L2_practice/autograd_verifier.py --epochs 5
python chapters/ch03_loss_backprop/L2_practice/gradient_vanishing_logger.py --epochs 5
```
