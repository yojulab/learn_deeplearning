# Chapter 03 `L3_advanced` — 비등방성 손실 곡면 옵티마이저 궤적 비교

> 상위 챕터: [ch03_loss_backprop/README.md](../README.md) | 공식 교안: [docs/ch03_loss_backprop.md](../../../docs/ch03_loss_backprop.md)

`L3_advanced`에서는 조건수(condition number)가 100인 비등방성(Anisotropic) 타원형 손실 곡면 위에서 **SGD**, **Momentum**, **AdamW**가 동일 초기점 `(-4.0, 1.8)`로부터 최솟값 `(0.0, 0.0)`으로 수렴하는 2D 궤적과 로그 스케일 손실 감소 속도를 비교합니다.

> **왜 `L2_practice` 이후 `L3_advanced`가 필요한가?**: 정확한 기울기를 구해도 실제 신경망 손실 곡면은 협곡(비등방성) 형태라 단순 SGD는 진동하며 정체됩니다. Optimizer별 수렴 궤적 차이를 이해해야 현업에서 학습률과 Weight Decay를 근거 있게 튜닝할 수 있습니다. (한계: 2D 합성 곡면이므로 실제 고차원 신경망에서는 일반화 성능과 메모리 사용량도 함께 비교 필요 → `Ch.4`)

## 1. 옵티마이저 궤적 실험 구조 (`optimizer_trajectory_compare.py`)

```mermaid
flowchart LR
    INIT["초기점 w0 = (-4.0, 1.8)"] --> LOSS["anisotropic_loss(w) = 0.05*w0^2 + 5.0*w1^2"]
    LOSS --> SGD["SGD (lr=0.18)"]
    LOSS --> MOM["Momentum (lr=0.06, momentum=0.9)"]
    LOSS --> ADAMW["AdamW (lr=0.22, weight_decay=1e-2)"]
    SGD --> PLOT["2D 등고선 궤적 & Log-Scale 손실 곡선"]
    MOM --> PLOT
    ADAMW --> PLOT
    PLOT --> OUT["ch03_l3_optimizer_trajectories.png & ch03_l3_optimizer_summary.json"]
```

## 2. 스크립트 및 옵티마이저 하이퍼파라미터

| 항목 | 대상 / 심볼 | 설정 값 및 Shape | 설명 |
| :--- | :--- | :--- | :--- |
| 실습 스크립트 | [optimizer_trajectory_compare.py](./optimizer_trajectory_compare.py) | `w (2,)`, `pts (T+1, 2)` | `anisotropic_loss`, `run_optimizer_trace`, `plot_optimizer_comparison` |
| **SGD** | `torch.optim.SGD` | `lr=0.18` | 가파른 축(`w1`)에서 진동이 커 완만한 축(`w0`) 수렴이 느림 |
| **Momentum** | `torch.optim.SGD` | `lr=0.06`, `momentum=0.9` | 진동 방향은 상쇄하고 일관된 경사 방향(`w0`)으로 가속 |
| **AdamW** | `torch.optim.AdamW` | `lr=0.22`, `weight_decay=1e-2` | 1·2차 모멘트로 축별 곡률 차이를 정규화해 안정적 수렴 |

## 3. CLI 옵션 및 산출물

| CLI 플래그 / 산출물 | 값 / 경로 | 설명 |
| :--- | :--- | :--- |
| `--epochs` | 기본값 `5` (`steps = epochs * 10 = 50`) | 옵티마이저 업데이트 스텝 배수 |
| `--dry-run` | 활성화 시 `steps = 4` | 빠른 스모크 테스트 실행 |
| 그래프 산출물 | `data/outputs/ch03_l3_optimizer_trajectories.png` | 좌측 2D 등고선 궤적 + 우측 로그 스케일 손실 곡선 |
| 요약 리포트 | `data/outputs/ch03_l3_optimizer_summary.json` | 스텝 수, 소요 시간(`elapsed_ms`), 옵티마이저별 최종 손실·좌표 |

```bash
python chapters/ch03_loss_backprop/L3_advanced/optimizer_trajectory_compare.py --epochs 5
```
