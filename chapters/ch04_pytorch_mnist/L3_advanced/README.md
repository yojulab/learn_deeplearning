# Chapter 04 `L3_advanced` — Warmup Cosine LR · Grad Clipping · `torch.amp`

> 상위 챕터: [ch04_pytorch_mnist/README.md](../README.md) | 공식 교안: [docs/ch04_pytorch_mnist.md](../../../docs/ch04_pytorch_mnist.md)

`L3_advanced`에서는 LayerNorm과 잔차 연결(Residual Connection)이 적용된 `ResidualMLP`를 대상으로 **스텝 단위 Linear Warmup + Cosine Annealing 학습률 스케줄러**, **`scaler.unscale_` 이후 Gradient Clipping**, 그리고 디바이스별 **`torch.amp` 혼합 정밀도 학습**을 통합합니다.

> **왜 `L2_practice` 이후 `L3_advanced`가 필요한가?**: 실무 GPU 환경에서는 FP32 고정 학습과 고정 학습률이 메모리 부족·초기 기울기 폭발·느린 수렴을 유발합니다. AMP·Warmup Cosine LR·Gradient Clipping 조합으로 학습 효율과 안정성을 동시에 높입니다. (한계: 이미지를 `Flatten`하는 MLP 구조라 2D 공간 패턴·위치 불변성을 보존하지 못함 → `Ch.5`)

## 1. AMP + Gradient Clipping + LR 스케줄 스텝 순서

```mermaid
flowchart LR
    X["입력 x (B, 1, 28, 28)"] --> AMP["autocast(dtype): ResidualMLP 순전파 -> Loss"]
    AMP --> BWD["scaler.scale(loss).backward()"]
    BWD --> UNS["scaler.unscale_(optimizer)"]
    UNS --> CLIP["clip_grad_norm_(params, max_grad_norm)"]
    CLIP --> STEP["scaler.step(optimizer) -> scaler.update()"]
    STEP --> LR["scheduler.step() (Linear Warmup + Cosine)"]
```

## 2. 스크립트 구성 및 디바이스별 AMP 정책

| 항목 | 심볼 / 대상 | 세부 규격 및 Shape | 설명 |
| :--- | :--- | :--- | :--- |
| 실습 스크립트 | [amp_lr_scheduler_trainer.py](./amp_lr_scheduler_trainer.py) | `x (B, 1, 28, 28)` → `h (B, 256)` → `logits (B, 10)` | `ResidualMLP`, `build_warmup_cosine_scheduler`, `_create_grad_scaler`, `plot_lr_and_grad_norms` |
| **CUDA** | `torch.amp.autocast` + `GradScaler` | `dtype=torch.float16`, `use_scaler=True` | `float16` 혼합 정밀도 및 동적 손실 스케일링 적용 |
| **CPU** | `torch.amp.autocast` | `dtype=torch.bfloat16`, `use_scaler=False` | `bfloat16` 자동 캐스팅(스케일러 비활성) |
| **MPS / `--no-amp`** | FP32 폴백 | `use_amp=False`, `use_scaler=False` | 안전을 위해 FP32 정밀도로 학습 수행 |

## 3. CLI 옵션 및 산출물

| CLI 플래그 / 산출물 | 기본값 / 경로 | 설명 |
| :--- | :--- | :--- |
| `--epochs` | `6` (`--dry-run` 시 `epochs=2`, `n_samples=160`) | 총 학습 에폭 수 |
| `--warmup-epochs` | `2` | 선형 웜업(Linear Warmup) 적용 에폭 수 |
| `--max-grad-norm` | `1.0` | `clip_grad_norm_` L2 클리핑 임계값 |
| `--lr` | `2e-3` | 최대 학습률 (Warmup 직후 기준, 이후 `min_lr_ratio=0.05`까지 Cosine 감소) |
| `--no-amp` | `False` | AMP 비활성화 및 FP32 강제 실행 |
| 산출물 (`data/outputs/`) | `ch04_l3_amp_lr_schedule.png`, `ch04_l3_amp_training_curves.png`, `ch04_l3_amp_report.json` | LR/클리핑 전후 Norm 그래프, 학습 곡선, 메트릭 리포트 |

```bash
python chapters/ch04_pytorch_mnist/L3_advanced/amp_lr_scheduler_trainer.py --epochs 6 --warmup-epochs 2
```
