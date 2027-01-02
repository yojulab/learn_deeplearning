# Chapter 04 `L2_practice` — YAML 설정 분리 학습기 & 체크포인트 Resume

> 상위 챕터: [ch04_pytorch_mnist/README.md](../README.md) | 공식 교안: [docs/ch04_pytorch_mnist.md](../../../docs/ch04_pytorch_mnist.md)

`L2_practice`에서는 하이퍼파라미터를 코드에서 분리해 YAML 파일로 주입하는 `yaml_trainer.py`와, Best/Last 체크포인트 저장·중단 재개(Resume)·Early Stopping 수명 주기를 검증하는 `checkpoint_manager.py`를 다룹니다.

> **왜 `L1_intro` 이후 `L2_practice`가 필요한가?**: `L1`의 최소 루프는 실험 설정이 코드에 섞여 있고 학습 도중 장애가 나면 처음부터 다시 돌려야 합니다. YAML 설정 분리와 체크포인트 Resume/Early Stopping으로 실무 재현성과 운영 안정성을 확보합니다. (한계: FP32·고정 LR 기반이라 대규모 모델에서 메모리/속도 최적화가 필요 → `L3_advanced`)

## 1. YAML 학습 및 Checkpoint Resume 수명 주기

```mermaid
flowchart TD
    YAML["default_mnist_mlp.yaml 로드 + CLI 오버라이드"] --> CFG["ConfigurableMLP & Optimizer 생성"]
    CFG --> EPOCH["run_epoch (Train / Eval)"]
    EPOCH --> ART["curves.png · cm.png · report.json 저장"]
    P1["Phase 1: 1 -> interrupt_epoch 학습"] --> SAVE["CheckpointManager.step() -> last_model.pt / best_model.pt"]
    SAVE --> P2["Phase 2: restore(last_model.pt) 후 이어 학습"]
    P2 --> ES["bad_epochs >= patience 시 Early Stopping & best_model.pt 검증"]
```

## 2. 파일 구성 및 핵심 심볼

| 파일 | 역할 및 핵심 심볼 | 모델 / 데이터 규격 | 주요 산출물 |
| :--- | :--- | :--- | :--- |
| [default_mnist_mlp.yaml](./default_mnist_mlp.yaml) | 실험·데이터·모델·학습 기본 설정 (`mnist_mlp_yaml_baseline`) | `num_samples=600`, `val_ratio=0.2`, `hidden_dims=[256, 128]`, `optimizer=adamw` | - |
| [yaml_trainer.py](./yaml_trainer.py) | `ConfigurableMLP`, `load_config`, `build_dataloaders`, `build_optimizer`, `run_epoch`, `train_from_config` | `x (B, 1, 28, 28)` → `logits (B, 10)` | `data/outputs/ch04_l2_yaml_trainer_curves.png`, `ch04_l2_yaml_trainer_cm.png`, `ch04_l2_yaml_trainer_report.json` |
| [checkpoint_manager.py](./checkpoint_manager.py) | `SimpleDigitMLP`, `CheckpointManager` (`step`, `restore` with `weights_only=True`), `_run_phase` | `400` 샘플 (`320` train / `80` val), `x (B, 1, 28, 28)` → `(B, 10)` | `checkpoints/ch04_mnist/best_model.pt`, `last_model.pt`, `data/outputs/ch04_l2_checkpoint_curves.png`, `ch04_l2_checkpoint_report.json` |

## 3. CLI 옵션 및 실행 예시

| 스크립트 | 지원 CLI 플래그 | 기본값 / `--dry-run` 동작 | 실행 명령 예시 |
| :--- | :--- | :--- | :--- |
| `yaml_trainer.py` | `--config`, `--epochs`, `--dry-run` | `config=default_mnist_mlp.yaml` / `--dry-run` 시 `epochs=2, num_samples=160` | `python chapters/ch04_pytorch_mnist/L2_practice/yaml_trainer.py --epochs 5` |
| `checkpoint_manager.py` | `--epochs`, `--patience`, `--dry-run` | `epochs=6`, `patience=3` / `--dry-run` 시 `total_epochs=2` (1+1 Resume) | `python chapters/ch04_pytorch_mnist/L2_practice/checkpoint_manager.py --epochs 6 --patience 3` |
