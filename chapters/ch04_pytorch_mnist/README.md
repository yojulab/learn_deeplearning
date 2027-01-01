# Chapter 04. PyTorch 핵심 API & MNIST 실전 파이프라인 (`ch04_pytorch_mnist`)

> 상위 허브: [chapters/README.md](../README.md) | 공식 교안: [docs/ch04_pytorch_mnist.md](../../docs/ch04_pytorch_mnist.md)

이 챕터에서는 PyTorch `Tensor`의 메모리 연속성(`contiguous`), 브로드캐스팅, 디바이스 이동부터 커스텀 `Dataset`/`DataLoader`, `nn.Module` 최소 학습 루프, YAML 설정 주입 엔진(`yaml_trainer`), 체크포인트 저장/재개(Resume) 및 Early Stopping(`checkpoint_manager`), 그리고 Warmup + Cosine LR · Gradient Clipping · `torch.amp` 혼합 정밀도 학습(`amp_lr_scheduler_trainer`)까지 실무형 파이프라인을 단계별로 구축합니다.

## 1. 챕터 학습 흐름 (`L1` → `L2` → `L3`)

```mermaid
flowchart LR
    L1_1["01_tensor_basics.py (Tensor · View/Reshape · Device)"] --> L1_2["02_dataset_dataloader.py (Dataset · DataLoader)"]
    L1_2 --> L1_3["03_mnist_mlp_train.py (MNISTMLP 최소 루프)"]
    L1_3 --> L2_1["yaml_trainer.py + default_mnist_mlp.yaml"]
    L2_1 --> L2_2["checkpoint_manager.py (Resume · Early Stopping)"]
    L2_2 --> L3_1["amp_lr_scheduler_trainer.py (Warmup · Clip · AMP)"]
```

## 2. 난이도별 하위 디렉터리 구성

| 단계 | 디렉터리 | 학습 초점 | `shared/` 의존성 | 대표 산출물 (`data/outputs/` · `checkpoints/`) |
| :--- | :--- | :--- | :---: | :--- |
| **`L1_intro`** | [L1_intro/README.md](./L1_intro/README.md) | Tensor 기초, 커스텀 Dataset/DataLoader, MNIST MLP 학습 루프 | 없음 (Colab 단독) | `ch04_l1_tensor_device_bench.png`, `ch04_l1_sample_digits.png`, `ch04_l1_mnist_mlp_curve.png` |
| **`L2_practice`** | [L2_practice/README.md](./L2_practice/README.md) | YAML 기반 설정 분리 학습기, Resume & Early Stopping 체크포인트 관리 | 사용 | `ch04_l2_yaml_trainer_*.png/json`, `checkpoints/ch04_mnist/best_model.pt`, `last_model.pt`, `ch04_l2_checkpoint_*` |
| **`L3_advanced`** | [L3_advanced/README.md](./L3_advanced/README.md) | ResidualMLP + Linear Warmup Cosine LR + Grad Clipping + `torch.amp` | 사용 | `ch04_l3_amp_lr_schedule.png`, `ch04_l3_amp_training_curves.png`, `ch04_l3_amp_report.json` |

## 3. 전체 실습 파일 및 텐서 규격 요약

| 단계 | 스크립트 / 설정 / 노트북 | 핵심 심볼 | 주요 텐서 Shape | 실행 예시 |
| :--- | :--- | :--- | :--- | :--- |
| `L1` | [01_tensor_basics.py](./L1_intro/01_tensor_basics.py) · [ipynb](./L1_intro/01_tensor_basics.ipynb) | `select_device`, `demo_tensor_creation_and_shapes`, `demo_broadcasting` | `x (4, 1, 28, 28)` → `(4, 784)` | `python chapters/ch04_pytorch_mnist/L1_intro/01_tensor_basics.py --dry-run` |
| `L1` | [02_dataset_dataloader.py](./L1_intro/02_dataset_dataloader.py) · [ipynb](./L1_intro/02_dataset_dataloader.ipynb) | `SyntheticDigitDataset`, `make_offline_digits`, `standardize_digit` | `bx (B, 1, 28, 28)`, `by (B,)` | `python chapters/ch04_pytorch_mnist/L1_intro/02_dataset_dataloader.py --dry-run` |
| `L1` | [03_mnist_mlp_train.py](./L1_intro/03_mnist_mlp_train.py) · [ipynb](./L1_intro/03_mnist_mlp_train.ipynb) | `MNISTMLP`, `train_one_epoch`, `evaluate` | `x (B, 1, 28, 28)` → `logits (B, 10)` | `python chapters/ch04_pytorch_mnist/L1_intro/03_mnist_mlp_train.py --dry-run` |
| `L2` | [yaml_trainer.py](./L2_practice/yaml_trainer.py) · [default_mnist_mlp.yaml](./L2_practice/default_mnist_mlp.yaml) | `ConfigurableMLP`, `load_config`, `train_from_config` | `x (B, 1, 28, 28)` → `logits (B, 10)` | `python chapters/ch04_pytorch_mnist/L2_practice/yaml_trainer.py --epochs 5` |
| `L2` | [checkpoint_manager.py](./L2_practice/checkpoint_manager.py) | `CheckpointManager`, `SimpleDigitMLP`, `_run_phase` | `x (B, 1, 28, 28)` → `logits (B, 10)` | `python chapters/ch04_pytorch_mnist/L2_practice/checkpoint_manager.py --epochs 6 --patience 3` |
| `L3` | [amp_lr_scheduler_trainer.py](./L3_advanced/amp_lr_scheduler_trainer.py) | `ResidualMLP`, `build_warmup_cosine_scheduler`, `_create_grad_scaler` | `x (B, 1, 28, 28)` → `h (B, 256)` → `(B, 10)` | `python chapters/ch04_pytorch_mnist/L3_advanced/amp_lr_scheduler_trainer.py --epochs 6 --warmup-epochs 2` |
