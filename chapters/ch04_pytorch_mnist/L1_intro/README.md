# Chapter 04 `L1_intro` — Tensor 기초 · Dataset/DataLoader · MNIST MLP 루프

> 상위 챕터: [ch04_pytorch_mnist/README.md](../README.md) | 공식 교안: [docs/ch04_pytorch_mnist.md](../../../docs/ch04_pytorch_mnist.md)

`L1_intro`는 `shared/` 의존성 없이 단독 실행되는 3쌍의 `.py`/`.ipynb` 실습입니다. PyTorch `Tensor`의 뷰/연속성 및 브로드캐스팅 규칙을 익히고, 오프라인 합성 숫자 이미지 기반 커스텀 `Dataset`/`DataLoader`와 `nn.Module` 최소 학습·검증 루프를 구현합니다.

> **왜 `L1_intro` 단계가 필요한가?**: NumPy 수동 미분에서 벗어나 GPU 가속과 자동 배치 로딩을 쓰려면 `Tensor` 메모리 연속성(`contiguous`), `Dataset`, `nn.Module` 최소 루프를 정확히 이해해야 합니다. (한계: 하이퍼파라미터가 코드에 하드코딩되어 있고 중단 시 복구·재현성이 부족 → `L2_practice`)

## 1. MNIST MLP 학습 및 데이터 파이프라인 (`02` · `03`)

```mermaid
flowchart LR
    RAW["합성 MNIST (N, 1, 28, 28) / --download"] --> DS["Dataset (__getitem__ 전처리)"]
    DS --> DL["DataLoader 미니배치 (B, 1, 28, 28)"]
    DL --> FLAT["nn.Flatten() (B, 784)"]
    FLAT --> FC1["Linear(784, 128) + ReLU + Dropout(0.2)"]
    FC1 --> FC2["Linear(128, 10) -> logits (B, 10)"]
    FC2 --> STEP["CrossEntropyLoss -> backward -> Adam.step()"]
```

## 2. 파일 목록 및 핵심 함수·클래스

| 파일 (`.py` / `.ipynb`) | 주요 함수 · 클래스 | 핵심 Tensor Shape | 생성 산출물 (`data/outputs/` 또는 `outputs/`) |
| :--- | :--- | :--- | :--- |
| [01_tensor_basics.py](./01_tensor_basics.py) · [ipynb](./01_tensor_basics.ipynb) | `select_device`, `demo_tensor_creation_and_shapes`, `demo_broadcasting`, `demo_device_transfer_and_benchmark` | `x (4, 1, 28, 28)` → `(4, 784)`, `batch_imgs (8, 3, 16, 16)`, `a_cpu (256, 256)` | `ch04_l1_tensor_device_bench.png` |
| [02_dataset_dataloader.py](./02_dataset_dataloader.py) · [ipynb](./02_dataset_dataloader.ipynb) | `make_offline_digits`, `SyntheticDigitDataset`, `standardize_digit`, `save_sample_grid` | `images (200, 1, 28, 28)`, `bx (B, 1, 28, 28)`, `by (B,)` | `ch04_l1_sample_digits.png` |
| [03_mnist_mlp_train.py](./03_mnist_mlp_train.py) · [ipynb](./03_mnist_mlp_train.ipynb) | `make_offline_mnist`, `load_dataloaders`, `MNISTMLP`, `train_one_epoch`, `evaluate` | `x (B, 1, 28, 28)` → `logits (B, 10)` | `ch04_l1_mnist_mlp_curve.png` |

## 3. CLI 옵션 및 실행 방법

| 스크립트 | 지원 CLI 플래그 | 기본값 / `--dry-run` 동작 | 실행 명령 예시 |
| :--- | :--- | :--- | :--- |
| `01_tensor_basics.py` | `--epochs`, `--dry-run` | `epochs=5` (256×256 행렬곱 반복 횟수) / `--dry-run` 시 `iters=2` | `python chapters/ch04_pytorch_mnist/L1_intro/01_tensor_basics.py --epochs 5` |
| `02_dataset_dataloader.py` | `--epochs`, `--batch-size`, `--dry-run` | `epochs=3`, `batch_size=32` / `--dry-run` 시 `epochs=1`, 2배치 확인 | `python chapters/ch04_pytorch_mnist/L1_intro/02_dataset_dataloader.py --batch-size 32` |
| `03_mnist_mlp_train.py` | `--epochs`, `--batch-size`, `--lr`, `--download`, `--dry-run` | `epochs=5`, `batch_size=32`, `lr=1e-3` / `--dry-run` 시 `epochs=2` | `python chapters/ch04_pytorch_mnist/L1_intro/03_mnist_mlp_train.py --epochs 5` |
