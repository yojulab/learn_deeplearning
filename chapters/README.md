# `chapters/` — 딥러닝 기초 & CNN 원리 챕터 및 단계별 실습 허브

6개 챕터(`ch01`~`ch06`)가 모두 동일한 **3단계 난이도 계층(`L1_intro` → `L2_practice` → `L3_advanced`)**으로 구성되어 있습니다.

## 1. 챕터 진행 흐름

```mermaid
flowchart LR
    CH1["Ch.1 퍼셉트론 · MLP"] --> CH2["Ch.2 활성화 함수"]
    CH2 --> CH3["Ch.3 손실 · 역전파"]
    CH3 --> CH4["Ch.4 PyTorch · MNIST"]
    CH4 --> CH5["Ch.5 CNN · 수용영역"]
    CH5 --> CH6["Ch.6 분류 · Grad-CAM · MLflow"]
```

## 2. 하위 폴더(`L1` / `L2` / `L3`) 역할 비교

| 단계 폴더 | 파일 포맷 | `shared/` 의존성 | 학습 목표 | 실행 방식 |
| :--- | :---: | :---: | :--- | :--- |
| **`L1_intro/`** | `.py` + `.ipynb` (1:1) | 없음 (Colab 단독) | 단일 개념·수식·시각화를 기능별로 분해해 직관 습득 | Jupyter/Colab 또는 `python <파일> --dry-run` |
| **`L2_practice/`** | `.py` 전용 (`.ipynb` 금지) | 적극 사용 | 클래스 모듈화, 검증기, YAML 엔진, 체크포인트, Grad-CAM | `python <파일> --epochs N` |
| **`L3_advanced/`** | `.py` 전용 (`.ipynb` 금지) | 적극 사용 | Optimizer 비교, AMP/스케줄러, FLOPs/기울기, MLflow 추적 | `python <파일> --epochs N` |

> **왜 `L1 → L2 → L3` 3단계 분리를 사용하는가?**
> - **도입 이유**: 입문자가 처음부터 YAML 엔진·MLflow·로거까지 결합된 실무 코드를 보면 핵심 수식·원리 파악이 막히고, 반대로 노트북 스크립트만 익히면 현업 코드베이스·자동화 검증(CI)·버전 관리에 적용하지 못합니다.
> - **해결점**: `L1_intro`는 외부 의존 없는 단일 파일로 원리 직관을 확보하고, `L2_practice`는 `shared/` 기반 재사용 모듈·오류 분석(Grad-CAM)을 훈련하며, `L3_advanced`는 연산 최적화(AMP/DWConv)와 실험 감사(MLflow)로 운영 관점을 연결합니다.
> - **부족한 점(실무 전환 시 주의)**: 합성 데이터·소규모 배치 중심이므로 실제 제조 현장 투입 시에는 클래스 불균형, 조명/카메라 편차, 분산 학습(DDP), 배포 서버(ONNX/TensorRT) 검증을 별도로 수행해야 합니다.

## 3. 전체 챕터 × 하위 챕터 내비게이션

| 챕터 | 챕터 README | `L1_intro` | `L2_practice` | `L3_advanced` | 교안 (`docs/`) |
| :---: | :--- | :--- | :--- | :--- | :--- |
| **Ch.1** | [ch01_perceptron_mlp](./ch01_perceptron_mlp/README.md) | [L1 (3쌍)](./ch01_perceptron_mlp/L1_intro/README.md) | [L2 (2개)](./ch01_perceptron_mlp/L2_practice/README.md) | - | [교안](../docs/ch01_perceptron_mlp.md) |
| **Ch.2** | [ch02_activation_forward](./ch02_activation_forward/README.md) | [L1 (3쌍)](./ch02_activation_forward/L1_intro/README.md) | [L2 (2개)](./ch02_activation_forward/L2_practice/README.md) | - | [교안](../docs/ch02_activation_forward.md) |
| **Ch.3** | [ch03_loss_backprop](./ch03_loss_backprop/README.md) | [L1 (3쌍)](./ch03_loss_backprop/L1_intro/README.md) | [L2 (2개)](./ch03_loss_backprop/L2_practice/README.md) | [L3 (1개)](./ch03_loss_backprop/L3_advanced/README.md) | [교안](../docs/ch03_loss_backprop.md) |
| **Ch.4** | [ch04_pytorch_mnist](./ch04_pytorch_mnist/README.md) | [L1 (3쌍)](./ch04_pytorch_mnist/L1_intro/README.md) | [L2 (2개+YAML)](./ch04_pytorch_mnist/L2_practice/README.md) | [L3 (1개)](./ch04_pytorch_mnist/L3_advanced/README.md) | [교안](../docs/ch04_pytorch_mnist.md) |
| **Ch.5** | [ch05_cnn_core](./ch05_cnn_core/README.md) | [L1 (3쌍)](./ch05_cnn_core/L1_intro/README.md) | [L2 (2개)](./ch05_cnn_core/L2_practice/README.md) | [L3 (1개)](./ch05_cnn_core/L3_advanced/README.md) | [교안](../docs/ch05_cnn_core.md) |
| **Ch.6** | [ch06_classification_xai](./ch06_classification_xai/README.md) | [L1 (2쌍)](./ch06_classification_xai/L1_intro/README.md) | [L2 (1개)](./ch06_classification_xai/L2_practice/README.md) | [L3 (1개)](./ch06_classification_xai/L3_advanced/README.md) | [교안](../docs/ch06_classification_xai.md) |
