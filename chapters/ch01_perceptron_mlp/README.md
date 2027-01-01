# Chapter 01. 퍼셉트론 한계와 MLP 순전파 (`ch01_perceptron_mlp`)

> 상위 허브: [chapters/README.md](../README.md) | 상세 교안: [docs/ch01_perceptron_mlp.md](../../docs/ch01_perceptron_mlp.md)

단층 퍼셉트론의 선형 분리 한계(XOR 문제)부터 은닉층 결합을 통한 비선형 공간 변환, 배치 행렬 곱 기반 MLP 순전파(`(B, D_in) -> (B, H) -> (B, C)`), 그리고 실무 모듈화(`LinearLayer`, `MLPSequential`)와 차원 불일치 방어 코드(`DimensionMismatchError`)까지 단계별로 구현합니다.

---

## 1. 학습 로드맵 & 순전파 데이터 흐름

```mermaid
flowchart LR
    START["입력 배치 X (B, 784)"] --> VAL["shape_validator: 차원 계약 검증"]
    VAL --> FC1["LinearLayer fc1 (784 -> 128)"]
    FC1 --> ACT1["ReLULayer relu1 (B, 128)"]
    ACT1 --> FC2["LinearLayer fc2 (128 -> 64)"]
    FC2 --> ACT2["ReLULayer relu2 (B, 64)"]
    ACT2 --> HEAD["LinearLayer head (64 -> 10)"]
    HEAD --> LOGITS["출력 로짓 Logits (B, 10)"]
```

---

## 2. 디렉터리 및 실습 파일 안내

| 단계 | 하위 폴더 / 파일 | 포맷 | `shared/` 의존성 | 핵심 주제 및 주요 심볼 |
| :--- | :--- | :---: | :---: | :--- |
| **L1 기초** | [L1_intro/README.md](./L1_intro/README.md) | `.py` + `.ipynb` | 없음 | 개념 직관 및 시각화 3쌍 |
| L1-01 | [01_single_perceptron.py](./L1_intro/01_single_perceptron.py) · [ipynb](./L1_intro/01_single_perceptron.ipynb) | `.py` / `.ipynb` | 없음 | `SinglePerceptron`, AND/OR 결정 경계 |
| L1-02 | [02_xor_limitation.py](./L1_intro/02_xor_limitation.py) · [ipynb](./L1_intro/02_xor_limitation.ipynb) | `.py` / `.ipynb` | 없음 | `train_single_perceptron_on_xor`, `forward_xor_two_layer` |
| L1-03 | [03_numpy_mlp_forward.py](./L1_intro/03_numpy_mlp_forward.py) · [ipynb](./L1_intro/03_numpy_mlp_forward.ipynb) | `.py` / `.ipynb` | 없음 | `init_two_layer_params`, `forward_two_layer_mlp` |
| **L2 실전** | [L2_practice/README.md](./L2_practice/README.md) | `.py` 전용 | 있음 | 실무 계층 추상화 및 Shape 검증 2종 |
| L2-01 | [mlp_layer_module.py](./L2_practice/mlp_layer_module.py) | `.py` | `shared` | `LinearLayer`, `ReLULayer`, `MLPSequential` |
| L2-02 | [shape_validator.py](./L2_practice/shape_validator.py) | `.py` | `shared` | `DimensionMismatchError`, `validate_linear_shapes`, `safe_linear_forward` |

---

## 3. 단계별 텐서 Shape 및 실행 요약

| 단계 / 스크립트 | 주요 입력 텐서 Shape | 주요 출력 텐서 Shape | 기본 CLI 실행 예시 | 생성 산출물 |
| :--- | :--- | :--- | :--- | :--- |
| `L1-01` | `x: (4, 2)` | `preds: (4,)`, `zz: (120, 120)` | `python chapters/ch01_perceptron_mlp/L1_intro/01_single_perceptron.py --epochs 20` | `L1_intro/outputs/ch01_01_and_or_perceptron.png` |
| `L1-02` | `x: (4, 2)` | `hidden_pts: (4, 2)`, `y_two: (4,)` | `python chapters/ch01_perceptron_mlp/L1_intro/02_xor_limitation.py --epochs 20` | `L1_intro/outputs/ch01_02_xor_solution.png` |
| `L1-03` | `x_batch: (B, 784)` | `z1: (B, 128)`, `logits: (B, 10)` | `python chapters/ch01_perceptron_mlp/L1_intro/03_numpy_mlp_forward.py --batch-size 16` | `L1_intro/outputs/ch01_03_mlp_forward_shapes.png` |
| `L2-01` | `x_all: (N, 784)` | `logits: (B, 10)`, `y_pred: (N,)` | `python chapters/ch01_perceptron_mlp/L2_practice/mlp_layer_module.py --batch-size 16` | `data/outputs/ch01_mlp_layer_summary.{png,json}` |
| `L2-02` | `x_ok: (8, 784)` + 오류 4종 | `out_ok: (8, 128)` | `python chapters/ch01_perceptron_mlp/L2_practice/shape_validator.py --dry-run` | `data/outputs/ch01_shape_validation_report.json` |

---

## 4. 빠른 스모크 테스트 (`--dry-run`)

```bash
python chapters/ch01_perceptron_mlp/L1_intro/01_single_perceptron.py --dry-run
python chapters/ch01_perceptron_mlp/L1_intro/02_xor_limitation.py --dry-run
python chapters/ch01_perceptron_mlp/L1_intro/03_numpy_mlp_forward.py --dry-run
python chapters/ch01_perceptron_mlp/L2_practice/mlp_layer_module.py --dry-run
python chapters/ch01_perceptron_mlp/L2_practice/shape_validator.py --dry-run
```
