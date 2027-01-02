# Chapter 01 — `[L2_practice]` MLP 계층 모듈화 및 Shape 검증기

> 상위 챕터: [ch01_perceptron_mlp/README.md](../README.md) | 상세 교안: [docs/ch01_perceptron_mlp.md](../../../docs/ch01_perceptron_mlp.md)

`L2_practice`에서는 순수 NumPy 계층을 재사용 가능한 클래스(`LinearLayer`, `ReLULayer`, `MLPSequential`)로 추상화하고, `shared/` 공통 모듈(`shared.config`, `shared.metrics`, `shared.utils`)과 연동해 차원 계약 위반(`DimensionMismatchError`)을 사전 차단하고 정량 리포트를 `data/outputs/`에 저장합니다.

> **왜 `L1_intro` 이후 `L2_practice`가 필요한가?**: `L1`의 함수형 일회성 코드는 계층이 늘거나 입력 해상도가 바뀔 때 유지보수가 어렵고 NumPy 브로드캐스팅으로 차원 버그가 조용히 숨겨집니다. 클래스 추상화와 명시적 Shape 검증기로 실무 코드의 안정성을 확보합니다. (한계: 가중치 자동 학습·비선형 활성화 포화 해결은 아직 미구현 → `Ch.2`, `Ch.3`)

---

## 1. 모듈 협력 구조 (`MLPSequential` & `shape_validator`)

```mermaid
classDiagram
    class LayerProtocol {
        +str name
        +forward(x) ndarray
        +num_params() int
    }
    class LinearLayer {
        +int in_features
        +int out_features
        +ndarray weight
        +ndarray bias
        +forward(x) ndarray
        +num_params() int
    }
    class ReLULayer {
        +forward(x) ndarray
        +num_params() int
    }
    class MLPSequential {
        +list layers
        +forward(x, trace) tuple
        +predict_classes(x) ndarray
        +total_params() int
    }
    LayerProtocol <|.. LinearLayer
    LayerProtocol <|.. ReLULayer
    MLPSequential o-- LayerProtocol
```

---

## 2. 스크립트별 핵심 클래스·함수 및 산출물

| 파일 | 핵심 클래스 / 함수 | 입력 및 계층 구성 | `data/outputs/` 산출물 |
| :--- | :--- | :--- | :--- |
| [mlp_layer_module.py](./mlp_layer_module.py) | `LayerProtocol`, `LinearLayer`, `ReLULayer`, `MLPSequential`, `plot_layer_norms` | `make_synthetic_mnist` `(N, 784)` (`N=32` or `96`)<br>`784 -> 128 -> 64 -> 10` (`109,386` params) | `ch01_mlp_layer_summary.png`<br>`ch01_mlp_layer_summary.json` |
| [shape_validator.py](./shape_validator.py) | `DimensionMismatchError`, `validate_linear_shapes`, `safe_linear_forward`, `run_validation_suite` | 정상 `(8, 784)` 1종 + 오류 4종<br>(`w_valid: (784, 128)`, `b_valid: (128,)`) | `ch01_shape_validation_report.json` |

---

## 3. CLI 옵션 및 Shape 검증 케이스 상세

| 스크립트 | CLI 옵션 (기본값) | 주요 검증 항목 / 출력 지표 | 비고 |
| :--- | :--- | :--- | :--- |
| `mlp_layer_module.py` | `--epochs` (`1`), `--batch-size` (`16`), `--dry-run` | 계층별 `in_shape`, `out_shape`, `params`, `mean`, `std`, `elapsed_ms`, `untrained_baseline_accuracy` | He 초기화 `sqrt(2 / in_features)` 적용 |
| `shape_validator.py` | `--epochs` (`1`), `--dry-run` | `valid_2d_batch`, `unflattened_4d_image` (`(8, 1, 28, 28)`), `missing_batch_1d` (`(784,)`), `transposed_weight` (`(128, 784)`), `mismatched_bias` (`(64,)`) | 모든 오류 케이스에 수정 `hint` 문자열 포함 |

---

## 4. 실행 예시

```bash
python chapters/ch01_perceptron_mlp/L2_practice/mlp_layer_module.py --epochs 1 --batch-size 16
python chapters/ch01_perceptron_mlp/L2_practice/shape_validator.py --epochs 1 --dry-run
```
