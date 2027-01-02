# Ch05-L1 입문: Conv2d · Pooling · Feature Map 시각화

> **상위 챕터**: [ch05_cnn_core/README.md](../README.md) · **전체 교안**: [docs/ch05_cnn_core.md](../../../docs/ch05_cnn_core.md) · **다음 단계**: [L2_practice/README.md](../L2_practice/README.md)

`L1_intro/`는 `shared/` 모듈 의존성 없이 단독 실행(`.py` / `.ipynb` 1:1 쌍)할 수 있는 입문 실습으로 구성되어 있습니다. `Conv2d` 공간 크기 변화와 에지 필터 학습, `MaxPool2d`/`AvgPool2d`/`AdaptiveAvgPool2d` 비교, 그리고 `register_forward_hook`을 이용한 중간 Feature Map 추출을 단계별로 다룹니다.

> **왜 `L1_intro` 단계가 필요한가?**: `Flatten` 기반 MLP의 공간 손실 한계를 극복하려면 커널 합성곱이 에지/결함을 어떻게 보존하고 풀링이 해상도를 어떻게 줄이는지 직접 눈으로 확인해야 합니다. (한계: 소형 데모 모델이라 결함 크기 대비 수용영역(RF) 검증과 4클래스 분류 파이프라인은 없음 → `L2_practice`)

---

## 1. L1 실습 데이터 및 텐서 흐름

```mermaid
flowchart LR
    S1["01_conv2d: (1, 1, 32, 32) 패턴"] --> K1["Sobel 3x3 & 학습 커널 -> (1, 1, 32, 32)"]
    S2["02_pooling: (1, 1, 16, 16) 결함 맵"] --> P2["MaxPool/AvgPool (8x8) & GAP (1x1)"]
    S3["03_fmap: TinyFeatureCNN (B, 3, 32, 32)"] --> H3["Forward Hook -> conv1 (8, 32, 32) / conv2 (16, 16, 16)"]
```

---

## 2. 파일 목록 및 입출력 텐서 Shape

| 스크립트 (`.py`) | 노트북 (`.ipynb`) | 주요 클래스 / 함수 | 입력 및 핵심 중간 텐서 Shape | 저장 산출물 |
| :--- | :--- | :--- | :--- | :--- |
| [01_conv2d_operation.py](./01_conv2d_operation.py) | [01_conv2d_operation.ipynb](./01_conv2d_operation.ipynb) | `compute_conv2d_output_size`, `make_synthetic_pattern`, `run_conv_shape_experiments`, `visualize_edge_filters` | `(2, 3, 32, 32)` -> `(2, 16, H_out, W_out)`, Sobel/학습 입력 `(1, 1, 32, 32)` | `outputs/ch05_l1_conv2d_operation.png` |
| [02_pooling_layers.py](./02_pooling_layers.py) | [02_pooling_layers.ipynb](./02_pooling_layers.ipynb) | `make_activation_with_defect`, `compare_pooling_operations`, `verify_adaptive_pooling_resolution_invariance`, `save_pooling_figure` | 결함 맵 `(1, 1, 16, 16)` -> `Max/Avg (1, 1, 8, 8)`, `Adap4x4 (1, 1, 4, 4)`, `GAP (1, 1, 1, 1)`, 해상도 테스트 `(4, 3, 24/32/48, 24/32/48)` -> `(4, 2)` | `outputs/ch05_l1_pooling_compare.png` |
| [03_feature_map_viz.py](./03_feature_map_viz.py) | [03_feature_map_viz.ipynb](./03_feature_map_viz.ipynb) | `generate_shape_dataset`, `TinyFeatureCNN`, `extract_and_plot_feature_maps` | 입력 `(B, 3, 32, 32)` -> `conv1 (8, 32, 32)` -> `pool1 (B, 8, 16, 16)` -> `conv2 (16, 16, 16)` -> `pool2 (B, 16, 8, 8)` -> `logits (B, 2)` | `outputs/ch05_l1_feature_maps.png` |

---

## 3. CLI 옵션 및 실험 설정

| 파일 | CLI 플래그 | 기본값 | `--dry-run` 동작 | 핵심 검증 포인트 |
| :--- | :--- | :---: | :--- | :--- |
| [01_conv2d_operation.py](./01_conv2d_operation.py) | `--epochs`, `--dry-run` | `epochs=5` | 1스텝 학습(`MSELoss`, `SGD lr=0.05`) | 5가지 `(k, s, p, d)` 조합에 대해 `compute_conv2d_output_size`와 실제 `nn.Conv2d` 출력 Shape 일치 검증 (`assert`) |
| [02_pooling_layers.py](./02_pooling_layers.py) | `--epochs`, `--dry-run` | `epochs=5` | 1스텝 학습(`CrossEntropyLoss`, `Adam lr=1e-2`) | 1픽셀 점 결함 보존(`MaxPool` vs `AvgPool`) 및 `24x24`/`32x32`/`48x48` 해상도 무관 `(B, 2)` 출력 확인 |
| [03_feature_map_viz.py](./03_feature_map_viz.py) | `--epochs`, `--dry-run` | `epochs=5` | 64샘플, 1에폭 학습 | `register_forward_hook`으로 `conv1`·`conv2` 추출 후 반드시 `h1.remove()`, `h2.remove()`로 핸들 해제 |

---

## 4. 실행 예시

```bash
python chapters/ch05_cnn_core/L1_intro/01_conv2d_operation.py --epochs 5
python chapters/ch05_cnn_core/L1_intro/02_pooling_layers.py --epochs 5
python chapters/ch05_cnn_core/L1_intro/03_feature_map_viz.py --epochs 5
```
