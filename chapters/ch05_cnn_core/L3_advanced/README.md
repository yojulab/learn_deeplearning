# Ch05-L3 심화: Standard Conv vs Residual Block vs Depthwise-Separable Conv

> **상위 챕터**: [ch05_cnn_core/README.md](../README.md) · **전체 교안**: [docs/ch05_cnn_core.md](../../../docs/ch05_cnn_core.md) · **이전 단계**: [L2_practice/README.md](../L2_practice/README.md)

`L3_advanced/`는 동일 채널 폭(`channels`)과 공간 해상도(`spatial_size`) 조건에서 `StandardConvBlock`, `ResidualBlock`, `DepthwiseSeparableBlock` 3종 블록의 **파라미터 수**, **Forward Hook 기반 Conv2d MACs**, **깊은 스택(depth층) 역전파 기울기 L2 노름**, 그리고 **실제 결함 분류 학습 속도·정확도**를 정량 비교합니다.

> **왜 `L2_practice` 이후 `L3_advanced`가 필요한가?**: 인라인 비전 검사기나 모바일/엣지 장비는 실시간 추론 지연과 메모리 한계가 엄격합니다. 표준 합성곱·Residual·DepthwiseSeparable의 연산량(MACs)과 기울기 전파 차이를 수치로 비교해 적정 백본을 선택합니다. (한계: 성능·속도만으로는 모델의 오분류 근거 설명과 버전 감사가 불가 → `Ch.6`)

---

## 1. 아키텍처 비교 & 평가 파이프라인

```mermaid
flowchart LR
    IN["입력 x (B, C, H, W)"] --> STD["StandardConvBlock: 3x3 Conv -> BN -> ReLU"]
    IN --> RES["ResidualBlock: 3x3 Conv -> BN -> ReLU -> 3x3 Conv -> BN + Shortcut -> ReLU"]
    IN --> DWS["DepthwiseSeparableBlock: 3x3 Depthwise(groups=C) -> 1x1 Pointwise"]
    STD --> MET["MACs Hook + depth-Stack 기울기 L2 노름 + 분류 벤치마크"]
    RES --> MET
    DWS --> MET
```

---

## 2. 블록 구조 및 함수 구성

| 파일 | 클래스 / 함수 | 역할 및 핵심 구현 | 산출물 (`data/outputs/`) |
| :--- | :--- | :--- | :--- |
| [resblock_vs_depthwise_flops.py](./resblock_vs_depthwise_flops.py) | `StandardConvBlock` | 표준 `Conv2d(3x3, p=1, bias=False) -> BatchNorm2d -> ReLU(inplace=False)` | `ch05_l3_flops_grad_comparison.png` |
| [resblock_vs_depthwise_flops.py](./resblock_vs_depthwise_flops.py) | `ResidualBlock` | 2단 3x3 Conv + 항등 경로(`nn.Identity` 또는 `1x1 Conv+BN` shortcut) | `ch05_l3_arch_comparison.json` |
| [resblock_vs_depthwise_flops.py](./resblock_vs_depthwise_flops.py) | `DepthwiseSeparableBlock` | `Conv2d(groups=in_ch, 3x3)` + `Conv2d(1x1)` 분리형 경량 블록 | (상동) |
| [resblock_vs_depthwise_flops.py](./resblock_vs_depthwise_flops.py) | `compute_conv2d_macs`, `measure_deep_stack_gradients`, `evaluate_classification_speed` | `nn.Conv2d`별 `H_out * W_out * C_out * (C_in/groups) * K_h * K_w` 합산, `depth`층 스택 1번~N번 Conv 가중치 기울기 `.norm()` 측정, 4클래스 분류 학습 비교 | (상동) |

---

## 3. CLI 인자 명세

| 인자 | 기본값 | `--dry-run` 시 값 | 설명 |
| :--- | :---: | :---: | :--- |
| `--epochs` | `5` | `1` | 블록별 경량 분류기 비교 학습 에폭 수 |
| `--channels` | `64` | `32` | 비교 블록 채널 폭 (`C`) |
| `--spatial-size` | `32` | `32` | 입력 정방 공간 해상도 (`H=W`) |
| `--depth` | `8` | `4` | `measure_deep_stack_gradients` 스택 깊이 |
| `--dry-run` | `False` | `True` | `channels=32`, `depth=4`, `n_samples=48`, `steps=1` 경량 스모크 실행 |

---

## 4. 실행 예시

```bash
# 기본 64채널, 8층 스택 비교
python chapters/ch05_cnn_core/L3_advanced/resblock_vs_depthwise_flops.py --epochs 5 --channels 64 --depth 8

# 더 깊은 스택(12층)에서 기울기 소실 차이 관찰
python chapters/ch05_cnn_core/L3_advanced/resblock_vs_depthwise_flops.py --epochs 5 --channels 64 --depth 12
```
