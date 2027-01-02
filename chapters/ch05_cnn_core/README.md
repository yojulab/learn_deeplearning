# Ch05. CNN 핵심 원리: Conv2d · Pooling · 수용영역 & 경량 블록

> **상위 허브**: [chapters/README.md](../README.md) · **전체 교안**: [docs/ch05_cnn_core.md](../../docs/ch05_cnn_core.md)

본 챕터는 합성곱 계층(`nn.Conv2d`)의 출력 크기·에지 필터 연산, 풀링(`MaxPool2d`, `AvgPool2d`, `AdaptiveAvgPool2d`), 중간 `Feature Map` 시각화(`L1_intro`)에서 출발해, `ConvBNReLU` 모듈화 분류기 및 수용영역(RF) 정적 검증기(`L2_practice`), 그리고 `StandardConvBlock` · `ResidualBlock` · `DepthwiseSeparableBlock`의 파라미터·MACs·기울기 전파 비교(`L3_advanced`)까지 단계적으로 학습합니다.

---

## 1. 학습 아키텍처 & 단계 흐름

```mermaid
flowchart LR
    L1["L1_intro: Conv2d · Pooling · Forward Hook"] --> L2["L2_practice: CustomDefectCNN & RF 계산기"]
    L2 --> L3["L3_advanced: ResBlock vs DepthwiseSep MACs/기울기"]
    L1 -. "독립 실행 (Colab/단독)" .-> OUT1["outputs/*.png"]
    L2 -. "shared/ 연동" .-> OUT2["data/outputs/ 지표 · 체크포인트"]
    L3 -. "shared/ 연동" .-> OUT3["data/outputs/ 아키텍처 비교 리포트"]
```

---

### 왜 배우는가 · 현업 적용 예시 · 이전 한계와 해결

| 기법/기능 | 사용 이유 & 업무 예시 | 이전 방식의 한계 → 해결점 | 부족한 점(주의/보완) |
| :--- | :--- | :--- | :--- |
| **`Conv2d` & Pooling** | 제조 표면 스크래치·찍힘·얼룩 등 국소 2D 패턴 추출(비전 검사, 의료 영상) | MLP `Flatten`은 공간 구조 파괴·파라미터 폭증 → 가중치 공유 커널과 풀링으로 효율적 특징 추출 | 너무 작은 커널/깊이는 넓은 결함을 놓칠 수 있음 → 수용영역(RF) 계산 필수 |
| **수용영역(RF) 계산기 & GAP** | 학습 전 결함 크기 커버리지 검증 및 가변 해상도 대응(다중 카메라 라인) | 경험적 층 쌓기·고정 FC 입력 크기 오류 → 정적 RF/Shape 검증 + `AdaptiveAvgPool2d` 적용 | 이론적 RF보다 유효 RF(ERF)는 중앙에 집중되므로 실제 Feature Map/Grad-CAM 점검 필요 |
| **Residual vs DepthwiseSep** | 깊은 망 기울기 보존 및 엣지 장비 연산량 절감(인라인 실시간 검사기) | 단순 스택은 깊이 증가 시 기울기 소실·고비용 → Skip Connection·분리형 합성곱으로 보완 | DWConv는 채널 간 상호작용이 약해지므로 `1x1 Pointwise` 병행·성능 트레이드오프 확인 |

---

## 2. 단계별 폴더 및 파일 구성

| 단계 | 디렉터리 / 안내 | 핵심 파일 | 주요 학습 내용 | 산출물 경로 |
| :--- | :--- | :--- | :--- | :--- |
| **L1 입문** | [L1_intro/README.md](./L1_intro/README.md) | [01_conv2d_operation.py](./L1_intro/01_conv2d_operation.py), [02_pooling_layers.py](./L1_intro/02_pooling_layers.py), [03_feature_map_viz.py](./L1_intro/03_feature_map_viz.py) (+ `.ipynb` 3개) | `Conv2d` 출력 크기 공식, Sobel 필터, 풀링 비교, `register_forward_hook` 시각화 | `outputs/ch05_l1_*.png` |
| **L2 실전** | [L2_practice/README.md](./L2_practice/README.md) | [custom_cnn_classifier.py](./L2_practice/custom_cnn_classifier.py), [receptive_field_calc.py](./L2_practice/receptive_field_calc.py) | `ConvBNReLU` + `CustomDefectCNN` 4클래스 분류기, `LayerSpec` 기반 RF·Shape 정적 교차 검증 | `data/outputs/ch05_l2_*`, `data/outputs/checkpoints/ch05_custom_cnn.pt` |
| **L3 심화** | [L3_advanced/README.md](./L3_advanced/README.md) | [resblock_vs_depthwise_flops.py](./L3_advanced/resblock_vs_depthwise_flops.py) | `StandardConvBlock` vs `ResidualBlock` vs `DepthwiseSeparableBlock` 파라미터·MACs·깊은 스택 기울기 노름 비교 | `data/outputs/ch05_l3_*` |

---

## 3. 핵심 수식 및 블록 비교 요약

| 항목 | 수식 또는 구조 | 핵심 효과 / 트레이드오프 | 관련 실습 |
| :--- | :--- | :--- | :--- |
| **Conv2d 출력 크기** | `floor((H_in + 2*P - D*(K - 1) - 1) / S) + 1` | 커널 `K`, 스트라이드 `S`, 패딩 `P`, 팽창 `D` 조합으로 해상도 제어 | [01_conv2d_operation.py](./L1_intro/01_conv2d_operation.py) |
| **수용영역(RF) 누적** | `RF_l = RF_{l-1} + (K_eff - 1) * J_{l-1}`, `J_l = J_{l-1} * S_l` | 학습 전 결함 크기 대비 백본 커버리지 정적 검증 | [receptive_field_calc.py](./L2_practice/receptive_field_calc.py) |
| **GAP 분류 헤드** | `AdaptiveAvgPool2d((1, 1)) -> Flatten -> Linear` | 입력 `(H, W)` 변화(24, 32, 48 등)에도 고정 출력 `(B, C, 1, 1)` 보장 | [02_pooling_layers.py](./L1_intro/02_pooling_layers.py), [custom_cnn_classifier.py](./L2_practice/custom_cnn_classifier.py) |
| **Residual vs DepthwiseSep** | `out + identity` vs `groups=C_in` + `1x1 Conv` | Skip Connection으로 기울기 소실 완화 / 분리형 합성곱으로 MACs 대폭 절감 | [resblock_vs_depthwise_flops.py](./L3_advanced/resblock_vs_depthwise_flops.py) |

---

## 4. 빠른 실행 (스모크 테스트)

```bash
# L1 입문 (1스텝/1에폭 스모크 실행)
python chapters/ch05_cnn_core/L1_intro/01_conv2d_operation.py --dry-run
python chapters/ch05_cnn_core/L1_intro/02_pooling_layers.py --dry-run
python chapters/ch05_cnn_core/L1_intro/03_feature_map_viz.py --dry-run

# L2 실전 (커스텀 CNN & 수용영역 계산기)
python chapters/ch05_cnn_core/L2_practice/custom_cnn_classifier.py --dry-run
python chapters/ch05_cnn_core/L2_practice/receptive_field_calc.py --dry-run

# L3 심화 (블록 효율 및 기울기 전파 비교)
python chapters/ch05_cnn_core/L3_advanced/resblock_vs_depthwise_flops.py --dry-run
```
