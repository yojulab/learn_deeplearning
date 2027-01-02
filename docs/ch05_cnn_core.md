# Ch05. CNN 핵심 원리: Conv2d · Pooling · 수용영역 & 경량 블록

```mermaid
flowchart LR
    L1["L1 입문: Conv2d / Pooling / Feature Map Hook"] --> L2["L2 실전: ConvBNReLU + CustomDefectCNN & RF 계산기"]
    L2 --> L3["L3 심화: Standard vs Residual vs DepthwiseSep 비교"]
```

## 기술 사용 이유 · 실무 업무 예시 · 한계와 보완

| 기법/기능 | 사용 이유 & 실무 업무 예시 | 이전 방식의 한계 → 본 기술 해결점 | 부족한 점(한계) & 보완 방향 |
| :--- | :--- | :--- | :--- |
| **`Conv2d` & Pooling** | 표면 스크래치·찍힘·얼룩 국소 2D 패턴 추출(비전 검사, 의료 영상) | MLP `Flatten` 공간 파괴·파라미터 폭증 → 가중치 공유 커널·풀링 | 얕은 망은 큰 결함 미포착 → 수용영역(RF) 설계 필수 |
| **RF 계산기 & GAP 헤드** | 학습 전 결함 크기 커버리지 검증·가변 해상도 대응(다중 카메라) | 경험적 적층·고정 FC 입력 오류 → 정적 RF 검증 + `AdaptiveAvgPool2d` | 유효 RF(ERF)는 중앙 집중 → Feature Map/Grad-CAM 점검 |
| **Residual vs DepthwiseSep** | 깊은 망 기울기 보존·엣지 연산량 절감(실시간 인라인 검사) | 단순 스택 기울기 소실·고비용 → Skip Connection·분리형 합성곱 | DWConv 채널 결합 약화 → `1x1 Pointwise` 병행·성능 확인 |

## 1. 학습 목표 & 현장 문제

### 학습 목표
- `nn.Conv2d`의 커널 크기($K$), 스트라이드($S$), 패딩($P$), 팽창($D$)이 출력 공간 해상도와 수용영역(Receptive Field)에 미치는 영향을 수식과 코드로 검증한다.
- `MaxPool2d`, `AvgPool2d`, `AdaptiveAvgPool2d`의 연산 특성과 해상도 독립적 분류 헤드(`GAP`) 설계 원리를 이해한다.
- `Conv-BN-ReLU-Pool` 표준 모듈화 블록을 구축하고, `Standard Conv` vs `Residual Block` vs `Depthwise-Separable Conv`의 파라미터·MACs·기울기 전파 특성을 정량 비교한다.

### 현장 문제 (산업 비전 검사 시나리오)
> **현장 상황**: 2D 금속 표면 검사 라인에서 기존 MLP(Flatten 기반) 모델은 카메라 해상도가 `32x32`에서 `48x48`로 바뀌거나 결함 위치가 3픽셀만 이동해도 정확도가 급락한다. 또한 불량 결함 크기가 `10px` 이상인 스크래치까지 포착하려면 수용영역이 충분해야 하며, 엣지 장비 배포를 위해 MACs 연산량도 통제해야 한다.

---

## 2. 핵심 원리 & `[L1]` 기능별 코드 안내

### 2.1 `Conv2d` 출력 크기 공식과 에지 필터
출력 공간 크기 $(H_{out}, W_{out})$는 다음 공식으로 결정됩니다.

$$H_{out} = \left\lfloor \frac{H_{in} + 2P - D(K - 1) - 1}{S} \right\rfloor + 1$$

- **커널($K$)**: 지역 패턴 추출 범위 (홀수 `3x3`, `5x5`가 대칭 패딩에 유리)
- **패딩($P$)**: 경계 정보 보존 (`same` 출력 유지 시 $S=1, D=1$에서 $P=(K-1)//2$)
- **스트라이드($S$)**: 다운샘플링 간격

👉 실습 파일: [`01_conv2d_operation.py`](../chapters/ch05_cnn_core/L1_intro/01_conv2d_operation.py)

### 2.2 `MaxPool2d` vs `AvgPool2d` & `AdaptiveAvgPool2d`
- **`MaxPool2d`**: 윈도우 내 최대 응답을 선택해 미세 점 결함이나 강한 에지 피크를 희석 없이 보존합니다.
- **`AvgPool2d`**: 배경 평균화에 유리하나 희소한 결함 신호가 약해질 수 있습니다.
- **`AdaptiveAvgPool2d((1, 1))`**: 입력 공간 크기에 관계없이 `(B, C, 1, 1)`을 출력해 해상도 변화에 따른 `Linear` 차원 불일치를 원천 차단합니다.

👉 실습 파일: [`02_pooling_layers.py`](../chapters/ch05_cnn_core/L1_intro/02_pooling_layers.py)

### 2.3 중간 Feature Map 추출과 계층적 표현
`register_forward_hook`을 이용하면 얕은 층(`conv1`)의 에지/색상 응답이 깊은 층(`conv2`)의 추상적 패턴으로 재조합되는 과정을 채널 그리드로 확인할 수 있습니다.

👉 실습 파일: [`03_feature_map_viz.py`](../chapters/ch05_cnn_core/L1_intro/03_feature_map_viz.py)

---

## 3. 실무 모듈화 & `[L2]` 통합 구현

### 3.1 `Conv-BN-ReLU-Pool` 기반 커스텀 CNN 분류기
실무 코드에서는 `Conv2d(bias=False) -> BatchNorm2d -> ReLU`를 하나의 재사용 모듈(`ConvBNReLU`)로 캡슐화합니다. `BatchNorm2d` 내부에 편향(shift $\beta$) 역할이 포함되므로 앞선 `Conv2d`의 `bias=False` 설정으로 불필요한 파라미터를 제거합니다.

👉 통합 구현: [`custom_cnn_classifier.py`](../chapters/ch05_cnn_core/L2_practice/custom_cnn_classifier.py)

```bash
python chapters/ch05_cnn_core/L2_practice/custom_cnn_classifier.py --epochs 8
```

### 3.2 레이어 구성 기반 수용영역(RF) & Shape 자동 계산기
깊은 네트워크 설계 시 실제 학습 전 수용영역($RF_l$)과 누적 스트라이드($J_l$)를 정적으로 계산해 타겟 결함 크기를 덮는지 검증해야 합니다.

$$RF_l = RF_{l-1} + (K_{eff, l} - 1) \cdot J_{l-1}, \quad J_l = J_{l-1} \cdot S_l$$

👉 자동 계산기: [`receptive_field_calc.py`](../chapters/ch05_cnn_core/L2_practice/receptive_field_calc.py)

```bash
python chapters/ch05_cnn_core/L2_practice/receptive_field_calc.py --input-size 32
```

---

## 4. 트러블슈팅 Top 3 & `[L3]` 확장

### 트러블슈팅 Top 3
1. **`RuntimeError: mat1 and mat2 shapes cannot be multiplied`**
   - **원인**: `Flatten()` 직전 Feature Map의 `(H, W)`가 입력 이미지 크기 변경에 따라 바뀌었으나 `Linear` 입력 차원이 고정된 경우.
   - **해결**: `Linear` 직전에 `nn.AdaptiveAvgPool2d((1, 1))`을 배치해 입력 해상도와 무관하게 `(B, C, 1, 1)`로 정규화합니다.
2. **깊은 Conv 스택에서 초기 층 기울기 소실 (`grad_norm -> 0`)**
   - **원인**: `Conv-BN-ReLU`만 직렬로 8층 이상 쌓으면 역전파 시 연쇄 곱셈으로 입력 인접 층 기울기가 급감합니다.
   - **해결**: `ResidualBlock`의 `out + identity` 항등 경로(Skip Connection)를 도입해 기울기가 감쇠 없이 초기 층까지 직접 흐르게 합니다.
3. **고해상도/대채널 환경에서 연산량(MACs) 폭증**
   - **원인**: 표준 $3 \times 3$ 합성곱은 $C_{in} \times C_{out} \times 9$의 연산 비용을 요구합니다.
   - **해결**: `Depthwise(groups=C_in) + Pointwise(1x1)` 분리형 합성곱으로 파라미터와 MACs를 약 $1/8 \sim 1/9$ 수준으로 절감합니다.

### `[L3]` 아키텍처 효율·기울기 전파 정량 비교
`StandardConvBlock`, `ResidualBlock`, `DepthwiseSeparableBlock`의 파라미터 수, 순전파 MACs, 8층 스택 역전파 기울기 L2 노름을 동일 조건에서 비교합니다.

👉 심화 실험: [`resblock_vs_depthwise_flops.py`](../chapters/ch05_cnn_core/L3_advanced/resblock_vs_depthwise_flops.py)

```bash
python chapters/ch05_cnn_core/L3_advanced/resblock_vs_depthwise_flops.py --epochs 5 --channels 64
```

---

## 5. 심화 과제 & 기술 면접 질문 2개

### 심화 과제
1. [`receptive_field_calc.py`](../chapters/ch05_cnn_core/L2_practice/receptive_field_calc.py)의 `default_architectures()`에 `stacked_3x3`과 동등한 수용영역을 가지면서 파라미터 수가 더 적은 **Dilated Conv 조합**을 추가하고, 실제 `nn.Sequential` 출력 Shape와 100% 일치함을 확인하세요.
2. [`resblock_vs_depthwise_flops.py`](../chapters/ch05_cnn_core/L3_advanced/resblock_vs_depthwise_flops.py)를 `--depth 12`로 실행해 `StandardConv`와 `ResidualBlock`의 1번 층(입력 인접 층) 기울기 노름 차이를 분석하세요.

### 기술 면접 질문 & 모범 답변 키워드
1. **Q1. VGG처럼 `5x5`나 `7x7` 단일 커널 대신 `3x3` 커널을 여러 층 겹쳐 쌓는 이유는 무엇인가요?**
   - **모범 답변 키워드**: **동일 수용영역(Effective Receptive Field)**(`3x3` 2층 = `5x5`, 3층 = `7x7`), **파라미터 및 MACs 절감**($2 \times 9C^2 = 18C^2 < 25C^2$, $3 \times 9C^2 = 27C^2 < 49C^2$), **비선형성(ReLU) 증가**를 통한 표현력 향상.
2. **Q2. Depthwise Separable Convolution이 표준 Convolution보다 가벼운 이유와 트레이드오프는 무엇인가요?**
   - **모범 답변 키워드**: **공간 필터링(Depthwise, `groups=C_in`)과 채널 결합(Pointwise, `1x1`)의 분리**, 연산량 비율 $\frac{1}{C_{out}} + \frac{1}{K^2}$(3x3 기준 약 8~9배 감소), 트레이드오프는 **메모리 대역폭/커널 런치 오버헤드** 및 소형 채널에서의 표현력 저하 가능성.
