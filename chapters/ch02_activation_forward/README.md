# Chapter 02. 활성화 함수 & 다중분류 순전파 (`ch02_activation_forward`)

> 상위 허브: [chapters/README.md](../README.md) | 상세 교안: [docs/ch02_activation_forward.md](../../docs/ch02_activation_forward.md)

`Sigmoid`/`Tanh`의 포화 구간(`|z| >= 4`) 기울기 소실 원인부터 `ReLU` 계열(`ReLU`, `LeakyReLU`, `GELU`, `SiLU`)의 음수 처리 및 출력 분포 비교, 수치 오버플로우를 차단하는 Max Subtraction 기반 `Stable Softmax`와 `Temperature` 스케일링, 그리고 6층 순전파 벤치마크 및 `Top-K` 다중분류 예측기 모듈까지 다룹니다.

---

## 1. 학습 로드맵 & 활성화/예측 파이프라인

```mermaid
flowchart LR
    ACT1["L1-01 Sigmoid/Tanh 도함수 및 포화 분석"] --> ACT2["L1-02 ReLU/LeakyReLU/GELU/SiLU 분포 비교"]
    ACT2 --> BENCH["L2-01 activation_benchmark (Depth=6, Width=128)"]
    ACT2 --> SM["L1-03 Stable Softmax (z - max(z)) / T"]
    SM --> PRED["L2-02 MulticlassPredictor (Top-K · 엔트로피)"]
```

---

### 왜 배우는가 · 현업 적용 예시 · 이전 한계와 해결

| 기법/기능 | 사용 이유 & 업무 예시 | 이전 방식의 한계 → 해결점 | 부족한 점(주의/보완) |
| :--- | :--- | :--- | :--- |
| **Sigmoid / Tanh** | 이진 확률(`0~1`)·양음(`-1~1`) 게이트 출력(불량 여부 1차 점수화) | 계단 함수는 미분 불가 → 매끄러운 비선형 곡선으로 도함수 확보 | 포화 구간(`|z| >= 4`)에서 기울기 소실 발생, 깊은 은닉층에는 부적합 |
| **ReLU / LeakyReLU / GELU / SiLU** | 깊은 신경망 은닉층에서 신호·기울기 보존(다중 결함·복합 패턴 인식) | Sigmoid 포화 및 선형 누적 붕괴 → 양수 구간 기울기 유지 및 음수 완화로 학습성 향상 | 표준 ReLU는 음수 고정 시 **Dead ReLU** 위험 → He 초기화·LeakyReLU/GELU로 보완 |
| **Stable Softmax & Temperature** | 다중 클래스(`normal`/`scratch`/`dent`/`stain`) 확률·신뢰도 산출 | 단순 `exp(z)`는 큰 로짓에서 `NaN`/오버플로우 발생 → `z - max(z)` 이동으로 수치 안정화 | 과도한 확신(Overconfidence) 가능 → Temperature 보정·Calibration 필요 |

---

## 2. 디렉터리 및 실습 파일 안내

| 단계 | 하위 폴더 / 파일 | 포맷 | `shared/` 의존성 | 핵심 주제 및 주요 심볼 |
| :--- | :--- | :---: | :---: | :--- |
| **L1 기초** | [L1_intro/README.md](./L1_intro/README.md) | `.py` + `.ipynb` | 없음 | 활성화 함수·Softmax 직관 및 시각화 3쌍 |
| L1-01 | [01_sigmoid_tanh.py](./L1_intro/01_sigmoid_tanh.py) · [ipynb](./L1_intro/01_sigmoid_tanh.ipynb) | `.py` / `.ipynb` | 없음 | `sigmoid`, `sigmoid_grad`, `tanh_fn`, `tanh_grad` |
| L1-02 | [02_relu_variants.py](./L1_intro/02_relu_variants.py) · [ipynb](./L1_intro/02_relu_variants.ipynb) | `.py` / `.ipynb` | 없음 | `relu`, `leaky_relu`, `gelu`, `silu` |
| L1-03 | [03_softmax_probability.py](./L1_intro/03_softmax_probability.py) · [ipynb](./L1_intro/03_softmax_probability.ipynb) | `.py` / `.ipynb` | 없음 | `naive_softmax`, `stable_softmax`, `plot_softmax_temperatures` |
| **L2 실전** | [L2_practice/README.md](./L2_practice/README.md) | `.py` 전용 | 있음 | 다층 분포 벤치마크 및 Top-K 예측 파이프라인 2종 |
| L2-01 | [activation_benchmark.py](./L2_practice/activation_benchmark.py) | `.py` | `shared` | `ACTIVATION_SPECS`, `compute_dead_or_saturated_ratio`, `run_deep_forward_benchmark` |
| L2-02 | [multiclass_predictor.py](./L2_practice/multiclass_predictor.py) | `.py` | `shared` | `temperature_softmax`, `MulticlassPredictor`, `build_prototype_logits` |

---

## 3. 단계별 텐서 Shape 및 실행 요약

| 단계 / 스크립트 | 주요 입력 텐서 Shape | 주요 출력 텐서 Shape | 기본 CLI 실행 예시 | 생성 산출물 |
| :--- | :--- | :--- | :--- | :--- |
| `L1-01` | `x: (N,)` (`81` or `401`), `probe: (5,)` | `sig_y, sig_dy, tanh_y, tanh_dy: (N,)` | `python chapters/ch02_activation_forward/L1_intro/01_sigmoid_tanh.py` | `L1_intro/outputs/ch02_01_sigmoid_tanh.png` |
| `L1-02` | `x_grid: (201,)`, `batch_x: (N,)` (`400` or `2000`) | `out: (N,)` (4종 활성화 통계) | `python chapters/ch02_activation_forward/L1_intro/02_relu_variants.py` | `L1_intro/outputs/ch02_02_relu_variants.png` |
| `L1-03` | `extreme_logits: (1, 3)`, `demo_logits: (4,)` | `probs: (C,)` (`T`별 확률 분포) | `python chapters/ch02_activation_forward/L1_intro/03_softmax_probability.py` | `L1_intro/outputs/ch02_03_softmax_stability.png` |
| `L2-01` | `x_flat: (B, 784)` (`B=24` or `64`) | `h: (B, 128)` (깊이 `depth=6` 층별 통계) | `python chapters/ch02_activation_forward/L2_practice/activation_benchmark.py --depth 6` | `data/outputs/ch02_activation_benchmark.{png,json}` |
| `L2-02` | `images: (B, 3, 32, 32)` -> `logits: (B, 4)` | `probs: (B, 4)`, `sorted_indices: (B, K)` | `python chapters/ch02_activation_forward/L2_practice/multiclass_predictor.py --temperature 1.0 --top-k 3` | `data/outputs/ch02_multiclass_topk.png`, `data/outputs/ch02_multiclass_predictions.json` |

---

## 4. 빠른 스모크 테스트 (`--dry-run`)

```bash
python chapters/ch02_activation_forward/L1_intro/01_sigmoid_tanh.py --dry-run
python chapters/ch02_activation_forward/L1_intro/02_relu_variants.py --dry-run
python chapters/ch02_activation_forward/L1_intro/03_softmax_probability.py --dry-run
python chapters/ch02_activation_forward/L2_practice/activation_benchmark.py --dry-run
python chapters/ch02_activation_forward/L2_practice/multiclass_predictor.py --dry-run
```
