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
