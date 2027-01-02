# Chapter 02 — `[L2_practice]` 다층 활성화 벤치마크 및 Top-K 예측기

> 상위 챕터: [ch02_activation_forward/README.md](../README.md) | 상세 교안: [docs/ch02_activation_forward.md](../../../docs/ch02_activation_forward.md)

`L2_practice`에서는 `shared/` 공통 유틸리티(`shared.config`, `shared.metrics`, `shared.utils`)와 연동하여, 깊은 네트워크 순전파 시 활성화 함수별 분산 유지·포화 비율을 측정하는 벤치마크 스크립트와 Temperature Softmax 기반 `MulticlassPredictor`를 구현합니다.

> **왜 `L1_intro` 이후 `L2_practice`가 필요한가?**: 단일 곡선 모양만 보는 `L1`과 달리, 현업에서는 **6층 이상 누적 순전파 시 출력 분산·포화 비율**과 다중 결함 확률의 과신(Overconfidence) 여부를 정량 지표로 비교해야 합니다. (한계: 아직 역전파 학습 전 단계의 프로토타입 로짓/순전파 분포 측정임 → `Ch.3`)

---

## 1. 실무 추론 및 벤치마크 데이터 흐름

```mermaid
flowchart LR
    MNIST["합성 MNIST (B, 784)"] --> BENCH["run_deep_forward_benchmark (6종 활성화 x Depth층)"]
    BENCH --> B_OUT["ch02_activation_benchmark.png / .json"]
    DEFECT["표면 결함 이미지 (B, 3, 32, 32)"] --> PROTO["build_prototype_logits -> Logits (B, 4)"]
    PROTO --> MP["MulticlassPredictor (temperature_softmax)"]
    MP --> P_OUT["ch02_multiclass_topk.png / ch02_multiclass_predictions.json"]
```

---

## 2. 파일별 핵심 클래스·함수 및 산출물

| 파일 | 핵심 심볼 / 상수 | 입력 데이터 및 주요 Shape | `data/outputs/` 산출물 |
| :--- | :--- | :--- | :--- |
| [activation_benchmark.py](./activation_benchmark.py) | `ACTIVATION_SPECS`, `compute_dead_or_saturated_ratio`, `run_deep_forward_benchmark`, `plot_benchmark_results` | `make_synthetic_mnist` `x_flat: (B, 784)` (`B=24` or `64`), 은닉 `h: (B, width)` | `ch02_activation_benchmark.png`<br>`ch02_activation_benchmark.json` |
| [multiclass_predictor.py](./multiclass_predictor.py) | `temperature_softmax`, `MulticlassPredictor` (`predict_proba`, `predict_top_k`), `build_prototype_logits`, `plot_temperature_confidence` | `make_surface_defect_dataset` `(B, 3, 32, 32)` -> `logits: (B, 4)` -> `probs: (B, 4)` | `ch02_multiclass_topk.png`<br>`ch02_multiclass_predictions.json` |

---

## 3. CLI 옵션 및 측정 지표 상세

| 스크립트 | CLI 옵션 (기본값) | `--dry-run` 동작 | 핵심 측정 지표 / 설정 |
| :--- | :--- | :--- | :--- |
| `activation_benchmark.py` | `--epochs` (`1`), `--depth` (`6`), `--width` (`128`), `--dry-run` | `n_samples=24`, `depth=4`로 축소 | `sigmoid`/`tanh`(`xavier`), `relu`/`leaky_relu(alpha=0.05)`/`gelu`/`silu`(`he`)별 `mean`, `std`, `dead_or_sat_ratio` |
| `multiclass_predictor.py` | `--epochs` (`1`), `--temperature` (`1.0`), `--top-k` (`3`), `--dry-run` | `n_samples=24`로 축소 | 클래스별 확률 `probs`, `confidence`, 예측 엔트로피 $H(p) = -\sum p \log(p + \epsilon)$, `metrics` (`accuracy` 등) |

---

## 4. 실행 예시

```bash
python chapters/ch02_activation_forward/L2_practice/activation_benchmark.py --epochs 1 --depth 6 --width 128
python chapters/ch02_activation_forward/L2_practice/multiclass_predictor.py --temperature 1.0 --top-k 3
```
