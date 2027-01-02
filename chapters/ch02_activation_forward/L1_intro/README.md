# Chapter 02 — `[L1_intro]` 활성화 함수와 Stable Softmax 기초

> 상위 챕터: [ch02_activation_forward/README.md](../README.md) | 상세 교안: [docs/ch02_activation_forward.md](../../../docs/ch02_activation_forward.md)

`L1_intro`의 모든 스크립트는 `shared/` 의존성 없이 Colab 및 로컬 환경에서 독립 실행되며, Jupytext(`# %%`) 마커를 포함한 `.py`와 `.ipynb` 노트북 3쌍으로 구성됩니다.

> **왜 `L1_intro` 단계가 필요한가?**: 깊은 신경망에서 흔히 겪는 **기울기 소실(Sigmoid 포화), Dead ReLU, Softmax `NaN` 오버플로우**의 수치적 원인을 단일 스크립트로 격리해 직관적으로 검증합니다. (한계: 1층·단일 배치 수준 실험이라 깊은 스택에서의 분포 붕괴는 확인 불가 → `L2_practice`)

---

## 1. 학습 흐름 (포화 분석 → ReLU 계열 → 수치 안정화 Softmax)

```mermaid
flowchart LR
    S1["01_sigmoid_tanh: 출력 범위 및 도함수 포화 구간 (|z| >= 4)"] --> S2["02_relu_variants: ReLU · LeakyReLU · GELU · SiLU"]
    S2 --> S3["03_softmax_probability: Max Subtraction 및 Temperature (0.5, 1.0, 2.0)"]
```

---

## 2. 파일별 역할, 핵심 심볼 및 텐서 Shape

| 번호 | 스크립트 / 노트북 | 주요 함수 | 핵심 텐서 Shape | 산출물 (`outputs/`) |
| :---: | :--- | :--- | :--- | :--- |
| **01** | [01_sigmoid_tanh.py](./01_sigmoid_tanh.py)<br>[01_sigmoid_tanh.ipynb](./01_sigmoid_tanh.ipynb) | `sigmoid`, `sigmoid_grad`, `tanh_fn`, `tanh_grad`, `plot_sigmoid_tanh` | `x: (N,)` (`81` or `401` in `[-6, 6]`), `probe: (5,)` | `outputs/ch02_01_sigmoid_tanh.png` |
| **02** | [02_relu_variants.py](./02_relu_variants.py)<br>[02_relu_variants.ipynb](./02_relu_variants.ipynb) | `relu`, `leaky_relu`, `gelu`, `silu`, `plot_relu_variants` | `x_grid: (201,)` in `[-4, 4]`, `batch_x: (N,)` (`400` or `2000`) | `outputs/ch02_02_relu_variants.png` |
| **03** | [03_softmax_probability.py](./03_softmax_probability.py)<br>[03_softmax_probability.ipynb](./03_softmax_probability.ipynb) | `naive_softmax`, `stable_softmax`, `plot_softmax_temperatures` | `extreme_logits: (1, 3)`, `small_logits: (1, 3)`, `demo_logits: (4,)`, `probs: (C,)` | `outputs/ch02_03_softmax_stability.png` |

---

## 3. CLI 인자 및 핵심 수식 비교

| 스크립트 | 지원 CLI 플래그 (기본값) | `--dry-run` 동작 | 핵심 수식 / 수치 안정성 포인트 |
| :--- | :--- | :--- | :--- |
| `01_sigmoid_tanh.py` | `--epochs` (`1`), `--dry-run` | 격자 포인트 `n_pts = 81` (기본 `401`) | `np.clip(x, -60.0, 60.0)`, $\sigma'_{\max}=0.25$ vs $\tanh'_{\max}=1.0$ |
| `02_relu_variants.py` | `--epochs` (`1`), `--dry-run` | 정규분포 샘플 `n_samples = 400` (기본 `2000`) | `LeakyReLU(alpha=0.1)`, `GELU` (`math.erf`), `SiLU` (`x * sigmoid(x)`), `zero_frac` 비교 |
| `03_softmax_probability.py` | `--epochs` (`1`), `--dry-run` | 스모크 검증 플래그 파싱 | `[1000, 1001, 999]`에서 Naive(`NaN`) vs Stable(`[0.2447, 0.6652, 0.0900]`), 이동 불변성 검증 |

---

## 4. 실행 예시

```bash
python chapters/ch02_activation_forward/L1_intro/01_sigmoid_tanh.py
python chapters/ch02_activation_forward/L1_intro/02_relu_variants.py
python chapters/ch02_activation_forward/L1_intro/03_softmax_probability.py
```
