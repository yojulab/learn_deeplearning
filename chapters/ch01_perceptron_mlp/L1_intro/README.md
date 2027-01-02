# Chapter 01 — `[L1_intro]` 퍼셉트론 기초 및 NumPy MLP 순전파

> 상위 챕터: [ch01_perceptron_mlp/README.md](../README.md) | 상세 교안: [docs/ch01_perceptron_mlp.md](../../../docs/ch01_perceptron_mlp.md)

`L1_intro`의 모든 스크립트는 `shared/` 모듈 의존성 없이 Colab 및 로컬 환경에서 독립 실행되며, Jupytext(`# %%`) 셀 구조의 `.py`와 `.ipynb` 노트북이 1:1 쌍으로 제공됩니다.

> **왜 `L1_intro` 단계가 필요한가?**: 프레임워크 추상화 뒤에 숨겨진 **선형 결정 경계의 한계(XOR)**와 배치 행렬 곱 차원 변화를 순수 NumPy로 직접 눈으로 확인해야 현업의 Shape 불일치·수렴 실패 원인을 진단할 수 있습니다. (한계: 재사용 가능한 클래스·오류 방어 코드가 없어 실무 파이프라인에 바로 붙이기 어렵습니다 → `L2_practice`)

---

## 1. 학습 흐름 (단층 → XOR 극복 → 배치 MLP)

```mermaid
flowchart LR
    P1["01_single_perceptron: z = Xw + b 선형 경계 (AND/OR)"] --> P2["02_xor_limitation: 은닉층 NAND+OR -> 출력층 AND"]
    P2 --> P3["03_numpy_mlp_forward: 배치 행렬 곱 (B, 784) -> (B, 128) -> (B, 10)"]
```

---

## 2. 파일별 역할, 핵심 심볼 및 텐서 Shape

| 번호 | 스크립트 / 노트북 | 주요 클래스 및 함수 | 핵심 텐서 Shape | 산출물 (`outputs/`) |
| :---: | :--- | :--- | :--- | :--- |
| **01** | [01_single_perceptron.py](./01_single_perceptron.py)<br>[01_single_perceptron.ipynb](./01_single_perceptron.ipynb) | `SinglePerceptron` (`net_input`, `predict`, `fit`), `build_logic_gates`, `plot_gate_boundaries` | `x: (4, 2)`, `weights: (2,)`, `y: (4,)`, `grid_points: (14400, 2)` | `outputs/ch01_01_and_or_perceptron.png` |
| **02** | [02_xor_limitation.py](./02_xor_limitation.py)<br>[02_xor_limitation.ipynb](./02_xor_limitation.ipynb) | `step_activation`, `train_single_perceptron_on_xor`, `forward_xor_two_layer`, `plot_xor_comparison` | `x: (4, 2)`, `w_hidden: (2, 2)`, `h: (B, 2)`, `w_out: (2, 1)`, `y_hat: (B,)` | `outputs/ch01_02_xor_solution.png` |
| **03** | [03_numpy_mlp_forward.py](./03_numpy_mlp_forward.py)<br>[03_numpy_mlp_forward.ipynb](./03_numpy_mlp_forward.ipynb) | `init_two_layer_params`, `forward_two_layer_mlp`, `plot_forward_distributions` | `x_batch: (B, 784)`, `W1: (784, 128)`, `a1: (B, 128)`, `W2: (128, 10)`, `logits: (B, 10)` | `outputs/ch01_03_mlp_forward_shapes.png` |

---

## 3. CLI 인자 및 핵심 수식 비교

| 스크립트 | 지원 CLI 플래그 (기본값) | `--dry-run` 동작 | 핵심 수식 / 파라미터 요약 |
| :--- | :--- | :--- | :--- |
| `01_single_perceptron.py` | `--epochs` (`20`), `--lr` (`0.1`), `--dry-run` | `epochs = 2`로 축소 실행 | $\hat{y} = \mathbb{I}(Xw + b \ge 0)$, $\Delta w = \eta (y - \hat{y}) x$ |
| `02_xor_limitation.py` | `--epochs` (`20`), `--dry-run` | `epochs = 2`로 단층 시도 축소 | 은닉층 `[NAND, OR]` 투영 후 `AND` 출력층(`0.5 h_1 + 0.5 h_2 - 0.7 >= 0`) |
| `03_numpy_mlp_forward.py` | `--epochs` (`1`), `--batch-size` (`16`), `--dry-run` | `batch_sizes = [args.batch_size]` 단일 배치만 검증 (기본 `[1, B, 64]`) | He 초기화 $\mathcal{N}(0, \sqrt{2 / D_{in}})$, 총 파라미터 `101,770`개 |

---

## 4. 실행 예시

```bash
python chapters/ch01_perceptron_mlp/L1_intro/01_single_perceptron.py --epochs 20 --lr 0.1
python chapters/ch01_perceptron_mlp/L1_intro/02_xor_limitation.py --epochs 20
python chapters/ch01_perceptron_mlp/L1_intro/03_numpy_mlp_forward.py --batch-size 16
```
