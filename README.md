# Part 2-2. 딥러닝 원리이해 (Deep Learning Fundamentals)

오프라인 NumPy/SciPy 기반 딥러닝 역전파·최적화·정규화·어텐션 원리 실습 저장소

> MLP 역전파·수치 미분 검증부터 im2col CNN, 동적 Autograd, AMP, AdamW, MHSA까지 순수 NumPy/SciPy 원리 구현

## 전체 커리큘럼 아키텍처

```mermaid
flowchart LR
    CH01["ch01: MLP · 역전파 · 옵티마이저"] --> CH02["ch02: im2col CNN · RNN/GRU · Bahdanau"]
    CH02 --> CH03["ch03: Autograd · AMP · AdamW · RMSNorm"]
    CH03 --> CH04["ch04: ResNet/DWConv · MHSA · Tracker"]
```

## 데이터셋 (`data/`)

모든 실습은 100% 오프라인·결정론적(`seed=42`) 커밋 데이터셋을 사용합니다. 상세 스키마는 [data/README.md](./data/README.md)를 참고하세요.

- `data/tabular/xor_and_spiral.csv` — 노이즈 XOR(160) + 2D Spiral(160)
- `data/images/micro_digits_8x8.npz` — 8×8 숫자 패턴 이미지(48장, 4클래스)
- `data/sequences/sensor_seq_attention.json` — 장기 의존 센서 시퀀스 및 어텐션 타겟(16샘플)
- `data/outputs/` — 실행 산출물 (`ch01_optimizers.json`, `ch02_cnn_attention.png`, `ch03_modern_train.json`, `runs/ch04_metrics.jsonl`, Git 제외)

데이터 재생성: `python -m shared.lecture_data`

## 4가지 실행 모드

1. **Docker 실행**
   ```bash
   cd dockers
   ./run.sh --profile app up -d --build
   ./run.sh exec app pytest chapters -v
   ```
2. **로컬 직접 실행 (`PYTHONPATH` 불필요)**
   ```bash
   python chapters/ch01_classic_mlp_backprop_optimizers/01_beginner.py
   python chapters/ch01_classic_mlp_backprop_optimizers/02_expert.py
   ```
3. **VS Code / Notebook 실행**
   각 챕터의 `lab_minimal.ipynb`를 열어 입문(`01_beginner.py`)과 심화(`02_expert.py`) 결과를 한 화면에서 비교합니다.
4. **자동 테스트 (`pytest`)**
   ```bash
   pytest chapters -v
   ```

## 학습 모드 가이드 (`01_beginner.py` / `02_expert.py` / `lab_minimal.ipynb`)

- **`01_beginner.py`**: 40~70줄 내외의 최소 동작 코드로 핵심 알고리즘 직관을 빠르게 익힙니다.
- **`02_expert.py`**: Pydantic 설정 검증, 벡터화/배치 처리, 정량 평가 지표 및 예외 처리가 포함된 실무형 구현입니다.
- **`lab_minimal.ipynb`**: 입문과 심화 실행 결과를 한 화면에서 비교하는 경량 노트북입니다.

## 챕터 구성

| 번호 | 디렉터리 | 주제 |
| --- | --- | --- |
| `ch01` | [ch01_classic_mlp_backprop_optimizers](./chapters/ch01_classic_mlp_backprop_optimizers/README.md) | 단층 퍼셉트론 한계, MLP 역전파 및 옵티마이저 비교 |
| `ch02` | [ch02_classic_cnn_rnn_bahdanau](./chapters/ch02_classic_cnn_rnn_bahdanau/README.md) | im2col 합성곱, RNN/GRU 기울기 소실 및 Bahdanau 어텐션 |
| `ch03` | [ch03_modern_autograd_amp_adamw_rmsnorm](./chapters/ch03_modern_autograd_amp_adamw_rmsnorm/README.md) | 동적 Autograd, AMP 손실 스케일링, AdamW 및 정규화 비교 |
| `ch04` | [ch04_modern_resconv_selfattention_tracking](./chapters/ch04_modern_resconv_selfattention_tracking/README.md) | ResNet/DWConv FLOPs 분석, Multi-Head Self-Attention 및 실험 추적 |

<!-- PART-DOCKER-GUIDE:START -->
> **파트 공통 Docker 안내 (`part2_dl_app`)**: 상세 가이드는 [`dockers/README.md`](./dockers/README.md)를 참고하세요.

```bash
# PART2 공통 컨테이너 (part2_dl_app)가 이미 실행 중이면 재빌드 없이 clone으로 추가
cd learn_computervision/dockers   # 또는 현재 저장소 dockers/
./run.sh clone learn_deeplearning
./run.sh test learn_deeplearning
```
<!-- PART-DOCKER-GUIDE:END -->

---

## Legacy / Reference Archive

### refer playground.tensorflow
- [ipynb - datasets](/codes/tf_playground/tf_playground_datasets.ipynb)

### tersorflow lean refer
- http://introtodeeplearning.com/
- 
### refer 
+ [Tensorflow - coursera](https://www.coursera.org/learn/getting-started-with-tensor-flow2?sfmc_id=10559985&sfmc_key=0031U00001QQxNlQAL&utm_campaign=13938&utm_medium=email&utm_source=recommendations#instructors)
+ [Tensorflow - youtube](https://youtu.be/28QbrkRkHlo)
+ [Multilayer Perceptrons] ( https://wandb.ai/site/tutorial/multilayer-perceptrons ): 순서별 필요사항
+ GPT-3 
  + https://beta.openai.com/docs/guides/fine-tuning
  + https://openai.com/blog/gpt-3-edit-insert/

* 딥러닝 학습 순서
  - 중학교 수학 : 함수, 다항식, 도형
  - 고등 수학 : 행렬, 확률, 미분 
  - python 기초 : Tensorflow
  - 알고리즘 기초 : 허프만 인코딩, 등 
  - 컴퓨터 공학 기초 : 운영체제, 아키텍처 등
  - 데이터 분석 : numpy, pandas
  - 데이터 수집
  - 데이터 시각화
  - 머신러닝 기초 : SVM, SVD, PCA
  - 딥러닝 기초 : 
  - 학술 영어 : Academic English
  - 선형대수학(Linear Algebra) 
  - 확률/통계 : 게임이론, 해석학, 최적화 이론 등 
  - 컴퓨터 비전 : Object Detection, GAN 등
  - 자연어처리(NLP) : Transformet 등
  - 세부 딥러닝 분야 결정 : 벡엔드 엔지니어링, MLOps
  - 학회논문 일기 : NIPS, CVPR 등
