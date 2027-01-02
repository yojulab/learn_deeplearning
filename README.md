# 딥러닝 기초 & CNN 원리 (`learn_dl_cnn_core`)

> **AI 엔지니어 취업 준비생 대상 실전 강의 실습 저장소 & 교안 · GitHub Pages 웹 PPT**  
> 퍼셉트론·역전파·PyTorch 기초 → MNIST MLP → CNN 핵심 연산·수용영역 → 제조 외관 결함 이미지 분류·Grad-CAM XAI·MLflow 실험 추적까지 **단일 저장소 완주 구조**로 구성했습니다.

- **웹 PPT (GitHub Pages)**: [홈 포털](https://yojulab.github.io/learn_dl_cnn_core/) · [프롤로그 (4장)](https://yojulab.github.io/learn_dl_cnn_core/prologue.html) · [메인 강의 (32장)](https://yojulab.github.io/learn_dl_cnn_core/lecture.html) · [발표자 창](https://yojulab.github.io/learn_dl_cnn_core/presenter.html)
- **주요 기술 스택**: NumPy · PyTorch · Torchvision · Grad-CAM · MLflow
- **도메인 컨텍스트**: 제조·설비 외관 검사(`normal`, `scratch`, `dent`, `stain`) 및 일반 이미지 분류(MNIST/합성 숫자 10클래스)
- **이전 저장소 자산**: 기존 NumPy 4챕터와 구 강의 코드는 [`etc/README.md`](./etc/README.md)에 안전하게 아카이브했습니다.

---

## 1. 전체 학습 아키텍처

```mermaid
flowchart LR
    C1["Ch.1 퍼셉트론과 MLP"] --> C2["Ch.2 활성화 함수와 순전파"]
    C2 --> C3["Ch.3 손실함수·경사하강법·역전파"]
    C3 --> C4["Ch.4 PyTorch 기초와 MNIST MLP"]
    C4 --> C5["Ch.5 CNN 핵심 연산 원리"]
    C5 --> C6["Ch.6 이미지 분류·Grad-CAM·MLflow"]
```

```mermaid
flowchart TD
    L1["L1_intro: .py + .ipynb (Colab 단독 실행)"] --> L2["L2_practice: .py 전용 (shared 모듈화·검증)"]
    L2 --> L3["L3_advanced: .py 전용 (AMP·ResBlock·MLflow 확장)"]
```

### 기술 도입 이유 · 실무 분야 및 단계별 한계 극복 흐름

| 챕터 | 사용 이유 및 적용 분야·업무 예시 | 이전 단계의 미해결 한계 | 본 챕터의 해결점 | 남은 한계 · 다음 연결 |
| :---: | :--- | :--- | :--- | :--- |
| **Ch.1** | 센서 임계치 조합·정형 양불 판정 규칙 학습(설비 이상 탐지, 입학/신용 1차 스크리닝) | 단일 선형 경계(Perceptron)는 XOR 같은 비선형 결함 조합을 분리할 수 없음 | 은닉층과 행렬 곱 기반 MLP로 비선형 결정 경계를 구성하고 텐서 Shape을 검증 | 활성화 함수 포화·수치 불안정 및 학습 자동화 부재 → **Ch.2** |
| **Ch.2** | 깊은 신경망의 비선형 표현력 유지 및 다중 클래스 확률 출력(결함 유형 확률화, 이상 점수 산출) | 선형 누적 시 층이 깊어져도 단일 행렬과 같으며, Sigmoid 포화와 Softmax 오버플로우 발생 | ReLU/GELU/SiLU로 기울기 전파를 개선하고 max-shift Softmax로 수치 안정적 확률화 | 순전파만으로는 가중치를 오차 감소 방향으로 갱신할 수 없음 → **Ch.3** |
| **Ch.3** | 오차를 수치적으로 정의하고 대량 파라미터를 효율적으로 학습(품질 오판 비용 최소화, 회귀/분류 가중치 보정) | 수동 시행착오나 수치 미분($O(P)$)은 파라미터 수 증가 시 계산 비용이 폭증 | 손실함수(MSE/CE)와 연쇄법칙 역전파, Optimizer(SGD/Momentum/AdamW)로 효율적 갱신 | NumPy 수동 미분은 모델 구조 변경 시 유지보수·GPU 가속에 한계 → **Ch.4** |
| **Ch.4** | 재현 가능한 대량 학습 파이프라인 구축(MNIST/OCR 숫자 인식, 정형·이미지 표준 학습 엔진) | NumPy 수동 루프는 배치 처리·GPU 연산·중단 후 재개·설정 분리가 어려움 | PyTorch Autograd, `DataLoader`, YAML 설정 엔진, 체크포인트, AMP·스케줄러 도입 | 이미지를 1D로 펼치면(`Flatten`) 2D 공간 패턴·위치 불변성 손실 → **Ch.5** |
| **Ch.5** | 제조 표면 미세 스크래치·찍힘·얼룩 등 국소 2D 패턴 추출(비전 검사, 의료 영상, 객체 탐지 백본) | MLP는 인접 픽셀 관계를 파괴하고 해상도 증가 시 파라미터가 폭증해 과적합 유발 | 합성곱 커널 가중치 공유, Pooling, 수용영역(RF) 설계, ResBlock/DWConv로 효율적 추출 | 높은 정확도만으로는 오분류 원인을 설명하거나 모델 버전을 감사하기 어려움 → **Ch.6** |
| **Ch.6** | 제조 외관 결함 4클래스(`normal`/`scratch`/`dent`/`stain`) 판정 및 품질 엔지니어 납득용 근거·실험 이력 관리 | CNN은 블랙박스라 배경 노이즈에 의한 오판(Shortcut) 탐지와 실험 재현성 추적이 불가능 | 혼동행렬 기반 오분류 선별, Grad-CAM 히트맵 XAI 설명, MLflow SQLite 버전·지표 감사 | 2D 분류를 넘어 객체 위치/영역(Detection/Segmentation)·배포 자동화로 확장 |

---

## 2. 표준 디렉터리 구조 및 허브 문서

| 경로 | 허브 안내 | 역할 |
| :--- | :--- | :--- |
| `chapters/` | [chapters/README.md](./chapters/README.md) | `ch01`~`ch06` 및 하위 `L1_intro`/`L2_practice`/`L3_advanced` 전체 코드 |
| `docs/` | [docs/README.md](./docs/README.md) | `ch01`~`ch06` 5단 구성 Markdown 교안 |
| `shared/` | [shared/README.md](./shared/README.md) | 공통 설정(`config.py`), 유틸리티/합성 데이터(`utils.py`), 지표(`metrics.py`) |
| `data/` | [data/README.md](./data/README.md) | 이미지·정형 CSV·시퀀스 데이터 및 실행 산출물(`outputs/`) |
| `dockers/` | [dockers/README.md](./dockers/README.md) | standalone `Dockerfile` + Part 2 공통 `docker-compose.yml` |
| `etc/` | [etc/README.md](./etc/README.md) | 이전 4챕터·레거시 코드·보조 데이터 아카이브 |
| `tests/` | `tests/test_dod.py` | Ruff/노트북 1:1/README 다이어그램/내부 링크/스모크 DoD 검증 |

---

## 3. 챕터별 교안 및 실습 코드 맵

| 챕터 | 챕터 안내 (`README.md`) | 교안 (`docs/`) | `L1_intro/` (`.py`+`.ipynb`) | `L2_practice/` (`.py`) | `L3_advanced/` (`.py`) |
| :---: | :--- | :--- | :---: | :---: | :--- |
| **Ch.1** | [ch01_perceptron_mlp](./chapters/ch01_perceptron_mlp/README.md) | [교안](./docs/ch01_perceptron_mlp.md) | [3쌍](./chapters/ch01_perceptron_mlp/L1_intro/README.md) | [2개](./chapters/ch01_perceptron_mlp/L2_practice/README.md) | - |
| **Ch.2** | [ch02_activation_forward](./chapters/ch02_activation_forward/README.md) | [교안](./docs/ch02_activation_forward.md) | [3쌍](./chapters/ch02_activation_forward/L1_intro/README.md) | [2개](./chapters/ch02_activation_forward/L2_practice/README.md) | - |
| **Ch.3** | [ch03_loss_backprop](./chapters/ch03_loss_backprop/README.md) | [교안](./docs/ch03_loss_backprop.md) | [3쌍](./chapters/ch03_loss_backprop/L1_intro/README.md) | [2개](./chapters/ch03_loss_backprop/L2_practice/README.md) | [optimizer 비교](./chapters/ch03_loss_backprop/L3_advanced/README.md) |
| **Ch.4** | [ch04_pytorch_mnist](./chapters/ch04_pytorch_mnist/README.md) | [교안](./docs/ch04_pytorch_mnist.md) | [3쌍](./chapters/ch04_pytorch_mnist/L1_intro/README.md) | [2개+YAML](./chapters/ch04_pytorch_mnist/L2_practice/README.md) | [AMP·스케줄러](./chapters/ch04_pytorch_mnist/L3_advanced/README.md) |
| **Ch.5** | [ch05_cnn_core](./chapters/ch05_cnn_core/README.md) | [교안](./docs/ch05_cnn_core.md) | [3쌍](./chapters/ch05_cnn_core/L1_intro/README.md) | [2개](./chapters/ch05_cnn_core/L2_practice/README.md) | [ResBlock/DWConv](./chapters/ch05_cnn_core/L3_advanced/README.md) |
| **Ch.6** | [ch06_classification_xai](./chapters/ch06_classification_xai/README.md) | [교안](./docs/ch06_classification_xai.md) | [2쌍](./chapters/ch06_classification_xai/L1_intro/README.md) | [Grad-CAM](./chapters/ch06_classification_xai/L2_practice/README.md) | [MLflow SQLite](./chapters/ch06_classification_xai/L3_advanced/README.md) |

---

## 4. 설치 및 실행 가이드

### 의존성 설치 & 스모크 실행
```bash
pip install -r requirements.txt
python chapters/ch01_perceptron_mlp/L1_intro/01_single_perceptron.py --dry-run
python chapters/ch04_pytorch_mnist/L2_practice/yaml_trainer.py --epochs 2 --dry-run
python chapters/ch06_classification_xai/L2_practice/gradcam_error_analyzer.py --epochs 2 --dry-run
python chapters/ch06_classification_xai/L3_advanced/mlflow_cnn_experiment.py --epochs 2 --dry-run
```

### Jupytext 변환 및 자동 검증 (DoD)
```bash
ruff check .
jupytext --to ipynb chapters/ch*/L1_intro/*.py
python -m compileall -q shared chapters tests
pytest -v
```
