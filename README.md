# 딥러닝 기초 & CNN 원리 (`learn_dl_cnn_core`)

> **AI 엔지니어 취업 준비생 대상 실전 강의 실습 저장소 & 교안 · GitHub Pages 웹 PPT**  
> 퍼셉트론·역전파·PyTorch 기초 → MNIST MLP → CNN 핵심 연산·수용영역 → 제조 외관 결함 이미지 분류·Grad-CAM XAI·MLflow 실험 추적까지 **단일 저장소 완주 구조**로 구성했습니다.

- **웹 PPT (GitHub Pages)**: [홈 포털](https://yojulab.github.io/learn_dl_cnn_core/) · [프롤로그 (4장)](https://yojulab.github.io/learn_dl_cnn_core/prologue.html) · [메인 강의 (32장)](https://yojulab.github.io/learn_dl_cnn_core/lecture.html) · [발표자 창](https://yojulab.github.io/learn_dl_cnn_core/presenter.html)
- **연계 강의**: Part 2-2. 딥러닝 원리이해 (6일 / 48시간) 및 전 파트 딥러닝 기초 참조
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
| `tests/` | `tests/test_book1_dod.py` | Ruff/노트북 1:1/README 다이어그램/내부 링크/스모크 DoD 검증 |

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
