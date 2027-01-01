# Book 1. 딥러닝 기초 & CNN 원리 (`learn_deeplearning` / `learn_dl_cnn_core`)

> **AI 엔지니어 취업 준비생 대상 실전 강의 실습 저장소 & 교안 (웹 PPT는 추후 진행)**  
> 퍼셉트론·역전파·PyTorch 기초 → MNIST MLP → CNN 핵심 연산·수용영역 → 제조 외관 결함 이미지 분류·Grad-CAM XAI·MLflow 실험 추적까지 **단일 저장소 완주 구조**로 구성했습니다.

- **연계 강의**: Part 2-2. 딥러닝 원리이해 (6일 / 48시간) 및 전 파트 딥러닝 기초 참조
- **도메인 컨텍스트**: 제조·설비 외관 검사(`normal`, `scratch`, `dent`, `stain`) 및 일반 이미지 분류(MNIST/합성 숫자 10클래스)
- **이전 저장소 자산**: 기존 NumPy 4챕터와 구 강의 코드는 [`etc/README.md`](./etc/README.md)에 안전하게 아카이브했습니다.

---

## 1. 표준 디렉터리 구조

```text
learn_deeplearning/
├── .github/workflows/ci.yml      # Ruff · py_compile · Jupytext · Pytest CI
├── chapters/
│   ├── ch01_perceptron_mlp/      # L1_intro(.py+.ipynb) + L2_practice(.py)
│   ├── ch02_activation_forward/  # L1_intro(.py+.ipynb) + L2_practice(.py)
│   ├── ch03_loss_backprop/       # L1_intro(.py+.ipynb) + L2_practice(.py) + L3_advanced(.py)
│   ├── ch04_pytorch_mnist/       # L1_intro(.py+.ipynb) + L2_practice(.py+yaml) + L3_advanced(.py)
│   ├── ch05_cnn_core/            # L1_intro(.py+.ipynb) + L2_practice(.py) + L3_advanced(.py)
│   └── ch06_classification_xai/  # L1_intro(.py+.ipynb) + L2_practice(.py) + L3_advanced(.py)
├── data/                         # images/, tabular/, sequences/, outputs/
├── dockers/                      # Dockerfile(단독) + Part 2 공통 docker-compose 스택
├── docs/                         # ch01~ch06 5단 구성 Markdown 교안
├── shared/                       # config.py, utils.py, metrics.py
├── tests/                        # DoD 자동 검증 테스트 (링크·노트북·스모크)
├── etc/                          # legacy_chapters/, legacy_codes/, legacy_datas/
├── .env.example
├── .gitignore
├── pyproject.toml
├── requirements.txt
└── README.md
```

---

## 2. 챕터별 교안 및 실습 코드 맵

| 챕터 | 교안 (`docs/`) | `L1_intro/` (`.py` + `.ipynb` · Colab 단독 실행) | `L2_practice/` (`.py` 전용 · 모듈화) | `L3_advanced/` (`.py` 전용 · 확장) |
| :---: | :--- | :--- | :--- | :--- |
| **Ch.1** | [ch01_perceptron_mlp.md](./docs/ch01_perceptron_mlp.md) | [01_single_perceptron.py](./chapters/ch01_perceptron_mlp/L1_intro/01_single_perceptron.py), [02_xor_limitation.py](./chapters/ch01_perceptron_mlp/L1_intro/02_xor_limitation.py), [03_numpy_mlp_forward.py](./chapters/ch01_perceptron_mlp/L1_intro/03_numpy_mlp_forward.py) | [mlp_layer_module.py](./chapters/ch01_perceptron_mlp/L2_practice/mlp_layer_module.py), [shape_validator.py](./chapters/ch01_perceptron_mlp/L2_practice/shape_validator.py) | - |
| **Ch.2** | [ch02_activation_forward.md](./docs/ch02_activation_forward.md) | [01_sigmoid_tanh.py](./chapters/ch02_activation_forward/L1_intro/01_sigmoid_tanh.py), [02_relu_variants.py](./chapters/ch02_activation_forward/L1_intro/02_relu_variants.py), [03_softmax_probability.py](./chapters/ch02_activation_forward/L1_intro/03_softmax_probability.py) | [activation_benchmark.py](./chapters/ch02_activation_forward/L2_practice/activation_benchmark.py), [multiclass_predictor.py](./chapters/ch02_activation_forward/L2_practice/multiclass_predictor.py) | - |
| **Ch.3** | [ch03_loss_backprop.md](./docs/ch03_loss_backprop.md) | [01_mse_cross_entropy.py](./chapters/ch03_loss_backprop/L1_intro/01_mse_cross_entropy.py), [02_numerical_gradient.py](./chapters/ch03_loss_backprop/L1_intro/02_numerical_gradient.py), [03_manual_backprop_2layer.py](./chapters/ch03_loss_backprop/L1_intro/03_manual_backprop_2layer.py) | [autograd_verifier.py](./chapters/ch03_loss_backprop/L2_practice/autograd_verifier.py), [gradient_vanishing_logger.py](./chapters/ch03_loss_backprop/L2_practice/gradient_vanishing_logger.py) | [optimizer_trajectory_compare.py](./chapters/ch03_loss_backprop/L3_advanced/optimizer_trajectory_compare.py) |
| **Ch.4** | [ch04_pytorch_mnist.md](./docs/ch04_pytorch_mnist.md) | [01_tensor_basics.py](./chapters/ch04_pytorch_mnist/L1_intro/01_tensor_basics.py), [02_dataset_dataloader.py](./chapters/ch04_pytorch_mnist/L1_intro/02_dataset_dataloader.py), [03_mnist_mlp_train.py](./chapters/ch04_pytorch_mnist/L1_intro/03_mnist_mlp_train.py) | [yaml_trainer.py](./chapters/ch04_pytorch_mnist/L2_practice/yaml_trainer.py), [checkpoint_manager.py](./chapters/ch04_pytorch_mnist/L2_practice/checkpoint_manager.py) | [amp_lr_scheduler_trainer.py](./chapters/ch04_pytorch_mnist/L3_advanced/amp_lr_scheduler_trainer.py) |
| **Ch.5** | [ch05_cnn_core.md](./docs/ch05_cnn_core.md) | [01_conv2d_operation.py](./chapters/ch05_cnn_core/L1_intro/01_conv2d_operation.py), [02_pooling_layers.py](./chapters/ch05_cnn_core/L1_intro/02_pooling_layers.py), [03_feature_map_viz.py](./chapters/ch05_cnn_core/L1_intro/03_feature_map_viz.py) | [custom_cnn_classifier.py](./chapters/ch05_cnn_core/L2_practice/custom_cnn_classifier.py), [receptive_field_calc.py](./chapters/ch05_cnn_core/L2_practice/receptive_field_calc.py) | [resblock_vs_depthwise_flops.py](./chapters/ch05_cnn_core/L3_advanced/resblock_vs_depthwise_flops.py) |
| **Ch.6** | [ch06_classification_xai.md](./docs/ch06_classification_xai.md) | [01_train_eval_pipeline.py](./chapters/ch06_classification_xai/L1_intro/01_train_eval_pipeline.py), [02_confusion_matrix_f1.py](./chapters/ch06_classification_xai/L1_intro/02_confusion_matrix_f1.py) | [gradcam_error_analyzer.py](./chapters/ch06_classification_xai/L2_practice/gradcam_error_analyzer.py) | [mlflow_cnn_experiment.py](./chapters/ch06_classification_xai/L3_advanced/mlflow_cnn_experiment.py) |

---

## 3. 설치 및 실행 가이드

### 의존성 설치
```bash
pip install -r requirements.txt
```

### 스모크 실행 (외부 대용량 다운로드 없이 즉시 실행)
```bash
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

### Part 2 공통 Docker 컨테이너 (`part2_dl_app`)
상세 가이드는 [`dockers/README.md`](./dockers/README.md)를 참고하세요.
```bash
cd dockers
./run.sh clone learn_deeplearning
# 컨테이너 내부: cd /apps/learn_deeplearning && pip install -r requirements.txt && pytest -v
```
