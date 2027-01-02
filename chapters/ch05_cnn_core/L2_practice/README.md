# Ch05-L2 실전: 커스텀 CNN 분류기 & 수용영역(RF) 자동 계산기

> **상위 챕터**: [ch05_cnn_core/README.md](../README.md) · **전체 교안**: [docs/ch05_cnn_core.md](../../../docs/ch05_cnn_core.md) · **이전/다음**: [L1_intro](../L1_intro/README.md) | [L3_advanced](../L3_advanced/README.md)

`L2_practice/`는 `shared/` 공용 설정·지표·시각화 유틸리티를 연동해 `Conv-BN-ReLU-Pool` 모듈화 블록 기반의 4클래스 외관 결함 분류기를 학습·평가하고, `LayerSpec` 명세를 바탕으로 수용영역(RF)·출력 Shape·파라미터 수를 PyTorch 실제 텐서와 교차 검증하는 실전 단계입니다.

> **왜 `L1_intro` 이후 `L2_practice`가 필요한가?**: 층을 경험적으로 쌓으면 결함보다 수용영역이 작아져 큰 결함을 놓치거나 입력 해상도 변경 시 `Linear` 차원 오류가 납니다. `ConvBNReLU` 모듈화, GAP, 정적 RF 계산기로 실무 CNN 설계 안정성을 확보합니다. (한계: 깊은 스택의 기울기 소실과 엣지 장비용 MACs/파라미터 최적화 비교는 미포함 → `L3_advanced`)

---

## 1. 모듈 구조 및 데이터/검증 흐름

```mermaid
flowchart TD
    D["make_surface_defect_dataset (N, 3, 32, 32)"] --> S1["stage1: ConvBNReLU(3->16) + MaxPool(2) -> (B, 16, 16, 16)"]
    S1 --> S2["stage2: ConvBNReLU(16->32) + MaxPool(2) -> (B, 32, 8, 8)"]
    S2 --> S3["stage3: ConvBNReLU(32->64) + AdaptiveAvgPool(1x1) -> (B, 64, 1, 1)"]
    S3 --> CL["classifier: Flatten -> Dropout(0.15) -> Linear(64, 4)"]
    SP["LayerSpec 목록 (3종 백본)"] --> RF["calculate_architecture_stats -> RF & Shape"]
    SP --> PT["build_torch_model_from_specs -> nn.Sequential 검증"]
```

---

## 2. 파일별 구성, 클래스/함수 및 산출물

| 파일 | 주요 클래스 / 함수 | 텐서 Shape / 백본 비교 | 생성 산출물 (`data/outputs/`) |
| :--- | :--- | :--- | :--- |
| [custom_cnn_classifier.py](./custom_cnn_classifier.py) | `ConvBNReLU`, `CustomDefectCNN`, `run_epoch`, `parse_args`, `main` | 입력 `(B, 3, 32, 32)` -> `stage1 (B, 16, 16, 16)` -> `stage2 (B, 32, 8, 8)` -> `stage3 (B, 64, 1, 1)` -> `logits (B, 4)` | `ch05_l2_cnn_curves.png`, `ch05_l2_cnn_cm.png`, `ch05_l2_cnn_metrics.json`, `checkpoints/ch05_custom_cnn.pt` |
| [receptive_field_calc.py](./receptive_field_calc.py) | `LayerSpec`, `LayerStats`, `calculate_architecture_stats`, `build_torch_model_from_specs`, `default_architectures`, `verify_and_plot` | `shallow_large_7x7`, `stacked_3x3_vgg`, `dilated_strided` 3종 백본의 이론 RF·파라미터 vs 실제 `nn.Sequential` 출력 `assert` 일치 검증 | `ch05_l2_rf_growth.png`, `ch05_l2_rf_report.json` |

---

## 3. CLI 인자 명세

| 스크립트 | 인자 | 기본값 | 설명 |
| :--- | :--- | :---: | :--- |
| [custom_cnn_classifier.py](./custom_cnn_classifier.py) | `--epochs` | `8` | 학습 에폭 수 (`--dry-run` 시 `1`) |
| [custom_cnn_classifier.py](./custom_cnn_classifier.py) | `--batch-size` | `32` | `DataLoader` 미니배치 크기 |
| [custom_cnn_classifier.py](./custom_cnn_classifier.py) | `--lr` | `1e-3` | `Adam` 옵티마이저 학습률 |
| [custom_cnn_classifier.py](./custom_cnn_classifier.py) | `--n-samples` | `240` | 합성 결함 데이터셋 샘플 수 (`--dry-run` 시 `64`, 80/20 분할) |
| [custom_cnn_classifier.py](./custom_cnn_classifier.py) | `--dry-run` | `False` | 64샘플, 1에폭 스모크 실행 |
| [receptive_field_calc.py](./receptive_field_calc.py) | `--epochs` | `1` | 통합 실행 인터페이스 호환용 (미사용) |
| [receptive_field_calc.py](./receptive_field_calc.py) | `--input-size` | `32` | 입력 정방 해상도 (`--dry-run` 시 `32` 고정) |
| [receptive_field_calc.py](./receptive_field_calc.py) | `--in-channels` | `3` | 입력 채널 수 |
| [receptive_field_calc.py](./receptive_field_calc.py) | `--dry-run` | `False` | 경량 검증 모드 실행 |

---

## 4. 설계 핵심 메모 & 실행 예시

- `ConvBNReLU`는 `Conv2d(..., bias=False)` 직후 `BatchNorm2d`가 편향(shift) 역할을 대체하므로 불필요한 파라미터를 제거합니다.
- `CustomDefectCNN`은 `AdaptiveAvgPool2d((1, 1))`을 사용해 입력 공간 크기 변화에 따른 `Linear` 차원 불일치를 방지합니다.

```bash
python chapters/ch05_cnn_core/L2_practice/custom_cnn_classifier.py --epochs 8 --batch-size 32
python chapters/ch05_cnn_core/L2_practice/receptive_field_calc.py --input-size 32 --in-channels 3
```
