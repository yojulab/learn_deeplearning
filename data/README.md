# 실습 데이터셋 안내 (`data/`)

`learn_dl_cnn_core`의 모든 실습은 **외부 대용량 다운로드 없이 30초 이내 CPU 스모크 실행**이 가능하도록 합성 데이터 생성기(`shared/utils.py`)와 기존 강의 정형·이미지 자산을 함께 제공합니다.

```mermaid
flowchart LR
    SYN["합성 데이터 생성기 (shared/utils.py)"] --> LOAD["챕터 실습 스크립트 (L1/L2/L3)"]
    RAW["정형/이미지 자산 (data/images · tabular · sequences)"] --> LOAD
    LOAD --> OUT["실행 산출물 (data/outputs · .gitignore 제외)"]
```

| 경로 | 설명 |
| :--- | :--- |
| `shared/utils.py::make_synthetic_mnist` | 10클래스 28×28 숫자 비트맵 합성 텐서 `(N, 1, 28, 28)` (`Ch.4`, `Ch.5`) |
| `shared/utils.py::make_surface_defect_dataset` | 제조 외관 결함 4클래스(`normal`, `scratch`, `dent`, `stain`) RGB 텐서 `(N, 3, 32, 32)` (`Ch.5`, `Ch.6`) |
| `data/images/` | `dog01.jpg`, `mnist_own_5.png`, `micro_digits_8x8.npz` |
| `data/tabular/` | `xor_and_spiral.csv`, `admission.csv`, `bmi.csv`, `ozone.csv`, `pima-indians-diabetes.csv`, `sonar.csv`, `wine.csv` |
| `data/sequences/` | `sensor_seq_attention.json` |
| `data/outputs/` | 실행 산출물(PNG 시각화, JSON 리포트, 체크포인트, MLflow `mlruns/` — `.gitignore` 제외) |
