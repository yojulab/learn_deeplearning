# 실습 데이터셋 안내 (`data/`)

`learn_dl_cnn_core`의 모든 실습은 **외부 대용량 다운로드 없이 30초 이내 CPU 스모크 실행**이 가능하도록 합성 데이터 생성기(`shared/utils.py`)와 기존 강의 정형·이미지 자산을 함께 제공합니다.

> **왜 합성 데이터(`shared/utils.py`)와 경량 자산을 우선 사용하는가?**
> - **도입 이유**: 실습 초기마다 수 GB 데이터 다운로드·네트워크 오류·라이선스 이슈로 막히면 학습과 CI 자동 검증이 중단됩니다.
> - **해결점**: `make_synthetic_mnist`와 `make_surface_defect_dataset`으로 오프라인에서도 결정론적(Seed 고정) 결함 4클래스(`normal`/`scratch`/`dent`/`stain`)·숫자 데이터를 즉시 생성해 원리·디버깅·XAI 흐름을 검증합니다.
> - **부족한 점(실운영 한계)**: 합성 결함은 실제 라인의 조명 반사·모션 블러·미세 스크래치 중첩·극단적 클래스 불균형(불량 0.1% 미만)을 완벽히 모사하지 못하므로, 현업 배포 전 반드시 현장 수집 데이터와 도메인 증강·검수셋으로 재평가해야 합니다.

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
