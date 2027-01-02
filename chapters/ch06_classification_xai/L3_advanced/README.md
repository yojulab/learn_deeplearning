# Ch06-L3 심화: MLflow 3.x SQLite 실험 추적 & Grad-CAM 아티팩트 로깅

> **상위 챕터**: [ch06_classification_xai/README.md](../README.md) · **전체 교안**: [docs/ch06_classification_xai.md](../../../docs/ch06_classification_xai.md) · **이전 단계**: [L2_practice/README.md](../L2_practice/README.md)

`L3_advanced/`의 [mlflow_cnn_experiment.py](./mlflow_cnn_experiment.py)는 별도의 MLflow 원격 서버 없이 로컬 **SQLite 메타스토어(`mlflow.db`)** 와 파일시스템 아티팩트 저장소를 연동해, CNN 하이퍼파라미터·에폭별 손실/정확도·최종 Macro-F1·학습 곡선·혼동행렬·Grad-CAM 패널·모델 체크포인트를 단일 Run에 통합 기록합니다.

> **왜 `L2_practice` 이후 `L3_advanced`가 필요한가?**: 실무에서는 "어느 하이퍼파라미터·데이터 버전의 모델이 왜 배포되었는가"를 감사하고 문제 시 즉시 롤백해야 합니다. MLflow로 파라미터·지표·XAI 패널·가중치를 한 번에 추적합니다. (한계: 단일 SQLite 파일은 다중 사용자 동시 쓰기에 취약하므로 실운영에서는 PostgreSQL+원격 아티팩트 저장소로 확장해야 합니다.)

---

## 1. MLflow 실험 추적 & 아티팩트 로깅 흐름

```mermaid
flowchart LR
    URI["SQLite Tracking URI: sqlite:///data/outputs/mlruns/mlflow.db"] --> EXP["mlflow.set_experiment('ch06_defect_cnn_xai')"]
    EXP --> RUN["mlflow.start_run(run_name)"]
    RUN --> PARAMS["log_params: epochs, lr, base_channels, n_samples, device, seed"]
    RUN --> LOOP["에폭 루프: log_metrics(train/val loss & acc, step=epoch)"]
    LOOP --> FINAL["log_metrics: final_accuracy, macro P/R/F1, elapsed_ms"]
    FINAL --> ART["log_artifact: plots/ & xai/ & checkpoints/ & reports/"]
```

---

## 2. 코드 구성 및 아티팩트 구조

| 구성 요소 / 아티팩트 경로 | 역할 및 상세 설명 | 텐서 / 저장 위치 |
| :--- | :--- | :--- |
| `TrackedDefectCNN` | `stem(3->C->2C)` + `last_conv(2C->4C)` + `last_bn` + `last_relu(inplace=False)` + `head(GAP->Flatten->Linear)` | 입력 `(B, 3, 32, 32)` -> `fmap (B, 4C, 8, 8)` -> `logits (B, 4)` |
| `create_gradcam_sample_panel` | `model.last_relu`에 `register_forward_hook` & `register_full_backward_hook` 연결 (`inplace=False` 필수), 검증 4샘플 Grad-CAM 생성 | `data/outputs/ch06_l3_gradcam_panel.png` -> MLflow `xai/` |
| `plots/` 아티팩트 | 학습/검증 곡선 및 최종 혼동행렬 이미지 | `ch06_l3_curves.png`, `ch06_l3_cm.png` |
| `checkpoints/` 아티팩트 | 학습 완료 가중치 및 평가 지표 딕셔너리 | `data/outputs/checkpoints/ch06_mlflow_cnn.pt` |
| `reports/` 아티팩트 | `tracking_uri`, `run_id`, `metrics`, 아티팩트 경로 JSON 요약 | `data/outputs/ch06_l3_mlflow_summary.json` |

---

## 3. CLI 인자 명세

| 인자 | 기본값 | `--dry-run` 시 값 | 설명 |
| :--- | :---: | :---: | :--- |
| `--epochs` | `5` | `1` | 학습 에폭 수 (`n_samples=240`, `--dry-run` 시 `64`, 80/20 분할) |
| `--lr` | `2e-3` | `2e-3` | `Adam` 옵티마이저 학습률 |
| `--base-channels` | `16` | `16` | `TrackedDefectCNN` 초기 합성곱 채널 수 (`C -> 2C -> 4C`) |
| `--experiment-name` | `"ch06_defect_cnn_xai"` | `"ch06_defect_cnn_xai"` | MLflow Experiment 이름 |
| `--run-name` | `""` | `""` | 미지정 시 `cnn_ch{base_channels}_ep{epochs}` 자동 생성 |
| `--dry-run` | `False` | `True` | 64샘플, 1에폭 스모크 실행 |

---

## 4. MLflow 3.x SQLite 설정 참고 & 실행 예시

- 스크립트는 `tracking_uri = f"sqlite:///{(MLFLOW_DIR / 'mlflow.db').as_posix()}"`로 **MLflow 3.x SQLite** 백엔드를 사용하고, 최초 실험 생성 시 `artifact_location=(MLFLOW_DIR / "artifacts").as_uri()`로 아티팩트 루트를 지정합니다.
- `TrackedDefectCNN` 역시 Grad-CAM Hook 호환성을 위해 `nn.ReLU(inplace=False)`를 사용합니다.

```bash
# 기본 실행
python chapters/ch06_classification_xai/L3_advanced/mlflow_cnn_experiment.py --epochs 5 --lr 0.002

# 하이퍼파라미터 비교 실험
python chapters/ch06_classification_xai/L3_advanced/mlflow_cnn_experiment.py --epochs 5 --lr 0.005 --base-channels 32 --run-name cnn_ch32_lr5e3
```
