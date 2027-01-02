# Ch06-L2 실전: Hook 기반 Grad-CAM & 오분류 Top-N 에러 분석기

> **상위 챕터**: [ch06_classification_xai/README.md](../README.md) · **전체 교안**: [docs/ch06_classification_xai.md](../../../docs/ch06_classification_xai.md) · **이전/다음**: [L1_intro](../L1_intro/README.md) | [L3_advanced](../L3_advanced/README.md)

`L2_practice/`의 [gradcam_error_analyzer.py](./gradcam_error_analyzer.py)는 PyTorch `register_forward_hook`과 `register_full_backward_hook`을 이용해 **Grad-CAM** 클래스를 직접 구현하고, 검증 세트에서 **고신뢰 오분류(High-Confidence Error)** 샘플을 우선 선별해 원본 vs XAI 히트맵 오버레이 그리드 및 JSON 에러 리포트를 자동 생성합니다.

> **왜 `L1_intro` 이후 `L2_practice`가 필요한가?**: 품질 엔지니어를 납득시키고 배경 노이즈에 의한 잘못된 학습(Shortcut)을 잡으려면 예측 근거를 시각적으로 확인해야 합니다. 고신뢰 오분류에 Grad-CAM을 씌워 우선 디버깅합니다. (한계: 실험마다 생성된 리포트·히트맵·체크포인트를 수동 파일명으로 관리하면 비교·감사가 어려움 → `L3_advanced`)

---

## 1. Grad-CAM 추출 및 오분류 분석 흐름

```mermaid
flowchart TD
    IN["입력 이미지 (1, 3, 32, 32)"] --> STEM["DefectXAINet.stem -> (1, 32, 8, 8)"]
    STEM --> TCONV["target_conv -> target_bn -> target_relu (inplace=False) -> (1, 64, 8, 8)"]
    TCONV --> FH["register_forward_hook -> activations"]
    TCONV --> HEAD["gap -> fc -> logits (1, 4)"]
    HEAD --> BWD["with torch.enable_grad(): logits[0, target_cls].backward()"]
    BWD --> BH["register_full_backward_hook -> gradients"]
    FH --> CAM["weights = mean(grad) -> ReLU(sum(w*act)) -> Bilinear (32x32)"]
    BH --> CAM
    CAM --> ERR["select_top_error_samples -> save_gradcam_error_grid & handle.remove()"]
```

---

## 2. 클래스·함수 구성 및 산출물

| 구성 요소 | 역할 및 구현 상세 | 주요 입출력 Shape / 데이터 |
| :--- | :--- | :--- |
| `DefectXAINet` | `stem` (`3->16->32`, `MaxPool2d(2)` x2) + `target_conv(32->64)` + `target_bn` + `target_relu(inplace=False)` + `gap` + `fc(64->4)` | 입력 `(B, 3, 32, 32)` -> `fmap (B, 64, 8, 8)` -> `logits (B, 4)` |
| `GradCAM` | `register_forward_hook` + `register_full_backward_hook` 등록, `generate()` 내부 `torch.enable_grad()` 보장, `close()`로 핸들 해제 | 단일 입력 `(1, 3, 32, 32)` -> 정규화된 `(32, 32)` 히트맵, `pred_cls`, `conf` |
| `select_top_error_samples` | 검증 세트 추론 후 오분류(`is_error=True`)를 신뢰도 내림차순 우선 선별, 부족 시 저신뢰 정답(`LOW-CONF`) 보충 | `selected_top_n` 레코드 리스트, `y_true`, `y_pred` |
| `save_gradcam_error_grid` | 선별된 Top-N 샘플의 원본 이미지와 `jet` 컬러맵(`alpha=0.45`) Grad-CAM 오버레이 그리드 저장 | `data/outputs/ch06_l2_gradcam_errors.png` |

---

## 3. CLI 인자 및 생성 산출물

| 구분 | 항목 | 값 / 경로 | 설명 |
| :--- | :--- | :--- | :--- |
| **CLI** | `--epochs` | `6` (`--dry-run` 시 `1`) | `DefectXAINet` 학습 에폭 수 (`240` 샘플 75/25 분할, `--dry-run` 시 `64` 샘플) |
| **CLI** | `--top-n` | `4` | Grad-CAM 그리드에 시각화할 Top-N 샘플 수 |
| **CLI** | `--dry-run` | `False` | 64샘플, 1에폭 스모크 테스트 실행 |
| **산출물** | Grad-CAM 그리드 | `data/outputs/ch06_l2_gradcam_errors.png` | 원본 vs Grad-CAM 오버레이 Top-N 비교 패널 |
| **산출물** | 혼동행렬 & 체크포인트 | `data/outputs/ch06_l2_cm.png`, `data/outputs/checkpoints/ch06_defect_cnn.pt` | 검증 혼동행렬 및 모델 가중치(`model_state_dict`, `class_names`) |
| **산출물** | JSON 에러 리포트 | `data/outputs/ch06_l2_error_report.json` | 전체 지표(`metrics`), `selected_top_n`, `actual_errors_in_selection`, 아티팩트 경로 |

---

## 4. `inplace=False` 필수 주의사항 & 실행 예시

- `DefectXAINet`의 모든 `nn.ReLU`는 **`inplace=False`** 로 설정되어 있습니다. `inplace=True`를 사용하면 순전파 출력 텐서가 제자리 수정되어 PyTorch `register_full_backward_hook` 실행 시 역전파 그래프 무결성 오류가 발생합니다.
- 사용 후에는 `try ... finally: gradcam.close()` 패턴으로 Hook 핸들을 반드시 해제합니다.

```bash
python chapters/ch06_classification_xai/L2_practice/gradcam_error_analyzer.py --epochs 6 --top-n 4
```
