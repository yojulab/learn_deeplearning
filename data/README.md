# Dataset Assets (`learn_deeplearning`)

모든 실습 데이터는 100% 오프라인·결정론적(`seed=42`)으로 생성되어 저장소에 커밋되어 있습니다.

## 파일 목록 및 구조

| 경로 | 포맷 | 형상 / 규모 | 사용 챕터 | 설명 |
| --- | --- | --- | --- | --- |
| `tabular/xor_and_spiral.csv` | CSV | 320행 × 4열 (`dataset, x1, x2, label`) | `ch01` | 노이즈 XOR 160점 + 2-Arm 나선(spiral) 160점 이진 분류 데이터 |
| `images/micro_digits_8x8.npz` | NPZ | `images: (48, 8, 8)`, `labels: (48,)` | `ch02` | 4종 숫자 패턴(0~3) 8×8 그레이스케일 이미지 및 라벨 |
| `sequences/sensor_seq_attention.json` | JSON | 16샘플 × `(seq_len=32, feat_dim=8)` | `ch02`, `ch04` | 장기 의존 센서 시퀀스, 스파이크 위치, Bahdanau 어텐션 타겟 분포 |
| `outputs/` | *(gitignored)* | 런타임 산출물 | 전체 | `ch01_optimizers.json`, `ch02_cnn_attention.png`, `ch03_modern_train.json`, `runs/ch04_metrics.jsonl` |

## 재생성 명령

```bash
python -m shared.lecture_data
```
