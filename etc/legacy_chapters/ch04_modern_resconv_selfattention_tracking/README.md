# ch04. ResNet vs ConvNeXt DWConv FLOPs, Pre-LN Transformer Encoder & Tracker

- **사용 데이터**: `data/sequences/sensor_seq_attention.json`
- **핵심 내용**: ResNet 잔차 블록 vs ConvNeXt 역병목(DWConv) FLOPs 비교, Pre-LN Transformer Encoder(MHSA + SwiGLU FFN), JSONL 실험 추적기
- **산출물**: `data/outputs/runs/ch04_metrics.jsonl`

## 4가지 실행 모드

```bash
# 1) Docker
cd dockers && ./run.sh exec app python chapters/ch04_modern_resconv_selfattention_tracking/02_expert.py
# 2) 로컬 직접 실행 (PYTHONPATH 불필요)
python chapters/ch04_modern_resconv_selfattention_tracking/01_beginner.py
python chapters/ch04_modern_resconv_selfattention_tracking/02_expert.py
# 3) VS Code / Notebook: lab_minimal.ipynb
# 4) pytest
pytest chapters/ch04_modern_resconv_selfattention_tracking -v
```
