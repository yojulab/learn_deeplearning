# ch03. Module/Linear, 동적 Autograd, AMP, AdamW, RMSNorm 및 DropPath

- **사용 데이터**: 결정론적 시드(`seed=42`) 기반 합성 배치 + Autograd 스칼라 그래프
- **핵심 내용**: `Module`/`Linear` 설계 패턴, 동적 Autograd & FP16 AMP 손실 스케일링, AdamW + Warmup Cosine + Grad Clip/Accum, BN/LN/Pre-LN RMSNorm + Label Smoothing + DropPath(Stochastic Depth)
- **산출물**: `data/outputs/ch03_modern_train.json`

## 4가지 실행 모드

```bash
# 1) Docker
cd dockers && ./run.sh exec app python chapters/ch03_modern_autograd_amp_adamw_rmsnorm/02_expert.py
# 2) 로컬 직접 실행 (PYTHONPATH 불필요)
python chapters/ch03_modern_autograd_amp_adamw_rmsnorm/01_beginner.py
python chapters/ch03_modern_autograd_amp_adamw_rmsnorm/02_expert.py
# 3) VS Code / Notebook: lab_minimal.ipynb
# 4) pytest
pytest chapters/ch03_modern_autograd_amp_adamw_rmsnorm -v
```
