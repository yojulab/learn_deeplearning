# ch01. 단층 퍼셉트론 한계, MLP 역전파 및 6종 옵티마이저 비교

- **사용 데이터**: `data/tabular/xor_and_spiral.csv` (XOR 160점 + 2D Spiral 160점)
- **핵심 내용**: 수동 체인룰 역전파 + 수치 미분 검증, 6종 옵티마이저(`SGD`, `Momentum`, `Nesterov`, `AdaGrad`, `RMSProp`, `Adam`), L1/L2/Dropout/Early Stopping
- **산출물**: `data/outputs/ch01_optimizers.json`

## 4가지 실행 모드

```bash
# 1) Docker
cd dockers && ./run.sh exec app python chapters/ch01_classic_mlp_backprop_optimizers/02_expert.py
# 2) 로컬 직접 실행 (PYTHONPATH 불필요)
python chapters/ch01_classic_mlp_backprop_optimizers/01_beginner.py
python chapters/ch01_classic_mlp_backprop_optimizers/02_expert.py
# 3) VS Code / Notebook: lab_minimal.ipynb
# 4) pytest
pytest chapters/ch01_classic_mlp_backprop_optimizers -v
```
