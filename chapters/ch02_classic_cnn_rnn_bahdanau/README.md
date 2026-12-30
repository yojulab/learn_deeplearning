# ch02. im2col CNN, RNN/LSTM/GRU 기울기 소실 및 Bahdanau 어텐션

- **사용 데이터**: `data/images/micro_digits_8x8.npz`, `data/sequences/sensor_seq_attention.json`
- **핵심 내용**: `im2col` Conv2D/MaxPool 및 수용장 분석, RNN vs LSTM vs GRU 기울기 보존 비교, Bahdanau 가산 어텐션
- **산출물**: `data/outputs/ch02_cnn_attention.png` (PIL 비교 그리드)

## 4가지 실행 모드

```bash
# 1) Docker
cd dockers && ./run.sh exec app python chapters/ch02_classic_cnn_rnn_bahdanau/02_expert.py
# 2) 로컬 직접 실행 (PYTHONPATH 불필요)
python chapters/ch02_classic_cnn_rnn_bahdanau/01_beginner.py
python chapters/ch02_classic_cnn_rnn_bahdanau/02_expert.py
# 3) VS Code / Notebook: lab_minimal.ipynb
# 4) pytest
pytest chapters/ch02_classic_cnn_rnn_bahdanau -v
```
