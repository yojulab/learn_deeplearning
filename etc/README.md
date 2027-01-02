# `etc/` — 레거시 코드 및 이전 버전 아카이브 (`learn_deeplearning`)

`learn_dl_cnn_core` 표준 구조로 개편하면서 기존 자산과 이전 4개 챕터를 보존한 디렉터리입니다.

```mermaid
flowchart LR
    LEG["etc/legacy_* (이전 4챕터 · 구 코드 · 보조 데이터)"] --> CUR["현재 표준 구조 (chapters/ch01~ch06 · data/)"]
```

| 경로 | 보관 내용 | 신규 반영 위치 |
| :--- | :--- | :--- |
| `etc/legacy_chapters/` | 이전 NumPy 전용 4개 챕터(`ch01`~`ch04`) | `chapters/ch01`~`ch06` (PyTorch + Jupytext + XAI + MLflow) |
| `etc/legacy_codes/` | 구 강의 노트북/스크립트(`perceptron/`, `CNN/`, `pytourch/`, `tensorflow2/`, `RNN/`, `GAN/`, `transferlearning/` 등) | 핵심 원리를 `ch01`~`ch06`로 재정비 |
| `etc/legacy_datas/` | `handMNIST2828_predict.xlsx`, `videos/UCF-101/` 등 비핵심 보조 데이터 | 핵심 CSV/이미지는 `data/tabular/`, `data/images/`로 이관 |
