# ch02. im2col 합성곱, RNN/GRU 기울기 소실 및 Bahdanau 어텐션

## 1. 단원 학습 목표 & 아키텍처 위치

- `im2col` 기반 2D Conv/MaxPool과 수용 영역(Receptive Field) 분석, 시퀀스 길이 증가에 따른 RNN vs GRU 기울기 보존 비교, Bahdanau 가산 어텐션을 구현합니다.
- 본 단원은 **오프라인 결정론 환경(`RANDOM_SEED=42`)** 에서 외부 API 키나 GPU 없이 즉시 실행·검증할 수 있도록 구성되어 있습니다.
- `01_beginner.py`(핵심 원리 최소 구현) → `02_expert.py`(Pydantic 검증·정량 지표·실무 패턴) → `test_ch02.py`(자동 회귀 검증) 순서로 학습합니다.

## 2. 아키텍처 / 파이프라인 다이어그램 (Mermaid)

```mermaid
flowchart LR
    X["NCHW 입력"] --> I2C["im2col + GEMM Conv2D"]
    I2C --> POOL["MaxPool2D + RF 분석"]
    SEQ["시퀀스 입력"] --> RG["RNN vs GRU 기울기 노름"]
    SEQ --> BAH["Bahdanau 가산 어텐션"]
```

## 3. 디렉터리 및 소스 파일 구조

```text
chapters/ch02_classic_cnn_rnn_bahdanau/
├── __init__.py
├── README.md
├── 01_beginner.py      # 핵심 개념 최소 동작 코드 (run_beginner)
├── 02_expert.py        # 검증·정량 지표 포함 실무 코드 (run_expert)
├── lab_minimal.ipynb   # 입문/심화 결과 비교 노트북
└── test_ch02.py         # pytest 자동 검증
```

## 4. 실습 방식 & 실행 명령어

### Docker 실행
```bash
cd dockers && ./run.sh --profile app up -d
./run.sh exec app python chapters/ch02_classic_cnn_rnn_bahdanau/01_beginner.py
./run.sh exec app python chapters/ch02_classic_cnn_rnn_bahdanau/02_expert.py
./run.sh exec app pytest chapters/ch02_classic_cnn_rnn_bahdanau -v
```

### 로컬 실행
```bash
PYTHONPATH=. python chapters/ch02_classic_cnn_rnn_bahdanau/01_beginner.py
PYTHONPATH=. python chapters/ch02_classic_cnn_rnn_bahdanau/02_expert.py
PYTHONPATH=. pytest chapters/ch02_classic_cnn_rnn_bahdanau -v
```

### AI CLI 추천 프롬프트
1. `im2col` 변환이 이중 루프 합성곱보다 빠른 이유를 메모리 캐시 지역성 측면에서 설명해줘.
2. `analyze_receptive_field`에 3x3 stride 1 레이어를 추가하면 RF가 얼마씩 증가하는지 계산해줘.
3. GRU의 업데이트 게이트 `z`가 장기 의존성 기울기를 어떻게 보존하는지 요약해줘.

## 5. 핵심 체크리스트 & 실무 팁

- [x] Receptive Field는 커널 크기뿐 아니라 누적 stride(`jump`)의 영향을 크게 받습니다.
- [x] 장기 시퀀스에서는 Vanilla RNN의 야코비안 곱이 급격히 0으로 수렴합니다.
- [x] Bahdanau 어텐션 가중치 합은 항상 1.0이며, 디코더 상태와 인코더 전체를 동적으로 정렬합니다.
