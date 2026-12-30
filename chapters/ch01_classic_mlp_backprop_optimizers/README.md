# ch01. 단층 퍼셉트론 한계, MLP 역전파 및 옵티마이저 비교

## 1. 단원 학습 목표 & 아키텍처 위치

- 단층 퍼셉트론의 XOR 실패를 확인하고 2층 MLP 수동 역전파와 수치 미분 검증, SGD/Momentum/RMSProp 수렴 비교, L2/Dropout/Early Stopping을 실습합니다.
- 본 단원은 **오프라인 결정론 환경(`RANDOM_SEED=42`)** 에서 외부 API 키나 GPU 없이 즉시 실행·검증할 수 있도록 구성되어 있습니다.
- `01_beginner.py`(핵심 원리 최소 구현) → `02_expert.py`(Pydantic 검증·정량 지표·실무 패턴) → `test_ch01.py`(자동 회귀 검증) 순서로 학습합니다.

## 2. 아키텍처 / 파이프라인 다이어그램 (Mermaid)

```mermaid
flowchart LR
    XOR["XOR 데이터"] --> P["단층 퍼셉트론 (실패)"]
    XOR --> MLP["2층 MLP + 수동 역전파"]
    MLP --> GC["수치 미분 검증"]
    MLP --> OPT["SGD / Momentum / RMSProp"]
```

## 3. 디렉터리 및 소스 파일 구조

```text
chapters/ch01_classic_mlp_backprop_optimizers/
├── __init__.py
├── README.md
├── 01_beginner.py      # 핵심 개념 최소 동작 코드 (run_beginner)
├── 02_expert.py        # 검증·정량 지표 포함 실무 코드 (run_expert)
├── lab_minimal.ipynb   # 입문/심화 결과 비교 노트북
└── test_ch01.py         # pytest 자동 검증
```

## 4. 실습 방식 & 실행 명령어

### Docker 실행
```bash
cd dockers && ./run.sh --profile app up -d
./run.sh exec app python chapters/ch01_classic_mlp_backprop_optimizers/01_beginner.py
./run.sh exec app python chapters/ch01_classic_mlp_backprop_optimizers/02_expert.py
./run.sh exec app pytest chapters/ch01_classic_mlp_backprop_optimizers -v
```

### 로컬 실행
```bash
PYTHONPATH=. python chapters/ch01_classic_mlp_backprop_optimizers/01_beginner.py
PYTHONPATH=. python chapters/ch01_classic_mlp_backprop_optimizers/02_expert.py
PYTHONPATH=. pytest chapters/ch01_classic_mlp_backprop_optimizers -v
```

### AI CLI 추천 프롬프트
1. `numerical_gradient_check`에서 중앙 차분(2-sided)이 전진 차분보다 정확한 이유를 수식으로 설명해줘.
2. Dropout의 Inverted Scaling(`1 / keep_prob`)을 추론 시 생략할 수 있는 원리를 정리해줘.
3. SGD, Momentum, RMSProp의 손실 곡선 차이를 학습률 민감도 관점에서 비교해줘.

## 5. 핵심 체크리스트 & 실무 팁

- [x] 새로운 레이어 역전파를 작성하면 반드시 중앙 차분 수치 미분 검증(상대오차 < 1e-4)을 통과시킵니다.
- [x] Early Stopping은 학습 손실이 아닌 검증 손실 기준으로 patience 카운터를 관리합니다.
- [x] L2 감쇠와 Dropout은 학습 시에는 강도를 높이지만 추론 시에는 Dropout을 비활성화합니다.
