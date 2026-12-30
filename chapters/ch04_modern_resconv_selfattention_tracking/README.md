# ch04. ResNet/DWConv FLOPs 분석, Multi-Head Self-Attention 및 실험 추적

## 1. 단원 학습 목표 & 아키텍처 위치

- Residual/Inverted Bottleneck 블록과 Depthwise Separable Conv FLOPs 절감률, Scaled Dot-Product Multi-Head Self-Attention, MLflow/W&B 호환 JSONL 실험 추적기를 구현합니다.
- 본 단원은 **오프라인 결정론 환경(`RANDOM_SEED=42`)** 에서 외부 API 키나 GPU 없이 즉시 실행·검증할 수 있도록 구성되어 있습니다.
- `01_beginner.py`(핵심 원리 최소 구현) → `02_expert.py`(Pydantic 검증·정량 지표·실무 패턴) → `test_ch04.py`(자동 회귀 검증) 순서로 학습합니다.

## 2. 아키텍처 / 파이프라인 다이어그램 (Mermaid)

```mermaid
flowchart LR
    CONV["표준 Conv vs DW-Separable"] --> FLOP["FLOPs 절감률 분석"]
    TOK["(B, S, D) 토큰"] --> MHSA["Multi-Head Self-Attention"]
    RUN["학습 메트릭"] --> TRK["JSONL Artifact Tracker"]
```

## 3. 디렉터리 및 소스 파일 구조

```text
chapters/ch04_modern_resconv_selfattention_tracking/
├── __init__.py
├── README.md
├── 01_beginner.py      # 핵심 개념 최소 동작 코드 (run_beginner)
├── 02_expert.py        # 검증·정량 지표 포함 실무 코드 (run_expert)
├── lab_minimal.ipynb   # 입문/심화 결과 비교 노트북
└── test_ch04.py         # pytest 자동 검증
```

## 4. 실습 방식 & 실행 명령어

### Docker 실행
```bash
cd dockers && ./run.sh --profile app up -d
./run.sh exec app python chapters/ch04_modern_resconv_selfattention_tracking/01_beginner.py
./run.sh exec app python chapters/ch04_modern_resconv_selfattention_tracking/02_expert.py
./run.sh exec app pytest chapters/ch04_modern_resconv_selfattention_tracking -v
```

### 로컬 실행
```bash
PYTHONPATH=. python chapters/ch04_modern_resconv_selfattention_tracking/01_beginner.py
PYTHONPATH=. python chapters/ch04_modern_resconv_selfattention_tracking/02_expert.py
PYTHONPATH=. pytest chapters/ch04_modern_resconv_selfattention_tracking -v
```

### AI CLI 추천 프롬프트
1. 3x3 커널 기준 Depthwise Separable Conv의 이론적 FLOPs 절감 공식을 유도해줘.
2. Scaled Dot-Product Attention에서 `sqrt(d_k)`로 나누지 않으면 softmax 기울기가 어떻게 되는지 설명해줘.
3. JSONL 실험 로그에 Git 커밋 해시와 난수 시드를 함께 기록해야 하는 재현성 이유를 정리해줘.

## 5. 핵심 체크리스트 & 실무 팁

- [x] 표준 Conv 대비 3x3 DW-Separable Conv는 약 8~9배 가까운 연산량을 절감합니다.
- [x] Multi-Head Self-Attention의 헤드 수(`num_heads`)는 임베딩 차원(`embed_dim`)의 약수여야 합니다.
- [x] 오프라인 환경에서는 append-only JSONL 아티팩트 로거로 재현성을 확보합니다.
