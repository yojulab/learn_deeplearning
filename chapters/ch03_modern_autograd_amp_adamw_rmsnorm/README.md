# ch03. 동적 Autograd, AMP 손실 스케일링, AdamW 및 정규화 비교

## 1. 단원 학습 목표 & 아키텍처 위치

- 스칼라 동적 Autograd 엔진과 GELU/SiLU/SwiGLU 활성화, FP16 동적 손실 스케일링(AMP), AdamW+Warmup/Cosine+그래디언트 누적/클리핑, BN/LN/RMSNorm 및 Label Smoothing을 구현합니다.
- 본 단원은 **오프라인 결정론 환경(`RANDOM_SEED=42`)** 에서 외부 API 키나 GPU 없이 즉시 실행·검증할 수 있도록 구성되어 있습니다.
- `01_beginner.py`(핵심 원리 최소 구현) → `02_expert.py`(Pydantic 검증·정량 지표·실무 패턴) → `test_ch03.py`(자동 회귀 검증) 순서로 학습합니다.

## 2. 아키텍처 / 파이프라인 다이어그램 (Mermaid)

```mermaid
flowchart LR
    NODE["TensorNode Autograd"] --> ACT["GELU / SiLU / SwiGLU"]
    GRAD["FP32/FP16 Grad"] --> AMP["동적 손실 스케일링"]
    AMP --> OPT["AdamW + Warmup + Cosine"]
    OPT --> NORM["BN / LN / RMSNorm"]
```

## 3. 디렉터리 및 소스 파일 구조

```text
chapters/ch03_modern_autograd_amp_adamw_rmsnorm/
├── __init__.py
├── README.md
├── 01_beginner.py      # 핵심 개념 최소 동작 코드 (run_beginner)
├── 02_expert.py        # 검증·정량 지표 포함 실무 코드 (run_expert)
├── lab_minimal.ipynb   # 입문/심화 결과 비교 노트북
└── test_ch03.py         # pytest 자동 검증
```

## 4. 실습 방식 & 실행 명령어

### Docker 실행
```bash
cd dockers && ./run.sh --profile app up -d
./run.sh exec app python chapters/ch03_modern_autograd_amp_adamw_rmsnorm/01_beginner.py
./run.sh exec app python chapters/ch03_modern_autograd_amp_adamw_rmsnorm/02_expert.py
./run.sh exec app pytest chapters/ch03_modern_autograd_amp_adamw_rmsnorm -v
```

### 로컬 실행
```bash
PYTHONPATH=. python chapters/ch03_modern_autograd_amp_adamw_rmsnorm/01_beginner.py
PYTHONPATH=. python chapters/ch03_modern_autograd_amp_adamw_rmsnorm/02_expert.py
PYTHONPATH=. pytest chapters/ch03_modern_autograd_amp_adamw_rmsnorm -v
```

### AI CLI 추천 프롬프트
1. Adam에 L2 정규화를 더하는 것과 AdamW의 Decoupled Weight Decay가 어떻게 다른지 설명해줘.
2. FP16 혼합 정밀도 학습에서 오버플로우 발생 시 스케일을 0.5배로 줄이고 스텝을 건너뛰는 이유를 정리해줘.
3. LLM에서 LayerNorm 대신 Pre-LN RMSNorm이 선호되는 연산 효율 이유를 분석해줘.

## 5. 핵심 체크리스트 & 실무 팁

- [x] 동적 손실 스케일링은 오버플로우가 발생하면 업데이트를 스킵하고 scale을 즉시 절반으로 낮춥니다.
- [x] Gradient Accumulation은 작은 배치에서도 큰 유효 배치 크기를 모사할 때 사용합니다.
- [x] RMSNorm은 평균 차감을 생략해 메모리 대역폭과 연산량을 절감합니다.
