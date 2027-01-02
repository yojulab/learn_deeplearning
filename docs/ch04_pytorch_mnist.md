# Chapter 04. PyTorch 핵심 API & MNIST 실전 파이프라인 (PyTorch Core & Training Engineering)

```mermaid
flowchart LR
    L1["L1 기초: Tensor · Dataset/DataLoader · MNIST MLP 루프"] --> L2["L2 모듈화: YAML 학습 엔진 · Checkpoint Resume & Early Stopping"]
    L2 --> L3["L3 고도화: Warmup Cosine LR · Grad Clipping · torch.amp"]
```

---

## 기술 사용 이유 · 실무 업무 예시 · 한계와 보완

| 기법/기능 | 사용 이유 & 실무 업무 예시 | 이전 방식의 한계 → 본 기술 해결점 | 부족한 점(한계) & 보완 방향 |
| :--- | :--- | :--- | :--- |
| **PyTorch Tensor & `DataLoader`** | 대량 배치 로딩·GPU 가속(OCR 숫자 인식, 표준 학습 루프) | NumPy 수동 루프는 GPU/병렬 배치 불편 → 자동 배치·비동기 로딩 | `view` 비연속 메모리 오류 주의 → `contiguous()`/`reshape()` |
| **YAML 엔진 & 체크포인트** | 설정 재현·중단 후 복구(장기 학습, 팀 협업) | 하드코딩·장애 시 처음부터 재학습 → YAML 분리 + Resume/Early Stopping | 스키마 오타·버전 불일치 위험 → 실험 추적(**Ch.6**) |
| **Warmup Cosine · Clip · AMP** | GPU 메모리 절감·속도 향상·초기 발산 방지 | FP32·고정 LR은 자원 과다·수렴 불안 → 혼합 정밀도·스케줄러·클리핑 | CPU 환경 가속 미미, 이미지 `Flatten` 공간 손실 → **Ch.5** |

---

## 1. 학습 목표 & 현장 문제

### 학습 목표
- PyTorch `Tensor`의 메모리 레이아웃(`contiguous`), `view` vs `reshape`, 브로드캐스팅, 디바이스 이동(`cuda`/`mps`/`cpu`) 규칙을 정확히 이해한다.
- `Dataset`과 `DataLoader`로 배치 단위 데이터 파이프라인을 구성하고, `nn.Module` 기반 학습·검증 루프를 구현한다.
- YAML 설정 주입(`yaml_trainer`), 체크포인트 저장/재개 및 Early Stopping(`checkpoint_manager`), 그리고 Linear Warmup + Cosine Annealing LR·Gradient Clipping·`torch.amp` 혼합 정밀도(`amp_lr_scheduler_trainer`)로 실무형 학습 파이프라인을 완성한다.

### 현장 문제 시나리오
> **"노트북에서 실행되던 학습 스크립트가 서버에 올라가자 하드코딩된 경로와 하이퍼파라미터 때문에 재현이 안 되고, 10시간 학습 도중 스팟 인스턴스가 종료되어 처음부터 다시 학습해야 했습니다. 게다가 학습 후반에 Loss가 NaN으로 튀면서 GPU 메모리까지 부족해졌습니다."**
>
> 프로덕션 학습 코드는 단순한 `for epoch` 루프를 넘어 **설정 분리(YAML)**, **재개 가능한 체크포인트(Resume)**, **학습 안정화(Warmup + Grad Clipping)**, **메모리·연산 효율(AMP)** 을 기본으로 갖춰야 합니다.

---

## 2. 핵심 원리 & `[L1]` 기능별 코드 안내

### 2.1 Tensor 기초, View/Reshape, Broadcasting, Device 이동
- 전치(`.t()`, `.permute()`)된 텐서는 스트라이드(stride)가 비연속적이므로 `.view()` 호출 시 `RuntimeError`가 발생합니다. `.reshape()` 또는 `.contiguous().view()`를 사용해야 합니다.
- 브로드캐스팅은 뒤쪽 차원부터 크기가 같거나 한쪽이 `1`일 때 자동 확장되며, 이미지 채널 정규화 `(B, C, H, W) - (1, C, 1, 1)`에 필수적입니다.
- 실습 코드: [01_tensor_basics.py](../chapters/ch04_pytorch_mnist/L1_intro/01_tensor_basics.py)

### 2.2 커스텀 `Dataset` 및 `DataLoader` 미니배치 순회
- `Dataset`은 `__len__`과 단일 샘플 전처리를 포함한 `__getitem__`만 책임지고, `DataLoader`가 배치 묶기(`(B, 1, 28, 28)`), 셔플(`shuffle=True`), 검증 순서 고정(`shuffle=False`)을 담당합니다.
- 오프라인 환경에서도 즉시 실행할 수 있도록 자립형 합성 숫자 생성기를 내장했습니다.
- 실습 코드: [02_dataset_dataloader.py](../chapters/ch04_pytorch_mnist/L1_intro/02_dataset_dataloader.py)

### 2.3 `nn.Module` 기반 MNIST MLP 최소 학습 루프
- 학습 시에는 `model.train()`(Dropout 활성)과 `optimizer.zero_grad() -> loss.backward() -> optimizer.step()` 순서를 따르고, 검증 시에는 `model.eval()` + `@torch.no_grad()`로 불필요한 연산 그래프 생성을 차단합니다.
- 기본 오프라인 합성 데이터로 동작하며 `--download` 플래그 지정 시 `torchvision.datasets.MNIST`를 내려받아 학습합니다.
- 실습 코드: [03_mnist_mlp_train.py](../chapters/ch04_pytorch_mnist/L1_intro/03_mnist_mlp_train.py)

---

## 3. 실무 모듈화 & `[L2]` 통합 구현

### 3.1 YAML 설정 주입 모듈형 학습 엔진 (`yaml_trainer.py`)
- 하이퍼파라미터를 코드에서 분리해 [default_mnist_mlp.yaml](../chapters/ch04_pytorch_mnist/L2_practice/default_mnist_mlp.yaml)에 선언하고, `shared.utils`(시드 고정·로거·학습 곡선·혼동행렬) 및 `shared.metrics`(매크로/클래스별 Precision·Recall·F1)와 연동합니다.
- CLI `--epochs` 및 `--dry-run` 오버라이드를 지원하며 `data/outputs/ch04_l2_yaml_trainer_report.json`을 생성합니다.
- 실습 코드: [yaml_trainer.py](../chapters/ch04_pytorch_mnist/L2_practice/yaml_trainer.py)

```bash
python chapters/ch04_pytorch_mnist/L2_practice/yaml_trainer.py --epochs 5
```

### 3.2 체크포인트 저장/재개(Resume) & Early Stopping (`checkpoint_manager.py`)
- 매 에폭 검증 손실(`val_loss`)을 추적해 개선 시 `best_model.pt`를 갱신하고, 중단 복구용 `last_model.pt`에는 `model_state_dict`뿐 아니라 `optimizer_state_dict`, `epoch`, `best_val_loss`, `bad_epochs`를 함께 저장합니다.
- Phase 1(중단) → Phase 2(새 모델 인스턴스에 `last_model.pt` 복원 후 이어 학습) → Early Stopping 발동 및 `best_model.pt` 로드까지의 전체 수명 주기를 자동 검증합니다.
- 실습 코드: [checkpoint_manager.py](../chapters/ch04_pytorch_mnist/L2_practice/checkpoint_manager.py)

```bash
python chapters/ch04_pytorch_mnist/L2_practice/checkpoint_manager.py --epochs 6 --patience 3
```

---

## 4. 트러블슈팅 Top 3 & `[L3]` 확장

### 트러블슈팅 Top 3
1. **`model.eval()`과 `torch.no_grad()` 중 하나를 빠뜨리는 실수**
   - 원인: `model.eval()` 없이 검증하면 Dropout/BatchNorm이 학습 모드로 동작해 검증 정확도가 흔들리고, `no_grad()` 없이 검증하면 중간 활성화가 메모리에 남아 OOM이 발생합니다.
   - 해결: 검증 루프 진입 시 항상 `model.eval()`과 `with torch.no_grad():`를 쌍으로 사용합니다.
2. **Resume 시 옵티마이저 상태(`optimizer_state_dict`) 누락으로 학습 곡선이 튀는 현상**
   - 원인: Adam/AdamW의 1차/2차 모멘트 버퍼($m_t, v_t$)를 복원하지 않고 가중치만 로드하면 재개 직후 스텝 크기가 초기화되어 손실이 일시 급등합니다.
   - 해결: `last_model.pt`에 `optimizer.state_dict()`와 스케줄러·Early Stopping 카운터를 함께 저장하고 `weights_only=True`로 안전하게 복원합니다.
3. **AMP(`float16`) 학습 중 기울기 언더플로우(Underflow) 또는 NaN 폭발**
   - 원인: `float16`은 표현 범위가 좁아 작은 기울기가 0으로 사라지거나, 큰 기울기에서 `inf/nan`이 발생합니다.
   - 해결: `GradScaler`로 손실을 스케일링하고, `clip_grad_norm_` 호출 **직전**에 반드시 `scaler.unscale_(optimizer)`를 실행해 실제 스케일 기준으로 기울기를 자릅니다.

### `[L3]` 확장: Warmup + Cosine LR + Gradient Clipping + `torch.amp`
- `LambdaLR`로 스텝 단위 **Linear Warmup + Cosine Annealing** 스케줄러를 구현해 초반 가중치 폭발을 방지하고 후반 미세 수렴을 유도합니다.
- `torch.amp.autocast`와 `GradScaler`를 디바이스(`cuda`는 `float16 + GradScaler`, `cpu`는 `bfloat16`, `mps`는 안전 폴백)에 맞춰 통합하고, 클리핑 전후 Gradient Norm 변화를 시각화합니다.
- 실습 코드: [amp_lr_scheduler_trainer.py](../chapters/ch04_pytorch_mnist/L3_advanced/amp_lr_scheduler_trainer.py)

```bash
python chapters/ch04_pytorch_mnist/L3_advanced/amp_lr_scheduler_trainer.py --epochs 6 --warmup-epochs 2
```

---

## 5. 심화 과제 & 기술 면접 질문 2개

### 심화 과제
1. `default_mnist_mlp.yaml`을 복사해 `hidden_dims: [512, 256, 128]`, `optimizer: sgd`, `lr: 0.01` 실험 설정 파일을 만들고 `yaml_trainer.py --config ...`로 기존 AdamW 베이스라인과 `macro_f1`을 비교하세요.
2. `amp_lr_scheduler_trainer.py`에 `CheckpointManager`를 통합해 AMP 환경에서 `scaler.state_dict()`와 `scheduler.state_dict()`까지 저장·복원하도록 확장하세요.

### 기술 면접 질문 & 모범 답변 키워드

#### Q1. PyTorch에서 `view()`와 `reshape()`의 내부 동작 차이는 무엇이며, 언제 `RuntimeError`가 발생하나요?
- **모범 답변 키워드**:
  - **메모리 연속성(`contiguous`)**: `view()`는 텐서 데이터를 복사하지 않고 메타데이터(shape/stride)만 재해석하므로 메모리가 C-연속(contiguous)일 때만 동작함.
  - **예외 발생 조건**: `transpose()`, `permute()`, 슬라이싱 등으로 스트라이드가 비연속적이 된 상태에서 `view()`를 호출하면 `RuntimeError` 발생.
  - **`reshape()` 동작**: 연속적이면 `view()`처럼 무복사(zero-copy) 뷰를 반환하고, 비연속적이면 내부적으로 `.contiguous()` 복사본을 생성한 뒤 모양을 바꿈.

#### Q2. AMP(`float16`) 학습에서 Gradient Clipping을 적용할 때 반드시 지켜야 하는 호출 순서와 이유를 설명하세요.
- **모범 답변 키워드**:
  - **표준 순서**: `scaler.scale(loss).backward()` → **`scaler.unscale_(optimizer)`** → `clip_grad_norm_(...)` → `scaler.step(optimizer)` → `scaler.update()`.
  - **이유**: `scaler.scale(loss)` 이후 `param.grad`에는 스케일 팩터($S$)가 곱해진 상태이므로, `unscale_()` 없이 클리핑하면 실제보다 $S$배 작아진 임계값으로 잘못 잘리게 됨.
  - **오버플로우 안전장치**: `unscale_` 과정에서 `inf/nan`이 감지되면 `scaler.step()`이 자동으로 옵티마이저 업데이트를 건너뛰고 스케일 팩터를 축소함.
