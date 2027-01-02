# `docs/` — 딥러닝 기초 & CNN 원리 5단 구성 교안 & 웹 PPT 허브

모든 교안(`ch01`~`ch06`)은 AI 엔지니어 취업 준비생 눈높이에 맞춰 동일한 **5단 구성**으로 작성되었으며, 순수 SVG 기반 GitHub Pages 웹 PPT와 챕터별 시각화 대시보드(`viz/`)를 함께 제공합니다.

- **웹 PPT 바로가기**: [홈 포털 (index.html)](./index.html) · [프롤로그 (prologue.html)](./prologue.html) · [메인 강의 (lecture.html)](./lecture.html) · [발표자 창 (presenter.html)](./presenter.html)
- **GitHub Pages 배포**: `https://yojulab.github.io/learn_dl_cnn_core/`

> **왜 `docs/` 5단 교안 + 순수 SVG 웹 PPT 허브를 두는가?**
> - **도입 이유**: 코드만으로는 현업에서 이 기술을 쓰는 이유, 이전 방식의 한계, 오분류·기울기 소실 트러블슈팅 의사결정 과정을 전달하기 어렵습니다.
> - **해결점**: Markdown 5단 교안으로 면접·실무 맥락을 체계화하고, 외부 CDN 의존 없는 순수 SVG 웹 PPT와 `viz/` 대시보드로 오프라인·GitHub Pages 어디서나 시각적 직관을 제공합니다.
> - **부족한 점(주의점)**: 정적 교안·시각화 요약은 최신 프레임워크 버전별 미세 동작 차이를 모두 반영하지 못하므로 실제 실습 코드와 `tests/test_dod.py` 실행 결과로 교차 검증해야 합니다.

## 1. 교안 5단 학습 구조

```mermaid
flowchart LR
    S1["1. 학습 목표 및 현장 문제"] --> S2["2. 핵심 원리 및 L1 실습"]
    S2 --> S3["3. 실무 모듈화 및 L2 구현"]
    S3 --> S4["4. 트러블슈팅 Top 3 및 L3 확장"]
    S4 --> S5["5. 심화 과제 및 기술 면접 Q&A"]
```

## 2. 챕터별 교안 목록 및 대응 코드

| 챕터 | 교안 문서 | 핵심 현장 문제 | 대응 챕터 README |
| :---: | :--- | :--- | :--- |
| **Ch.1** | [ch01_perceptron_mlp.md](./ch01_perceptron_mlp.md) | 선형 분류기 한계와 차원 불일치(Shape mismatch) 디버깅 | [ch01 README](../chapters/ch01_perceptron_mlp/README.md) |
| **Ch.2** | [ch02_activation_forward.md](./ch02_activation_forward.md) | 깊은 망 기울기 소실, Dead ReLU, Softmax 오버플로우 | [ch02 README](../chapters/ch02_activation_forward/README.md) |
| **Ch.3** | [ch03_loss_backprop.md](./ch03_loss_backprop.md) | 수동 역전파 버그 검증과 20층 기울기 소실 진단 | [ch03 README](../chapters/ch03_loss_backprop/README.md) |
| **Ch.4** | [ch04_pytorch_mnist.md](./ch04_pytorch_mnist.md) | 재현 가능한 YAML 학습 엔진과 체크포인트 중단/재개 | [ch04 README](../chapters/ch04_pytorch_mnist/README.md) |
| **Ch.5** | [ch05_cnn_core.md](./ch05_cnn_core.md) | 결함 크기에 맞는 수용영역(RF) 설계 및 연산량 최적화 | [ch05 README](../chapters/ch05_cnn_core/README.md) |
| **Ch.6** | [ch06_classification_xai.md](./ch06_classification_xai.md) | 오분류 원인 설명(Grad-CAM)과 실험 이력 관리(MLflow) | [ch06 README](../chapters/ch06_classification_xai/README.md) |
