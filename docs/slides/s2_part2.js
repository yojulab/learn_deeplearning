(function () {
  const { title, card, abbr, diagramCard, partDividerSlide, vizLayout, codeNavSlide } = UI;

  // Part 2 Divider
  DECK.slide({
    id: 'p2-intro',
    part: 'p2',
    chap: 'Part 2 인트로',
    theme: 'ink',
    dots: true,
    title: 'Part 2 · 손실·역전파 & PyTorch MNIST (Ch.03~04)',
    notes: 'Part 2에서는 모델이 오차를 줄이며 스스로 학습하는 역전파 원리를 NumPy로 검증한 뒤, PyTorch의 DataLoader·YAML 학습 엔진·체크포인트·AMP로 확장합니다.',
    build(el, A) {
      partDividerSlide(el, A, {
        kicker: 'PART 2 · CH.03 ~ CH.04',
        heading: '손실·역전파 &amp; <span class="hl">PyTorch MNIST</span>',
        badge: '2 Chapters · 8 Slides',
        badgeBg: 'rgba(245,165,36,.22)',
        badgeFg: '#FDE68A',
        diagramTitle: 'Part 2 학습 루프 진화 흐름',
        steps: [
          { badge: '01', title: '손실함수 측정', sub: 'Ch.03 MSE · CE Loss', tone: 'slate' },
          { badge: '02', title: '수치 미분 검증', sub: '중앙차분 vs 수동 역전파', tone: 'blue' },
          { badge: '03', title: 'Autograd · 소실 진단', sub: '20층 기울기 norm 로깅', tone: 'amber' },
          { badge: '04', title: 'Ch.04 Tensor · Loader', sub: '배치 스트리밍 공급', tone: 'teal' },
          { badge: '05', title: 'YAML 학습 엔진', sub: 'best/last 체크포인트', tone: 'violet' },
          { badge: '06', title: 'AMP · LR 스케줄러', sub: '고속 · 안정 수렴 확장', tone: 'green' },
        ],
        tableTitle: 'Part 2 포함 챕터',
        rows: [
          ['Ch.03', '손실·경사하강법·역전파', 'MSE/CE, 수치미분, 수동 역전파, 옵티마이저 비교', 'chapters/ch03_loss_backprop'],
          ['Ch.04', 'PyTorch 기초와 MNIST', 'Tensor/DataLoader, YAML 엔진, 체크포인트, AMP', 'chapters/ch04_pytorch_mnist'],
        ],
        highlights: [
          ['핵심 디버깅 스킬', '수동 역전파 기울기를 수치 미분 및 PyTorch Autograd와 1e-5 이내로 대조'],
          ['실무 재현성 습관', '하드코딩을 버리고 YAML 설정 + 체크포인트 중단/재개 구조 채택'],
        ],
        callout: '역전파 수식을 외우는 대신, "내 기울기 계산이 맞는지" 자동으로 검증할 수 있을까?',
        abbr: [['CE', 'Cross-Entropy'], ['AMP', 'Automatic Mixed Precision'], ['LR', 'Learning Rate']],
      });
    },
  });

  // =========================================================================
  // Ch.03: 손실함수·경사하강법·역전파 (4 Slides)
  // =========================================================================
  DECK.slide({
    id: 'ch03-concept',
    part: 'p2',
    chap: 'Ch.03 개념 & 도식 (1/4)',
    theme: 'white',
    title: 'Ch.03 · 순전파로 오차를 재고, 역전파(연쇄법칙)로 가중치를 고친다',
    notes: '연쇄법칙(Chain Rule)을 로컬 미분의 곱셈 흐름으로 단순화하고, 수치 미분으로 역전파 구현 버그를 잡는 방법을 설명합니다.',
    build(el, A) {
      const T = title(el, 'PART 2 · CH.03 LOSS & BACKPROPAGATION', '순전파로 오차를 재고, <span class="hb">역전파로 책임을 나눈다</span>', { y: 48 });
      A(T.t, 'up', 0, { dur: 0.4 });

      const diag = diagramCard(el, {
        x: 100, y: 205, w: 1720, h: 260, pad: 20,
        title: '학습 1스텝의 순전파(위) ↔ 역전파 검증(아래) 흐름',
        svg: UI.chainSvg([
          { badge: '1. FORWARD', title: '입력 X → 층1 → 층2', sub: '예측값 ŷ 계산', tone: 'blue' },
          { badge: '2. LOSS', title: '오차 L = CE(ŷ, y)', sub: '틀린 정도를 숫자 1개로', tone: 'amber' },
          { badge: '3. BACKWARD', title: '연쇄법칙 기울기 dW', sub: '뒤→앞으로 책임 전파', tone: 'violet' },
          { badge: '4. CHECK', title: '수치 미분 · Autograd', sub: '오차 < 1e-5 검증', tone: 'teal' },
          { badge: '5. UPDATE', title: 'W ← W - η·dW', sub: 'SGD / AdamW 갱신', tone: 'green' },
        ], { boxH: 112, gap: 50 }),
        boxH: 180,
      });
      A(diag, 'up', 0.08, { dur: 0.4 });

      const left = card(el, { x: 100, y: 486, w: 840, h: 400, pad: 26 });
      left.innerHTML = `<div class="h4" style="margin-bottom:14px">MSE vs Cross-Entropy 언제 쓸까?</div>
        <div class="table-wrapper" tabindex="0" role="region" aria-label="MSE와 Cross-Entropy 비교표">
          <table class="tbl tbl-sm">
            <thead><tr><th scope="col">손실함수</th><th scope="col">문제 유형</th><th scope="col">특징</th></tr></thead>
            <tbody>
              <tr><th scope="row">MSE</th><td>회귀 (연속값 예측)</td><td>큰 오차에 제곱 페널티 부여</td></tr>
              <tr><th scope="row">BCE</th><td>이진 분류 (0 / 1)</td><td>확률이 틀릴수록 로그 페널티 급증</td></tr>
              <tr><th scope="row">Cross-Entropy</th><td>다중 클래스 분류</td><td>정답 클래스 확률에만 강한 기울기</td></tr>
            </tbody>
          </table>
        </div>`;
      A(left, 'up', 0.16, { dur: 0.42 });

      const right = card(el, { x: 966, y: 486, w: 854, h: 400, pad: 26 });
      right.innerHTML = `<div class="h4" style="margin-bottom:14px">역전파에서 자주 생기는 2대 문제</div>
        <div class="mini-card-grid" style="grid-template-columns:1fr;gap:14px">
          <div class="mini-card"><strong>1. 기울기 소실 (Vanishing Gradient)</strong><span>Sigmoid처럼 미분 최댓값이 0.25인 함수를 20층 곱하면 앞쪽 층 기울기가 0에 수렴합니다.</span></div>
          <div class="mini-card"><strong>2. 수동 미분 부호·shape 버그</strong><span>연쇄법칙 하나만 빼먹어도 손실이 안 줄거나 발산합니다. <code>autograd_verifier.py</code>로 반드시 대조합니다.</span></div>
          <div class="mini-card"><strong>3. 학습률(η) 과소/과대</strong><span>너무 작으면 제자리걸음, 너무 크면 손실이 폭발합니다. Optimizer 선택으로 완화합니다.</span></div>
        </div>`;
      A(right, 'up', 0.22, { dur: 0.42 });

      abbr(el, [['MSE', 'Mean Squared Error'], ['BCE', 'Binary Cross-Entropy'], ['SGD', 'Stochastic Gradient Descent']]);
    },
  });

  DECK.slide({
    id: 'ch03-table',
    part: 'p2',
    chap: 'Ch.03 비교표 (2/4)',
    theme: 'paper',
    title: 'Ch.03 · 옵티마이저 3종 비교 (SGD · Momentum · Adam/AdamW)',
    notes: 'L3_advanced/optimizer_trajectory_compare.py가 비교하는 SGD, Momentum, Adam/AdamW의 갱신 전략 차이를 표로 정리합니다.',
    build(el, A) {
      const T = title(el, 'PART 2 · CH.03 OPTIMIZERS & GRADIENT FLOW', '기울기로 길을 찾는 <span class="hl">옵티마이저 3종 완벽 비교</span>', { y: 46 });
      A(T.t, 'up', 0, { dur: 0.4 });

      const c = card(el, { x: 100, y: 196, w: 1720, h: 430, pad: 24 });
      c.innerHTML = `<div class="h4" style="margin-bottom:12px">핵심 옵티마이저 특성 &amp; 추천 상황</div>
        <div class="table-wrapper" tabindex="0" role="region" aria-label="옵티마이저 3종 비교표">
          <table class="tbl">
            <thead>
              <tr><th scope="col" style="width:200px">옵티마이저</th><th scope="col">이동 직관</th><th scope="col" style="width:260px">장점</th><th scope="col" style="width:260px">주의점</th><th scope="col" style="width:240px">추천 상황</th></tr>
            </thead>
            <tbody>
              <tr><th scope="row">SGD</th><td>현재 경사만 보고 한 걸음</td><td>단순 · 메모리 최소 · 일반화 우수</td><td>좁은 골짜기에서 지그재그 진동</td><td>학습률 튜닝 가능한 CNN</td></tr>
              <tr><th scope="row">SGD + Momentum</th><td>이전 이동 관성(속도) 누적</td><td>진동 억제 · 평지 구간 가속</td><td>관성이 크면 최소점 지나침</td><td>대규모 비전 모델 표준</td></tr>
              <tr><th scope="row">Adam / AdamW</th><td>기울기 평균+제곱평균 적응형 보폭</td><td>초기 수렴 빠름 · 튜닝 덜 민감</td><td>메모리 2배 · weight decay 분리</td><td>입문·프로토타입 기본값</td></tr>
            </tbody>
          </table>
        </div>`;
      A(c, 'up', 0.1, { dur: 0.4 });

      const bot = diagramCard(el, {
        x: 100, y: 646, w: 1720, h: 244, pad: 18,
        title: '수치 미분 vs Autograd 자동 검증 흐름',
        svg: UI.chainSvg([
          { badge: '기준값', title: '수치 미분 (f(x+h)-f(x-h))/2h', sub: '느리지만 구현 단순·정확', tone: 'slate' },
          { badge: '비교 대상', title: '수동 역전파 / Autograd', sub: '빠름 · 실전 학습용', tone: 'blue' },
          { badge: '오차 측정', title: '상대 오차 계산', sub: 'autograd_verifier.py', tone: 'amber' },
          { badge: '판정', title: '오차 < 1e-5 PASS', sub: '안심하고 학습 루프 진입', tone: 'green' },
        ], { boxH: 102, gap: 52 }),
        boxH: 164,
      });
      A(bot, 'up', 0.18, { dur: 0.42 });

      abbr(el, [['AdamW', 'Adam with Decoupled Weight Decay'], ['norm', '기울기 벡터 크기(L2 Norm)']]);
    },
  });

  DECK.slide({
    id: 'ch03-viz',
    part: 'p2',
    chap: 'Ch.03 시각화 대시보드 (3/4)',
    theme: 'white',
    title: 'Ch.03 · 손실함수 & 역전파 시각화 대시보드',
    notes: 'Ch.03 다크 테마 대시보드에서 역전파 검증 흐름과 기울기 소실 진단 지표를 확인합니다.',
    build(el, A) {
      vizLayout(el, A, {
        kicker: 'PART 2 · CH.03 DASHBOARD',
        heading: '손실·역전파 <span class="hb">시각화 대시보드</span>',
        href: 'viz/ch03_loss_backprop.html',
        iframeTitle: 'Ch.03 손실함수와 역전파 시각화 대시보드',
        leftTitle: 'Ch.03에서 꼭 가져갈 3가지',
        bullets: [
          '<b>1. 수치 미분은 정답지:</b> 느리지만 실수가 적어 역전파 코드 테스트용으로 최고입니다.',
          '<b>2. 기울기 소실 진단:</b> <code>gradient_vanishing_logger.py</code>로 20층 norm 변화를 수치로 확인합니다.',
          '<b>3. 옵티마이저 궤적:</b> <code>optimizer_trajectory_compare.py</code>로 SGD/Momentum/Adam 수렴 차이를 봅니다.',
        ],
        note: '실전에서는 PyTorch Autograd를 쓰되, 원리를 알아야 기울기 폭발/소실 로그를 읽을 수 있습니다.',
        links: [
          ['doc', 'Ch.03 교안', 'docs/ch03_loss_backprop.md'],
          ['l3', 'optimizer 비교', 'chapters/ch03_loss_backprop/L3_advanced/optimizer_trajectory_compare.py'],
        ],
        abbr: [['CE', 'Cross-Entropy'], ['SGD', 'Stochastic Gradient Descent']],
      });
    },
  });

  DECK.slide({
    id: 'ch03-code',
    part: 'p2',
    chap: 'Ch.03 GitHub 코드 허브 (4/4)',
    theme: 'paper',
    title: 'Ch.03 · GitHub 코드 & 노트북 바로가기 (6개 핵심 파일)',
    notes: 'Ch.03의 L1_intro 3쌍, L2_practice 2개, L3_advanced 1개 파일 링크를 제공합니다.',
    build(el, A) {
      codeNavSlide(el, A, {
        kicker: 'PART 2 · CH.03 CODE & NOTEBOOKS',
        heading: 'Ch.03 <span class="hl">GitHub 코드 &amp; 노트북</span> 바로가기',
        docPath: 'docs/ch03_loss_backprop.md',
        readmePath: 'chapters/ch03_loss_backprop/README.md',
        vizHref: 'viz/ch03_loss_backprop.html',
        flowSteps: [
          { badge: 'L1-01', title: 'MSE · CE 손실', sub: '오차 측정 비교', tone: 'blue' },
          { badge: 'L1-02~03', title: '수치미분 · 역전파', sub: '2층 수동 구현', tone: 'amber' },
          { badge: 'L2', title: 'Autograd · 로거', sub: '20층 기울기 점검', tone: 'teal' },
          { badge: 'L3', title: '옵티마이저 비교', sub: '궤적 수렴 분석', tone: 'violet' },
        ],
        files: [
          { level: 'L1_intro', title: '01_mse_cross_entropy', desc: 'MSE와 Cross-Entropy 오차 곡선 및 기울기 비교', output: '손실값 비교 로그', links: [['ipynb', '.ipynb', 'chapters/ch03_loss_backprop/L1_intro/01_mse_cross_entropy.ipynb'], ['py', '.py', 'chapters/ch03_loss_backprop/L1_intro/01_mse_cross_entropy.py']] },
          { level: 'L1_intro', title: '02_numerical_gradient', desc: '중앙 차분 기반 수치 미분 구현 및 step 크기 실험', output: '수치 기울기 벡터', links: [['ipynb', '.ipynb', 'chapters/ch03_loss_backprop/L1_intro/02_numerical_gradient.ipynb'], ['py', '.py', 'chapters/ch03_loss_backprop/L1_intro/02_numerical_gradient.py']] },
          { level: 'L1_intro', title: '03_manual_backprop_2layer', desc: '2층 MLP 수동 역전파 및 XOR/정형 데이터 학습', output: 'epoch별 loss 감소', links: [['ipynb', '.ipynb', 'chapters/ch03_loss_backprop/L1_intro/03_manual_backprop_2layer.ipynb'], ['py', '.py', 'chapters/ch03_loss_backprop/L1_intro/03_manual_backprop_2layer.py']] },
          { level: 'L2_practice', title: 'autograd_verifier.py', desc: '수동 역전파 vs PyTorch Autograd 오차 자동 검증', output: 'PASS/FAIL 오차', links: [['l2', 'verifier.py', 'chapters/ch03_loss_backprop/L2_practice/autograd_verifier.py']] },
          { level: 'L2_practice', title: 'gradient_vanishing_logger.py', desc: '20층 네트워크 활성화별 기울기 norm 변화 추적', output: '층별 norm 리포트', links: [['l2', 'logger.py', 'chapters/ch03_loss_backprop/L2_practice/gradient_vanishing_logger.py']] },
          { level: 'L3_advanced', title: 'optimizer_trajectory_compare.py', desc: 'SGD·Momentum·Adam 최적화 경로 및 손실 비교', output: '궤적 요약 결과', links: [['l3', 'compare.py', 'chapters/ch03_loss_backprop/L3_advanced/optimizer_trajectory_compare.py']] },
        ],
        abbr: [['L2/L3', '실무 검증 모듈 / 확장 실험']],
      });
    },
  });

  // =========================================================================
  // Ch.04: PyTorch 기초와 MNIST MLP (4 Slides)
  // =========================================================================
  DECK.slide({
    id: 'ch04-concept',
    part: 'p2',
    chap: 'Ch.04 개념 & 도식 (1/4)',
    theme: 'white',
    title: 'Ch.04 · PyTorch 5단계 학습 루프 & YAML 재현성 엔진',
    notes: 'Tensor, Dataset/DataLoader, nn.Module, YAML 설정, 체크포인트 저장·재개, AMP와 스케줄러까지 실무형 PyTorch 학습 구조를 보여줍니다.',
    build(el, A) {
      const T = title(el, 'PART 2 · CH.04 PYTORCH & MNIST MLP', '재현 가능한 <span class="hb">PyTorch 학습 엔진</span> 5단계 구조', { y: 48 });
      A(T.t, 'up', 0, { dur: 0.4 });

      const diag = diagramCard(el, {
        x: 100, y: 205, w: 1720, h: 256, pad: 20,
        title: 'YAML 설정 → DataLoader → 학습 루프 → 체크포인트 저장/재개',
        svg: UI.chainSvg([
          { badge: 'CONFIG', title: 'default_mnist_mlp.yaml', sub: 'lr · batch · epochs 분리', tone: 'slate' },
          { badge: 'DATA', title: 'Dataset & DataLoader', sub: '셔플 · 미니배치 공급', tone: 'blue' },
          { badge: 'MODEL', title: 'nn.Module + Device', sub: 'CPU / CUDA / MPS 자동', tone: 'amber' },
          { badge: 'TRAIN', title: 'zero → fwd → bwd → step', sub: 'AMP · LR 스케줄러 결합', tone: 'violet' },
          { badge: 'SAVE', title: 'best.pt / last.pt', sub: '중단 지점부터 안전 재개', tone: 'green' },
        ], { boxH: 110, gap: 48 }),
        boxH: 176,
      });
      A(diag, 'up', 0.08, { dur: 0.4 });

      const left = card(el, { x: 100, y: 482, w: 840, h: 404, pad: 26 });
      left.innerHTML = `<div class="h4" style="margin-bottom:14px">초급자가 가장 자주 놓치는 4줄 규칙</div>
        <div class="mini-card-grid" style="grid-template-columns:1fr;gap:14px">
          <div class="mini-card"><strong>1. <code>optimizer.zero_grad()</code></strong><span>PyTorch는 기울기를 누적하므로 매 스텝 시작 시 초기화해야 합니다.</span></div>
          <div class="mini-card"><strong>2. <code>model.train()</code> vs <code>model.eval()</code></strong><span>평가 시 Dropout·BatchNorm 동작을 고정합니다.</span></div>
          <div class="mini-card"><strong>3. <code>with torch.no_grad():</code></strong><span>검증·추론 구간에서는 연산 그래프를 꺼 메모리를 절약합니다.</span></div>
          <div class="mini-card"><strong>4. NumPy ↔ Tensor 디바이스</strong><span>CPU/GPU가 다르면 에러가 납니다. 입력과 모델을 같은 device로 옮깁니다.</span></div>
        </div>`;
      A(left, 'up', 0.16, { dur: 0.42 });

      const right = card(el, { x: 966, y: 482, w: 854, h: 404, pad: 26 });
      right.innerHTML = `<div class="h4" style="margin-bottom:14px">YAML 설정 파일이 주는 실무 장점</div>
        <div class="table-wrapper" tabindex="0" role="region" aria-label="하드코딩 대비 YAML 설정 비교표">
          <table class="tbl tbl-sm">
            <thead><tr><th scope="col">항목</th><th scope="col">코드 하드코딩</th><th scope="col">YAML + 체크포인트</th></tr></thead>
            <tbody>
              <tr><th scope="row">실험 재현</th><td>수정 후 이전 값 분실</td><td>설정 파일 스냅샷 보존</td></tr>
              <tr><th scope="row">중단 복구</th><td>처음부터 다시 학습</td><td><code>last.pt</code>로 즉시 재개</td></tr>
              <tr><th scope="row">최고 모델</th><td>마지막 에폭 덮어쓰기</td><td><code>best.pt</code> 별도 보관</td></tr>
              <tr><th scope="row">속도 확장</th><td>FP32 고정 실행</td><td>AMP(혼합 정밀도) 토글</td></tr>
            </tbody>
          </table>
        </div>`;
      A(right, 'up', 0.22, { dur: 0.42 });

      abbr(el, [['CUDA', 'NVIDIA GPU 연산 플랫폼'], ['MPS', 'Apple Silicon GPU 백엔드'], ['FP32', '32-bit Floating Point']]);
    },
  });

  DECK.slide({
    id: 'ch04-table',
    part: 'p2',
    chap: 'Ch.04 비교표 (2/4)',
    theme: 'paper',
    title: 'Ch.04 · PyTorch 핵심 컴포넌트 & AMP/스케줄러 비교표',
    notes: 'L1 기본기부터 L2 YAML/체크포인트, L3 AMP·LR 스케줄러까지 각 컴포넌트의 역할을 한눈에 정리합니다.',
    build(el, A) {
      const T = title(el, 'PART 2 · CH.04 COMPONENTS & AMP', 'PyTorch <span class="hl">학습 엔진 컴포넌트</span> 역할 비교표', { y: 46 });
      A(T.t, 'up', 0, { dur: 0.4 });

      const c = card(el, { x: 100, y: 196, w: 1720, h: 690, pad: 24 });
      c.innerHTML = `<div class="table-wrapper" tabindex="0" role="region" aria-label="PyTorch 학습 컴포넌트 비교표">
        <table class="tbl tbl-sm">
          <thead>
            <tr><th scope="col" style="width:240px">컴포넌트</th><th scope="col" style="width:140px">레벨</th><th scope="col">핵심 역할</th><th scope="col" style="width:300px">체크포인트</th></tr>
          </thead>
          <tbody>
            <tr><th scope="row">torch.Tensor</th><td>L1_intro</td><td>NumPy 호환 + GPU 가속 + Autograd 추적</td><td><code>dtype</code>, <code>device</code>, <code>shape</code></td></tr>
            <tr><th scope="row">Dataset / DataLoader</th><td>L1_intro</td><td><code>__len__</code>/<code>__getitem__</code> 정의 및 미니배치 셔플</td><td>배치 shape <code>(B, 1, 28, 28)</code></td></tr>
            <tr><th scope="row">YAML Trainer</th><td>L2_practice</td><td><code>default_mnist_mlp.yaml</code>로 하이퍼파라미터 주입</td><td><code>--epochs 2 --dry-run</code> 스모크</td></tr>
            <tr><th scope="row">CheckpointManager</th><td>L2_practice</td><td>모델·옵티마이저·에폭·최고 지표 통합 저장/로드</td><td><code>best.pt</code> / <code>last.pt</code> 분리</td></tr>
            <tr><th scope="row">AMP (autocast)</th><td>L3_advanced</td><td>FP16/BF16 혼합 정밀도로 속도 향상·VRAM 절약</td><td>CPU에서는 안전한 no-op 폴백</td></tr>
            <tr><th scope="row">LR Scheduler</th><td>L3_advanced</td><td>Cosine/Step 방식으로 후반 학습률 점진 감소</td><td>에폭별 <code>lr</code> 로그 추적</td></tr>
          </tbody>
        </table>
      </div>
      <div class="key-callout" style="position:relative;left:auto;right:auto;top:auto;margin-top:20px">
        <span class="kc-badge">실무 팁</span>
        <span><code>model.state_dict()</code>만 저장하지 말고 <b>optimizer 상태와 epoch 번호</b>까지 저장해야 중단 지점부터 똑같이 이어서 학습됩니다.</span>
      </div>`;
      A(c, 'up', 0.1, { dur: 0.42 });

      abbr(el, [['VRAM', 'GPU Video RAM'], ['BF16', 'Brain Floating Point 16'], ['LR', 'Learning Rate']]);
    },
  });

  DECK.slide({
    id: 'ch04-viz',
    part: 'p2',
    chap: 'Ch.04 시각화 대시보드 (3/4)',
    theme: 'white',
    title: 'Ch.04 · PyTorch 기초 & MNIST MLP 시각화 대시보드',
    notes: 'Ch.04 다크 테마 대시보드에서 YAML 학습 엔진 흐름과 체크포인트 전략을 확인합니다.',
    build(el, A) {
      vizLayout(el, A, {
        kicker: 'PART 2 · CH.04 DASHBOARD',
        heading: 'PyTorch MNIST MLP <span class="hb">시각화 대시보드</span>',
        href: 'viz/ch04_pytorch_mnist.html',
        iframeTitle: 'Ch.04 PyTorch 기초와 MNIST MLP 시각화 대시보드',
        leftTitle: 'Ch.04에서 꼭 가져갈 3가지',
        bullets: [
          '<b>1. 학습 루프 4종 세트:</b> <code>zero_grad()</code> → <code>forward</code> → <code>backward()</code> → <code>step()</code>.',
          '<b>2. 재현성 분리:</b> <code>default_mnist_mlp.yaml</code>에 설정을 모아 실험을 체계화합니다.',
          '<b>3. 안전한 저장·확장:</b> <code>checkpoint_manager.py</code>와 AMP·LR 스케줄러로 확장합니다.',
        ],
        note: '외부 MNIST 다운로드가 막힌 환경에서도 --dry-run 시 shared 합성 숫자로 즉시 검증됩니다.',
        links: [
          ['doc', 'Ch.04 교안', 'docs/ch04_pytorch_mnist.md'],
          ['l2', 'yaml_trainer', 'chapters/ch04_pytorch_mnist/L2_practice/yaml_trainer.py'],
        ],
        abbr: [['YAML', '설정 파일 포맷'], ['AMP', 'Automatic Mixed Precision']],
      });
    },
  });

  DECK.slide({
    id: 'ch04-code',
    part: 'p2',
    chap: 'Ch.04 GitHub 코드 허브 (4/4)',
    theme: 'paper',
    title: 'Ch.04 · GitHub 코드 & 노트북 바로가기 (7개 핵심 파일)',
    notes: 'Ch.04의 L1_intro 3쌍, L2_practice 3개(YAML 포함), L3_advanced 1개 파일 링크를 제공합니다.',
    build(el, A) {
      codeNavSlide(el, A, {
        kicker: 'PART 2 · CH.04 CODE & NOTEBOOKS',
        heading: 'Ch.04 <span class="hl">GitHub 코드 &amp; 노트북</span> 바로가기',
        docPath: 'docs/ch04_pytorch_mnist.md',
        readmePath: 'chapters/ch04_pytorch_mnist/README.md',
        vizHref: 'viz/ch04_pytorch_mnist.html',
        flowSteps: [
          { badge: 'L1-01~02', title: 'Tensor · Loader', sub: '배치 데이터 공급', tone: 'blue' },
          { badge: 'L1-03', title: 'MNIST MLP', sub: '기본 학습 루프', tone: 'amber' },
          { badge: 'L2', title: 'YAML · 체크포인트', sub: '재현 가능한 엔진', tone: 'green' },
          { badge: 'L3', title: 'AMP · 스케줄러', sub: '고속 수렴 확장', tone: 'violet' },
        ],
        files: [
          { level: 'L1_intro', title: '01_tensor_basics', desc: 'Tensor 생성, shape/dtype 변환, device 이동, NumPy 연동', output: '텐서 연산 로그', links: [['ipynb', '.ipynb', 'chapters/ch04_pytorch_mnist/L1_intro/01_tensor_basics.ipynb'], ['py', '.py', 'chapters/ch04_pytorch_mnist/L1_intro/01_tensor_basics.py']] },
          { level: 'L1_intro', title: '02_dataset_dataloader', desc: 'Custom Dataset 및 DataLoader 미니배치 파이프라인', output: '배치 shape 검증', links: [['ipynb', '.ipynb', 'chapters/ch04_pytorch_mnist/L1_intro/02_dataset_dataloader.ipynb'], ['py', '.py', 'chapters/ch04_pytorch_mnist/L1_intro/02_dataset_dataloader.py']] },
          { level: 'L1_intro', title: '03_mnist_mlp_train', desc: 'PyTorch nn.Module 기반 MNIST MLP 기초 학습', output: 'epoch별 acc/loss', links: [['ipynb', '.ipynb', 'chapters/ch04_pytorch_mnist/L1_intro/03_mnist_mlp_train.ipynb'], ['py', '.py', 'chapters/ch04_pytorch_mnist/L1_intro/03_mnist_mlp_train.py']] },
          { level: 'L2_practice', title: 'yaml_trainer.py', desc: 'YAML 설정을 주입받는 재현 가능 학습 엔진', output: 'best/last 체크포인트', links: [['l2', 'trainer.py', 'chapters/ch04_pytorch_mnist/L2_practice/yaml_trainer.py']] },
          { level: 'L2_practice', title: 'default_mnist_mlp.yaml', desc: '학습률·배치크기·은닉층 크기를 분리한 설정 파일', output: '설정 명세 YAML', links: [['doc', 'config.yaml', 'chapters/ch04_pytorch_mnist/L2_practice/default_mnist_mlp.yaml']] },
          { level: 'L2_practice', title: 'checkpoint_manager.py', desc: 'best.pt/last.pt 저장 및 중단 지점 재개 관리자', output: '체크포인트 파일', links: [['l2', 'manager.py', 'chapters/ch04_pytorch_mnist/L2_practice/checkpoint_manager.py']] },
          { level: 'L3_advanced', title: 'amp_lr_scheduler_trainer.py', desc: 'AMP 혼합 정밀도와 Cosine/Step LR 스케줄러 적용', output: '스케줄 로그', links: [['l3', 'amp_trainer.py', 'chapters/ch04_pytorch_mnist/L3_advanced/amp_lr_scheduler_trainer.py']] },
        ],
        abbr: [['pt', 'PyTorch 체크포인트 확장자'], ['LR', 'Learning Rate']],
      });
    },
  });
})();
