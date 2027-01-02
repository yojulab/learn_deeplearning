(function () {
  const { title, card, abbr, diagramCard, partDividerSlide, vizLayout, codeNavSlide } = UI;

  // Part 1 Divider
  DECK.slide({
    id: 'p1-intro',
    part: 'p1',
    chap: 'Part 1 인트로',
    theme: 'ink',
    dots: true,
    title: 'Part 1 · 퍼셉트론·MLP & 활성화 함수 (Ch.01~02)',
    notes: 'Part 1에서는 단층 퍼셉트론이 직선 하나로 분류하는 원리와 XOR 한계, 그리고 활성화 함수를 끼워 비선형 결정 경계와 확률 출력을 만드는 과정을 배웁니다.',
    build(el, A) {
      partDividerSlide(el, A, {
        kicker: 'PART 1 · CH.01 ~ CH.02',
        heading: '퍼셉트론·MLP &amp; <span class="hl">활성화 함수</span>',
        badge: '2 Chapters · 8 Slides',
        badgeBg: 'rgba(47,107,255,.22)',
        badgeFg: '#9DBBFF',
        diagramTitle: 'Part 1 순전파 핵심 흐름',
        steps: [
          { badge: '01', title: '입력 벡터 X', sub: '(B, D_in) 배치 입력', tone: 'slate' },
          { badge: '02', title: '가중합 z = XW + b', sub: 'Ch.01 단층 퍼셉트론', tone: 'blue' },
          { badge: '03', title: 'XOR 한계 극복', sub: '은닉층 추가 (MLP)', tone: 'teal' },
          { badge: '04', title: 'Ch.02 비선형 활성', sub: 'Sigmoid · Tanh · ReLU', tone: 'amber' },
          { badge: '05', title: '다중 출력 Logits', sub: '클래스별 점수 벡터', tone: 'violet' },
          { badge: '06', title: '안정적 Softmax', sub: '합=1 확률 분포 출력', tone: 'green' },
        ],
        tableTitle: 'Part 1 포함 챕터',
        rows: [
          ['Ch.01', '퍼셉트론과 MLP', '단층 한계(XOR), 행렬 순전파, Shape 검증 모듈', 'chapters/ch01_perceptron_mlp'],
          ['Ch.02', '활성화 함수와 순전파', 'Sigmoid/Tanh/ReLU 비교, Softmax 수치 안정화', 'chapters/ch02_activation_forward'],
        ],
        highlights: [
          ['초급자 단골 실수', '행렬 곱 (B, D_in) × (D_in, D_out) 차원 불일치(Shape mismatch)'],
          ['현업 핵심 기술', 'Softmax에 최댓값을 빼는 Log-Sum-Exp 트릭으로 NaN 방지'],
        ],
        callout: '왜 층을 아무리 쌓아도 활성화 함수가 없으면 직선 하나와 같을까?',
        abbr: [['MLP', 'Multi-Layer Perceptron'], ['XOR', 'Exclusive OR (배타적 논리합)'], ['NaN', 'Not a Number']],
      });
    },
  });

  // =========================================================================
  // Ch.01: 퍼셉트론과 MLP (4 Slides)
  // =========================================================================
  DECK.slide({
    id: 'ch01-concept',
    part: 'p1',
    chap: 'Ch.01 개념 & 도식 (1/4)',
    theme: 'white',
    title: 'Ch.01 · 단층 퍼셉트론에서 다층 퍼셉트론(MLP)으로',
    notes: '입력에 가중치를 곱하고 편향을 더한 뒤 계단/활성화 함수를 통과시키는 구조를 그림으로 설명하고, XOR이 직선 하나로 분리되지 않는 이유를 짚어줍니다.',
    build(el, A) {
      const T = title(el, 'PART 1 · CH.01 PERCEPTRON & MLP', '직선 하나(퍼셉트론)에서 <span class="hb">은닉층 신경망(MLP)</span>으로', { y: 48 });
      A(T.t, 'up', 0, { dur: 0.4 });

      const svgCard = card(el, { x: 100, y: 205, w: 940, h: 615, pad: 24 });
      svgCard.innerHTML = `<div class="h4" style="margin-bottom:10px">단층 퍼셉트론 vs 2층 MLP 순전파 구조</div>
        <div class="svg-diagram-wrap" style="height:520px">
          <svg viewBox="0 0 860 440" role="img" aria-label="단층 퍼셉트론 가중합 구조와 2층 MLP 순전파 비교 도식">
            <!-- Left: Single Perceptron -->
            <rect x="20" y="20" width="385" height="400" rx="18" fill="#F8FAFC" stroke="#CBD5E1" stroke-width="2"/>
            <text x="212" y="54" text-anchor="middle" font-size="19.5" font-weight="800" fill="#0F1B3D">단층 퍼셉트론 (선형 경계 1개)</text>
            <circle cx="84" cy="145" r="28" fill="#DBEAFE" stroke="#2563EB" stroke-width="2.2"/>
            <text x="84" y="145" dy="0.35em" text-anchor="middle" font-size="16" font-weight="800" fill="#1E3A8A">x₁</text>
            <circle cx="84" cy="245" r="28" fill="#DBEAFE" stroke="#2563EB" stroke-width="2.2"/>
            <text x="84" y="245" dy="0.35em" text-anchor="middle" font-size="16" font-weight="800" fill="#1E3A8A">x₂</text>
            <circle cx="84" cy="325" r="22" fill="#FEF3C7" stroke="#D97706" stroke-width="2"/>
            <text x="84" y="325" dy="0.35em" text-anchor="middle" font-size="14" font-weight="800" fill="#92400E">b</text>
            <line x1="112" y1="145" x2="205" y2="215" stroke="#475569" stroke-width="2.4"/>
            <text x="150" y="166" font-size="14" font-weight="700" fill="#334155">w₁</text>
            <line x1="112" y1="245" x2="205" y2="225" stroke="#475569" stroke-width="2.4"/>
            <text x="150" y="254" font-size="14" font-weight="700" fill="#334155">w₂</text>
            <line x1="106" y1="325" x2="208" y2="245" stroke="#D97706" stroke-width="2" stroke-dasharray="5,4"/>
            <circle cx="235" cy="225" r="34" fill="#ECFDF5" stroke="#0B8A5F" stroke-width="2.5"/>
            <text x="235" y="218" dy="0.35em" text-anchor="middle" font-size="15" font-weight="800" fill="#064E3B">Σ + b</text>
            <text x="235" y="238" dy="0.35em" text-anchor="middle" font-size="13" font-weight="700" fill="#047857">z</text>
            <line x1="269" y1="225" x2="310" y2="225" stroke="#0B8A5F" stroke-width="2.5"/>
            <rect x="312" y="195" width="70" height="60" rx="12" fill="#EDE9FE" stroke="#7C5CFF" stroke-width="2.2"/>
            <text x="347" y="225" dy="0.35em" text-anchor="middle" font-size="15" font-weight="800" fill="#4C1D95">f(z)</text>
            <rect x="44" y="362" width="336" height="40" rx="10" fill="#FEF2F2" stroke="#FCA5A5" stroke-width="1.5"/>
            <text x="212" y="382" dy="0.35em" text-anchor="middle" font-size="14" font-weight="700" fill="#B91C1C">AND / OR 가능 · XOR 분리 불가!</text>

            <!-- Right: 2-Layer MLP -->
            <rect x="435" y="20" width="405" height="400" rx="18" fill="#F8FAFC" stroke="#CBD5E1" stroke-width="2"/>
            <text x="637" y="54" text-anchor="middle" font-size="19.5" font-weight="800" fill="#0F1B3D">2층 MLP (은닉층으로 XOR 해결)</text>
            <g stroke="#94A3B8" stroke-width="1.8">
              <line x1="518" y1="160" x2="612" y2="125"/><line x1="518" y1="160" x2="612" y2="215"/><line x1="518" y1="160" x2="612" y2="305"/>
              <line x1="518" y1="270" x2="612" y2="125"/><line x1="518" y1="270" x2="612" y2="215"/><line x1="518" y1="270" x2="612" y2="305"/>
              <line x1="664" y1="125" x2="758" y2="215"/><line x1="664" y1="215" x2="758" y2="215"/><line x1="664" y1="305" x2="758" y2="215"/>
            </g>
            <circle cx="492" cy="160" r="24" fill="#DBEAFE" stroke="#2563EB" stroke-width="2.2"/>
            <text x="492" y="160" dy="0.35em" text-anchor="middle" font-size="14" font-weight="800" fill="#1E3A8A">x₁</text>
            <circle cx="492" cy="270" r="24" fill="#DBEAFE" stroke="#2563EB" stroke-width="2.2"/>
            <text x="492" y="270" dy="0.35em" text-anchor="middle" font-size="14" font-weight="800" fill="#1E3A8A">x₂</text>
            <circle cx="638" cy="125" r="24" fill="#FEF3C7" stroke="#D97706" stroke-width="2.2"/>
            <text x="638" y="125" dy="0.35em" text-anchor="middle" font-size="14" font-weight="800" fill="#92400E">h₁</text>
            <circle cx="638" cy="215" r="24" fill="#FEF3C7" stroke="#D97706" stroke-width="2.2"/>
            <text x="638" y="215" dy="0.35em" text-anchor="middle" font-size="14" font-weight="800" fill="#92400E">h₂</text>
            <circle cx="638" cy="305" r="24" fill="#FEF3C7" stroke="#D97706" stroke-width="2.2"/>
            <text x="638" y="305" dy="0.35em" text-anchor="middle" font-size="14" font-weight="800" fill="#92400E">h₃</text>
            <circle cx="784" cy="215" r="26" fill="#ECFDF5" stroke="#0B8A5F" stroke-width="2.5"/>
            <text x="784" y="215" dy="0.35em" text-anchor="middle" font-size="15" font-weight="800" fill="#064E3B">ŷ</text>
            <rect x="462" y="362" width="352" height="40" rx="10" fill="#ECFDF5" stroke="#6EE7B7" stroke-width="1.5"/>
            <text x="638" y="382" dy="0.35em" text-anchor="middle" font-size="14" font-weight="700" fill="#065F46">행렬: (B,2) @ (2,H) → (B,H) @ (H,1) → (B,1)</text>
          </svg>
        </div>`;
      A(svgCard, 'up', 0.1, { dur: 0.42 });

      const rightCard = card(el, { x: 1070, y: 205, w: 750, h: 615, pad: 26 });
      rightCard.innerHTML = `<div class="h4" style="margin-bottom:14px">초급자 핵심 개념 4가지</div>
        <div class="mini-card-grid" style="grid-template-columns:1fr;gap:14px">
          <div class="mini-card"><strong>1. 가중치(w)와 편향(b)</strong><span>가중치는 각 입력의 중요도(기울기), 편향은 임계값을 밀어주는 절편 역할입니다.</span></div>
          <div class="mini-card"><strong>2. XOR 선형 분리 한계</strong><span>(0,0)·(1,1)과 (0,1)·(1,0) 대각선 배치는 직선 1개로 절대 나눌 수 없습니다.</span></div>
          <div class="mini-card"><strong>3. 은닉층(Hidden Layer) 결합</strong><span>NAND와 OR 경계를 은닉층에서 만든 뒤 출력층에서 AND로 합치면 XOR이 풀립니다.</span></div>
          <div class="mini-card"><strong>4. 미니배치 행렬 곱</strong><span><code>(B, D_in) @ (D_in, D_out) + (D_out,)</code>로 수백 샘플을 한 번에 계산합니다.</span></div>
        </div>`;
      A(rightCard, 'up', 0.18, { dur: 0.42 });

      const call = document.createElement('div');
      call.className = 'key-callout';
      call.innerHTML = `<span class="kc-badge">기억 포인트</span><span>순전파 디버깅의 80%는 <b>행렬 안쪽 차원(D_in == D_in)이 맞는지</b> 확인하는 것에서 끝납니다.</span>`;
      el.appendChild(call);
      A(call, 'up', 0.26, { dur: 0.4 });

      abbr(el, [['MLP', 'Multi-Layer Perceptron'], ['XOR', 'Exclusive OR'], ['B', 'Batch Size (배치 크기)']]);
    },
  });

  DECK.slide({
    id: 'ch01-table',
    part: 'p1',
    chap: 'Ch.01 비교표 (2/4)',
    theme: 'paper',
    title: 'Ch.01 · 논리 게이트 & MLP 텐서 Shape 검증 비교표',
    notes: '단층 퍼셉트론과 2층 MLP의 표현력 차이, 그리고 배치 행렬 곱의 차원 변화 규칙을 표로 정리합니다.',
    build(el, A) {
      const T = title(el, 'PART 1 · CH.01 GATES & SHAPE RULES', '논리 게이트 한계와 <span class="hl">MLP 차원(Shape) 검증표</span>', { y: 46 });
      A(T.t, 'up', 0, { dur: 0.4 });

      const diag = diagramCard(el, {
        x: 100, y: 196, w: 780, h: 690, pad: 22,
        title: 'Shape 불일치 차단 검증 흐름',
        badge: 'L2 모듈',
        badgeBg: '#DCE6FF',
        badgeFg: '#1E4FD0',
        svg: UI.branchSvg({
          source: { title: '입력 텐서 X', sub: 'shape = (B, D_in)', tone: 'slate' },
          rowH: 102,
          rowGap: 24,
          curveW: 52,
          branches: [
            { edge: '1. 차원 수 확인', title: 'X.ndim == 2 검사', sub: '배치 축 누락 차단', tone: 'blue' },
            { edge: '2. 안쪽 차원', title: 'X.shape[1] == W.shape[0]', sub: '행렬 곱 가능 여부 검증', tone: 'amber' },
            { edge: '3. 편향 브로드캐스트', title: 'b.shape == (D_out,)', sub: '배치 전체에 자동 덧셈', tone: 'teal' },
            { edge: '4. 출력 확인', title: 'Y.shape == (B, D_out)', sub: '다음 층 입력으로 안전 전달', tone: 'green' },
          ],
          ariaLabel: 'MLP 차원 검증 4단계 분기 다이어그램',
        }),
        boxH: 595,
      });
      A(diag, 'up', 0.08, { dur: 0.4 });

      const tblCard = card(el, { x: 906, y: 196, w: 914, h: 690, pad: 24 });
      tblCard.innerHTML = `<div class="h4" style="margin-bottom:14px">단층 퍼셉트론 vs 2층 MLP 핵심 비교</div>
        <div class="table-wrapper" tabindex="0" role="region" aria-label="단층 퍼셉트론과 MLP 비교표">
          <table class="tbl tbl-sm">
            <thead>
              <tr><th scope="col">구분</th><th scope="col">단층 퍼셉트론</th><th scope="col">2층 MLP</th></tr>
            </thead>
            <tbody>
              <tr><th scope="row">결정 경계</th><td>직선 1개 (선형)</td><td>직선 조합 (비선형)</td></tr>
              <tr><th scope="row">AND / OR / NAND</th><td>해결 가능</td><td>해결 가능</td></tr>
              <tr><th scope="row">XOR 문제</th><td><b>해결 불가</b> (오류 고정)</td><td><b>해결 가능</b> (은닉층 결합)</td></tr>
              <tr><th scope="row">파라미터 수</th><td><code>D_in + 1</code></td><td><code>D_in·H + H + H·D_out + D_out</code></td></tr>
              <tr><th scope="row">자주 나는 버그</th><td>임계값 부호 혼동</td><td>전치(<code>.T</code>) 누락 · 1D 입력</td></tr>
              <tr><th scope="row">검증 스크립트</th><td><code>01_single_perceptron.py</code></td><td><code>shape_validator.py</code></td></tr>
            </tbody>
          </table>
        </div>
        <div class="mini-card" style="margin-top:18px">
          <strong>실무 팁 (<code>shape_validator.py</code>)</strong>
          <span>층을 추가할 때마다 <code>assert</code> 또는 명시적 <code>ValueError</code>로 예상 shape를 찍어두면 수 시간짜리 학습 에러를 1초 만에 예방합니다.</span>
        </div>`;
      A(tblCard, 'up', 0.16, { dur: 0.42 });

      abbr(el, [['NAND', 'Not AND'], ['D_in', '입력 특징 차원'], ['D_out', '출력 뉴런 수']]);
    },
  });

  DECK.slide({
    id: 'ch01-viz',
    part: 'p1',
    chap: 'Ch.01 시각화 대시보드 (3/4)',
    theme: 'white',
    title: 'Ch.01 · 퍼셉트론 & MLP 시각화 대시보드',
    notes: 'Ch.01 전용 다크 테마 대시보드에서 핵심 지표, 순전파 흐름, 비교표, GitHub 코드 링크를 한눈에 봅니다.',
    build(el, A) {
      vizLayout(el, A, {
        kicker: 'PART 1 · CH.01 DASHBOARD',
        heading: '퍼셉트론 &amp; MLP <span class="hb">시각화 대시보드</span>',
        href: 'viz/ch01_perceptron_mlp.html',
        iframeTitle: 'Ch.01 퍼셉트론과 MLP 시각화 대시보드',
        leftTitle: 'Ch.01에서 꼭 가져갈 3가지',
        bullets: [
          '<b>1. 가중합 + 임계값:</b> 입력이 많더라도 기본 계산은 <code>z = XW + b</code> 한 줄입니다.',
          '<b>2. XOR 한계와 은닉층:</b> 직선 1개로 못 나누는 데이터는 은닉층으로 공간을 한 번 접어서 풉니다.',
          '<b>3. NumPy 모듈화:</b> <code>mlp_layer_module.py</code>로 층 단위 <code>forward()</code>를 캡슐화합니다.',
        ],
        note: '대시보드 하단 버튼으로 L1 노트북(.ipynb)과 L2 모듈(.py)을 GitHub에서 바로 열어볼 수 있습니다.',
        links: [
          ['doc', 'Ch.01 교안', 'docs/ch01_perceptron_mlp.md'],
          ['l2', 'shape_validator', 'chapters/ch01_perceptron_mlp/L2_practice/shape_validator.py'],
        ],
        abbr: [['MLP', 'Multi-Layer Perceptron'], ['XOR', 'Exclusive OR']],
      });
    },
  });

  DECK.slide({
    id: 'ch01-code',
    part: 'p1',
    chap: 'Ch.01 GitHub 코드 허브 (4/4)',
    theme: 'paper',
    title: 'Ch.01 · GitHub 코드 & 노트북 바로가기 (5개 핵심 파일)',
    notes: 'L1_intro 3쌍(.ipynb/.py)과 L2_practice 2개(.py)로 이어지는 학습 순서를 정리했습니다.',
    build(el, A) {
      codeNavSlide(el, A, {
        kicker: 'PART 1 · CH.01 CODE & NOTEBOOKS',
        heading: 'Ch.01 <span class="hl">GitHub 코드 &amp; 노트북</span> 바로가기',
        docPath: 'docs/ch01_perceptron_mlp.md',
        readmePath: 'chapters/ch01_perceptron_mlp/README.md',
        vizHref: 'viz/ch01_perceptron_mlp.html',
        flowSteps: [
          { badge: 'L1-01', title: '단층 퍼셉트론', sub: 'AND · OR 구현', tone: 'blue' },
          { badge: 'L1-02', title: 'XOR 한계 체험', sub: '직선 분리 실패', tone: 'amber' },
          { badge: 'L1-03', title: 'NumPy MLP', sub: '배치 순전파 구현', tone: 'teal' },
          { badge: 'L2', title: '모듈화 · 검증', sub: 'Layer & Shape 가드', tone: 'green' },
        ],
        files: [
          { level: 'L1_intro', title: '01_single_perceptron', desc: 'AND/OR 논리 게이트를 단층 퍼셉트론으로 구현', output: '게이트 예측 결과', links: [['ipynb', '.ipynb', 'chapters/ch01_perceptron_mlp/L1_intro/01_single_perceptron.ipynb'], ['py', '.py', 'chapters/ch01_perceptron_mlp/L1_intro/01_single_perceptron.py']] },
          { level: 'L1_intro', title: '02_xor_limitation', desc: '단층 선형 분류기가 XOR에서 실패하는 이유 실험', output: '오분류 확인 로그', links: [['ipynb', '.ipynb', 'chapters/ch01_perceptron_mlp/L1_intro/02_xor_limitation.ipynb'], ['py', '.py', 'chapters/ch01_perceptron_mlp/L1_intro/02_xor_limitation.py']] },
          { level: 'L1_intro', title: '03_numpy_mlp_forward', desc: 'NumPy 행렬 곱만으로 2층 MLP 순전파 완성', output: '확률/점수 벡터', links: [['ipynb', '.ipynb', 'chapters/ch01_perceptron_mlp/L1_intro/03_numpy_mlp_forward.ipynb'], ['py', '.py', 'chapters/ch01_perceptron_mlp/L1_intro/03_numpy_mlp_forward.py']] },
          { level: 'L2_practice', title: 'mlp_layer_module.py', desc: '재사용 가능한 Dense/MLP 레이어 클래스 모듈화', output: '검증 로그', links: [['l2', 'module.py', 'chapters/ch01_perceptron_mlp/L2_practice/mlp_layer_module.py']] },
          { level: 'L2_practice', title: 'shape_validator.py', desc: '배치 입력과 가중치 행렬 차원 자동 검증기', output: 'PASS/FAIL 리포트', links: [['l2', 'validator.py', 'chapters/ch01_perceptron_mlp/L2_practice/shape_validator.py']] },
        ],
        abbr: [['CLI', 'Command-Line Interface'], ['L1/L2', 'Intro 노트북 / Practice 모듈']],
      });
    },
  });

  // =========================================================================
  // Ch.02: 활성화 함수와 순전파 (4 Slides)
  // =========================================================================
  DECK.slide({
    id: 'ch02-concept',
    part: 'p1',
    chap: 'Ch.02 개념 & 도식 (1/4)',
    theme: 'white',
    title: 'Ch.02 · 비선형 활성화 함수가 깊은 신경망을 가능하게 한다',
    notes: 'Sigmoid, Tanh, ReLU, Softmax의 모양과 기울기 구간을 그림으로 비교하고, 왜 은닉층에 ReLU를, 출력층에 Softmax를 쓰는지 설명합니다.',
    build(el, A) {
      const T = title(el, 'PART 1 · CH.02 ACTIVATION & FORWARD', '왜 모든 층 뒤에 <span class="hb">비선형 활성화 함수</span>를 붙일까?', { y: 48 });
      A(T.t, 'up', 0, { dur: 0.4 });

      const svgCard = card(el, { x: 100, y: 205, w: 940, h: 615, pad: 24 });
      svgCard.innerHTML = `<div class="h4" style="margin-bottom:10px">대표 활성화 함수 4종의 곡선 직관 비교</div>
        <div class="svg-diagram-wrap" style="height:520px">
          <svg viewBox="0 0 860 440" role="img" aria-label="Sigmoid, Tanh, ReLU, Softmax 4종 곡선 및 출력 특성 비교 도식">
            <!-- Sigmoid -->
            <rect x="20" y="20" width="398" height="190" rx="16" fill="#F8FAFC" stroke="#CBD5E1" stroke-width="2"/>
            <text x="219" y="50" text-anchor="middle" font-size="18" font-weight="800" fill="#1E3A8A">Sigmoid (0 ~ 1 확률)</text>
            <line x1="70" y1="150" x2="368" y2="150" stroke="#CBD5E1" stroke-width="1.5"/>
            <line x1="219" y1="74" x2="219" y2="168" stroke="#CBD5E1" stroke-width="1.5"/>
            <path d="M 80 148 C 160 147, 190 140, 219 114 C 248 88, 278 81, 358 80" fill="none" stroke="#2563EB" stroke-width="4" stroke-linecap="round"/>
            <text x="219" y="190" text-anchor="middle" font-size="13.5" font-weight="700" fill="#B91C1C">양 끝 포화 → 깊은 망 기울기 소실</text>

            <!-- Tanh -->
            <rect x="442" y="20" width="398" height="190" rx="16" fill="#F8FAFC" stroke="#CBD5E1" stroke-width="2"/>
            <text x="641" y="50" text-anchor="middle" font-size="18" font-weight="800" fill="#0F766E">Tanh (-1 ~ +1 영중심)</text>
            <line x1="492" y1="118" x2="790" y2="118" stroke="#CBD5E1" stroke-width="1.5"/>
            <line x1="641" y1="72" x2="641" y2="168" stroke="#CBD5E1" stroke-width="1.5"/>
            <path d="M 502 156 C 580 155, 610 148, 641 118 C 672 88, 702 81, 780 80" fill="none" stroke="#0D9488" stroke-width="4" stroke-linecap="round"/>
            <text x="641" y="190" text-anchor="middle" font-size="13.5" font-weight="700" fill="#0F766E">0 중심이라 Sigmoid보다 수렴 유리</text>

            <!-- ReLU / LeakyReLU -->
            <rect x="20" y="230" width="398" height="190" rx="16" fill="#F8FAFC" stroke="#CBD5E1" stroke-width="2"/>
            <text x="219" y="260" text-anchor="middle" font-size="18" font-weight="800" fill="#065F46">ReLU &amp; LeakyReLU (은닉층 표준)</text>
            <line x1="70" y1="358" x2="368" y2="358" stroke="#CBD5E1" stroke-width="1.5"/>
            <line x1="219" y1="282" x2="219" y2="376" stroke="#CBD5E1" stroke-width="1.5"/>
            <path d="M 85 370 L 219 358 L 352 288" fill="none" stroke="#D97706" stroke-width="3" stroke-dasharray="6,4"/>
            <path d="M 85 358 L 219 358 L 352 288" fill="none" stroke="#0B8A5F" stroke-width="4" stroke-linecap="round" stroke-linejoin="round"/>
            <text x="219" y="399" text-anchor="middle" font-size="13.5" font-weight="700" fill="#065F46">양수 기울기 = 1 (빠른 학습) · 점선=Leaky</text>

            <!-- Softmax -->
            <rect x="442" y="230" width="398" height="190" rx="16" fill="#F8FAFC" stroke="#CBD5E1" stroke-width="2"/>
            <text x="641" y="260" text-anchor="middle" font-size="18" font-weight="800" fill="#4C1D95">Softmax (다중 클래스 확률 합 = 1)</text>
            <rect x="488" y="308" width="52" height="58" rx="6" fill="#CBD5E1"/>
            <text x="514" y="298" text-anchor="middle" font-size="13" font-weight="700" fill="#334155">0.08</text>
            <rect x="568" y="278" width="52" height="88" rx="6" fill="#7C5CFF"/>
            <text x="594" y="268" text-anchor="middle" font-size="13" font-weight="800" fill="#4C1D95">0.72</text>
            <rect x="648" y="324" width="52" height="42" rx="6" fill="#CBD5E1"/>
            <text x="674" y="314" text-anchor="middle" font-size="13" font-weight="700" fill="#334155">0.14</text>
            <rect x="728" y="340" width="52" height="26" rx="6" fill="#CBD5E1"/>
            <text x="754" y="330" text-anchor="middle" font-size="13" font-weight="700" fill="#334155">0.06</text>
            <text x="641" y="399" text-anchor="middle" font-size="13.5" font-weight="700" fill="#4C1D95">exp(z - max(z))로 오버플로우 방지</text>
          </svg>
        </div>`;
      A(svgCard, 'up', 0.1, { dur: 0.42 });

      const rightCard = card(el, { x: 1070, y: 205, w: 750, h: 615, pad: 26 });
      rightCard.innerHTML = `<div class="h4" style="margin-bottom:14px">초급자 핵심 개념 4가지</div>
        <div class="mini-card-grid" style="grid-template-columns:1fr;gap:14px">
          <div class="mini-card"><strong>1. 비선형성이 없으면?</strong><span>선형 변환을 100번 곱해도 결국 행렬 1개(직선 1개)로 합쳐져 깊은 망의 의미가 사라집니다.</span></div>
          <div class="mini-card"><strong>2. Dead ReLU 주의</strong><span>음수 입력이 계속 들어오면 출력과 기울기가 0에 갇힙니다. 이때 LeakyReLU나 GELU를 고려합니다.</span></div>
          <div class="mini-card"><strong>3. Softmax 오버플로우</strong><span>점수(logit)가 1000처럼 크면 <code>exp(1000)</code>이 <code>inf</code>가 됩니다. 반드시 <code>z - max(z)</code>를 먼저 계산합니다.</span></div>
          <div class="mini-card"><strong>4. 출력층 짝꿍 규칙</strong><span>이진 분류 = Sigmoid · 다중 분류 = Softmax · 회귀 = 항등 함수(Linear)</span></div>
        </div>`;
      A(rightCard, 'up', 0.18, { dur: 0.42 });

      const call = document.createElement('div');
      call.className = 'key-callout';
      call.innerHTML = `<span class="kc-badge">기억 포인트</span><span>은닉층은 기본 <b>ReLU</b>로 시작하고, 다중 분류 출력층은 <b>안정적 Softmax</b>(또는 <code>CrossEntropyLoss</code> 내장 logits)를 씁니다.</span>`;
      el.appendChild(call);
      A(call, 'up', 0.26, { dur: 0.4 });

      abbr(el, [['ReLU', 'Rectified Linear Unit'], ['GELU', 'Gaussian Error Linear Unit'], ['Logits', 'Softmax 통과 전 원시 점수']]);
    },
  });

  DECK.slide({
    id: 'ch02-table',
    part: 'p1',
    chap: 'Ch.02 비교표 (2/4)',
    theme: 'paper',
    title: 'Ch.02 · 목적별 활성화 함수 4종 선택 가이드 & 비교표',
    notes: '이진 확률, 은닉층 기본, Dead ReLU 보완, 다중 분류 확률을 1→4 분기 다이어그램과 비교표로 정리합니다.',
    build(el, A) {
      const T = title(el, 'PART 1 · CH.02 ACTIVATION SELECTION', '상황에 맞게 고르는 <span class="hl">활성화 함수 4종 비교</span>', { y: 46 });
      A(T.t, 'up', 0, { dur: 0.4 });

      const diag = diagramCard(el, {
        x: 100, y: 196, w: 780, h: 690, pad: 22,
        title: '목적별 활성화 함수 선택 분기',
        badge: '1 → 4 분기',
        badgeBg: '#DCE6FF',
        badgeFg: '#1E4FD0',
        svg: UI.branchSvg({
          source: { title: '어느 층인가요?', sub: '선형 출력 z 입력', tone: 'slate' },
          rowH: 102,
          rowGap: 24,
          curveW: 52,
          branches: [
            { edge: '이진 분류 출력층', title: 'Sigmoid (0 ~ 1)', sub: '참/거짓 확률 1개 출력', tone: 'blue' },
            { edge: '기본 은닉층', title: 'ReLU (max(0, z))', sub: '계산 빠름 · 양수 기울기 1', tone: 'green' },
            { edge: 'Dead ReLU 우려', title: 'LeakyReLU / GELU', sub: '음수 구간 미세 기울기 유지', tone: 'amber' },
            { edge: '다중 클래스 출력', title: 'Stable Softmax', sub: 'z - max(z) 후 합=1 확률화', tone: 'violet' },
          ],
          ariaLabel: '목적별 활성화 함수 4분기 선택 다이어그램',
        }),
        boxH: 595,
      });
      A(diag, 'up', 0.08, { dur: 0.4 });

      const tblCard = card(el, { x: 906, y: 196, w: 914, h: 690, pad: 24 });
      tblCard.innerHTML = `<div class="h4" style="margin-bottom:14px">활성화 함수 5종 핵심 특성 비교표</div>
        <div class="table-wrapper" tabindex="0" role="region" aria-label="활성화 함수 비교표">
          <table class="tbl tbl-sm">
            <thead>
              <tr><th scope="col">함수</th><th scope="col">출력 범위</th><th scope="col">장점</th><th scope="col">주의할 점</th></tr>
            </thead>
            <tbody>
              <tr><th scope="row">Sigmoid</th><td>(0, 1)</td><td>이진 확률 해석 직관적</td><td>양 끝 포화 → 기울기 소실</td></tr>
              <tr><th scope="row">Tanh</th><td>(-1, 1)</td><td>0 중심 출력으로 수렴 유리</td><td>깊은 층에서 여전히 포화</td></tr>
              <tr><th scope="row">ReLU</th><td>[0, ∞)</td><td>연산 단순 · 빠른 학습</td><td>음수 입력 시 Dead ReLU</td></tr>
              <tr><th scope="row">LeakyReLU</th><td>(-∞, ∞)</td><td>음수 기울기 α 유지</td><td>α 하이퍼파라미터 선택</td></tr>
              <tr><th scope="row">Softmax</th><td>(0, 1), Σ=1</td><td>다중 클래스 확률 분포</td><td><code>max</code> 미차감 시 overflow</td></tr>
            </tbody>
          </table>
        </div>
        <div class="mini-card" style="margin-top:18px">
          <strong>벤치마크 체크 (<code>activation_benchmark.py</code>)</strong>
          <span>동일한 배치 입력으로 각 함수의 출력 범위, 0 비율(Sparsity), 실행 속도를 비교해 최적 조합을 고릅니다.</span>
        </div>`;
      A(tblCard, 'up', 0.16, { dur: 0.42 });

      abbr(el, [['α', 'LeakyReLU 음수 구간 기울기(예: 0.01)'], ['Σ', '전체 클래스 확률 합(=1.0)']]);
    },
  });

  DECK.slide({
    id: 'ch02-viz',
    part: 'p1',
    chap: 'Ch.02 시각화 대시보드 (3/4)',
    theme: 'white',
    title: 'Ch.02 · 활성화 함수 & 순전파 시각화 대시보드',
    notes: 'Ch.02 다크 테마 대시보드에서 활성화 함수 선택 흐름과 수치 안정화 비교표를 확인합니다.',
    build(el, A) {
      vizLayout(el, A, {
        kicker: 'PART 1 · CH.02 DASHBOARD',
        heading: '활성화 함수 &amp; 순전파 <span class="hb">시각화 대시보드</span>',
        href: 'viz/ch02_activation_forward.html',
        iframeTitle: 'Ch.02 활성화 함수와 순전파 시각화 대시보드',
        leftTitle: 'Ch.02에서 꼭 가져갈 3가지',
        bullets: [
          '<b>1. 포화 구간 피하기:</b> Sigmoid/Tanh는 입력이 커지면 기울기가 0에 가까워집니다.',
          '<b>2. ReLU 변형 비교:</b> Dead ReLU 비율을 모니터링하고 LeakyReLU/GELU로 보완합니다.',
          '<b>3. 수치 안정화 Softmax:</b> 큰 logits에서도 <code>NaN</code>이 나지 않도록 <code>max(z)</code>를 뺍니다.',
        ],
        note: 'multiclass_predictor.py로 4클래스 외관 결함 확률 추론을 CPU에서 바로 테스트할 수 있습니다.',
        links: [
          ['doc', 'Ch.02 교안', 'docs/ch02_activation_forward.md'],
          ['l2', 'activation_benchmark', 'chapters/ch02_activation_forward/L2_practice/activation_benchmark.py'],
        ],
        abbr: [['inf', 'Infinity (부동소수점 오버플로우)'], ['NaN', 'Not a Number']],
      });
    },
  });

  DECK.slide({
    id: 'ch02-code',
    part: 'p1',
    chap: 'Ch.02 GitHub 코드 허브 (4/4)',
    theme: 'paper',
    title: 'Ch.02 · GitHub 코드 & 노트북 바로가기 (5개 핵심 파일)',
    notes: 'Ch.02의 L1_intro 3쌍과 L2_practice 2개 모듈 링크를 제공합니다.',
    build(el, A) {
      codeNavSlide(el, A, {
        kicker: 'PART 1 · CH.02 CODE & NOTEBOOKS',
        heading: 'Ch.02 <span class="hl">GitHub 코드 &amp; 노트북</span> 바로가기',
        docPath: 'docs/ch02_activation_forward.md',
        readmePath: 'chapters/ch02_activation_forward/README.md',
        vizHref: 'viz/ch02_activation_forward.html',
        flowSteps: [
          { badge: 'L1-01', title: 'Sigmoid · Tanh', sub: '포화 구간 확인', tone: 'blue' },
          { badge: 'L1-02', title: 'ReLU 변형', sub: 'Dead ReLU 비교', tone: 'amber' },
          { badge: 'L1-03', title: 'Stable Softmax', sub: '확률 변환 안정화', tone: 'violet' },
          { badge: 'L2', title: '벤치마크 · 추론', sub: '다중 클래스 예측기', tone: 'green' },
        ],
        files: [
          { level: 'L1_intro', title: '01_sigmoid_tanh', desc: 'Sigmoid/Tanh 곡선·도함수와 포화 현상 시각화', output: '최대 기울기 비교', links: [['ipynb', '.ipynb', 'chapters/ch02_activation_forward/L1_intro/01_sigmoid_tanh.ipynb'], ['py', '.py', 'chapters/ch02_activation_forward/L1_intro/01_sigmoid_tanh.py']] },
          { level: 'L1_intro', title: '02_relu_variants', desc: 'ReLU, LeakyReLU, GELU의 음수 처리 차이 실험', output: '0 비율 · 출력 로그', links: [['ipynb', '.ipynb', 'chapters/ch02_activation_forward/L1_intro/02_relu_variants.ipynb'], ['py', '.py', 'chapters/ch02_activation_forward/L1_intro/02_relu_variants.py']] },
          { level: 'L1_intro', title: '03_softmax_probability', desc: '일반 Softmax 오버플로우 vs 안정적 Softmax 비교', output: '확률 합=1 검증', links: [['ipynb', '.ipynb', 'chapters/ch02_activation_forward/L1_intro/03_softmax_probability.ipynb'], ['py', '.py', 'chapters/ch02_activation_forward/L1_intro/03_softmax_probability.py']] },
          { level: 'L2_practice', title: 'activation_benchmark.py', desc: '활성화 함수별 속도·분포·희소성 벤치마크', output: '비교 리포트 JSON/콘솔', links: [['l2', 'benchmark.py', 'chapters/ch02_activation_forward/L2_practice/activation_benchmark.py']] },
          { level: 'L2_practice', title: 'multiclass_predictor.py', desc: 'NumPy MLP 기반 다중 클래스 확률 추론기', output: 'Top-1 클래스·확률', links: [['l2', 'predictor.py', 'chapters/ch02_activation_forward/L2_practice/multiclass_predictor.py']] },
        ],
        abbr: [['Top-1', '가장 확률이 높은 예측 클래스 1개'], ['CLI', 'Command-Line Interface']],
      });
    },
  });
})();
