(function () {
  const { title, card, abbr, diagramCard, partDividerSlide, vizLayout, codeNavSlide } = UI;

  // Part 3 Divider
  DECK.slide({
    id: 'p3-intro',
    part: 'p3',
    chap: 'Part 3 인트로',
    theme: 'ink',
    dots: true,
    title: 'Part 3 · CNN 원리 & 결함 분류·XAI·MLflow (Ch.05~06)',
    notes: 'Part 3에서는 이미지 공간 구조를 보존하는 CNN 핵심 연산(Conv2d, Pooling, RF, ResBlock/DWConv)과 제조 외관 결함 분류, Grad-CAM XAI, MLflow 실험 추적을 완성합니다.',
    build(el, A) {
      partDividerSlide(el, A, {
        kicker: 'PART 3 · CH.05 ~ CH.06',
        heading: 'CNN 핵심 연산 &amp; <span class="hl">결함 분류 · XAI</span>',
        badge: '2 Chapters · 8 Slides',
        badgeBg: 'rgba(124,92,255,.24)',
        badgeFg: '#DDD6FE',
        diagramTitle: 'Part 3 비전 모델링 & 운영 흐름',
        steps: [
          { badge: '01', title: '이미지 텐서 입력', sub: '(B, 3, H, W) 공간 보존', tone: 'slate' },
          { badge: '02', title: 'Ch.05 Conv2d · BN', sub: '국소 특징(엣지·결함) 추출', tone: 'blue' },
          { badge: '03', title: 'Pooling · 수용영역', sub: '크기 압축 · RF 확대', tone: 'amber' },
          { badge: '04', title: 'ResBlock / DWConv', sub: '잔차 연결 · FLOPs 절감', tone: 'teal' },
          { badge: '05', title: 'Ch.06 평가 · F1', sub: '혼동행렬 · Macro-F1', tone: 'violet' },
          { badge: '06', title: 'Grad-CAM · MLflow', sub: '오분류 근거 · 실험 DB', tone: 'green' },
        ],
        tableTitle: 'Part 3 포함 챕터',
        rows: [
          ['Ch.05', 'CNN 핵심 연산 원리', 'Conv2d·Padding·Stride·Pooling·RF·ResBlock/DWConv', 'chapters/ch05_cnn_core'],
          ['Ch.06', '이미지 분류·XAI·MLflow', '학습/평가, 혼동행렬/F1, Grad-CAM, MLflow 추적', 'chapters/ch06_classification_xai'],
        ],
        highlights: [
          ['이전 한계 → 해결', 'MLP 2D 공간 손실·블랙박스 → CNN·RF·Grad-CAM·MLflow'],
          ['남은 한계·확장', '합성 데이터·저해상도 CAM 주의 → 탐지/분할·PostgreSQL 확장'],
        ],
        callout: '모델이 "정상"을 "스크래치"로 오분류했다면, 이미지의 어느 영역을 보고 그렇게 판단했을까?',
        abbr: [['RF', 'Receptive Field (수용영역)'], ['DWConv', 'Depthwise Separable Conv'], ['XAI', 'eXplainable AI']],
      });
    },
  });

  // =========================================================================
  // Ch.05: CNN 핵심 연산 원리 (4 Slides)
  // =========================================================================
  DECK.slide({
    id: 'ch05-concept',
    part: 'p3',
    chap: 'Ch.05 개념 & 도식 (1/4)',
    theme: 'white',
    title: 'Ch.05 · Conv2d 슬라이딩 커널 & 출력 크기/수용영역(RF) 직관',
    notes: '커널(K), 패딩(P), 스트라이드(S)가 출력 특성맵 크기와 수용영역(RF)에 미치는 영향을 SVG 다이어그램으로 설명합니다.',
    build(el, A) {
      const T = title(el, 'PART 3 · CH.05 CNN CORE OPERATIONS', '공간 구조를 보존하는 <span class="hb">Conv2d · Pooling · 수용영역</span>', { y: 48 });
      A(T.t, 'up', 0, { dur: 0.4 });

      const svgCard = card(el, { x: 100, y: 205, w: 940, h: 615, pad: 24 });
      svgCard.innerHTML = `<div class="h4" style="margin-bottom:10px">합성곱(Conv2d) 슬라이딩과 Pooling 압축 흐름</div>
        <div class="svg-diagram-wrap" style="height:520px">
          <svg viewBox="0 0 860 440" role="img" aria-label="입력 이미지에 3x3 커널을 적용해 특성맵을 만들고 Pooling으로 압축하는 도식">
            <rect x="20" y="20" width="820" height="400" rx="18" fill="#F8FAFC" stroke="#CBD5E1" stroke-width="2"/>
            <!-- Input grid -->
            <text x="145" y="64" text-anchor="middle" font-size="17" font-weight="800" fill="#0F1B3D">입력 이미지 (5×5)</text>
            <g transform="translate(55, 86)">
              <rect width="180" height="180" fill="#FFFFFF" stroke="#64748B" stroke-width="2"/>
              <rect x="0" y="0" width="108" height="108" fill="rgba(37,99,235,0.22)" stroke="#2563EB" stroke-width="3"/>
              <line x1="36" y1="0" x2="36" y2="180" stroke="#CBD5E1"/><line x1="72" y1="0" x2="72" y2="180" stroke="#CBD5E1"/>
              <line x1="108" y1="0" x2="108" y2="180" stroke="#CBD5E1"/><line x1="144" y1="0" x2="144" y2="180" stroke="#CBD5E1"/>
              <line x1="0" y1="36" x2="180" y2="36" stroke="#CBD5E1"/><line x1="0" y1="72" x2="180" y2="72" stroke="#CBD5E1"/>
              <line x1="0" y1="108" x2="180" y2="108" stroke="#CBD5E1"/><line x1="0" y1="144" x2="180" y2="144" stroke="#CBD5E1"/>
              <text x="54" y="54" dy="0.35em" text-anchor="middle" font-size="14" font-weight="800" fill="#1E3A8A">3×3 커널</text>
            </g>
            <text x="145" y="294" text-anchor="middle" font-size="14" font-weight="700" fill="#2563EB">P=0, S=1 → 출력 3×3</text>

            <!-- Arrow 1 -->
            <line x1="255" y1="176" x2="328" y2="176" stroke="#475569" stroke-width="3"/>
            <polygon points="334,176 320,168 320,184" fill="#475569"/>
            <text x="292" y="158" text-anchor="middle" font-size="13.5" font-weight="700" fill="#475569">Conv2d</text>

            <!-- Feature map -->
            <text x="414" y="64" text-anchor="middle" font-size="17" font-weight="800" fill="#0F1B3D">특성맵 (Feature Map)</text>
            <g transform="translate(350, 112)">
              <rect width="126" height="126" fill="#ECFDF5" stroke="#0B8A5F" stroke-width="2.4"/>
              <line x1="42" y1="0" x2="42" y2="126" stroke="#6EE7B7"/><line x1="84" y1="0" x2="84" y2="126" stroke="#6EE7B7"/>
              <line x1="0" y1="42" x2="126" y2="42" stroke="#6EE7B7"/><line x1="0" y1="84" x2="126" y2="84" stroke="#6EE7B7"/>
              <rect x="0" y="0" width="42" height="42" fill="#0B8A5F" opacity="0.35"/>
            </g>
            <text x="414" y="294" text-anchor="middle" font-size="14" font-weight="700" fill="#065F46">엣지 · 질감 반응 강조</text>

            <!-- Arrow 2 -->
            <line x1="498" y1="176" x2="572" y2="176" stroke="#475569" stroke-width="3"/>
            <polygon points="578,176 564,168 564,184" fill="#475569"/>
            <text x="536" y="158" text-anchor="middle" font-size="13.5" font-weight="700" fill="#475569">MaxPool</text>

            <!-- Pooled map -->
            <text x="695" y="64" text-anchor="middle" font-size="17" font-weight="800" fill="#0F1B3D">압축된 특성맵 + 큰 RF</text>
            <g transform="translate(625, 106)">
              <rect width="140" height="140" rx="14" fill="#EDE9FE" stroke="#7C5CFF" stroke-width="2.4"/>
              <text x="70" y="58" dy="0.35em" text-anchor="middle" font-size="15.5" font-weight="800" fill="#4C1D95">공간 크기 ↓</text>
              <text x="70" y="90" dy="0.35em" text-anchor="middle" font-size="15.5" font-weight="800" fill="#5B21B6">수용영역(RF) ↑</text>
            </g>
            <text x="695" y="294" text-anchor="middle" font-size="14" font-weight="700" fill="#5B21B6">작은 이동에 강건</text>

            <!-- Formula bar -->
            <rect x="64" y="336" width="732" height="58" rx="12" fill="#EFF6FF" stroke="#93C5FD" stroke-width="1.8"/>
            <text x="430" y="365" dy="0.35em" text-anchor="middle" font-size="16" font-weight="800" fill="#1E3A8A">출력 크기 공식:  O = floor( (I + 2P − K) / S ) + 1   |   3×3, P=1, S=1 → 크기 유지</text>
          </svg>
        </div>`;
      A(svgCard, 'up', 0.1, { dur: 0.42 });

      const rightCard = card(el, { x: 1070, y: 205, w: 750, h: 615, pad: 26 });
      rightCard.innerHTML = `<div class="h4" style="margin-bottom:14px">초급자 핵심 개념 4가지</div>
        <div class="mini-card-grid" style="grid-template-columns:1fr;gap:14px">
          <div class="mini-card"><strong>1. 왜 쓰나? (표면 결함 2D 추출)</strong><span>스크래치·찍힘·얼룩 같은 국소 패턴을 MLP 대비 수십 배 적은 파라미터로 찾습니다.</span></div>
          <div class="mini-card"><strong>2. 이전 한계: MLP 공간 구조 손실</strong><span>1D <code>Flatten</code>은 인접 픽셀 관계를 파괴하고 해상도 증가 시 과적합을 유발합니다.</span></div>
          <div class="mini-card"><strong>3. 해결: Conv2d · RF · Res/DWConv</strong><span>가중치 공유 커널과 수용영역 설계, 잔차·분리형 합성곱으로 안정·경량화합니다.</span></div>
          <div class="mini-card"><strong>4. 부족한 점 → Ch.06 XAI</strong><span>정확도만으로는 오분류 원인과 모델 버전을 감사할 수 없어 Grad-CAM이 필요합니다.</span></div>
        </div>`;
      A(rightCard, 'up', 0.18, { dur: 0.42 });

      const call = document.createElement('div');
      call.className = 'key-callout';
      call.innerHTML = `<span class="kc-badge">기억 포인트</span><span>3×3 커널을 2번 쌓으면(RF=5×5) 5×5 커널 1번보다 <b>파라미터는 적고 비선형성은 더 풍부</b>해집니다.</span>`;
      el.appendChild(call);
      A(call, 'up', 0.26, { dur: 0.4 });

      abbr(el, [['CNN', 'Convolutional Neural Network'], ['RF', 'Receptive Field'], ['GAP', 'Global Average Pooling']]);
    },
  });

  DECK.slide({
    id: 'ch05-table',
    part: 'p3',
    chap: 'Ch.05 비교표 (2/4)',
    theme: 'paper',
    title: 'Ch.05 · 표준 Conv vs ResBlock vs Depthwise Separable Conv 비교표',
    notes: 'L3_advanced/resblock_vs_depthwise_flops.py가 다루는 연산량(FLOPs)과 기울기 전달 특성을 비교합니다.',
    build(el, A) {
      const T = title(el, 'PART 3 · CH.05 MODERN CNN BLOCKS', '표준 Conv vs <span class="hl">ResBlock vs DWConv</span> FLOPs 비교', { y: 46 });
      A(T.t, 'up', 0, { dur: 0.4 });

      const c = card(el, { x: 100, y: 196, w: 1720, h: 690, pad: 24 });
      c.innerHTML = `<div class="table-wrapper" tabindex="0" role="region" aria-label="CNN 블록 구조 3종 비교표">
        <table class="tbl tbl-sm">
          <thead>
            <tr><th scope="col" style="width:260px">블록 종류</th><th scope="col">핵심 구조</th><th scope="col" style="width:240px">연산량(FLOPs)</th><th scope="col" style="width:280px">주요 장점</th></tr>
          </thead>
          <tbody>
            <tr><th scope="row">표준 Conv2d (3×3)</th><td>공간 + 채널 연산을 한 번에 수행</td><td>기준 (100%)</td><td>구현 단순 · 표현력 탄탄</td></tr>
            <tr><th scope="row">ResBlock (잔차 연결)</th><td><code>y = F(x) + x</code> 지름길(Skip) 추가</td><td>기준과 유사</td><td>깊은 망 기울기 소실 완화</td></tr>
            <tr><th scope="row">Depthwise Separable</th><td>채널별 3×3 + 1×1 Pointwise 분리</td><td>약 1/8 ~ 1/9 수준</td><td>모바일·엣지 경량화 핵심</td></tr>
          </tbody>
        </table>
      </div>
      <div class="mini-card-grid" style="grid-template-columns:repeat(2,1fr);margin-top:24px;gap:18px">
        <div class="mini-card">
          <strong>수용영역 계산기 (<code>receptive_field_calc.py</code>)</strong>
          <span>층별 커널(K), 스트라이드(S) 목록을 넣으면 최종 RF 크기와 출력 해상도 변화를 자동으로 산출합니다.</span>
        </div>
        <div class="mini-card">
          <strong>FLOPs 비교기 (<code>resblock_vs_depthwise_flops.py</code>)</strong>
          <span>동일한 입출력 채널에서 ResBlock과 Depthwise Separable Conv의 파라미터 수와 연산량 차이를 실측합니다.</span>
        </div>
      </div>`;
      A(c, 'up', 0.1, { dur: 0.42 });

      abbr(el, [['FLOPs', 'Floating-Point Operations'], ['DWConv', 'Depthwise Separable Convolution']]);
    },
  });

  DECK.slide({
    id: 'ch05-viz',
    part: 'p3',
    chap: 'Ch.05 시각화 대시보드 (3/4)',
    theme: 'white',
    title: 'Ch.05 · CNN 핵심 연산 원리 시각화 대시보드',
    notes: 'Ch.05 다크 테마 대시보드에서 Conv2d/Pooling/RF 흐름과 블록 비교표를 확인합니다.',
    build(el, A) {
      vizLayout(el, A, {
        kicker: 'PART 3 · CH.05 DASHBOARD',
        heading: 'CNN 핵심 연산 <span class="hb">시각화 대시보드</span>',
        href: 'viz/ch05_cnn_core.html',
        iframeTitle: 'Ch.05 CNN 핵심 연산 원리 시각화 대시보드',
        leftTitle: 'Ch.05에서 꼭 가져갈 3가지',
        bullets: [
          '<b>1. 출력 크기 공식:</b> <code>O = floor((I + 2P - K) / S) + 1</code>로 shape 에러를 미리 계산합니다.',
          '<b>2. 수용영역(RF) 설계:</b> 검출할 결함의 최대 크기보다 최종 RF가 충분한지 확인합니다.',
          '<b>3. 경량 블록 직관:</b> ResBlock은 학습 안정성, DWConv는 엣지 연산량 절감에 강합니다.',
        ],
        note: '03_feature_map_viz.ipynb에서 1층·2층 필터가 어떤 엣지와 질감을 보는지 직접 확인하세요.',
        links: [
          ['doc', 'Ch.05 교안', 'docs/ch05_cnn_core.md'],
          ['l2', 'rf_calc.py', 'chapters/ch05_cnn_core/L2_practice/receptive_field_calc.py'],
        ],
        abbr: [['RF', 'Receptive Field'], ['BN', 'Batch Normalization']],
      });
    },
  });

  DECK.slide({
    id: 'ch05-code',
    part: 'p3',
    chap: 'Ch.05 GitHub 코드 허브 (4/4)',
    theme: 'paper',
    title: 'Ch.05 · GitHub 코드 & 노트북 바로가기 (6개 핵심 파일)',
    notes: 'Ch.05의 L1_intro 3쌍, L2_practice 2개, L3_advanced 1개 파일 링크를 제공합니다.',
    build(el, A) {
      codeNavSlide(el, A, {
        kicker: 'PART 3 · CH.05 CODE & NOTEBOOKS',
        heading: 'Ch.05 <span class="hl">GitHub 코드 &amp; 노트북</span> 바로가기',
        docPath: 'docs/ch05_cnn_core.md',
        readmePath: 'chapters/ch05_cnn_core/README.md',
        vizHref: 'viz/ch05_cnn_core.html',
        flowSteps: [
          { badge: 'L1-01~02', title: 'Conv2d · Pooling', sub: '출력 shape 계산', tone: 'blue' },
          { badge: 'L1-03', title: '특성맵 시각화', sub: '필터 반응 확인', tone: 'amber' },
          { badge: 'L2', title: 'Custom CNN · RF', sub: '결함 분류기 · 계산기', tone: 'green' },
          { badge: 'L3', title: 'ResBlock / DWConv', sub: 'FLOPs 비교', tone: 'violet' },
        ],
        files: [
          { level: 'L1_intro', title: '01_conv2d_operation', desc: '커널·패딩·스트라이드별 Conv2d 출력 크기 실험', output: '출력 shape 로그', links: [['ipynb', '.ipynb', 'chapters/ch05_cnn_core/L1_intro/01_conv2d_operation.ipynb'], ['py', '.py', 'chapters/ch05_cnn_core/L1_intro/01_conv2d_operation.py']] },
          { level: 'L1_intro', title: '02_pooling_layers', desc: 'MaxPool2d vs AvgPool2d vs Global AvgPool 비교', output: '압축 특성맵', links: [['ipynb', '.ipynb', 'chapters/ch05_cnn_core/L1_intro/02_pooling_layers.ipynb'], ['py', '.py', 'chapters/ch05_cnn_core/L1_intro/02_pooling_layers.py']] },
          { level: 'L1_intro', title: '03_feature_map_viz', desc: '중간 계층 특성맵(Feature Map) 활성화 시각화', output: '특성맵 이미지/로그', links: [['ipynb', '.ipynb', 'chapters/ch05_cnn_core/L1_intro/03_feature_map_viz.ipynb'], ['py', '.py', 'chapters/ch05_cnn_core/L1_intro/03_feature_map_viz.py']] },
          { level: 'L2_practice', title: 'custom_cnn_classifier.py', desc: 'Conv-BN-ReLU-Pool 기반 4클래스 외관 분류 CNN', output: '분류 정확도·모델', links: [['l2', 'classifier.py', 'chapters/ch05_cnn_core/L2_practice/custom_cnn_classifier.py']] },
          { level: 'L2_practice', title: 'receptive_field_calc.py', desc: 'CNN 구조별 층간 출력 크기 및 수용영역(RF) 계산기', output: 'RF 요약표', links: [['l2', 'rf_calc.py', 'chapters/ch05_cnn_core/L2_practice/receptive_field_calc.py']] },
          { level: 'L3_advanced', title: 'resblock_vs_depthwise_flops.py', desc: 'ResBlock과 Depthwise Separable Conv 연산량 비교', output: '파라미터·FLOPs 비교', links: [['l3', 'flops.py', 'chapters/ch05_cnn_core/L3_advanced/resblock_vs_depthwise_flops.py']] },
        ],
        abbr: [['RF', 'Receptive Field'], ['FLOPs', 'Floating-Point Operations']],
      });
    },
  });

  // =========================================================================
  // Ch.06: 이미지 분류·Grad-CAM XAI·MLflow (4 Slides)
  // =========================================================================
  DECK.slide({
    id: 'ch06-concept',
    part: 'p3',
    chap: 'Ch.06 개념 & 도식 (1/4)',
    theme: 'white',
    title: 'Ch.06 · 정확한 평가(Macro-F1), 근거 시각화(Grad-CAM), 실험 추적(MLflow)',
    notes: '정확도(Accuracy) 하나만 보지 않고 혼동행렬과 Macro-F1으로 불균형 결함을 진단하며, Grad-CAM으로 오분류 근거를 보고 MLflow SQLite에 실험을 기록합니다.',
    build(el, A) {
      const T = title(el, 'PART 3 · CH.06 CLASSIFICATION, XAI & MLFLOW', '결함 분류 완성: <span class="hb">평가 지표 · Grad-CAM · MLflow</span>', { y: 48 });
      A(T.t, 'up', 0, { dur: 0.4 });

      const diag = diagramCard(el, {
        x: 100, y: 205, w: 1720, h: 256, pad: 20,
        title: '학습 완료 후 현업 검증 4단계 파이프라인',
        svg: UI.chainSvg([
          { badge: '1. EVAL', title: 'Train / Val / Test 분리', sub: '누수 없는 객관적 평가', tone: 'blue' },
          { badge: '2. METRICS', title: '혼동행렬 · Macro-F1', sub: '소수 결함 클래스 놓침 방지', tone: 'amber' },
          { badge: '3. XAI', title: 'Grad-CAM 히트맵', sub: '오분류 근거 영역 시각화', tone: 'violet' },
          { badge: '4. TRACK', title: 'MLflow SQLite 기록', sub: '파라미터·지표·아티팩트', tone: 'green' },
        ], { boxH: 112, gap: 60 }),
        boxH: 176,
      });
      A(diag, 'up', 0.08, { dur: 0.4 });

      const left = card(el, { x: 100, y: 482, w: 840, h: 404, pad: 26 });
      left.innerHTML = `<div class="h4" style="margin-bottom:14px">제조 결함에서 Accuracy가 위험한 이유</div>
        <div class="mini-card-grid" style="grid-template-columns:1fr;gap:14px">
          <div class="mini-card"><strong>왜 쓰나? (불균형 결함 평가)</strong><span>불량률 5% 공정은 전부 정상이라 찍어도 Acc 95%지만 불량 검출(Recall)은 0%입니다.</span></div>
          <div class="mini-card"><strong>이전 한계 → 해결 (Macro-F1)</strong><span>Accuracy 착시 대신 클래스별 F1 평균으로 소수 결함 누락을 즉시 드러냅니다.</span></div>
          <div class="mini-card"><strong>부족한 점 → Grad-CAM · MLflow</strong><span>지표만으로 오판 원인을 알 수 없어 히트맵 XAI와 SQLite 이력 감사가 필수입니다.</span></div>
        </div>`;
      A(left, 'up', 0.16, { dur: 0.42 });

      const right = card(el, { x: 966, y: 482, w: 854, h: 404, pad: 26 });
      right.innerHTML = `<div class="h4" style="margin-bottom:14px">Grad-CAM &amp; MLflow가 주는 실무 가치</div>
        <div class="table-wrapper" tabindex="0" role="region" aria-label="Grad-CAM과 MLflow 역할 표">
          <table class="tbl tbl-sm">
            <thead><tr><th scope="col">도구</th><th scope="col">답해주는 질문</th><th scope="col">실무 산출물</th></tr></thead>
            <tbody>
              <tr><th scope="row">Grad-CAM</th><td>모델이 정말 결함을 봤나, 배경을 봤나?</td><td>원본+히트맵 오버레이 PNG</td></tr>
              <tr><th scope="row">MLflow</th><td>지난주 최고 성능의 설정이 뭐였지?</td><td>SQLite Run DB · 지표 · 아티팩트</td></tr>
            </tbody>
          </table>
        </div>
        <div class="mini-card" style="margin-top:16px">
          <strong>한계 &amp; 보완 방향 (주의)</strong>
          <span>Grad-CAM은 <code>ReLU(inplace=False)</code>가 필수이며 저해상도 뭉개짐이 생깁니다. 단일 SQLite 동시 쓰기 한계는 운영 시 PostgreSQL로 보완합니다.</span>
        </div>`;
      A(right, 'up', 0.22, { dur: 0.42 });

      abbr(el, [['Grad-CAM', 'Gradient-weighted Class Activation Mapping'], ['XAI', 'eXplainable AI']]);
    },
  });

  DECK.slide({
    id: 'ch06-table',
    part: 'p3',
    chap: 'Ch.06 비교표 (2/4)',
    theme: 'paper',
    title: 'Ch.06 · 분류 평가 지표 & Grad-CAM 점검 가이드표',
    notes: 'Accuracy, Precision, Recall, Macro-F1의 계산 직관과 오분류 분석 시 확인 순서를 표로 정리합니다.',
    build(el, A) {
      const T = title(el, 'PART 3 · CH.06 METRICS & XAI GUIDE', '결함 분류 <span class="hl">평가지표 &amp; 오분류 분석</span> 가이드', { y: 46 });
      A(T.t, 'up', 0, { dur: 0.4 });

      const c = card(el, { x: 100, y: 196, w: 1720, h: 690, pad: 24 });
      c.innerHTML = `<div class="table-wrapper" tabindex="0" role="region" aria-label="분류 평가지표 4종 비교표">
        <table class="tbl tbl-sm">
          <thead>
            <tr><th scope="col" style="width:220px">지표</th><th scope="col">직관적 의미</th><th scope="col" style="width:290px">놓쳤을 때 생기는 사고</th><th scope="col" style="width:240px">추천 중점 분야</th></tr>
          </thead>
          <tbody>
            <tr><th scope="row">Accuracy</th><td>전체 중 맞춘 비율</td><td>불량 5%를 다 놓쳐도 95% 착시</td><td>클래스 균형 데이터</td></tr>
            <tr><th scope="row">Precision (정밀도)</th><td>불량 예측 중 진짜 불량 비율</td><td>정상품을 계속 폐기(과검)</td><td>오경보 비용 큰 공정</td></tr>
            <tr><th scope="row">Recall (재현율)</th><td>진짜 불량 중 찾아낸 비율</td><td>불량품이 고객에게 유출(미검)</td><td>안전·품질 핵심 공정</td></tr>
            <tr><th scope="row">Macro-F1</th><td>클래스별 F1의 동등 평균</td><td>특정 소수 결함 성능 붕괴 은폐</td><td>제조 외관 4클래스</td></tr>
          </tbody>
        </table>
      </div>
      <div class="key-callout" style="position:relative;left:auto;right:auto;top:auto;margin-top:22px">
        <span class="kc-badge">분석 루틴</span>
        <span><b>혼동행렬</b>로 가장 헷갈리는 클래스 쌍 찾기 → <b>Grad-CAM</b>으로 해당 오분류 이미지의 히트맵 확인 → <b>MLflow</b>에 개선 실험 비교 기록</span>
      </div>`;
      A(c, 'up', 0.1, { dur: 0.42 });

      abbr(el, [['TP/FP/FN', 'True Pos / False Pos / False Neg'], ['SQLite', '경량 파일 기반 RDBMS']]);
    },
  });

  DECK.slide({
    id: 'ch06-viz',
    part: 'p3',
    chap: 'Ch.06 시각화 대시보드 (3/4)',
    theme: 'white',
    title: 'Ch.06 · 이미지 분류 & Grad-CAM XAI 시각화 대시보드',
    notes: 'Ch.06 다크 테마 대시보드에서 평가 지표, Grad-CAM 흐름, MLflow 추적 구조를 확인합니다.',
    build(el, A) {
      vizLayout(el, A, {
        kicker: 'PART 3 · CH.06 DASHBOARD',
        heading: '결함 분류 · Grad-CAM <span class="hb">시각화 대시보드</span>',
        href: 'viz/ch06_classification_xai.html',
        iframeTitle: 'Ch.06 이미지 분류와 Grad-CAM XAI 시각화 대시보드',
        leftTitle: 'Ch.06에서 꼭 가져갈 3가지',
        bullets: [
          '<b>1. Macro-F1 중심 평가:</b> 불균형 제조 결함에서 Accuracy 착시를 피합니다.',
          '<b>2. Grad-CAM 오분류 분석:</b> 마지막 Conv 층의 기울기로 히트맵을 생성합니다.',
          '<b>3. MLflow SQLite 추적:</b> 실험 파라미터·지표·아티팩트를 한 곳에 남깁니다.',
        ],
        note: 'gradcam_error_analyzer.py와 mlflow_cnn_experiment.py 모두 --epochs 2 --dry-run으로 빠르게 실행됩니다.',
        links: [
          ['doc', 'Ch.06 교안', 'docs/ch06_classification_xai.md'],
          ['l2', 'gradcam_analyzer', 'chapters/ch06_classification_xai/L2_practice/gradcam_error_analyzer.py'],
        ],
        abbr: [['XAI', 'eXplainable AI'], ['F1', 'Precision·Recall 조화평균']],
      });
    },
  });

  DECK.slide({
    id: 'ch06-code',
    part: 'p3',
    chap: 'Ch.06 GitHub 코드 허브 (4/4)',
    theme: 'paper',
    title: 'Ch.06 · GitHub 코드 & 노트북 바로가기 (4개 핵심 파일)',
    notes: 'Ch.06의 L1_intro 2쌍, L2_practice Grad-CAM 1개, L3_advanced MLflow 1개 파일 링크를 제공합니다.',
    build(el, A) {
      codeNavSlide(el, A, {
        kicker: 'PART 3 · CH.06 CODE & NOTEBOOKS',
        heading: 'Ch.06 <span class="hl">GitHub 코드 &amp; 노트북</span> 바로가기',
        docPath: 'docs/ch06_classification_xai.md',
        readmePath: 'chapters/ch06_classification_xai/README.md',
        vizHref: 'viz/ch06_classification_xai.html',
        flowSteps: [
          { badge: 'L1-01', title: 'Train/Eval 루프', sub: '검증 분리 파이프라인', tone: 'blue' },
          { badge: 'L1-02', title: '혼동행렬 · F1', sub: '불균형 지표 진단', tone: 'amber' },
          { badge: 'L2', title: 'Grad-CAM 분석', sub: '오분류 근거 히트맵', tone: 'violet' },
          { badge: 'L3', title: 'MLflow SQLite', sub: '실험 이력 추적', tone: 'green' },
        ],
        files: [
          { level: 'L1_intro', title: '01_train_eval_pipeline', desc: '4클래스 결함 이미지 CNN 학습 및 검증 분리 루프', output: 'train/val loss·acc', links: [['ipynb', '.ipynb', 'chapters/ch06_classification_xai/L1_intro/01_train_eval_pipeline.ipynb'], ['py', '.py', 'chapters/ch06_classification_xai/L1_intro/01_train_eval_pipeline.py']] },
          { level: 'L1_intro', title: '02_confusion_matrix_f1', desc: '혼동행렬 및 클래스별 Precision/Recall/Macro-F1 산출', output: '분류 리포트·행렬', links: [['ipynb', '.ipynb', 'chapters/ch06_classification_xai/L1_intro/02_confusion_matrix_f1.ipynb'], ['py', '.py', 'chapters/ch06_classification_xai/L1_intro/02_confusion_matrix_f1.py']] },
          { level: 'L2_practice', title: 'gradcam_error_analyzer.py', desc: '오분류 샘플의 Grad-CAM 히트맵 추출 및 원인 분석', output: '히트맵 오버레이/요약', links: [['l2', 'gradcam.py', 'chapters/ch06_classification_xai/L2_practice/gradcam_error_analyzer.py']] },
          { level: 'L3_advanced', title: 'mlflow_cnn_experiment.py', desc: '로컬 SQLite MLflow 백엔드로 파라미터·지표 자동 기록', output: 'MLflow Run 이력', links: [['l3', 'mlflow.py', 'chapters/ch06_classification_xai/L3_advanced/mlflow_cnn_experiment.py']] },
        ],
        abbr: [['CLI', 'Command-Line Interface'], ['MLflow', 'ML Experiment Tracking Platform']],
      });
    },
  });
})();
