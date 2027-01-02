(function () {
  const { h } = DECK;
  const { title, card, chip, abbr, codeLinkPill, diagramCard } = UI;

  DECK.slide({
    id: 'cover',
    part: 'opening',
    chap: '과정 표지',
    theme: 'night',
    dots: true,
    noChrome: true,
    title: '딥러닝 기초 & CNN 원리 (3 Parts · 6 Chapters)',
    notes: '메인 강의 웹 PPT 표지입니다. 좌우 방향키/Space로 이동하며 O키로 전체 목차를 열 수 있습니다. 모든 코드는 GitHub 링크로 연결했습니다.',
    build(el, A) {
      const tag = h('div', 'row abs', el);
      tag.style.cssText = 'left:110px;top:92px;gap:12px;flex-wrap:wrap';
      chip(tag, '3 Parts · 6 Chapters (32 Slides)', { bg: 'rgba(75,227,166,.16)', fg: '#4BE3A6' });
      chip(tag, 'NumPy · PyTorch · Grad-CAM · MLflow', { bg: 'rgba(47,107,255,.22)', fg: '#9DBBFF' });
      chip(tag, '초급자 맞춤 · 다이어그램 & 표 중심', { bg: 'rgba(124,92,255,.22)', fg: '#C7B8FF' });
      A(tag, 'fade', 0, { dur: 0.4 });

      const qrBox = h('div', 'row abs', el);
      qrBox.style.cssText = 'right:110px;top:170px;gap:18px';
      qrBox.innerHTML = `<a class="qr-slide-card" href="https://www.linkedin.com/in/oh-sanghun-5a5b11b9/" target="_blank" rel="noopener noreferrer">
          <img src="assets/qr_linkedin.svg" alt="LinkedIn QR 코드"><span>LinkedIn</span>
        </a>
        <a class="qr-slide-card" href="https://www.facebook.com/otter.oh" target="_blank" rel="noopener noreferrer">
          <img src="assets/qr_facebook.svg" alt="Facebook QR 코드"><span>Facebook</span>
        </a>`;
      A(qrBox, 'fade', 0.2, { dur: 0.42 });

      const hero = h('div', 'abs', el);
      hero.style.cssText = 'left:110px;top:215px;width:1280px';
      h('h1', 'h1', hero, '딥러닝 기초 &amp; CNN 원리:<br><span class="hl">퍼셉트론에서 Grad-CAM · MLflow까지</span>').style.cssText = 'font-size:56px;line-height:1.22';
      h('div', 'b1', hero, '제조 외관 결함(<code>normal</code>, <code>scratch</code>, <code>dent</code>, <code>stain</code>)과 MNIST 숫자 분류를 예제로 배우는 <b>Part 1(퍼셉트론·활성화)</b> · <b>Part 2(손실·역전파·PyTorch)</b> · <b>Part 3(CNN·XAI·MLflow)</b>').style.cssText = 'margin-top:26px;color:#AEB8D3;font-size:24px;line-height:1.58';
      A(hero, 'up', 0.12, { dur: 0.48 });

      const infoCard = card(el, { x: 110, y: 635, w: 1700, h: 270, pad: 28 });
      infoCard.innerHTML = `
        <div class="row" style="justify-content:space-between;align-items:center;gap:16px;flex-wrap:wrap">
          <div class="h4">빠른 시작 가이드 &amp; 저장소 핵심 링크</div>
          <div class="link-group">
            ${codeLinkPill('doc', '저장소 README', 'README.md')}
            ${codeLinkPill('doc', 'Docker 가이드', 'dockers/README.md')}
            ${codeLinkPill('py', 'shared/utils.py', 'shared/utils.py')}
            ${codeLinkPill('doc', '전체 교안 허브', 'docs/README.md')}
          </div>
        </div>
        <div class="mini-card-grid" style="grid-template-columns:repeat(3,1fr);margin-top:20px">
          <div class="mini-card"><strong>1. 수식보다 텐서·다이어그램 직관</strong><span>신경망의 입력→은닉→출력 모양과 기울기 흐름을 그림으로 먼저 이해합니다.</span></div>
          <div class="mini-card"><strong>2. 코드는 GitHub 링크로 열기</strong><span>각 챕터 마지막 장에서 <code>.ipynb</code> / <code>.py</code> 파일을 새 탭으로 바로 엽니다.</span></div>
          <div class="mini-card"><strong>3. 키보드 단축키</strong><span><code>→/Space</code> 다음 · <code>←</code> 이전 · <code>O</code> 전체 목차 · <code>P</code> 발표자 창</span></div>
        </div>`;
      A(infoCard, 'up', 0.25, { dur: 0.45 });

      abbr(el, [['MLP', 'Multi-Layer Perceptron'], ['CNN', 'Convolutional Neural Network'], ['XAI', 'eXplainable AI']], { noChrome: true });
    },
  });

  DECK.slide({
    id: 'e2e-architecture',
    part: 'opening',
    chap: '전체 파이프라인 지도',
    theme: 'white',
    title: '전체 아키텍처: 퍼셉트론에서 설명가능한 결함 분류기까지 (3 Parts)',
    notes: '원시 숫자·이미지 데이터가 Part 1, 2, 3을 거치며 학습 가능한 신경망, PyTorch 엔진, Grad-CAM XAI 및 MLflow 실험 이력으로 확장되는 흐름입니다.',
    build(el, A) {
      const T = title(el, 'SYSTEM OVERVIEW · END-TO-END LEARNING FLOW', '퍼셉트론에서 <span class="hb">설명가능한 CNN 분류기</span>까지 (3 Parts)', { y: 48 });
      A(T.t, 'up', 0, { dur: 0.4 });

      const diag = diagramCard(el, {
        x: 100, y: 202, w: 1720, h: 276, pad: 20,
        title: 'Part 1 → Part 2 → Part 3 학습 원리 확장 흐름',
        svg: UI.chainSvg([
          { badge: 'INPUT', title: '숫자 · 이미지 텐서', sub: '(B, C, H, W)', tone: 'slate' },
          { badge: 'PART 1', title: 'MLP & 활성화 함수', sub: 'Ch.01 ~ Ch.02', tone: 'blue' },
          { badge: 'PART 2', title: '역전파 & PyTorch 학습', sub: 'Ch.03 ~ Ch.04', tone: 'amber' },
          { badge: 'PART 3', title: 'CNN · Grad-CAM · MLflow', sub: 'Ch.05 ~ Ch.06', tone: 'violet' },
          { badge: 'OUTPUT', title: '검증된 결함 분류기', sub: 'F1 · 근거 히트맵 · Run 이력', tone: 'green' },
        ], { boxH: 118, gap: 50 }),
        boxH: 196,
      });
      A(diag, 'up', 0.08, { dur: 0.4 });

      const tblCard = card(el, { x: 100, y: 498, w: 1720, h: 402, pad: 24 });
      tblCard.innerHTML = `<div class="table-wrapper" tabindex="0" role="region" aria-label="파트별 입출력 및 핵심 역량 표">
        <table class="tbl">
          <thead>
            <tr><th scope="col" style="width:170px">파트</th><th scope="col" style="width:220px">챕터</th><th scope="col">출발 질문</th><th scope="col">핵심 구현</th><th scope="col">도달 결과</th></tr>
          </thead>
          <tbody>
            <tr><th scope="row">Part 1</th><td>Ch.01 · Ch.02</td><td>단층 XOR 한계 · Sigmoid 포화</td><td>NumPy MLP 순전파 · ReLU/Softmax</td><td>비선형 확률 출력 (학습·공간 구조 미해결 → Part 2·3)</td></tr>
            <tr><th scope="row">Part 2</th><td>Ch.03 · Ch.04</td><td>수치미분 비용 · 하드코딩 루프</td><td>연쇄법칙 역전파 · YAML · AMP</td><td>재현 PyTorch 엔진 (Flatten 공간 손실 → Part 3)</td></tr>
            <tr><th scope="row">Part 3</th><td>Ch.05 · Ch.06</td><td>2D 공간 손실 · 블랙박스 오분류</td><td>Conv2d/RF/DWConv · Grad-CAM · MLflow</td><td>근거 시각화·버전 감사 결함 분류기 완성</td></tr>
          </tbody>
        </table>
      </div>`;
      A(tblCard, 'up', 0.18, { dur: 0.42 });

      abbr(el, [['RF', 'Receptive Field (수용영역)'], ['AMP', 'Automatic Mixed Precision (자동 혼합 정밀도)']]);
    },
  });

  DECK.slide({
    id: 'master-curriculum',
    part: 'opening',
    chap: '3 Parts · 6 Chapters 편성표',
    theme: 'paper',
    title: '3 Parts · 6 Chapters 마스터 편성표 & GitHub 바로가기',
    notes: '각 챕터의 핵심 주제, 제조/비전 적용 사례, GitHub 교안과 코드 폴더를 한 표로 제공합니다.',
    build(el, A) {
      const T = title(el, 'CURRICULUM MAP · 3 PARTS · 6 CHAPTERS', '한눈에 보는 <span class="hl">6개 챕터</span> 마스터 편성표', { y: 46 });
      A(T.t, 'up', 0, { dur: 0.4 });

      const c = card(el, { x: 100, y: 196, w: 1720, h: 700, pad: 22 });
      c.innerHTML = `<div class="table-wrapper" tabindex="0" role="region" aria-label="6개 챕터 마스터 편성표">
        <table class="tbl tbl-sm">
          <thead>
            <tr>
              <th scope="col" style="width:120px">Part</th>
              <th scope="col" style="width:240px">챕터</th>
              <th scope="col">초급자 핵심 개념</th>
              <th scope="col" style="width:260px">제조·비전 적용 사례</th>
              <th scope="col" style="width:300px">바로가기</th>
            </tr>
          </thead>
          <tbody>
            <tr><th scope="row">Part 1</th><td><b>Ch.01</b> 퍼셉트론과 MLP</td><td>단층 XOR 한계 → 은닉층 MLP·Shape 검증</td><td>센서 임계치·정형 양불 판정</td><td><div class="link-group">${codeLinkPill('doc', '교안', 'docs/ch01_perceptron_mlp.md')}${codeLinkPill('ipynb', '코드', 'chapters/ch01_perceptron_mlp', true)}</div></td></tr>
            <tr><th scope="row">Part 1</th><td><b>Ch.02</b> 활성화 함수와 순전파</td><td>Sigmoid 포화/NaN → ReLU·Stable Softmax</td><td>다중 결함 확률·신뢰도 산출</td><td><div class="link-group">${codeLinkPill('doc', '교안', 'docs/ch02_activation_forward.md')}${codeLinkPill('ipynb', '코드', 'chapters/ch02_activation_forward', true)}</div></td></tr>
            <tr><th scope="row">Part 2</th><td><b>Ch.03</b> 손실·경사하강법·역전파</td><td>수치미분 한계 → CE·역전파·AdamW 가속</td><td>20층 기울기 소실·오판 비용</td><td><div class="link-group">${codeLinkPill('doc', '교안', 'docs/ch03_loss_backprop.md')}${codeLinkPill('ipynb', '코드', 'chapters/ch03_loss_backprop', true)}</div></td></tr>
            <tr><th scope="row">Part 2</th><td><b>Ch.04</b> PyTorch 기초와 MNIST</td><td>수동 루프 한계 → YAML·Resume·AMP</td><td>OCR 숫자 인식·장기 학습 복구</td><td><div class="link-group">${codeLinkPill('doc', '교안', 'docs/ch04_pytorch_mnist.md')}${codeLinkPill('ipynb', '코드', 'chapters/ch04_pytorch_mnist', true)}</div></td></tr>
            <tr><th scope="row">Part 3</th><td><b>Ch.05</b> CNN 핵심 연산 원리</td><td>MLP 공간 손실 → Conv2d·RF·DWConv</td><td>표면 결함 크기 맞춤·경량화</td><td><div class="link-group">${codeLinkPill('doc', '교안', 'docs/ch05_cnn_core.md')}${codeLinkPill('ipynb', '코드', 'chapters/ch05_cnn_core', true)}</div></td></tr>
            <tr><th scope="row">Part 3</th><td><b>Ch.06</b> 이미지 분류·XAI·MLflow</td><td>블랙박스 오분류 → F1·Grad-CAM·MLflow</td><td>품질 근거 설명·모델 버전 감사</td><td><div class="link-group">${codeLinkPill('doc', '교안', 'docs/ch06_classification_xai.md')}${codeLinkPill('ipynb', '코드', 'chapters/ch06_classification_xai', true)}</div></td></tr>
          </tbody>
        </table>
      </div>
      <div class="key-callout" style="position:relative;left:auto;right:auto;top:auto;margin-top:18px">
        <span class="kc-badge">파일 구성</span>
        <span>모든 챕터는 <b>L1_intro</b>(기초 <code>.ipynb</code> + <code>.py</code> 1:1 쌍 17개)와 <b>L2_practice / L3_advanced</b>(실무 모듈화 <code>.py</code>)로 구성되어 있습니다.</span>
      </div>`;
      A(c, 'up', 0.1, { dur: 0.42 });

      abbr(el, [['MSE', 'Mean Squared Error'], ['CE', 'Cross-Entropy'], ['FLOPs', 'Floating-Point Operations']]);
    },
  });
})();
