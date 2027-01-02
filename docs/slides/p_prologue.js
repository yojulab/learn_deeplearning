(function () {
  const { h } = DECK;
  const { title, card, chip, abbr, codeLinkPill, diagramCard } = UI;

  const REPO_URL = 'https://github.com/yojulab/learn_dl_cnn_core';

  DECK.part('prologue', 'Prologue · 입문 오리엔테이션 (4장)', '#2F6BFF');

  DECK.slide({
    id: 'prologue-profile',
    part: 'prologue',
    chap: '강사 소개 & 과정 안내',
    theme: 'paper',
    title: "Let's AX. — 오상훈 대표 프로필 & 초급자 수강 가이드",
    notes: '강사 소개와 함께 Python·NumPy 기초만 알고 있어도 퍼셉트론부터 CNN·Grad-CAM·MLflow까지 차근차근 따라올 수 있도록 설계된 과정을 안내합니다.',
    build(el, A) {
      const T = title(el, "LET'S AX. · DEEP LEARNING & CNN ORIENTATION", '오상훈 대표 <span class="hb">프로필 &amp; 초급자 수강 가이드</span>', { y: 44 });
      A(T.t, 'up', 0, { dur: 0.4 });

      const left = card(el, { x: 100, y: 185, w: 500, h: 735, pad: 18 });
      left.innerHTML = `<div style="width:100%;height:100%;display:flex;align-items:center;justify-content:center;background:#F6EFE4;border-radius:18px;overflow:hidden;border:1.5px solid var(--ln)">
        <img src="assets/profile_ohsanghun.jpg" alt="오상훈 대표 프로필 이미지" style="width:100%;height:100%;object-fit:contain;display:block">
      </div>`;
      A(left, 'up', 0.1, { dur: 0.42 });

      const right = card(el, { x: 630, y: 185, w: 1190, h: 735, pad: 26 });
      right.innerHTML = `
        <div style="display:flex;justify-content:space-between;align-items:center;gap:18px;padding-bottom:16px;border-bottom:1.5px solid var(--ln);flex-wrap:wrap">
          <div>
            <div class="link-group">
              <span class="chip" style="background:var(--blue-l);color:var(--blue-d)">Tech-driven Business Architect</span>
              ${codeLinkPill('doc', 'GitHub 저장소', REPO_URL)}
              ${codeLinkPill('doc', 'Docker 가이드', 'dockers/README.md')}
            </div>
            <div class="h3" style="margin-top:10px">오상훈 대표 <span class="b2" style="font-weight:600">· 22년 차 SI 아키텍트 &amp; AI 실전 강사</span></div>
          </div>
          <div style="display:flex;gap:12px;flex:none">
            <a href="https://www.linkedin.com/in/oh-sanghun-5a5b11b9/" target="_blank" rel="noopener noreferrer" style="text-decoration:none;color:inherit;background:#F6F8FC;border:1.5px solid var(--ln);border-radius:14px;padding:8px 12px;text-align:center">
              <img src="assets/qr_linkedin.svg" alt="LinkedIn QR 코드" style="width:88px;height:88px;display:block;margin:0 auto">
              <div class="cap" style="margin-top:4px;font-size:14px;color:var(--blue-d)">LinkedIn</div>
            </a>
            <a href="https://www.facebook.com/otter.oh" target="_blank" rel="noopener noreferrer" style="text-decoration:none;color:inherit;background:#F6F8FC;border:1.5px solid var(--ln);border-radius:14px;padding:8px 12px;text-align:center">
              <img src="assets/qr_facebook.svg" alt="Facebook QR 코드" style="width:88px;height:88px;display:block;margin:0 auto">
              <div class="cap" style="margin-top:4px;font-size:14px;color:var(--blue-d)">Facebook</div>
            </a>
          </div>
        </div>
        <div class="h4" style="margin:14px 0 10px">주요 경력 &amp; 이 웹 PPT의 3가지 특징</div>
        <div class="table-wrapper" tabindex="0" role="region" aria-label="강사 경력 및 강의 특징 표">
          <table class="tbl tbl-sm">
            <thead><tr><th scope="col" style="width:220px">구분</th><th scope="col">핵심 내용</th></tr></thead>
            <tbody>
              <tr><th scope="row">엔터프라이즈 SI</th><td>22년 차 대형 SI 프로젝트 리드 (Samsung, SK, LG 등) 및 아키텍처 설계</td></tr>
              <tr><th scope="row">실전 교육 PM</th><td>AI 전문 교육 PM · 누적 <b>7,000시간+</b> 강의 및 기업 AX 컨설팅</td></tr>
              <tr><th scope="row">선수 지식</th><td><b>Python 기초</b> · <b>NumPy 배열 기초</b> (수식 유도보다 직관·텐서 모양 중심)</td></tr>
              <tr><th scope="row">PPT 구성 원칙</th><td><b>다이어그램 · 비교표</b> 중심 · 긴 코드 대신 <b>GitHub 바로가기 링크</b> 연결</td></tr>
              <tr><th scope="row">실행 환경</th><td>Docker / Colab / CPU 로컬 어디서나 <code>--dry-run</code> 스모크 실행 지원</td></tr>
            </tbody>
          </table>
        </div>`;
      A(right, 'up', 0.18, { dur: 0.42 });

      abbr(el, [['AX', 'AI Transformation'], ['SI', 'System Integration'], ['PM', 'Project Manager']]);
    },
  });

  DECK.slide({
    id: 'prologue-why-dl',
    part: 'prologue',
    chap: '왜 원리가 먼저인가?',
    theme: 'night',
    dots: true,
    title: '원리 없는 블랙박스 모델 = 원인 모를 오분류 사고 (단축키 A로 공개)',
    notes: '모델 코드만 복사해서 실행하면 Shape 불일치, 기울기 소실, Softmax 오버플로우, 오분류 원인을 설명하지 못합니다. A 키 또는 버튼 클릭으로 핵심 문구를 공개합니다.',
    build(el, A) {
      const box = h('div', 'abs', el);
      box.style.cssText = 'left:80px;top:210px;width:1760px;text-align:center';
      chip(box, 'PRESS [A] TO REVEAL', { bg: 'rgba(75,227,166,.16)', fg: '#4BE3A6' });

      const eq = h('div', 'prob-eq', box,
        '<span>원리 없는 딥러닝</span>' +
        '<span class="prob-op-wrap"><span class="prob-op-top">현장 결함 투입</span><span class="prob-op">=</span></span>' +
        '<button type="button" class="prob-reveal" data-revealed="false" aria-pressed="false" aria-label="핵심 결과 공개 토글"><span class="prob-word">원인 불명 오분류 · 학습 붕괴</span><span class="prob-mask">? (Press A)</span></button>');
      const btn = eq.querySelector('.prob-reveal');
      btn.addEventListener('click', () => {
        const nextState = btn.getAttribute('data-revealed') !== 'true';
        btn.setAttribute('data-revealed', String(nextState));
        btn.setAttribute('aria-pressed', String(nextState));
      });

      h('div', 'b1', box, '손실 정체·오분류 시 <b>XOR 한계 · 기울기 소실 · 공간 손실 · Grad-CAM</b>을 봐야 원인을 고칩니다.<br>각 기술의 <b>사용 이유 → 이전 한계 해결 → 남은 주의점</b> 순서로 끝까지 연결합니다.').style.cssText = 'margin-top:46px;color:#AEB8D3;line-height:1.6';
      A(box, 'up', 0.08, { dur: 0.42 });

      abbr(el, [['CNN', 'Convolutional Neural Network'], ['XAI', 'eXplainable AI (설명가능 AI)'], ['ML', 'Machine Learning']]);
    },
  });

  DECK.slide({
    id: 'prologue-principles',
    part: 'prologue',
    chap: '4대 학습·안전 원칙',
    theme: 'paper',
    title: '초급자가 꼭 지키는 딥러닝 학습 & 디버깅 4대 원칙',
    notes: '딥러닝 입문자가 가장 자주 겪는 4가지 오류(차원 불일치, 기울기 미검증, 재현성 붕괴, 설명 불가)를 4대 원칙으로 정리했습니다.',
    build(el, A) {
      const T = title(el, 'PROLOGUE · 4 CORE PRINCIPLES', '초급자가 꼭 지키는 <span class="hl">딥러닝 학습 4대 원칙</span>', { y: 48 });
      A(T.t, 'up', 0, { dur: 0.4 });

      const diag = diagramCard(el, {
        x: 100, y: 202, w: 1720, h: 230, pad: 18,
        svg: UI.chainSvg([
          { badge: '원칙 1', title: 'Shape 먼저 검증', sub: '행렬·텐서 차원 확인', tone: 'blue' },
          { badge: '원칙 2', title: '기울기·안정성 점검', sub: '수치미분 · Softmax 보정', tone: 'green' },
          { badge: '원칙 3', title: '시드 · 설정 분리', sub: 'YAML · 체크포인트 재현', tone: 'amber' },
          { badge: '원칙 4', title: '지표 + XAI + 추적', sub: 'F1 · Grad-CAM · MLflow', tone: 'violet' },
        ], { boxH: 112, gap: 60 }),
        boxH: 192,
      });
      A(diag, 'up', 0.08, { dur: 0.4 });

      const tblCard = card(el, { x: 100, y: 452, w: 1720, h: 448, pad: 24 });
      tblCard.innerHTML = `<div class="table-wrapper" tabindex="0" role="region" aria-label="딥러닝 학습 4대 원칙 비교표">
        <table class="tbl">
          <thead>
            <tr><th scope="col" style="width:240px">원칙</th><th scope="col" style="width:360px">자주 하는 실수</th><th scope="col">안전한 해결 습관</th><th scope="col" style="width:210px">관련 챕터</th></tr>
          </thead>
          <tbody>
            <tr><th scope="row">1. Shape 먼저 검증</th><td><code>matmul</code>·<code>Conv2d</code> 차원 불일치(브로드캐스팅 은폐 버그)</td><td>입력 <code>(B,C,H,W)</code>·출력 shape 계약 검증 (한계: 값 분포는 별도 점검)</td><td>Ch.01 · Ch.04 · Ch.05</td></tr>
            <tr><th scope="row">2. 기울기·수치 안정성</th><td>Sigmoid 포화 기울기 소실·Softmax <code>exp()</code> NaN 방치</td><td>ReLU/max-shift Softmax·Autograd 대조 (한계: Dead ReLU 주의)</td><td>Ch.02 · Ch.03</td></tr>
            <tr><th scope="row">3. 시드·설정 재현성</th><td>하이퍼파라미터 하드코딩·학습 중단 시 처음부터 재시작</td><td><code>set_seed()</code>·YAML 분리·Resume (한계: 팀 동시 쓰기는 DB 필요)</td><td>Ch.04 · 공통</td></tr>
            <tr><th scope="row">4. 지표·XAI·추적</th><td>불균형 공정에서 Accuracy 착시·블랙박스 오분류 원인 불명</td><td>Macro-F1·Grad-CAM·MLflow 기록 (한계: 저해상도 뭉개짐 주의)</td><td>Ch.06</td></tr>
          </tbody>
        </table>
      </div>`;
      A(tblCard, 'up', 0.16, { dur: 0.42 });

      abbr(el, [['YAML', 'YAML Ain\'t Markup Language (설정 파일)'], ['F1', 'Precision과 Recall의 조화평균'], ['XAI', 'eXplainable AI']]);
    },
  });

  DECK.slide({
    id: 'prologue-samples',
    part: 'prologue',
    chap: '공유 모듈 & 합성 데이터',
    theme: 'white',
    title: '외부 다운로드 없이 즉시 실행하는 shared/ 모듈과 합성 데이터셋',
    notes: '대용량 MNIST나 외부 결함 사진을 받지 않아도 shared/utils.py의 합성 데이터 생성기와 data/ 자산으로 모든 챕터를 CPU에서 빠르게 검증할 수 있습니다.',
    build(el, A) {
      const T = title(el, 'PROLOGUE · SHARED MODULES & DATA', '외부 파일 없이 즉시 실행되는 <span class="hb">공유 모듈 &amp; 합성 데이터</span>', { y: 48 });
      A(T.t, 'up', 0, { dur: 0.4 });

      const left = diagramCard(el, {
        x: 100, y: 206, w: 760, h: 618, pad: 22,
        title: 'shared/ 모듈 & 데이터 공급 구조',
        badge: 'CPU 즉시 실행',
        badgeBg: '#D5F2E6',
        badgeFg: '#0B8A5F',
        svg: UI.branchSvg({
          source: { title: 'shared/ & data/', sub: '재현성 · 오프라인 안전', tone: 'slate' },
          rowH: 98,
          rowGap: 24,
          curveW: 54,
          branches: [
            { title: '시드·디바이스 설정', sub: 'config.py · env_config.py', tone: 'blue' },
            { title: '합성 MNIST · 결함 데이터', sub: 'utils.py (4클래스 외관)', tone: 'amber' },
            { title: '분류 평가 지표 유틸', sub: 'metrics.py (F1 · 혼동행렬)', tone: 'teal' },
            { title: '정형·이미지·시퀀스 자산', sub: 'data/tabular · data/images', tone: 'violet' },
          ],
          ariaLabel: 'shared 모듈과 data 자산 공급 분기 다이어그램',
        }),
        boxH: 520,
      });
      A(left, 'up', 0.1, { dur: 0.42 });

      const right = card(el, { x: 886, y: 206, w: 934, h: 618, pad: 24 });
      right.innerHTML = `
        <div class="row" style="justify-content:space-between;align-items:center;margin-bottom:12px;flex-wrap:wrap;gap:8px">
          <div class="h4">핵심 공통 모듈 &amp; 데이터셋</div>
          <div class="link-group">
            ${codeLinkPill('py', 'shared/utils.py', 'shared/utils.py')}
            ${codeLinkPill('doc', 'shared/README.md', 'shared/README.md')}
          </div>
        </div>
        <div class="table-wrapper" tabindex="0" role="region" aria-label="공유 모듈 및 데이터 자산 표">
          <table class="tbl tbl-sm">
            <thead><tr><th scope="col">파일 / 경로</th><th scope="col">역할</th><th scope="col">주요 사용 챕터</th></tr></thead>
            <tbody>
              <tr><th scope="row">shared/config.py</th><td>전역 기본 하이퍼파라미터·경로 상수</td><td>Ch.01 ~ Ch.06</td></tr>
              <tr><th scope="row">shared/env_config.py</th><td><code>.env</code> 환경변수·디바이스 설정</td><td>Ch.04 ~ Ch.06</td></tr>
              <tr><th scope="row">shared/utils.py</th><td><code>set_seed</code>, <code>get_device</code>, 합성 MNIST/결함 생성</td><td>Ch.01 ~ Ch.06</td></tr>
              <tr><th scope="row">shared/metrics.py</th><td>Accuracy, Macro-F1, 혼동행렬 계산</td><td>Ch.06</td></tr>
              <tr><th scope="row">data/tabular/*.csv</th><td><code>xor_and_spiral.csv</code> 등 기초 분류 데이터</td><td>Ch.01 ~ Ch.03</td></tr>
              <tr><th scope="row">data/images/*</th><td><code>micro_digits_8x8.npz</code>, 외관·숫자 샘플</td><td>Ch.04 ~ Ch.06</td></tr>
            </tbody>
          </table>
        </div>`;
      A(right, 'up', 0.18, { dur: 0.42 });

      const kc = h('div', 'key-callout', el, `<span class="kc-badge">주의·다음 단계</span><span>합성 결함은 실공정 조명 편차·극단 불균형을 다 모사하지 못합니다. 원리 검증 후 <b>현장 데이터 재평가</b>를 전제로 본편을 시작하세요.</span>`);
      A(kc, 'up', 0.28, { dur: 0.4 });

      abbr(el, [['MNIST', 'Modified National Institute of Standards and Technology'], ['CLI', 'Command-Line Interface']]);
    },
  });
})();
