(function () {
  const { title, card, abbr, codeLinkPill, diagramCard } = UI;

  DECK.slide({
    id: 'closing-decision-matrix',
    part: 'closing',
    chap: '실전 치트시트',
    theme: 'paper',
    title: '초급자 실전 문제 해결 치트시트 (증상 → 기법 → GitHub 코드)',
    notes: '딥러닝 학습 중 막혔을 때 "증상 → 원인 진단 → 추천 기법 → 바로 열기 코드" 순서로 찾아볼 수 있는 한 장짜리 의사결정 표입니다.',
    build(el, A) {
      const T = title(el, 'CLOSING · QUICK CHEATSHEET', '학습 중 막혔을 때 바로 찾는 <span class="hl">딥러닝 치트시트</span>', { y: 46 });
      A(T.t, 'up', 0, { dur: 0.4 });

      const c = card(el, { x: 100, y: 196, w: 1720, h: 705, pad: 22 });
      c.innerHTML = `<div class="table-wrapper" tabindex="0" role="region" aria-label="증상별 딥러닝 문제 해결 치트시트 표">
        <table class="tbl tbl-sm">
          <thead>
            <tr>
              <th scope="col" style="width:310px">내가 겪은 현장 증상</th>
              <th scope="col" style="width:260px">추천 해결 기법</th>
              <th scope="col">왜 이걸 써야 할까요?</th>
              <th scope="col" style="width:260px">참고 코드 링크</th>
            </tr>
          </thead>
          <tbody>
            <tr><th scope="row">행렬 곱·XOR 분류 실패</th><td><b>MLP · 차원 검증기</b></td><td>단층 선형 한계 극복 + 입출력 shape 사전 차단 (값 분포는 별도 검증)</td><td>${codeLinkPill('l2', 'shape_validator', 'chapters/ch01_perceptron_mlp/L2_practice/shape_validator.py')}</td></tr>
            <tr><th scope="row">기울기 소실 · Softmax NaN</th><td><b>ReLU · max-shift Softmax</b></td><td>Sigmoid 포화/오버플로우 차단 (Dead ReLU·과신 보정 병행)</td><td>${codeLinkPill('l2', 'multiclass_predictor', 'chapters/ch02_activation_forward/L2_practice/multiclass_predictor.py')}</td></tr>
            <tr><th scope="row">역전파 기울기 버그·정체</th><td><b>Autograd · 기울기 로거</b></td><td>수치미분 O(P) 대체 + 20층 norm 추적 (AdamW 메모리 증가 주의)</td><td>${codeLinkPill('l2', 'gradient_logger', 'chapters/ch03_loss_backprop/L2_practice/gradient_vanishing_logger.py')}</td></tr>
            <tr><th scope="row">실험 재현 불가 · 학습 중단</th><td><b>YAML + 체크포인트</b></td><td>하드코딩 제거·Resume 복구 (2D 공간 손실 → CNN 전환 필요)</td><td>${codeLinkPill('l2', 'yaml_trainer', 'chapters/ch04_pytorch_mnist/L2_practice/yaml_trainer.py')}</td></tr>
            <tr><th scope="row">미세 결함 누락 · 연산 과다</th><td><b>RF 계산기 · DWConv</b></td><td>결함 크기 맞춤 RF 설계·MACs 절감 (ERF/Grad-CAM 실측 점검)</td><td>${codeLinkPill('l2', 'rf_calc', 'chapters/ch05_cnn_core/L2_practice/receptive_field_calc.py')}</td></tr>
            <tr><th scope="row">블랙박스 오분류 · 버전 혼선</th><td><b>Grad-CAM + MLflow</b></td><td>품질 납득용 근거 시각화·DB 감사 (SQLite → 운영 시 PostgreSQL)</td><td>${codeLinkPill('l2', 'gradcam_analyzer', 'chapters/ch06_classification_xai/L2_practice/gradcam_error_analyzer.py')}</td></tr>
          </tbody>
        </table>
      </div>`;
      A(c, 'up', 0.12, { dur: 0.42 });

      abbr(el, [['NaN', 'Not a Number (수치 오류)'], ['RF', 'Receptive Field (수용영역)'], ['XAI', 'eXplainable AI']]);
    },
  });

  DECK.slide({
    id: 'closing-next-steps',
    part: 'closing',
    chap: '다음 학습 로드맵',
    theme: 'night',
    dots: true,
    title: '딥러닝 기초 & CNN 원리 완주 요약 & 4단계 비전 AI 로드맵',
    notes: '전처리(learn_cv_preprocessing)와 딥러닝 기초 & CNN(learn_dl_cnn_core) 이후 객체 탐지·트래킹(learn_detection_tracking)과 경량화·MLOps(learn_optimization_mlops)로 이어지는 4단계 로드맵을 안내합니다.',
    build(el, A) {
      const T = title(el, 'CLOSING · NEXT LEARNING ROADMAP', '원리를 익혔으니, 이제 <span class="hl">탐지·트래킹·경량화·서빙</span>으로', { y: 48 });
      A(T.t, 'up', 0, { dur: 0.4 });

      const diag = diagramCard(el, {
        x: 100, y: 202, w: 1720, h: 268, pad: 20,
        title: 'AI 비전 엔지니어링 4단계 시리즈 로드맵',
        svg: UI.chainSvg([
          { badge: 'STEP 1', title: '이미지 전처리', sub: 'OpenCV · EDA · 증강', tone: 'teal' },
          { badge: '현재 완주', title: '딥러닝 기초 & CNN', sub: 'MLP · 역전파 · Grad-CAM', tone: 'green' },
          { badge: 'STEP 3', title: '탐지 & 트래킹', sub: '전이학습 · YOLO · ByteTrack', tone: 'violet' },
          { badge: 'STEP 4', title: '경량화 & MLOps', sub: '양자화 · ONNX · FastAPI', tone: 'amber' },
        ], { dark: true, boxH: 118, gap: 62 }),
        boxH: 188,
      });
      A(diag, 'up', 0.08, { dur: 0.4 });

      const tblCard = card(el, { x: 100, y: 492, w: 1720, h: 408, pad: 24 });
      tblCard.innerHTML = `<div class="table-wrapper" tabindex="0" role="region" aria-label="4단계 학습 저장소 로드맵 표">
        <table class="tbl">
          <thead>
            <tr><th scope="col" style="width:160px">단계</th><th scope="col" style="width:320px">저장소명</th><th scope="col">핵심 학습 내용</th><th scope="col" style="width:240px">GitHub 링크</th></tr>
          </thead>
          <tbody>
            <tr><th scope="row">STEP 1</th><td><b>learn_cv_preprocessing</b></td><td>OpenCV 색공간·기하·필터·컨투어·포맷 EDA·증강</td><td><a class="code-link-pill py" href="https://github.com/yojulab/learn_cv_preprocessing" target="_blank" rel="noopener noreferrer">📂 저장소 이동 ↗</a></td></tr>
            <tr><th scope="row">STEP 2</th><td><b>learn_dl_cnn_core</b></td><td>퍼셉트론·역전파·PyTorch MNIST·CNN·Grad-CAM (현재)</td><td><a class="code-link-pill l2" href="https://github.com/yojulab/learn_dl_cnn_core" target="_blank" rel="noopener noreferrer">📂 현재 저장소 ↗</a></td></tr>
            <tr><th scope="row">STEP 3</th><td><b>learn_detection_tracking</b></td><td>ResNet/ViT 전이학습·IoU/NMS/mAP·YOLO·SORT/ByteTrack</td><td><a class="code-link-pill py" href="https://github.com/yojulab/learn_detection_tracking" target="_blank" rel="noopener noreferrer">📂 저장소 이동 ↗</a></td></tr>
            <tr><th scope="row">STEP 4</th><td><b>learn_optimization_mlops</b></td><td>Optimizer·AMP·프루닝·양자화·ONNX·FastAPI 서빙</td><td><a class="code-link-pill ipynb" href="https://github.com/yojulab/learn_optimization_mlops" target="_blank" rel="noopener noreferrer">📂 저장소 이동 ↗</a></td></tr>
          </tbody>
        </table>
      </div>`;
      A(tblCard, 'up', 0.16, { dur: 0.42 });

      abbr(el, [['CNN', 'Convolutional Neural Network'], ['ONNX', 'Open Neural Network Exchange'], ['MLOps', 'Machine Learning Operations']]);
    },
  });
})();
