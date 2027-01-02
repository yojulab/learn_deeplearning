"""Book 1 (learn_dl_cnn_core) Definition of Done (DoD) 자동 검증 테스트."""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

from shared import (
    compute_classification_metrics,
    get_device,
    make_surface_defect_dataset,
    make_synthetic_mnist,
    set_seed,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
CHAPTERS_DIR = REPO_ROOT / "chapters"
DOCS_DIR = REPO_ROOT / "docs"
LINK_RE = re.compile(r"\[[^\]]+\]\(([^)]+)\)")
MERMAID_BLOCK_RE = re.compile(r"```mermaid\s*(.*?)```", re.DOTALL)


def test_shared_utilities_and_synthetic_data() -> None:
    """shared 모듈의 시드 고정, 디바이스 선택, 합성 데이터셋 및 지표 계산을 검증합니다."""
    set_seed(42)
    device = get_device("cpu")
    assert device.type == "cpu"

    imgs, labels = make_synthetic_mnist(n_samples=40, image_size=28, seed=42)
    assert imgs.shape == (40, 1, 28, 28)
    assert labels.shape == (40,)

    d_imgs, d_labels, names = make_surface_defect_dataset(n_samples=32, image_size=32, seed=42)
    assert d_imgs.shape == (32, 3, 32, 32)
    assert d_labels.shape == (32,)
    assert names == ["normal", "scratch", "dent", "stain"]

    metrics = compute_classification_metrics([0, 1, 2, 3, 0, 1], [0, 1, 2, 2, 0, 1], class_names=names)
    assert 0.0 <= metrics["accuracy"] <= 1.0
    assert 0.0 <= metrics["macro_f1"] <= 1.0
    assert len(metrics["confusion_matrix"]) == 4


def test_l1_intro_notebooks_one_to_one() -> None:
    """모든 L1_intro/*.py에 대응하는 .ipynb가 1:1 존재하고 L2/L3에는 .ipynb가 없어야 합니다."""
    l1_scripts = sorted(CHAPTERS_DIR.glob("ch*/L1_intro/*.py"))
    assert len(l1_scripts) == 17, f"Expected 17 L1_intro scripts, found {len(l1_scripts)}"
    for py_path in l1_scripts:
        assert py_path.with_suffix(".ipynb").exists(), f"Missing Jupytext notebook: {py_path}"

    for level in ("L2_practice", "L3_advanced"):
        unexpected = list(CHAPTERS_DIR.glob(f"ch*/{level}/*.ipynb"))
        assert not unexpected, f"Unexpected notebooks inside {level}: {unexpected}"


def test_all_chapter_and_subchapter_readmes_have_diagrams_and_tables() -> None:
    """허브·모든 챕터·모든 하위 챕터 README가 존재하고 Mermaid 다이어그램과 표를 포함하는지 검증합니다."""
    required_readmes = [
        REPO_ROOT / "README.md",
        CHAPTERS_DIR / "README.md",
        DOCS_DIR / "README.md",
        REPO_ROOT / "shared" / "README.md",
    ]
    for ch_dir in sorted(CHAPTERS_DIR.glob("ch*")):
        if not ch_dir.is_dir():
            continue
        required_readmes.append(ch_dir / "README.md")
        for sub_dir in sorted(ch_dir.iterdir()):
            if sub_dir.is_dir() and sub_dir.name.startswith("L"):
                required_readmes.append(sub_dir / "README.md")

    assert len(required_readmes) == 26, f"Expected 26 READMEs, found {len(required_readmes)}"
    errors: list[str] = []
    for path in required_readmes:
        if not path.exists():
            errors.append(f"MISSING: {path.relative_to(REPO_ROOT)}")
            continue
        text = path.read_text(encoding="utf-8")
        blocks = MERMAID_BLOCK_RE.findall(text)
        if not blocks:
            errors.append(f"NO MERMAID: {path.relative_to(REPO_ROOT)}")
        for blk in blocks:
            if "<br" in blk.lower() or "<b>" in blk.lower():
                errors.append(f"HTML IN MERMAID: {path.relative_to(REPO_ROOT)}")
        if "| :---" not in text and "| :---:" not in text and "|---" not in text:
            errors.append(f"NO TABLE: {path.relative_to(REPO_ROOT)}")

    assert not errors, "README diagram/table check failed:\n" + "\n".join(errors)


def test_docs_and_readme_no_broken_relative_links() -> None:
    """저장소 내 모든 핵심 Markdown 문서의 깨진 내부 상대 경로 링크가 0건인지 검증합니다."""
    md_files = [
        REPO_ROOT / "README.md",
        REPO_ROOT / "data" / "README.md",
        REPO_ROOT / "etc" / "README.md",
        REPO_ROOT / "shared" / "README.md",
        *sorted(DOCS_DIR.glob("*.md")),
        *sorted(CHAPTERS_DIR.rglob("*.md")),
    ]
    md_files = [p for p in md_files if p.exists()]
    assert len(md_files) >= 34, f"Expected >=34 markdown files, found {len(md_files)}"

    broken: list[str] = []
    for md_path in md_files:
        text = md_path.read_text(encoding="utf-8")
        for match in LINK_RE.finditer(text):
            target = match.group(1).strip()
            if target.startswith(("http://", "https://", "mailto:", "#")):
                continue
            target_no_anchor = target.split("#", 1)[0]
            if not target_no_anchor:
                continue
            resolved = (md_path.parent / target_no_anchor).resolve()
            if not resolved.exists():
                broken.append(f"{md_path.relative_to(REPO_ROOT)} -> {target}")

    assert not broken, "Broken relative links found:\n" + "\n".join(broken)


def test_smoke_chapter_scripts() -> None:
    """대표 챕터 스크립트들이 --epochs 1 --dry-run으로 Exit Code 0 종료하는지 검증합니다."""
    scripts = [
        "chapters/ch01_perceptron_mlp/L2_practice/shape_validator.py",
        "chapters/ch02_activation_forward/L2_practice/activation_benchmark.py",
        "chapters/ch03_loss_backprop/L2_practice/autograd_verifier.py",
        "chapters/ch04_pytorch_mnist/L2_practice/yaml_trainer.py",
        "chapters/ch05_cnn_core/L2_practice/receptive_field_calc.py",
        "chapters/ch06_classification_xai/L2_practice/gradcam_error_analyzer.py",
    ]
    for rel in scripts:
        proc = subprocess.run(
            [sys.executable, str(REPO_ROOT / rel), "--epochs", "1", "--dry-run"],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            timeout=60,
        )
        assert proc.returncode == 0, f"Smoke failed for {rel}:\n{proc.stderr}\n{proc.stdout}"


def test_web_ppt_and_workflows_dod() -> None:
    """GitHub Pages 웹 PPT, 순수 SVG 대시보드, 워크플로우, 라벨 및 링크 무결성을 검증합니다."""
    required_files = [
        REPO_ROOT / ".github" / "workflows" / "ci.yml",
        REPO_ROOT / ".github" / "workflows" / "pages.yml",
        DOCS_DIR / ".nojekyll",
        DOCS_DIR / "index.html",
        DOCS_DIR / "prologue.html",
        DOCS_DIR / "lecture.html",
        DOCS_DIR / "presenter.html",
        DOCS_DIR / "engine.js",
        DOCS_DIR / "ui.js",
        DOCS_DIR / "deck.css",
        DOCS_DIR / "slides" / "00_manifest.js",
        DOCS_DIR / "slides" / "p_prologue.js",
        DOCS_DIR / "slides" / "s0_opening.js",
        DOCS_DIR / "slides" / "s1_part1.js",
        DOCS_DIR / "slides" / "s2_part2.js",
        DOCS_DIR / "slides" / "s3_part3.js",
        DOCS_DIR / "slides" / "s4_closing.js",
        DOCS_DIR / "viz" / "ch01_perceptron_mlp.html",
        DOCS_DIR / "viz" / "ch02_activation_forward.html",
        DOCS_DIR / "viz" / "ch03_loss_backprop.html",
        DOCS_DIR / "viz" / "ch04_pytorch_mnist.html",
        DOCS_DIR / "viz" / "ch05_cnn_core.html",
        DOCS_DIR / "viz" / "ch06_classification_xai.html",
    ]
    missing = [str(p.relative_to(REPO_ROOT)) for p in required_files if not p.exists()]
    assert not missing, f"Missing Web PPT / workflow files: {missing}"

    # 1. Workflows must NOT reference develop branch
    for wf in sorted((REPO_ROOT / ".github" / "workflows").glob("*.yml")):
        wf_text = wf.read_text(encoding="utf-8")
        assert "develop" not in wf_text, (
            f"Forbidden 'develop' branch reference in {wf.relative_to(REPO_ROOT)}"
        )

    # 2. Zero Book N labels across Web PPT, workflows, and hub READMEs
    book_label_re = re.compile(r"\bbook\s*[0-9]+\b", re.IGNORECASE)
    scan_targets = [
        REPO_ROOT / "README.md",
        DOCS_DIR / "README.md",
        *sorted((REPO_ROOT / ".github" / "workflows").glob("*.yml")),
        *sorted(DOCS_DIR.glob("*.html")),
        *sorted(DOCS_DIR.glob("*.css")),
        *sorted(DOCS_DIR.glob("*.js")),
        *sorted((DOCS_DIR / "slides").glob("*.js")),
        *sorted((DOCS_DIR / "viz").glob("*.html")),
    ]
    forbidden_hits: list[str] = []
    for path in scan_targets:
        text = path.read_text(encoding="utf-8")
        if book_label_re.search(text):
            forbidden_hits.append(f"BOOK_LABEL: {path.relative_to(REPO_ROOT)}")

    # 3. Zero cartoons, exercises, mermaid HTML/CDN, foreignObject in Web PPT assets
    web_targets = [
        *sorted(DOCS_DIR.glob("*.html")),
        *sorted(DOCS_DIR.glob("*.js")),
        *sorted((DOCS_DIR / "slides").glob("*.js")),
        *sorted((DOCS_DIR / "viz").glob("*.html")),
    ]
    banned_tokens = (
        "카툰",
        "cartoon",
        "실습 미션",
        "모범 답안",
        "buildLabSlide",
        'class="mermaid"',
        "<foreignObject",
        "cdn.jsdelivr.net/npm/mermaid",
    )
    for path in web_targets:
        text = path.read_text(encoding="utf-8")
        low = text.lower()
        for tok in banned_tokens:
            if tok.lower() in low:
                forbidden_hits.append(f"BANNED({tok}): {path.relative_to(REPO_ROOT)}")

    assert not forbidden_hits, "Forbidden content found:\n" + "\n".join(forbidden_hits)

    # 4. Inline SVG in every viz/*.html
    for viz_path in sorted((DOCS_DIR / "viz").glob("*.html")):
        viz_text = viz_path.read_text(encoding="utf-8")
        assert "<svg" in viz_text, f"Missing inline <svg> in {viz_path.relative_to(REPO_ROOT)}"

    # 5. Verify GitHub repo paths and local asset/viz/doc links in slides & viz HTML
    gh_prefix = "https://github.com/yojulab/learn_dl_cnn_core/"
    gh_url_re = re.compile(r"https://github\.com/yojulab/learn_dl_cnn_core/(?:blob|tree)/main/([A-Za-z0-9_./-]+)")
    pill_re = re.compile(r"codeLinkPill\([^,]+,\s*[^,]+,\s*'([^']+)'")
    href_re = re.compile(r'(?:href|src)="(?!https?://|mailto:|data:|#)([^"#]+)')

    broken_refs: list[str] = []
    for path in [
        *sorted(DOCS_DIR.glob("*.html")),
        *sorted((DOCS_DIR / "slides").glob("*.js")),
        *sorted((DOCS_DIR / "viz").glob("*.html")),
    ]:
        text = path.read_text(encoding="utf-8")
        for m in gh_url_re.finditer(text):
            rel = m.group(1)
            if not (REPO_ROOT / rel).exists():
                broken_refs.append(f"{path.relative_to(REPO_ROOT)} -> GH:{rel}")
        for m in pill_re.finditer(text):
            rel = m.group(1)
            if rel.startswith(("http://", "https://")):
                continue
            if rel.startswith("viz/"):
                if not (DOCS_DIR / rel).exists():
                    broken_refs.append(f"{path.relative_to(REPO_ROOT)} -> VIZ:{rel}")
            elif not (REPO_ROOT / rel).exists():
                broken_refs.append(f"{path.relative_to(REPO_ROOT)} -> REPO:{rel}")
        for m in href_re.finditer(text):
            rel = m.group(1)
            if rel.startswith("${") or gh_prefix in rel:
                continue
            base_dir = DOCS_DIR if path.parent.name == "slides" else path.parent
            if not (base_dir / rel).resolve().exists():
                broken_refs.append(f"{path.relative_to(REPO_ROOT)} -> LOCAL:{rel}")

    assert not broken_refs, "Broken Web PPT references:\n" + "\n".join(broken_refs)
