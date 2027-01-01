"""Book 1 (learn_dl_cnn_core / learn_deeplearning) Definition of Done (DoD) 자동 검증 테스트."""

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
