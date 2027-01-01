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


def test_docs_and_readme_no_broken_relative_links() -> None:
    """README.md와 docs/ch01~ch06.md 내 깨진 내부 상대 경로 링크가 0건인지 검증합니다."""
    md_files = [REPO_ROOT / "README.md", *sorted(DOCS_DIR.glob("ch*.md"))]
    assert len(md_files) == 7, f"Expected README + 6 chapter docs, found {len(md_files)}"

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
