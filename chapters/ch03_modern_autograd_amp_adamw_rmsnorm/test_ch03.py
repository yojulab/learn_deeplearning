"""Tests for ch03_modern_autograd_amp_adamw_rmsnorm."""

from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

CH_DIR = Path(__file__).resolve().parent
REPO_ROOT = CH_DIR.parents[1]


def _load(name: str):
    spec = spec_from_file_location(name, CH_DIR / f"{name}.py")
    assert spec and spec.loader
    mod = module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_beginner_and_expert():
    b = _load("01_beginner").run_beginner()
    e = _load("02_expert").run_expert()
    assert b["autograd_y"] == 4.0
    assert b["grad_a"] == -3.0
    assert b["grad_b"] == 2.0
    assert e["module_linear_params"] > 0
    assert 0.0 <= e["drop_path_kept_ratio"] <= 1.0
    assert e["amp"]["normal_overflow"] is False
    assert e["amp"]["huge_overflow_caught"] is True
    assert e["adamw_final_mse"] < e["adamw_init_mse"]
    assert abs(e["norms"]["rmsnorm_rms_mean"] - 1.0) < 1e-3
    assert (REPO_ROOT / "data" / "outputs" / "ch03_modern_train.json").exists()
