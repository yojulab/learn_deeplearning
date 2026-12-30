"""Tests for ch04_modern_resconv_selfattention_tracking."""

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
    assert b["attn_row_sum_max_err"] < 1e-5
    assert e["dw_sep_conv_flops"] < e["std_conv_flops"]
    assert e["flops_reduction_ratio"] > 0.7
    assert e["mhsa_out_shape"] == [2, 12, 32]
    assert e["attn_sum_max_err"] < 1e-5
    assert e["tracker_records"] == 3
    assert (REPO_ROOT / "data" / "outputs" / "runs" / "ch04_metrics.jsonl").exists()
