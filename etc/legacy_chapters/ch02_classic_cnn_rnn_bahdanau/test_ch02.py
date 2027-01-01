"""Tests for ch02_classic_cnn_rnn_bahdanau."""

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
    assert b["num_digit_images"] == 48
    assert b["conv_out_shape"] == [6, 6]
    assert abs(b["attention_sum"] - 1.0) < 1e-5
    assert e["pool_out_shape"] == [8, 8, 4, 4]
    assert e["receptive_field"] == 10
    assert e["gated_preserves_better"] is True
    assert abs(e["attention_sum"] - 1.0) < 1e-5
    assert (REPO_ROOT / "data" / "outputs" / "ch02_cnn_attention.png").exists()
