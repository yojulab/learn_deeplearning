"""Tests for ch01_classic_mlp_backprop_optimizers."""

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
    assert b["csv_samples"] == 160
    assert b["perceptron_xor_acc"] < 1.0
    assert b["mlp_xor_acc"] == 1.0
    assert e["max_grad_check_rel_err"] < 1e-4
    assert set(e["optimizers"].keys()) == {"sgd", "momentum", "nesterov", "adagrad", "rmsprop", "adam"}
    assert max(v["val_acc"] for v in e["optimizers"].values()) >= 0.85
    assert (REPO_ROOT / "data" / "outputs" / "ch01_optimizers.json").exists()
