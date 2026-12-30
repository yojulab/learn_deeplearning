"""ch04 Beginner: Residual skip connection & scaled dot-product self-attention."""

from __future__ import annotations

import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import numpy as np

from shared.env_config import print_report, seed_everything
from shared.lecture_data import load_sensor_seq_attention


def _softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    e = np.exp(x - np.max(x, axis=axis, keepdims=True))
    return e / e.sum(axis=axis, keepdims=True)


def run_beginner() -> dict:
    seed_everything(42)
    rng = np.random.default_rng(42)
    payload = load_sensor_seq_attention()
    x = np.asarray(payload["samples"][0]["sequence"][:8], dtype=np.float64)
    d = x.shape[-1]
    w = rng.normal(0.0, 0.2, size=(d, d))
    residual_out = x + np.maximum(0.0, x @ w)

    q = x @ rng.normal(0.0, 0.2, size=(d, d))
    k = x @ rng.normal(0.0, 0.2, size=(d, d))
    v = x @ rng.normal(0.0, 0.2, size=(d, d))
    attn = _softmax((q @ k.T) / np.sqrt(float(d)))
    attn_out = attn @ v

    return {
        "mode": "beginner",
        "residual_shape": list(residual_out.shape),
        "attn_out_shape": list(attn_out.shape),
        "attn_row_sum_max_err": round(float(np.max(np.abs(attn.sum(axis=-1) - 1.0))), 6),
    }


if __name__ == "__main__":
    print_report("ch04 Beginner", run_beginner())
