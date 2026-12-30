"""ch04 Beginner: Residual skip connection & scaled dot-product self-attention."""

from __future__ import annotations

import numpy as np

from shared.env_config import print_report, seed_everything


def _softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    e = np.exp(x - np.max(x, axis=axis, keepdims=True))
    return e / e.sum(axis=axis, keepdims=True)


def run_beginner() -> dict:
    seed_everything(42)
    rng = np.random.default_rng(42)
    x = rng.normal(0.0, 1.0, size=(6, 16))
    w = rng.normal(0.0, 0.2, size=(16, 16))
    residual_out = x + np.maximum(0.0, x @ w)

    q = x @ rng.normal(0.0, 0.2, size=(16, 16))
    k = x @ rng.normal(0.0, 0.2, size=(16, 16))
    v = x @ rng.normal(0.0, 0.2, size=(16, 16))
    attn = _softmax((q @ k.T) / np.sqrt(16.0))
    attn_out = attn @ v

    return {
        "mode": "beginner",
        "residual_shape": list(residual_out.shape),
        "attn_out_shape": list(attn_out.shape),
        "attn_row_sum_max_err": round(float(np.max(np.abs(attn.sum(axis=-1) - 1.0))), 6),
    }


if __name__ == "__main__":
    print_report("ch04 Beginner", run_beginner())
