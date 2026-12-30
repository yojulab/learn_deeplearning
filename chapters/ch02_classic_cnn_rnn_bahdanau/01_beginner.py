"""ch02 Beginner: Minimal 2D convolution, max pooling, and Bahdanau attention weights."""

from __future__ import annotations

import numpy as np

from shared.env_config import print_report, seed_everything


def _softmax(x: np.ndarray) -> np.ndarray:
    e = np.exp(x - np.max(x))
    return e / e.sum()


def run_beginner() -> dict:
    seed_everything(42)
    rng = np.random.default_rng(42)
    img = rng.normal(size=(8, 8))
    kernel = np.array([[1, 0, -1], [1, 0, -1], [1, 0, -1]], dtype=np.float64)
    out = np.zeros((6, 6))
    for i in range(6):
        for j in range(6):
            out[i, j] = np.sum(img[i : i + 3, j : j + 3] * kernel)
    pooled = out.reshape(3, 2, 3, 2).max(axis=(1, 3))

    # Bahdanau additive attention on 5 encoder steps
    h_enc = rng.normal(size=(5, 4))
    s_dec = rng.normal(size=(4,))
    wa = rng.normal(0.0, 0.5, size=(4, 4))
    ua = rng.normal(0.0, 0.5, size=(4, 4))
    va = rng.normal(0.0, 0.5, size=(4,))
    scores = np.tanh(h_enc @ wa + s_dec @ ua) @ va
    attn = _softmax(scores)
    context = attn @ h_enc

    return {
        "mode": "beginner",
        "conv_out_shape": list(out.shape),
        "pooled_shape": list(pooled.shape),
        "attention_sum": round(float(attn.sum()), 6),
        "context_norm": round(float(np.linalg.norm(context)), 4),
    }


if __name__ == "__main__":
    print_report("ch02 Beginner", run_beginner())
