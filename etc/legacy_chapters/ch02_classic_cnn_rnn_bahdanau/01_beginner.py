"""ch02 Beginner: Minimal 2D convolution on real 8x8 digit data + Bahdanau attention."""

from __future__ import annotations

import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import numpy as np

from shared.env_config import print_report, seed_everything
from shared.lecture_data import load_micro_digits, load_sensor_seq_attention


def _softmax(x: np.ndarray) -> np.ndarray:
    e = np.exp(x - np.max(x))
    return e / e.sum()


def run_beginner() -> dict:
    seed_everything(42)
    rng = np.random.default_rng(42)
    images, labels = load_micro_digits()
    seq_payload = load_sensor_seq_attention()

    img = images[0]
    kernel = np.array([[1, 0, -1], [1, 0, -1], [1, 0, -1]], dtype=np.float64)
    out = np.zeros((6, 6))
    for i in range(6):
        for j in range(6):
            out[i, j] = np.sum(img[i : i + 3, j : j + 3] * kernel)
    pooled = out.reshape(3, 2, 3, 2).max(axis=(1, 3))

    # Bahdanau additive attention on a real sensor sequence
    sample = seq_payload["samples"][0]
    h_enc = np.asarray(sample["sequence"], dtype=np.float64)
    s_dec = np.asarray(sample["query"], dtype=np.float64)
    d = h_enc.shape[1]
    wa = rng.normal(0.0, 0.5, size=(d, d))
    ua = rng.normal(0.0, 0.5, size=(d, d))
    va = rng.normal(0.0, 0.5, size=(d,))
    scores = np.tanh(h_enc @ wa + s_dec @ ua) @ va
    attn = _softmax(scores)
    context = attn @ h_enc

    return {
        "mode": "beginner",
        "num_digit_images": int(len(images)),
        "first_digit_label": int(labels[0]),
        "conv_out_shape": list(out.shape),
        "pooled_shape": list(pooled.shape),
        "attention_sum": round(float(attn.sum()), 6),
        "context_norm": round(float(np.linalg.norm(context)), 4),
    }


if __name__ == "__main__":
    print_report("ch02 Beginner", run_beginner())
