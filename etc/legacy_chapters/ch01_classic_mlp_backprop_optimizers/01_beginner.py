"""ch01 Beginner: Single perceptron XOR failure vs 2-layer MLP backprop on real CSV data."""

from __future__ import annotations

import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import numpy as np

from shared.env_config import print_report, seed_everything
from shared.lecture_data import load_xor_and_spiral


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


def run_beginner() -> dict:
    seed_everything(42)
    rng = np.random.default_rng(42)
    x_data, y_data = load_xor_and_spiral(subset="xor")
    x = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=np.float64)
    y = np.array([[0], [1], [1], [0]], dtype=np.float64)

    # Single perceptron cannot solve XOR (linear boundary)
    w_lin = np.zeros((2, 1))
    b_lin = 0.0
    for _ in range(100):
        pred = (x @ w_lin + b_lin >= 0.5).astype(np.float64)
        err = y - pred
        w_lin += 0.1 * (x.T @ err)
        b_lin += 0.1 * float(err.sum())
    perceptron_acc = float(((x @ w_lin + b_lin >= 0.5) == y).mean())

    # 2-layer MLP with manual chain-rule backprop
    w1 = rng.normal(0.0, 1.0, (2, 8))
    b1 = np.zeros((1, 8))
    w2 = rng.normal(0.0, 1.0, (8, 1))
    b2 = np.zeros((1, 1))
    lr = 1.0
    loss = 0.0
    for _ in range(1500):
        h = _sigmoid(x @ w1 + b1)
        out = _sigmoid(h @ w2 + b2)
        loss = float(np.mean((out - y) ** 2))
        d_out = 2.0 * (out - y) / len(x) * out * (1.0 - out)
        d_h = (d_out @ w2.T) * h * (1.0 - h)
        w2 -= lr * (h.T @ d_out)
        b2 -= lr * d_out.sum(axis=0, keepdims=True)
        w1 -= lr * (x.T @ d_h)
        b1 -= lr * d_h.sum(axis=0, keepdims=True)

    mlp_acc = float(((_sigmoid(_sigmoid(x @ w1 + b1) @ w2 + b2) >= 0.5) == y).mean())
    csv_acc = float(((_sigmoid(_sigmoid(x_data @ w1 + b1) @ w2 + b2) >= 0.5) == y_data).mean())
    return {
        "mode": "beginner",
        "csv_samples": int(len(x_data)),
        "perceptron_xor_acc": round(perceptron_acc, 4),
        "mlp_xor_acc": round(mlp_acc, 4),
        "mlp_csv_xor_acc": round(csv_acc, 4),
        "mlp_final_mse": round(loss, 6),
    }


if __name__ == "__main__":
    print_report("ch01 Beginner", run_beginner())
