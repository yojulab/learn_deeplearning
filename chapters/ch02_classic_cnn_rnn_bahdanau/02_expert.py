"""ch02 Expert: im2col Conv2D + MaxPool, Receptive Field analyzer, RNN vs GRU decay, Bahdanau."""

from __future__ import annotations

import numpy as np
from pydantic import BaseModel, Field

from shared.env_config import measure_latency, print_report, seed_everything


class SeqConvConfig(BaseModel):
    seed: int = 42
    batch_size: int = Field(default=4, ge=1)
    in_channels: int = Field(default=3, ge=1)
    out_channels: int = Field(default=8, ge=1)
    seq_len: int = Field(default=32, ge=8)
    hidden_dim: int = Field(default=16, ge=4)


def im2col(x: np.ndarray, k_h: int, k_w: int, stride: int = 1, pad: int = 0) -> np.ndarray:
    """Convert NCHW image batch into 2D column matrix for GEMM convolution."""
    n, c, h, w = x.shape
    out_h = (h + 2 * pad - k_h) // stride + 1
    out_w = (w + 2 * pad - k_w) // stride + 1
    x_pad = np.pad(x, ((0, 0), (0, 0), (pad, pad), (pad, pad)), mode="constant")
    cols = np.zeros((n, c, k_h, k_w, out_h, out_w), dtype=x.dtype)
    for y in range(k_h):
        y_max = y + stride * out_h
        for x_idx in range(k_w):
            x_max = x_idx + stride * out_w
            cols[:, :, y, x_idx, :, :] = x_pad[:, :, y:y_max:stride, x_idx:x_max:stride]
    return cols.transpose(0, 4, 5, 1, 2, 3).reshape(n * out_h * out_w, -1)


def conv2d_im2col(x: np.ndarray, w: np.ndarray, stride: int = 1, pad: int = 1) -> np.ndarray:
    n, c, h, wi = x.shape
    f, _, kh, kw = w.shape
    out_h = (h + 2 * pad - kh) // stride + 1
    out_w = (wi + 2 * pad - kw) // stride + 1
    cols = im2col(x, kh, kw, stride=stride, pad=pad)
    out = cols @ w.reshape(f, -1).T
    return out.reshape(n, out_h, out_w, f).transpose(0, 3, 1, 2)


def maxpool2d(x: np.ndarray, pool: int = 2) -> np.ndarray:
    n, c, h, w = x.shape
    h2, w2 = (h // pool) * pool, (w // pool) * pool
    return x[:, :, :h2, :w2].reshape(n, c, h2 // pool, pool, w2 // pool, pool).max(axis=(3, 5))


def analyze_receptive_field(layers: list[tuple[int, int]]) -> tuple[int, int]:
    """Compute effective receptive field and cumulative stride from (kernel, stride) pairs."""
    rf, jump = 1, 1
    for k, s in layers:
        rf += (k - 1) * jump
        jump *= s
    return rf, jump


def measure_rnn_vs_gru_gradient(seq_len: int, hidden_dim: int, seed: int) -> tuple[float, float]:
    """Measure dh_0/dh_T Jacobian norm decay across sequence length T."""
    rng = np.random.default_rng(seed)
    x = rng.normal(0.0, 0.5, size=(seq_len, hidden_dim))
    w_hh = rng.normal(0.0, 0.5 / np.sqrt(hidden_dim), size=(hidden_dim, hidden_dim))
    w_xh = rng.normal(0.0, 0.3, size=(hidden_dim, hidden_dim))

    # Vanilla RNN forward
    h = np.zeros(hidden_dim)
    rnn_jac_norm = 1.0
    for t in range(seq_len):
        h = np.tanh(x[t] @ w_xh + h @ w_hh)
        dtanh = 1.0 - h * h
        step_norm = float(np.linalg.norm(np.diag(dtanh) @ w_hh, ord=2))
        rnn_jac_norm *= step_norm

    # GRU forward (update gate z preserves gradient flow close to 1)
    def _sig(v: np.ndarray) -> np.ndarray:
        return 1.0 / (1.0 + np.exp(-np.clip(v, -20.0, 20.0)))

    h_g = np.zeros(hidden_dim)
    w_z = rng.normal(0.0, 0.2, size=(hidden_dim, hidden_dim))
    b_z = np.full(hidden_dim, -1.5)  # bias toward retaining previous state
    gru_jac_norm = 1.0
    for t in range(seq_len):
        z = _sig(x[t] @ w_z + h_g @ w_z + b_z)
        h_cand = np.tanh(x[t] @ w_xh + (0.8 * h_g) @ w_hh)
        h_g = (1.0 - z) * h_g + z * h_cand
        # Lower-bound effective carry-through norm
        carry = float(np.mean(1.0 - z))
        gru_jac_norm *= max(carry, 1e-4)

    return float(rnn_jac_norm), float(gru_jac_norm)


def bahdanau_attention(h_enc: np.ndarray, s_dec: np.ndarray, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    d = h_enc.shape[-1]
    wa = rng.normal(0.0, 0.4, (d, d))
    ua = rng.normal(0.0, 0.4, (d, d))
    va = rng.normal(0.0, 0.4, (d,))
    scores = np.tanh(h_enc @ wa + s_dec @ ua) @ va
    exp_s = np.exp(scores - np.max(scores))
    weights = exp_s / exp_s.sum()
    return weights, weights @ h_enc


def run_expert(config: SeqConvConfig | None = None) -> dict:
    cfg = config or SeqConvConfig()
    seed_everything(cfg.seed)
    rng = np.random.default_rng(cfg.seed)
    with measure_latency() as timer:
        x = rng.normal(size=(cfg.batch_size, cfg.in_channels, 16, 16))
        w = rng.normal(0.0, 0.2, size=(cfg.out_channels, cfg.in_channels, 3, 3))
        conv_out = conv2d_im2col(x, w, stride=1, pad=1)
        pool_out = maxpool2d(conv_out, pool=2)
        rf, jump = analyze_receptive_field([(3, 1), (2, 2), (3, 1), (2, 2)])
        param_count = int(w.size + cfg.out_channels)

        rnn_norm, gru_norm = measure_rnn_vs_gru_gradient(cfg.seq_len, cfg.hidden_dim, cfg.seed)
        h_enc = rng.normal(size=(cfg.seq_len, cfg.hidden_dim))
        s_dec = rng.normal(size=(cfg.hidden_dim,))
        attn_w, ctx = bahdanau_attention(h_enc, s_dec, rng)

    return {
        "mode": "expert",
        "conv_out_shape": list(conv_out.shape),
        "pool_out_shape": list(pool_out.shape),
        "receptive_field": rf,
        "cumulative_stride": jump,
        "conv_params": param_count,
        "rnn_grad_norm": float(f"{rnn_norm:.3e}"),
        "gru_grad_norm": float(f"{gru_norm:.3e}"),
        "gru_preserves_better": bool(gru_norm > rnn_norm),
        "attention_sum": round(float(attn_w.sum()), 6),
        "context_norm": round(float(np.linalg.norm(ctx)), 4),
        "latency_ms": round(timer.elapsed_ms, 3),
    }


if __name__ == "__main__":
    print_report("ch02 Expert", run_expert())
