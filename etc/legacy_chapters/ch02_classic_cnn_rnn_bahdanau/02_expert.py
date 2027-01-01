"""ch02 Expert: im2col Conv2D + MaxPool, Receptive Field, RNN vs LSTM vs GRU, Bahdanau + PNG."""

from __future__ import annotations

import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import numpy as np
from PIL import Image, ImageDraw
from pydantic import BaseModel, Field

from shared.env_config import measure_latency, print_report, seed_everything
from shared.lecture_data import get_outputs_dir, load_micro_digits, load_sensor_seq_attention


class SeqConvConfig(BaseModel):
    seed: int = 42
    batch_size: int = Field(default=8, ge=1)
    out_channels: int = Field(default=8, ge=1)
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
    n, _, h, wi = x.shape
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


def _sig(v: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(v, -20.0, 20.0)))


def measure_rnn_lstm_gru_gradient(
    seq: np.ndarray,
    hidden_dim: int,
    seed: int,
) -> dict[str, float]:
    """Measure effective gradient carry-through norm across sequence length T."""
    rng = np.random.default_rng(seed)
    seq_len, in_dim = seq.shape
    w_xh = rng.normal(0.0, 0.3, size=(in_dim, hidden_dim))
    w_hh = rng.normal(0.0, 0.35 / np.sqrt(hidden_dim), size=(hidden_dim, hidden_dim))

    # Vanilla RNN
    h = np.zeros(hidden_dim)
    rnn_norm = 1.0
    for t in range(seq_len):
        h = np.tanh(seq[t] @ w_xh + h @ w_hh)
        dtanh = 1.0 - h * h
        step_norm = float(np.linalg.norm(np.diag(dtanh) @ w_hh, ord=2))
        rnn_norm *= step_norm

    # LSTM (cell state forget gate acts as constant error carousel)
    w_f = rng.normal(0.0, 0.12, size=(in_dim + hidden_dim, hidden_dim))
    b_f = np.full(hidden_dim, 2.2)
    h_l = np.zeros(hidden_dim)
    c_l = np.zeros(hidden_dim)
    lstm_norm = 1.0
    for t in range(seq_len):
        concat = np.concatenate([seq[t], h_l])
        f_gate = _sig(concat @ w_f + b_f)
        i_gate = _sig(concat @ (0.5 * w_f))
        c_l = f_gate * c_l + i_gate * np.tanh(seq[t] @ w_xh)
        h_l = np.tanh(c_l)
        lstm_norm *= max(float(np.mean(f_gate)), 1e-4)

    # GRU (update gate z retains previous state when biased negative)
    w_z = rng.normal(0.0, 0.12, size=(in_dim, hidden_dim))
    u_z = rng.normal(0.0, 0.12, size=(hidden_dim, hidden_dim))
    b_z = np.full(hidden_dim, -2.2)
    h_g = np.zeros(hidden_dim)
    gru_norm = 1.0
    for t in range(seq_len):
        z = _sig(seq[t] @ w_z + h_g @ u_z + b_z)
        h_cand = np.tanh(seq[t] @ w_xh + (0.8 * h_g) @ w_hh)
        h_g = (1.0 - z) * h_g + z * h_cand
        gru_norm *= max(float(np.mean(1.0 - z)), 1e-4)

    return {
        "rnn": float(rnn_norm),
        "lstm": float(lstm_norm),
        "gru": float(gru_norm),
    }


def bahdanau_attention(
    h_enc: np.ndarray,
    s_dec: np.ndarray,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    d = h_enc.shape[-1]
    wa = rng.normal(0.0, 0.4, (d, d))
    ua = rng.normal(0.0, 0.4, (d, d))
    va = rng.normal(0.0, 0.4, (d,))
    scores = np.tanh(h_enc @ wa + s_dec @ ua) @ va
    exp_s = np.exp(scores - np.max(scores))
    weights = exp_s / exp_s.sum()
    return weights, weights @ h_enc


def _save_cnn_attention_grid(
    img: np.ndarray,
    feat_map: np.ndarray,
    attn_pred: np.ndarray,
    attn_target: np.ndarray,
    out_path: Path,
) -> None:
    """Render a crisp PIL comparison grid: 8x8 digit | Conv feature map | Attention bars."""
    w, h = 640, 220
    canvas = Image.new("RGB", (w, h), (20, 24, 34))
    draw = ImageDraw.Draw(canvas)

    # Panel 1: Input 8x8 digit (scaled 16x -> 128x128)
    digit_u8 = np.clip(img * 255.0, 0, 255).astype(np.uint8)
    digit_pil = Image.fromarray(digit_u8, mode="L").resize((128, 128), resample=Image.NEAREST).convert("RGB")
    canvas.paste(digit_pil, (24, 52))
    draw.text((24, 24), "Input 8x8 Digit", fill=(220, 230, 245))

    # Panel 2: First Conv2D feature map
    fm = feat_map - feat_map.min()
    fm = fm / max(float(fm.max()), 1e-6)
    fm_u8 = np.clip(fm * 255.0, 0, 255).astype(np.uint8)
    fm_rgb = np.stack([fm_u8, np.clip(fm_u8 * 0.85, 0, 255).astype(np.uint8), 255 - fm_u8 // 2], axis=-1)
    fm_pil = Image.fromarray(fm_rgb, mode="RGB").resize((128, 128), resample=Image.NEAREST)
    canvas.paste(fm_pil, (184, 52))
    draw.text((184, 24), "im2col Conv Feature", fill=(220, 230, 245))

    # Panel 3: Bahdanau Attention vs Target bar chart
    x0, y0, chart_w, chart_h = 348, 52, 268, 128
    draw.rectangle([x0, y0, x0 + chart_w, y0 + chart_h], outline=(80, 95, 120), width=1)
    t_len = len(attn_pred)
    bar_w = max(2, chart_w // t_len)
    max_val = max(float(attn_pred.max()), float(attn_target.max()), 1e-5)
    for t in range(t_len):
        bx = x0 + t * bar_w
        h_tgt = max(1, int((attn_target[t] / max_val) * (chart_h - 10)))
        h_prd = max(1, int((attn_pred[t] / max_val) * (chart_h - 10)))
        draw.rectangle([bx, y0 + chart_h - h_tgt, bx + bar_w - 2, y0 + chart_h - 1], fill=(70, 180, 130))
        draw.rectangle([bx + 1, y0 + chart_h - h_prd, bx + bar_w - 1, y0 + chart_h - 1], outline=(245, 190, 70))
    draw.text((x0, 24), "Bahdanau Attn (bar=tgt, line=pred)", fill=(220, 230, 245))
    draw.text((24, 192), "learn_deeplearning | ch02 | offline deterministic (seed=42)", fill=(140, 155, 180))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path)


def run_expert(config: SeqConvConfig | None = None) -> dict:
    cfg = config or SeqConvConfig()
    seed_everything(cfg.seed)
    rng = np.random.default_rng(cfg.seed)
    with measure_latency() as timer:
        images, labels = load_micro_digits()
        seq_payload = load_sensor_seq_attention()
        sample = seq_payload["samples"][0]
        seq = np.asarray(sample["sequence"], dtype=np.float64)
        query = np.asarray(sample["query"], dtype=np.float64)
        attn_tgt = np.asarray(sample["attention_target"], dtype=np.float64)

        x = images[: cfg.batch_size, None, :, :].astype(np.float64)  # (N, 1, 8, 8)
        w = rng.normal(0.0, 0.25, size=(cfg.out_channels, 1, 3, 3))
        conv_out = conv2d_im2col(x, w, stride=1, pad=1)
        pool_out = maxpool2d(conv_out, pool=2)
        rf, jump = analyze_receptive_field([(3, 1), (2, 2), (3, 1), (2, 2)])
        param_count = int(w.size + cfg.out_channels)

        grad_norms = measure_rnn_lstm_gru_gradient(seq, cfg.hidden_dim, cfg.seed)
        attn_w, ctx = bahdanau_attention(seq, query, rng)

        out_png = get_outputs_dir() / "ch02_cnn_attention.png"
        _save_cnn_attention_grid(images[0], conv_out[0, 0], attn_w, attn_tgt, out_png)

    return {
        "mode": "expert",
        "dataset_images": int(len(images)),
        "dataset_classes": int(len(set(labels.tolist()))),
        "conv_out_shape": list(conv_out.shape),
        "pool_out_shape": list(pool_out.shape),
        "receptive_field": rf,
        "cumulative_stride": jump,
        "conv_params": param_count,
        "rnn_grad_norm": float(f"{grad_norms['rnn']:.3e}"),
        "lstm_grad_norm": float(f"{grad_norms['lstm']:.3e}"),
        "gru_grad_norm": float(f"{grad_norms['gru']:.3e}"),
        "gated_preserves_better": bool(grad_norms["gru"] > grad_norms["rnn"] and grad_norms["lstm"] > grad_norms["rnn"]),
        "attention_sum": round(float(attn_w.sum()), 6),
        "context_norm": round(float(np.linalg.norm(ctx)), 4),
        "output_image": str(out_png.relative_to(_REPO_ROOT)),
        "latency_ms": round(timer.elapsed_ms, 3),
    }


if __name__ == "__main__":
    print_report("ch02 Expert", run_expert())
