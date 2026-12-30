"""ch04 Expert: ResNet vs ConvNeXt DWConv FLOPs, Pre-LN Transformer Encoder (MHSA+SwiGLU), JSONL."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import numpy as np
from pydantic import BaseModel, Field

from shared.env_config import measure_latency, print_report, seed_everything
from shared.lecture_data import get_outputs_dir, load_sensor_seq_attention


class ArchConfig(BaseModel):
    seed: int = 42
    batch_size: int = Field(default=2, ge=1)
    seq_len: int = Field(default=12, ge=2)
    embed_dim: int = Field(default=32, ge=8)
    num_heads: int = Field(default=4, ge=1)
    img_hw: int = Field(default=32, ge=8)
    in_c: int = Field(default=64, ge=8)
    out_c: int = Field(default=128, ge=8)
    kernel: int = Field(default=3, ge=1)


def conv_flops(h: int, w: int, in_c: int, out_c: int, k: int) -> tuple[int, int]:
    """Return (standard_conv_flops, depthwise_separable_flops)."""
    std = 2 * h * w * k * k * in_c * out_c
    dw = 2 * h * w * k * k * in_c
    pw = 2 * h * w * in_c * out_c
    return int(std), int(dw + pw)


def rms_norm(x: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    rms = np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + eps)
    return x / rms


def residual_vs_inverted_bottleneck(x: np.ndarray, rng: np.random.Generator) -> tuple[float, float]:
    c = x.shape[-1]
    w1 = rng.normal(0.0, 0.1, (c, c))
    res = x + np.maximum(0.0, x @ w1)
    w_up = rng.normal(0.0, 0.08, (c, 4 * c))
    w_dn = rng.normal(0.0, 0.08, (4 * c, c))
    inv = x + np.tanh(x @ w_up) @ w_dn
    return float(np.linalg.norm(res)), float(np.linalg.norm(inv))


def multi_head_self_attention(x: np.ndarray, num_heads: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    b, s, d = x.shape
    assert d % num_heads == 0, "embed_dim must be divisible by num_heads"
    hd = d // num_heads
    wq = rng.normal(0.0, 1.0 / np.sqrt(d), (d, d))
    wk = rng.normal(0.0, 1.0 / np.sqrt(d), (d, d))
    wv = rng.normal(0.0, 1.0 / np.sqrt(d), (d, d))
    wo = rng.normal(0.0, 1.0 / np.sqrt(d), (d, d))

    def _split(t: np.ndarray) -> np.ndarray:
        return t.reshape(b, s, num_heads, hd).transpose(0, 2, 1, 3)

    q, k, v = _split(x @ wq), _split(x @ wk), _split(x @ wv)
    scores = (q @ k.transpose(0, 1, 3, 2)) / np.sqrt(hd)
    scores -= scores.max(axis=-1, keepdims=True)
    attn = np.exp(scores)
    attn /= attn.sum(axis=-1, keepdims=True)
    ctx = (attn @ v).transpose(0, 2, 1, 3).reshape(b, s, d)
    return ctx @ wo, attn


def swiglu_ffn(x: np.ndarray, rng: np.random.Generator, expansion: int = 2) -> np.ndarray:
    """SwiGLU Feed-Forward Network: (SiLU(x W_gate) * (x W_val)) W_out."""
    d = x.shape[-1]
    h = d * expansion
    w_gate = rng.normal(0.0, 1.0 / np.sqrt(d), (d, h))
    w_val = rng.normal(0.0, 1.0 / np.sqrt(d), (d, h))
    w_out = rng.normal(0.0, 1.0 / np.sqrt(h), (h, d))
    gate = x @ w_gate
    silu_gate = gate / (1.0 + np.exp(-np.clip(gate, -20.0, 20.0)))
    return (silu_gate * (x @ w_val)) @ w_out


def preln_transformer_encoder(
    x: np.ndarray,
    num_heads: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """Pre-LN Transformer Encoder block: RMSNorm -> MHSA -> Residual -> RMSNorm -> SwiGLU -> Residual."""
    mhsa_out, attn = multi_head_self_attention(rms_norm(x), num_heads, rng)
    h = x + mhsa_out
    out = h + swiglu_ffn(rms_norm(h), rng)
    return out, attn


class JSONLArtifactTracker:
    """MLflow/W&B-compatible lightweight offline experiment tracker."""

    def __init__(self, log_path: Path, run_id: str) -> None:
        self.log_path = log_path
        self.run_id = run_id

    def log(self, step: int, params: dict[str, Any], metrics: dict[str, float]) -> dict[str, Any]:
        record = {"run_id": self.run_id, "step": step, "params": params, "metrics": metrics}
        with self.log_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
        return record


def run_expert(config: ArchConfig | None = None) -> dict:
    cfg = config or ArchConfig()
    seed_everything(cfg.seed)
    rng = np.random.default_rng(cfg.seed)
    with measure_latency() as timer:
        payload = load_sensor_seq_attention()
        std_f, dws_f = conv_flops(cfg.img_hw, cfg.img_hw, cfg.in_c, cfg.out_c, cfg.kernel)
        flops_reduction = 1.0 - (dws_f / max(std_f, 1))

        # Project real sensor sequences to embed_dim
        seqs = np.stack([s["sequence"] for s in payload["samples"][: cfg.batch_size]], axis=0)[:, : cfg.seq_len, :]
        proj = rng.normal(0.0, 1.0 / np.sqrt(seqs.shape[-1]), (seqs.shape[-1], cfg.embed_dim))
        x = seqs @ proj

        res_norm, inv_norm = residual_vs_inverted_bottleneck(x[0], rng)
        enc_out, attn = preln_transformer_encoder(x, cfg.num_heads, rng)

        runs_dir = get_outputs_dir("runs")
        log_file = runs_dir / "ch04_metrics.jsonl"
        if log_file.exists():
            log_file.unlink()
        tracker = JSONLArtifactTracker(log_file, run_id="exp_ch04_001")
        for step in range(1, 4):
            tracker.log(
                step=step,
                params={"heads": cfg.num_heads, "embed_dim": cfg.embed_dim, "ffn": "swiglu"},
                metrics={
                    "loss": round(1.0 / step, 4),
                    "acc": round(0.5 + 0.1 * step, 4),
                    "flops_reduction": round(flops_reduction, 4),
                },
            )
        lines = log_file.read_text(encoding="utf-8").strip().splitlines()
        parsed_last = json.loads(lines[-1])

    return {
        "mode": "expert",
        "std_conv_flops": std_f,
        "dw_sep_conv_flops": dws_f,
        "flops_reduction_ratio": round(flops_reduction, 4),
        "residual_norm": round(res_norm, 4),
        "inverted_bottleneck_norm": round(inv_norm, 4),
        "mhsa_out_shape": list(enc_out.shape),
        "attn_sum_max_err": round(float(np.max(np.abs(attn.sum(axis=-1) - 1.0))), 6),
        "tracker_records": len(lines),
        "tracker_last_run_id": parsed_last["run_id"],
        "output_file": str(log_file.relative_to(_REPO_ROOT)),
        "latency_ms": round(timer.elapsed_ms, 3),
    }


if __name__ == "__main__":
    print_report("ch04 Expert", run_expert())
