"""ch03 Expert: Dynamic Autograd + SwiGLU, AMP loss scaling, AdamW+Cosine, BN/LN/RMSNorm."""

from __future__ import annotations

import math

import numpy as np
from pydantic import BaseModel, Field
from scipy.special import erf

from shared.env_config import measure_latency, print_report, seed_everything


class ModernTrainConfig(BaseModel):
    seed: int = 42
    total_steps: int = Field(default=60, ge=10)
    warmup_steps: int = Field(default=10, ge=1)
    base_lr: float = Field(default=1e-2, gt=0.0)
    weight_decay: float = Field(default=1e-2, ge=0.0)
    grad_clip: float = Field(default=1.0, gt=0.0)
    accum_steps: int = Field(default=4, ge=1)
    label_smoothing: float = Field(default=0.1, ge=0.0, lt=0.5)


class TensorNode:
    """Minimal dynamic autograd node supporting +, *, tanh, and backward."""

    def __init__(self, data: float, prev: tuple[TensorNode, ...] = ()) -> None:
        self.data = float(data)
        self.grad = 0.0
        self._prev = prev
        self._backward = lambda: None

    def __add__(self, other: TensorNode) -> TensorNode:
        out = TensorNode(self.data + other.data, (self, other))

        def _bk() -> None:
            self.grad += out.grad
            other.grad += out.grad

        out._backward = _bk
        return out

    def __mul__(self, other: TensorNode) -> TensorNode:
        out = TensorNode(self.data * other.data, (self, other))

        def _bk() -> None:
            self.grad += other.data * out.grad
            other.grad += self.data * out.grad

        out._backward = _bk
        return out

    def tanh(self) -> TensorNode:
        t = math.tanh(self.data)
        out = TensorNode(t, (self,))

        def _bk() -> None:
            self.grad += (1.0 - t * t) * out.grad

        out._backward = _bk
        return out

    def backward(self) -> None:
        topo: list[TensorNode] = []
        visited: set[int] = set()

        def build(v: TensorNode) -> None:
            if id(v) not in visited:
                visited.add(id(v))
                for p in v._prev:
                    build(p)
                topo.append(v)

        build(self)
        self.grad = 1.0
        for v in reversed(topo):
            v._backward()


def amp_dynamic_loss_scale_step(raw_grads: np.ndarray, scale: float) -> tuple[np.ndarray, float, bool]:
    """Simulate FP16 loss scaling with overflow guard."""
    with np.errstate(over="ignore"):
        scaled_fp16 = (raw_grads * scale).astype(np.float16)
    has_overflow = bool(not np.all(np.isfinite(scaled_fp16)))
    if has_overflow:
        return np.zeros_like(raw_grads), max(scale * 0.5, 1.0), True
    unscaled = scaled_fp16.astype(np.float32) / scale
    return unscaled, min(scale * 2.0, 65536.0), False


def lr_warmup_cosine(step: int, total: int, warmup: int, base_lr: float) -> float:
    if step < warmup:
        return base_lr * (step + 1) / max(warmup, 1)
    progress = (step - warmup) / max(total - warmup, 1)
    return base_lr * 0.5 * (1.0 + math.cos(math.pi * min(progress, 1.0)))


def norm_compare(x: np.ndarray, eps: float = 1e-6) -> dict[str, float]:
    # BatchNorm over batch axis 0
    bn = (x - x.mean(axis=0, keepdims=True)) / np.sqrt(x.var(axis=0, keepdims=True) + eps)
    # LayerNorm over feature axis -1
    ln = (x - x.mean(axis=-1, keepdims=True)) / np.sqrt(x.var(axis=-1, keepdims=True) + eps)
    # Pre-LN RMSNorm (no mean subtraction)
    rms = np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + eps)
    rn = x / rms
    return {
        "bn_mean_abs": round(float(np.abs(bn.mean(axis=0)).max()), 6),
        "ln_var_mean": round(float(ln.var(axis=-1).mean()), 6),
        "rmsnorm_rms_mean": round(float(np.sqrt(np.mean(rn * rn, axis=-1)).mean()), 6),
    }


def label_smoothing_ce(logits: np.ndarray, targets: np.ndarray, eps: float) -> float:
    k = logits.shape[-1]
    ex = np.exp(logits - logits.max(axis=-1, keepdims=True))
    probs = ex / ex.sum(axis=-1, keepdims=True)
    log_p = np.log(np.clip(probs, 1e-8, 1.0))
    one_hot = np.eye(k)[targets]
    smooth = (1.0 - eps) * one_hot + eps / k
    return float(-np.mean(np.sum(smooth * log_p, axis=-1)))


def run_expert(config: ModernTrainConfig | None = None) -> dict:
    cfg = config or ModernTrainConfig()
    seed_everything(cfg.seed)
    rng = np.random.default_rng(cfg.seed)
    with measure_latency() as timer:
        # Autograd check
        x1, w1, b1 = TensorNode(1.2), TensorNode(0.8), TensorNode(-0.2)
        out = (x1 * w1 + b1).tanh()
        out.backward()

        # Activations: GELU vs SiLU vs SwiGLU
        grid = np.linspace(-3.0, 3.0, 128, dtype=np.float32)
        gelu = 0.5 * grid * (1.0 + erf(grid / np.sqrt(2.0)))
        silu = grid / (1.0 + np.exp(-grid))
        swiglu = silu * (0.7 * grid + 0.1)

        # AMP overflow guard demo
        tiny_grad = np.array([1e-6, -2e-6, 5e-7], dtype=np.float32)
        unscaled_ok, next_scale_ok, ovf_ok = amp_dynamic_loss_scale_step(tiny_grad, scale=1024.0)
        huge_grad = np.array([50.0, 200.0, 10.0], dtype=np.float32)
        _, next_scale_ovf, ovf_hit = amp_dynamic_loss_scale_step(huge_grad, scale=1024.0)

        # AdamW with gradient accumulation, clipping, warmup+cosine
        w = rng.normal(0.0, 1.0, size=(8,))
        target = np.linspace(-1.0, 1.0, 8)
        m, v = np.zeros_like(w), np.zeros_like(w)
        b1_c, b2_c, eps = 0.9, 0.999, 1e-8
        init_err = float(np.mean((w - target) ** 2))
        for step in range(1, cfg.total_steps + 1):
            grad_acc = np.zeros_like(w)
            for _ in range(cfg.accum_steps):
                noise = rng.normal(0.0, 0.05, size=w.shape)
                grad_acc += (2.0 * (w - target) + noise) / cfg.accum_steps
            g_norm = float(np.linalg.norm(grad_acc))
            if g_norm > cfg.grad_clip:
                grad_acc *= cfg.grad_clip / g_norm
            lr = lr_warmup_cosine(step - 1, cfg.total_steps, cfg.warmup_steps, cfg.base_lr)
            # Decoupled weight decay
            w *= 1.0 - lr * cfg.weight_decay
            m = b1_c * m + (1.0 - b1_c) * grad_acc
            v = b2_c * v + (1.0 - b2_c) * (grad_acc * grad_acc)
            mh = m / (1.0 - b1_c**step)
            vh = v / (1.0 - b2_c**step)
            w -= lr * mh / (np.sqrt(vh) + eps)
        final_err = float(np.mean((w - target) ** 2))

        norms = norm_compare(rng.normal(2.0, 3.0, size=(16, 32)))
        ce_hard = label_smoothing_ce(rng.normal(size=(8, 4)), rng.integers(0, 4, size=8), 0.0)
        ce_smooth = label_smoothing_ce(
            rng.normal(size=(8, 4)), rng.integers(0, 4, size=8), cfg.label_smoothing
        )

    return {
        "mode": "expert",
        "autograd_out": round(out.data, 5),
        "autograd_dw1": round(w1.grad, 5),
        "activation_means": {
            "gelu": round(float(gelu.mean()), 4),
            "silu": round(float(silu.mean()), 4),
            "swiglu": round(float(swiglu.mean()), 4),
        },
        "amp": {
            "normal_overflow": ovf_ok,
            "normal_next_scale": next_scale_ok,
            "normal_nonzero": bool(np.all(np.abs(unscaled_ok) > 0)),
            "huge_overflow_caught": ovf_hit,
            "huge_backoff_scale": next_scale_ovf,
        },
        "adamw_init_mse": round(init_err, 5),
        "adamw_final_mse": round(final_err, 5),
        "norms": norms,
        "ce_hard": round(ce_hard, 4),
        "ce_smooth": round(ce_smooth, 4),
        "latency_ms": round(timer.elapsed_ms, 3),
    }


if __name__ == "__main__":
    print_report("ch03 Expert", run_expert())
