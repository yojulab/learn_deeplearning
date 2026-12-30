"""ch01 Expert: Manual backprop + numerical grad check, SGD/Momentum/RMSProp, L2/Dropout/EarlyStop."""

from __future__ import annotations

import numpy as np
from pydantic import BaseModel, Field

from shared.env_config import measure_latency, print_report, seed_everything


class MLPConfig(BaseModel):
    seed: int = 42
    hidden_dim: int = Field(default=16, ge=4, le=128)
    epochs: int = Field(default=300, ge=50)
    lr: float = Field(default=0.1, gt=0.0)
    l2_lambda: float = Field(default=1e-3, ge=0.0)
    dropout_p: float = Field(default=0.1, ge=0.0, lt=0.8)
    patience: int = Field(default=30, ge=5)


def _relu(x: np.ndarray) -> np.ndarray:
    return np.maximum(0.0, x)


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


def _forward_backward(
    params: dict[str, np.ndarray],
    x: np.ndarray,
    y: np.ndarray,
    l2: float,
    dropout_mask: np.ndarray | None = None,
    keep_prob: float = 1.0,
) -> tuple[float, dict[str, np.ndarray]]:
    z1 = x @ params["W1"] + params["b1"]
    a1 = _relu(z1)
    if dropout_mask is not None:
        a1 = (a1 * dropout_mask) / max(keep_prob, 1e-6)
    z2 = a1 @ params["W2"] + params["b2"]
    p = _sigmoid(z2)
    eps = 1e-8
    bce = -np.mean(y * np.log(p + eps) + (1.0 - y) * np.log(1.0 - p + eps))
    reg = 0.5 * l2 * (np.sum(params["W1"] ** 2) + np.sum(params["W2"] ** 2))
    loss = float(bce + reg)

    dz2 = (p - y) / len(x)
    grads = {
        "W2": a1.T @ dz2 + l2 * params["W2"],
        "b2": dz2.sum(axis=0, keepdims=True),
    }
    da1 = dz2 @ params["W2"].T
    if dropout_mask is not None:
        da1 = (da1 * dropout_mask) / max(keep_prob, 1e-6)
    dz1 = da1 * (z1 > 0.0)
    grads["W1"] = x.T @ dz1 + l2 * params["W1"]
    grads["b1"] = dz1.sum(axis=0, keepdims=True)
    return loss, grads


def numerical_gradient_check(params: dict[str, np.ndarray], x: np.ndarray, y: np.ndarray, l2: float) -> float:
    _, ana_grads = _forward_backward(params, x, y, l2=l2)
    eps = 1e-5
    max_rel_err = 0.0
    for key in ("W1", "W2"):
        g_ana = ana_grads[key]
        w = params[key]
        for idx in [(0, 0), (1, 0), (min(1, w.shape[0] - 1), min(1, w.shape[1] - 1))]:
            orig = w[idx]
            w[idx] = orig + eps
            lp, _ = _forward_backward(params, x, y, l2=l2)
            w[idx] = orig - eps
            lm, _ = _forward_backward(params, x, y, l2=l2)
            w[idx] = orig
            g_num = (lp - lm) / (2.0 * eps)
            denom = max(abs(g_num) + abs(g_ana[idx]), 1e-8)
            max_rel_err = max(max_rel_err, abs(g_num - g_ana[idx]) / denom)
    return float(max_rel_err)


def _train_with_optimizer(
    name: str,
    x_tr: np.ndarray,
    y_tr: np.ndarray,
    x_va: np.ndarray,
    y_va: np.ndarray,
    cfg: MLPConfig,
) -> dict[str, float | int]:
    rng = np.random.default_rng(cfg.seed)
    params = {
        "W1": rng.normal(0.0, np.sqrt(2.0 / x_tr.shape[1]), (x_tr.shape[1], cfg.hidden_dim)),
        "b1": np.zeros((1, cfg.hidden_dim)),
        "W2": rng.normal(0.0, np.sqrt(2.0 / cfg.hidden_dim), (cfg.hidden_dim, 1)),
        "b2": np.zeros((1, 1)),
    }
    vel = {k: np.zeros_like(v) for k, v in params.items()}
    sq = {k: np.zeros_like(v) for k, v in params.items()}
    best_val = float("inf")
    best_epoch = 0
    bad_epochs = 0
    keep_prob = 1.0 - cfg.dropout_p

    for epoch in range(1, cfg.epochs + 1):
        mask = (rng.random((len(x_tr), cfg.hidden_dim)) < keep_prob).astype(np.float64)
        _, grads = _forward_backward(params, x_tr, y_tr, cfg.l2_lambda, mask, keep_prob)
        for k in params:
            if name == "sgd":
                params[k] -= cfg.lr * grads[k]
            elif name == "momentum":
                vel[k] = 0.9 * vel[k] - cfg.lr * grads[k]
                params[k] += vel[k]
            elif name == "rmsprop":
                sq[k] = 0.9 * sq[k] + 0.1 * (grads[k] ** 2)
                params[k] -= (cfg.lr * 0.25) * grads[k] / (np.sqrt(sq[k]) + 1e-8)

        val_loss, _ = _forward_backward(params, x_va, y_va, cfg.l2_lambda)
        if val_loss < best_val - 1e-5:
            best_val = val_loss
            best_epoch = epoch
            bad_epochs = 0
        else:
            bad_epochs += 1
            if bad_epochs >= cfg.patience:
                break

    va_pred = _sigmoid(_relu(x_va @ params["W1"] + params["b1"]) @ params["W2"] + params["b2"]) >= 0.5
    acc = float((va_pred == y_va).mean())
    return {"best_val_loss": round(best_val, 5), "val_acc": round(acc, 4), "stopped_epoch": best_epoch}


def run_expert(config: MLPConfig | None = None) -> dict:
    cfg = config or MLPConfig()
    seed_everything(cfg.seed)
    rng = np.random.default_rng(cfg.seed)
    with measure_latency() as timer:
        # Synthetic noisy XOR clusters
        centers = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=np.float64)
        labels = np.array([0, 1, 1, 0], dtype=np.float64)
        idx = rng.integers(0, 4, size=160)
        x = centers[idx] + rng.normal(0.0, 0.18, size=(160, 2))
        y = labels[idx, None]
        x_tr, y_tr, x_va, y_va = x[:120], y[:120], x[120:], y[120:]

        check_params = {
            "W1": rng.normal(0.0, 0.5, (2, cfg.hidden_dim)),
            "b1": np.zeros((1, cfg.hidden_dim)),
            "W2": rng.normal(0.0, 0.5, (cfg.hidden_dim, 1)),
            "b2": np.zeros((1, 1)),
        }
        grad_err = numerical_gradient_check(check_params, x_tr[:16], y_tr[:16], cfg.l2_lambda)
        results = {
            opt: _train_with_optimizer(opt, x_tr, y_tr, x_va, y_va, cfg)
            for opt in ("sgd", "momentum", "rmsprop")
        }

    return {
        "mode": "expert",
        "max_grad_check_rel_err": round(grad_err, 8),
        "optimizers": results,
        "latency_ms": round(timer.elapsed_ms, 3),
    }


if __name__ == "__main__":
    print_report("ch01 Expert", run_expert())
