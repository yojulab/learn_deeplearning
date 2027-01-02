"""수동 역전파(Chain Rule) 기울기와 PyTorch Autograd 및 수치 미분 오차 자동 검증기."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

# 스크립트 직접 실행 시에도 저장소 루트의 shared 패키지를 임포트하도록 sys.path 등록
_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import numpy as np
import torch
import torch.nn.functional as F

from shared.config import DEFAULT_SEED, OUTPUT_DIR
from shared.utils import get_logger, set_seed, timer

logger = get_logger("ch03.autograd_verifier")


def manual_forward_backward(
    x: np.ndarray,
    y: np.ndarray,
    w1: np.ndarray,
    b1: np.ndarray,
    w2: np.ndarray,
    b2: np.ndarray,
) -> tuple[float, dict[str, np.ndarray]]:
    """2층 ReLU MLP + Softmax Cross-Entropy 순전파와 수동 역전파 기울기를 계산합니다.

    Args:
        x: 입력 배치 ``(B, D)``
        y: 정답 클래스 인덱스 ``(B,)``
        w1: 1층 가중치 ``(D, H)``
        b1: 1층 편향 ``(H,)``
        w2: 2층 가중치 ``(H, C)``
        b2: 2층 편향 ``(C,)``
    """
    batch_size = x.shape[0]
    z1 = x @ w1 + b1[None, :]  # (B, H)
    a1 = np.maximum(0.0, z1)  # (B, H)
    logits = a1 @ w2 + b2[None, :]  # (B, C)

    shifted = logits - np.max(logits, axis=1, keepdims=True)  # (B, C)
    exp_scores = np.exp(shifted)  # (B, C)
    probs = exp_scores / np.sum(exp_scores, axis=1, keepdims=True)  # (B, C)
    loss = float(-np.mean(np.log(probs[np.arange(batch_size), y])))

    d_logits = probs.copy()  # (B, C)
    d_logits[np.arange(batch_size), y] -= 1.0
    d_logits /= float(batch_size)

    dw2 = a1.T @ d_logits  # (H, C)
    db2 = np.sum(d_logits, axis=0)  # (C,)
    da1 = d_logits @ w2.T  # (B, H)
    dz1 = da1 * (z1 > 0.0)  # (B, H)
    dw1 = x.T @ dz1  # (D, H)
    db1 = np.sum(dz1, axis=0)  # (H,)
    dx = dz1 @ w1.T  # (B, D)

    return loss, {"w1": dw1, "b1": db1, "w2": dw2, "b2": db2, "x": dx}


def autograd_forward_backward(
    x_np: np.ndarray,
    y_np: np.ndarray,
    w1_np: np.ndarray,
    b1_np: np.ndarray,
    w2_np: np.ndarray,
    b2_np: np.ndarray,
) -> tuple[float, dict[str, torch.Tensor]]:
    """동일 가중치를 float64 텐서로 복사해 PyTorch Autograd 기울기를 계산합니다."""
    # requires_grad=True로 설정해 PyTorch Autograd 계산 그래프가 기울기를 자동 추적하도록 함
    x_t = torch.tensor(x_np, dtype=torch.float64, requires_grad=True)  # (B, D)
    y_t = torch.tensor(y_np, dtype=torch.long)  # (B,)
    w1_t = torch.tensor(w1_np, dtype=torch.float64, requires_grad=True)  # (D, H)
    b1_t = torch.tensor(b1_np, dtype=torch.float64, requires_grad=True)  # (H,)
    w2_t = torch.tensor(w2_np, dtype=torch.float64, requires_grad=True)  # (H, C)
    b2_t = torch.tensor(b2_np, dtype=torch.float64, requires_grad=True)  # (C,)

    z1 = x_t @ w1_t + b1_t  # (B, H)
    a1 = F.relu(z1)  # (B, H)
    logits = a1 @ w2_t + b2_t  # (B, C)
    loss = F.cross_entropy(logits, y_t)
    # loss.backward() 호출 시 리프 텐서들의 .grad 속성에 역전파 기울기가 누적됨
    loss.backward()

    grads = {
        "w1": w1_t.grad.detach().clone(),
        "b1": b1_t.grad.detach().clone(),
        "w2": w2_t.grad.detach().clone(),
        "b2": b2_t.grad.detach().clone(),
        "x": x_t.grad.detach().clone(),
    }
    return float(loss.item()), grads


def numerical_grad_tensor(
    loss_fn: Any,
    arr: np.ndarray,
    eps: float = 1e-6,
) -> np.ndarray:
    """중앙 차분 기반 텐서 수치 기울기를 계산합니다."""
    grad = np.zeros_like(arr, dtype=np.float64)
    it = np.nditer(arr, flags=["multi_index"], op_flags=["readwrite"])
    while not it.finished:
        idx = it.multi_index
        orig = float(arr[idx])
        arr[idx] = orig + eps
        loss_plus = float(loss_fn())
        arr[idx] = orig - eps
        loss_minus = float(loss_fn())
        arr[idx] = orig
        grad[idx] = (loss_plus - loss_minus) / (2.0 * eps)
        it.iternext()
    return grad


def verify_trial(
    seed: int,
    batch_size: int = 8,
    in_dim: int = 6,
    hidden_dim: int = 10,
    num_classes: int = 4,
    atol: float = 1e-7,
    rtol: float = 1e-5,
) -> dict[str, Any]:
    """단일 난수 시드에 대해 수동 vs Autograd vs 수치 미분 일치를 검증합니다."""
    rng = np.random.default_rng(seed)
    x_np = rng.normal(0.0, 1.0, size=(batch_size, in_dim))  # (B, D)
    y_np = rng.integers(0, num_classes, size=(batch_size,))  # (B,)
    w1_np = rng.normal(0.0, 0.5, size=(in_dim, hidden_dim))  # (D, H)
    b1_np = rng.normal(0.0, 0.1, size=(hidden_dim,))  # (H,)
    w2_np = rng.normal(0.0, 0.5, size=(hidden_dim, num_classes))  # (H, C)
    b2_np = rng.normal(0.0, 0.1, size=(num_classes,))  # (C,)

    # ReLU 비미분점(0 근방) 회피 확인을 위해 사전 순전파 값 확보
    loss_man, man_grads = manual_forward_backward(x_np, y_np, w1_np, b1_np, w2_np, b2_np)
    loss_auto, auto_grads = autograd_forward_backward(x_np, y_np, w1_np, b1_np, w2_np, b2_np)

    loss_diff = abs(loss_man - loss_auto)
    if loss_diff > 1e-10:
        raise AssertionError(f"손실 불일치: manual={loss_man}, autograd={loss_auto}")

    param_map = {"w1": w1_np, "b1": b1_np, "w2": w2_np, "b2": b2_np, "x": x_np}
    report: dict[str, Any] = {"seed": seed, "loss_diff": loss_diff, "params": {}}

    for name, arr in param_map.items():
        man_t = torch.tensor(man_grads[name], dtype=torch.float64)
        auto_t = auto_grads[name]
        auto_close = bool(torch.allclose(man_t, auto_t, rtol=rtol, atol=atol))
        max_auto_err = float((man_t - auto_t).abs().max().item())

        num_arr = numerical_grad_tensor(
            lambda: manual_forward_backward(x_np, y_np, w1_np, b1_np, w2_np, b2_np)[0],
            arr,
        )
        num_t = torch.tensor(num_arr, dtype=torch.float64)
        num_close = bool(torch.allclose(man_t, num_t, rtol=1e-4, atol=1e-6))
        max_num_err = float((man_t - num_t).abs().max().item())

        if not auto_close:
            raise AssertionError(f"[{name}] Autograd allclose 실패: max_err={max_auto_err:.3e}")
        if not num_close:
            raise AssertionError(f"[{name}] Numerical allclose 실패: max_err={max_num_err:.3e}")

        report["params"][name] = {
            "shape": list(arr.shape),
            "autograd_allclose": auto_close,
            "max_autograd_err": max_auto_err,
            "numerical_allclose": num_close,
            "max_numerical_err": max_num_err,
        }
    return report


def parse_args() -> argparse.Namespace:
    """CLI 인자를 파싱합니다."""
    parser = argparse.ArgumentParser(description="수동 역전파 vs Autograd 자동 검증기")
    parser.add_argument("--epochs", type=int, default=5, help="반복 검증 시드 라운드 수")
    parser.add_argument("--dry-run", action="store_true", help="1회 빠른 검증만 수행")
    return parser.parse_args()


def main() -> None:
    """여러 시드에 대해 기울기 검증을 수행하고 리포트를 저장합니다."""
    args = parse_args()
    set_seed(DEFAULT_SEED)
    rounds = 1 if args.dry_run else max(1, args.epochs)

    trials: list[dict[str, Any]] = []
    with timer("autograd_verification") as stats:
        for idx in range(rounds):
            res = verify_trial(seed=DEFAULT_SEED + idx)
            trials.append(res)
            max_err = max(p["max_autograd_err"] for p in res["params"].values())
            logger.info("Trial %d/%d PASS | max_autograd_err=%.3e", idx + 1, rounds, max_err)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUTPUT_DIR / "ch03_l2_autograd_verify.json"
    payload = {"rounds": rounds, "elapsed_ms": stats["elapsed_ms"], "trials": trials}
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    logger.info("검증 리포트 저장 완료: %s", out_path)


if __name__ == "__main__":
    main()
