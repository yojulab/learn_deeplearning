"""ch03 Beginner: Micro scalar Autograd value node and modern activation functions."""

from __future__ import annotations

import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import numpy as np
from scipy.special import erf

from shared.env_config import print_report, seed_everything


class Value:
    def __init__(self, data: float, _children: tuple[Value, ...] = ()) -> None:
        self.data = float(data)
        self.grad = 0.0
        self._backward = lambda: None
        self._prev = set(_children)

    def __add__(self, other: Value) -> Value:
        out = Value(self.data + other.data, (self, other))

        def _backward() -> None:
            self.grad += out.grad
            other.grad += out.grad

        out._backward = _backward
        return out

    def __mul__(self, other: Value) -> Value:
        out = Value(self.data * other.data, (self, other))

        def _backward() -> None:
            self.grad += other.data * out.grad
            other.grad += self.data * out.grad

        out._backward = _backward
        return out

    def backward(self) -> None:
        topo: list[Value] = []
        visited: set[Value] = set()

        def build(v: Value) -> None:
            if v not in visited:
                visited.add(v)
                for c in v._prev:
                    build(c)
                topo.append(v)

        build(self)
        self.grad = 1.0
        for v in reversed(topo):
            v._backward()


def run_beginner() -> dict:
    seed_everything(42)
    a, b, c = Value(2.0), Value(-3.0), Value(10.0)
    y = a * b + c
    y.backward()

    x = np.linspace(-3.0, 3.0, 64)
    gelu = 0.5 * x * (1.0 + erf(x / np.sqrt(2.0)))
    silu = x / (1.0 + np.exp(-x))
    return {
        "mode": "beginner",
        "autograd_y": y.data,
        "grad_a": a.grad,
        "grad_b": b.grad,
        "gelu_mean": round(float(gelu.mean()), 4),
        "silu_mean": round(float(silu.mean()), 4),
    }


if __name__ == "__main__":
    print_report("ch03 Beginner", run_beginner())
