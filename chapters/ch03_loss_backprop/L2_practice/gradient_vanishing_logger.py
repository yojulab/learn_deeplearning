"""층 깊이(5층 vs 20층)와 활성화 함수에 따른 레이어별 Gradient Norm 소실/안정화 로거."""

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

import matplotlib

matplotlib.use("Agg", force=False)
import matplotlib.pyplot as plt
import torch
import torch.nn as nn

from shared.config import DEFAULT_SEED, OUTPUT_DIR, get_device
from shared.utils import get_logger, save_and_maybe_show, set_seed, timer

logger = get_logger("ch03.gradient_vanishing_logger")


class DeepProbeMLP(nn.Module):
    """기울기 소실/유지 실험용 가변 깊이 MLP 모델."""

    def __init__(
        self,
        in_dim: int,
        hidden_dim: int,
        num_classes: int,
        num_layers: int,
        activation: str = "sigmoid",
    ) -> None:
        super().__init__()
        self.activation_name = activation.lower()
        layers: list[nn.Module] = []
        curr_dim = in_dim
        for _ in range(num_layers - 1):
            linear = nn.Linear(curr_dim, hidden_dim)
            # Sigmoid는 Xavier 초기화, ReLU는 Kaiming(He) 초기화를 적용해 공정하게 비교
            if self.activation_name == "sigmoid":
                nn.init.xavier_uniform_(linear.weight)
                act: nn.Module = nn.Sigmoid()
            elif self.activation_name == "relu":
                nn.init.kaiming_uniform_(linear.weight, nonlinearity="relu")
                act = nn.ReLU()
            else:
                raise ValueError(f"지원하지 않는 활성화 함수: {activation}")
            nn.init.zeros_(linear.bias)
            layers.extend([linear, act])
            curr_dim = hidden_dim

        head = nn.Linear(curr_dim, num_classes)
        nn.init.xavier_uniform_(head.weight)
        nn.init.zeros_(head.bias)
        layers.append(head)
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """순전파: x ``(B, D)`` -> logits ``(B, C)``."""
        return self.net(x)

    def collect_weight_grad_norms(self) -> list[float]:
        """입력층부터 출력층 순서로 Linear weight의 L2 Gradient Norm을 수집합니다."""
        norms: list[float] = []
        for mod in self.net:
            if isinstance(mod, nn.Linear) and mod.weight.grad is not None:
                norms.append(float(mod.weight.grad.detach().norm(2).item()))
        return norms


def measure_gradient_norms(
    num_layers: int,
    activation: str,
    steps: int,
    device: torch.device,
) -> list[float]:
    """지정한 깊이/활성화 조합으로 학습 스텝을 실행하고 평균 레이어 Gradient Norm을 반환합니다."""
    in_dim = 64
    hidden_dim = 64
    num_classes = 10
    batch_size = 32

    model = DeepProbeMLP(
        in_dim=in_dim,
        hidden_dim=hidden_dim,
        num_classes=num_classes,
        num_layers=num_layers,
        activation=activation,
    ).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.05)

    acc_norms = [0.0 for _ in range(num_layers)]
    for _ in range(steps):
        x = torch.randn(batch_size, in_dim, device=device)  # (B, 64)
        y = torch.randint(0, num_classes, (batch_size,), device=device)  # (B,)
        optimizer.zero_grad()
        logits = model(x)  # (B, 10)
        loss = criterion(logits, y)
        loss.backward()

        step_norms = model.collect_weight_grad_norms()
        for idx, val in enumerate(step_norms):
            acc_norms[idx] += val
        optimizer.step()

    return [val / float(steps) for val in acc_norms]


def plot_grad_norms(results: dict[str, list[float]], out_name: str) -> Path:
    """레이어별 Gradient Norm(로그 스케일) 비교 그래프를 저장합니다."""
    fig, ax = plt.subplots(figsize=(8.4, 4.6))
    for label, norms in results.items():
        layer_indices = list(range(1, len(norms) + 1))
        ax.plot(layer_indices, norms, marker="o", markersize=4, label=label)

    ax.set_yscale("log")  # 층별 기울기 크기가 수 자릿수 차이날 수 있어 로그 축 사용
    ax.set_title("Layer-wise Weight Gradient Norm (5-Layer vs 20-Layer)")
    ax.set_xlabel("Layer Index (1 = Input-side, Last = Output Head)")
    ax.set_ylabel("L2 Gradient Norm (log scale)")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend()
    fig.tight_layout()
    return save_and_maybe_show(fig, out_name)


def parse_args() -> argparse.Namespace:
    """CLI 인자를 파싱합니다."""
    parser = argparse.ArgumentParser(description="5층 vs 20층 Gradient Norm 로거")
    parser.add_argument("--epochs", type=int, default=5, help="평균 측정 스텝 수")
    parser.add_argument("--dry-run", action="store_true", help="1스텝 빠른 검증 실행")
    return parser.parse_args()


def main() -> None:
    """4가지(5층/20층 x Sigmoid/ReLU) 모델의 기울기 분포를 비교 로깅합니다."""
    args = parse_args()
    set_seed(DEFAULT_SEED)
    device = get_device()
    steps = 1 if args.dry_run else max(1, args.epochs)

    configs = [
        ("5L_Sigmoid", 5, "sigmoid"),
        ("20L_Sigmoid", 20, "sigmoid"),
        ("5L_ReLU", 5, "relu"),
        ("20L_ReLU", 20, "relu"),
    ]
    results: dict[str, list[float]] = {}
    summary: dict[str, Any] = {}

    with timer("grad_norm_logging") as stats:
        for name, depth, act in configs:
            norms = measure_gradient_norms(depth, act, steps=steps, device=device)
            results[name] = norms
            ratio = norms[0] / max(norms[-1], 1e-12)
            summary[name] = {
                "first_layer_norm": round(norms[0], 8),
                "last_layer_norm": round(norms[-1], 8),
                "first_to_last_ratio": round(ratio, 8),
            }
            logger.info(
                "%s | layer1=%.3e, last=%.3e, ratio(L1/Last)=%.3e",
                name,
                norms[0],
                norms[-1],
                ratio,
            )

    fig_path = plot_grad_norms(results, "ch03_l2_gradient_vanishing.png")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    json_path = OUTPUT_DIR / "ch03_l2_grad_norms.json"
    json_path.write_text(
        json.dumps(
            {
                "device": str(device),
                "steps": steps,
                "elapsed_ms": stats["elapsed_ms"],
                "summary": summary,
                "layer_norms": results,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    logger.info("시각화=%s, JSON=%s", fig_path, json_path)


if __name__ == "__main__":
    main()
