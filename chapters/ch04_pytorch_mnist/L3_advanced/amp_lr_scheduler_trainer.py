"""Linear Warmup + Cosine Annealing LR 스케줄러, Gradient Clipping, torch.amp 혼합 정밀도 학습기."""

from __future__ import annotations

import argparse
import json
import math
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
from torch.utils.data import DataLoader, TensorDataset

from shared.config import DEFAULT_SEED, OUTPUT_DIR, get_device
from shared.metrics import compute_classification_metrics
from shared.utils import (
    get_logger,
    make_synthetic_mnist,
    plot_training_curves,
    save_and_maybe_show,
    set_seed,
    timer,
)

logger = get_logger("ch04.amp_lr_scheduler_trainer")


class ResidualMLP(nn.Module):
    """LayerNorm과 잔차 연결을 포함한 안정형 MNIST MLP 모델."""

    def __init__(self, hidden_dim: int = 256, num_classes: int = 10) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            nn.Flatten(),
            nn.Linear(28 * 28, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
        )
        self.block = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.head = nn.Linear(hidden_dim, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """순전파: x ``(B, 1, 28, 28)`` -> logits ``(B, 10)``."""
        h = self.stem(x)  # (B, H)
        h = h + self.block(h)  # (B, H)
        return self.head(h)  # (B, 10)


def build_warmup_cosine_scheduler(
    optimizer: torch.optim.Optimizer,
    total_steps: int,
    warmup_steps: int,
    min_lr_ratio: float = 0.05,
) -> torch.optim.lr_scheduler.LambdaLR:
    """스텝 단위 Linear Warmup + Cosine Annealing 학습률 스케줄러를 생성합니다."""
    safe_total = max(1, total_steps)
    safe_warmup = max(0, min(warmup_steps, safe_total - 1))

    def lr_lambda(step: int) -> float:
        if safe_warmup > 0 and step < safe_warmup:
            return float(step + 1) / float(safe_warmup)
        progress = float(step - safe_warmup) / float(max(1, safe_total - safe_warmup))
        progress = min(max(progress, 0.0), 1.0)
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return min_lr_ratio + (1.0 - min_lr_ratio) * cosine

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)


def _create_grad_scaler(device_type: str, enabled: bool) -> Any:
    """PyTorch 버전 호환을 고려해 GradScaler를 생성합니다."""
    if hasattr(torch, "amp") and hasattr(torch.amp, "GradScaler"):
        return torch.amp.GradScaler(device_type, enabled=enabled)
    return torch.cuda.amp.GradScaler(enabled=enabled)


def plot_lr_and_grad_norms(
    lrs: list[float],
    pre_clip_norms: list[float],
    post_clip_norms: list[float],
    max_grad_norm: float,
    out_name: str,
) -> Path:
    """스텝별 학습률 스케줄과 클리핑 전후 Gradient Norm을 시각화합니다."""
    steps = list(range(1, len(lrs) + 1))
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.0))

    axes[0].plot(steps, lrs, color="tab:purple", linewidth=1.8)
    axes[0].set_title("Linear Warmup + Cosine Annealing LR")
    axes[0].set_xlabel("Optimizer Step")
    axes[0].set_ylabel("Learning Rate")
    axes[0].grid(alpha=0.3)

    axes[1].plot(steps, pre_clip_norms, label="Pre-clip Norm", alpha=0.8)
    axes[1].plot(steps, post_clip_norms, label="Post-clip Norm", linestyle="--")
    axes[1].axhline(
        max_grad_norm, color="crimson", linestyle=":", label=f"Clip Max ({max_grad_norm})"
    )
    axes[1].set_title("Gradient Norm Before/After Clipping")
    axes[1].set_xlabel("Optimizer Step")
    axes[1].set_ylabel("L2 Norm")
    axes[1].grid(alpha=0.3)
    axes[1].legend(fontsize=8)

    fig.tight_layout()
    return save_and_maybe_show(fig, out_name)


def parse_args() -> argparse.Namespace:
    """CLI 인자를 파싱합니다."""
    parser = argparse.ArgumentParser(description="AMP + Warmup Cosine LR + Grad Clipping 학습기")
    parser.add_argument("--epochs", type=int, default=6, help="총 학습 에폭 수")
    parser.add_argument("--warmup-epochs", type=int, default=2, help="선형 웜업 에폭 수")
    parser.add_argument("--max-grad-norm", type=float, default=1.0, help="기울기 L2 클리핑 임계값")
    parser.add_argument("--lr", type=float, default=2e-3, help="최대 학습률")
    parser.add_argument("--no-amp", action="store_true", help="AMP 비활성화 (FP32 강제)")
    parser.add_argument("--dry-run", action="store_true", help="빠른 2에폭 스모크 검증")
    return parser.parse_args()


def main() -> None:
    """AMP, LR 스케줄러, Gradient Clipping 통합 학습 파이프라인을 실행합니다."""
    args = parse_args()
    set_seed(DEFAULT_SEED)
    device = get_device()

    epochs = 2 if args.dry_run else max(1, args.epochs)
    n_samples = 160 if args.dry_run else 600
    images, labels = make_synthetic_mnist(n_samples=n_samples, image_size=28, seed=DEFAULT_SEED)
    split = int(n_samples * 0.8)
    train_loader = DataLoader(
        TensorDataset(images[:split], labels[:split]), batch_size=32, shuffle=True
    )
    val_loader = DataLoader(
        TensorDataset(images[split:], labels[split:]), batch_size=32, shuffle=False
    )

    model = ResidualMLP(hidden_dim=256, num_classes=10).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-2)

    steps_per_epoch = max(1, len(train_loader))
    total_steps = epochs * steps_per_epoch
    warmup_steps = min(args.warmup_epochs, max(0, epochs - 1)) * steps_per_epoch
    scheduler = build_warmup_cosine_scheduler(optimizer, total_steps, warmup_steps)

    # 디바이스별 AMP 설정: CUDA는 float16+GradScaler, CPU는 bfloat16, MPS는 안전하게 FP32 폴백
    use_amp = (not args.no_amp) and device.type in {"cuda", "cpu"}
    amp_dtype = torch.float16 if device.type == "cuda" else torch.bfloat16
    use_scaler = use_amp and (device.type == "cuda")
    scaler = _create_grad_scaler(device.type, enabled=use_scaler)

    lrs, pre_norms, post_norms = [], [], []
    tr_losses, va_losses, tr_accs, va_accs = [], [], [], []
    last_y_true: list[int] = []
    last_y_pred: list[int] = []

    with timer("amp_lr_scheduler_trainer") as stats:
        for epoch in range(1, epochs + 1):
            model.train()
            tr_loss_sum, tr_correct, tr_n = 0.0, 0, 0
            for x, y in train_loader:
                x, y = x.to(device), y.to(device)  # (B, 1, 28, 28), (B,)
                optimizer.zero_grad()

                with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                    logits = model(x)  # (B, 10)
                    loss = criterion(logits, y)

                # 혼합 정밀도(AMP)로 순전파 메모리·연산 효율을 높이고 기울기는 클리핑 전 unscale
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                pre_norm = float(nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm))
                post_norm = float(
                    math.sqrt(
                        sum(
                            float(p.grad.detach().norm(2).item() ** 2)
                            for p in model.parameters()
                            if p.grad is not None
                        )
                    )
                )
                scaler.step(optimizer)
                scaler.update()
                scheduler.step()

                lrs.append(float(optimizer.param_groups[0]["lr"]))
                pre_norms.append(pre_norm)
                post_norms.append(post_norm)

                bs = int(y.size(0))
                tr_loss_sum += float(loss.item()) * bs
                tr_correct += int((logits.argmax(dim=1) == y).sum().item())
                tr_n += bs

            model.eval()
            va_loss_sum, va_correct, va_n = 0.0, 0, 0
            epoch_true, epoch_pred = [], []
            with torch.no_grad():
                for x, y in val_loader:
                    x, y = x.to(device), y.to(device)
                    with torch.amp.autocast(
                        device_type=device.type, dtype=amp_dtype, enabled=use_amp
                    ):
                        logits = model(x)  # (B, 10)
                        loss = criterion(logits, y)
                    preds = logits.argmax(dim=1)  # (B,)
                    bs = int(y.size(0))
                    va_loss_sum += float(loss.item()) * bs
                    va_correct += int((preds == y).sum().item())
                    va_n += bs
                    epoch_true.extend(y.cpu().tolist())
                    epoch_pred.extend(preds.cpu().tolist())

            last_y_true, last_y_pred = epoch_true, epoch_pred
            tr_losses.append(tr_loss_sum / max(tr_n, 1))
            va_losses.append(va_loss_sum / max(va_n, 1))
            tr_accs.append(tr_correct / max(tr_n, 1))
            va_accs.append(va_correct / max(va_n, 1))
            logger.info(
                "[Epoch %d/%d] lr=%.2e | tr_loss=%.4f | val_loss=%.4f val_acc=%.4f",
                epoch,
                epochs,
                lrs[-1],
                tr_losses[-1],
                va_losses[-1],
                va_accs[-1],
            )

    metrics = compute_classification_metrics(last_y_true, last_y_pred, num_classes=10)
    sched_png = plot_lr_and_grad_norms(
        lrs, pre_norms, post_norms, args.max_grad_norm, "ch04_l3_amp_lr_schedule.png"
    )
    curve_png = plot_training_curves(
        tr_losses, va_losses, tr_accs, va_accs, out_name="ch04_l3_amp_training_curves.png"
    )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    report_path = OUTPUT_DIR / "ch04_l3_amp_report.json"
    report = {
        "device": str(device),
        "amp_enabled": use_amp,
        "amp_dtype": str(amp_dtype),
        "epochs": epochs,
        "elapsed_ms": stats["elapsed_ms"],
        "metrics": metrics,
        "artifacts": {"schedule_png": str(sched_png), "curves_png": str(curve_png)},
    }
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    logger.info("AMP 학습 리포트 저장 완료: %s", report_path)


if __name__ == "__main__":
    main()
