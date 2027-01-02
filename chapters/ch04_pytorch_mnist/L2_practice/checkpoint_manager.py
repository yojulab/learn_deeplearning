"""Best Val Loss 기준 체크포인트 저장/재개(Resume) 및 Early Stopping 관리자."""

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

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from shared.config import CHECKPOINT_DIR, DEFAULT_SEED, OUTPUT_DIR, get_device
from shared.utils import get_logger, make_synthetic_mnist, plot_training_curves, set_seed, timer

logger = get_logger("ch04.checkpoint_manager")


class SimpleDigitMLP(nn.Module):
    """체크포인트 저장/재개 검증용 경량 MNIST MLP."""

    def __init__(self, hidden_dim: int = 128, num_classes: int = 10) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Flatten(),
            nn.Linear(28 * 28, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """순전파: x ``(B, 1, 28, 28)`` -> logits ``(B, 10)``."""
        return self.net(x)


class CheckpointManager:
    """Best Val Loss 추적, last/best 체크포인트 저장 및 Early Stopping을 관리합니다."""

    def __init__(
        self,
        ckpt_dir: Path,
        patience: int = 3,
        min_delta: float = 1e-4,
    ) -> None:
        self.ckpt_dir = ckpt_dir
        self.ckpt_dir.mkdir(parents=True, exist_ok=True)
        self.patience = max(1, patience)
        self.min_delta = min_delta

        self.best_val_loss = float("inf")
        self.best_epoch = 0
        self.bad_epochs = 0

    @property
    def best_path(self) -> Path:
        """최적 검증 손실 모델 체크포인트 경로."""
        return self.ckpt_dir / "best_model.pt"

    @property
    def last_path(self) -> Path:
        """가장 최근 에폭 체크포인트 경로 (Resume 용도)."""
        return self.ckpt_dir / "last_model.pt"

    def step(
        self,
        val_loss: float,
        model: nn.Module,
        optimizer: torch.optim.Optimizer,
        epoch: int,
        extra_metrics: dict[str, Any] | None = None,
    ) -> tuple[bool, bool]:
        """현재 에폭 결과를 기록하고 (improved, should_stop)을 반환합니다."""
        improved = val_loss < (self.best_val_loss - self.min_delta)
        if improved:
            self.best_val_loss = val_loss
            self.best_epoch = epoch
            self.bad_epochs = 0
        else:
            self.bad_epochs += 1

        payload = {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "best_val_loss": self.best_val_loss,
            "best_epoch": self.best_epoch,
            "bad_epochs": self.bad_epochs,
            "val_loss": val_loss,
            "metrics": extra_metrics or {},
        }
        torch.save(payload, self.last_path)
        if improved:
            torch.save(payload, self.best_path)

        should_stop = self.bad_epochs >= self.patience
        return improved, should_stop

    def restore(
        self,
        ckpt_path: Path,
        model: nn.Module,
        optimizer: torch.optim.Optimizer | None = None,
        map_location: str | torch.device = "cpu",
    ) -> int:
        """저장된 체크포인트에서 모델/옵티마이저/EarlyStopping 상태를 복원하고 다음 에폭을 반환합니다."""
        # 보안상 weights_only=True로 텐서/기본 타입만 안전하게 역직렬화
        ckpt = torch.load(ckpt_path, map_location=map_location, weights_only=True)
        model.load_state_dict(ckpt["model_state_dict"])
        if optimizer is not None and "optimizer_state_dict" in ckpt:
            optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        self.best_val_loss = float(ckpt.get("best_val_loss", float("inf")))
        self.best_epoch = int(ckpt.get("best_epoch", 0))
        self.bad_epochs = int(ckpt.get("bad_epochs", 0))
        return int(ckpt["epoch"]) + 1


def _run_phase(
    start_epoch: int,
    end_epoch: int,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    train_loader: DataLoader,
    val_loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    manager: CheckpointManager,
    history: dict[str, list[float]],
) -> tuple[bool, int]:
    """지정 에폭 구간을 학습하며 체크포인트 저장 및 조기 종료 여부를 반환합니다."""
    stopped_early = False
    last_epoch = start_epoch - 1

    for epoch in range(start_epoch, end_epoch + 1):
        model.train()
        tr_loss_sum, tr_n = 0.0, 0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)  # (B, 1, 28, 28), (B,)
            optimizer.zero_grad()
            logits = model(x)  # (B, 10)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()
            tr_loss_sum += float(loss.item()) * int(y.size(0))
            tr_n += int(y.size(0))
        tr_loss = tr_loss_sum / max(tr_n, 1)

        model.eval()
        va_loss_sum, va_correct, va_n = 0.0, 0, 0
        with torch.no_grad():
            for x, y in val_loader:
                x, y = x.to(device), y.to(device)
                logits = model(x)  # (B, 10)
                loss = criterion(logits, y)
                va_loss_sum += float(loss.item()) * int(y.size(0))
                va_correct += int((logits.argmax(dim=1) == y).sum().item())
                va_n += int(y.size(0))
        va_loss = va_loss_sum / max(va_n, 1)
        va_acc = va_correct / max(va_n, 1)

        history["train_losses"].append(tr_loss)
        history["val_losses"].append(va_loss)
        improved, should_stop = manager.step(
            val_loss=va_loss,
            model=model,
            optimizer=optimizer,
            epoch=epoch,
            extra_metrics={"val_acc": round(va_acc, 4)},
        )
        last_epoch = epoch
        logger.info(
            "[Epoch %d] tr_loss=%.4f | val_loss=%.4f | val_acc=%.4f | improved=%s | bad=%d/%d",
            epoch,
            tr_loss,
            va_loss,
            va_acc,
            improved,
            manager.bad_epochs,
            manager.patience,
        )
        if should_stop:
            stopped_early = True
            logger.info("Early Stopping 발동 (epoch=%d, best_epoch=%d)", epoch, manager.best_epoch)
            break

    return stopped_early, last_epoch


def parse_args() -> argparse.Namespace:
    """CLI 인자를 파싱합니다."""
    parser = argparse.ArgumentParser(description="체크포인트 저장/재개 및 Early Stopping 실습")
    parser.add_argument("--epochs", type=int, default=6, help="전체 학습 목표 에폭 수")
    parser.add_argument("--patience", type=int, default=3, help="Early Stopping 허용 횟수")
    parser.add_argument("--dry-run", action="store_true", help="1+1 에폭 Resume 스모크 검증")
    return parser.parse_args()


def main() -> None:
    """1단계 학습 -> 중단 -> 2단계 Resume -> Best 모델 검증 시나리오를 실행합니다."""
    args = parse_args()
    set_seed(DEFAULT_SEED)
    device = get_device()

    total_epochs = 2 if args.dry_run else max(2, args.epochs)
    interrupt_epoch = max(1, total_epochs // 2)
    ckpt_dir = CHECKPOINT_DIR / "ch04_mnist"

    images, labels = make_synthetic_mnist(n_samples=400, image_size=28, seed=DEFAULT_SEED)
    train_loader = DataLoader(
        TensorDataset(images[:320], labels[:320]), batch_size=32, shuffle=True
    )
    val_loader = DataLoader(
        TensorDataset(images[320:], labels[320:]), batch_size=32, shuffle=False
    )
    criterion = nn.CrossEntropyLoss()

    history: dict[str, list[float]] = {"train_losses": [], "val_losses": []}
    manager = CheckpointManager(ckpt_dir=ckpt_dir, patience=args.patience)

    with timer("checkpoint_resume_demo") as stats:
        logger.info("=== Phase 1: 초기 학습 (1 -> %d epoch) ===", interrupt_epoch)
        model_p1 = SimpleDigitMLP().to(device)
        opt_p1 = torch.optim.AdamW(model_p1.parameters(), lr=1e-3)
        stopped, last_ep = _run_phase(
            1, interrupt_epoch, model_p1, opt_p1, train_loader, val_loader,
            criterion, device, manager, history,
        )

        resumed_from = None
        if not stopped and last_ep < total_epochs:
            logger.info(
                "=== Phase 2: last_model.pt에서 Resume (%d -> %d epoch) ===",
                last_ep + 1,
                total_epochs,
            )
            model_p2 = SimpleDigitMLP().to(device)
            opt_p2 = torch.optim.AdamW(model_p2.parameters(), lr=1e-3)
            resumed_from = manager.restore(manager.last_path, model_p2, opt_p2, map_location=device)
            _, last_ep = _run_phase(
                resumed_from, total_epochs, model_p2, opt_p2, train_loader, val_loader,
                criterion, device, manager, history,
            )

        # 최종 Best 체크포인트 무결성 확인
        best_model = SimpleDigitMLP().to(device)
        manager.restore(manager.best_path, best_model, optimizer=None, map_location=device)

    curve_path = plot_training_curves(
        history["train_losses"],
        history["val_losses"],
        out_name="ch04_l2_checkpoint_curves.png",
        title="Checkpoint Save & Resume Training Curves",
    )
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    report_path = OUTPUT_DIR / "ch04_l2_checkpoint_report.json"
    report = {
        "device": str(device),
        "total_epochs_target": total_epochs,
        "resumed_start_epoch": resumed_from,
        "final_epoch_executed": last_ep,
        "best_epoch": manager.best_epoch,
        "best_val_loss": round(manager.best_val_loss, 5),
        "best_ckpt": str(manager.best_path),
        "last_ckpt": str(manager.last_path),
        "curves_png": str(curve_path),
        "elapsed_ms": stats["elapsed_ms"],
    }
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    logger.info("체크포인트 검증 리포트 저장: %s", report_path)


if __name__ == "__main__":
    main()
