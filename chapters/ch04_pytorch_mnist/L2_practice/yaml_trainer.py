"""YAML/Dict 설정 주입 기반 모듈형 MNIST MLP 학습·검증 엔진 (`shared` 연동)."""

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
import yaml
from torch.utils.data import DataLoader, TensorDataset

from shared.config import DEFAULT_SEED, OUTPUT_DIR, get_device
from shared.metrics import compute_classification_metrics
from shared.utils import (
    get_logger,
    make_synthetic_mnist,
    plot_confusion_matrix,
    plot_training_curves,
    set_seed,
    timer,
)

logger = get_logger("ch04.yaml_trainer")
DEFAULT_YAML_PATH = Path(__file__).resolve().with_name("default_mnist_mlp.yaml")


class ConfigurableMLP(nn.Module):
    """YAML 설정의 hidden_dims/dropout을 동적으로 반영하는 MLP 분류기."""

    def __init__(
        self,
        input_dim: int,
        hidden_dims: list[int],
        num_classes: int,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        layers: list[nn.Module] = [nn.Flatten()]
        curr = input_dim
        for h_dim in hidden_dims:
            layers.extend([nn.Linear(curr, h_dim), nn.ReLU(), nn.Dropout(dropout)])
            curr = h_dim
        layers.append(nn.Linear(curr, num_classes))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """순전파: x ``(B, 1, 28, 28)`` -> logits ``(B, C)``."""
        return self.net(x)


def load_config(
    config_path: Path | None, overrides: dict[str, Any] | None = None
) -> dict[str, Any]:
    """YAML 설정 파일을 로드하고 CLI/코드 오버라이드를 병합합니다."""
    path = config_path or DEFAULT_YAML_PATH
    cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
    if overrides:
        for section, values in overrides.items():
            if isinstance(values, dict) and isinstance(cfg.get(section), dict):
                cfg[section].update(values)
            else:
                cfg[section] = values
    return cfg


def build_dataloaders(cfg: dict[str, Any]) -> tuple[DataLoader, DataLoader]:
    """설정에 따라 오프라인 합성 또는 torchvision MNIST DataLoader를 구성합니다."""
    data_cfg = cfg["data"]
    seed = int(cfg.get("seed", DEFAULT_SEED))
    batch_size = int(data_cfg["batch_size"])

    if bool(data_cfg.get("use_torchvision", False)):
        from torchvision import datasets, transforms

        tfm = transforms.ToTensor()
        raw_dir = OUTPUT_DIR.parent / "mnist_raw"
        train_ds = datasets.MNIST(root=str(raw_dir), train=True, download=True, transform=tfm)
        val_ds = datasets.MNIST(root=str(raw_dir), train=False, download=True, transform=tfm)
    else:
        n_samples = int(data_cfg["num_samples"])
        image_size = int(data_cfg["image_size"])
        images, labels = make_synthetic_mnist(
            n_samples=n_samples, image_size=image_size, seed=seed
        )  # (N, 1, H, W), (N,)
        val_n = max(10, int(round(n_samples * float(data_cfg["val_ratio"]))))
        split = n_samples - val_n
        train_ds = TensorDataset(images[:split], labels[:split])
        val_ds = TensorDataset(images[split:], labels[split:])

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)
    return train_loader, val_loader


def build_optimizer(model: nn.Module, train_cfg: dict[str, Any]) -> torch.optim.Optimizer:
    """설정 문자열에 맞는 옵티마이저를 생성합니다."""
    opt_name = str(train_cfg.get("optimizer", "adamw")).lower()
    lr = float(train_cfg["lr"])
    wd = float(train_cfg.get("weight_decay", 0.0))
    if opt_name == "sgd":
        return torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9, weight_decay=wd)
    if opt_name == "adam":
        return torch.optim.Adam(model.parameters(), lr=lr, weight_decay=wd)
    return torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)


def run_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None = None,
) -> tuple[float, float, list[int], list[int]]:
    """단일 학습 또는 검증 에폭을 실행하고 손실, 정확도, 예측/정답 리스트를 반환합니다."""
    is_train = optimizer is not None
    model.train(is_train)

    total_loss = 0.0
    total_count = 0
    y_true_all: list[int] = []
    y_pred_all: list[int] = []

    # 학습 시에는 grad 추적 활성화, 검증 시에는 비활성화해 메모리·연산량 절감
    with torch.set_grad_enabled(is_train):
        for x, y in loader:
            x = x.to(device)  # (B, 1, 28, 28)
            y = y.to(device)  # (B,)
            if optimizer is not None:
                optimizer.zero_grad()
            logits = model(x)  # (B, C)
            loss = criterion(logits, y)
            if optimizer is not None:
                loss.backward()
                optimizer.step()

            batch_n = int(y.size(0))
            preds = logits.argmax(dim=1)  # (B,)
            total_loss += float(loss.item()) * batch_n
            total_count += batch_n
            y_true_all.extend(y.detach().cpu().tolist())
            y_pred_all.extend(preds.detach().cpu().tolist())

    correct = sum(1 for yt, yp in zip(y_true_all, y_pred_all) if yt == yp)
    return (
        total_loss / max(total_count, 1),
        correct / max(total_count, 1),
        y_true_all,
        y_pred_all,
    )


def train_from_config(cfg: dict[str, Any]) -> dict[str, Any]:
    """주입된 설정 dict 기반으로 전체 학습·평가·아티팩트 저장을 수행합니다."""
    seed = int(cfg.get("seed", DEFAULT_SEED))
    set_seed(seed)
    device = get_device(str(cfg.get("device", "auto")))

    train_loader, val_loader = build_dataloaders(cfg)
    model_cfg = cfg["model"]
    model = ConfigurableMLP(
        input_dim=int(model_cfg["input_dim"]),
        hidden_dims=[int(h) for h in model_cfg["hidden_dims"]],
        num_classes=int(model_cfg["num_classes"]),
        dropout=float(model_cfg.get("dropout", 0.2)),
    ).to(device)

    train_cfg = cfg["training"]
    epochs = int(train_cfg["epochs"])
    criterion = nn.CrossEntropyLoss()
    optimizer = build_optimizer(model, train_cfg)

    tr_losses, va_losses, tr_accs, va_accs = [], [], [], []
    last_y_true: list[int] = []
    last_y_pred: list[int] = []

    with timer("yaml_trainer") as stats:
        for epoch in range(1, epochs + 1):
            tr_loss, tr_acc, _, _ = run_epoch(model, train_loader, criterion, device, optimizer)
            va_loss, va_acc, y_true, y_pred = run_epoch(model, val_loader, criterion, device)
            tr_losses.append(tr_loss)
            va_losses.append(va_loss)
            tr_accs.append(tr_acc)
            va_accs.append(va_acc)
            last_y_true = y_true
            last_y_pred = y_pred
            logger.info(
                "[Epoch %d/%d] tr_loss=%.4f tr_acc=%.4f | val_loss=%.4f val_acc=%.4f",
                epoch,
                epochs,
                tr_loss,
                tr_acc,
                va_loss,
                va_acc,
            )

    class_names = [str(i) for i in range(int(model_cfg["num_classes"]))]
    metrics = compute_classification_metrics(last_y_true, last_y_pred, class_names=class_names)
    curve_path = plot_training_curves(
        tr_losses,
        va_losses,
        tr_accs,
        va_accs,
        out_name="ch04_l2_yaml_trainer_curves.png",
        title=f"YAML Trainer ({cfg['experiment_name']})",
    )
    cm_path = plot_confusion_matrix(
        metrics["confusion_matrix"],
        class_names=class_names,
        out_name="ch04_l2_yaml_trainer_cm.png",
        title="MNIST MLP Validation Confusion Matrix",
    )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    report_path = OUTPUT_DIR / "ch04_l2_yaml_trainer_report.json"
    report = {
        "experiment_name": cfg["experiment_name"],
        "device": str(device),
        "elapsed_ms": stats["elapsed_ms"],
        "final_val_loss": round(va_losses[-1], 4),
        "metrics": metrics,
        "artifacts": {"curves": str(curve_path), "confusion_matrix": str(cm_path)},
    }
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    logger.info("리포트 저장 완료: %s", report_path)
    return report


def parse_args() -> argparse.Namespace:
    """CLI 인자를 파싱합니다."""
    parser = argparse.ArgumentParser(description="YAML 설정 주입 모듈형 MNIST MLP 학습기")
    parser.add_argument("--config", type=Path, default=DEFAULT_YAML_PATH, help="YAML 설정 파일 경로")
    parser.add_argument("--epochs", type=int, default=None, help="YAML 에폭 수 덮어쓰기")
    parser.add_argument("--dry-run", action="store_true", help="빠른 2에폭 스모크 검증 실행")
    return parser.parse_args()


def main() -> None:
    """YAML 설정을 로드하고 학습 파이프라인을 실행합니다."""
    args = parse_args()
    overrides: dict[str, Any] = {"training": {}}
    if args.dry_run:
        overrides["training"]["epochs"] = 2
        overrides["data"] = {"num_samples": 160}
    elif args.epochs is not None:
        overrides["training"]["epochs"] = max(1, args.epochs)

    cfg = load_config(args.config, overrides=overrides)
    train_from_config(cfg)


if __name__ == "__main__":
    main()
