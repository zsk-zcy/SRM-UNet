"""Train the fixed SRM-UNet model.

This cleaned training entry uses only the full SRM-UNet. Ablation switches and
comparison-model plumbing from the research workspace are intentionally removed.
"""

from __future__ import annotations

import json
import os
import random
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import torch
from torch.amp import GradScaler, autocast

from DataLoading import create_segmentation_dataloaders
from loss import (
    SegmentationLoss,
    compute_boundary_loss,
    compute_deep_supervision_loss,
    compute_main_loss,
)
from metric.segmentation_metrics import SegmentationMetricMeter
from models.SRM_Unet import creatUnet


SCALAR_METRIC_KEYS = ("loss", "dice", "miou", "accuracy", "sensitivity", "specificity")


# Pick the dataset normalization you need.
# PH2
MEAN = [0.7535, 0.5766, 0.4886]
STD = [0.1967, 0.1934, 0.1987]

# ISIC2017
# MEAN = [0.7081, 0.5808, 0.5366]
# STD = [0.1536, 0.1619, 0.1767]

# ISIC2018
# MEAN = [0.7080, 0.5694, 0.5366]
# STD = [0.1536, 0.1677, 0.1853]


CONFIG: Dict[str, Any] = {
    "image_path": r"G:/Data/PH2/archive (2)/trainx",
    "mask_path": r"G:/Data/PH2/archive (2)/trainy",
    "mask_suffixes": ["", "_mask", "-mask", "_seg", "_segmentation", "_label", "_lesion", "_Segmentation"],
    "val_split": 0.1,
    "test_split": 0.2,
    "img_size": 256,
    "normalize": True,
    "mean": MEAN,
    "std": STD,
    "model_type": "SRM_UNet",
    "features": [16, 24, 32, 40, 48],
    "num_classes": 1,
    "dropout": 0.0,
    "deep_supervision_weights": [1.0, 0.1, 0.2, 0.3, 0.4],
    "boundary_loss_weight": 0.1,
    "bce_weight": 1.0,
    "ce_weight": 1.0,
    "dice_weight": 1.0,
    "pos_weight": None,
    "class_weights": None,
    "threshold": 0.5,
    "metric_include_background": False,
    "ignore_index": None,
    "batch_size": 8,
    "num_epochs": 300,
    "initial_lr": 1e-3,
    "weight_decay": 1e-4,
    "grad_accum_steps": 1,
    "max_grad_norm": 1.0,
    "use_amp": True,
    "num_workers": 8,
    "split_seed": 2026,
    "seed": 42,
    "batch_log_interval": 20,
    "verbose": False,
    "save_freq": 10,
    "early_stop_patience": 20,
    "early_stop_min_delta": 1e-4,
    "results_root": r"results",
    "device": "cuda" if torch.cuda.is_available() else "cpu",
}


def set_seed(seed: int) -> None:
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def prepare_run_dirs(config: Dict[str, Any]) -> None:
    tag = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_name = f"{config.get('model_type', 'SRM_UNet')}_seed{int(config.get('seed', 42))}_{tag}"
    run_root = Path(str(config.get("results_root", "results"))) / run_name
    config["run_name"] = run_name
    config["run_root"] = str(run_root)
    config["save_dir_model"] = str(run_root / "checkpoint")
    config["save_dir_png"] = str(run_root / "png")
    config["prediction_dir"] = str(run_root / "predictions")
    for key in ("save_dir_model", "save_dir_png", "prediction_dir"):
        Path(config[key]).mkdir(parents=True, exist_ok=True)
    with (run_root / "config.json").open("w", encoding="utf-8") as handle:
        json.dump(config, handle, indent=2, ensure_ascii=False)


def build_criterion(config: Dict[str, Any]) -> SegmentationLoss:
    return SegmentationLoss(
        num_classes=int(config.get("num_classes", 1)),
        bce_weight=float(config.get("bce_weight", 1.0)),
        ce_weight=float(config.get("ce_weight", 1.0)),
        dice_weight=float(config.get("dice_weight", 1.0)),
        pos_weight=config.get("pos_weight"),
        class_weights=config.get("class_weights"),
        ignore_index=config.get("ignore_index"),
        include_background=bool(config.get("metric_include_background", False)),
    )


def build_meter(config: Dict[str, Any]) -> SegmentationMetricMeter:
    return SegmentationMetricMeter(
        num_classes=int(config.get("num_classes", 1)),
        threshold=float(config.get("threshold", 0.5)),
        ignore_index=config.get("ignore_index"),
        include_background=bool(config.get("metric_include_background", False)),
    )


def print_model_info(model: torch.nn.Module) -> None:
    params = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Model: SRM-UNet")
    print(f"Parameters: {params:,} ({params / 1e6:.3f} M), trainable={trainable:,}\n")


def format_metric_values(metrics: Dict[str, Any], *, include_loss: bool = True) -> str:
    parts = []
    if include_loss and "loss" in metrics:
        parts.append(f"loss={metrics['loss']:.4f}")
    parts.extend(
        [
            f"dice={metrics['dice']:.4f}",
            f"miou={metrics['miou']:.4f}",
            f"acc={metrics['accuracy']:.4f}",
            f"sens={metrics['sensitivity']:.4f}",
            f"spec={metrics['specificity']:.4f}",
        ]
    )
    return " ".join(parts)


def log_batch(prefix: str, batch_idx: int, total_batches: int, metrics: Dict[str, Any]) -> None:
    print(
        f"{prefix} [{batch_idx + 1:03d}/{total_batches:03d}] {format_metric_values(metrics)}",
        flush=True,
    )


def build_history() -> Dict[str, list[Any]]:
    history: Dict[str, list[Any]] = {}
    for prefix in ("train", "val"):
        for key in SCALAR_METRIC_KEYS:
            history[f"{prefix}_{key}"] = []
    return history


def append_history(history: Dict[str, list[Any]], prefix: str, metrics: Dict[str, Any]) -> None:
    for key in SCALAR_METRIC_KEYS:
        history[f"{prefix}_{key}"].append(float(metrics[key]))


def save_history(history: Dict[str, list[Any]], path: Path) -> None:
    with path.open("w", encoding="utf-8") as handle:
        json.dump(history, handle, indent=2, ensure_ascii=False)


def scalar_epoch_metrics(metrics: Dict[str, Any]) -> Dict[str, float]:
    return {key: float(metrics[key]) for key in SCALAR_METRIC_KEYS}


def format_epoch_metrics(prefix: str, metrics: Dict[str, Any]) -> str:
    return f"{prefix}: {format_metric_values(metrics)}"


def epoch_pass(
    *,
    model: torch.nn.Module,
    dataloader,
    criterion: SegmentationLoss,
    optimizer: Optional[torch.optim.Optimizer],
    scaler: Optional[GradScaler],
    config: Dict[str, Any],
    epoch: int,
    train: bool,
) -> Dict[str, Any]:
    device = str(config["device"])
    device_type = "cuda" if device.startswith("cuda") else "cpu"
    use_amp = train and device.startswith("cuda") and bool(config.get("use_amp", True))
    grad_accum_steps = max(1, int(config.get("grad_accum_steps", 1)))
    max_grad_norm = float(config.get("max_grad_norm", 0.0))
    boundary_weight = float(config.get("boundary_loss_weight", 0.0))
    log_interval = max(1, int(config.get("batch_log_interval", 20)))
    meter = build_meter(config)

    model.train(train)
    if optimizer is not None:
        optimizer.zero_grad(set_to_none=True)

    total_loss = 0.0
    total_samples = 0

    for batch_idx, (inputs, masks, _, _) in enumerate(dataloader):
        inputs = inputs.to(device, non_blocking=True)
        masks = masks.to(device, non_blocking=True)
        masks = masks.float() if int(config.get("num_classes", 1)) <= 1 else masks.long()

        with torch.set_grad_enabled(train):
            with autocast(device_type=device_type, dtype=torch.float16, enabled=use_amp):
                logits, aux_logits, boundary_logit = model(inputs)
                main_loss = compute_main_loss(criterion, logits, masks)
                aux_loss, _, ds_weights = compute_deep_supervision_loss(
                    criterion=criterion,
                    targets=masks,
                    aux_logits=aux_logits,
                    deep_supervision_weights=config.get("deep_supervision_weights"),
                )
                boundary_loss = compute_boundary_loss(boundary_logit, masks)
                loss = float(ds_weights[0]) * main_loss + aux_loss + boundary_weight * boundary_loss

            if train and optimizer is not None:
                scaled = loss / grad_accum_steps
                if scaler is not None and use_amp:
                    scaler.scale(scaled).backward()
                else:
                    scaled.backward()
                if (batch_idx + 1) % grad_accum_steps == 0 or batch_idx + 1 == len(dataloader):
                    if max_grad_norm > 0:
                        if scaler is not None and use_amp:
                            scaler.unscale_(optimizer)
                        torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
                    if scaler is not None and use_amp:
                        scaler.step(optimizer)
                        scaler.update()
                    else:
                        optimizer.step()
                    optimizer.zero_grad(set_to_none=True)

        batch_size = int(inputs.shape[0])
        total_loss += float(loss.detach().item()) * batch_size
        total_samples += batch_size
        meter.update(logits.detach(), masks.detach())

        if (batch_idx + 1) % log_interval == 0 or batch_idx + 1 == len(dataloader):
            metrics_now = meter.compute()
            metrics_now["loss"] = total_loss / max(1, total_samples)
            log_batch("Train" if train else "Val", batch_idx, len(dataloader), metrics_now)

    metrics = meter.compute()
    metrics["loss"] = total_loss / max(1, total_samples)
    return scalar_epoch_metrics(metrics)


def save_checkpoint(
    *,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler,
    config: Dict[str, Any],
    epoch: int,
    best_dice: float,
    val_metrics: Dict[str, Any],
    is_best: bool,
) -> None:
    checkpoint = {
        "epoch": epoch + 1,
        "state_dict": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict() if scheduler is not None else None,
        "best_dice": best_dice,
        "val_metrics": val_metrics,
        "config": dict(config),
    }
    if is_best:
        path = Path(config["save_dir_model"]) / f"best_model_{config['model_type']}.pth"
        torch.save(checkpoint, path)
        print(f"Saved best checkpoint: {path}")
    save_freq = int(config.get("save_freq", 0))
    if save_freq > 0 and (epoch + 1) % save_freq == 0:
        path = Path(config["save_dir_model"]) / f"epoch_{epoch + 1}.pth"
        torch.save(checkpoint, path)
        print(f"Saved checkpoint: {path}")


def main() -> None:
    config = dict(CONFIG)
    set_seed(int(config.get("seed", 42)))
    prepare_run_dirs(config)

    train_loader, val_loader, _, _ = create_segmentation_dataloaders(
        image_path=config["image_path"],
        mask_path=config["mask_path"],
        batch_size=int(config["batch_size"]),
        img_size=int(config["img_size"]),
        normalize=bool(config["normalize"]),
        num_workers=int(config["num_workers"]),
        seed=int(config["split_seed"]),
        val_split=float(config["val_split"]),
        test_split=float(config["test_split"]),
        config=config,
    )

    model = creatUnet(config).to(config["device"])
    print_model_info(model)
    criterion = build_criterion(config)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(config["initial_lr"]),
        weight_decay=float(config["weight_decay"]),
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=int(config["num_epochs"]))
    scaler = GradScaler("cuda", enabled=str(config["device"]).startswith("cuda") and bool(config.get("use_amp", True)))

    history = build_history()
    history_path = Path(config["save_dir_png"]) / "training_history.json"
    best_dice = -1.0
    stale_epochs = 0

    for epoch in range(int(config["num_epochs"])):
        print(f"Epoch {epoch + 1}/{config['num_epochs']}")
        train_metrics = epoch_pass(
            model=model,
            dataloader=train_loader,
            criterion=criterion,
            optimizer=optimizer,
            scaler=scaler,
            config=config,
            epoch=epoch,
            train=True,
        )
        val_metrics = epoch_pass(
            model=model,
            dataloader=val_loader,
            criterion=criterion,
            optimizer=None,
            scaler=None,
            config=config,
            epoch=epoch,
            train=False,
        )
        scheduler.step()

        append_history(history, "train", train_metrics)
        append_history(history, "val", val_metrics)
        save_history(history, history_path)

        current_dice = float(val_metrics["dice"])
        improved = current_dice > best_dice + float(config.get("early_stop_min_delta", 0.0))
        if improved:
            best_dice = current_dice
            stale_epochs = 0
        else:
            stale_epochs += 1
        save_checkpoint(
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            config=config,
            epoch=epoch,
            best_dice=best_dice,
            val_metrics=val_metrics,
            is_best=improved,
        )
        print(f"Epoch summary: {format_epoch_metrics('train', train_metrics)}")
        print(f"Epoch summary: {format_epoch_metrics('val', val_metrics)} best_dice={best_dice:.4f}")

        if stale_epochs >= int(config.get("early_stop_patience", 20)):
            print(f"Early stopping after {stale_epochs} stale epochs.")
            break

    print(f"Saved training history: {history_path}")


if __name__ == "__main__":
    main()
