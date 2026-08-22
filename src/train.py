"""Training entry point.

    python -m src.train --config configs/default.yaml
"""
from __future__ import annotations

import argparse
import os

import torch
import torch.nn as nn
import yaml
from tqdm import tqdm

from .dataset import DataConfig, build_loaders
from .model import build_model
from .utils import (
    AverageMeter,
    EarlyStopping,
    compute_metrics,
    count_parameters,
    get_device,
    save_checkpoint,
    save_json,
    set_seed,
)


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", default="configs/default.yaml")
    p.add_argument("--data-root", default=None, help="overrides data.root in the config")
    p.add_argument("--epochs", type=int, default=None)
    p.add_argument("--batch-size", type=int, default=None)
    p.add_argument("--lr", type=float, default=None)
    p.add_argument("--output", default="runs/latest")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def load_config(args):
    with open(args.config, "r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    if args.data_root:
        cfg["data"]["root"] = args.data_root
    if args.epochs:
        cfg["train"]["epochs"] = args.epochs
    if args.batch_size:
        cfg["data"]["batch_size"] = args.batch_size
    if args.lr:
        cfg["train"]["lr"] = args.lr
    return cfg


def run_epoch(model, loader, criterion, device, optimizer=None, desc="train"):
    training = optimizer is not None
    model.train(training)
    loss_meter = AverageMeter()
    all_true, all_pred, all_prob = [], [], []

    with torch.set_grad_enabled(training):
        for images, labels in tqdm(loader, desc=desc, leave=False):
            images, labels = images.to(device), labels.to(device)
            logits = model(images)
            loss = criterion(logits, labels)

            if training:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
                optimizer.step()

            loss_meter.update(loss.item(), images.size(0))
            probs = torch.softmax(logits.detach(), dim=1)
            all_true.extend(labels.cpu().tolist())
            all_pred.extend(probs.argmax(1).cpu().tolist())
            all_prob.extend(probs.cpu().tolist())

    return loss_meter.avg, all_true, all_pred, all_prob


def main():
    args = parse_args()
    cfg = load_config(args)
    set_seed(args.seed)
    device = get_device()
    print(f"Device: {device}")

    data_cfg = DataConfig(**cfg["data"])
    train_loader, val_loader, train_ds = build_loaders(data_cfg)
    class_names = train_ds.classes
    print(f"Classes ({len(class_names)}): {class_names}")

    model = build_model(num_classes=len(class_names), **cfg.get("model", {})).to(device)
    stats = count_parameters(model)
    print(f"Parameters: {stats['total']:,} ({stats['fp32_size_mb']} MB fp32)")

    use_weights = cfg["train"].get("class_weighting", True)
    weights = train_ds.class_weights().to(device) if use_weights else None
    criterion = nn.CrossEntropyLoss(
        weight=weights, label_smoothing=cfg["train"].get("label_smoothing", 0.0)
    )
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=cfg["train"]["lr"],
        weight_decay=cfg["train"].get("weight_decay", 0.05),
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=cfg["train"]["epochs"], eta_min=cfg["train"]["lr"] * 0.01
    )
    stopper = EarlyStopping(patience=cfg["train"].get("patience", 12))

    best_f1 = 0.0
    history = []
    os.makedirs(args.output, exist_ok=True)

    for epoch in range(1, cfg["train"]["epochs"] + 1):
        tr_loss, *_ = run_epoch(
            model, train_loader, criterion, device, optimizer, f"epoch {epoch} train"
        )
        va_loss, y_true, y_pred, y_prob = run_epoch(
            model, val_loader, criterion, device, None, f"epoch {epoch} val"
        )
        scheduler.step()

        metrics = compute_metrics(y_true, y_pred, y_prob, class_names)
        history.append(
            {
                "epoch": epoch,
                "train_loss": round(tr_loss, 4),
                "val_loss": round(va_loss, 4),
                "val_accuracy": round(metrics["accuracy"], 4),
                "val_f1_macro": round(metrics["f1_macro"], 4),
                "lr": round(scheduler.get_last_lr()[0], 8),
            }
        )
        print(
            f"epoch {epoch:03d} | train {tr_loss:.4f} | val {va_loss:.4f} | "
            f"acc {metrics['accuracy']:.4f} | f1 {metrics['f1_macro']:.4f}"
        )

        if metrics["f1_macro"] > best_f1:
            best_f1 = metrics["f1_macro"]
            save_checkpoint(
                {
                    "epoch": epoch,
                    "model_state": model.state_dict(),
                    "classes": class_names,
                    "config": cfg,
                    "val_metrics": metrics,
                },
                args.output,
            )
            print(f"  -> new best macro-F1 {best_f1:.4f}, checkpoint saved")

        if stopper.step(metrics["f1_macro"]):
            print(f"Early stopping at epoch {epoch} (no gain in {stopper.patience} epochs)")
            break

    save_json(
        {"history": history, "best_val_f1_macro": best_f1, "model": stats},
        os.path.join(args.output, "history.json"),
    )
    print(f"\nDone. Best validation macro-F1: {best_f1:.4f}")
    print(f"Artifacts written to {args.output}/")


if __name__ == "__main__":
    main()
