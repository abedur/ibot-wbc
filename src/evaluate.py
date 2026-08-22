"""Evaluate a trained checkpoint on the held-out test split.

    python -m src.evaluate --checkpoint runs/latest/best.pth --data-root data/
"""
from __future__ import annotations

import argparse
import os

import torch
import torch.nn as nn
from tqdm import tqdm

from .dataset import DataConfig, build_test_loader
from .model import build_model
from .utils import compute_metrics, get_device, save_json, sensitivity_specificity


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--data-root", default=None)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--output", default=None, help="where to write metrics.json")
    p.add_argument(
        "--positive-class",
        default=None,
        help="class name treated as positive for sensitivity and specificity",
    )
    return p.parse_args()


@torch.no_grad()
def main():
    args = parse_args()
    device = get_device()

    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    cfg = ckpt["config"]
    class_names = ckpt["classes"]

    if args.data_root:
        cfg["data"]["root"] = args.data_root
    cfg["data"]["batch_size"] = args.batch_size

    model = build_model(num_classes=len(class_names), **cfg.get("model", {})).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    loader, dataset = build_test_loader(DataConfig(**cfg["data"]))
    if dataset.classes != class_names:
        raise RuntimeError(
            f"Test classes {dataset.classes} do not match the checkpoint labels "
            f"{class_names}. Evaluating across a different label order would "
            "silently corrupt every metric."
        )

    criterion = nn.CrossEntropyLoss()
    total_loss, seen = 0.0, 0
    y_true, y_pred, y_prob = [], [], []

    for images, labels in tqdm(loader, desc="test"):
        images, labels = images.to(device), labels.to(device)
        logits = model(images)
        total_loss += criterion(logits, labels).item() * images.size(0)
        seen += images.size(0)
        probs = torch.softmax(logits, dim=1)
        y_true.extend(labels.cpu().tolist())
        y_pred.extend(probs.argmax(1).cpu().tolist())
        y_prob.extend(probs.cpu().tolist())

    metrics = compute_metrics(y_true, y_pred, y_prob, class_names)
    metrics["test_loss"] = total_loss / seen
    metrics["n_samples"] = seen
    metrics["classes"] = class_names

    if args.positive_class:
        if args.positive_class not in class_names:
            raise ValueError(f"--positive-class not found among {class_names}")
        metrics["screening"] = sensitivity_specificity(
            metrics["confusion_matrix"], class_names.index(args.positive_class)
        )

    print("\n=== Test results ===")
    for key in ("accuracy", "precision_macro", "recall_macro", "f1_macro", "cohen_kappa"):
        print(f"{key:>18}: {metrics[key]:.4f}")
    for key in ("auroc", "auroc_ovr_macro"):
        if metrics.get(key) is not None:
            print(f"{key:>18}: {metrics[key]:.4f}")
    if "screening" in metrics:
        for key, value in metrics["screening"].items():
            if value is not None:
                print(f"{key:>18}: {value:.4f}")

    out = args.output or os.path.join(os.path.dirname(args.checkpoint) or ".", "metrics.json")
    save_json(metrics, out)
    print(f"\nWritten to {out}")


if __name__ == "__main__":
    main()
