"""Shared helpers: seeding, metrics, checkpointing, model accounting."""
from __future__ import annotations

import json
import os
import random
import time

import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    cohen_kappa_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def count_parameters(model: torch.nn.Module) -> dict:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    size_mb = sum(p.numel() * p.element_size() for p in model.parameters()) / 1024**2
    return {"total": total, "trainable": trainable, "fp32_size_mb": round(size_mb, 2)}


@torch.no_grad()
def measure_latency(model, input_size=(1, 3, 224, 224), device="cpu", runs=50, warmup=10):
    """Median single-sample latency. Median, not mean - one slow first pass
    should not define the number we report."""
    model = model.to(device).eval()
    x = torch.randn(*input_size, device=device)
    for _ in range(warmup):
        model(x)
    if device == "cuda":
        torch.cuda.synchronize()
    times = []
    for _ in range(runs):
        start = time.perf_counter()
        model(x)
        if device == "cuda":
            torch.cuda.synchronize()
        times.append((time.perf_counter() - start) * 1000)
    times.sort()
    return {
        "median_ms": round(times[len(times) // 2], 3),
        "p95_ms": round(times[int(len(times) * 0.95) - 1], 3),
        "runs": runs,
        "device": device,
    }


def compute_metrics(y_true, y_pred, y_prob=None, class_names=None) -> dict:
    """Macro averages throughout - a rare positive class must not be averaged away."""
    metrics = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision_macro": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
        "recall_macro": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
        "f1_macro": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "f1_weighted": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
        "cohen_kappa": float(cohen_kappa_score(y_true, y_pred)),
    }
    n_classes = len(set(list(y_true)))
    if y_prob is not None:
        try:
            if n_classes == 2:
                metrics["auroc"] = float(roc_auc_score(y_true, np.asarray(y_prob)[:, 1]))
            else:
                metrics["auroc_ovr_macro"] = float(
                    roc_auc_score(y_true, y_prob, multi_class="ovr", average="macro")
                )
        except ValueError:
            # a split missing a class makes AUROC undefined; report the rest
            metrics["auroc"] = None
    metrics["confusion_matrix"] = confusion_matrix(y_true, y_pred).tolist()
    if class_names:
        metrics["per_class"] = classification_report(
            y_true, y_pred, target_names=class_names, output_dict=True, zero_division=0
        )
    return metrics


def sensitivity_specificity(confusion, positive_index: int = 1) -> dict:
    """Screening tools live or die on these two, so report them explicitly."""
    cm = np.asarray(confusion)
    tp = cm[positive_index, positive_index]
    fn = cm[positive_index].sum() - tp
    fp = cm[:, positive_index].sum() - tp
    tn = cm.sum() - tp - fn - fp
    return {
        "sensitivity": float(tp / (tp + fn)) if (tp + fn) else None,
        "specificity": float(tn / (tn + fp)) if (tn + fp) else None,
        "ppv": float(tp / (tp + fp)) if (tp + fp) else None,
        "npv": float(tn / (tn + fn)) if (tn + fn) else None,
    }


class AverageMeter:
    def __init__(self):
        self.reset()

    def reset(self):
        self.sum = 0.0
        self.count = 0

    def update(self, value, n=1):
        self.sum += float(value) * n
        self.count += n

    @property
    def avg(self):
        return self.sum / self.count if self.count else 0.0


def save_checkpoint(state: dict, directory: str, filename: str = "best.pth") -> str:
    os.makedirs(directory, exist_ok=True)
    path = os.path.join(directory, filename)
    torch.save(state, path)
    return path


def save_json(obj, path: str) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(obj, fh, indent=2)


class EarlyStopping:
    def __init__(self, patience: int = 10, min_delta: float = 1e-4):
        self.patience = patience
        self.min_delta = min_delta
        self.best = None
        self.counter = 0

    def step(self, score: float) -> bool:
        """Returns True when training should stop."""
        if self.best is None or score > self.best + self.min_delta:
            self.best = score
            self.counter = 0
            return False
        self.counter += 1
        return self.counter >= self.patience
