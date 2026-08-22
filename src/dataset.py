"""Image folder dataset with clinically sensible augmentation.

Expects the standard layout:
    <root>/<split>/<class_name>/<image files>
"""
from __future__ import annotations

import os
from dataclasses import dataclass

import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
VALID_EXT = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")


@dataclass
class DataConfig:
    root: str
    image_size: int = 224
    batch_size: int = 32
    num_workers: int = 4
    grayscale: bool = False


def build_transforms(cfg: DataConfig, train: bool):
    """Augmentation kept mild: no vertical flips or heavy colour shifts, which
    can destroy diagnostic orientation and tissue-contrast cues."""
    if train:
        ops = [
            transforms.Resize((cfg.image_size + 32, cfg.image_size + 32)),
            transforms.RandomResizedCrop(cfg.image_size, scale=(0.8, 1.0), ratio=(0.9, 1.1)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(degrees=10),
            transforms.ColorJitter(brightness=0.15, contrast=0.15),
        ]
    else:
        ops = [
            transforms.Resize((cfg.image_size, cfg.image_size)),
        ]
    ops.append(transforms.ToTensor())
    if cfg.grayscale:
        ops.append(transforms.Normalize(mean=[0.5] * 3, std=[0.5] * 3))
    else:
        ops.append(transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD))
    return transforms.Compose(ops)


class ClassificationDataset(Dataset):
    """Loads <root>/<split>/<class>/<image>. Class order is sorted and stable."""

    def __init__(self, root: str, split: str, transform=None):
        self.dir = os.path.join(root, split)
        if not os.path.isdir(self.dir):
            raise FileNotFoundError(
                f"Split directory not found: {self.dir}\n"
                "See data/README.md for the expected layout."
            )
        self.classes = sorted(
            d for d in os.listdir(self.dir) if os.path.isdir(os.path.join(self.dir, d))
        )
        if not self.classes:
            raise RuntimeError(f"No class subdirectories inside {self.dir}")
        self.class_to_idx = {c: i for i, c in enumerate(self.classes)}
        self.samples = []
        for cls in self.classes:
            cdir = os.path.join(self.dir, cls)
            for fn in sorted(os.listdir(cdir)):
                if fn.lower().endswith(VALID_EXT):
                    self.samples.append((os.path.join(cdir, fn), self.class_to_idx[cls]))
        if not self.samples:
            raise RuntimeError(f"No images found under {self.dir}")
        self.transform = transform

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        path, label = self.samples[idx]
        image = Image.open(path).convert("RGB")
        if self.transform is not None:
            image = self.transform(image)
        return image, label

    def class_weights(self) -> torch.Tensor:
        """Inverse-frequency weights - medical sets are rarely balanced."""
        counts = torch.zeros(len(self.classes))
        for _, label in self.samples:
            counts[label] += 1
        weights = counts.sum() / (len(self.classes) * counts.clamp(min=1))
        return weights


def build_loaders(cfg: DataConfig):
    train_ds = ClassificationDataset(cfg.root, "train", build_transforms(cfg, True))
    val_ds = ClassificationDataset(cfg.root, "val", build_transforms(cfg, False))
    common = dict(batch_size=cfg.batch_size, num_workers=cfg.num_workers, pin_memory=True)
    return (
        DataLoader(train_ds, shuffle=True, drop_last=True, **common),
        DataLoader(val_ds, shuffle=False, **common),
        train_ds,
    )


def build_test_loader(cfg: DataConfig):
    test_ds = ClassificationDataset(cfg.root, "test", build_transforms(cfg, False))
    loader = DataLoader(
        test_ds, batch_size=cfg.batch_size, shuffle=False, num_workers=cfg.num_workers
    )
    return loader, test_ds
