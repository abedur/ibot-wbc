"""Self-supervised iBOT pretraining on unlabelled blood smear images.

    python scripts/pretrain.py --data-root data/unlabelled --epochs 100

The input directory needs no labels and no class structure - point it at a flat
folder of images. That is the entire premise of this stage: unlabelled smears
are cheap, haematologist time is not.
"""
from __future__ import annotations

import argparse
import os
import sys

import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from tqdm import tqdm

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from src.model import IBOTPretrainer, VisionTransformer  # noqa: E402
from src.utils import AverageMeter, get_device, save_json, set_seed  # noqa: E402

VALID_EXT = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")


class UnlabelledImages(Dataset):
    """Flat folder of images. Returns two augmented views of the same image."""

    def __init__(self, root: str, image_size: int = 224):
        self.paths = []
        for dirpath, _, filenames in os.walk(root):
            for fn in sorted(filenames):
                if fn.lower().endswith(VALID_EXT):
                    self.paths.append(os.path.join(dirpath, fn))
        if not self.paths:
            raise RuntimeError("No images found under " + root)

        norm = transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))
        # The teacher sees a mostly-global crop, the student a more aggressive
        # one. Asymmetry between the views is what drives the distillation.
        self.teacher_view = transforms.Compose([
            transforms.RandomResizedCrop(image_size, scale=(0.6, 1.0)),
            transforms.RandomHorizontalFlip(),
            transforms.ColorJitter(0.2, 0.2, 0.1),
            transforms.ToTensor(), norm,
        ])
        self.student_view = transforms.Compose([
            transforms.RandomResizedCrop(image_size, scale=(0.25, 0.8)),
            transforms.RandomHorizontalFlip(),
            transforms.ColorJitter(0.4, 0.4, 0.2),
            transforms.RandomGrayscale(p=0.2),
            transforms.ToTensor(), norm,
        ])

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, idx: int):
        image = Image.open(self.paths[idx]).convert("RGB")
        return self.student_view(image), self.teacher_view(image)


def random_patch_mask(batch: int, num_patches: int, ratio: float, device) -> torch.Tensor:
    """Mask a random subset of patch positions per sample."""
    n_mask = max(1, int(num_patches * ratio))
    mask = torch.zeros(batch, num_patches, dtype=torch.bool, device=device)
    for i in range(batch):
        idx = torch.randperm(num_patches, device=device)[:n_mask]
        mask[i, idx] = True
    return mask


def cosine_momentum(step: int, total: int, base: float = 0.996) -> float:
    """Teacher momentum rises towards 1 over training - early on the teacher
    should track the student, later it should be stable."""
    import math

    return 1 - (1 - base) * (math.cos(math.pi * step / max(total, 1)) + 1) / 2


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-root", required=True)
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--lr", type=float, default=5e-4)
    p.add_argument("--weight-decay", type=float, default=0.04)
    p.add_argument("--image-size", type=int, default=224)
    p.add_argument("--mask-ratio", type=float, default=0.3)
    p.add_argument("--out-dim", type=int, default=4096)
    p.add_argument("--dim", type=int, default=384)
    p.add_argument("--depth", type=int, default=12)
    p.add_argument("--heads", type=int, default=6)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--output", default="checkpoints")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def main():
    args = parse_args()
    set_seed(args.seed)
    device = get_device()
    print("Device: %s" % device)

    dataset = UnlabelledImages(args.data_root, args.image_size)
    print("Unlabelled images: %d" % len(dataset))
    loader = DataLoader(
        dataset, batch_size=args.batch_size, shuffle=True, drop_last=True,
        num_workers=args.num_workers, pin_memory=True,
    )

    backbone = VisionTransformer(
        image_size=args.image_size, dim=args.dim, depth=args.depth, heads=args.heads
    )
    pretrainer = IBOTPretrainer(backbone, out_dim=args.out_dim).to(device)
    num_patches = backbone.patch_embed.num_patches

    trainable = [p for p in pretrainer.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs, eta_min=args.lr * 0.01
    )

    os.makedirs(args.output, exist_ok=True)
    total_steps = args.epochs * len(loader)
    step = 0
    history = []

    for epoch in range(1, args.epochs + 1):
        pretrainer.train()
        loss_meter, cls_meter, patch_meter = AverageMeter(), AverageMeter(), AverageMeter()

        for student_view, teacher_view in tqdm(loader, desc="epoch %d" % epoch, leave=False):
            student_view = student_view.to(device, non_blocking=True)
            teacher_view = teacher_view.to(device, non_blocking=True)
            mask = random_patch_mask(student_view.size(0), num_patches, args.mask_ratio, device)

            out = pretrainer(student_view, teacher_view, mask)
            optimizer.zero_grad(set_to_none=True)
            out["loss"].backward()
            torch.nn.utils.clip_grad_norm_(trainable, max_norm=3.0)
            optimizer.step()

            pretrainer.update_teacher(cosine_momentum(step, total_steps))
            step += 1

            n = student_view.size(0)
            loss_meter.update(out["loss"].item(), n)
            cls_meter.update(out["cls_loss"].item(), n)
            patch_meter.update(out["patch_loss"].item(), n)

        scheduler.step()
        history.append({
            "epoch": epoch,
            "loss": round(loss_meter.avg, 4),
            "cls_loss": round(cls_meter.avg, 4),
            "patch_loss": round(patch_meter.avg, 4),
            "lr": round(scheduler.get_last_lr()[0], 8),
        })
        print("epoch %03d | loss %.4f | cls %.4f | patch %.4f"
              % (epoch, loss_meter.avg, cls_meter.avg, patch_meter.avg))

        if epoch % 10 == 0 or epoch == args.epochs:
            path = os.path.join(args.output, "ibot_pretrain.pth")
            torch.save({
                "epoch": epoch,
                "teacher_state": pretrainer.teacher.state_dict(),
                "student_state": pretrainer.student.state_dict(),
                "args": vars(args),
            }, path)
            print("  -> checkpoint saved to %s" % path)

    save_json({"history": history}, os.path.join(args.output, "pretrain_history.json"))
    print("\nPretraining done. Fine-tune with:")
    print("  python -m src.train --data-root data/labelled")
    print("  (load the backbone via WBCClassifier.load_pretrained)")


if __name__ == "__main__":
    main()
