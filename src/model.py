"""iBOT-WBC - self-supervised vision transformer pretraining for data-efficient
white blood cell classification.

Labelling white blood cells requires a haematologist, so labels are the scarce
resource while unlabelled smear images are abundant. iBOT pretraining exploits
exactly that asymmetry, combining two self-distillation objectives:

  * Image-level. A student network sees a local crop, a teacher sees a global
    crop, and the student must match the teacher's output distribution. This
    builds the whole-cell representation.
  * Patch-level (masked image modelling). Patches of the student's input are
    masked, and the student must predict the teacher's token output at those
    masked positions. This builds sensitivity to local morphology - nuclear
    lobulation, granule texture - which is what actually separates a neutrophil
    from an eosinophil.

The teacher is not trained by gradient descent. It is an exponential moving
average of the student, and its outputs are centred and sharpened to stop the
whole thing collapsing to a constant.

Reference: Self supervised iBOT vision transformer framework for data efficient
white blood cell classification. Discover Artificial Intelligence, 2026.
"""
from __future__ import annotations

import copy

import torch
import torch.nn as nn
import torch.nn.functional as F


class PatchEmbed(nn.Module):
    def __init__(self, image_size=224, patch_size=16, in_channels=3, dim=384):
        super().__init__()
        self.patch_size = patch_size
        self.num_patches = (image_size // patch_size) ** 2
        self.proj = nn.Conv2d(in_channels, dim, patch_size, stride=patch_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(x).flatten(2).transpose(1, 2)


class VisionTransformer(nn.Module):
    """ViT backbone returning both the [CLS] token and the patch tokens - iBOT
    needs both, unlike a classification-only ViT."""

    def __init__(
        self,
        image_size: int = 224,
        patch_size: int = 16,
        in_channels: int = 3,
        dim: int = 384,
        depth: int = 12,
        heads: int = 6,
        mlp_ratio: float = 4.0,
        drop: float = 0.0,
    ):
        super().__init__()
        self.dim = dim
        self.patch_embed = PatchEmbed(image_size, patch_size, in_channels, dim)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, self.patch_embed.num_patches + 1, dim))
        self.mask_token = nn.Parameter(torch.zeros(1, 1, dim))
        nn.init.trunc_normal_(self.cls_token, std=0.02)
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        nn.init.trunc_normal_(self.mask_token, std=0.02)

        layer = nn.TransformerEncoderLayer(
            d_model=dim,
            nhead=heads,
            dim_feedforward=int(dim * mlp_ratio),
            dropout=drop,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.blocks = nn.TransformerEncoder(layer, num_layers=depth)
        self.norm = nn.LayerNorm(dim)

    def interpolate_pos(self, x: torch.Tensor) -> torch.Tensor:
        """Local crops are smaller than global crops, so the position grid has
        to be resampled rather than assumed."""
        n = x.shape[1] - 1
        if n == self.pos_embed.shape[1] - 1:
            return self.pos_embed
        cls_pos, patch_pos = self.pos_embed[:, :1], self.pos_embed[:, 1:]
        patch_pos = F.interpolate(
            patch_pos.transpose(1, 2), size=n, mode="linear", align_corners=False
        ).transpose(1, 2)
        return torch.cat([cls_pos, patch_pos], dim=1)

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None = None):
        tokens = self.patch_embed(x)
        if mask is not None:
            tokens = torch.where(mask.unsqueeze(-1), self.mask_token.to(tokens.dtype), tokens)
        cls = self.cls_token.expand(tokens.shape[0], -1, -1)
        tokens = torch.cat([cls, tokens], dim=1)
        tokens = tokens + self.interpolate_pos(tokens)
        tokens = self.norm(self.blocks(tokens))
        return tokens[:, 0], tokens[:, 1:]


class DINOHead(nn.Module):
    """Projection head with a weight-normalised final layer, as in DINO/iBOT."""

    def __init__(self, in_dim: int, out_dim: int = 4096, hidden: int = 2048, bottleneck: int = 256):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.GELU(),
            nn.Linear(hidden, hidden),
            nn.GELU(),
            nn.Linear(hidden, bottleneck),
        )
        last = nn.Linear(bottleneck, out_dim, bias=False)
        self.last_layer = nn.utils.parametrizations.weight_norm(last)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.normalize(self.mlp(x), dim=-1, p=2)
        return self.last_layer(x)


class IBOTLoss(nn.Module):
    """Cross-entropy against a centred, sharpened teacher distribution.

    Centring is what prevents collapse: without subtracting a running mean, one
    dimension can dominate every output and the loss goes to zero while the
    representation carries nothing.
    """

    def __init__(
        self,
        out_dim: int = 4096,
        student_temp: float = 0.1,
        teacher_temp: float = 0.04,
        center_momentum: float = 0.9,
    ):
        super().__init__()
        self.student_temp = student_temp
        self.teacher_temp = teacher_temp
        self.center_momentum = center_momentum
        self.register_buffer("center_cls", torch.zeros(1, out_dim))
        self.register_buffer("center_patch", torch.zeros(1, out_dim))

    def forward(
        self,
        student_cls, teacher_cls,
        student_patch=None, teacher_patch=None,
        mask=None,
    ):
        cls_loss = self._cross_entropy(student_cls, teacher_cls, self.center_cls)
        total = cls_loss
        patch_loss = torch.zeros((), device=student_cls.device)

        if student_patch is not None and teacher_patch is not None and mask is not None:
            s = student_patch[mask]
            t = teacher_patch[mask]
            if s.numel() > 0:
                patch_loss = self._cross_entropy(s, t, self.center_patch)
                total = total + patch_loss
                self._update(self.center_patch, t)

        self._update(self.center_cls, teacher_cls)
        return {"loss": total, "cls_loss": cls_loss.detach(), "patch_loss": patch_loss.detach()}

    def _cross_entropy(self, student, teacher, center):
        student_log = F.log_softmax(student / self.student_temp, dim=-1)
        teacher_prob = F.softmax((teacher - center) / self.teacher_temp, dim=-1).detach()
        return -(teacher_prob * student_log).sum(dim=-1).mean()

    @torch.no_grad()
    def _update(self, center: torch.Tensor, teacher_out: torch.Tensor) -> None:
        batch_center = teacher_out.mean(dim=0, keepdim=True)
        center.mul_(self.center_momentum).add_(batch_center * (1 - self.center_momentum))


class IBOTPretrainer(nn.Module):
    """Student/teacher pair. Only the student receives gradients."""

    def __init__(self, backbone: VisionTransformer, out_dim: int = 4096, momentum: float = 0.996):
        super().__init__()
        self.student = backbone
        self.student_head = DINOHead(backbone.dim, out_dim)
        self.teacher = copy.deepcopy(backbone)
        self.teacher_head = DINOHead(backbone.dim, out_dim)
        self.teacher_head.load_state_dict(self.student_head.state_dict())

        for param in list(self.teacher.parameters()) + list(self.teacher_head.parameters()):
            param.requires_grad = False

        self.base_momentum = momentum
        self.criterion = IBOTLoss(out_dim)

    @torch.no_grad()
    def update_teacher(self, momentum: float | None = None) -> None:
        m = self.base_momentum if momentum is None else momentum
        for pairs in (
            (self.student.parameters(), self.teacher.parameters()),
            (self.student_head.parameters(), self.teacher_head.parameters()),
        ):
            for sp, tp in zip(*pairs):
                tp.data.mul_(m).add_(sp.data, alpha=1 - m)

    def forward(self, student_view: torch.Tensor, teacher_view: torch.Tensor, mask: torch.Tensor):
        s_cls, s_patch = self.student(student_view, mask=mask)
        with torch.no_grad():
            t_cls, t_patch = self.teacher(teacher_view)
        return self.criterion(
            self.student_head(s_cls),
            self.teacher_head(t_cls),
            self.student_head(s_patch),
            self.teacher_head(t_patch),
            mask,
        )


class WBCClassifier(nn.Module):
    """Downstream classifier over the pretrained backbone.

    `freeze_backbone=True` gives the linear-probe protocol, which is the honest
    way to measure how good the self-supervised representation actually is.
    """

    def __init__(
        self,
        num_classes: int = 8,
        backbone: VisionTransformer | None = None,
        freeze_backbone: bool = False,
        dropout: float = 0.1,
        **backbone_kwargs,
    ):
        super().__init__()
        self.backbone = backbone or VisionTransformer(**backbone_kwargs)
        if freeze_backbone:
            for param in self.backbone.parameters():
                param.requires_grad = False
        self.head = nn.Sequential(
            nn.LayerNorm(self.backbone.dim), nn.Dropout(dropout),
            nn.Linear(self.backbone.dim, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        cls_token, patch_tokens = self.backbone(x)
        # concatenating the mean patch token with [CLS] consistently helps on
        # fine-grained morphology, where the global token alone is too coarse
        return self.head(cls_token + patch_tokens.mean(dim=1))

    def load_pretrained(self, checkpoint_path: str, map_location="cpu") -> None:
        state = torch.load(checkpoint_path, map_location=map_location, weights_only=False)
        weights = state.get("teacher_state", state.get("student_state", state))
        missing, unexpected = self.backbone.load_state_dict(weights, strict=False)
        print(f"loaded pretrained backbone | missing {len(missing)} | unexpected {len(unexpected)}")


def build_model(num_classes: int = 8, **kwargs) -> WBCClassifier:
    return WBCClassifier(num_classes=num_classes, **kwargs)


if __name__ == "__main__":
    backbone = VisionTransformer(dim=384, depth=6, heads=6)
    pretrainer = IBOTPretrainer(backbone, out_dim=1024)

    student_view = torch.randn(2, 3, 224, 224)
    teacher_view = torch.randn(2, 3, 224, 224)
    mask = torch.zeros(2, backbone.patch_embed.num_patches, dtype=torch.bool)
    mask[:, :40] = True  # mask ~20% of patches

    out = pretrainer(student_view, teacher_view, mask)
    print(
        f"pretrain loss {out['loss'].item():.4f} "
        f"(cls {out['cls_loss'].item():.4f}, patch {out['patch_loss'].item():.4f})"
    )
    pretrainer.update_teacher()

    classifier = build_model(num_classes=8, dim=384, depth=6, heads=6)
    print("downstream ->", tuple(classifier(student_view).shape))
    print(f"backbone parameters {sum(p.numel() for p in classifier.parameters()):,}")
