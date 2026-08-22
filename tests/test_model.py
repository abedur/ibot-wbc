"""Shape and invariant checks for iBOT-WBC.

Run with:  pytest tests/ -v
"""
import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.model import build_model  # noqa: E402

IMAGE_SIZE = 224
NUM_CLASSES = 8

# Parameters deliberately trained in a separate pass rather than by the main
# loss, so having no gradient here is correct rather than a defect.
GRAD_EXEMPT = ("mask_token",)


@pytest.fixture(scope="module")
def model():
    m = build_model(num_classes=NUM_CLASSES, dim=192, depth=2, heads=3)
    m.eval()
    return m


@pytest.fixture(scope="module")
def images():
    return torch.randn(2, 3, IMAGE_SIZE, IMAGE_SIZE)


def test_output_shape(model, images):
    with torch.no_grad():
        out = model(images)
    assert out.shape == (2, NUM_CLASSES)


def test_output_is_finite(model, images):
    with torch.no_grad():
        out = model(images)
    assert torch.isfinite(out).all(), "model produced NaN or inf"


def test_deterministic_in_eval(model, images):
    """Two eval-mode passes must agree - catches dropout or BN left active."""
    with torch.no_grad():
        a = model(images)
        b = model(images)
    assert torch.allclose(a, b, atol=1e-5)


def test_gradients_flow(images):
    """Every trainable parameter must receive a gradient. A parameter that
    never gets one is dead weight the optimiser will silently carry."""
    m = build_model(num_classes=NUM_CLASSES, dim=192, depth=2, heads=3)
    m.train()
    loss = m(images).sum()
    loss.backward()
    missing = [
        n
        for n, p in m.named_parameters()
        if p.requires_grad and p.grad is None and not n.endswith(GRAD_EXEMPT)
    ]
    assert not missing, "no gradient reached: " + ", ".join(missing[:5])


def test_batch_independence(model):
    """Sample 0 must not change when sample 1 changes. In eval mode any
    cross-sample leakage is a bug."""
    a = torch.randn(1, 3, IMAGE_SIZE, IMAGE_SIZE)
    b = torch.randn(1, 3, IMAGE_SIZE, IMAGE_SIZE)
    with torch.no_grad():
        alone = model(a)
        together = model(torch.cat([a, b], dim=0))[:1]
    assert torch.allclose(alone, together, atol=1e-4)


def test_backbone_returns_cls_and_patches():
    from src.model import VisionTransformer

    vit = VisionTransformer(dim=192, depth=2, heads=3)
    cls, patches = vit(torch.randn(2, 3, 224, 224))
    assert cls.shape == (2, 192)
    assert patches.shape[0] == 2 and patches.shape[2] == 192


def test_frozen_backbone_gets_no_gradients():
    """Linear-probe protocol must genuinely freeze the representation."""
    m = build_model(num_classes=NUM_CLASSES, dim=192, depth=2, heads=3, freeze_backbone=True)
    m.train()
    m(torch.randn(2, 3, 224, 224)).sum().backward()
    assert all(p.grad is None for p in m.backbone.parameters())
    assert any(p.grad is not None for p in m.head.parameters())


def test_teacher_receives_no_gradients():
    from src.model import IBOTPretrainer, VisionTransformer

    pre = IBOTPretrainer(VisionTransformer(dim=192, depth=2, heads=3), out_dim=256)
    assert all(not p.requires_grad for p in pre.teacher.parameters())


def test_ema_moves_teacher_towards_student():
    from src.model import IBOTPretrainer, VisionTransformer

    pre = IBOTPretrainer(VisionTransformer(dim=192, depth=2, heads=3), out_dim=256)
    with torch.no_grad():
        for p in pre.student.parameters():
            p.add_(1.0)
    before = next(pre.teacher.parameters()).clone()
    pre.update_teacher(momentum=0.5)
    after = next(pre.teacher.parameters())
    assert not torch.allclose(before, after), "EMA did not update the teacher"


def test_pretrain_loss_starts_near_theoretical_value():
    """At init the loss should be about 2 * ln(out_dim). Far below that means
    the centring is broken and the objective has already collapsed."""
    import math

    from src.model import IBOTPretrainer, VisionTransformer

    out_dim = 256
    pre = IBOTPretrainer(VisionTransformer(dim=192, depth=2, heads=3), out_dim=out_dim)
    num_patches = pre.student.patch_embed.num_patches
    mask = torch.zeros(2, num_patches, dtype=torch.bool)
    mask[:, :20] = True
    loss = pre(torch.randn(2, 3, 224, 224), torch.randn(2, 3, 224, 224), mask)["loss"]
    expected = 2 * math.log(out_dim)
    assert abs(loss.item() - expected) < expected * 0.25, (
        "loss %.2f is far from the expected %.2f at initialisation" % (loss.item(), expected)
    )
