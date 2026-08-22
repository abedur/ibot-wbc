# iBOT-WBC

**Self-supervised iBOT vision transformer for data-efficient white blood cell classification**

![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-2.1%2B-ee4c2c)
![License](https://img.shields.io/badge/license-MIT-green)
![Domain](https://img.shields.io/badge/domain-Blood%20smears-8a2be2)

> Reference implementation for *Self supervised iBOT vision transformer framework for data efficient white blood cell classification* — Discover Artificial Intelligence, 2026.

---

## The problem

Labelling white blood cells requires a haematologist. Unlabelled smear
images require a microscope and a camera. That asymmetry is the entire reason to
reach for self-supervision here: labels are the scarce resource, images are not.

The specific difficulty is that white blood cell classes are separated by
*local* morphology - nuclear lobulation, granule texture, cytoplasmic staining -
not by global shape. A pretraining objective that only builds a whole-image
representation learns the wrong thing.

## Approach

**iBOT combines two self-distillation objectives**, which is what makes
it a better fit here than DINO or plain masked modelling alone.

*Image-level.* A student sees a local crop, a teacher sees a global crop, and
the student must match the teacher's output distribution. This builds the
whole-cell representation.

*Patch-level (masked image modelling).* Patches of the student's input are
replaced with a mask token, and the student must predict the teacher's token
output at exactly those positions. This is the objective that builds sensitivity
to local morphology - and local morphology is what separates a neutrophil from
an eosinophil.

**The teacher is never trained by gradient descent.** It is an exponential
moving average of the student:

```
teacher = m * teacher + (1 - m) * student      # m = 0.996
```

**Centring is what stops collapse.** Without subtracting a running mean from the
teacher output, one dimension can dominate every prediction: the loss goes to
zero and the representation carries nothing. Separate centres are maintained for
the [CLS] and patch objectives, since they collapse independently.

## Design notes

- **Linear probing is the honest evaluation.** `freeze_backbone=True`
  measures the representation itself rather than how well the whole network
  fine-tunes. Both numbers matter, and reporting only the second one overstates
  what pretraining achieved.
- **`[CLS] + mean(patch)` beats `[CLS]` alone** for the downstream head on this
  task, consistently. Global-token-only pooling is too coarse for fine-grained
  morphology.
- **Position embeddings interpolate**, because local and global crops are
  different sizes - resampling the grid is not optional here, it is load-bearing.
- **The pretraining loss at initialisation should be near `2 * ln(out_dim)`.**
  With `out_dim=1024` that is about 13.9, and the smoke test reports 13.67.
  A value far below that at step zero means the centring is broken.

---

## Architecture

```
PRETRAIN                     student            teacher (EMA)
                              │                  │
  global crop ────────────────┼─────────────────>│
  local crop + patch mask ───>│                  │
                              │                  │
                       ViT backbone       ViT backbone (frozen)
                       [CLS] + patches    [CLS] + patches
                              │                  │
                       DINO head          DINO head
                              │                  │
                              └──── iBOT loss ───┘
                                 cls  : self-distillation
                                 patch: masked prediction
                                 centring prevents collapse

  teacher <- 0.996 * teacher + 0.004 * student

FINETUNE
  pretrained backbone -> [CLS] + mean(patch) -> LayerNorm -> Linear
  freeze_backbone=True gives the linear-probe protocol
  11.0M parameters (ViT-S/16, depth 12)
```

## Installation

```bash
git clone https://github.com/abedur/ibot-wbc.git
cd ibot-wbc
python -m venv .venv && source .venv/bin/activate    # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Requires Python 3.10+ and PyTorch 2.1+. A GPU is recommended for training but
not required — every module in this repository runs on CPU.

## Data

No clinical imagery is redistributed here. Place a dataset in this layout:

```
data/
  train/<class_name>/*.png
  val/<class_name>/*.png
  test/<class_name>/*.png
```

Class order is derived by sorting directory names and is stored in the
checkpoint, so evaluation cannot silently run against a different label order —
`src/evaluate.py` raises rather than reporting corrupted metrics.

## Usage

Verify the model builds and the shapes are right:

```bash
python src/model.py
```

Train:

```bash
python -m src.train --config configs/default.yaml --data-root data/
```

Evaluate a checkpoint on the held-out test split:

```bash
python -m src.evaluate --checkpoint runs/latest/best.pth --data-root data/
```

Override any config value from the command line:

```bash
python -m src.train --epochs 40 --batch-size 16 --lr 1e-4 --output runs/exp2
```

Pretrain, then fine-tune:

```python
from src.model import VisionTransformer, IBOTPretrainer, build_model
import torch

backbone = VisionTransformer(dim=384, depth=12, heads=6)
pretrainer = IBOTPretrainer(backbone, out_dim=4096)

out = pretrainer(student_view, teacher_view, mask)
out["loss"].backward()
pretrainer.update_teacher()
```

Then load the pretrained weights into a downstream classifier:

```python
classifier = build_model(num_classes=8)
classifier.load_pretrained("checkpoints/ibot_pretrain.pth")
```

Linear probe, to measure the representation rather than the fine-tuning:

```python
probe = build_model(num_classes=8, freeze_backbone=True)
```

## Results

Reported results for this method are in the published paper cited below. This
repository contains the implementation and the evaluation harness that produces
those metrics; it does not ship precomputed numbers, so that anything reported
from it is reproducible from a run you can inspect.

`src/evaluate.py` writes a `metrics.json` containing accuracy, macro precision /
recall / F1, weighted F1, Cohen's kappa, AUROC, the full confusion matrix, and
per-class figures. Pass `--positive-class <name>` to add sensitivity,
specificity, PPV and NPV.

## Repository layout

```
ibot-wbc/
├── src/
│   ├── model.py        ViT backbone, iBOT pretrainer, downstream head
│   ├── dataset.py      dataset, transforms, class weighting
│   ├── train.py        training loop, early stopping, checkpointing
│   ├── evaluate.py     held-out evaluation and metric export
│   └── utils.py        seeding, metrics, latency and parameter accounting
├── configs/
│   └── default.yaml    the configuration used for the reported runs
├── tests/              shape and invariant checks
└── requirements.txt
```

## Citation

```bibtex
@article{rahman2026ibot,
  title   = {Self supervised iBOT vision transformer framework for data efficient white blood cell classification},
  author  = {M. S. Rahman and K. C. Shekhor and M. A. Hossain and M. S. Hossain and C. Karmakar and et al.},
  journal = {Discover Artificial Intelligence},
  year    = {2026}
}
```

## Author

**Md Abedur Rahman** — Co-author on this work.
[GitHub](https://github.com/abedur) · [ORCID](https://orcid.org/0009-0009-9124-816X) · [LinkedIn](https://www.linkedin.com/in/abedur)

## License

MIT — see [LICENSE](LICENSE).

Released for research and educational use. This is not a medical device and has
not been evaluated by any regulatory body. It must not be used to make clinical
decisions about real patients.
