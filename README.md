# NREM

Nested Residual Evidence Modeling for product-level motor end-of-line anomaly detection under contaminated training.

## Method

NREM learns reconstruction residuals with **Sample Residual Evidence (SRE)**,
models descriptor context with **Contextual Trajectory Modeling (CTM)**,
and combines the two streams through **Residual Evidence Aggregation (REA)**.

This release provides the current native implementation: an MLP reconstruction
backbone, complementary residual views, detached CTM input, fixed CTM scale,
and context masks that exclude overlapping neighbors. REA calibrates window
energies against the model's own training reference using pooled midpoint
median/MAD statistics, applies a signed-log transformation, and combines
product scores as `0.2 * T1 + 0.8 * T2`.

The published configurations use 80 epochs, batch size 4, gradient clipping 5,
and final EMA with decay 0.995. See [mechanism details](docs/MECHANISM.md).

## Data

[MotorEol validation and test sets](https://github.com/RanoeLee/IPML-EOL-datasets/tree/main/MotorEol) are available as
[one independent Motor package](https://github.com/RanoeLee/IPML-EOL-datasets/releases/download/val-test-v1-20261209/MotorEol_val_test_v1.tar.gz):

| Split | Products | Normal | Abnormal |
| --- | ---: | ---: | ---: |
| Validation | 600 | 300 | 300 |
| Test | 400 | 200 | 200 |

The package contains NumPy signals, explicit JSON labels, membership manifests,
and file checksums. [Data instructions](docs/DATA.md) describe the exact paths.

**The Motor training set will be publicly released upon acceptance of the
accompanying NREM manuscript.** Training data are not included in the current
validation/test download.

## Installation

Use Python 3.10 or later and a suitable PyTorch installation.

```bash
python -m pip install -e ".[dev]"
python -m pytest
```

## Training and evaluation

Once a separate training dataset is available:

```bash
python train.py --config configs/release/NREM.yaml \
  --train-root /path/to/training-only-products \
  --out runs/nrem_seed1177 --seed 1177 --device cuda
```

Given a trained run with its checkpoint and training reference, evaluate the
released validation split:

```bash
python evaluate.py --run runs/nrem_seed1177 \
  --data-root data/MotorEol_val_test_v1 --split val \
  --out runs/nrem_seed1177_val --device cuda
```

Use `--split test` with a new output path for final testing after model weights,
preprocessing, score definitions, and decision thresholds have been frozen.
The evaluator reads explicit JSON labels for the opaque product filenames.
See [usage and reproducibility](docs/REPRODUCIBILITY.md) for all artifacts.

## Implementation and provenance

The native mechanism and training/scoring dependencies are copied from source
commit `0dc5929fd515e620423ca93ac09682bcb6dc98b2`. The public command-line
adapters handle file loading, released JSON metadata, and artifact persistence.
Resolved configurations preserve the source values. See
[source provenance](docs/PROVENANCE.md).

This repository distributes source code and configurations. Experimental result
tables and pretrained model assets are not included in this version.
