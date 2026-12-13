# NREM

Nested Residual Evidence Modeling for product-level motor end-of-line anomaly detection under contaminated training.

## Verify the ablation results

Both [release packages](https://github.com/RanoeLee/NREM/releases/tag/reviewer-quickcheck-v1) work without retraining. Use Python 3.10+,
extract one ZIP, and run the commands from the folder containing `table.py`.

| Download | What you can verify |
| --- | --- |
| [Table check (17 KB)](https://github.com/RanoeLee/NREM/releases/download/reviewer-quickcheck-v1/nrem_table_v1.zip) | Run `python table.py` to recompute means and sample standard deviations from 448 recorded results across all 16 split and initialization pairs. Only the Python standard library is required. |
| [21 pretrained models (1.04 GB)](https://github.com/RanoeLee/NREM/releases/download/reviewer-quickcheck-v1/nrem_quickcheck_21models_v1.zip) | Includes the table check, saved product scores, and weights for split 1524 and initialization 1177 across all seven contamination rates. |

With the larger package, recompute metrics from saved scores first.

```bash
python -m pip install -r requirements.txt
python review.py
```

To run inference on the 600 validation motors, follow the
[waveform replay instructions](docs/REPRODUCIBILITY.md#verify-the-pretrained-models).
[SHA-256 checksums](https://github.com/RanoeLee/NREM/releases/download/reviewer-quickcheck-v1/SHA256SUMS.txt) are available for both ZIPs.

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

## Training and evaluating your own model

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
