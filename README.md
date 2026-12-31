# NREM

Nested Residual Evidence Modeling (NREM) assigns one anomaly score to each
motor from a six-channel end-of-line recording. It learns from unlabeled
training products that may include defects.

## How the current model works

1. An MLP autoencoder reconstructs each signal window. **Sample Residual
   Encoding (SRE)** compares two complementary views of the detached
   reconstruction residual.
2. **Asymmetric Residual Anchoring (ARA)** replaces Contextual Trajectory
   Modeling (CTM). After training, the frozen encoder builds a reference
   vector from randomly masked training windows. At inference, ARA measures
   each alternating-mask descriptor's deviation from that vector. It adds
   no trainable parameters.
3. **Residual Evidence Aggregation (REA)** calibrates each stream on the
   model's own training windows, applies a signed logarithm, and averages
   over windows. The product score is `0.2 * T1 + 0.8 * T2`. Higher scores
   indicate stronger evidence of a defect.

See [the equations and masking rules](docs/MECHANISM.md) and
[the differences between model versions](docs/PROVENANCE.md).

## Get started

Use Python 3.10+ with a compatible PyTorch installation. The test suite can
run without the MotorEol dataset.

```bash
python -m pip install -e ".[dev]"
python -m pytest
```

**No pretrained ARA checkpoint is available in this release.** The following
commands require a separate training cohort. Choose a fresh output directory
for each command.

```bash
python train.py --config configs/release/NREM.yaml \
  --train-root /path/to/training-only-products \
  --out runs/nrem_seed1177 --seed 1177 --device cuda
```

After [downloading and extracting MotorEol](docs/DATA.md), evaluate the
validation split with the trained run's version 2 checkpoint.

```bash
python evaluate.py --run runs/nrem_seed1177 \
  --data-root data/MotorEol_val_test_v1 --split val \
  --out runs/nrem_seed1177_val --device cuda
```

The [training and evaluation guide](docs/REPRODUCIBILITY.md) describes the
three configurations, saved artifacts and score definitions. With an
existing final EMA and its original training inputs, you can also
[refit the ARA and REA references](docs/REPRODUCIBILITY.md#refit-a-shared-final-ema)
without training.

## MotorEol data

The [dataset page](https://github.com/RanoeLee/IPML-EOL-datasets/tree/main/MotorEol)
links to the [validation and test archive](https://github.com/RanoeLee/IPML-EOL-datasets/releases/download/val-test-v1-20261209/MotorEol_val_test_v1.tar.gz).
It includes NumPy signals, JSON labels, membership manifests and checksums.

| Split | Products | Normal | Abnormal |
| --- | ---: | ---: | ---: |
| Validation | 600 | 300 | 300 |
| Test | 400 | 200 | 200 |

Keep both splits separate from training, normalization and calibration.
The Motor training set is scheduled for public release upon acceptance of
the accompanying manuscript.

## Archived CTM quickcheck

The [v1 release](https://github.com/RanoeLee/NREM/releases/tag/reviewer-quickcheck-v1)
verifies the earlier CTM model only. Its weights and recorded scores cannot
verify ARA. Use the bundled scripts for replay and the
[archived source at `c105da2`](https://github.com/RanoeLee/NREM/tree/c105da226b05a5a1084bf7d5dd255bd32dfa586d)
for the previous implementation.

| Download | Scope |
| --- | --- |
| [Table check (17 KB)](https://github.com/RanoeLee/NREM/releases/download/reviewer-quickcheck-v1/nrem_table_v1.zip) | `python table.py` recomputes means and sample standard deviations from 448 recorded results using the Python standard library. |
| [21 pretrained models (1.04 GB)](https://github.com/RanoeLee/NREM/releases/download/reviewer-quickcheck-v1/nrem_quickcheck_21models_v1.zip) | Includes the table check, saved product scores and weights for split 1524 and initialization 1177 at seven contamination rates. |

See [archive checksums](https://github.com/RanoeLee/NREM/releases/download/reviewer-quickcheck-v1/SHA256SUMS.txt)
and [validation replay instructions](docs/REPRODUCIBILITY.md#verify-the-pretrained-models).
