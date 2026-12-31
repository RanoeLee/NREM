# NREM

Nested Residual Evidence Modeling (NREM) assigns one anomaly score to each
motor from a six-channel end-of-line recording. It learns from unlabeled
training products that may include defects.

## Verify the ARA results

Download [reviewer quickcheck v2](https://github.com/RanoeLee/NREM/releases/tag/reviewer-quickcheck-v2)
and check your ZIP against [SHA256SUMS.txt](https://github.com/RanoeLee/NREM/releases/download/reviewer-quickcheck-v2/SHA256SUMS.txt).
Both packages cover the 600-motor validation set.

| Download | What to run after extraction |
| --- | --- |
| [Table only](https://github.com/RanoeLee/NREM/releases/download/reviewer-quickcheck-v2/nrem_table_v2.zip) | Run `python table.py` with the Python standard library to check 112 means and 112 sample standard deviations from 448 recorded rows across 16 split and seed pairs. |
| [Table, scores and 21 checkpoints](https://github.com/RanoeLee/NREM/releases/download/reviewer-quickcheck-v2/nrem_quickcheck_21models_v2.zip) | Run `python review.py` to check saved scores for split 1524 and seed 1177 at seven contamination rates. Add `--data-root /path/to/MotorEol_val_test_v1` to replay all 21 models. |

Each full NREM checkpoint reuses frozen autoencoder and SRE weights from
the final exponential moving average (EMA). Its ARA reference and REA
calibration were fitted on that run's original training cohort. Neither
ZIP contains waveforms. See [setup and replay commands](docs/REPRODUCIBILITY.md#verify-the-pretrained-models)
and [MotorEol data](docs/DATA.md).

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

To train a new model, supply a separate training cohort. Choose a fresh
output directory for each command.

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
