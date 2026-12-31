# Training and evaluation

For Table III, [verify the pretrained models](#verify-the-pretrained-models)
without training or recalibrating them.

## Installation

Use Python 3.10+ with a compatible PyTorch build. From the repository root,
install the package and run its local tests.

```bash
python -m pip install -e ".[dev]"
python -m pytest
```

Choose `--device cpu` for small local checks or `--device cuda` on a GPU
worker. The tests exercise the implementation on synthetic inputs. Replaying
a particular trained run also requires its own checkpoint and preprocessing.

## Training a new model

Supply a separate folder of unlabeled training products. Each `.npy` file
represents one motor, typically shaped `(6, 48000)`. Keep validation and
test records outside the training tree. The [public data archive](DATA.md)
contains only evaluation products.

```bash
python train.py --config configs/release/NREM.yaml \
  --train-root /path/to/training-only-products \
  --out runs/nrem_seed1177 --seed 1177 --device cuda
```

Give each training and evaluation command a new output directory. To run
a baseline, change both the configuration and the output directory.

| Configuration under `configs/release/` | Model | Primary product score |
| --- | --- | --- |
| `Benchmark.yaml` | Independent autoencoder | `raw_rec` = window mean of reconstruction energy |
| `SRE.yaml` | Independent autoencoder with SRE | `raw_u1` = window mean of cross-view energy |
| `NREM.yaml` | Autoencoder with SRE, ARA and REA | `REA` = `0.2 * T1 + 0.8 * T2` |

The full model also reports `raw_u12`, the window mean of `u1 + u2`. This
uncalibrated score uses the same weights and prototype as the full score.
For independent baselines, use the corresponding separately trained run.

The trainer fits channel normalization on the training cohort and freezes
the final EMA after 80 epochs. Initialization uses `--seed`. Stochastic
training and product ordering use `--seed` plus 4,000,003. For NREM, the
offline mask sampler starts from the initialization seed. Calibration reads
training products in loader order with a default batch size of 32 and collects
random and alternating descriptors for each batch. Preserve the file order,
batch size, seed and device when comparing prototypes. The
[mechanism guide](MECHANISM.md) specifies both median conventions.

## Refit a shared final EMA

For a frozen model whose original training inputs are available, run the
following command without an optimizer. It requires a trusted tensor state
dict (or its `model_state_dict` wrapper) with the matching
`model.backbone.*` and `model.intra_sample.*` keys. Only the old
`model.intra_run.*` keys are discarded. Provide the original per-channel
`median` and `robust_scale` arrays in an NPZ file. The JSON file must list
the complete original training cohort in mask-draw order as paths relative
to the training-only folder, for example `["a.npy", "b.npy", "c.npy"]`.
Verify the order, cohort membership, EMA provenance and initialization seed
against the original run before use.

```bash
python refit.py --ema ema.pt --normalizer normalizer.npz \
  --train-root /path/to/training-only-products --train-order order.json \
  --seed 1177 --out runs/refit_seed1177 --device cuda
```

This writes a fresh `checkpoint.pt` and `calibration.json`. Old scores and
references are never read. The default reference batch size is 32 products.
To reconstruct a **Table III** prototype from the original shared EMA and
its training cohort, add `--reference-batch-size 64` to the command above.
Batch boundaries can affect the random masks drawn with a fixed seed.
The pretrained NREM checkpoints already contain these prototypes and REA
statistics, so replay skips this step.

## Run artifacts

| File | Purpose |
| --- | --- |
| `checkpoint.pt` | Version 2 inference checkpoint with the final EMA, resolved configuration, normalizer and variant. Full NREM also stores the fitted ARA prototype and REA statistics here. |
| `training_snapshot.pt` | Training state before fitting the reference, for new training runs only. |
| `history.json` | Recorded history for new training runs only. |
| `calibration.json` | Human-readable calibration record. |

Use only checkpoints from trusted sources. The evaluator reads
`checkpoint.pt` from the directory given by `--run`. It needs neither
training waveforms nor a separate `reference.npz` file.

## Validation

[Extract and verify the data](DATA.md#download), then run this command
from the repository root.

```bash
python evaluate.py --run runs/nrem_seed1177 \
  --data-root data/MotorEol_val_test_v1 --split val \
  --out runs/nrem_seed1177_val --device cuda
```

The evaluator checks the selected split against its manifest and reads
explicit JSON labels. Scoring uses the checkpoint's frozen normalizer and,
for NREM, the fixed ARA prototype and REA calibration. No query labels or
scores participate in fitting these quantities.

- `scores.npz` contains ordered product IDs, labels, primary scores and
  branch readouts.
- `metrics.json` reports AUROC, average precision and recall at fixed
  false-positive budgets. Tied scores enter the decision set together.

Reserve `--split test` for final evaluation after freezing the model,
preprocessing, scoring choices and any decision thresholds. Use a new
output directory for that split.

## Verify the pretrained models

Use Python 3.10+ and the [v2 release](https://github.com/RanoeLee/NREM/releases/tag/reviewer-quickcheck-v2).
Download the [table ZIP](https://github.com/RanoeLee/NREM/releases/download/reviewer-quickcheck-v2/nrem_table_v2.zip)
or the [21-model ZIP](https://github.com/RanoeLee/NREM/releases/download/reviewer-quickcheck-v2/nrem_quickcheck_21models_v2.zip).
Compare its SHA-256 with [SHA256SUMS.txt](https://github.com/RanoeLee/NREM/releases/download/reviewer-quickcheck-v2/SHA256SUMS.txt)
before extraction. Run the commands below from the folder containing
`table.py`. Neither ZIP includes raw waveforms.

### Rebuild Table III

Both ZIPs include a standard-library check of the recorded validation metrics.

```bash
python table.py
```

The 448 rows in `runs.csv` cover seven contamination rates, four readouts
and 16 split and initialization pairs per cell. The script checks 112 means
and 112 sample standard deviations for AUROC, average precision and recall
at 1% and 5% false-positive rates. This check runs no model inference.

### Check saved validation scores

The remaining checks use the 21-model ZIP. Install its dependencies and
recompute the metrics from saved scores for all 600 validation motors.

```bash
python -m pip install -r requirements.txt
python review.py
```

The models cover split 1524 and initialization seed 1177 at 0%, 1%, 5%,
8%, 12%, 16% and 20% contamination. Each rate has three checkpoints and
four readouts, giving 28 readouts and 112 metrics. Compare these metrics
with the matching rows of `runs.csv`. The table means cover all 16 pairs.

| Method in `runs.csv` | Checkpoint | Readout | Product score |
| --- | --- | --- | --- |
| `Benchmark` | Independent Benchmark | `raw_rec` | Mean reconstruction energy |
| `SRE` | Independent SRE | `raw_u1` | Mean SRE energy |
| `SRE+ARA` | NREM | `raw_u12` | Mean of the per-window sum of SRE and ARA energies |
| `SRE+ARA+REA` | Same NREM | `REA` | `0.2 * T1 + 0.8 * T2` with frozen training calibration |

### Replay validation waveforms

Place the [MotorEol archive](DATA.md#download) in the extracted folder.
The first replay checks three models at 20% contamination. The second
checks all seven rates and writes results to a new directory.

```bash
tar -xzf MotorEol_val_test_v1.tar.gz
python review.py --data-root MotorEol_val_test_v1 --rate 20
python review.py --data-root MotorEol_val_test_v1 --out replay-all
```

Each checkpoint also works independently with the
[v2 evaluator](https://github.com/RanoeLee/NREM/blob/reviewer-quickcheck-v2/evaluate.py).
Run this example from the extracted folder with `evaluate.py` available
there, or supply its path in the command.

```bash
python evaluate.py --run weights/c20_NREM \
  --data-root MotorEol_val_test_v1 --split val \
  --out replay-nrem-20 --device cuda
```

The evaluator reads the batch size from the checkpoint. The reviewer
models use 4 for Benchmark and SRE and 64 for NREM. Each full model
uses the frozen autoencoder and SRE weights from its original final EMA.
Its ARA reference and REA statistics were refitted on its own 2,000
training products. [Model provenance](PROVENANCE.md) explains these steps.
