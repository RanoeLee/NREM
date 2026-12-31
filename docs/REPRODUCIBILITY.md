# Training and evaluation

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
contains only evaluation products. The current release does not distribute
pretrained ARA weights.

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
training products in loader order with a batch size of 32 and collects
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
references are never read. A shared EMA alone is insufficient to recover
ARA without its own training inputs.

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

**Archived CTM only.** These instructions apply to the
[v1 quickcheck](https://github.com/RanoeLee/NREM/releases/tag/reviewer-quickcheck-v1).
See the [earlier source tree](https://github.com/RanoeLee/NREM/tree/c105da226b05a5a1084bf7d5dd255bd32dfa586d).
The bundled models and scores cannot validate the ARA implementation.

Use Python 3.10+ and verify the [ZIP checksums](https://github.com/RanoeLee/NREM/releases/download/reviewer-quickcheck-v1/SHA256SUMS.txt).
Extract the [small table archive](https://github.com/RanoeLee/NREM/releases/download/reviewer-quickcheck-v1/nrem_table_v1.zip)
or the [21-model archive](https://github.com/RanoeLee/NREM/releases/download/reviewer-quickcheck-v1/nrem_quickcheck_21models_v1.zip).
From the extracted folder containing `table.py`, run `python table.py` to
aggregate the recorded results across 16 split and initialization pairs.

In the larger archive, verify the saved product scores with the bundled
`review.py`.

```bash
python -m pip install -r requirements.txt
python review.py
```

For waveform replay, place the [MotorEol archive](DATA.md#download) in the
same folder. The two replay commands below cover one contamination rate
and all seven rates, respectively.

```bash
tar -xzf MotorEol_val_test_v1.tar.gz
python review.py --data-root MotorEol_val_test_v1 --rate 20
python review.py --data-root MotorEol_val_test_v1 --out replay-all
```

The full replay uses 600 validation motors and checks 28 readouts and 112
metrics for split 1524 and initialization 1177. Compare the outputs with the
corresponding rows in `runs.csv`. The archive uses its own normalization,
CTM energies and calibration. Its full checkpoint supplies both the
uncalibrated sum and the calibrated two-stream score.
