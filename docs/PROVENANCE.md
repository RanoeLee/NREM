# Model versions and reproducibility

## Current public code

The public entry points are [train.py](../train.py) and
[evaluate.py](../evaluate.py). The [release configurations](../configs/release)
specify the independent autoencoder, independent SRE and full NREM runs.
The current full model trains the autoencoder and SRE. It fits Asymmetric
Residual Anchoring (ARA) and Residual Evidence Aggregation (REA) after
freezing the final EMA.

A version 2 NREM checkpoint stores the fitted reference vector and four
calibration scalars alongside the inference weights and normalizer. Each
training cohort produces its own reference and calibration. See
[the scoring equations](MECHANISM.md) and [run artifacts](REPRODUCIBILITY.md#run-artifacts).

## Reviewer quickcheck v2

The [v2 release](https://github.com/RanoeLee/NREM/releases/tag/reviewer-quickcheck-v2)
includes the [ARA implementation](https://github.com/RanoeLee/NREM/tree/reviewer-quickcheck-v2).
The table covers four splits and four initialization seeds. The 21
checkpoints cover split 1524 and seed 1177, with separate Benchmark, SRE
and NREM models at each of seven contamination rates.

For each full NREM run, we kept the frozen autoencoder and SRE parameters
from the original final EMA and retained the matching channel normalizer.
We fitted a new ARA reference and REA statistics on that run's 2,000
training products, without updating neural parameters or using CTM outputs.
The two NREM readouts, `raw_u12` and `REA`, share this checkpoint.
The Benchmark and SRE readouts use their own independently trained models.

Table III used batches of 64 products to fit each ARA reference. The
figure example used the default batch size of 32. Different batch sizes
can change the random masks drawn for a given seed. The v2 checkpoints
store the Table III reference and calibration. Replay uses batches of 64
for NREM and 4 for the independent Benchmark and SRE models.

The [replay instructions](REPRODUCIBILITY.md#verify-the-pretrained-models)
cover saved scores and validation waveforms. The ZIPs omit raw signals.
All 21 checkpoints include the preprocessing and scoring state needed for
evaluation without the training cohort.

Running `train.py` now trains a new model from initialization with the
current objective. Even with the same seed, a new optimization run can
produce different weights from the archived EMA. Rebuilding a prototype
from the original EMA requires the matching normalizer, training cohort
and mask draws. See [how to refit a shared EMA](REPRODUCIBILITY.md#refit-a-shared-final-ema).

## Historical CTM source

The [previous public source](https://github.com/RanoeLee/NREM/tree/c105da226b05a5a1084bf7d5dd255bd32dfa586d)
used Contextual Trajectory Modeling (CTM) for the second stream.
Its second-stream energies and calibration are specific to CTM.
