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

## How archived ARA experiments were produced

The archived ARA experiments reused the frozen autoencoder and SRE weights
from earlier full-model EMA checkpoints. For each run, the shared encoder
produced descriptors from its original training cohort. These descriptors
supplied a new ARA prototype and fresh REA calibration. The archived
experiments used no CTM outputs for scoring and performed no additional
neural training.

Running `train.py` now trains a new model from initialization with the
current objective. Even with the same seed, a new optimization run can
produce different weights from the archived EMA. Reproducing the archived
scores requires those exact frozen weights, the matching normalizer,
training cohort and mask draws. Pretrained ARA checkpoints are unavailable
in this release.

## Historical CTM release

The [previous public source](https://github.com/RanoeLee/NREM/tree/c105da226b05a5a1084bf7d5dd255bd32dfa586d)
uses Contextual Trajectory Modeling (CTM) for the second stream. The
[reviewer quickcheck v1](https://github.com/RanoeLee/NREM/releases/tag/reviewer-quickcheck-v1)
preserves that method's saved results, model weights and replay scripts.
Its second-stream energies, calibration statistics and checkpoint format
are specific to the previous method. Follow the
[archived verification instructions](REPRODUCIBILITY.md#verify-the-pretrained-models)
to inspect the CTM results. These files cannot establish ARA performance.
