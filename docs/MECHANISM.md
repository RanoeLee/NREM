# Current NREM mechanism

## Residual evidence

The windowed MLP reconstruction branch produces residuals. SRE encodes two
complementary masked views with an asymmetric predictor and stop-gradient,
using the same reconstruction, view, variance, and covariance losses as the
native source. The configured residual mask ratio is 0.30.

## Contextual trajectory modeling

CTM consumes detached SRE descriptors. Its scale head is disabled, and its
Student-t energy uses fixed scale. Window length 1024 and stride 512 imply an
overlap guard radius of one: a target and its overlapping neighbors are
excluded from its context. Inference uses eight deterministic target groups.
CTM loss does not backpropagate through descriptors. Global clipping still
operates on the full model's gradient vector during joint training.

## Training endpoint

The supplied configurations use 80 epochs, batch size 4, AdamW, clipping 5,
and EMA decay 0.995. The endpoint is final EMA; validation performance does not
select a checkpoint. Initialization and stochastic training/order use separate
seeds. Channel normalization is fitted on the actual training cohort.

## R1 residual evidence aggregation

For each active stream, pool its own training-reference window energies.
The center is the ordinary midpoint median and the scale is
`1.482602218505602 * median(abs(energy - center))`. Nonfinite or zero scale
is rejected. Query energies never fit or update these statistics.

For a query window, compute `z = (energy - center) / scale`, then
`sign(z) * log(1 + abs(z))`. Average these transformed windows to obtain
`T1` and `T2`; the full product score is `0.2 * T1 + 0.8 * T2`.
Calibration and transformed scoring use float64. Raw branch readouts retain
the native float32 reduction. This is the scoring path called by the public
`evaluate.py` through `motor80_training.score_branches`.

The module also retains lower-level compatibility scorers required by the
native model. The current public readout is the R1 path described above.
