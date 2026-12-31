# NREM with Asymmetric Residual Anchoring

A MotorEol product has six channels and 48,000 samples per channel. The
training cohort supplies a fixed channel normalizer. Windows of length 1,024
with stride 512 yield 92 complete windows per motor. The last 384 samples
fall outside those windows.

## Reconstruction and Sample Residual Encoding

For an error vector `delta`, the shared Student-t energy is

```text
rho(delta) = 2.5 * log1p(mean(delta ** 2) / 4)
```

The mean is over the components of one error vector. The autoencoder
reconstructs a flattened window with hidden width 1,024 and latent width
256. Its reconstruction energy `rec` is `rho(x - AE(x))`. The SRE input
is the detached residual `r = stop_gradient(x - AE(x))`.

A shared convolutional encoder produces two 128-dimensional vectors from
complementary views of each residual. During training, draw independent mask
entries over windows, channels and time, keeping each entry with probability
0.70 in view A. View B receives the complement. During inference, view A
receives even sample indices (starting at zero) and view B receives odd
indices, with the same pattern across all channels.

```text
a  = encoder(mask * r)
b  = encoder((1 - mask) * r)
e  = (a + b) / 2
u1 = (rho(predictor(a) - stop_gradient(b))
    + rho(predictor(b) - stop_gradient(a))) / 2
```

The full training loss combines mean reconstruction and prediction energies
with variance and covariance penalties on the two encoder outputs.

```text
loss = mean(rec) + 0.1 * mean(u1) + 0.05 * variance_loss + covariance_loss
```

AdamW runs for 80 epochs with batch size 4, learning rate `5e-4`, weight
decay `1e-5` and gradient norm clipping at 5. With 2,000 training products
this gives 40,000 optimizer steps. The exponential moving average (EMA) uses
decay 0.995. Freeze the final EMA for all subsequent steps.

## Asymmetric Residual Anchoring

The reference and the scored descriptor use different masks. One pass
through the training loader collects both sets of descriptors. Use the
initialization seed for mask sampling and preserve the original product
order and batch size. The default is 32 products. The Table III reference
uses 64 products per batch. For each batch, reuse the same residuals for
both operations.

1. Use synchronized alternating masks to collect `u1` and `e_alt`.
2. Use independent random masks with the training probabilities to collect
   `e_random`. The model remains in evaluation mode throughout.

Pool the random descriptors across products and windows. The reference is
the coordinate-wise **lower median** (`torch.median` along the pooled axis).
For 2,000 products, each coordinate uses the 92,000th of 184,000 sorted
values, counting from one. Store the resulting 128 float32 values (512 bytes).

```text
mu_ref = lower_median(e_random, over=all_training_windows)
u2     = rho(e_alt - mu_ref)
```

Use the same fixed `mu_ref` for the alternating training descriptors and
all future queries. ARA has no optimizer state or loss term. Each window
can be scored independently of neighboring windows.

## Residual Evidence Aggregation

Fit one center and scale per energy stream on the pooled **alternating**
training windows. REA uses float64 arithmetic and the **midpoint median**,
which averages the two central values for an even count.

```text
center = median(u_train)
scale  = max(1.482602218505602 * median(abs(u_train - center)), 1e-6)
z      = (u - center) / scale
T      = mean_over_windows(sign(z) * log1p(abs(z)))
```

Apply this calculation separately to `u1` and `u2`. The final product score
is `0.2 * T1 + 0.8 * T2`. A larger score indicates a more anomalous motor.
Evaluation uses only the alternating masks and the frozen normalizer,
prototype and four REA scalars. Query products never update them.

See [training and evaluation](REPRODUCIBILITY.md) for the independent
baselines and the uncalibrated two-stream score.
