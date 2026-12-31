# Contributing

Keep each change focused on one scientific or engineering question.

1. Create an isolated Python environment and install `.[dev]`.
2. Add a focused test for each behavior change. Use synthetic data to test
   training, ARA reference fitting and REA calibration.
3. Run `python -m pytest` and `python -m compileall -q nrem train.py refit.py evaluate.py tests`.
4. Exclude datasets, checkpoints, run directories, logs, credentials and
   machine-specific paths from commits.
5. Keep configuration names and documentation consistent with the three
   published variants (Benchmark, SRE and NREM). Document any change to the
   checkpoint format or to the training-only calibration procedure.

Bug reports should include the configuration path, Python and PyTorch
versions, input shape, command and traceback. Remove private identifiers
and use a synthetic signal whenever possible.
