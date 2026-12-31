# MotorEol data

## Download

The [reviewer packages](REPRODUCIBILITY.md#verify-the-pretrained-models)
contain no waveforms. Rebuilding the table and checking saved scores
require no dataset download. Use the validation split below to replay the
pretrained models.

- [MotorEol dataset page](https://github.com/RanoeLee/IPML-EOL-datasets/tree/main/MotorEol)
- [Validation/test archive](https://github.com/RanoeLee/IPML-EOL-datasets/releases/download/val-test-v1-20261209/MotorEol_val_test_v1.tar.gz)
- [Release and archive checksum file](https://github.com/RanoeLee/IPML-EOL-datasets/releases/tag/val-test-v1-20261209)

| Item | Value |
| --- | --- |
| Version | `val-test-v1-20261209` |
| Filename | `MotorEol_val_test_v1.tar.gz` |
| Bytes | 784,586,202 |
| SHA-256 | `e10c273a526c2040a745bb76e41a74af98a93bf6a1d7a2b2bffaa75abef471ce` |
| val | 600 products: 300 normal / 300 abnormal |
| test | 400 products: 200 normal / 200 abnormal |

```bash
mkdir -p data
tar -xzf MotorEol_val_test_v1.tar.gz -C data
(cd data/MotorEol_val_test_v1 && sha256sum -c SHA256SUMS.txt)
```

## Paths and format

```text
data/MotorEol_val_test_v1/
|-- val/*.npy
|-- test/*.npy
|-- labels/val.json
|-- labels/test.json
|-- manifests/val.json
|-- manifests/test.json
|-- README.md
`-- SHA256SUMS.txt
```

Each `.npy` is one product-level signal. The released Motor inputs have six
channels and 48,000 time points. JSON labels map neutral product identifiers
to 0 (normal) or 1 (abnormal). Each manifest declares product identity,
relative path, byte size, and waveform SHA-256. The evaluator verifies the
requested split's files against its manifest and reads labels from JSON.

Validation and test membership are fixed. Use validation for development.
Freeze model weights, preprocessing, scoring and thresholds before final
test evaluation. Fit the channel normalizer, ARA prototype and REA statistics
on training products only. Keep both evaluation splits outside the training tree.

## Training data

The Motor training set is scheduled for public release upon acceptance of
the accompanying manuscript. For a new run, supply a separate, authorized
folder of unlabeled training products as described in the
[training guide](REPRODUCIBILITY.md#training-a-new-model).
