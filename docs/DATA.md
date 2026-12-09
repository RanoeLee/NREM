# MotorEol data

## Download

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
cd data/MotorEol_val_test_v1
sha256sum -c SHA256SUMS.txt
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

Validation and test membership are fixed. Use validation for development;
freeze model weights, preprocessing, scoring, and thresholds before final
test evaluation. Normalization and REA reference statistics are fitted on
training products only. Do not train on the released evaluation products.

## Training data

**The Motor training set will be publicly released upon acceptance of the
accompanying NREM manuscript.** The current public archive contains validation
and test products. Train the code only with a separate, authorized training
population; training and evaluation datasets must remain disjoint.
