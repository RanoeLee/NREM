# Source provenance

Native source: `0dc5929fd515e620423ca93ac09682bcb6dc98b2`. Core and dependency files below are copied byte-for-byte. Public file adapters and documentation are separate from the native scientific implementation.

The three public YAML files are flattened, resolved copies of the native Motor80 full, SRE, and Benchmark configurations. No loss, training, CTM or formal-evaluation parameter is changed.

## Exact source files

| File | SHA-256 |
| --- | --- |
| `nrem/__init__.py` | `a2aad5e901b2636aad948895e5ba90e0dbdb28602c7374b5c9b9a9c261690bae` |
| `nrem/config.py` | `3d6f3bafa45f06c1390479abfca34d56421f37163780471d378c2e994fb74fc1` |
| `nrem/data/__init__.py` | `5a0cf78af944c1c4fca8e86f9b65ba67d62a2c2d0729f418b9725ac35e9b4b9c` |
| `nrem/data/dataset.py` | `8652d31d88e49773fedd35e841af8c1c7fca19c1c6e270cc3722a7f7d246938e` |
| `nrem/engine/__init__.py` | `9f808cf279dd923e159ad0afed03e50c60bb0793884d533a4bc1bff8586375c6` |
| `nrem/engine/budget_online.py` | `2d811042405e5549f22fc46b7c3b39307a982a37809288a89ee109329fcb417a` |
| `nrem/engine/checkpoint.py` | `2bf188f1c14c3b4fc8e4c7e4bea43108d96d3de1cfcd102839dce545115a2cb5` |
| `nrem/engine/continuous_calibration.py` | `f291de7190e3e09eb37971d3c79f5e876f37475cff4e39cde3c376f42c17a91a` |
| `nrem/engine/eval_loop.py` | `2d4c7bbead269ba8386a38839c9a011d3137cc3b7b281a06ca44d2f3f463ff40` |
| `nrem/engine/feature_probe.py` | `5ebdd082fca41d4a3cca6ec0905f115680de225fd9013112fd8b7436b9d5aad7` |
| `nrem/engine/motor80_training.py` | `b622a5b87a250842a5a5b2de7e60db97f02430074b51723477d74699f4cdfd68` |
| `nrem/engine/online_probe.py` | `b8edd55e9aadc0f3cd28fd956dd39654eb5da129919082713a8a04d68ef60b80` |
| `nrem/engine/train_loop.py` | `43783515194a117ee7a7b5d07b953956553cb7c88feb725a7f58ebb84bcce338` |
| `nrem/methods/__init__.py` | `4d8f9cc96f5c6d14d8ac4f88788b98e2baa4e16aa9747519aca56bee718cfe2b` |
| `nrem/methods/deepsvdd.py` | `c5fb33d55b85a1c847d655e165f473659c9b1d1918d07f65c1d7403d6d832f38` |
| `nrem/methods/factory.py` | `4ca7d219543043781f41fca8c249a2aafb13805803d4c85104b75c612011cfa9` |
| `nrem/methods/nrem.py` | `c114d88cbedd10704234a13611698adcf7401ffaf43b884fc6b04cd49948a606` |
| `nrem/methods/official_baselines.py` | `3c66177d9478087ef82ed2199b724037d37a4b3114703696b87e2d4868fe92ab` |
| `nrem/methods/official_usad.py` | `944b98a05427692e806b0b92cf16a30dcea9c16fdd708e6ed541b50afe919303` |
| `nrem/methods/reconstruction_baselines.py` | `3bf134719af2fc5c822cd5250e649b3fa8346ba8f9fa530d98e14e0e070acce8` |
| `nrem/models/__init__.py` | `a2306bdcc245e0079cde9f077070e633b2f15822dce0047b094b0ddc8e73556d` |
| `nrem/models/backbone.py` | `fef3fb530830a85830f3c676c885fce1a10b92fc58bb9f14ab9f2ce4e5dfd915` |
| `nrem/models/ctm.py` | `39f79b505070c979c26d4e7e3a8db3890e3bdf9f305ae0102a9fbb4f8a3e86c5` |
| `nrem/models/nrem.py` | `05d797d59c415d22b86da19b67e56b8122154ad4b52e6e584a2e529cd745be78` |
| `nrem/models/sre.py` | `5252e02af325bdf8c460e4228adb01397928c153ff78649315365641bcc3c074` |
| `nrem/modules/__init__.py` | `0c6af2ad2eb5c11091e977140e82c441d125729efd1dd266d5aabc336449aab1` |
| `nrem/modules/anti_collapse.py` | `e7653c48b38caa66142b035e08925f28607022bbe10137bc9981b25ad0db46ed` |
| `nrem/modules/masking.py` | `c478690330ea53304dcd215602d4d086e5e0f7f8546337bec5bcd5778a2f4eed` |
| `nrem/modules/rea.py` | `aa7f5531b4a85d3b153304b2fa9d3ac99293b7e272997497bbade8268d7b3a35` |
| `nrem/modules/student_t.py` | `9a7517cb6a151566d5d6799d43db9a6e96b5534b45f90c32c8e4d9ac22ed25b5` |
| `nrem/modules/windowing.py` | `fea751ed4f3d309054a757b6b8cae415fab50c0071381cc8c70cd7f65b8f7081` |
| `nrem/utils/__init__.py` | `9b04cfbe158ea8060cbc3bd532cb88361ac48c392921ae7c233992d19c752ec8` |
| `nrem/utils/io.py` | `d220642d1b6dd029f98fb75771a8cccdbbba049cacd5eb3ba43ca2503627a78f` |
| `nrem/utils/metrics.py` | `66eddbdef5ec8a8a32f86b16fd34b51c31238f90b4e4c4a9319ea82a5287d964` |
| `nrem/utils/misc.py` | `4b591462fd0230ee93a3986608494f20bef92d8eb3c5fb6bb4e8d4ae9935795a` |

## Public interface additions

`nrem/data/public_package.py` validates released JSON split metadata and waveform integrity. `nrem/engine/public_release.py`, `train.py`, and `evaluate.py` connect file inputs to the native `train_fixed`, `collect_branches`, and `score_branches` functions. They preserve training-only normalization, the final EMA endpoint, and the own-TRAIN R1 reference.

The native checkpoint/RNG equivalence tests remain in the public test suite. Historical-source lookup tests and private batch-controller tests are excluded. The source tree excludes private scheduler controllers and manuscript files.

The [reviewer release](https://github.com/RanoeLee/NREM/releases/tag/reviewer-quickcheck-v1) provides the validation ablation results and 21 pretrained models as separate downloads. Its inference code corresponds to [commit `b375fd1`](https://github.com/RanoeLee/NREM/tree/b375fd125c7bf33276c5f65c7f94ebf6fef15d79). See the [verification instructions](REPRODUCIBILITY.md#verify-the-pretrained-models) for the scope of each check.
