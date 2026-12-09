import json

import numpy as np
import pytest
import torch
import yaml

from tests.test_feature_probe import tiny_cfg
from tests.test_public_data import package


def test_synthetic_training_and_json_evaluation_use_final_ema_and_native_r1(tmp_path):
    from nrem.engine.public_release import train_release, evaluate_release
    torch.set_num_threads(1)
    cfg = tiny_cfg()
    cfg['data'].update(channels=2, max_len=48, normalize='robust_mad', strict_checks=True)
    cfg['train'].update(epochs=2, batch_size=2, num_workers=0, progress=False)
    cfg['nrem'].update(detach_ctm_input=True, ctm_use_scale_head=False)
    config = tmp_path / 'config.yaml'
    config.write_text(yaml.safe_dump(cfg))
    train_root = tmp_path / 'train'
    train_root.mkdir()
    for index in range(4):
        np.save(train_root / f'opaque_{index}.npy',
                np.random.default_rng(index).normal(size=(2, 48)).astype(np.float32))
    run = tmp_path / 'run'
    train_release(config, train_root, run, 1177, 'cpu')
    checkpoint = torch.load(run / 'checkpoint.pt', map_location='cpu', weights_only=False)
    assert checkpoint['audit']['endpoint'] == 'final_ema'
    assert checkpoint['audit']['final_epoch'] == 1
    assert checkpoint['audit']['updates'] == 4
    data = tmp_path / 'data'
    data.mkdir()
    package(data)
    result = tmp_path / 'evaluation'
    evaluate_release(run, data, 'val', result, 'cpu')
    saved = np.load(result / 'scores.npz', allow_pickle=False)
    assert saved['keys'].tolist() == ['opaque_a', 'opaque_b']
    assert saved['labels'].tolist() == [1, 0]
    assert saved['primary'].tolist() == saved['REA_R1'].tolist()
    np.testing.assert_allclose(saved['primary'], .2 * saved['T1'] + .8 * saved['T2'], atol=1e-15)
    metrics = json.loads((result / 'metrics.json').read_text())
    assert 0 <= metrics['auroc'] <= 1
    assert metrics['split'] == 'val' and metrics['products'] == 2
    with pytest.raises(FileExistsError):
        evaluate_release(run, data, 'val', result, 'cpu')


def test_public_evaluation_data_cannot_be_used_as_training(tmp_path):
    from nrem.engine.public_release import train_release
    package(tmp_path)
    with pytest.raises(ValueError, match='training'):
        train_release(tmp_path / 'unused.yaml', tmp_path, tmp_path / 'out', 1177, 'cpu')
