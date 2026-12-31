import json

import numpy as np
import pytest
import torch
import yaml

from tests.test_feature_probe import tiny_cfg
from tests.test_public_data import package


@pytest.mark.parametrize("variant,primary", [
    ("Benchmark", "raw_rec"), ("SRE", "raw_u1"), ("NREM", "REA")])
def test_synthetic_training_and_json_evaluation_use_final_ema(tmp_path, variant, primary):
    from nrem.engine.public_release import train_release, evaluate_release
    torch.set_num_threads(1)
    cfg = tiny_cfg()
    cfg['data'].update(channels=2, max_len=48, normalize='robust_mad', strict_checks=True)
    cfg['train'].update(epochs=2, batch_size=2, num_workers=0, progress=False)
    cfg["nrem"].update(use_view=variant != "Benchmark", use_ara=variant == "NREM")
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
    assert checkpoint["variant"] == variant and checkpoint["version"] == 2
    assert not (run / "reference.npz").exists()
    snapshot = torch.load(run / 'training_snapshot.pt', map_location='cpu', weights_only=False)
    for key, value in checkpoint["state_dict"].items():
        if key in ("model.ara.mu_ref", "model.rea.stats"):
            assert torch.count_nonzero(value)
            assert not torch.count_nonzero(snapshot["evaluation_ema_state"][key])
        else:
            assert torch.equal(value, snapshot["evaluation_ema_state"][key])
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
    assert saved['primary'].tolist() == saved[primary].tolist()
    if variant == "NREM":
        assert "raw_u12" in saved
        np.testing.assert_allclose(saved['primary'], .2 * saved['T1'] + .8 * saved['T2'], atol=1e-15)
    metrics = json.loads((result / 'metrics.json').read_text())
    assert metrics['primary_score'] == primary
    assert 0 <= metrics['auroc'] <= 1
    assert metrics['split'] == 'val' and metrics['products'] == 2
    with pytest.raises(FileExistsError):
        evaluate_release(run, data, 'val', result, 'cpu')


def test_public_evaluation_data_cannot_be_used_as_training(tmp_path):
    from nrem.engine.public_release import train_release
    package(tmp_path)
    with pytest.raises(ValueError, match='training'):
        train_release(tmp_path / 'unused.yaml', tmp_path, tmp_path / 'out', 1177, 'cpu')


def test_legacy_checkpoint_rejected_before_opening_evaluation_data(tmp_path):
    from nrem.engine.public_release import evaluate_release
    torch.save({"version": 1, "variant": "CTM"}, tmp_path / "checkpoint.pt")
    with pytest.raises(ValueError, match="v2 checkpoint"):
        evaluate_release(tmp_path, tmp_path / "missing", "val", tmp_path / "out", "cpu")


def test_nested_evaluation_package_rejected_before_normalization(tmp_path):
    from nrem.engine.public_release import train_release
    nested = tmp_path / "release"
    nested.mkdir()
    package(nested)
    with pytest.raises(ValueError, match="training-only"):
        train_release(tmp_path / "unused.yaml", tmp_path, tmp_path / "out", 1177, "cpu")


@pytest.mark.parametrize("batch_size", [32, 64])
def test_refit_preserves_ema_and_rejects_duplicate_training_files(tmp_path, batch_size):
    from nrem.engine.public_release import refit_release
    from nrem.methods.nrem import NREMMethod
    cfg = tiny_cfg()
    cfg["data"]["normalize"] = "robust_mad"
    config = tmp_path / "config.yaml"
    config.write_text(yaml.safe_dump(cfg))
    model = NREMMethod(cfg)
    ema = tmp_path / "ema.pt"
    state = {k: v.detach() for k, v in model.named_parameters()}
    torch.save({"model_state_dict": state}, ema)
    norm = tmp_path / "norm.npz"
    np.savez(norm, median=np.zeros(2), robust_scale=np.ones(2))
    root, order = tmp_path / "train", tmp_path / "order.json"
    root.mkdir()
    for i in range(2):
        np.save(root / f"{i}.npy", np.random.default_rng(i).normal(size=(2, 48)))
    order.write_text(json.dumps(["1.npy", "1.npy"]))
    run = tmp_path / "run"
    with pytest.raises(ValueError, match="duplicate"):
        refit_release(config, ema, norm, root, order, run, 4821, "cpu")
    order.write_text(json.dumps(["1.npy", "0.npy"]))
    with pytest.raises(ValueError, match="positive integer"):
        refit_release(config, ema, norm, root, order, run, 4821, "cpu", reference_batch_size=0)
    audit = refit_release(config, ema, norm, root, order, run, 4821, "cpu",
                          reference_batch_size=batch_size)
    assert audit["updates"] == 0 and audit["products"] == 2
    saved = torch.load(run / "checkpoint.pt", map_location="cpu", weights_only=True)
    assert saved["seed"] == 4821 and saved["reference_batch_size"] == batch_size
    assert all(torch.equal(saved["state_dict"][k], v) for k, v in state.items())
    assert set(p.name for p in run.iterdir()) == {"checkpoint.pt", "calibration.json"}
