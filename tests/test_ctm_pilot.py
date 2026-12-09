import importlib.util
from pathlib import Path
import subprocess

import pytest
import torch

from nrem.models.ctm import ContextualTrajectoryModel
from nrem.models.nrem import NREMModel


def tiny_cfg(detach):
    return {'data': {'channels': 2, 'max_len': 256}, 'nrem': {
        'window_size': 64, 'stride': 32, 'backbone': 'mlp', 'hidden_dim': 16,
        'latent_dim': 4, 'd_model': 8, 'residual_enc_hidden': [4, 8],
        'predictor_hidden_dim': 8, 'dynamics_layers': 2,
        'detach_ctm_input': detach, 'loss_weights': {
            'rec': 0., 'view': 0., 'dyn': 1., 'var': 0., 'cov': 0.}}}


@pytest.mark.parametrize('detach', [False, True])
def test_ctm_only_loss_respects_descriptor_gradient_barrier(detach):
    torch.manual_seed(71)
    model = NREMModel(tiny_cfg(detach))
    out = model(torch.randn(2, 2, 256), training=True)
    out.loss.backward()
    norm = sum(float(p.grad.abs().sum()) for p in model.sre.parameters() if p.grad is not None)
    assert (norm == 0) if detach else (norm > 0)
    assert all(p.grad is None or not torch.count_nonzero(p.grad) for p in model.backbone.parameters())
    assert any(p.grad is not None and torch.count_nonzero(p.grad) for p in model.ctm.parameters())




def test_head_free_ctm_uses_fixed_scale_and_has_no_scale_parameters():
    model = ContextualTrajectoryModel(d_model=8, layers=2, use_scale_head=False)
    assert not any('to_log_scale' in n for n, _ in model.named_parameters())
    x = torch.randn(1, 12, 8)
    result = model.forward_eval(x)
    expected = torch.zeros(1, 12)
    for group in range(4):
        mask = torch.zeros(1, 12, dtype=torch.bool)
        mask[:, group::4] = True
        mu, scale = model._predict(x, mask)
        assert scale is None
        expected[mask] = model.energy(x - mu)[mask]
    assert torch.equal(result, expected)


def test_guard_prevents_overlapping_neighbor_influence():
    torch.manual_seed(27)
    model = ContextualTrajectoryModel(d_model=8, layers=2, guard_radius=1, eval_groups=8)
    x = torch.randn(2, 92, 8)
    mask = torch.zeros(2, 92, dtype=torch.bool)
    mask[:, [0, 45, 91]] = True
    changed = x.clone()
    changed[:, :2] += 20
    changed[:, 44:47] -= 20
    changed[:, 90:] += 20
    original, _ = model._predict(x, mask)
    altered, _ = model._predict(changed, mask)
    assert torch.equal(original[mask], altered[mask])


def test_guarded_eval_covers_all_92_targets_once_and_is_deterministic():
    model = ContextualTrajectoryModel(d_model=8, layers=1, guard_radius=1, eval_groups=8)
    masks = []
    original = model._predict

    def observed(x, mask):
        masks.append(mask.clone())
        return original(x, mask)

    model._predict = observed
    x = torch.randn(2, 92, 8)
    first = model.forward_eval(x)
    assert torch.equal(torch.stack(masks).sum(0), torch.ones(2, 92, dtype=torch.int64))
    assert torch.equal(first, model.forward_eval(x))


@pytest.mark.parametrize('kwargs', [{'guard_radius': -1}, {'guard_radius': 1, 'eval_groups': 3}])
def test_invalid_guarded_context_configuration_is_rejected(kwargs):
    with pytest.raises(ValueError):
        ContextualTrajectoryModel(d_model=8, **kwargs)


def test_u2_only_score_matches_contextual_energy():
    model = NREMModel(tiny_cfg(True)).eval()
    x = torch.randn(2, 2, 256)
    expected = model(x, training=False).u2_window.mean(1)
    score, _ = model.score(x, score_mode='u2_mean')
    assert torch.equal(score, expected)
