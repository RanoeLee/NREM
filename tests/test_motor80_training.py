"""Fixed-budget endpoint, stochastic replay, and TRAIN-only branch scoring."""
import copy
import hashlib
import random
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader, Dataset

from nrem.data.dataset import pad_collate_fn
from nrem.engine.feature_probe import _OrderSampler, state_digest
from nrem.utils.misc import set_seed


class Products(Dataset):
    def __len__(self):
        return 8

    def __getitem__(self, index):
        return {'x': torch.full((1, 4), index / 8), 'label': -1, 'path': str(index)}


class StochasticToy(torch.nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.rand(4))
        self.order = []

    def set_epoch(self, epoch):
        self.epoch = epoch

    def training_step(self, batch):
        assert torch.all(batch['label'] == -1)
        self.order.extend(batch['path'])
        noise = torch.rand_like(batch['x']) + random.random() + np.random.rand()
        loss = (self.weight - batch['x'] - noise).square().mean()
        return loss, {'rec': loss.detach()}

    def forward(self, batch, training=True, *, tensor_logs=False):
        assert not training and tensor_logs and not torch.is_grad_enabled()
        assert not self.training
        rec = batch['x'][:, 0] + self.weight
        return SimpleNamespace(rec_window=rec, u1_window=rec * 2, u2_window=rec * 3)


def config():
    return {'train': {'epochs': 2, 'batch_size': 4, 'num_workers': 0,
                      'lr': .003, 'weight_decay': .01, 'grad_clip': 5.,
                      'use_ema': True, 'ema_decay': .9, 'log_interval': 0,
                      'progress': False}}


def assert_tree_equal(actual, expected):
    if torch.is_tensor(expected):
        assert torch.equal(actual, expected)
    elif isinstance(expected, np.ndarray):
        np.testing.assert_array_equal(actual, expected)
    elif isinstance(expected, dict):
        assert actual.keys() == expected.keys()
        for key in expected:
            assert_tree_equal(actual[key], expected[key])
    elif isinstance(expected, (list, tuple)):
        assert len(actual) == len(expected)
        for left, right in zip(actual, expected):
            assert_tree_equal(left, right)
    else:
        assert actual == expected


def test_fixed_training_matches_manual_stochastic_loop_and_snapshots_final_ema(monkeypatch):
    from nrem.engine import motor80_training as core
    monkeypatch.setattr(core, 'NREMMethod', StochasticToy)
    cfg = config()
    set_seed(1177)
    reference = StochasticToy(cfg)
    initial = state_digest(reference)
    seed = 1177 + 4000003
    sampler = _OrderSampler(8, seed)
    generator = torch.Generator().manual_seed(seed)
    loader = DataLoader(Products(), batch_size=4, sampler=sampler,
                        collate_fn=pad_collate_fn, generator=generator)
    set_seed(seed)
    opt = torch.optim.AdamW(reference.parameters(), lr=.003, weight_decay=.01)
    ema = reference.weight.detach().clone()
    losses = []
    for epoch in range(2):
        reference.set_epoch(epoch)
        epoch_losses = []
        for batch in loader:
            loss, _ = reference.training_step(batch)
            epoch_losses.append(float(loss.detach()))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(reference.parameters(), 5.)
            opt.step()
            ema.mul_(.9).add_(reference.weight.detach(), alpha=.1)
        losses.append(sum(epoch_losses) / len(epoch_losses))
    rng = {'python': random.getstate(), 'numpy': np.random.get_state(),
           'torch': torch.get_rng_state(), 'cuda': []}
    trained, history, snapshot = core.train_fixed(Products(), cfg, 1177, 'cpu')
    assert trained.order == reference.order
    assert [row['loss'] for row in history] == losses
    assert len(history) == 2 and snapshot['history'] == history
    assert snapshot['completed_epochs'] == 2 and snapshot['epoch'] == 1
    assert snapshot['initialization_seed'] == 1177 and snapshot['training_seed'] == seed
    assert_tree_equal(snapshot['live_model_state'], reference.state_dict())
    assert_tree_equal(snapshot['raw_ema_state'], {'weight': ema})
    assert_tree_equal(snapshot['evaluation_ema_state'], trained.state_dict())
    assert_tree_equal(snapshot['optimizer_state'], opt.state_dict())
    assert_tree_equal(snapshot['rng'], rng)
    assert torch.equal(snapshot['sampler_rng'], sampler.generator.get_state())
    assert torch.equal(snapshot['loader_rng'], generator.get_state())
    assert snapshot['evaluation_state_sha256'] == state_digest(trained)
    assert torch.equal(trained.weight, ema) and not trained.training
    assert all(p.grad is None for p in trained.parameters())
    assert snapshot['audit']['initial_state_sha256'] == initial
    assert snapshot['audit']['order_sha256'] == sampler.digest.hexdigest()
    assert snapshot['audit']['final_rng_sha256'] == hashlib.sha256(rng['torch'].numpy().tobytes()).hexdigest()
    assert snapshot['audit']['updates'] == 4 and snapshot['audit']['final_epoch'] == 1
    assert snapshot['audit']['endpoint'] == 'final_ema'
    assert cfg == config()
    snapshot['raw_ema_state']['weight'].zero_()
    assert torch.equal(trained.weight, ema)
    assert torch.equal(snapshot['evaluation_ema_state']['weight'], ema)


def test_order_is_independent_of_model_random_draws(monkeypatch):
    from nrem.engine import motor80_training as core
    monkeypatch.setattr(core, 'NREMMethod', StochasticToy)
    a, _, left = core.train_fixed(Products(), config(), 1177, 'cpu')

    class ExtraDraws(StochasticToy):
        def training_step(self, batch):
            torch.rand(37)
            return super().training_step(batch)

    monkeypatch.setattr(core, 'NREMMethod', ExtraDraws)
    b, _, right = core.train_fixed(Products(), config(), 1177, 'cpu')
    assert a.order == b.order
    assert left['audit']['order_sha256'] == right['audit']['order_sha256']
    assert not torch.equal(left['rng']['torch'], right['rng']['torch'])


@pytest.mark.parametrize('override', [{'epochs': 0}, {'epochs': 1.5},
                                     {'use_ema': False}, {'ema_decay': 1.}])
def test_rejects_invalid_fixed_endpoint(override):
    from nrem.engine.motor80_training import train_fixed
    cfg = config()
    cfg['train'].update(override)
    with pytest.raises(ValueError):
        train_fixed(Products(), cfg, 1177, 'cpu')


def test_collects_float32_branches_in_loader_order_without_training():
    from nrem.engine.motor80_training import collect_branches
    model = StochasticToy(config()).double()
    loader = DataLoader(Products(), batch_size=3, collate_fn=pad_collate_fn)
    before = state_digest(model)
    branches = collect_branches(model, loader, 'cpu')
    assert set(branches) == {'rec', 'u1', 'u2'}
    expected = np.arange(8)[:, None] / 8 + model.weight.detach().numpy()[None, :]
    for key, factor in [('rec', 1), ('u1', 2), ('u2', 3)]:
        assert branches[key].dtype == np.float32 and branches[key].shape == (8, 4)
        np.testing.assert_allclose(branches[key], expected * factor, rtol=1e-6)
    assert state_digest(model) == before
    with pytest.raises(ValueError):
        collect_branches(model, [], 'cpu')
