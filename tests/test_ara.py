"""ARA regression tests using only synthetic signals."""
import copy

import numpy as np
import pytest
import torch

from nrem.config import load_config
from nrem.engine.motor80_training import (
    collect_branches, fit_reference, load_shared_ema, score_branches,
)
from nrem.methods.nrem import NREMMethod
from nrem.models.ara import AsymmetricResidualAnchoring
from nrem.modules.masking import complementary_element_mask
from tests.test_feature_probe import tiny_cfg


def model_and_batch():
    torch.set_num_threads(1)
    torch.manual_seed(17)
    return NREMMethod(tiny_cfg()), {"x": torch.randn(4, 2, 48)}


def test_motor80_parameter_budget_and_buffers():
    model = NREMMethod(load_config("configs/release/NREM.yaml"))
    assert sum(p.numel() for p in model.parameters()) == 13_258_944
    assert model.model.m_windows == 92
    assert not list(model.model.ara.parameters()) and not list(model.model.rea.parameters())
    buffers = dict(model.named_buffers())
    assert {k: v.numel() * v.element_size() for k, v in buffers.items()} == {
        "model.ara.mu_ref": 512, "model.rea.stats": 32,
    }


def test_anchor_is_lower_median_and_energy_is_window_local():
    ara = AsymmetricResidualAnchoring(2)
    x = torch.tensor([[[1., 4.], [0., 8.]], [[3., 0.], [2., 1.]]])
    ara.mu_ref.copy_(ara.estimate(x))
    torch.testing.assert_close(ara.mu_ref, torch.tensor([1., 1.]))
    before = ara(x)
    torch.testing.assert_close(before, 2.5 * torch.log1p(((x - 1) ** 2).mean(-1) / 4))
    x[0, 0] = 1e5
    assert torch.equal(ara(x)[:, 1], before[:, 1])
    with pytest.raises(ValueError):
        ara.estimate(x.fill_(float("nan")))


def test_complements_are_independent_at_fit_and_synchronized_at_query():
    x = torch.zeros(6, 3, 128)
    a, b = complementary_element_mask(x, .3, True, generator=torch.Generator().manual_seed(2))
    assert torch.equal(a, (torch.rand(x.shape, generator=torch.Generator().manual_seed(2)) > .3).float())
    assert not torch.equal(a[:, 0], a[:, 1])
    assert torch.equal(a + b, torch.ones_like(a))
    a, b = complementary_element_mask(x, .3, False)
    assert a[:, :, ::2].all() and not a[:, :, 1::2].any()
    assert torch.equal(a + b, torch.ones_like(a))


def test_training_optimizes_only_ae_and_sre_with_detached_residuals():
    model, batch = model_and_batch()
    out = model(batch)
    logs = out.logs
    assert out.loss.item() == pytest.approx(
        logs["rec"] + .1 * logs["u1"] + .05 * logs["var"] + logs["cov"])
    assert not torch.count_nonzero(out.u2_window)
    out.u1_window.sum().backward()
    assert all(p.grad is None for p in model.model.backbone.parameters())
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.model.sre.parameters())


def test_exact_mask_replay_anchor_calibration_and_frozen_scoring():
    model, train = model_and_batch()
    model.eval()
    inner = model.model
    with pytest.raises(ValueError, match="fit_reference"):
        model(train)
    original = copy.deepcopy(model.state_dict())
    rng = torch.get_rng_state()
    fit_reference(model, [train], "cpu", 4821)
    assert torch.equal(rng, torch.get_rng_state())
    assert all(torch.equal(p, original[k]) and not p.requires_grad for k, p in model.named_parameters())
    with torch.inference_mode():
        flat = train["x"].unfold(-1, 16, 8).transpose(1, 2).reshape(-1, 32)
        r = (flat - inner.backbone(flat)[0]).reshape(-1, 2, 16)
        torch.manual_seed(4821)
        mask = (torch.rand_like(r) > .30).float()
        enc = inner.sre.residual_encoder
        mu = ((enc(mask * r) + enc((1 - mask) * r)) / 2).median(dim=0).values
        torch.testing.assert_close(inner.ara.mu_ref, mu, rtol=0, atol=0)
        u1, _, _, e = inner.sre(r, training=False)
        u2 = 2.5 * torch.log1p(((e - mu) ** 2).mean(-1) / 4)
        for row, values in zip(inner.rea.stats, [u1, u2]):
            v = values.double().numpy()
            m = np.median(v)
            s = max(1e-6, 1.482602218505602 * np.median(np.abs(v - m)))
            np.testing.assert_array_equal(row.numpy(), [m, s])

    query = {"x": torch.randn_like(train["x"]) + 2}
    before = copy.deepcopy(model.state_dict())
    out = model(query)
    scored, _ = model.score_batch(query)
    assert out.loss is None and torch.equal(scored, out.sample_score)
    branches = collect_branches(model, [query], "cpu")
    scores = score_branches(model, branches)
    np.testing.assert_array_equal(scored.numpy(), scores["REA"])
    np.testing.assert_array_equal(scores["raw_u12"], (branches["u1"] + branches["u2"]).mean(1))
    assert scores["raw_u12"].dtype == np.float32 and scores["REA"].dtype == np.float64
    assert all(torch.equal(v, before[k]) for k, v in model.state_dict().items())
    with pytest.raises(ValueError, match="already fitted"):
        fit_reference(model, [query], "cpu", 4821)


def test_only_explicit_shared_import_can_discard_previous_head():
    model, batch = model_and_batch()
    model.eval()
    fit_reference(model, [batch], "cpu", 1177)
    state = dict(model.named_parameters())
    state["model.intra_run.legacy"] = torch.ones(3)
    with pytest.raises(RuntimeError):
        model.load_state_dict(state, strict=True)
    with pytest.raises(ValueError):
        load_shared_ema(model, dict(state, unexpected=torch.ones(3)))
    load_shared_ema(model, state)
    with pytest.raises(ValueError, match="fit_reference"):
        model.score_batch(batch)
    fit_reference(model, [batch], "cpu", 1177)
    assert torch.isfinite(model.score_batch(batch)[0]).all()


@pytest.mark.parametrize("option", [{"use_view": False}, {"use_dynamics": True},
                                    {"loss_weights": {"dyn": 0.1}}])
def test_invalid_or_stale_configs_are_rejected(option):
    cfg = tiny_cfg()
    cfg["nrem"].update(option)
    with pytest.raises(ValueError):
        NREMMethod(cfg)


@pytest.mark.parametrize("bad", [np.zeros(3), np.zeros((2, 4)), np.empty((0, 5)),
                                 np.full((2, 5), np.nan), np.full((2, 5), np.inf)])
def test_malformed_query_cannot_change_fitted_reference(bad):
    model, batch = model_and_batch()
    fit_reference(model.eval(), [batch], "cpu", 1177)
    stats = model.model.rea.stats.clone()
    with pytest.raises(ValueError):
        score_branches(model, {"rec": np.ones((2, 5)), "u1": bad, "u2": np.ones((2, 5))})
    assert torch.equal(stats, model.model.rea.stats)
