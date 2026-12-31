import copy
import numpy as np
import pytest
import torch

from nrem.models.nrem import NREMModel


def tiny_cfg():
    return dict(
        data=dict(channels=2, max_len=48),
        nrem=dict(window_size=16, stride=8, backbone='mlp', latent_dim=4, hidden_dim=16,
                  d_model=8, residual_enc_hidden=[4, 8], conv_kernel=3, use_ara=True, dropout=0.),
        train=dict(epochs=2, batch_size=2, lr=.0005, weight_decay=.00001, grad_clip=5.,
                   use_ema=True, ema_decay=.995, log_interval=0, progress=False))


def test_frozen_pair_is_exact_consensus_and_keeps_source_unchanged():
    from nrem.engine.feature_probe import freeze,random_encoder,paired_features,state_digest
    torch.set_num_threads(1)
    cfg = tiny_cfg()
    cfg["nrem"]["use_ara"] = False
    m = freeze(NREMModel(cfg))
    r=random_encoder(m.sre.residual_encoder,10)
    before=state_digest(m)
    x=torch.randn(2,2,48)
    captured=[]
    hook=m.sre.register_forward_hook(lambda module,args,out:captured.append(out[3].detach()))
    with torch.no_grad():m(x,training=False)
    hook.remove()
    learned,random=paired_features(m,r,x)
    torch.testing.assert_close(learned.reshape(-1,8),captured[0],rtol=0,atol=0)
    assert learned.shape==random.shape==(2,5,8)
    assert not torch.equal(learned,random)
    assert not learned.requires_grad and not random.requires_grad
    assert state_digest(m)==before
    assert all(not p.requires_grad and p.grad is None for p in m.parameters())


def test_random_encoder_is_seeded_and_resets_learned_affine_layers():
    from nrem.engine.feature_probe import freeze,random_encoder,state_digest
    e=freeze(NREMModel(tiny_cfg())).sre.residual_encoder
    with torch.no_grad():
        for p in e.parameters():p.fill_(3.)
    a=random_encoder(e,10);b=random_encoder(e,10);c=random_encoder(e,11)
    assert state_digest(a)==state_digest(b)!=state_digest(c)
    assert state_digest(a)!=state_digest(e)
    assert torch.equal(a.norm.weight,torch.ones_like(a.norm.weight))
    assert all(not p.requires_grad for p in a.parameters())


def test_channel_scaler_uses_only_train_tokens_and_handles_dev_shift():
    from nrem.engine.feature_probe import fit_feature_scale,scale_features
    train=np.arange(48,dtype=np.float32).reshape(3,4,4)
    stats=fit_feature_scale(train)
    np.testing.assert_allclose(stats['mean'],train.astype('float64').mean((0,1)))
    np.testing.assert_allclose(stats['std'],train.astype('float64').std((0,1)))
    standardized=scale_features(train,stats)
    np.testing.assert_allclose(standardized.mean((0,1)),0,atol=1e-7)
    np.testing.assert_allclose(standardized.std((0,1)),1,atol=1e-7)
    assert scale_features(train+100,stats).mean()>1


@pytest.mark.parametrize('x',[np.zeros((2,3,4)),np.full((2,3,4),np.nan),np.ones((2,3))])
def test_rejects_degenerate_feature_bank(x):
    from nrem.engine.feature_probe import fit_feature_scale
    with pytest.raises(ValueError):fit_feature_scale(x)
