"""Frozen SRE feature diagnostics and reproducible training order."""
import copy
import hashlib

import numpy as np
import torch
from torch.utils.data import Sampler

from nrem.modules.masking import complementary_element_mask
from nrem.modules.windowing import windowize


def state_digest(module):
    h=hashlib.sha256()
    for key,value in module.state_dict().items():
        a=value.detach().cpu().contiguous().numpy()
        h.update(key.encode());h.update(str((a.shape,a.dtype)).encode());h.update(a.tobytes())
    return h.hexdigest()


def freeze(module):
    module.eval()
    for p in module.parameters():
        p.requires_grad_(False);p.grad=None
    return module


def random_encoder(learned,seed):
    encoder=copy.deepcopy(learned).cpu()
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        def reset(module):
            if hasattr(module,'reset_parameters'):module.reset_parameters()
        encoder.apply(reset)
    return freeze(encoder)


@torch.no_grad()
def paired_features(model,random,x):
    if model.training or random.training or any(p.requires_grad for p in list(model.parameters())+list(random.parameters())):
        raise ValueError('Both source and random encoders must be frozen in eval mode')
    if model.rec_mode!='decoupled' or model.sre is None:
        raise ValueError('Probe requires decoupled residuals and an explicit SRE encoder')
    windows,_=windowize(x,model.window_size,model.stride)
    b,m,c,w=windows.shape
    flat=windows.reshape(b*m,c*w)
    residual=(flat-model.backbone(flat)[0]).reshape(b*m,c,w)
    ma,mb=complementary_element_mask(residual,training=False)
    result=[]
    for encoder in [model.sre.residual_encoder,random]:
        result.append((.5*(encoder(ma*residual)+encoder(mb*residual))).reshape(b,m,model.d_model))
    return tuple(result)


def _feature_bank(x):
    x=np.asarray(x)
    if x.ndim!=3 or not x.size or not np.isfinite(x).all():
        raise ValueError('Finite nonempty product/window/channel feature bank required')
    return x


def fit_feature_scale(train):
    train=_feature_bank(train).astype(np.float64)
    mean=train.mean((0,1));std=train.std((0,1))
    if not np.isfinite(std).all() or np.any(std<1e-6):
        raise ValueError('TRAIN feature channel std below declared 1e-6 minimum')
    return dict(mean=mean.tolist(),std=std.tolist(),train_shape=list(train.shape),scope='TRAIN tokens only; population std')


def scale_features(x,stats):
    x=_feature_bank(x)
    mean,std=np.asarray(stats['mean']),np.asarray(stats['std'])
    if mean.shape!=std.shape or mean.shape!=(x.shape[2],) or not np.isfinite(mean).all() or not np.isfinite(std).all() or np.any(std<1e-6):
        raise ValueError('Invalid TRAIN channel scale')
    result=((x.astype(np.float64)-mean)/std).astype(np.float32)
    if not np.isfinite(result).all():raise ValueError('Nonfinite standardized features')
    return result


class _OrderSampler(Sampler):
    def __init__(self,n,seed):
        self.n=n;self.generator=torch.Generator().manual_seed(seed);self.digest=hashlib.sha256()
    def __len__(self):return self.n
    def __iter__(self):
        order=torch.randperm(self.n,generator=self.generator)
        self.digest.update(order.numpy().tobytes())
        return iter(order.tolist())
