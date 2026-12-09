"""Frozen residual features and matched, freshly trained CTM probes."""
import copy
import hashlib

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset, Sampler

from nrem.models.ctm import ContextualTrajectoryModel
from nrem.modules.masking import complementary_element_mask
from nrem.modules.windowing import windowize
from nrem.engine.train_loop import train_epochs
from nrem.utils.misc import set_seed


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


class _FeatureDataset(Dataset):
    def __init__(self,x):self.x=torch.from_numpy(_feature_bank(x))
    def __len__(self):return len(self.x)
    def __getitem__(self,index):return {'features':self.x[index]}


class _OrderSampler(Sampler):
    def __init__(self,n,seed):
        self.n=n;self.generator=torch.Generator().manual_seed(seed);self.digest=hashlib.sha256()
    def __len__(self):return self.n
    def __iter__(self):
        order=torch.randperm(self.n,generator=self.generator)
        self.digest.update(order.numpy().tobytes())
        return iter(order.tolist())


class _AuditedCTM(ContextualTrajectoryModel):
    def __init__(self,**kwargs):
        super().__init__(**kwargs)
        self.mask_digest=hashlib.sha256();self.pending_masks=[];self.mask_steps=0
    def flush_masks(self):
        if self.pending_masks:
            self.mask_digest.update(torch.stack(self.pending_masks).cpu().numpy().tobytes())
            self.pending_masks.clear()
    def _predict(self,e,mask):
        if self.training:
            self.pending_masks.append(mask.detach().clone());self.mask_steps+=1
        return super()._predict(e,mask)


class FeatureCTM(nn.Module):
    def __init__(self,cfg):
        super().__init__();n=cfg['nrem']
        self.weight=float(n['loss_weights']['dyn'])
        radius=(n['window_size']+n['stride']-1)//n['stride']-1
        self.ctm=_AuditedCTM(d_model=n['d_model'],hidden=n.get('dynamics_hidden',256),layers=n['dynamics_layers'],dropout=n.get('dropout',0.),nu=n.get('student_t_nu',4.),dyn_mask_ratio=n.get('dyn_mask_ratio',.15),eval_groups=n['eval_dyn_groups'],use_scale_head=False,guard_radius=radius)
    def set_epoch(self,epoch):self.ctm.flush_masks()
    def training_step(self,batch):
        dyn,_=self.ctm.forward_train(batch['features'])
        return self.weight*dyn,{'dyn_loss':dyn.detach()}


def train_probe(features,cfg,initialization_seed,training_seed,device):
    features=_feature_bank(features)
    if features.dtype!=np.float32:raise ValueError('Probe features must be float32')
    t=cfg['train']
    if not t.get('use_ema') or not 0<float(t['ema_decay'])<1:
        raise ValueError('Fixed finalEMA endpoint required')
    set_seed(initialization_seed)
    model=FeatureCTM(cfg)
    initial=state_digest(model)
    sampler=_OrderSampler(len(features),training_seed)
    loader=DataLoader(_FeatureDataset(features),batch_size=t['batch_size'],sampler=sampler,num_workers=0,pin_memory=device=='cuda',generator=torch.Generator().manual_seed(training_seed))
    set_seed(training_seed)
    history,_,ema=train_epochs(model.to(device),loader,cfg,device)
    model.ctm.flush_masks()
    if not all(np.isfinite(list(row.values())).all() for row in history):
        raise ValueError('Nonfinite CTM history')
    rng=hashlib.sha256(torch.get_rng_state().numpy().tobytes())
    if device=='cuda':rng.update(torch.cuda.get_rng_state().cpu().numpy().tobytes())
    model.load_state_dict(ema,strict=True);model.eval()
    for p in model.parameters():p.grad=None
    updates=len(loader)*len(history)
    if model.ctm.mask_steps!=updates:raise ValueError('CTM mask/update audit mismatch')
    metadata=dict(initial_state_sha256=initial,order_sha256=sampler.digest.hexdigest(),mask_sha256=model.ctm.mask_digest.hexdigest(),final_rng_sha256=rng.hexdigest(),updates=updates,final_epoch=len(history)-1,endpoint='final_ema',ema_decay=t['ema_decay'])
    return model,history,metadata


@torch.no_grad()
def evaluate_features(model,features,device,batch_size=4):
    model.eval()
    pieces=[]
    for i in range(0,len(features),batch_size):
        x=torch.from_numpy(features[i:i+batch_size]).to(device)
        pieces.append(model.ctm.forward_eval(x).cpu().numpy())
    energies=np.concatenate(pieces)
    if energies.ndim!=2 or not np.isfinite(energies).all():raise ValueError('Nonfinite CTM evaluation')
    return energies
