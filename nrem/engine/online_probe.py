"""Paired native online SRE learning control, with no descriptor scaling."""
import copy
import hashlib

import numpy as np
import torch
from torch.utils.data import DataLoader

from nrem.engine.feature_probe import state_digest,_AuditedCTM,_OrderSampler
from nrem.engine.train_loop import train_epochs
from nrem.methods.nrem import NREMMethod
from nrem.utils.misc import set_seed


class OnlineProbe(NREMMethod):
    def __init__(self,cfg,arm):
        if arm not in ['learned','random']:raise ValueError('Unknown online encoder arm')
        super().__init__(cfg)
        self.arm=arm;self.sre_rng_digest=hashlib.sha256();self.sre_pending=[];self.sre_steps=0
        old=self.model.ctm;n=cfg['nrem']
        audit=_AuditedCTM(d_model=old.d_model,layers=n['dynamics_layers'],dropout=n.get('dropout',0.),nu=n.get('student_t_nu',4.),dyn_mask_ratio=old.dyn_mask_ratio,eval_groups=old.eval_groups,use_scale_head=False,guard_radius=old.guard_radius)
        audit.load_state_dict(old.state_dict(),strict=True)
        self.model.intra_run=audit
        if arm=='random':
            for p in self.model.sre.parameters():p.requires_grad_(False)
        self.model.sre.register_forward_pre_hook(self._audit_sre_rng)

    def _audit_sre_rng(self,module,args):
        if self.training:
            residual=args[0]
            self.sre_rng_digest.update(str((tuple(residual.shape),str(residual.dtype),module.mask_ratio)).encode())
            self.sre_pending.append(torch.get_rng_state())
            if residual.is_cuda:self.sre_pending.append(torch.cuda.get_rng_state(residual.device))
            self.sre_steps+=1

    def flush(self):
        self.model.ctm.flush_masks()
        for state in self.sre_pending:self.sre_rng_digest.update(state.cpu().numpy().tobytes())
        self.sre_pending.clear()

    def set_epoch(self,epoch):self.flush()


def train_online(dataset,cfg,initialization_seed,training_seed,arm,device,collate_fn=None):
    if not cfg['train'].get('use_ema'):raise ValueError('Online probe requires final EMA')
    set_seed(initialization_seed)
    model=OnlineProbe(cfg,arm)
    initial=state_digest(model)
    def parts():
        return dict(backbone=state_digest(model.model.backbone),encoder=state_digest(model.model.sre.residual_encoder),predictor=state_digest(model.model.sre.predictor),ctm=state_digest(model.model.ctm))
    before=parts()
    frozen={key:value.detach().clone() for key,value in model.state_dict().items() if arm=='random' and key.startswith('model.intra_sample.')}
    sampler=_OrderSampler(len(dataset),training_seed)
    loader=DataLoader(dataset,batch_size=cfg['train']['batch_size'],sampler=sampler,num_workers=cfg['train'].get('num_workers',0),pin_memory=device=='cuda',collate_fn=collate_fn,generator=torch.Generator().manual_seed(training_seed))
    set_seed(training_seed)
    history,_,ema=train_epochs(model.to(device),loader,cfg,device)
    model.flush()
    if not all(np.isfinite(list(row.values())).all() for row in history):raise ValueError('Nonfinite online history')
    updates=len(loader)*len(history)
    if model.sre_steps!=updates or model.model.ctm.mask_steps!=updates:raise ValueError('Online stochastic audit step mismatch')
    for key,value in frozen.items():
        if not torch.equal(model.state_dict()[key].cpu(),value):raise ValueError('Frozen random SRE changed during training')
        # Repeated EMA arithmetic can round even a constant float32 parameter.
        # Keep a frozen parameter exactly constant in the final checkpoint.
        ema[key]=value.to(device).clone()
    rng=hashlib.sha256(torch.get_rng_state().numpy().tobytes())
    if device=='cuda':rng.update(torch.cuda.get_rng_state().cpu().numpy().tobytes())
    model.load_state_dict(ema,strict=True);model.eval()
    for p in model.parameters():p.grad=None
    after=parts()
    if arm=='random' and any(before[k]!=after[k] for k in ['encoder','predictor']):raise ValueError('Frozen SRE finalEMA changed')
    metadata=dict(initial_state_sha256=initial,initial_parts=before,final_parts=after,**{k+'_changed':before[k]!=after[k] for k in before},order_sha256=sampler.digest.hexdigest(),ctm_mask_sha256=model.model.ctm.mask_digest.hexdigest(),sre_rng_sha256=model.sre_rng_digest.hexdigest(),sre_rng_scope='Every pre-SRE CPU/CUDA RNG state and residual shape/ratio; deterministic mask-generation replay, not full-mask storage',final_rng_sha256=rng.hexdigest(),updates=updates,final_epoch=len(history)-1,endpoint='final_ema',ema_decay=cfg['train']['ema_decay'],global_clip=cfg['train']['grad_clip'],frozen_parameter_ema='exact constant for random encoder/predictor, avoiding numerical EMA drift')
    return model,history,metadata


@torch.no_grad()
def online_energies(model,loader,device):
    model.eval();pieces=[]
    for batch in loader:
        out=model({'x':batch['x'].to(device,non_blocking=True)},training=False,tensor_logs=True)
        pieces.append(out.u2_window.cpu().numpy())
    result=np.concatenate(pieces)
    if result.ndim!=2 or not np.isfinite(result).all():raise ValueError('Invalid online u2')
    return result
