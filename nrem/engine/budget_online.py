"""Continuous native online training with predeclared, RNG-neutral budget snapshots."""
import copy
import hashlib
from pathlib import Path
import random

import numpy as np
import torch
from torch.utils.data import DataLoader

from nrem.engine.feature_probe import state_digest,_OrderSampler
from nrem.engine.online_probe import OnlineProbe
from nrem.engine.train_loop import _EpochMetrics,_clone_state,_update_ema
from nrem.utils.misc import set_seed


def _cpu_copy(value):
    if torch.is_tensor(value):return value.detach().cpu().clone()
    if isinstance(value,dict):return {k:_cpu_copy(v) for k,v in value.items()}
    if isinstance(value,list):return [_cpu_copy(v) for v in value]
    if isinstance(value,tuple):return tuple(_cpu_copy(v) for v in value)
    return copy.deepcopy(value)


def train_budget_online(dataset,cfg,initialization_seed,training_seed,arm,device,output,milestones,collate_fn=None):
    t=cfg['train'];epochs=t['epochs'];milestones=list(milestones)
    if (not milestones or milestones!=sorted(set(milestones)) or milestones[0]<1 or milestones[-1]!=epochs or not t.get('use_ema')):
        raise ValueError('Increasing unique positive milestones ending at the fixed EMA budget required')
    output=Path(output);output.mkdir(parents=True,exist_ok=False)
    set_seed(initialization_seed);model=OnlineProbe(cfg,arm);initial=state_digest(model)
    def parts():
        return dict(backbone=state_digest(model.model.backbone),encoder=state_digest(model.model.sre.residual_encoder),predictor=state_digest(model.model.sre.predictor),ctm=state_digest(model.model.ctm))
    before=parts()
    frozen={k:v.detach().cpu().clone() for k,v in model.state_dict().items() if arm=='random' and k.startswith('model.intra_sample.')}
    sampler=_OrderSampler(len(dataset),training_seed);loader_generator=torch.Generator().manual_seed(training_seed)
    loader=DataLoader(dataset,batch_size=t['batch_size'],sampler=sampler,num_workers=t.get('num_workers',0),pin_memory=device=='cuda',collate_fn=collate_fn,generator=loader_generator)
    set_seed(training_seed);model.to(device)
    optimizer=torch.optim.AdamW(model.parameters(),lr=t['lr'],weight_decay=t['weight_decay'])
    ema=_clone_state(model);history=[];records={}
    for epoch in range(epochs):
        model.set_epoch(epoch);model.train();meters=_EpochMetrics(device)
        for batch in loader:
            batch={k:(v.to(device,non_blocking=True) if torch.is_tensor(v) else v) for k,v in batch.items()}
            loss,logs=model.training_step(batch)
            optimizer.zero_grad(set_to_none=True);loss.backward()
            if t['grad_clip']>0:torch.nn.utils.clip_grad_norm_(model.parameters(),t['grad_clip'])
            optimizer.step();_update_ema(ema,model,t['ema_decay'])
            meters.update({'loss':loss});meters.update(logs)
        row={'epoch':epoch};row.update(meters.means());row['ema_decay']=t['ema_decay']
        if not np.isfinite(list(row.values())).all():raise ValueError('Nonfinite budget history')
        history.append(row);print(row,flush=True)
        if epoch+1 not in milestones:continue
        model.flush()
        updates=len(loader)*(epoch+1)
        if model.sre_steps!=updates or model.model.ctm.mask_steps!=updates:raise ValueError('Budget update audit mismatch')
        for k,v in frozen.items():
            if not torch.equal(model.state_dict()[k].cpu(),v):raise ValueError('Frozen random SRE changed in live training')
        evaluation=_cpu_copy(ema)
        for k,v in frozen.items():evaluation[k]=v.clone()
        # Hash an evaluation clone without replacing the live model or raw EMA.
        live_state={k:v.detach() for k,v in model.state_dict().items()}
        def digest(state):
            h=hashlib.sha256()
            for k,v in state.items():
                a=v.detach().cpu().contiguous().numpy();h.update(k.encode());h.update(str((a.shape,a.dtype)).encode());h.update(a.tobytes())
            return h.hexdigest()
        # Match OnlineProbe final_parts semantics using the evaluation EMA.
        prefixes=dict(backbone='model.backbone.',encoder='model.intra_sample.residual_encoder.',predictor='model.intra_sample.predictor.',ctm='model.intra_run.')
        after={name:digest({k[len(prefix):]:v for k,v in evaluation.items() if k.startswith(prefix)}) for name,prefix in prefixes.items()}
        rng=hashlib.sha256(torch.get_rng_state().numpy().tobytes())
        if device=='cuda':rng.update(torch.cuda.get_rng_state().cpu().numpy().tobytes())
        audit=dict(initial_state_sha256=initial,initial_parts=before,final_parts=after,**{k+'_changed':before[k]!=after[k] for k in before},order_sha256=sampler.digest.hexdigest(),ctm_mask_sha256=model.model.ctm.mask_digest.hexdigest(),sre_rng_sha256=model.sre_rng_digest.hexdigest(),final_rng_sha256=rng.hexdigest(),updates=updates,final_epoch=epoch,endpoint='final_ema',ema_decay=t['ema_decay'],global_clip=t['grad_clip'])
        payload=dict(version=1,config=copy.deepcopy(cfg),arm=arm,initialization_seed=initialization_seed,training_seed=training_seed,completed_epochs=epoch+1,epoch=epoch,history=copy.deepcopy(history),audit=audit,live_model_state=_cpu_copy(live_state),raw_ema_state=_cpu_copy(ema),evaluation_ema_state=evaluation,evaluation_state_sha256=digest(evaluation),optimizer_state=_cpu_copy(optimizer.state_dict()),rng=dict(python=random.getstate(),numpy=np.random.get_state(),torch=torch.get_rng_state().clone(),cuda=[x.clone() for x in torch.cuda.get_rng_state_all()] if device=='cuda' else []),sampler_rng=sampler.generator.get_state().clone(),loader_rng=loader_generator.get_state().clone())
        target=output/f'epoch_{epoch+1:03d}.pt';tmp=target.with_suffix('.tmp')
        torch.save(payload,tmp);tmp.replace(target)
        records[epoch+1]=dict(path=str(target),audit=audit,evaluation_state_sha256=payload['evaluation_state_sha256'])
        del payload,evaluation
    model.load_state_dict(torch.load(output/f'epoch_{epochs:03d}.pt',map_location='cpu',weights_only=False)['evaluation_ema_state'],strict=True);model.eval()
    for p in model.parameters():p.grad=None
    return model,history,records
