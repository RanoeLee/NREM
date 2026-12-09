"""Fixed-budget native training and TRAIN-reference staircase readouts.

The production runner fixes the budget at 80 epochs. This helper also accepts
short positive budgets so the exact optimizer/EMA/RNG trajectory can be gated
against the existing online trainer before submission.
"""
from __future__ import annotations

import copy
import hashlib
import random

import numpy as np
import torch
from torch.utils.data import DataLoader

from nrem.data.dataset import pad_collate_fn
from nrem.engine.budget_online import _cpu_copy
from nrem.engine.continuous_calibration import continuous_scores, fit_median_mad
from nrem.engine.feature_probe import _OrderSampler, state_digest
from nrem.engine.train_loop import train_epochs
from nrem.methods.nrem import NREMMethod
from nrem.utils.misc import set_seed


def train_fixed(dataset, cfg, initialization_seed, device):
    """Train an independent native model; return final EMA, history, snapshot.

    Dataset labels are never used by NREMMethod's loss. Callers supply the
    label-blind training dataset and control progress/logging in ``cfg``.
    The returned CPU snapshot preserves both the live optimizer endpoint and
    the EMA evaluation endpoint, without replacing the former during training.
    """
    tcfg = cfg['train']
    epochs = tcfg['epochs']
    if (isinstance(epochs, bool) or not isinstance(epochs, (int, np.integer))
            or epochs < 1 or not len(dataset)):
        raise ValueError('A positive integer epoch budget and nonempty TRAIN dataset required')
    if not tcfg.get('use_ema') or not 0 < float(tcfg['ema_decay']) < 1:
        raise ValueError('Fixed final EMA endpoint requires use_ema and decay in (0, 1)')

    training_seed = initialization_seed + 4000003
    set_seed(initialization_seed)
    model = NREMMethod(cfg)
    initial = state_digest(model)
    sampler = _OrderSampler(len(dataset), training_seed)
    loader_generator = torch.Generator().manual_seed(training_seed)
    cuda = torch.device(device).type == 'cuda'
    loader = DataLoader(dataset, batch_size=tcfg['batch_size'], sampler=sampler,
                        num_workers=tcfg.get('num_workers', 0), pin_memory=cuda,
                        collate_fn=pad_collate_fn, generator=loader_generator)
    set_seed(training_seed)
    history, optimizer, ema = train_epochs(model.to(device), loader, cfg, device)
    if (len(history) != epochs or optimizer is None or ema is None
            or not all(np.isfinite(list(row.values())).all() for row in history)):
        raise ValueError('Incomplete or nonfinite fixed-budget training history')

    # Take these copies before loading EMA; the live endpoint is needed for
    # exact equivalence checks and must never be replaced by an EMA copy.
    live_state = _cpu_copy(model.state_dict())
    raw_ema = _cpu_copy(ema)
    evaluation = _cpu_copy(ema)
    rng = dict(python=random.getstate(), numpy=np.random.get_state(),
               torch=torch.get_rng_state().clone(),
               cuda=[state.clone() for state in torch.cuda.get_rng_state_all()] if cuda else [])
    final_rng = hashlib.sha256(rng['torch'].numpy().tobytes())
    if cuda:
        final_rng.update(torch.cuda.get_rng_state(device).cpu().numpy().tobytes())
    audit = dict(initial_state_sha256=initial,
                 order_sha256=sampler.digest.hexdigest(),
                 final_rng_sha256=final_rng.hexdigest(),
                 updates=len(loader) * epochs, final_epoch=epochs - 1,
                 endpoint='final_ema', ema_decay=tcfg['ema_decay'],
                 global_clip=tcfg['grad_clip'])
    model.load_state_dict(ema, strict=True)
    model.eval()
    for parameter in model.parameters():
        parameter.grad = None
    snapshot = dict(version=1, config=copy.deepcopy(cfg),
                    initialization_seed=initialization_seed, training_seed=training_seed,
                    completed_epochs=epochs, epoch=epochs - 1,
                    history=copy.deepcopy(history), audit=audit,
                    live_model_state=live_state, raw_ema_state=raw_ema,
                    evaluation_ema_state=evaluation,
                    evaluation_state_sha256=state_digest(model),
                    optimizer_state=_cpu_copy(optimizer.state_dict()), rng=rng,
                    sampler_rng=sampler.generator.get_state().clone(),
                    loader_rng=loader_generator.get_state().clone())
    return model, history, snapshot


def _matrix(values, name):
    matrix = np.asarray(values, dtype=np.float64)
    if matrix.ndim != 2 or not matrix.size or not np.isfinite(matrix).all():
        raise ValueError(f'{name} must be a nonempty finite 2D matrix')
    return matrix


@torch.no_grad()
def collect_branches(model, loader, device):
    """Collect rec/u1/u2 window energies in loader order, without labels."""
    model.eval()
    pieces = {key: [] for key in ('rec', 'u1', 'u2')}
    for batch in loader:
        out = model({'x': batch['x'].to(device, non_blocking=True)},
                    training=False, tensor_logs=True)
        for key, attribute in [('rec', 'rec_window'), ('u1', 'u1_window'), ('u2', 'u2_window')]:
            values = getattr(out, attribute).detach().to(device='cpu', dtype=torch.float32).numpy()
            _matrix(values, key)
            pieces[key].append(values)
    if not pieces['rec']:
        raise ValueError('A nonempty evaluation loader is required')
    result = {key: np.concatenate(values, axis=0) for key, values in pieces.items()}
    if any(values.shape != result['rec'].shape for values in result.values()):
        raise ValueError('Collected branch window matrices must have matching shapes')
    return result


def score_branches(reference, query, variant):
    """Return product scores and calibrations fitted exclusively on TRAIN.

    Benchmark has reconstruction only; SRE adds u1/T1; CTM adds u2/T2 and
    fixed 0.2*T1 + 0.8*T2. Inactive branches are never calibrated, so a disabled
    branch's all-zero matrix cannot cause a spurious MAD failure.
    """
    active = {'Benchmark': ('rec',), 'SRE': ('rec', 'u1'), 'CTM': ('rec', 'u1', 'u2')}
    if variant not in active:
        raise ValueError(f'Unknown staircase variant: {variant!r}')
    banks = []
    for bank, name in [(reference, 'TRAIN reference'), (query, 'Query')]:
        if not all(key in bank for key in active[variant]):
            raise ValueError(f'{name} is missing an active branch')
        arrays = {key: _matrix(bank[key], f'{name} {key}') for key in active[variant]}
        if any(array.shape != arrays['rec'].shape for array in arrays.values()):
            raise ValueError(f'{name} active branch matrices must have matching shapes')
        banks.append(arrays)
    train, values = banks
    if train['rec'].shape[1] != values['rec'].shape[1]:
        raise ValueError('TRAIN and query window widths must match')
    # Existing readouts average the original float32 energies. Promoting them
    # before reduction changes rounding and can split or merge ranking ties.
    scores = {'raw_' + key: np.asarray(query[key]).mean(axis=1) for key in values}
    calibrations = {key: fit_median_mad(train[key]) for key in active[variant] if key != 'rec'}
    if variant == 'SRE':
        stats = calibrations['u1']
        _, streams = continuous_scores(values['u1'], values['u1'], [stats, stats])
        scores['T1'] = streams[:, 0]
    elif variant == 'CTM':
        rea, streams = continuous_scores(values['u1'], values['u2'],
                                         [calibrations['u1'], calibrations['u2']])
        scores.update(T1=streams[:, 0], T2=streams[:, 1], REA_R1=rea)
    if not all(np.isfinite(score).all() for score in scores.values()):
        raise ValueError('Nonfinite product scores')
    return scores, calibrations
