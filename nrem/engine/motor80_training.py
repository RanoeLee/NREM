"""Fixed-budget EMA training, offline TRAIN fitting and frozen product scoring."""
from __future__ import annotations

import copy
import hashlib
import random

import numpy as np
import torch
from torch.utils.data import DataLoader

from nrem.data.dataset import pad_collate_fn
from nrem.engine.continuous_calibration import continuous_scores, fit_median_mad
from nrem.engine.feature_probe import _OrderSampler, state_digest
from nrem.engine.train_loop import train_epochs
from nrem.methods.nrem import NREMMethod
from nrem.utils.misc import set_seed


def _cpu_copy(value):
    if torch.is_tensor(value):
        return value.detach().cpu().clone()
    if isinstance(value, dict):
        return {k: _cpu_copy(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_cpu_copy(v) for v in value]
    if isinstance(value, tuple):
        return tuple(_cpu_copy(v) for v in value)
    return copy.deepcopy(value)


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
    snapshot = dict(version=2, config=copy.deepcopy(cfg),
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


def load_shared_ema(model, state):
    """Explicitly import only compatible AE and SRE tensors from a legacy EMA.

    The caller must supply its original normalization and ordered TRAIN cohort
    to fit_reference. Never reuse a previous second stream or calibration.
    """
    if not model.model.use_ara:
        raise ValueError("Shared EMA import requires an ARA model")
    shared = {k: v for k, v in state.items() if not k.startswith("model.intra_run.")}
    expected = dict(model.named_parameters())
    if shared.keys() != expected.keys():
        raise ValueError("Expected exactly the shared backbone and SRE parameters")
    for key, value in shared.items():
        if (value.shape != expected[key].shape or value.dtype != expected[key].dtype
                or not torch.isfinite(value).all()):
            raise ValueError(f"Invalid shared EMA tensor {key}")
    # Reset both buffers even when called on an already calibrated instance.
    empty = {k: torch.zeros_like(v) for k, v in model.named_buffers()}
    model.load_state_dict({**shared, **empty}, strict=True)
    model.eval().requires_grad_(False)


@torch.inference_mode()
def fit_reference(model, train_loader, device, seed):
    """Fit ARA and REA once, on the final EMA and its own unlabeled TRAIN.

    Random and deterministic descriptors share the residuals. The random
    generator is local so that DataLoader iteration cannot shift the mask RNG.
    """
    inner = model.model
    if any(module.training for module in model.modules()) or not inner.use_ara:
        raise ValueError("Expected a final EMA model in eval mode with ARA enabled")
    if torch.count_nonzero(inner.rea.stats):
        raise ValueError("TRAIN reference is already fitted")
    rng = torch.Generator(device=device).manual_seed(int(seed))
    first, alternating, random_views = [], [], []
    for batch in train_loader:
        x = batch["x"].to(device, non_blocking=True)
        u1, e, er = inner.reference_views(x, rng)
        if u1.shape[1] != inner.m_windows:
            raise ValueError("Unexpected number of TRAIN windows")
        first.append(u1)
        alternating.append(e)
        random_views.append(er)
    if not first:
        raise ValueError("A nonempty TRAIN loader is required")
    mu = inner.ara.estimate(torch.cat(random_views))
    u1 = torch.cat(first).cpu().numpy()
    u2 = inner.ara.energy(torch.cat(alternating) - mu).cpu().numpy()
    cal = {"u1": fit_median_mad(u1), "u2": fit_median_mad(u2)}
    # Commit both states only after validating all TRAIN energies.
    stats = inner.rea.stats.new_tensor([[v["center"], v["scale"]] for v in cal.values()])
    inner.ara.mu_ref.copy_(mu)
    inner.rea.stats.copy_(stats)
    model.requires_grad_(False)
    inner.validate_reference()
    return cal


def _matrix(values, name):
    matrix = np.asarray(values, dtype=np.float64)
    if matrix.ndim != 2 or not matrix.size or not np.isfinite(matrix).all():
        raise ValueError(f'{name} must be a nonempty finite 2D matrix')
    return matrix


@torch.inference_mode()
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


def score_branches(model, query):
    """Apply frozen references and return the raw and calibrated ablations."""
    inner = model.model
    active = {"Benchmark": ("rec",), "SRE": ("rec", "u1"),
              "NREM": ("rec", "u1", "u2")}[inner.variant]
    if not all(key in query for key in active):
        raise ValueError("Query is missing an active branch")
    arrays = {key: np.asarray(query[key]) for key in active}
    for key, values in arrays.items():
        _matrix(values, key)
        if values.shape != arrays["rec"].shape or values.shape[1] != inner.m_windows:
            raise ValueError("Incompatible query window matrices")
    # Compute raw means in the original precision, including the sum before reduction.
    scores = {"raw_" + k: v.mean(axis=1) for k, v in arrays.items()}
    if inner.use_ara:
        inner.validate_reference()
        u1, u2 = arrays["u1"], arrays["u2"]
        rea, streams = continuous_scores(u1, u2, inner.rea.calibrations())
        scores.update(raw_u12=(u1 + u2).mean(axis=1), T1=streams[:, 0], T2=streams[:, 1], REA=rea)
    if not all(np.isfinite(score).all() for score in scores.values()):
        raise ValueError("Nonfinite product scores")
    return scores
