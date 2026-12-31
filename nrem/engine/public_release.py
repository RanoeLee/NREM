"""Training-only fitting and frozen final-EMA evaluation for public datasets."""
import hashlib
import json
import pickle
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from nrem.config import load_config
from nrem.data.dataset import FolderTimeSeriesDataset, estimate_norm_stats, pad_collate_fn
from nrem.data.public_package import load_public_split
from nrem.engine.continuous_calibration import diagnostic_metrics
from nrem.engine.motor80_training import (
    collect_branches, fit_reference, load_shared_ema, score_branches, train_fixed,
)
from nrem.methods.nrem import NREMMethod
from nrem.utils.misc import configure_threads


REFERENCE_BATCH_SIZE = 32


def _training_root(path):
    """Reject evaluation packages before any waveform loading or normalization."""
    root = Path(path).expanduser().resolve()
    if not root.is_dir():
        raise FileNotFoundError(root)
    excluded = {'val', 'validation', 'test', 'dev600', 'test400', 'labels', 'manifests'}
    if any(part.lower() in excluded for part in root.parts):
        raise ValueError('A separate training-only dataset is required')
    for child in root.rglob('*'):
        if child.is_symlink() or (child.is_dir() and child.name.lower() in excluded):
            raise ValueError('A separate training-only dataset without links is required')
    return root


def _check_normalizer(stats, cfg):
    if cfg['data'].get('normalize') == 'robust_mad':
        for key in ('median', 'robust_scale'):
            if (key not in stats or stats[key].size != cfg['data']['channels']
                    or not np.isfinite(stats[key]).all()):
                raise ValueError(f'Invalid TRAIN normalizer field {key}')
        if (stats['robust_scale'] <= 0).any():
            raise ValueError('TRAIN scales must be positive')


def _dataset(root, cfg, stats=None, files=None):
    data = cfg.get('data', {})
    return FolderTimeSeriesDataset(
        root, exts=data.get('exts', ['.npy']), recursive=data.get('recursive', True),
        transpose_if_tall=data.get('transpose_if_tall', True), max_len=data.get('max_len'),
        strict_checks=data.get('strict_checks', True),
        expected_channels=data.get('channels'), npy_mmap_mode=data.get('npy_mmap_mode'),
        normalize=data.get('normalize', 'none'), norm_stats=stats,
        files=files, infer_labels=False)


def _checked_batch_size(value):
    if type(value) is not int or value <= 0:
        raise ValueError('A positive integer reference batch size is required')
    return value


def _loader(dataset, cfg, batch_size=REFERENCE_BATCH_SIZE):
    return DataLoader(dataset, batch_size=_checked_batch_size(batch_size), shuffle=False,
                      num_workers=cfg['train'].get('num_workers', 0), collate_fn=pad_collate_fn)


def train_release(config, train_root, output, seed, device):
    train_root, output = _training_root(train_root), Path(output).resolve()
    if output.exists():
        raise FileExistsError(output)
    cfg = load_config(config)
    configure_threads(cfg, device)
    dataset = _dataset(train_root, cfg)
    data = cfg.get('data', {})
    stats = estimate_norm_stats(
        dataset, max_samples=data.get('norm_max_samples'),
        robust_max_points_per_channel=data.get('robust_norm_max_points_per_channel', 500000),
        robust_seed=data.get('robust_norm_seed', 2025))
    _check_normalizer(stats, cfg)
    dataset.norm_stats = stats
    output.mkdir(parents=True, exist_ok=False)
    model, history, snapshot = train_fixed(dataset, cfg, seed, device)
    torch.save(snapshot, output / 'training_snapshot.pt')
    (output / 'history.json').write_text(json.dumps(history, indent=2) + '\n')
    _deploy(model, dataset, cfg, output, seed, device, snapshot['audit'])
    return snapshot['audit']


def _deploy(model, dataset, cfg, output, seed, device, audit, batch_size=REFERENCE_BATCH_SIZE):
    calibrations = {}
    if model.model.use_ara:
        calibrations = fit_reference(model, _loader(dataset, cfg, batch_size), device, seed)
    normalizer = {key: torch.as_tensor(value) for key, value in dataset.norm_stats.items()}
    (output / 'calibration.json').write_text(json.dumps(calibrations, indent=2) + '\n')
    torch.save(dict(version=2, config=cfg, state_dict=model.state_dict(),
                    seed=seed, reference_batch_size=batch_size, normalizer=normalizer,
                    variant=model.model.variant, audit=audit), output / 'checkpoint.pt')


def refit_release(config, ema, normalizer, train_root, train_order, output, seed, device,
                  reference_batch_size=REFERENCE_BATCH_SIZE):
    """Rebuild both references using the original mask seed and draw grouping."""
    _checked_batch_size(reference_batch_size)
    train_root, output = _training_root(train_root), Path(output).resolve()
    if output.exists():
        raise FileExistsError(output)
    cfg = load_config(config)
    if cfg['data'].get('normalize') != 'robust_mad' or not cfg['nrem'].get('use_ara'):
        raise ValueError('Expected the NREM ARA configuration with robust_mad normalization')
    configure_threads(cfg, device)
    order = json.loads(Path(train_order).read_text(encoding='utf-8'))
    if not isinstance(order, list) or not order or not all(isinstance(p, str) for p in order):
        raise ValueError('Expected an ordered list of relative training paths')
    if any(Path(p).is_absolute() or '..' in Path(p).parts for p in order):
        raise ValueError('Only relative paths within the training folder are allowed')
    with np.load(normalizer, allow_pickle=False) as bank:
        stats = {k: np.asarray(bank[k], dtype=np.float32) for k in ('median', 'robust_scale')}
    _check_normalizer(stats, cfg)
    dataset = _dataset(train_root, cfg, stats, [train_root / p for p in order])
    state = torch.load(ema, map_location='cpu', weights_only=True)
    model = NREMMethod(cfg)
    load_shared_ema(model, state.get('model_state_dict', state))
    model.to(device)
    audit = dict(endpoint='final_ema', source='shared_ema', updates=0, products=len(dataset),
                 order_sha256=hashlib.sha256(json.dumps(order).encode()).hexdigest())
    output.mkdir(parents=True, exist_ok=False)
    _deploy(model, dataset, cfg, output, seed, device, audit, reference_batch_size)
    return audit


def evaluate_release(run, data_root, split, output, device):
    run, output = Path(run).resolve(), Path(output).resolve()
    if output.exists():
        raise FileExistsError(output)
    try:
        checkpoint = torch.load(run / 'checkpoint.pt', map_location='cpu', weights_only=True)
    except pickle.UnpicklingError as exc:
        raise ValueError('Expected a tensor-safe v2 checkpoint with frozen references') from exc
    if checkpoint.get('version') != 2:
        raise ValueError('Expected a v2 checkpoint with frozen references')
    cfg, variant = checkpoint['config'], checkpoint['variant']
    configure_threads(cfg, device)
    model = NREMMethod(cfg)
    if variant != model.model.variant or checkpoint['audit']['endpoint'] != 'final_ema':
        raise ValueError('Inconsistent checkpoint variant or evaluation endpoint')
    state = checkpoint['state_dict']
    for key, value in model.state_dict().items():
        if key not in state or state[key].dtype != value.dtype or not torch.isfinite(state[key]).all():
            raise ValueError(f'Invalid checkpoint tensor {key}')
    model.load_state_dict(state, strict=True)
    model.eval().requires_grad_(False).to(device)
    model.model.validate_reference()
    stats = {key: value.numpy() for key, value in checkpoint['normalizer'].items()}
    _check_normalizer(stats, cfg)
    files, labels, keys = load_public_split(data_root, split)
    dataset = _dataset(data_root, cfg, stats, files)
    loader = _loader(dataset, cfg, checkpoint.get('reference_batch_size', REFERENCE_BATCH_SIZE))
    query = collect_branches(model, loader, device)
    scores = score_branches(model, query)
    primary = {'Benchmark': 'raw_rec', 'SRE': 'raw_u1', 'NREM': 'REA'}[variant]
    metrics = diagnostic_metrics(labels, scores[primary])
    metrics.update(split=split, products=len(keys), primary_score=primary)
    output.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(output / 'scores.npz', keys=np.asarray(keys), labels=labels,
                        primary=scores[primary], **scores)
    (output / 'metrics.json').write_text(json.dumps(metrics, indent=2) + '\n')
    return metrics
