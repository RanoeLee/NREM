"""Public file adapters for the unchanged native Motor80 training and R1 scorer."""
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from nrem.config import load_config
from nrem.data.dataset import FolderTimeSeriesDataset, estimate_norm_stats, pad_collate_fn
from nrem.data.public_package import load_public_split
from nrem.engine.continuous_calibration import diagnostic_metrics
from nrem.engine.motor80_training import train_fixed, collect_branches, score_branches
from nrem.methods.nrem import NREMMethod
from nrem.utils.misc import configure_threads


def _dataset(root, cfg, stats=None, files=None):
    data = cfg.get('data', {})
    return FolderTimeSeriesDataset(
        root, exts=data.get('exts', ['.npy']), recursive=data.get('recursive', True),
        transpose_if_tall=data.get('transpose_if_tall', True), max_len=data.get('max_len'),
        strict_checks=data.get('strict_checks', True),
        expected_channels=data.get('channels'), npy_mmap_mode=data.get('npy_mmap_mode'),
        normalize=data.get('normalize', 'none'), norm_stats=stats,
        files=files, infer_labels=False)


def _loader(dataset, cfg):
    return DataLoader(dataset, batch_size=cfg['train']['batch_size'], shuffle=False,
                      num_workers=cfg['train'].get('num_workers', 0), collate_fn=pad_collate_fn)


def train_release(config, train_root, output, seed, device):
    train_root, output = Path(train_root).resolve(), Path(output).resolve()
    if (train_root.name.lower() in ('val', 'validation', 'test') or
            any((train_root / d).exists() for d in ('val', 'validation', 'test', 'labels', 'manifests'))):
        raise ValueError('A separate training-only dataset is required')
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
    dataset.norm_stats = stats
    output.mkdir(parents=True, exist_ok=False)
    model, history, snapshot = train_fixed(dataset, cfg, seed, device)
    reference = collect_branches(model, _loader(dataset, cfg), device)
    nrem = cfg['nrem']
    variant = ('Benchmark' if not nrem.get('use_view', True) else
               'SRE' if not nrem.get('use_dynamics', True) else 'CTM')
    _, calibrations = score_branches(reference, reference, variant)
    torch.save(dict(version=1, config=cfg, state_dict=snapshot['evaluation_ema_state'],
                    normalizer=stats, variant=variant, audit=snapshot['audit']), output / 'checkpoint.pt')
    torch.save(snapshot, output / 'training_snapshot.pt')
    np.savez_compressed(output / 'reference.npz', **reference)
    (output / 'history.json').write_text(json.dumps(history, indent=2) + '\n')
    (output / 'calibration.json').write_text(json.dumps(calibrations, indent=2) + '\n')
    return snapshot['audit']


def evaluate_release(run, data_root, split, output, device):
    run, output = Path(run).resolve(), Path(output).resolve()
    if output.exists():
        raise FileExistsError(output)
    files, labels, keys = load_public_split(data_root, split)
    # A checkpoint is executable pickle data: only load trusted model assets.
    checkpoint = torch.load(run / 'checkpoint.pt', map_location='cpu', weights_only=False)
    cfg, variant = checkpoint['config'], checkpoint['variant']
    configure_threads(cfg, device)
    model = NREMMethod(cfg).to(device)
    model.load_state_dict(checkpoint['state_dict'], strict=True)
    model.eval()
    dataset = _dataset(data_root, cfg, checkpoint['normalizer'], files)
    query = collect_branches(model, _loader(dataset, cfg), device)
    with np.load(run / 'reference.npz', allow_pickle=False) as bank:
        reference = {key: bank[key] for key in bank.files}
    scores, _ = score_branches(reference, query, variant)
    primary = {'Benchmark': 'raw_rec', 'SRE': 'T1', 'CTM': 'REA_R1'}[variant]
    metrics = diagnostic_metrics(labels, scores[primary])
    metrics.update(split=split, products=len(keys), primary_score=primary)
    output.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(output / 'scores.npz', keys=np.asarray(keys), labels=labels,
                        primary=scores[primary], **scores)
    (output / 'metrics.json').write_text(json.dumps(metrics, indent=2) + '\n')
    return metrics
