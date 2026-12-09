"""Fixed training-reference Median/MAD calibration; no query fitting or p-values."""
from __future__ import annotations

import numpy as np


def _finite_matrix(values, name):
    array = np.asarray(values, dtype=np.float64)
    if array.ndim != 2 or not array.size or not np.isfinite(array).all():
        raise ValueError(f'{name} must be a nonempty finite 2D matrix')
    return array


def fit_median_mad(reference):
    """Fit pooled window statistics, with equal product weights for fixed M.

    Only training-reference energies belong in this interface. NumPy's median
    averages the two central observations for an even number of elements.
    """
    reference = _finite_matrix(reference, 'Training reference')
    center = float(np.median(reference))
    mad = float(np.median(np.abs(reference - center)))
    scale = mad * 1.482602218505602
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError('Training-reference MAD scale must be finite and positive')
    return dict(center=center, mad=mad, scale=scale,
                n_products=reference.shape[0], n_windows=reference.shape[1])


def continuous_scores(u1, u2, calibrations):
    """Return real product scores [B] and signed-log stream means [B,2]."""
    u1, u2 = _finite_matrix(u1, 'u1'), _finite_matrix(u2, 'u2')
    if u1.shape != u2.shape or len(calibrations) != 2:
        raise ValueError('Matching window matrices and exactly two calibrations required')
    streams = []
    for energy, stats in zip([u1, u2], calibrations):
        center, scale = float(stats['center']), float(stats['scale'])
        if not np.isfinite([center, scale]).all() or scale <= 0:
            raise ValueError('Finite center and positive finite scale required')
        with np.errstate(over='ignore', invalid='ignore', divide='ignore'):
            z = (energy - center) / scale
        if not np.isfinite(z).all():
            raise ValueError('Nonfinite standardized energy; no fallback is allowed')
        streams.append((np.sign(z) * np.log1p(np.abs(z))).mean(axis=1))
    stream_scores = np.column_stack(streams)
    scores = .2 * stream_scores[:, 0] + .8 * stream_scores[:, 1]
    if not np.isfinite(scores).all():
        raise ValueError('Nonfinite continuous product scores')
    return scores, stream_scores


def diagnostic_metrics(labels, scores):
    """Ranking and whole-tie ROC diagnostics; never select a best-F1 threshold."""
    from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve
    labels, scores = np.asarray(labels), np.asarray(scores)
    if (labels.ndim != 1 or labels.shape != scores.shape or
            set(np.unique(labels)) != {0, 1} or not np.isfinite(scores).all()):
        raise ValueError('Finite scores and binary labels from both classes required')
    result = dict(auroc=float(roc_auc_score(labels, scores)),
                  auprc=float(average_precision_score(labels, scores)))
    fpr, tpr, _ = roc_curve(labels, scores, drop_intermediate=False)
    for budget, name in [(.01, '1pct'), (.05, '5pct')]:
        valid = np.flatnonzero(fpr <= budget + 1e-12)
        at = valid[np.argmax(tpr[valid])]
        result['recall_at_fpr_' + name] = float(tpr[at])
        result['fpr_at_' + name] = float(fpr[at])
    top = scores == scores.max()
    unique = np.unique(scores)
    gaps = np.diff(unique)
    result.update(top_ties=int(top.sum()), top_normal=int((labels[top] == 0).sum()),
                  top_abnormal=int((labels[top] == 1).sum()), unique_scores=len(unique),
                  top_gap=float(gaps[-1]) if gaps.size else None,
                  min_positive_gap=float(gaps.min()) if gaps.size else None)
    return result
