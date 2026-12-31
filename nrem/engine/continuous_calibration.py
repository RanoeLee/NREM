"""Fixed training-reference Median/MAD calibration; no query fitting or p-values."""
from __future__ import annotations

import numpy as np

from ..modules.rea import continuous_scores, fit_median_mad

__all__ = ["continuous_scores", "fit_median_mad", "diagnostic_metrics"]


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
