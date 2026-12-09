import numpy as np
import pytest
from sklearn.metrics import average_precision_score, roc_auc_score

from nrem.utils.metrics import average_precision, roc_auc


def test_constant_scores_are_chance_regardless_of_product_order():
    for labels in ([0, 0, 1, 1], [1, 1, 0, 0], [0, 1, 0, 1]):
        assert roc_auc(np.array(labels), np.ones(4)) == .5
        assert average_precision(np.array(labels), np.ones(4)) == .5


@pytest.mark.parametrize('seed', range(8))
def test_tied_and_continuous_scores_match_standard_metrics(seed):
    rng = np.random.default_rng(seed)
    labels = np.array([0] * 23 + [1] * 17)
    for decimals in [None, 0, 1]:
        scores = rng.normal(size=40)
        if decimals is not None:
            scores = scores.round(decimals)
        expected_auc = roc_auc_score(labels, scores)
        expected_ap = average_precision_score(labels, scores)
        for _ in range(3):
            order = rng.permutation(40)
            assert roc_auc(labels[order], scores[order]) == pytest.approx(expected_auc, abs=1e-14)
            assert average_precision(labels[order], scores[order]) == pytest.approx(expected_ap, abs=1e-14)
