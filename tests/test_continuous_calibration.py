"""Analytic contracts for the approved training-reference continuous scorer."""
import math

import numpy as np
import pytest


def fit(reference):
    from nrem.engine.continuous_calibration import fit_median_mad
    return fit_median_mad(reference)


def score(u1, u2, stats):
    from nrem.engine.continuous_calibration import continuous_scores
    return continuous_scores(u1, u2, stats)


def test_fit_uses_pooled_windows_and_midpoint_even_median():
    stats = fit([[0, 2], [4, 6]])
    assert stats['center'] == 3
    assert stats['mad'] == 2
    assert stats['scale'] == pytest.approx(2.965204437011204)
    assert stats['n_products'] == 2 and stats['n_windows'] == 2


def test_fit_is_not_median_of_product_medians():
    stats = fit([[0, 1, 100], [2, 3, 4], [5, 6, 7]])
    assert stats['center'] == 4
    assert stats['mad'] == 2


def test_exact_signed_log_mixture_and_negative_direction():
    # median=0, MAD=1, sigma=1.482602218505602 for both references.
    stats = fit([[-1, 1]])
    sigma = 1.482602218505602
    u1 = np.array([[-sigma, -sigma], [sigma, sigma]])
    u2 = np.array([[-3*sigma, -3*sigma], [3*sigma, 3*sigma]])
    scores, streams = score(u1, u2, [stats, stats])
    expected = .2*math.log(2) + .8*math.log(4)
    np.testing.assert_allclose(scores, [-expected, expected], atol=1e-15)
    np.testing.assert_allclose(streams[1], [math.log(2), math.log(4)], atol=1e-15)
    assert scores.dtype == np.float64


def test_continuous_tail_preserves_increasing_constant_product_energies():
    stats = fit([[0, 2], [4, 6]])
    energies = np.repeat(np.array([100., 1000., 10000.])[:, None], 92, axis=1)
    scores, _ = score(energies, energies, [stats, stats])
    assert (np.diff(scores) > 0).all()


def test_frozen_stats_and_scores_do_not_depend_on_query_batch_composition():
    stats = fit([[0, 2], [4, 6]])
    query = np.array([[2., 3.], [6., 7.], [500., 900.]])
    together, _ = score(query, query, [stats, stats])
    alone = np.concatenate([score(query[i:i+1], query[i:i+1], [stats, stats])[0]
                            for i in range(3)])
    np.testing.assert_array_equal(together, alone)
    assert stats['center'] == 3 and stats['mad'] == 2


@pytest.mark.parametrize('bad', [[[float('nan'), 2]],
                                 [[float('inf'), 2]], [], [1, 2, 3]])
def test_rejects_nonfinite_empty_or_nonmatrix_reference(bad):
    with pytest.raises(ValueError):
        fit(bad)


@pytest.mark.parametrize('bad', ['shape', 'nan', 'stats', 'empty'])
def test_rejects_invalid_query_or_calibration(bad):
    stats = fit([[0, 2], [4, 6]])
    u1, u2, calibrations = np.ones((2, 3)), np.ones((2, 3)), [stats, stats]
    if bad == 'shape':
        u2 = u2[:, :2]
    elif bad == 'nan':
        u2[0, 0] = np.nan
    elif bad == 'stats':
        calibrations = [stats, {**stats, 'scale': 0.}]
    else:
        u1, u2 = u1[:0], u2[:0]
    with pytest.raises(ValueError):
        score(u1, u2, calibrations)


def test_diagnostic_metrics_do_not_fit_or_report_an_oracle_f1_threshold():
    from nrem.engine.continuous_calibration import diagnostic_metrics as tail_summary
    result = tail_summary(np.array([0, 1, 0, 1]), np.array([0., 2., 1., 3.]))
    assert result['auroc'] == result['auprc'] == 1.
    assert result['recall_at_fpr_1pct'] == 1.
    assert not any(key == 'thr' or key.startswith('oracle_') for key in result)


def test_degenerate_reference_uses_the_fixed_scale_floor():
    stats = fit([[1, 1], [1, 1]])
    assert stats['mad'] == 0. and stats['scale'] == 1e-6
    scores, _ = score([[1, 1]], [[1, 1]], [stats, stats])
    np.testing.assert_array_equal(scores, [0.])
