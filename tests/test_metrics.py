"""Ranking metrics and calibration, checked against hand-computable cases."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from feedrank.monitoring.calibration import calibration_report
from feedrank.ranking.metrics import _auc, _mrr, _ndcg, evaluate


def _frame(rows):
    return pd.DataFrame(rows, columns=["impression_id", "label", "score"])


# -- AUC --------------------------------------------------------------------

def test_auc_perfect_and_inverted():
    labels = np.array([0, 0, 1, 1])
    assert _auc(labels, np.array([0.1, 0.2, 0.8, 0.9])) == pytest.approx(1.0)
    assert _auc(labels, np.array([0.9, 0.8, 0.2, 0.1])) == pytest.approx(0.0)


def test_auc_with_all_ties_is_one_half():
    """A constant scorer must score 0.5, not 1.0 -- the tie correction is the
    only thing standing between a broken model and a perfect-looking AUC."""
    labels = np.array([0, 1, 0, 1])
    assert _auc(labels, np.full(4, 0.5)) == pytest.approx(0.5)


def test_auc_single_class_is_nan():
    assert np.isnan(_auc(np.array([1, 1, 1]), np.array([0.1, 0.5, 0.9])))


# -- nDCG / MRR -------------------------------------------------------------

def test_ndcg_perfect_ranking_is_one():
    labels = np.array([1, 1, 0, 0])
    assert _ndcg(labels, np.array([0.9, 0.8, 0.2, 0.1]), 10) == pytest.approx(1.0)


def test_ndcg_matches_hand_computed_value():
    # One relevant item placed second: DCG = 1/log2(3), ideal = 1/log2(2) = 1.
    labels = np.array([0, 1, 0])
    scores = np.array([0.9, 0.5, 0.1])
    assert _ndcg(labels, scores, 10) == pytest.approx(1.0 / np.log2(3))


def test_mrr_is_reciprocal_of_first_hit():
    labels = np.array([0, 0, 1, 1])
    assert _mrr(labels, np.array([0.9, 0.8, 0.7, 0.6])) == pytest.approx(1 / 3)


# -- grouped evaluation -----------------------------------------------------

def test_impressions_without_a_positive_are_skipped_not_scored_as_zero():
    frame = _frame([
        ("a", 1, 0.9), ("a", 0, 0.1),     # scoreable
        ("b", 0, 0.5), ("b", 0, 0.4),     # no positive -> skipped
    ])
    m = evaluate(frame)
    assert m.n_impressions == 2
    assert m.n_scored_impressions == 1
    assert m.grouped_auc == pytest.approx(1.0)


def test_grouped_and_pooled_auc_differ_on_heterogeneous_impressions():
    """Pooled AUC gets credit for separating an easy impression from a hard
    one -- a comparison the feed never has to make."""
    frame = _frame([
        ("a", 1, 0.60), ("a", 0, 0.55),
        ("b", 1, 0.20), ("b", 0, 0.10),
    ])
    m = evaluate(frame)
    assert m.grouped_auc == pytest.approx(1.0)
    assert m.pooled_auc < 1.0


def test_all_impressions_scoreable_gives_full_count():
    frame = _frame([("a", 1, 0.9), ("a", 0, 0.1), ("b", 1, 0.8), ("b", 0, 0.2)])
    m = evaluate(frame)
    assert m.n_scored_impressions == 2
    assert m.ndcg_at_10 == pytest.approx(1.0)


# -- calibration ------------------------------------------------------------

def test_perfectly_calibrated_scores_have_near_zero_reliability():
    rng = np.random.default_rng(0)
    p = rng.uniform(0.01, 0.99, size=200_000)
    y = (rng.random(200_000) < p).astype(int)
    report = calibration_report(y, p, bins=20)
    assert report.reliability < 1e-4
    assert report.ece < 0.01
    assert report.skill_score > 0


def test_systematically_overconfident_scores_are_flagged():
    rng = np.random.default_rng(1)
    p_true = rng.uniform(0.01, 0.5, size=50_000)
    y = (rng.random(50_000) < p_true).astype(int)
    report = calibration_report(y, np.clip(p_true * 3.0, 0, 1), bins=20)
    assert report.ece > 0.1
    assert report.mean_predicted > report.observed_rate


def test_brier_decomposition_reconstructs_the_score():
    """brier = reliability - resolution + uncertainty, within binning error."""
    rng = np.random.default_rng(2)
    p = rng.uniform(0.05, 0.95, size=100_000)
    y = (rng.random(100_000) < p).astype(int)
    r = calibration_report(y, p, bins=25)
    assert r.brier == pytest.approx(r.reliability - r.resolution + r.uncertainty, abs=2e-3)


def test_calibration_requires_finite_pairs():
    with pytest.raises(ValueError):
        calibration_report(np.array([np.nan]), np.array([np.nan]))
