"""Tests for the parity comparator itself.

A parity check that cannot fail is worse than no parity check, because it
reports PASS and buys false confidence. Most of these tests are negative
controls: they inject a specific defect and assert the comparator names it.
"""

from __future__ import annotations

import numpy as np
import pytest

from feedrank.features.contract import FEATURE_ORDER
from feedrank.parity.check import DEFAULT_ATOL, DEFAULT_RTOL, compare

N = 12
D = len(FEATURE_ORDER)
IDS = [(f"U{i}", f"N{i}") for i in range(N)]


def _matrix(seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.normal(size=(N, D))


def test_identical_matrices_pass():
    m = _matrix()
    report = compare(m, m.copy(), IDS)
    assert report.passed
    assert report.n_violations == 0
    assert report.max_abs_diff == 0.0


def test_float32_rounding_does_not_trip_the_tolerance():
    """Features are float32 end to end; a round trip through it must not be
    reported as a parity failure."""
    m = _matrix()
    report = compare(m, m.astype(np.float32).astype(np.float64), IDS)
    assert report.passed


def test_single_perturbed_cell_is_caught_and_named():
    offline = _matrix()
    online = offline.copy()
    online[3, 5] += 0.01
    report = compare(offline, online, IDS)
    assert not report.passed
    assert report.n_violations == 1
    v = report.violations[0]
    assert v.row == 3
    assert v.feature == FEATURE_ORDER[5]
    assert v.user_id == "U3"
    assert v.abs_diff == pytest.approx(0.01)


def test_swapped_feature_columns_are_caught():
    """The failure no other test in the suite can see: the model still returns
    plausible scores from a reordered vector."""
    offline = _matrix()
    online = offline.copy()
    online[:, [2, 7]] = online[:, [7, 2]]
    report = compare(offline, online, IDS)
    assert not report.passed
    assert {FEATURE_ORDER[2], FEATURE_ORDER[7]} <= {v.feature for v in report.violations}


def test_stale_state_on_one_row_is_caught():
    offline = _matrix()
    online = offline.copy()
    online[0, :] = offline[1, :]      # row 0 served with row 1's state
    report = compare(offline, online, IDS)
    assert not report.passed
    assert all(v.row == 0 for v in report.violations)


def test_shape_mismatch_raises_rather_than_silently_truncating():
    with pytest.raises(ValueError, match="shape mismatch"):
        compare(_matrix(), _matrix()[:5], IDS)


def test_per_feature_max_tracks_every_feature():
    offline = _matrix()
    online = offline.copy()
    online[:, 1] += 0.5
    report = compare(offline, online, IDS)
    assert len(report.per_feature_max) == D
    assert report.per_feature_max[FEATURE_ORDER[1]] == pytest.approx(0.5)
    assert report.max_abs_diff_feature == FEATURE_ORDER[1]


def test_relative_tolerance_scales_with_magnitude():
    """A fixed atol alone would flag ordinary float noise on large-magnitude
    features such as user_hours_since_last_click (~1e4)."""
    offline = np.full((N, D), 1e4)
    online = offline * (1.0 + DEFAULT_RTOL / 2.0)
    assert compare(offline, online, IDS, atol=DEFAULT_ATOL, rtol=DEFAULT_RTOL).passed


def test_report_serialises_for_ci():
    offline = _matrix()
    online = offline.copy()
    online[2, 2] += 1.0
    payload = compare(offline, online, IDS).as_dict()
    assert payload["passed"] is False
    assert payload["violations"][0]["feature"] == FEATURE_ORDER[2]
