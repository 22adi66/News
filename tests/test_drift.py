"""PSI behaviour, including the cases where a naive implementation reads zero."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from feedrank.monitoring.drift import band, population_stability_index, psi_report


def test_identical_distributions_give_zero():
    rng = np.random.default_rng(0)
    x = rng.normal(size=50_000)
    psi, _, _, _ = population_stability_index(x, x.copy())
    assert psi == pytest.approx(0.0, abs=1e-9)


def test_resampling_the_same_distribution_stays_stable():
    rng = np.random.default_rng(1)
    psi, _, _, _ = population_stability_index(rng.normal(size=50_000), rng.normal(size=50_000))
    assert band(psi) == "stable"


def test_shifted_distribution_is_flagged_significant():
    rng = np.random.default_rng(2)
    psi, _, _, _ = population_stability_index(
        rng.normal(size=50_000), rng.normal(loc=1.5, size=50_000)
    )
    assert psi > 0.25
    assert band(psi) == "significant"


def test_psi_grows_monotonically_with_the_size_of_the_shift():
    rng = np.random.default_rng(3)
    ref = rng.normal(size=40_000)
    values = [
        population_stability_index(ref, rng.normal(loc=shift, size=40_000))[0]
        for shift in (0.1, 0.4, 1.0, 2.0)
    ]
    assert values == sorted(values)


def test_binary_feature_shift_is_detected():
    """Quantile edges collapse on a 0/1 flag and report PSI 0 regardless of the
    shift; the low-cardinality branch is what makes indicator features
    monitorable at all."""
    rng = np.random.default_rng(4)
    ref = (rng.random(50_000) < 0.37).astype(float)
    cur = (rng.random(50_000) < 0.21).astype(float)
    psi, _, _, _ = population_stability_index(ref, cur)
    assert psi > 0.05
    assert band(psi) in ("moderate", "significant")


def test_constant_feature_does_not_blow_up():
    ref = np.zeros(1000)
    cur = np.zeros(1000)
    psi, _, _, _ = population_stability_index(ref, cur)
    assert np.isfinite(psi)
    assert psi == pytest.approx(0.0, abs=1e-9)


def test_unseen_bin_does_not_produce_infinity():
    """Without an epsilon floor a single empty reference bin sends PSI to inf
    and one rare value swamps the statistic."""
    ref = np.concatenate([np.zeros(1000), np.ones(1000)])
    cur = np.full(1000, 5.0)
    psi, _, _, _ = population_stability_index(ref, cur)
    assert np.isfinite(psi)


def test_bin_edges_come_from_the_reference_only():
    """If edges were re-derived per window, every window would look identical
    and the monitor would never fire."""
    rng = np.random.default_rng(5)
    ref = rng.normal(size=30_000)
    cur = rng.normal(loc=3.0, scale=0.1, size=30_000)
    psi, edges, ref_share, cur_share = population_stability_index(ref, cur)
    assert psi > 1.0
    # The shifted window piles into the top bin rather than spreading evenly.
    assert cur_share[-1] > 0.9


def test_report_covers_requested_features_and_ignores_missing_ones():
    rng = np.random.default_rng(6)
    ref = pd.DataFrame({"a": rng.normal(size=5000), "b": rng.normal(size=5000)})
    cur = pd.DataFrame({"a": rng.normal(loc=2, size=5000), "b": rng.normal(size=5000)})
    report = psi_report(ref, cur, ["a", "b", "missing"])
    assert {f.feature for f in report.features} == {"a", "b"}
    assert report.top(1)[0].feature == "a"
    assert report.as_dict()["n_reference"] == 5000
