"""The feature contract: shape, order, and the decay arithmetic.

The decay tests check the maths against a closed form rather than against a
previous output, so they fail if the formula changes even when it changes
consistently in both callers -- which is exactly the case the parity check
cannot catch, since parity only proves the two paths agree with each other.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from feedrank.features.contract import (
    FEATURE_ORDER,
    N_FEATURES,
    FeatureParams,
    compute_feature_frame,
    feature_matrix,
    spec_hash,
)
from tests.conftest import make_frame


def test_output_columns_exactly_match_feature_order(frame, params):
    out = compute_feature_frame(frame, params)
    assert list(out.columns) == list(FEATURE_ORDER)
    assert len(out) == len(frame)
    assert out.shape[1] == N_FEATURES


def test_output_is_float32_and_finite(frame, params):
    out = compute_feature_frame(frame, params)
    assert all(dt == np.float32 for dt in out.dtypes)
    assert np.isfinite(out.to_numpy()).all()


def test_missing_state_column_raises_rather_than_defaulting(frame, params):
    broken = frame.drop(columns=["user_weight_accum"])
    with pytest.raises(KeyError, match="user_weight_accum"):
        compute_feature_frame(broken, params)


def test_empty_frame_returns_empty_with_full_schema(params):
    out = compute_feature_frame(pd.DataFrame(columns=list(make_frame(1, 0).columns)), params)
    assert list(out.columns) == list(FEATURE_ORDER)
    assert len(out) == 0


def test_deterministic(frame, params):
    a = feature_matrix(frame, params)
    b = feature_matrix(frame, params)
    np.testing.assert_array_equal(a, b)


# -- decay arithmetic -------------------------------------------------------

def test_affinity_is_share_of_decayed_clicks(t_ref, params):
    frame = make_frame(1, t_ref)
    frame.loc[0, "item_category"] = "news"
    out = compute_feature_frame(frame, params)
    # accum is {"news": 3.0, "sports": 1.0} -> news share is 3/4.
    assert out["cat_affinity"].iloc[0] == pytest.approx(0.75, abs=1e-6)


def test_normalised_affinity_is_invariant_to_request_time(t_ref, params):
    """The decay factor cancels in the ratio -- that is why the accumulator
    can be cached in Redis and aged at read time."""
    early = make_frame(4, t_ref, seed=1)
    late = early.copy()
    late["request_ts"] = late["request_ts"] + 30 * 86400.0
    a = compute_feature_frame(early, params)["cat_affinity"].to_numpy()
    b = compute_feature_frame(late, params)["cat_affinity"].to_numpy()
    np.testing.assert_allclose(a, b, rtol=1e-6)


def test_recency_mass_does_decay_with_request_time(t_ref, params):
    """The unnormalised mass must NOT be time-invariant, or the model has no
    signal for how recently the user was active."""
    early = make_frame(1, t_ref)
    late = early.copy()
    late["request_ts"] = late["request_ts"] + params.affinity_halflife_hours * 3600.0
    a = float(compute_feature_frame(early, params)["user_recency_mass"].iloc[0])
    b = float(compute_feature_frame(late, params)["user_recency_mass"].iloc[0])
    assert b < a
    # One half-life later the underlying mass should have halved. The feature
    # is log1p of it, so invert before comparing.
    assert math.expm1(b) == pytest.approx(math.expm1(a) / 2.0, rel=1e-4)


def test_ctr_smoothing_pulls_cold_items_to_the_prior(t_ref, params):
    frame = make_frame(2, t_ref)
    frame.loc[0, ["item_clicks", "item_impressions"]] = [0.0, 0.0]
    frame.loc[1, ["item_clicks", "item_impressions"]] = [500.0, 1000.0]
    out = compute_feature_frame(frame, params)
    assert out["item_ctr_smoothed"].iloc[0] == pytest.approx(params.ctr_prior, abs=1e-6)
    # A high-volume item overcomes the prior and lands near its empirical rate.
    assert out["item_ctr_smoothed"].iloc[1] > 0.4


def test_cold_user_has_no_content_vector_and_zero_cosine(t_ref, params):
    frame = make_frame(3, t_ref)
    frame["user_vec_accum"] = [None] * len(frame)
    frame["user_weight_accum"] = 0.0
    out = compute_feature_frame(frame, params)
    assert (out["user_item_cos"] == 0.0).all()


def test_cosine_is_one_when_user_and_item_vectors_align(t_ref, params):
    frame = make_frame(1, t_ref)
    vec = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32)
    frame["user_vec_accum"] = [vec * 5.0]
    frame["user_weight_accum"] = 5.0
    frame["item_vec"] = [vec]
    out = compute_feature_frame(frame, params)
    assert out["user_item_cos"].iloc[0] == pytest.approx(1.0, abs=1e-5)


def test_never_clicked_user_gets_sentinel_not_nan(t_ref, params):
    frame = make_frame(2, t_ref)
    frame["user_last_click_ts"] = float("nan")
    out = compute_feature_frame(frame, params)
    assert np.isfinite(out["user_hours_since_last_click"]).all()
    assert (out["user_hours_since_last_click"] == 24.0 * 365.0).all()


def test_hour_and_day_features_come_from_the_epoch_not_local_time(params):
    # 1970-01-01 00:00 UTC was a Thursday, index 4 under the module's Sunday=0
    # origin. Derived from the epoch so both callers agree regardless of the
    # machine's timezone.
    frame = make_frame(1, 0.0)
    frame["request_ts"] = 0.0
    frame["t_ref"] = 0.0
    out = compute_feature_frame(frame, params)
    assert out["hour_sin"].iloc[0] == pytest.approx(0.0, abs=1e-6)
    assert out["hour_cos"].iloc[0] == pytest.approx(1.0, abs=1e-6)
    assert out["dow_sin"].iloc[0] == pytest.approx(math.sin(2 * math.pi * 4 / 7), abs=1e-6)
    assert out["dow_cos"].iloc[0] == pytest.approx(math.cos(2 * math.pi * 4 / 7), abs=1e-6)


def test_hour_features_shift_with_time_of_day(params):
    frame = make_frame(2, 0.0)
    frame["t_ref"] = 0.0
    frame["request_ts"] = [0.0, 6 * 3600.0]
    out = compute_feature_frame(frame, params)
    # Six hours on is a quarter turn of the daily cycle.
    assert out["hour_sin"].iloc[1] == pytest.approx(1.0, abs=1e-6)
    assert out["hour_cos"].iloc[1] == pytest.approx(0.0, abs=1e-6)


# -- spec hash --------------------------------------------------------------

def test_spec_hash_changes_when_params_change():
    a = spec_hash(FeatureParams())
    b = spec_hash(FeatureParams(affinity_halflife_hours=48.0))
    assert a != b


def test_spec_hash_is_stable_for_equal_params():
    assert spec_hash(FeatureParams()) == spec_hash(FeatureParams())
