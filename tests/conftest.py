"""Shared fixtures. Builds small synthetic state rather than loading artifacts,
so the suite runs without a prior pipeline run."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from feedrank.features.contract import FeatureParams


@pytest.fixture
def params() -> FeatureParams:
    return FeatureParams(
        affinity_halflife_hours=72.0,
        ctr_smoothing_alpha=200.0,
        ctr_prior=0.04,
        cold_item_impressions=50,
        cold_user_clicks=3,
    )


@pytest.fixture
def t_ref() -> float:
    # 2019-11-15 00:00:00 UTC, inside MIND's window.
    return 1573776000.0


def make_frame(n: int, t_ref: float, *, dim: int = 8, seed: int = 0) -> pd.DataFrame:
    """A valid feature-contract input frame with `n` candidate rows."""
    rng = np.random.default_rng(seed)
    cats = ["news", "sports", "finance"]
    subs = ["politics", "football", "markets"]
    accum = {"news": 3.0, "sports": 1.0}
    sub_accum = {"politics": 2.0, "football": 1.5}
    user_vec = rng.normal(size=dim).astype(np.float32)
    return pd.DataFrame(
        {
            "request_ts": [t_ref + 3600.0] * n,
            "t_ref": [t_ref] * n,
            "user_cat_accum": [accum] * n,
            "user_subcat_accum": [sub_accum] * n,
            "user_vec_accum": [user_vec] * n,
            "user_weight_accum": [4.0] * n,
            "user_n_clicks": [7] * n,
            "user_n_impressions": [100] * n,
            "user_last_click_ts": [t_ref - 7200.0] * n,
            "item_category": [cats[i % len(cats)] for i in range(n)],
            "item_subcategory": [subs[i % len(subs)] for i in range(n)],
            "item_category_id": [(i % len(cats)) + 1 for i in range(n)],
            "item_subcategory_id": [(i % len(subs)) + 1 for i in range(n)],
            "item_clicks": rng.integers(0, 50, size=n).astype(float),
            "item_impressions": rng.integers(50, 500, size=n).astype(float),
            "item_first_seen_ts": [t_ref - 86400.0] * n,
            "item_title_len": rng.integers(4, 14, size=n),
            "item_abstract_len": rng.integers(10, 40, size=n),
            "item_vec": [rng.normal(size=dim).astype(np.float32) for _ in range(n)],
        }
    )


@pytest.fixture
def frame(t_ref: float) -> pd.DataFrame:
    return make_frame(32, t_ref)
