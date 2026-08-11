"""Point-in-time correctness of the user-state replay.

These are the tests that matter most in the whole suite. A leak here does not
crash anything and does not look wrong in any report -- it just quietly makes
the offline metrics better than the model, which is the failure this project
exists to avoid.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from feedrank.features.contract import LN2
from feedrank.features.user_state import (
    MAX_SUBCAT_KEYS,
    UserState,
    replay_user,
    seed_from_history,
)

META = {
    "N1": ("news", "politics"),
    "N2": ("sports", "football"),
    "N3": ("news", "world"),
}
LAM = LN2 / (72.0 * 3600.0)
T_REF = 1573776000.0


def test_snapshot_excludes_the_impression_it_describes():
    """The core guarantee: the state handed to a row must not contain that
    row's own click."""
    impressions = [
        (T_REF - 7200.0, [("N1", 1), ("N2", 0)]),
        (T_REF - 3600.0, [("N3", 1)]),
    ]
    snaps = list(replay_user(impressions, item_meta=META, embeddings=None, lam=LAM, t_ref=T_REF))

    # First impression: user has no history at all yet.
    assert snaps[0][1]["user_n_clicks"] == 0
    assert snaps[0][1]["user_n_impressions"] == 0
    assert snaps[0][1]["user_cat_accum"] == {}

    # Second: exactly the first impression is folded in, not the second.
    assert snaps[1][1]["user_n_clicks"] == 1
    assert snaps[1][1]["user_n_impressions"] == 2   # two candidates were shown
    assert set(snaps[1][1]["user_cat_accum"]) == {"news"}


def test_terminal_state_includes_everything():
    state = UserState()
    impressions = [
        (T_REF - 7200.0, [("N1", 1), ("N2", 0)]),
        (T_REF - 3600.0, [("N3", 1)]),
    ]
    list(replay_user(impressions, item_meta=META, embeddings=None, lam=LAM, t_ref=T_REF,
                     initial=state))
    assert state.n_clicks == 2
    assert state.n_impressions == 3


def test_snapshots_are_independent_copies():
    """A snapshot must not alias the live accumulator, or every training row
    would end up holding the user's final state."""
    impressions = [
        (T_REF - 7200.0, [("N1", 1)]),
        (T_REF - 3600.0, [("N2", 1)]),
    ]
    snaps = [s for _, s in replay_user(impressions, item_meta=META, embeddings=None,
                                       lam=LAM, t_ref=T_REF)]
    assert snaps[0]["user_cat_accum"] == {}
    assert snaps[1]["user_cat_accum"] != snaps[0]["user_cat_accum"]


def test_decay_weight_matches_closed_form():
    state = UserState()
    ts = T_REF - 72.0 * 3600.0      # exactly one half-life before t_ref
    state.observe_click(ts, "news", "politics", None, lam=LAM, t_ref=T_REF)
    assert state.cat_accum["news"] == pytest.approx(0.5, rel=1e-9)


def test_accumulator_never_exceeds_one_per_event():
    """Bounded by construction for ts <= t_ref, which is what keeps a long
    history from overflowing the accumulator."""
    state = UserState()
    for days_ago in range(0, 400, 7):
        state.observe_click(
            T_REF - days_ago * 86400.0, "news", "politics", None, lam=LAM, t_ref=T_REF
        )
    assert all(v <= state.n_clicks for v in state.cat_accum.values())
    assert state.cat_accum["news"] < state.n_clicks


def test_embedding_accumulator_yields_recency_weighted_mean():
    state = UserState()
    older = np.array([1.0, 0.0], dtype=np.float64)
    newer = np.array([0.0, 1.0], dtype=np.float64)
    state.observe_click(T_REF - 72 * 3600.0, "news", "politics", older, lam=LAM, t_ref=T_REF)
    state.observe_click(T_REF, "news", "politics", newer, lam=LAM, t_ref=T_REF)
    mean = state.vec_accum / state.weight_accum
    # Older click carries half the weight of the newer one: (0.5, 1)/1.5.
    assert mean[0] == pytest.approx(0.5 / 1.5, rel=1e-6)
    assert mean[1] == pytest.approx(1.0 / 1.5, rel=1e-6)


def test_subcategory_state_is_bounded():
    state = UserState()
    for i in range(500):
        state.observe_click(T_REF, "news", f"sub{i}", None, lam=LAM, t_ref=T_REF)
    assert len(state.subcat_accum) <= MAX_SUBCAT_KEYS * 2


def test_history_seed_precedes_every_logged_impression():
    state = UserState()
    seed_ts = T_REF - 10 * 86400.0
    seed_from_history(
        state, ["N1", "N2"], seed_ts=seed_ts, item_meta=META, embeddings=None,
        lam=LAM, t_ref=T_REF,
    )
    assert state.n_clicks == 2
    assert state.last_click_ts == seed_ts
    # Seeded clicks are older, so they weigh less than a fresh one would.
    assert state.cat_accum["news"] < 1.0


def test_unknown_items_are_skipped_not_fatal():
    state = UserState()
    seed_from_history(
        state, ["N1", "UNKNOWN"], seed_ts=T_REF, item_meta=META, embeddings=None,
        lam=LAM, t_ref=T_REF,
    )
    assert state.n_clicks == 1


def test_impressions_with_no_clicks_still_count_as_exposure():
    impressions = [
        (T_REF - 7200.0, [("N1", 0), ("N2", 0)]),
        (T_REF - 3600.0, [("N3", 0)]),
    ]
    snaps = [s for _, s in replay_user(impressions, item_meta=META, embeddings=None,
                                       lam=LAM, t_ref=T_REF)]
    assert snaps[1]["user_n_impressions"] == 2
    assert snaps[1]["user_n_clicks"] == 0
