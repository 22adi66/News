"""Incremental, point-in-time user state.

One user's history is replayed in chronological order. Before each impression
we *snapshot* the state; only afterwards do we fold in that impression's own
clicks. That ordering is the entire point-in-time guarantee, and it is
expressed here once, in about forty lines, rather than being spread across
window expressions where an off-by-one bound is invisible.

The same builder produces:

* the per-training-row state that the Spark job feeds to the feature contract, and
* the final snapshot written to Redis for serving,

so the online store cannot disagree with the training data about what a user's
state *is* -- only about how it was fetched. `feedrank.parity` tests the fetch.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Iterable, Sequence

import numpy as np

# Bound on how many subcategory counters we keep per user. Real feature stores
# cap per-entity state; doing it here (in shared code) rather than at write
# time means training sees the same truncated map that serving will.
MAX_SUBCAT_KEYS = 32
_PRUNE_TRIGGER = 64


@dataclass
class UserState:
    """Decay accumulators for one user, all relative to a fixed ``t_ref``."""

    cat_accum: dict[str, float] = field(default_factory=dict)
    subcat_accum: dict[str, float] = field(default_factory=dict)
    vec_accum: np.ndarray | None = None
    weight_accum: float = 0.0
    n_clicks: int = 0
    n_impressions: int = 0
    last_click_ts: float = float("nan")

    def snapshot(self) -> dict[str, Any]:
        """A plain-Python copy suitable for a feature frame row or Redis."""
        return {
            "user_cat_accum": dict(self.cat_accum),
            "user_subcat_accum": dict(self.subcat_accum),
            "user_vec_accum": (
                self.vec_accum.astype(np.float32).tolist()
                if self.vec_accum is not None
                else None
            ),
            "user_weight_accum": float(self.weight_accum),
            "user_n_clicks": int(self.n_clicks),
            "user_n_impressions": int(self.n_impressions),
            "user_last_click_ts": float(self.last_click_ts),
        }

    def observe_impression(self, count: int = 1) -> None:
        self.n_impressions += count

    def observe_click(
        self,
        ts: float,
        category: str | None,
        subcategory: str | None,
        embedding: np.ndarray | None,
        *,
        lam: float,
        t_ref: float,
    ) -> None:
        """Fold one click into the accumulators.

        ``w`` is bounded by 1 for any ``ts <= t_ref`` (see the contract module),
        so the accumulator is stable no matter how long the history is.
        """
        w = math.exp(lam * (ts - t_ref))
        if category:
            self.cat_accum[category] = self.cat_accum.get(category, 0.0) + w
        if subcategory:
            self.subcat_accum[subcategory] = self.subcat_accum.get(subcategory, 0.0) + w
            if len(self.subcat_accum) > _PRUNE_TRIGGER:
                self._prune()
        if embedding is not None:
            if self.vec_accum is None:
                self.vec_accum = np.zeros(len(embedding), dtype=np.float64)
            self.vec_accum += w * np.asarray(embedding, dtype=np.float64)
        self.weight_accum += w
        self.n_clicks += 1
        if math.isnan(self.last_click_ts) or ts > self.last_click_ts:
            self.last_click_ts = ts

    def _prune(self) -> None:
        keep = sorted(self.subcat_accum.items(), key=lambda kv: (-kv[1], kv[0]))[:MAX_SUBCAT_KEYS]
        self.subcat_accum = dict(keep)


def seed_from_history(
    state: UserState,
    history_items: Sequence[str],
    *,
    seed_ts: float,
    item_meta: dict[str, tuple[str, str]],
    embeddings: dict[str, np.ndarray] | None,
    lam: float,
    t_ref: float,
) -> None:
    """Fold MIND's pre-log ``History`` column into the state.

    MIND gives the history as an unordered item list with no timestamps. We
    attribute all of it to ``seed_ts`` -- the start of the behaviour log --
    which is an approximation of *when* but is strictly point-in-time safe:
    every history click provably precedes every logged impression, so no label
    information can flow backwards. The decay then treats the whole history as
    one cohort that ages out over the log window.
    """
    for item in history_items:
        meta = item_meta.get(item)
        if meta is None:
            continue
        cat, sub = meta
        emb = embeddings.get(item) if embeddings else None
        state.observe_click(seed_ts, cat, sub, emb, lam=lam, t_ref=t_ref)


def replay_user(
    impressions: Iterable[tuple[float, Sequence[tuple[str, int]]]],
    *,
    item_meta: dict[str, tuple[str, str]],
    embeddings: dict[str, np.ndarray] | None,
    lam: float,
    t_ref: float,
    initial: UserState | None = None,
) -> Iterable[tuple[float, dict[str, Any]]]:
    """Yield ``(request_ts, state_snapshot)`` for each impression, in order.

    ``impressions`` must be sorted by timestamp and each element is
    ``(ts, [(item_id, label), ...])``. The snapshot yielded for an impression
    reflects only events *strictly before* it.
    """
    state = initial or UserState()
    for ts, entries in impressions:
        yield ts, state.snapshot()
        # Only now does this impression become part of the user's past.
        state.observe_impression(len(entries))
        for item_id, label in entries:
            if not label:
                continue
            meta = item_meta.get(item_id)
            cat, sub = meta if meta else (None, None)
            emb = embeddings.get(item_id) if embeddings else None
            state.observe_click(ts, cat, sub, emb, lam=lam, t_ref=t_ref)
