r"""The feature contract: one implementation, two callers.

This module is the single source of truth for how a (user, item, timestamp)
triple becomes a model input vector. The Spark training pipeline
(`feedrank.features.spark_pipeline`) and the online serving path
(`feedrank.serving.app`) both call :func:`compute_feature_frame`. Neither one
reimplements any of the arithmetic below.

That is what makes the offline/online parity test in `feedrank.parity` a real
check rather than a tautology: the two paths differ in how they *retrieve*
state (a Spark join vs. a Redis MGET), so the parity test is exercising the
retrieval and serialization layers. The math is shared by construction.

Design note — why state is stored as decay *accumulators*
---------------------------------------------------------
A recency-decayed counter is normally awkward to serve: the value depends on
"now", so a precomputed number is stale the moment it is written. We avoid
that by exploiting the separability of exponential decay. With decay constant
`lam = ln(2) / halflife`, the weight of an event at time `t_j` evaluated at
time `t` is::

    w(t) = 0.5 ** ((t - t_j) / halflife)
         = exp(-lam * (t - t_ref)) * exp(lam * (t_j - t_ref))
           \_______ depends on t _______/  \___ depends only on the event ___/

So we persist `A = sum_j exp(lam * (t_j - t_ref))` (time-independent, written
once by the batch job) and apply the `exp(-lam * (t - t_ref))` factor at
scoring time, in this module, on both paths. `t_ref` is the max event time in
the training window, so every `t_j - t_ref <= 0` and each term is in (0, 1] --
the accumulator cannot overflow regardless of how long the history is.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping as _ABCMapping
from dataclasses import asdict, dataclass
from typing import Any, Sequence

import numpy as np
import pandas as pd

# Bump when the meaning of any feature changes. Serving refuses to load a model
# trained under a different spec version (see feedrank.serving.runtime).
FEATURE_SPEC_VERSION = "1.0.0"

SECONDS_PER_HOUR = 3600.0
LN2 = math.log(2.0)


@dataclass(frozen=True)
class FeatureParams:
    """Knobs that change feature *values*. Persisted alongside the model.

    These live with the model artifact, not in serving config, so that a model
    can never be served under different parameters than it was trained on.
    """

    # Half-life of the user's category-affinity and embedding decay, in hours.
    affinity_halflife_hours: float = 72.0
    # Dirichlet-style smoothing for item CTR: (clicks + a*p) / (impressions + a).
    # `a` is "pseudo-impressions"; larger => cold items pulled harder to prior.
    ctr_smoothing_alpha: float = 200.0
    # Global prior CTR. Overwritten with the empirical value by the Spark job.
    ctr_prior: float = 0.04
    # Items with fewer than this many prior impressions are flagged cold.
    cold_item_impressions: int = 50
    # Users with fewer than this many prior clicks are flagged cold.
    cold_user_clicks: int = 3

    @property
    def lam(self) -> float:
        """Decay constant in inverse seconds."""
        return LN2 / (self.affinity_halflife_hours * SECONDS_PER_HOUR)

    def to_json(self) -> str:
        return json.dumps(asdict(self), sort_keys=True)

    @classmethod
    def from_json(cls, raw: str) -> "FeatureParams":
        return cls(**json.loads(raw))


# ---------------------------------------------------------------------------
# The input contract
# ---------------------------------------------------------------------------
#
# Both callers must hand :func:`compute_feature_frame` a DataFrame with exactly
# these columns. Anything missing is a bug in the caller, not something this
# module papers over -- see `_validate`.

USER_STATE_COLUMNS = (
    "user_cat_accum",       # Mapping[str, float]  decay accumulator per category
    "user_subcat_accum",    # Mapping[str, float]  decay accumulator per subcategory
    "user_vec_accum",       # Sequence[float]      sum_j w_j * embedding_j
    "user_weight_accum",    # float                sum_j w_j
    "user_n_clicks",        # int
    "user_n_impressions",   # int
    "user_last_click_ts",   # float (unix seconds); NaN if never clicked
)

ITEM_STATE_COLUMNS = (
    "item_category",        # str
    "item_subcategory",     # str
    "item_category_id",     # int  (stable vocab id; 0 = unseen/OOV)
    "item_subcategory_id",  # int
    "item_clicks",          # float  clicks strictly before request_ts
    "item_impressions",     # float  impressions strictly before request_ts
    "item_first_seen_ts",   # float (unix seconds); NaN if never seen
    "item_title_len",       # int    tokens
    "item_abstract_len",    # int    tokens
    "item_vec",             # Sequence[float]  content embedding
)

CONTEXT_COLUMNS = (
    "request_ts",           # float (unix seconds)
    "t_ref",                # float (unix seconds) reference time of the accumulators
)

REQUIRED_COLUMNS = CONTEXT_COLUMNS + USER_STATE_COLUMNS + ITEM_STATE_COLUMNS


# ---------------------------------------------------------------------------
# The output contract
# ---------------------------------------------------------------------------

FEATURE_ORDER: tuple[str, ...] = (
    # -- user intensity -----------------------------------------------------
    "user_n_clicks_log",
    "user_n_impressions_log",
    "user_ctr",
    "user_recency_mass",          # decayed click mass at request time
    "user_hours_since_last_click",
    "is_cold_user",
    # -- user x item affinity ----------------------------------------------
    "cat_affinity",               # share of decayed clicks in item's category
    "subcat_affinity",
    "cat_affinity_logit",
    "user_item_cos",              # cosine(user content vector, item embedding)
    # -- item popularity ----------------------------------------------------
    "item_ctr_smoothed",
    "item_ctr_logit",
    "item_impressions_log",
    "item_clicks_log",
    "is_cold_item",
    # -- item content -------------------------------------------------------
    "item_age_hours_log",
    "item_title_len",
    "item_abstract_len",
    # -- request context ----------------------------------------------------
    "hour_sin",
    "hour_cos",
    "dow_sin",
    "dow_cos",
    # -- categoricals (integer-coded; declared categorical to LightGBM) ------
    "item_category_id",
    "item_subcategory_id",
)

CATEGORICAL_FEATURES: tuple[str, ...] = (
    "item_category_id",
    "item_subcategory_id",
)

N_FEATURES = len(FEATURE_ORDER)


def spec_hash(params: FeatureParams) -> str:
    """Stable fingerprint of (feature list, version, params).

    Written into the model artifact at train time and re-checked at load time
    so a feature change cannot silently reach production behind an old model.
    """
    payload = json.dumps(
        {
            "version": FEATURE_SPEC_VERSION,
            "features": list(FEATURE_ORDER),
            "params": asdict(params),
        },
        sort_keys=True,
    )
    return hashlib.sha256(payload.encode()).hexdigest()[:16]


# ---------------------------------------------------------------------------
# Small numeric helpers
# ---------------------------------------------------------------------------

def _logit(p: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    p = np.clip(p, eps, 1.0 - eps)
    return np.log(p / (1.0 - p))


def _safe_log1p(x: np.ndarray) -> np.ndarray:
    return np.log1p(np.clip(x, 0.0, None))


def _stack_vectors(values: Sequence[Any], dim: int | None = None) -> np.ndarray:
    """Turn an object column of list/array/None into a dense (N, D) float array.

    Missing vectors become zeros, which yields cosine 0 against anything -- the
    correct "no information" value for a cold user or an unembedded item.
    """
    if dim is None:
        dim = 0
        for v in values:
            if v is not None and len(v) > 0:
                dim = len(v)
                break
    if dim == 0:
        return np.zeros((len(values), 0), dtype=np.float32)

    # Fast path: when every entry is a same-width vector, np.stack does the
    # whole column in one copy. Attempted rather than pre-checked -- a scan to
    # confirm it is safe costs an isinstance per row, which is most of what the
    # fast path was meant to avoid. A None or a ragged row raises and we fall
    # through to the per-row loop below.
    try:
        stacked = np.stack(values)  # type: ignore[arg-type]
        if stacked.ndim == 2 and stacked.shape[1] == dim:
            return stacked.astype(np.float32, copy=False)
    except (ValueError, TypeError):
        pass

    out = np.zeros((len(values), dim), dtype=np.float32)
    for i, v in enumerate(values):
        if v is None:
            continue
        arr = np.asarray(v, dtype=np.float32)
        if arr.size == dim:
            out[i] = arr
    return out


def _lookup_accum(accums: Sequence[Any], keys: Sequence[Any]) -> tuple[np.ndarray, np.ndarray]:
    """Per row, return (value for `key`, total over all keys) from a dict column.

    This lookup lives here rather than in either caller on purpose: it is the
    step most likely to drift between an offline join and an online hash get,
    so both paths run this exact code.
    """
    hit = np.zeros(len(accums), dtype=np.float64)
    total = np.zeros(len(accums), dtype=np.float64)
    # One serving request scores N candidates against a *single* user, so the
    # same dict object appears in all N rows and its total is the same number N
    # times. Memoising on object identity turns that into one summation. In
    # Spark each row carries a different user's dict, so this degrades to the
    # plain path -- no behaviour change either way, the values are identical.
    totals_by_id: dict[int, float] = {}
    for i, accum in enumerate(accums):
        if not accum:
            continue
        key_id = id(accum)
        s = totals_by_id.get(key_id)
        if s is None:
            # Type check runs once per distinct accumulator, not once per row:
            # rows sharing an object have already been validated.
            # `collections.abc.Mapping`, not `typing.Mapping` -- the latter
            # routes through typing.__instancecheck__ and is markedly slower.
            if not isinstance(accum, _ABCMapping):
                raise TypeError(
                    f"accumulator column must contain mappings, row {i} has {type(accum)!r}"
                )
            s = 0.0
            for v in accum.values():
                s += float(v)
            totals_by_id[key_id] = s
        total[i] = s
        k = keys[i]
        if k is not None and k in accum:
            hit[i] = float(accum[k])
    return hit, total


def _validate(frame: pd.DataFrame) -> None:
    missing = [c for c in REQUIRED_COLUMNS if c not in frame.columns]
    if missing:
        raise KeyError(
            "feature frame is missing required state columns: "
            + ", ".join(missing)
            + ". Both the Spark pipeline and the serving path must supply the "
              "full state contract; see feedrank.features.contract.REQUIRED_COLUMNS."
        )


# ---------------------------------------------------------------------------
# The shared entry point
# ---------------------------------------------------------------------------

def compute_feature_frame(frame: pd.DataFrame, params: FeatureParams) -> pd.DataFrame:
    """Map point-in-time state to the model input matrix.

    Parameters
    ----------
    frame:
        One row per (request, candidate item). Must carry every column in
        :data:`REQUIRED_COLUMNS`. All state values must already be
        point-in-time correct -- this function applies time decay relative to
        ``request_ts`` but does no filtering of its own, so passing state that
        includes the label event would leak.
    params:
        The :class:`FeatureParams` the model was trained with.

    Returns
    -------
    DataFrame with exactly the columns in :data:`FEATURE_ORDER`, in that order,
    float32 except the integer-coded categoricals, and the same index as
    ``frame``.
    """
    _validate(frame)
    n = len(frame)
    if n == 0:
        empty = pd.DataFrame({c: pd.Series(dtype="float32") for c in FEATURE_ORDER})
        return empty[list(FEATURE_ORDER)]

    request_ts = frame["request_ts"].to_numpy(dtype=np.float64)
    t_ref = frame["t_ref"].to_numpy(dtype=np.float64)

    # The one place "now" enters the computation. Identical offline and online.
    decay = np.exp(-params.lam * (request_ts - t_ref))

    out: dict[str, np.ndarray] = {}

    # -- user intensity -----------------------------------------------------
    n_clicks = frame["user_n_clicks"].to_numpy(dtype=np.float64)
    n_impr = frame["user_n_impressions"].to_numpy(dtype=np.float64)
    out["user_n_clicks_log"] = _safe_log1p(n_clicks)
    out["user_n_impressions_log"] = _safe_log1p(n_impr)
    with np.errstate(invalid="ignore", divide="ignore"):
        out["user_ctr"] = np.where(n_impr > 0, n_clicks / np.maximum(n_impr, 1.0), 0.0)

    cat_hit, cat_total = _lookup_accum(
        frame["user_cat_accum"].to_numpy(), frame["item_category"].to_numpy()
    )
    sub_hit, sub_total = _lookup_accum(
        frame["user_subcat_accum"].to_numpy(), frame["item_subcategory"].to_numpy()
    )

    # Absolute decayed mass: unlike the normalized affinities below, this does
    # NOT cancel the decay factor, so it carries "how recently active is this
    # user" into the model.
    out["user_recency_mass"] = _safe_log1p(cat_total * decay)

    last_click = frame["user_last_click_ts"].to_numpy(dtype=np.float64)
    hours_since = (request_ts - last_click) / SECONDS_PER_HOUR
    # Never-clicked users get a large sentinel rather than NaN: tree models
    # split on it cleanly and it is unambiguous downstream.
    hours_since = np.where(np.isfinite(hours_since), hours_since, 24.0 * 365.0)
    out["user_hours_since_last_click"] = np.clip(hours_since, 0.0, 24.0 * 365.0)
    out["is_cold_user"] = (n_clicks < params.cold_user_clicks).astype(np.float64)

    # -- user x item affinity ----------------------------------------------
    # Note the decay factor cancels in this ratio (it multiplies numerator and
    # denominator alike), which is exactly why the accumulator can be cached.
    with np.errstate(invalid="ignore", divide="ignore"):
        cat_aff = np.where(cat_total > 0, cat_hit / np.maximum(cat_total, 1e-12), 0.0)
        sub_aff = np.where(sub_total > 0, sub_hit / np.maximum(sub_total, 1e-12), 0.0)
    out["cat_affinity"] = cat_aff
    out["subcat_affinity"] = sub_aff
    out["cat_affinity_logit"] = _logit(cat_aff)

    user_vec = _stack_vectors(frame["user_vec_accum"].to_numpy())
    item_vec = _stack_vectors(frame["item_vec"].to_numpy(), dim=user_vec.shape[1] or None)
    if item_vec.shape[1] != user_vec.shape[1]:
        # Re-stack the user side at the item dimension when the user side was
        # entirely empty (all-cold batch).
        user_vec = _stack_vectors(frame["user_vec_accum"].to_numpy(), dim=item_vec.shape[1])
    # user_vec_accum is sum_j w_j*e_j; dividing by weight_accum gives the
    # recency-weighted mean. The decay factor cancels here too.
    weight = frame["user_weight_accum"].to_numpy(dtype=np.float64)[:, None]
    user_mean = np.divide(
        user_vec, np.maximum(weight, 1e-12), out=np.zeros_like(user_vec), where=weight > 0
    )
    un = np.linalg.norm(user_mean, axis=1)
    it = np.linalg.norm(item_vec, axis=1)
    denom = un * it
    cos = np.zeros(n, dtype=np.float64)
    nz = denom > 1e-12
    cos[nz] = np.einsum("ij,ij->i", user_mean[nz], item_vec[nz]) / denom[nz]
    out["user_item_cos"] = np.clip(cos, -1.0, 1.0)

    # -- item popularity ----------------------------------------------------
    clicks = frame["item_clicks"].to_numpy(dtype=np.float64)
    impressions = frame["item_impressions"].to_numpy(dtype=np.float64)
    a = params.ctr_smoothing_alpha
    ctr = (clicks + a * params.ctr_prior) / (impressions + a)
    out["item_ctr_smoothed"] = ctr
    out["item_ctr_logit"] = _logit(ctr)
    out["item_impressions_log"] = _safe_log1p(impressions)
    out["item_clicks_log"] = _safe_log1p(clicks)
    out["is_cold_item"] = (impressions < params.cold_item_impressions).astype(np.float64)

    # -- item content -------------------------------------------------------
    first_seen = frame["item_first_seen_ts"].to_numpy(dtype=np.float64)
    age_hours = (request_ts - first_seen) / SECONDS_PER_HOUR
    age_hours = np.where(np.isfinite(age_hours), age_hours, 0.0)
    out["item_age_hours_log"] = _safe_log1p(np.clip(age_hours, 0.0, None))
    out["item_title_len"] = frame["item_title_len"].to_numpy(dtype=np.float64)
    out["item_abstract_len"] = frame["item_abstract_len"].to_numpy(dtype=np.float64)

    # -- request context ----------------------------------------------------
    # Derived from the raw epoch so that offline and online agree without
    # depending on either side's local timezone.
    days = request_ts / 86400.0
    hour_frac = (days % 1.0) * 24.0
    out["hour_sin"] = np.sin(2 * np.pi * hour_frac / 24.0)
    out["hour_cos"] = np.cos(2 * np.pi * hour_frac / 24.0)
    # 1970-01-01 was a Thursday, so +4 puts day 0 at index 4 -- i.e. Sunday=0.
    # The origin is arbitrary for a cyclical encoding; what matters is that
    # offline and online pick the same one, which they do by sharing this line.
    dow = (np.floor(days) + 4.0) % 7.0
    out["dow_sin"] = np.sin(2 * np.pi * dow / 7.0)
    out["dow_cos"] = np.cos(2 * np.pi * dow / 7.0)

    # -- categoricals -------------------------------------------------------
    out["item_category_id"] = frame["item_category_id"].to_numpy(dtype=np.float64)
    out["item_subcategory_id"] = frame["item_subcategory_id"].to_numpy(dtype=np.float64)

    result = pd.DataFrame(
        {name: np.asarray(out[name], dtype=np.float32) for name in FEATURE_ORDER},
        index=frame.index,
    )
    # Guard against a silently reordered or truncated matrix.
    assert list(result.columns) == list(FEATURE_ORDER)
    return result


def feature_matrix(frame: pd.DataFrame, params: FeatureParams) -> np.ndarray:
    """`compute_feature_frame` as a dense float32 array in `FEATURE_ORDER`."""
    return compute_feature_frame(frame, params).to_numpy(dtype=np.float32)
