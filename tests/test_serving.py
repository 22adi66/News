"""Artifact safety checks and the serving request path.

The tests that need a full pipeline run are marked `slow` and skip when
`artifacts/` is absent, so a clean checkout still runs the suite.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from feedrank.features.contract import FEATURE_ORDER, FeatureParams, spec_hash
from feedrank.ranking.model import RankerArtifact, fit_platt, load_ranker

ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS = ROOT / "artifacts"

needs_artifacts = pytest.mark.skipif(
    not (ARTIFACTS / "ranker" / "ranker_meta.json").exists(),
    reason="no trained artifact; run scripts/build_features.py and scripts/train.py",
)


# -- calibration ------------------------------------------------------------

def test_platt_corrects_a_systematically_inflated_score():
    rng = np.random.default_rng(0)
    p_true = rng.uniform(0.005, 0.2, size=40_000)
    y = (rng.random(40_000) < p_true).astype(int)
    inflated = np.clip(p_true * 4.0, 1e-6, 1 - 1e-6)

    artifact = RankerArtifact(
        kind="lightgbm", model=None, params=FeatureParams(), feature_order=FEATURE_ORDER,
        spec="x", category_vocab={}, subcategory_vocab={}, metrics={}, calibration={},
        calibrator=fit_platt(inflated, y),
    )
    corrected = artifact.apply_calibration(inflated)
    assert abs(corrected.mean() - y.mean()) < abs(inflated.mean() - y.mean())
    assert abs(corrected.mean() - y.mean()) < 0.01


def test_calibration_is_monotone_and_cannot_reorder():
    """Rank metrics must be unchanged by calibration; only the scale moves."""
    rng = np.random.default_rng(1)
    raw = rng.uniform(1e-4, 1 - 1e-4, size=5000)
    artifact = RankerArtifact(
        kind="lightgbm", model=None, params=FeatureParams(), feature_order=FEATURE_ORDER,
        spec="x", category_vocab={}, subcategory_vocab={}, metrics={}, calibration={},
        calibrator={"a": 0.8, "b": -2.5},
    )
    out = artifact.apply_calibration(raw)
    np.testing.assert_array_equal(np.argsort(raw), np.argsort(out))


def test_no_calibrator_is_a_pass_through():
    artifact = RankerArtifact(
        kind="lightgbm", model=None, params=FeatureParams(), feature_order=FEATURE_ORDER,
        spec="x", category_vocab={}, subcategory_vocab={}, metrics={}, calibration={},
        calibrator=None,
    )
    raw = np.array([0.1, 0.5, 0.9])
    np.testing.assert_array_equal(artifact.apply_calibration(raw), raw)


# -- artifact integrity -----------------------------------------------------

@needs_artifacts
def test_artifact_round_trips_and_predicts():
    artifact = load_ranker(ARTIFACTS / "ranker")
    assert list(artifact.feature_order) == list(FEATURE_ORDER)
    assert artifact.spec == spec_hash(artifact.params)
    X = np.zeros((4, len(FEATURE_ORDER)), dtype=np.float32)
    scores = artifact.predict(X)
    assert scores.shape == (4,)
    assert np.isfinite(scores).all()
    assert ((scores >= 0) & (scores <= 1)).all()


@needs_artifacts
def test_wrong_feature_count_is_rejected():
    artifact = load_ranker(ARTIFACTS / "ranker")
    with pytest.raises(ValueError, match="expected"):
        artifact.predict(np.zeros((2, 3), dtype=np.float32))


@needs_artifacts
def test_spec_hash_mismatch_refuses_to_load(tmp_path):
    """A feature change that nobody retrained against must not reach serving."""
    import shutil

    target = tmp_path / "ranker"
    shutil.copytree(ARTIFACTS / "ranker", target)
    meta = json.loads((target / "ranker_meta.json").read_text(encoding="utf-8"))
    meta["spec_hash"] = "deadbeefdeadbeef"
    (target / "ranker_meta.json").write_text(json.dumps(meta), encoding="utf-8")

    with pytest.raises(RuntimeError, match="feature spec mismatch"):
        load_ranker(target)
    # ...but an operator can still force it for debugging.
    assert load_ranker(target, strict=False) is not None


# -- request path -----------------------------------------------------------

@pytest.fixture
def service():
    pytest.importorskip("faiss")
    if not (ARTIFACTS / "feature_snapshot.json").exists():
        pytest.skip("no feature snapshot")
    from feedrank.config import load_config
    from feedrank.serving.app import ServiceState

    return ServiceState(load_config())


@needs_artifacts
@pytest.mark.slow
def test_rank_returns_k_items_in_descending_score(service):
    from feedrank.serving.app import RankRequest

    user = next(iter(service.store._users))
    items = list(service.store._items)[:50]
    got, timings, n = service.rank(
        RankRequest(user_id=user, request_ts=service.default_ts, candidate_ids=items, k=10)
    )
    assert len(got) == 10
    assert n == 50
    scores = [g["score"] for g in got]
    assert scores == sorted(scores, reverse=True)
    assert set(timings) >= {"user_state", "item_state", "features", "score"}


@needs_artifacts
@pytest.mark.slow
def test_unknown_user_is_served_not_errored(service):
    from feedrank.serving.app import RankRequest

    items = list(service.store._items)[:20]
    got, _, _ = service.rank(
        RankRequest(user_id="does-not-exist", request_ts=service.default_ts,
                    candidate_ids=items, k=5)
    )
    assert len(got) == 5
    assert all(np.isfinite(g["score"]) for g in got)


@needs_artifacts
@pytest.mark.slow
def test_serving_frame_satisfies_the_contract(service):
    """The serving path must supply every column the contract requires -- the
    same assertion the Spark path is held to."""
    from feedrank.features.contract import REQUIRED_COLUMNS

    user = next(iter(service.store._users))
    items = list(service.store._items)[:8]
    frame = service._build_frame(
        service.store.get_user(user), service.store.get_items(items), items, service.default_ts
    )
    assert set(REQUIRED_COLUMNS) <= set(frame.columns)
    assert len(frame) == len(items)


@needs_artifacts
@pytest.mark.slow
def test_retrieval_returns_candidates_for_a_warm_user(service):
    warm = None
    for uid in service.store._users:
        state = service.store.get_user(uid)
        if state.get("user_weight_accum", 0) > 0 and state.get("user_vec_accum") is not None:
            warm = uid
            break
    if warm is None:
        pytest.skip("no warm user in snapshot")
    ids, scores = service._retrieve(service.store.get_user(warm), 25)
    assert len(ids) == 25
    assert len(set(ids)) == 25
    assert all(s <= 1.0001 for s in scores.values())
