"""Feature store encoding and the Redis path.

The Redis backend is exercised against `fakeredis`, which speaks the real
protocol and stores real bytes. That covers the part most likely to break --
serialisation and the MGET batching -- without requiring a server, though it
does not test network behaviour or timeouts.
"""

from __future__ import annotations

import numpy as np
import pytest

from feedrank.serving.feature_store import (
    COLD_USER,
    LocalFeatureStore,
    RedisFeatureStore,
    cold_item,
    decode_item_state,
    decode_user_state,
    decode_vector,
    encode_item_state,
    encode_user_state,
    encode_vector,
)


@pytest.fixture
def user_state():
    return {
        "user_cat_accum": {"news": 3.25, "sports": 1.5},
        "user_subcat_accum": {"politics": 2.0},
        "user_vec_accum": np.arange(16, dtype=np.float32) / 7.0,
        "user_weight_accum": 4.75,
        "user_n_clicks": 9,
        "user_n_impressions": 140,
        "user_last_click_ts": 1573776000.0,
    }


@pytest.fixture
def item_state():
    return {
        "item_id": "N1",
        "item_category": "news",
        "item_subcategory": "politics",
        "item_category_id": 3,
        "item_subcategory_id": 12,
        "item_clicks": 41.0,
        "item_impressions": 903.0,
        "item_first_seen_ts": 1573689600.0,
        "item_title_len": 9,
        "item_abstract_len": 24,
    }


def test_vector_round_trip_is_bit_exact():
    """Packed float32, not JSON numbers: a repr round trip would put a small
    irreducible delta into the parity check for no reason."""
    vec = np.random.default_rng(0).normal(size=384).astype(np.float32)
    np.testing.assert_array_equal(decode_vector(encode_vector(vec)), vec)


def test_user_state_round_trip(user_state):
    out = decode_user_state(encode_user_state(user_state))
    assert out["user_cat_accum"] == user_state["user_cat_accum"]
    assert out["user_n_clicks"] == user_state["user_n_clicks"]
    assert out["user_weight_accum"] == user_state["user_weight_accum"]
    np.testing.assert_array_equal(out["user_vec_accum"], user_state["user_vec_accum"])


def test_user_state_round_trip_survives_bytes(user_state):
    encoded = encode_user_state(user_state).encode("utf-8")
    assert decode_user_state(encoded)["user_n_clicks"] == 9


def test_item_state_round_trip(item_state):
    assert decode_item_state(encode_item_state(item_state)) == item_state


def test_none_vector_round_trips_as_none():
    assert encode_vector(None) is None
    assert decode_vector(None) is None


def _same_item(a: dict, b: dict) -> bool:
    """Dict equality that treats NaN as equal.

    `item_first_seen_ts` is NaN for an item nobody has seen, and NaN != NaN, so
    a plain `==` on these dicts is always False.
    """
    if a.keys() != b.keys():
        return False
    for key in a:
        x, y = a[key], b[key]
        if isinstance(x, float) and isinstance(y, float) and np.isnan(x) and np.isnan(y):
            continue
        if x != y:
            return False
    return True


def test_local_store_returns_cold_defaults_for_unknown_keys():
    store = LocalFeatureStore({}, {}, {})
    assert store.get_user("nobody") == COLD_USER
    assert _same_item(store.get_items(["N404"])[0], cold_item("N404"))


def test_local_store_preserves_request_order(item_state):
    items = {f"N{i}": encode_item_state({**item_state, "item_id": f"N{i}"}) for i in range(5)}
    store = LocalFeatureStore({}, items, {})
    order = ["N3", "N0", "N4"]
    assert [s["item_id"] for s in store.get_items(order)] == order


def test_local_store_save_load_round_trip(tmp_path, user_state, item_state):
    store = LocalFeatureStore(
        {"U1": encode_user_state(user_state)},
        {"N1": encode_item_state(item_state)},
        {"t_ref": 1573776000.0},
    )
    path = tmp_path / "snap.json"
    store.save(path)
    loaded = LocalFeatureStore.load(path)
    assert loaded.get_meta()["t_ref"] == 1573776000.0
    assert loaded.get_items(["N1"])[0] == item_state
    np.testing.assert_array_equal(
        loaded.get_user("U1")["user_vec_accum"], user_state["user_vec_accum"]
    )


# -- Redis ------------------------------------------------------------------

@pytest.fixture
def redis_store(user_state, item_state):
    fakeredis = pytest.importorskip("fakeredis")
    local = LocalFeatureStore(
        {"U1": encode_user_state(user_state)},
        {f"N{i}": encode_item_state({**item_state, "item_id": f"N{i}"}) for i in range(6)},
        {"t_ref": 1573776000.0, "snapshot_ts": 1573772400.0},
    )
    store = RedisFeatureStore(fakeredis.FakeStrictRedis(decode_responses=False))
    store.load_from(local)
    return store, local


def test_redis_matches_local_exactly(redis_store, user_state):
    store, local = redis_store
    ru, lu = store.get_user("U1"), local.get_user("U1")
    np.testing.assert_array_equal(ru["user_vec_accum"], lu["user_vec_accum"])
    assert ru["user_cat_accum"] == lu["user_cat_accum"]
    assert store.get_items(["N2", "N0"]) == local.get_items(["N2", "N0"])
    assert store.get_meta() == local.get_meta()


def test_redis_mget_preserves_order_and_fills_gaps(redis_store):
    store, _ = redis_store
    got = store.get_items(["N4", "MISSING", "N1"])
    assert [s["item_id"] for s in got] == ["N4", "MISSING", "N1"]
    assert _same_item(got[1], cold_item("MISSING"))


def test_redis_unknown_user_is_cold(redis_store):
    store, _ = redis_store
    assert store.get_user("nobody") == COLD_USER


def test_redis_empty_item_list_is_a_no_op(redis_store):
    store, _ = redis_store
    assert store.get_items([]) == []
