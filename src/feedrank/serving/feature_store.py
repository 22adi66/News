"""Online feature store: the state the Spark job computed, keyed for reads.

Two backends behind one interface. Redis is the real one. ``LocalFeatureStore``
holds the identical payloads in a dict so the service, the tests, and the
parity checker can run without a Redis server -- it is the same *bytes*, only
a different transport, which keeps the fallback honest: a bug in the encoding
shows up in both.

Encoding note: user vectors are float32 packed with ``tobytes`` and
base64-wrapped, not JSON number lists. A 384-dim vector is 2.1 KB packed
against roughly 8 KB as JSON text, and the packed form round-trips exactly
whereas JSON floats depend on repr precision -- which would put a small,
irreducible delta into the parity check for no reason.
"""

from __future__ import annotations

import base64
import json
import logging
from pathlib import Path
from typing import Any, Iterable, Protocol

import numpy as np

log = logging.getLogger(__name__)

USER_KEY = "fr:u:{}"
ITEM_KEY = "fr:i:{}"
META_KEY = "fr:meta"


# ---------------------------------------------------------------------------
# Encoding
# ---------------------------------------------------------------------------

def encode_vector(vec: Iterable[float] | np.ndarray | None) -> str | None:
    if vec is None:
        return None
    arr = np.asarray(vec, dtype=np.float32)
    return base64.b64encode(arr.tobytes()).decode("ascii")


def decode_vector(blob: str | None) -> np.ndarray | None:
    if not blob:
        return None
    return np.frombuffer(base64.b64decode(blob), dtype=np.float32)


def encode_user_state(state: dict[str, Any]) -> str:
    payload = dict(state)
    payload["user_vec_accum"] = encode_vector(state.get("user_vec_accum"))
    return json.dumps(payload, separators=(",", ":"))


def decode_user_state(blob: str | bytes | None) -> dict[str, Any] | None:
    if blob is None:
        return None
    if isinstance(blob, bytes):
        blob = blob.decode("utf-8")
    payload = json.loads(blob)
    payload["user_vec_accum"] = decode_vector(payload.get("user_vec_accum"))
    return payload


def encode_item_state(state: dict[str, Any]) -> str:
    return json.dumps(state, separators=(",", ":"))


def decode_item_state(blob: str | bytes | None) -> dict[str, Any] | None:
    if blob is None:
        return None
    if isinstance(blob, bytes):
        blob = blob.decode("utf-8")
    return json.loads(blob)


# The state handed back for a user with no history. Serving must produce a
# score for an unknown user rather than erroring, and these are exactly the
# values the training pipeline assigned to a user's first-ever impression.
COLD_USER: dict[str, Any] = {
    "user_cat_accum": {},
    "user_subcat_accum": {},
    "user_vec_accum": None,
    "user_weight_accum": 0.0,
    "user_n_clicks": 0,
    "user_n_impressions": 0,
    "user_last_click_ts": float("nan"),
}


def cold_item(item_id: str) -> dict[str, Any]:
    return {
        "item_id": item_id,
        "item_category": "unknown",
        "item_subcategory": "unknown",
        "item_category_id": 0,
        "item_subcategory_id": 0,
        "item_clicks": 0.0,
        "item_impressions": 0.0,
        "item_first_seen_ts": float("nan"),
        "item_title_len": 0,
        "item_abstract_len": 0,
    }


# ---------------------------------------------------------------------------
# Interface
# ---------------------------------------------------------------------------

class FeatureStore(Protocol):
    backend: str

    def get_user(self, user_id: str) -> dict[str, Any]: ...
    def get_items(self, item_ids: list[str]) -> list[dict[str, Any]]: ...
    def get_meta(self) -> dict[str, Any]: ...


class LocalFeatureStore:
    """In-process store holding the same encoded payloads Redis would."""

    backend = "local"

    def __init__(self, users: dict[str, str], items: dict[str, str], meta: dict[str, Any]):
        self._users = users
        self._items = items
        self._meta = meta

    def get_user(self, user_id: str) -> dict[str, Any]:
        return decode_user_state(self._users.get(user_id)) or dict(COLD_USER)

    def get_items(self, item_ids: list[str]) -> list[dict[str, Any]]:
        return [decode_item_state(self._items.get(i)) or cold_item(i) for i in item_ids]

    def get_meta(self) -> dict[str, Any]:
        return dict(self._meta)

    # -- persistence --------------------------------------------------------

    def save(self, path: Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps({"users": self._users, "items": self._items, "meta": self._meta}),
            encoding="utf-8",
        )

    @classmethod
    def load(cls, path: Path) -> "LocalFeatureStore":
        blob = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(blob["users"], blob["items"], blob.get("meta", {}))

    @property
    def n_users(self) -> int:
        return len(self._users)

    @property
    def n_items(self) -> int:
        return len(self._items)


class RedisFeatureStore:
    """Redis-backed store. Item lookups are a single MGET, not N round trips."""

    backend = "redis"

    def __init__(self, client):
        self._r = client

    @classmethod
    def connect(cls, url: str, *, socket_timeout: float = 0.25) -> "RedisFeatureStore":
        import redis

        client = redis.Redis.from_url(
            url, socket_timeout=socket_timeout, socket_connect_timeout=socket_timeout,
            decode_responses=False,
        )
        client.ping()
        return cls(client)

    def get_user(self, user_id: str) -> dict[str, Any]:
        return decode_user_state(self._r.get(USER_KEY.format(user_id))) or dict(COLD_USER)

    def get_items(self, item_ids: list[str]) -> list[dict[str, Any]]:
        if not item_ids:
            return []
        blobs = self._r.mget([ITEM_KEY.format(i) for i in item_ids])
        return [decode_item_state(b) or cold_item(i) for b, i in zip(blobs, item_ids)]

    def get_meta(self) -> dict[str, Any]:
        raw = self._r.get(META_KEY)
        return json.loads(raw) if raw else {}

    # -- population ---------------------------------------------------------

    def load_from(self, local: LocalFeatureStore, *, batch: int = 5000) -> None:
        """Copy a local snapshot into Redis, pipelined."""
        pipe = self._r.pipeline(transaction=False)
        n = 0
        for key_fmt, source in ((USER_KEY, local._users), (ITEM_KEY, local._items)):
            for key, blob in source.items():
                pipe.set(key_fmt.format(key), blob)
                n += 1
                if n % batch == 0:
                    pipe.execute()
                    pipe = self._r.pipeline(transaction=False)
        pipe.set(META_KEY, json.dumps(local.get_meta()))
        pipe.execute()
        log.info("loaded %d keys into redis", n + 1)


def open_store(cfg, snapshot: Path | None = None) -> FeatureStore:
    """Prefer Redis; fall back to the local snapshot when it is unreachable."""
    try:
        store = RedisFeatureStore.connect(cfg.serving.redis_url)
        if store.get_meta():
            log.info("using redis feature store at %s", cfg.serving.redis_url)
            return store
        log.warning("redis reachable but empty -- run scripts/load_redis.py")
    except Exception as exc:  # noqa: BLE001 - connection problems are expected
        log.warning("redis unavailable (%s)", exc)

    if not cfg.serving.allow_local_store:
        raise RuntimeError("redis unavailable and allow_local_store is disabled")
    path = snapshot or (cfg.paths.artifacts / "feature_snapshot.json")
    if not Path(path).exists():
        raise FileNotFoundError(
            f"no feature snapshot at {path} -- run `python scripts/build_features.py` first"
        )
    log.info("using local feature store snapshot at %s", path)
    return LocalFeatureStore.load(path)
