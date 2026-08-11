"""Load the feature snapshot into Redis.

    python scripts/load_redis.py

Optional: the service falls back to the in-process snapshot when Redis is
unreachable. Running with Redis is what makes the item-state fetch a real
network MGET, so the latency numbers include it.
"""

from __future__ import annotations

import argparse
import logging
import time

import _bootstrap  # noqa: F401
from _bootstrap import setup_logging

from feedrank.config import load_config
from feedrank.serving.feature_store import LocalFeatureStore, RedisFeatureStore

log = logging.getLogger("load_redis")


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--redis-url", default=None)
    args = p.parse_args()

    setup_logging()
    cfg = load_config()
    url = args.redis_url or cfg.serving.redis_url

    snap_path = cfg.paths.artifacts / "feature_snapshot.json"
    if not snap_path.exists():
        raise SystemExit(f"no snapshot at {snap_path} -- run scripts/build_features.py first")

    local = LocalFeatureStore.load(snap_path)
    log.info("snapshot has %s users, %s items", f"{local.n_users:,}", f"{local.n_items:,}")

    try:
        store = RedisFeatureStore.connect(url, socket_timeout=5.0)
    except Exception as exc:  # noqa: BLE001
        raise SystemExit(
            f"cannot reach Redis at {url} ({exc}).\n"
            f"Start one with:  docker run -p 6379:6379 --rm redis:7-alpine"
        ) from exc

    t0 = time.perf_counter()
    store.load_from(local)
    log.info("loaded in %.1fs", time.perf_counter() - t0)

    # Prove the round trip rather than trusting the writes.
    probe_user = next(iter(local._users))
    probe_item = next(iter(local._items))
    assert store.get_user(probe_user)["user_n_clicks"] == local.get_user(probe_user)["user_n_clicks"]
    assert store.get_items([probe_item])[0] == local.get_items([probe_item])[0]
    log.info("verified round trip for user %s / item %s", probe_user, probe_item)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
