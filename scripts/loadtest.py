"""Closed-loop load test against /rank; reports the real latency distribution.

    python scripts/loadtest.py --requests 3000 --concurrency 16

Notes on the method, since a p99 is only meaningful with one:

* Latency is measured **client side**, wall clock around the HTTP call, so it
  includes serialisation and transport rather than only the handler's own view.
* The first `--warmup` requests are discarded. The first calls through a fresh
  process pay for lazy imports, the first BLAS thread pool, and page faults on
  the model, and folding those into a p99 makes it a startup metric.
* Requests are issued at a fixed concurrency, so this measures latency under
  that load level, not open-loop latency under a fixed arrival rate. At
  saturation a closed loop under-reports queueing delay; the accompanying
  throughput number is what shows whether the level was near saturation.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import random
import time

import numpy as np

import _bootstrap  # noqa: F401
from _bootstrap import setup_logging

from feedrank.config import load_config
from feedrank.monitoring.latency import summarise_latencies
from feedrank.serving.feature_store import LocalFeatureStore

log = logging.getLogger("loadtest")


async def worker(client, url, payloads, idx, results, errors, lock):
    while True:
        async with lock:
            if not idx:
                return
            i = idx.pop()
        t0 = time.perf_counter()
        try:
            r = await client.post(url, json=payloads[i % len(payloads)])
            r.raise_for_status()
            body = r.json()
        except Exception as exc:  # noqa: BLE001
            errors.append(str(exc))
            continue
        results.append(((time.perf_counter() - t0) * 1e3, body))


async def run(url: str, payloads: list[dict], n: int, concurrency: int, timeout: float):
    import httpx

    limits = httpx.Limits(max_connections=concurrency, max_keepalive_connections=concurrency)
    results: list[tuple[float, dict]] = []
    errors: list[str] = []
    idx = list(range(n))
    random.shuffle(idx)
    lock = asyncio.Lock()
    async with httpx.AsyncClient(limits=limits, timeout=timeout) as client:
        t0 = time.perf_counter()
        await asyncio.gather(
            *(worker(client, url, payloads, idx, results, errors, lock) for _ in range(concurrency))
        )
        wall = time.perf_counter() - t0
    return results, errors, wall


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--url", default=None)
    p.add_argument("--requests", type=int, default=3000)
    p.add_argument("--concurrency", type=int, default=16)
    p.add_argument("--warmup", type=int, default=200)
    p.add_argument("--candidates", type=int, default=200,
                   help="Slate size per request. 0 = let the service retrieve with FAISS.")
    p.add_argument("--timeout", type=float, default=30.0)
    p.add_argument("--users", type=int, default=500)
    p.add_argument("--label", default=None,
                   help="Write reports/latency_<label>.json as well, so a sweep of "
                        "configurations does not overwrite itself.")
    p.add_argument("--workers", type=int, default=1,
                   help="Recorded in the report only; start the server separately.")
    args = p.parse_args()

    setup_logging()
    cfg = load_config()
    base = args.url or f"http://{cfg.serving.host}:{cfg.serving.port}"
    url = f"{base.rstrip('/')}/rank"

    import httpx

    try:
        health = httpx.get(f"{base}/healthz", timeout=10.0).json()
    except Exception as exc:  # noqa: BLE001
        raise SystemExit(f"service not reachable at {base}: {exc}") from exc
    log.info("service: %s", health)

    snapshot = LocalFeatureStore.load(cfg.paths.artifacts / "feature_snapshot.json")
    meta = snapshot.get_meta()
    rng = random.Random(cfg.seed)
    users = rng.sample(list(snapshot._users), min(args.users, snapshot.n_users))
    items = list(snapshot._items)

    payloads = []
    for u in users:
        payload: dict = {"user_id": u, "request_ts": float(meta["snapshot_ts"]), "k": cfg.serving.return_k}
        if args.candidates > 0:
            payload["candidate_ids"] = rng.sample(items, min(args.candidates, len(items)))
        payloads.append(payload)

    total = args.requests + args.warmup
    log.info(
        "firing %d requests (%d warmup) at concurrency %d, %s candidates/request",
        total, args.warmup, args.concurrency,
        args.candidates if args.candidates > 0 else "FAISS-retrieved",
    )

    results, errors, wall = asyncio.run(
        run(url, payloads, total, args.concurrency, args.timeout)
    )
    if errors:
        log.warning("%d requests failed; first: %s", len(errors), errors[0])
    if len(results) <= args.warmup:
        raise SystemExit("not enough successful requests to report a distribution")

    measured = results[args.warmup:]
    latencies = np.array([r[0] for r in measured], dtype=np.float64)
    summary = summarise_latencies(latencies)

    # Server-side stage breakdown, averaged over the measured requests.
    stages: dict[str, list[float]] = {}
    n_candidates: list[int] = []
    for _, body in measured:
        for k, v in body.get("timings_ms", {}).items():
            stages.setdefault(k, []).append(float(v))
        n_candidates.append(int(body.get("n_candidates", 0)))
    stage_summary = {
        k: {"mean_ms": round(float(np.mean(v)), 3), "p99_ms": round(float(np.percentile(v, 99)), 3)}
        for k, v in sorted(stages.items())
    }

    throughput = len(results) / wall
    print()
    print(f"client-side latency over {summary.count} requests "
          f"(concurrency {args.concurrency}, {int(np.mean(n_candidates))} candidates/request)")
    print(f"  mean {summary.mean_ms:7.2f} ms")
    for name, value in (
        ("p50", summary.p50_ms), ("p90", summary.p90_ms), ("p95", summary.p95_ms),
        ("p99", summary.p99_ms), ("p99.9", summary.p999_ms), ("max", summary.max_ms),
    ):
        print(f"  {name:<5}{value:8.2f} ms")
    print(f"  throughput {throughput:,.0f} req/s over {wall:.1f}s wall")
    print()
    print("server-side stage breakdown (mean / p99 ms):")
    for k, v in stage_summary.items():
        print(f"  {k:<12} {v['mean_ms']:7.3f} / {v['p99_ms']:7.3f}")

    report = {
        "url": url,
        "label": args.label,
        "service": health,
        "server_workers": args.workers,
        "requests_measured": summary.count,
        "requests_warmup": args.warmup,
        "concurrency": args.concurrency,
        "candidates_per_request": int(np.mean(n_candidates)) if n_candidates else 0,
        "errors": len(errors),
        "wall_seconds": round(wall, 2),
        "throughput_rps": round(throughput, 1),
        "client_latency_ms": summary.as_dict(),
        "server_stages_ms": stage_summary,
    }
    out = cfg.paths.reports / "latency.json"
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    log.info("wrote %s", out)
    if args.label:
        labelled = cfg.paths.reports / f"latency_{args.label}.json"
        labelled.write_text(json.dumps(report, indent=2), encoding="utf-8")
        log.info("wrote %s", labelled)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
