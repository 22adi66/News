"""Latency accounting for the serving path.

Percentiles are computed from retained samples rather than a streaming
estimator. At the volumes this service handles in a benchmark run the memory is
irrelevant, and an exact p99 is worth more than an approximate one when the
number is going to be quoted.

The reservoir is capped so a long-running process cannot grow without bound;
past the cap it switches to uniform reservoir sampling, which keeps the
percentile unbiased instead of silently reporting only the most recent window.
"""

from __future__ import annotations

import random
import threading
from dataclasses import dataclass, asdict

import numpy as np

DEFAULT_CAPACITY = 200_000


def percentiles(samples: np.ndarray, qs: tuple[float, ...] = (50, 90, 95, 99, 99.9)) -> dict[str, float]:
    if samples.size == 0:
        return {f"p{q:g}": float("nan") for q in qs}
    # "lower" rather than linear interpolation: a reported p99 should be a
    # latency that was actually observed, not an average of two neighbours.
    values = np.percentile(samples, qs, method="lower")
    return {f"p{q:g}": float(v) for q, v in zip(qs, np.atleast_1d(values))}


@dataclass
class LatencySummary:
    count: int
    mean_ms: float
    p50_ms: float
    p90_ms: float
    p95_ms: float
    p99_ms: float
    p999_ms: float
    max_ms: float

    def as_dict(self) -> dict[str, float]:
        return asdict(self)

    def summary(self) -> str:
        return (
            f"n={self.count} mean={self.mean_ms:.2f}ms p50={self.p50_ms:.2f} "
            f"p95={self.p95_ms:.2f} p99={self.p99_ms:.2f} max={self.max_ms:.2f}"
        )


def summarise_latencies(samples: np.ndarray | list[float]) -> LatencySummary:
    arr = np.asarray(samples, dtype=np.float64)
    if arr.size == 0:
        nan = float("nan")
        return LatencySummary(0, nan, nan, nan, nan, nan, nan, nan)
    p = percentiles(arr)
    return LatencySummary(
        count=int(arr.size),
        mean_ms=float(arr.mean()),
        p50_ms=p["p50"],
        p90_ms=p["p90"],
        p95_ms=p["p95"],
        p99_ms=p["p99"],
        p999_ms=p["p99.9"],
        max_ms=float(arr.max()),
    )


class LatencyRecorder:
    """Thread-safe latency reservoir with a candidate-count breakdown."""

    def __init__(self, capacity: int = DEFAULT_CAPACITY, seed: int = 17):
        self._capacity = capacity
        self._samples: list[float] = []
        self._candidates: list[int] = []
        self._seen = 0
        self._lock = threading.Lock()
        self._rng = random.Random(seed)

    def record(self, elapsed_ms: float, n_candidates: int = 0) -> None:
        with self._lock:
            self._seen += 1
            if len(self._samples) < self._capacity:
                self._samples.append(elapsed_ms)
                self._candidates.append(n_candidates)
                return
            j = self._rng.randrange(self._seen)
            if j < self._capacity:
                self._samples[j] = elapsed_ms
                self._candidates[j] = n_candidates

    def snapshot(self) -> dict:
        with self._lock:
            samples = np.asarray(self._samples, dtype=np.float64)
            candidates = np.asarray(self._candidates, dtype=np.float64)
            seen = self._seen
        out = summarise_latencies(samples).as_dict()
        out["requests_total"] = seen
        out["mean_candidates"] = float(candidates.mean()) if candidates.size else 0.0
        return out

    def reset(self) -> None:
        with self._lock:
            self._samples.clear()
            self._candidates.clear()
            self._seen = 0
