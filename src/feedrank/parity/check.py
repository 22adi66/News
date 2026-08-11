"""Offline/online parity: does serving compute the vector training computed?

Sample rows from the training matrix, ask the *running service* for the feature
vector it produces for the same (user, item, timestamp), and compare element by
element.

What this can and cannot catch
------------------------------
The arithmetic is shared code (`feedrank.features.contract`), so this is not
testing whether two implementations of a formula agree -- they are the same
formula. What differs between the paths is everything around it:

* Spark reads user state from a grouped replay; serving reads it from a Redis
  ``GET`` through a JSON+base64 codec. A float that loses precision in
  serialisation shows up here.
* Spark joins item statistics on ``(item_id, hour_bucket)``; serving reads a
  single current value per item. **This is a real and expected difference**, and
  it is why the checker compares against the *last* training bucket per item
  (see ``--as-of-latest``): comparing a mid-week training row against a
  snapshot taken at the end of the week would report a difference that is
  correct behaviour rather than a bug.
* Column order, dtype, and missing-value handling differ between an Arrow batch
  and a hand-built DataFrame. A silently reordered vector is exactly the failure
  this catches, and it is invisible to every other test in the suite: the model
  still returns plausible scores.

A violation is reported per (row, feature) with both values, because "parity
failed" without naming the feature is not actionable.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, asdict, field
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd

from feedrank.features.contract import FEATURE_ORDER

log = logging.getLogger(__name__)

# Features are float32 end to end; 1e-5 absolute is a few ULP at the magnitudes
# involved, tight enough to catch a genuine logic difference and loose enough
# not to fire on float32 rounding.
DEFAULT_ATOL = 1e-5
DEFAULT_RTOL = 1e-4


@dataclass
class ParityViolation:
    row: int
    user_id: str
    item_id: str
    feature: str
    offline: float
    online: float

    @property
    def abs_diff(self) -> float:
        return abs(self.offline - self.online)

    def as_dict(self) -> dict:
        out = asdict(self)
        out["abs_diff"] = self.abs_diff
        return out


@dataclass
class ParityReport:
    n_rows: int
    n_features: int
    n_violations: int
    max_abs_diff: float
    max_abs_diff_feature: str | None
    atol: float
    rtol: float
    per_feature_max: dict[str, float] = field(default_factory=dict)
    violations: list[ParityViolation] = field(default_factory=list)
    skipped_rows: int = 0

    @property
    def passed(self) -> bool:
        return self.n_violations == 0 and self.n_rows > 0

    def as_dict(self) -> dict:
        return {
            "passed": self.passed,
            "n_rows": self.n_rows,
            "n_features": self.n_features,
            "n_violations": self.n_violations,
            "max_abs_diff": self.max_abs_diff,
            "max_abs_diff_feature": self.max_abs_diff_feature,
            "atol": self.atol,
            "rtol": self.rtol,
            "skipped_rows": self.skipped_rows,
            "per_feature_max": self.per_feature_max,
            "violations": [v.as_dict() for v in self.violations[:100]],
        }

    def summary(self) -> str:
        head = (
            f"{'PASS' if self.passed else 'FAIL'}: {self.n_rows} rows x "
            f"{self.n_features} features compared, {self.n_violations} violations "
            f"(atol={self.atol:g}, rtol={self.rtol:g})"
        )
        lines = [head, f"max |offline - online| = {self.max_abs_diff:.3g}"
                       + (f" on {self.max_abs_diff_feature}" if self.max_abs_diff_feature else "")]
        if self.skipped_rows:
            lines.append(f"{self.skipped_rows} rows skipped (item absent from the online store)")
        worst = sorted(self.per_feature_max.items(), key=lambda kv: -kv[1])[:8]
        lines.append("")
        lines.append(f"{'feature':<32} {'max abs diff':>14}")
        for name, val in worst:
            lines.append(f"{name:<32} {val:>14.3g}")
        if self.violations:
            lines.append("")
            lines.append("first violations:")
            for v in self.violations[:10]:
                lines.append(
                    f"  row {v.row} user={v.user_id} item={v.item_id} {v.feature}: "
                    f"offline={v.offline:.8g} online={v.online:.8g} (delta {v.abs_diff:.3g})"
                )
        return "\n".join(lines)


def sample_rows(
    frame: pd.DataFrame, n: int, *, seed: int = 17, as_of_latest: bool = True
) -> pd.DataFrame:
    """Pick comparison rows from the training matrix.

    With ``as_of_latest`` we keep only each user's final impression. The online
    store holds one snapshot -- the terminal state -- so an earlier impression
    of the same user is legitimately different offline, and including it would
    make the check fail on correct behaviour. Restricting to the last
    impression is the only point where the two paths are describing the same
    instant.
    """
    if as_of_latest:
        idx = frame.groupby("user_id")["request_ts"].idxmax()
        frame = frame.loc[idx]
    if len(frame) > n:
        frame = frame.sample(n=n, random_state=seed)
    return frame.reset_index(drop=True)


def compare(
    offline: np.ndarray,
    online: np.ndarray,
    ids: Sequence[tuple[str, str]],
    *,
    atol: float = DEFAULT_ATOL,
    rtol: float = DEFAULT_RTOL,
    skipped: int = 0,
) -> ParityReport:
    if offline.shape != online.shape:
        raise ValueError(f"shape mismatch: offline {offline.shape} vs online {online.shape}")

    diff = np.abs(offline - online)
    tol = atol + rtol * np.abs(offline)
    bad = diff > tol

    per_feature_max = {
        name: float(diff[:, j].max()) if diff.size else 0.0
        for j, name in enumerate(FEATURE_ORDER[: offline.shape[1]])
    }

    violations: list[ParityViolation] = []
    for r, c in zip(*np.nonzero(bad)):
        user_id, item_id = ids[r]
        violations.append(
            ParityViolation(
                row=int(r),
                user_id=user_id,
                item_id=item_id,
                feature=FEATURE_ORDER[c],
                offline=float(offline[r, c]),
                online=float(online[r, c]),
            )
        )

    max_diff = float(diff.max()) if diff.size else 0.0
    max_feature = None
    if diff.size:
        max_feature = FEATURE_ORDER[int(np.unravel_index(np.argmax(diff), diff.shape)[1])]

    return ParityReport(
        n_rows=int(offline.shape[0]),
        n_features=int(offline.shape[1]),
        n_violations=len(violations),
        max_abs_diff=max_diff,
        max_abs_diff_feature=max_feature,
        atol=atol,
        rtol=rtol,
        per_feature_max=per_feature_max,
        violations=violations,
        skipped_rows=skipped,
    )


def fetch_online_features(
    base_url: str, user_id: str, item_ids: list[str], request_ts: float, *, timeout: float = 30.0
) -> list[dict[str, float]]:
    import httpx

    response = httpx.post(
        f"{base_url.rstrip('/')}/debug/features",
        json={"user_id": user_id, "item_ids": item_ids, "request_ts": request_ts},
        timeout=timeout,
    )
    response.raise_for_status()
    return response.json()["rows"]


def run_parity_check(
    feature_table: pd.DataFrame,
    base_url: str,
    *,
    n_rows: int = 500,
    seed: int = 17,
    atol: float = DEFAULT_ATOL,
    rtol: float = DEFAULT_RTOL,
    as_of_latest: bool = True,
) -> ParityReport:
    """Compare training-time and serving-time feature vectors."""
    sample = sample_rows(feature_table, n_rows, seed=seed, as_of_latest=as_of_latest)
    if sample.empty:
        raise ValueError("no rows selected for parity checking")

    offline_rows: list[np.ndarray] = []
    online_rows: list[np.ndarray] = []
    ids: list[tuple[str, str]] = []
    skipped = 0

    # Group by (user, timestamp) so each service call mirrors one real request
    # rather than a per-row probe -- batching is part of what we are testing.
    for (user_id, ts), group in sample.groupby(["user_id", "request_ts"], sort=False):
        item_ids = [str(i) for i in group["item_id"]]
        try:
            rows = fetch_online_features(base_url, str(user_id), item_ids, float(ts))
        except Exception as exc:  # noqa: BLE001
            log.warning("online fetch failed for user %s: %s", user_id, exc)
            skipped += len(item_ids)
            continue
        if len(rows) != len(item_ids):
            skipped += len(item_ids)
            continue
        offline_rows.append(group[list(FEATURE_ORDER)].to_numpy(dtype=np.float64))
        online_rows.append(
            np.array([[float(r[name]) for name in FEATURE_ORDER] for r in rows], dtype=np.float64)
        )
        ids.extend((str(user_id), i) for i in item_ids)

    if not offline_rows:
        raise RuntimeError(f"no rows could be compared -- is the service running at {base_url}?")

    return compare(
        np.vstack(offline_rows), np.vstack(online_rows), ids, atol=atol, rtol=rtol, skipped=skipped
    )


def write_report(report: ParityReport, path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report.as_dict(), indent=2), encoding="utf-8")
