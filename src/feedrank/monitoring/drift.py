"""Feature drift via Population Stability Index.

PSI over a feature's binned distribution::

    PSI = sum_b (actual_b - expected_b) * ln(actual_b / expected_b)

Conventional reading: < 0.1 stable, 0.1-0.25 moderate shift, > 0.25 significant.
Those thresholds are industry convention, not a test with a false-positive
rate, so they are reported as bands rather than as pass/fail.

Two details that decide whether the number means anything:

* **Bin edges come from the reference window only** (quantiles of the training
  distribution) and are then applied unchanged to the live window. Re-binning
  each window by its own quantiles measures nothing -- every window looks
  identical by construction.
* **Empty bins are floored** at a small epsilon. Without that, one unseen bin
  sends a term to infinity and a single rare value swamps the statistic.
"""

from __future__ import annotations

from dataclasses import dataclass, asdict

import numpy as np
import pandas as pd

EPS = 1e-6


def _bin_edges(reference: np.ndarray, bins: int) -> np.ndarray:
    """Bin edges derived from the reference distribution only.

    Two regimes, because one rule does not cover both:

    * **Low cardinality** (indicator flags, small integer codes): split between
      the observed values. Quantile edges on a 0/1 flag collapse to a single
      distinct value, leaving one bin -- and a one-bin PSI is identically zero
      no matter how far the rate moves. That is not a stable feature, it is a
      blind monitor, and it is how ``is_cold_item`` shifting 0.37 -> 0.21 got
      reported as PSI 0.0000 before this branch existed.
    * **Continuous**: quantile edges, deduplicated. Many ranking features are
      zero-inflated (a cold user's affinities are all exactly 0), so duplicate
      edges are expected; dropping them leaves fewer, wider bins, which is
      honest -- the alternative is adjacent bins that can only ever be empty.
    """
    finite = reference[np.isfinite(reference)]
    if finite.size == 0:
        return np.array([-np.inf, np.inf])

    unique = np.unique(finite)
    if unique.size <= bins:
        if unique.size == 1:
            edges = np.array([unique[0] - 0.5, unique[0] + 0.5])
        else:
            midpoints = (unique[:-1] + unique[1:]) / 2.0
            edges = np.concatenate([[unique[0] - 1.0], midpoints, [unique[-1] + 1.0]])
    else:
        qs = np.linspace(0, 100, bins + 1)
        edges = np.unique(np.percentile(finite, qs))
        if edges.size < 2:
            edges = np.array([edges[0] - 0.5, edges[0] + 0.5])

    edges = edges.astype(np.float64)
    edges[0], edges[-1] = -np.inf, np.inf
    return edges


def population_stability_index(
    reference: np.ndarray, current: np.ndarray, bins: int = 10
) -> tuple[float, np.ndarray, np.ndarray, np.ndarray]:
    """Return (psi, edges, reference shares, current shares)."""
    reference = np.asarray(reference, dtype=np.float64)
    current = np.asarray(current, dtype=np.float64)
    reference = reference[np.isfinite(reference)]
    current = current[np.isfinite(current)]
    if reference.size == 0 or current.size == 0:
        return float("nan"), np.array([]), np.array([]), np.array([])

    edges = _bin_edges(reference, bins)
    ref_counts, _ = np.histogram(reference, bins=edges)
    cur_counts, _ = np.histogram(current, bins=edges)

    ref_share = np.maximum(ref_counts / max(ref_counts.sum(), 1), EPS)
    cur_share = np.maximum(cur_counts / max(cur_counts.sum(), 1), EPS)
    psi = float(np.sum((cur_share - ref_share) * np.log(cur_share / ref_share)))
    return psi, edges, ref_share, cur_share


def band(psi: float) -> str:
    if not np.isfinite(psi):
        return "unknown"
    if psi < 0.10:
        return "stable"
    if psi < 0.25:
        return "moderate"
    return "significant"


@dataclass
class FeatureDrift:
    feature: str
    psi: float
    band: str
    ref_mean: float
    cur_mean: float
    ref_std: float
    cur_std: float

    def as_dict(self) -> dict:
        return asdict(self)


@dataclass
class DriftReport:
    features: list[FeatureDrift]
    n_reference: int
    n_current: int

    def as_dict(self) -> dict:
        return {
            "n_reference": self.n_reference,
            "n_current": self.n_current,
            "features": [f.as_dict() for f in self.features],
            "n_significant": sum(1 for f in self.features if f.band == "significant"),
            "n_moderate": sum(1 for f in self.features if f.band == "moderate"),
        }

    def top(self, n: int = 10) -> list[FeatureDrift]:
        return sorted(
            self.features,
            key=lambda f: (-f.psi if np.isfinite(f.psi) else 0.0),
        )[:n]

    def summary(self) -> str:
        lines = [
            f"PSI over {len(self.features)} features "
            f"(reference n={self.n_reference:,}, current n={self.n_current:,})",
            f"{'feature':<32} {'PSI':>8}  {'band':<12} {'ref mean':>10} {'cur mean':>10}",
        ]
        for f in self.top(len(self.features)):
            lines.append(
                f"{f.feature:<32} {f.psi:>8.4f}  {f.band:<12} {f.ref_mean:>10.4f} {f.cur_mean:>10.4f}"
            )
        return "\n".join(lines)


def psi_report(
    reference: pd.DataFrame, current: pd.DataFrame, features: list[str], bins: int = 10
) -> DriftReport:
    """PSI for each named feature, reference vs current."""
    out: list[FeatureDrift] = []
    for name in features:
        if name not in reference.columns or name not in current.columns:
            continue
        ref = reference[name].to_numpy(dtype=np.float64)
        cur = current[name].to_numpy(dtype=np.float64)
        psi, _, _, _ = population_stability_index(ref, cur, bins=bins)
        out.append(
            FeatureDrift(
                feature=name,
                psi=psi,
                band=band(psi),
                ref_mean=float(np.nanmean(ref)) if ref.size else float("nan"),
                cur_mean=float(np.nanmean(cur)) if cur.size else float("nan"),
                ref_std=float(np.nanstd(ref)) if ref.size else float("nan"),
                cur_std=float(np.nanstd(cur)) if cur.size else float("nan"),
            )
        )
    return DriftReport(features=out, n_reference=len(reference), n_current=len(current))
