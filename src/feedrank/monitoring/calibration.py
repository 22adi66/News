"""Probability calibration: Brier score, ECE, and the reliability curve.

A ranker that orders well can still be badly calibrated, and for a feed that
matters as soon as the score is used for anything other than a single sort --
blending against another objective, applying a threshold, pacing, or bidding.
AUC is invariant to any monotone transform of the score, so it cannot detect
this at all. That is the reason to track calibration separately rather than
assuming a good AUC implies usable probabilities.

The Brier score decomposes as ``reliability - resolution + uncertainty``; the
first two are reported alongside it because the raw number is dominated by the
base rate on a ~4% CTR dataset and looks excellent no matter what the model
does.
"""

from __future__ import annotations

from dataclasses import dataclass, asdict, field

import numpy as np


@dataclass
class CalibrationBin:
    lower: float
    upper: float
    count: int
    mean_predicted: float
    observed_rate: float

    def as_dict(self) -> dict:
        return asdict(self)


@dataclass
class CalibrationReport:
    brier: float
    reliability: float
    resolution: float
    uncertainty: float
    ece: float
    mce: float
    mean_predicted: float
    observed_rate: float
    bins: list[CalibrationBin] = field(default_factory=list)

    def as_dict(self) -> dict:
        out = asdict(self)
        out["bins"] = [b.as_dict() for b in self.bins]
        return out

    @property
    def skill_score(self) -> float:
        """Brier skill vs. always predicting the base rate. >0 beats the prior."""
        if self.uncertainty <= 0:
            return float("nan")
        return 1.0 - self.brier / self.uncertainty

    def summary(self) -> str:
        lines = [
            f"Brier {self.brier:.5f} (skill vs base rate {self.skill_score:+.4f}) | "
            f"ECE {self.ece:.4f} | MCE {self.mce:.4f}",
            f"mean predicted {self.mean_predicted:.4f} vs observed {self.observed_rate:.4f}",
            f"reliability {self.reliability:.6f} | resolution {self.resolution:.6f} | "
            f"uncertainty {self.uncertainty:.6f}",
            "",
            f"{'bin':>18} {'n':>9} {'predicted':>11} {'observed':>10}",
        ]
        for b in self.bins:
            if b.count == 0:
                continue
            lines.append(
                f"[{b.lower:.4f},{b.upper:.4f}) {b.count:>9,} "
                f"{b.mean_predicted:>11.4f} {b.observed_rate:>10.4f}"
            )
        return "\n".join(lines)


def calibration_report(
    labels: np.ndarray, scores: np.ndarray, *, bins: int = 15, strategy: str = "quantile"
) -> CalibrationReport:
    """Reliability of ``scores`` as probabilities of ``labels``.

    ``strategy="quantile"`` puts equal counts in each bin. On a feed the score
    distribution is heavily massed near zero, so uniform-width bins leave the
    top bins with a handful of rows each and an observed rate that is mostly
    sampling noise.
    """
    labels = np.asarray(labels, dtype=np.float64).ravel()
    scores = np.asarray(scores, dtype=np.float64).ravel()
    ok = np.isfinite(labels) & np.isfinite(scores)
    labels, scores = labels[ok], scores[ok]
    if labels.size == 0:
        raise ValueError("no finite (label, score) pairs to calibrate")

    base = float(labels.mean())
    brier = float(np.mean((scores - labels) ** 2))
    uncertainty = base * (1.0 - base)

    if strategy == "quantile":
        edges = np.unique(np.percentile(scores, np.linspace(0, 100, bins + 1)))
        if edges.size < 2:
            edges = np.array([scores.min(), scores.min() + 1e-9])
    else:
        edges = np.linspace(scores.min(), scores.max(), bins + 1)
    edges = edges.astype(np.float64)
    edges[0] = min(edges[0], scores.min())
    edges[-1] = max(edges[-1], scores.max()) + 1e-12

    idx = np.clip(np.digitize(scores, edges[1:-1], right=False), 0, edges.size - 2)

    out_bins: list[CalibrationBin] = []
    reliability = 0.0
    resolution = 0.0
    ece = 0.0
    mce = 0.0
    n = labels.size

    for b in range(edges.size - 1):
        mask = idx == b
        count = int(mask.sum())
        if count == 0:
            out_bins.append(CalibrationBin(float(edges[b]), float(edges[b + 1]), 0, float("nan"), float("nan")))
            continue
        pred = float(scores[mask].mean())
        obs = float(labels[mask].mean())
        w = count / n
        reliability += w * (pred - obs) ** 2
        resolution += w * (obs - base) ** 2
        gap = abs(pred - obs)
        ece += w * gap
        mce = max(mce, gap)
        out_bins.append(CalibrationBin(float(edges[b]), float(edges[b + 1]), count, pred, obs))

    return CalibrationReport(
        brier=brier,
        reliability=reliability,
        resolution=resolution,
        uncertainty=uncertainty,
        ece=float(ece),
        mce=float(mce),
        mean_predicted=float(scores.mean()),
        observed_rate=base,
        bins=out_bins,
    )
