"""Ranking metrics, computed the way the MIND leaderboard computes them.

The distinction that matters: MIND reports **per-impression** AUC averaged over
impressions, not a single pooled AUC over all rows. Pooled AUC on this data
reads several points higher because it gets credit for separating an easy
impression from a hard one -- a comparison the feed never actually has to
make. Reporting pooled AUC against published NRMS/LSTUR numbers would be
comparing different quantities, so :func:`evaluate` returns both and the
reports label the grouped one as the headline.
"""

from __future__ import annotations

from dataclasses import dataclass, asdict

import numpy as np
import pandas as pd


def _auc(labels: np.ndarray, scores: np.ndarray) -> float:
    """Rank-based AUC with tie correction. NaN when only one class is present."""
    pos = labels.sum()
    neg = labels.size - pos
    if pos == 0 or neg == 0:
        return float("nan")
    order = np.argsort(scores, kind="mergesort")
    ranks = np.empty(scores.size, dtype=np.float64)
    ranks[order] = np.arange(1, scores.size + 1, dtype=np.float64)
    # Average ranks within ties so that a constant scorer gets 0.5, not 1.0.
    s = scores[order]
    i = 0
    while i < s.size:
        j = i
        while j + 1 < s.size and s[j + 1] == s[i]:
            j += 1
        if j > i:
            ranks[order[i : j + 1]] = (i + j + 2) / 2.0
        i = j + 1
    return float((ranks[labels == 1].sum() - pos * (pos + 1) / 2.0) / (pos * neg))


def _dcg(rel: np.ndarray, k: int) -> float:
    rel = rel[:k]
    if rel.size == 0:
        return 0.0
    discounts = 1.0 / np.log2(np.arange(2, rel.size + 2))
    return float((rel * discounts).sum())


def _ndcg(labels: np.ndarray, scores: np.ndarray, k: int) -> float:
    if labels.sum() == 0:
        return float("nan")
    order = np.argsort(-scores, kind="mergesort")
    ideal = np.sort(labels)[::-1]
    denom = _dcg(ideal, k)
    return _dcg(labels[order], k) / denom if denom > 0 else float("nan")


def _mrr(labels: np.ndarray, scores: np.ndarray) -> float:
    if labels.sum() == 0:
        return float("nan")
    order = np.argsort(-scores, kind="mergesort")
    ranked = labels[order]
    hit = np.flatnonzero(ranked == 1)
    return float(1.0 / (hit[0] + 1)) if hit.size else 0.0


@dataclass
class RankingMetrics:
    grouped_auc: float
    pooled_auc: float
    mrr: float
    ndcg_at_5: float
    ndcg_at_10: float
    n_impressions: int
    n_rows: int
    n_scored_impressions: int

    def as_dict(self) -> dict[str, float]:
        return asdict(self)

    def summary(self) -> str:
        return (
            f"grouped AUC {self.grouped_auc:.4f} | MRR {self.mrr:.4f} | "
            f"nDCG@5 {self.ndcg_at_5:.4f} | nDCG@10 {self.ndcg_at_10:.4f} "
            f"({self.n_scored_impressions}/{self.n_impressions} impressions scored, "
            f"{self.n_rows} rows)"
        )


def evaluate(
    frame: pd.DataFrame,
    *,
    score_col: str = "score",
    label_col: str = "label",
    group_col: str = "impression_id",
) -> RankingMetrics:
    """Grouped ranking metrics over a scored candidate frame.

    Impressions with no positive (or no negative) are skipped rather than
    scored as 0 or 1 -- they carry no ranking signal, and either convention
    would shift the mean without saying anything about the model.
    """
    labels_all = frame[label_col].to_numpy(dtype=np.float64)
    scores_all = frame[score_col].to_numpy(dtype=np.float64)

    aucs: list[float] = []
    mrrs: list[float] = []
    n5: list[float] = []
    n10: list[float] = []

    n_groups = 0
    for _, idx in frame.groupby(group_col, sort=False).indices.items():
        n_groups += 1
        lab = labels_all[idx]
        sc = scores_all[idx]
        if lab.sum() == 0 or lab.sum() == lab.size:
            continue
        aucs.append(_auc(lab, sc))
        mrrs.append(_mrr(lab, sc))
        n5.append(_ndcg(lab, sc, 5))
        n10.append(_ndcg(lab, sc, 10))

    return RankingMetrics(
        grouped_auc=float(np.nanmean(aucs)) if aucs else float("nan"),
        pooled_auc=_auc(labels_all, scores_all),
        mrr=float(np.nanmean(mrrs)) if mrrs else float("nan"),
        ndcg_at_5=float(np.nanmean(n5)) if n5 else float("nan"),
        ndcg_at_10=float(np.nanmean(n10)) if n10 else float("nan"),
        n_impressions=n_groups,
        n_rows=len(frame),
        n_scored_impressions=len(aucs),
    )
