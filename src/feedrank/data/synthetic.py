"""Generate a MIND-format dataset from a known generative process.

Why this exists: MIND-large is a multi-GB download, and a pipeline you can only
run once a download finishes is a pipeline you cannot test. This module emits
byte-compatible `behaviors.tsv` / `news.tsv` files, so every downstream stage
(Spark, retrieval, ranking, serving, parity, drift) runs unchanged against it.

It is a *test fixture and demo*, not a result. Any metric measured on synthetic
data is labelled as such in the reports; headline numbers come from real MIND.

The generative process is deliberately non-trivial so the pipeline has
something real to find:

* users hold a latent Dirichlet preference over categories;
* items have an intrinsic quality and a publish time, and impressions favour
  recent items, so item CTR is genuinely time-varying (this is what makes
  point-in-time correctness matter rather than being decorative);
* slates carry position bias;
* the dev window applies a category-mix shift, so drift monitoring has a real
  signal to detect rather than noise.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np

CATEGORIES: dict[str, list[str]] = {
    "news": ["politics", "world", "crime", "elections"],
    "sports": ["football", "basketball", "soccer", "golf"],
    "finance": ["markets", "companies", "personalfinance"],
    "lifestyle": ["food", "travel", "style"],
    "health": ["fitness", "medical", "nutrition"],
    "tv": ["celebrity", "reviews"],
    "autos": ["cars", "motorcycles"],
    "video": ["viral", "howto"],
}

# Per-category word pools. Titles built from these carry genuine category
# signal, so sentence-transformer embeddings and FAISS retrieval do real work.
_WORDS: dict[str, list[str]] = {
    "news": "senate bill vote governor policy border ruling court protest summit".split(),
    "sports": "coach playoff trade injury roster season rookie championship draft rally".split(),
    "finance": "shares earnings inflation rates merger dividend fund yield forecast market".split(),
    "lifestyle": "recipe hotel weekend design capsule kitchen linen brunch itinerary decor".split(),
    "health": "study sleep protein cardio dosage symptoms recovery vitamin trial clinic".split(),
    "tv": "series finale premiere host reunion netflix backlash cameo trailer season".split(),
    "autos": "electric sedan mileage recall horsepower hybrid pickup lease chassis turbo".split(),
    "video": "watch clip moment reaction tutorial montage footage stunt behind viral".split(),
}


@dataclass(frozen=True)
class SyntheticSpec:
    n_users: int = 4000
    n_items: int = 3000
    train_days: int = 6
    dev_days: int = 1
    impressions_per_user_per_day: float = 1.6
    slate_size: int = 20
    seed: int = 17
    start: datetime = datetime(2019, 11, 9, tzinfo=timezone.utc)
    # Fraction of dev-window impressions redirected toward a shifted category
    # mix. Drives a detectable PSI without making dev unrecognisable.
    dev_shift_strength: float = 0.35


def _flat_categories() -> list[tuple[str, str]]:
    return [(c, s) for c, subs in CATEGORIES.items() for s in subs]


def _fmt_time(ts: float) -> str:
    dt = datetime.fromtimestamp(ts, tz=timezone.utc)
    # MIND uses a non-padded 12-hour clock: "11/15/2019 6:13:42 AM".
    return f"{dt.month}/{dt.day}/{dt.year} {dt.strftime('%I:%M:%S %p').lstrip('0')}"


def generate(root: Path, spec: SyntheticSpec | None = None) -> dict[str, Path]:
    """Write train/ and dev/ MIND-format files under ``root``."""
    spec = spec or SyntheticSpec()
    rng = np.random.default_rng(spec.seed)
    cats = _flat_categories()
    cat_names = sorted(CATEGORIES)
    cat_index = {c: i for i, c in enumerate(cat_names)}

    # ---- items ----------------------------------------------------------
    item_cat_idx = rng.integers(0, len(cats), size=spec.n_items)
    item_cat = [cats[i][0] for i in item_cat_idx]
    item_sub = [cats[i][1] for i in item_cat_idx]
    quality = rng.normal(0.0, 1.0, size=spec.n_items)

    total_days = spec.train_days + spec.dev_days
    t0 = spec.start.timestamp()
    horizon = total_days * 86400.0
    # Publish times spread across the window; items published before t0 exist
    # too, so the first day is not entirely cold-start.
    publish = t0 + rng.uniform(-2 * 86400.0, horizon - 0.5 * 86400.0, size=spec.n_items)

    titles, abstracts = [], []
    for i in range(spec.n_items):
        pool = _WORDS[item_cat[i]]
        k = int(rng.integers(6, 12))
        title = " ".join(rng.choice(pool, size=k, replace=True)).capitalize()
        m = int(rng.integers(12, 28))
        abstract = " ".join(rng.choice(pool, size=m, replace=True)).capitalize() + "."
        titles.append(title)
        abstracts.append(abstract)

    # ---- users ----------------------------------------------------------
    # Sparse Dirichlet => users have a few strong category preferences, which
    # is what the affinity features are meant to pick up.
    prefs = rng.dirichlet(np.full(len(cat_names), 0.35), size=spec.n_users)
    activity = rng.gamma(shape=2.0, scale=0.5, size=spec.n_users)

    dev_start = t0 + spec.train_days * 86400.0
    # The shifted mix the dev window drifts toward.
    shift_target = rng.dirichlet(np.full(len(cat_names), 0.5))

    rows: dict[str, list[str]] = {"train": [], "dev": []}
    history: list[list[str]] = [[] for _ in range(spec.n_users)]
    impression_id = 0

    # Item indices sorted by publish time, so "recent items" is a cheap slice.
    order = np.argsort(publish)
    pub_sorted = publish[order]

    n_impressions = int(spec.n_users * spec.impressions_per_user_per_day * total_days)
    users = rng.integers(0, spec.n_users, size=n_impressions)
    # Activity-weighted resampling: heavy users generate more impressions.
    weights = activity[users]
    keep = rng.random(n_impressions) < (weights / weights.max()) ** 0.5
    users = users[keep]
    times = np.sort(rng.uniform(t0, t0 + horizon, size=users.size))

    for u, ts in zip(users, times):
        split = "train" if ts < dev_start else "dev"
        # Candidate pool: items already published, weighted toward recent ones.
        hi = int(np.searchsorted(pub_sorted, ts, side="right"))
        if hi < spec.slate_size:
            continue
        lo = max(0, hi - 600)
        window = order[lo:hi]
        age_h = (ts - publish[window]) / 3600.0
        w = np.exp(-age_h / 36.0) + 0.02
        w /= w.sum()
        slate = rng.choice(window, size=spec.slate_size, replace=False, p=w)

        pref = prefs[u]
        if split == "dev":
            pref = (1 - spec.dev_shift_strength) * pref + spec.dev_shift_strength * shift_target

        entries = []
        for pos, item in enumerate(slate):
            c = cat_index[item_cat[item]]
            age_h = max((ts - publish[item]) / 3600.0, 0.0)
            logit = (
                -3.10
                + 3.6 * pref[c]
                + 0.45 * quality[item]
                - 0.45 * math.log1p(age_h / 12.0)     # freshness
                - 0.85 * math.log1p(pos)              # position bias
            )
            p = 1.0 / (1.0 + math.exp(-logit))
            clicked = int(rng.random() < p)
            entries.append(f"N{item}-{clicked}")
            if clicked:
                history[u].append(f"N{item}")

        impression_id += 1
        hist = " ".join(history[u][-50:])
        rows[split].append(
            f"{impression_id}\tU{u}\t{_fmt_time(float(ts))}\t{hist}\t{' '.join(entries)}"
        )

    # ---- write ----------------------------------------------------------
    out: dict[str, Path] = {}
    news_lines = []
    for i in range(spec.n_items):
        news_lines.append(
            "\t".join(
                [
                    f"N{i}",
                    item_cat[i],
                    item_sub[i],
                    titles[i],
                    abstracts[i],
                    f"https://example.invalid/n{i}",
                    "[]",
                    "[]",
                ]
            )
        )
    news_blob = "\n".join(news_lines) + "\n"

    for split in ("train", "dev"):
        d = root / "synthetic" / split
        d.mkdir(parents=True, exist_ok=True)
        (d / "behaviors.tsv").write_text("\n".join(rows[split]) + "\n", encoding="utf-8")
        # Both splits ship the full news table, as MIND does.
        (d / "news.tsv").write_text(news_blob, encoding="utf-8")
        # Publish times are ground truth the real dataset does not expose; keep
        # them out of the MIND-format files so nothing downstream can cheat.
        out[split] = d

    np.save(root / "synthetic" / "_truth_publish_ts.npy", publish)
    return out
