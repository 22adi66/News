"""Encode the news catalogue and build the FAISS HNSW index.

Runs before the feature pipeline: the Spark job needs the item vectors to
accumulate each user's content vector.

    python scripts/build_embeddings.py --variant synthetic
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import time

import numpy as np
import pandas as pd

import _bootstrap  # noqa: F401
from _bootstrap import setup_logging

from feedrank.config import load_config
from feedrank.data.mind import NEWS_COLUMNS
from feedrank.retrieval.embed import encode_news
from feedrank.retrieval.index import CandidateIndex

log = logging.getLogger("build_embeddings")


def read_news(paths) -> pd.DataFrame:
    frames = []
    for p in paths:
        frames.append(
            pd.read_csv(
                p / "news.tsv",
                sep="\t",
                header=None,
                names=list(NEWS_COLUMNS),
                quoting=csv.QUOTE_NONE,   # MIND titles contain unbalanced quotes
                dtype=str,
                keep_default_na=False,
                on_bad_lines="warn",
            )
        )
    news = pd.concat(frames, ignore_index=True).drop_duplicates(subset=["news_id"])
    return news.reset_index(drop=True)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--variant", default=None)
    p.add_argument("--recall-probe", type=int, default=500,
                   help="Queries used to measure HNSW recall against exact search.")
    p.add_argument("--no-fallback", action="store_true",
                   help="Fail instead of falling back to the hashing encoder.")
    args = p.parse_args()

    setup_logging()
    cfg = load_config()
    variant = args.variant or cfg.variant
    cfg.paths.ensure()

    splits = [cfg.paths.variant_raw(variant) / s for s in ("train", "dev")]
    splits = [s for s in splits if (s / "news.tsv").exists()]
    if not splits:
        raise SystemExit(
            f"no news.tsv under {cfg.paths.variant_raw(variant)} -- run scripts/prepare_data.py first"
        )

    news = read_news(splits)
    log.info("encoding %d unique news items", len(news))

    t0 = time.perf_counter()
    store = encode_news(
        news["news_id"].tolist(),
        news["title"].tolist(),
        news["abstract"].tolist(),
        model_name=cfg.retrieval.model_name,
        batch_size=cfg.retrieval.embed_batch_size,
        max_chars=cfg.retrieval.max_seq_chars,
        seed=cfg.seed,
        allow_fallback=not args.no_fallback,
    )
    encode_s = time.perf_counter() - t0
    log.info("encoded with %s in %.1fs (dim=%d)", store.model_name, encode_s, store.dim)

    out = cfg.paths.artifacts / "index"
    store.save(out)

    t0 = time.perf_counter()
    index = CandidateIndex.build(
        store.item_ids,
        store.vectors,
        m=cfg.retrieval.hnsw_m,
        ef_construction=cfg.retrieval.hnsw_ef_construction,
        ef_search=cfg.retrieval.hnsw_ef_search,
    )
    build_s = time.perf_counter() - t0
    index.save(out)
    log.info("built %s index over %d vectors in %.1fs", index.backend, len(store.item_ids), build_s)

    # What does the approximate index actually cost? Measure rather than assume.
    recall = None
    if args.recall_probe > 0 and index.backend == "faiss-hnsw":
        rng = np.random.default_rng(cfg.seed)
        n = min(args.recall_probe, len(store.item_ids))
        probe = store.vectors[rng.choice(len(store.vectors), size=n, replace=False)]
        t0 = time.perf_counter()
        recall = index.recall_at_k(probe, cfg.retrieval.top_k)
        log.info(
            "HNSW recall@%d = %.4f vs exact search (%d probes, %.1fs)",
            cfg.retrieval.top_k, recall, n, time.perf_counter() - t0,
        )

    report = {
        "variant": variant,
        "model_name": store.model_name,
        "n_items": len(store.item_ids),
        "dim": store.dim,
        "encode_seconds": round(encode_s, 2),
        "index_backend": index.backend,
        "index_build_seconds": round(build_s, 2),
        "hnsw_m": cfg.retrieval.hnsw_m,
        "hnsw_ef_construction": cfg.retrieval.hnsw_ef_construction,
        "hnsw_ef_search": cfg.retrieval.hnsw_ef_search,
        f"recall_at_{cfg.retrieval.top_k}": recall,
    }
    (cfg.paths.reports / "retrieval.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    log.info("wrote %s", cfg.paths.reports / "retrieval.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
