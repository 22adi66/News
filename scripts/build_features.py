"""Run the Spark feature pipeline and materialise the online store snapshot.

    python scripts/build_features.py --variant synthetic

Produces:
    data/processed/features/       point-in-time training matrix (parquet)
    artifacts/feature_snapshot.json  state as of the cutoff, for serving
    artifacts/feature_params.json    the resolved FeatureParams
    artifacts/vocab.json             category / subcategory id maps
    reports/features.json            row counts, cutoff, timings
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import time
from dataclasses import replace

import numpy as np

import _bootstrap  # noqa: F401
from _bootstrap import setup_logging

from feedrank.config import load_config
from feedrank.features.contract import FeatureParams, spec_hash
from feedrank.features.spark_pipeline import (
    FINAL_STATE_SENTINEL,
    assemble_features,
    build_session,
    build_user_states,
    explode_candidates,
    item_pit_stats,
    item_snapshot,
    load_behaviors,
    load_news,
    write_table,
)
from feedrank.retrieval.embed import EmbeddingStore
from feedrank.serving.feature_store import LocalFeatureStore, encode_item_state, encode_user_state

log = logging.getLogger("build_features")


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--variant", default=None)
    p.add_argument("--no-embeddings", action="store_true",
                   help="Skip the content vector (user_item_cos becomes 0).")
    args = p.parse_args()

    setup_logging()
    started = time.perf_counter()
    cfg = load_config()
    variant = args.variant or cfg.variant
    cfg.paths.ensure()

    raw = cfg.paths.variant_raw(variant)
    train_dir, dev_dir = raw / "train", raw / "dev"
    for d in (train_dir, dev_dir):
        if not (d / "behaviors.tsv").exists():
            raise SystemExit(f"missing {d/'behaviors.tsv'} -- run scripts/prepare_data.py first")

    # -- embeddings ---------------------------------------------------------
    embeddings: dict[str, np.ndarray] = {}
    if not args.no_embeddings:
        index_dir = cfg.paths.artifacts / "index"
        if not (index_dir / "item_vectors.npy").exists():
            raise SystemExit("no embeddings -- run scripts/build_embeddings.py first")
        store = EmbeddingStore.load(index_dir)
        embeddings = store.as_dict()
        log.info("loaded %d item vectors (dim=%d, %s)", len(embeddings), store.dim, store.model_name)

    spark = build_session(cfg)
    try:
        news = load_news(spark, [train_dir, dev_dir]).cache()
        behaviors = (
            load_behaviors(spark, train_dir, "train")
            .unionByName(load_behaviors(spark, dev_dir, "dev"))
            .cache()
        )
        n_impressions = behaviors.count()
        n_news = news.count()
        log.info("%s impressions, %s news items", f"{n_impressions:,}", f"{n_news:,}")

        # -- vocabularies ---------------------------------------------------
        # Sorted, so ids are stable across runs; 0 is reserved for OOV.
        cats = sorted(r.category for r in news.select("category").distinct().collect())
        subs = sorted(r.subcategory for r in news.select("subcategory").distinct().collect())
        category_vocab = {c: i + 1 for i, c in enumerate(cats)}
        subcategory_vocab = {s: i + 1 for i, s in enumerate(subs)}
        log.info("%d categories, %d subcategories", len(cats), len(subs))

        item_meta = {
            r.news_id: (r.category, r.subcategory)
            for r in news.select("news_id", "category", "subcategory").collect()
        }

        # -- time anchors ---------------------------------------------------
        from pyspark.sql import functions as F

        bounds = behaviors.agg(
            F.min("request_ts").alias("lo"), F.max("request_ts").alias("hi")
        ).collect()[0]
        t_lo, t_hi = float(bounds.lo), float(bounds.hi)
        # Pre-log history is attributed to just before the first logged event.
        seed_ts = t_lo - 1.0
        t_ref = t_hi
        bucket = cfg.spark.stats_bucket_seconds
        cut_bucket = int(math.floor(t_hi / bucket))
        cut_ts = float(cut_bucket * bucket)
        log.info(
            "window %.0f..%.0f (%.1f days); snapshot cutoff at %.0f (bucket %d)",
            t_lo, t_hi, (t_hi - t_lo) / 86400.0, cut_ts, cut_bucket,
        )

        candidates = explode_candidates(behaviors)
        bucketed, per_bucket, stats, first_seen = item_pit_stats(candidates, bucket)
        bucketed.cache()

        # -- empirical CTR prior (train rows only) --------------------------
        prior_row = (
            bucketed.filter(F.col("split") == "train")
            .agg(F.avg(F.col("label").cast("double")).alias("ctr"))
            .collect()[0]
        )
        empirical_ctr = float(prior_row.ctr or cfg.features.ctr_prior)
        params = replace(cfg.features, ctr_prior=round(empirical_ctr, 6))
        log.info("empirical train CTR %.5f -> smoothing prior", empirical_ctr)

        # -- user state -----------------------------------------------------
        states = build_user_states(
            spark, behaviors, item_meta, embeddings, params, t_ref, seed_ts, cut_ts
        ).cache()
        n_states = states.count()
        log.info("replayed state for %s user-rows", f"{n_states:,}")

        # -- training matrix ------------------------------------------------
        features = assemble_features(
            spark, bucketed, states, news, stats, first_seen, embeddings, params, t_ref,
            category_vocab, subcategory_vocab,
        )
        out_dir = cfg.paths.processed / "features"
        t0 = time.perf_counter()
        write_table(features, out_dir)
        log.info("wrote feature table to %s in %.1fs", out_dir, time.perf_counter() - t0)

        # -- online snapshot ------------------------------------------------
        snap_items = (
            item_snapshot(per_bucket, cut_bucket)
            .join(first_seen, on="item_id", how="outer")
            .join(
                news.select(
                    F.col("news_id").alias("item_id"),
                    F.col("category").alias("item_category"),
                    F.col("subcategory").alias("item_subcategory"),
                    F.size(F.split(F.trim(F.col("title")), r"\s+")).alias("item_title_len"),
                    F.size(F.split(F.trim(F.col("abstract")), r"\s+")).alias("item_abstract_len"),
                ),
                on="item_id",
                how="outer",
            )
        )

        items_enc: dict[str, str] = {}
        for row in snap_items.toLocalIterator():
            item_id = row["item_id"]
            if item_id is None:
                continue
            cat = row["item_category"] or "unknown"
            sub = row["item_subcategory"] or "unknown"
            items_enc[item_id] = encode_item_state(
                {
                    "item_id": item_id,
                    "item_category": cat,
                    "item_subcategory": sub,
                    "item_category_id": category_vocab.get(cat, 0),
                    "item_subcategory_id": subcategory_vocab.get(sub, 0),
                    "item_clicks": float(row["item_clicks"] or 0.0),
                    "item_impressions": float(row["item_impressions"] or 0.0),
                    "item_first_seen_ts": (
                        float(row["item_first_seen_ts"])
                        if row["item_first_seen_ts"] is not None
                        else float("nan")
                    ),
                    "item_title_len": int(row["item_title_len"] or 0),
                    "item_abstract_len": int(row["item_abstract_len"] or 0),
                }
            )

        users_enc: dict[str, str] = {}
        for row in states.filter(F.col("impression_id") == FINAL_STATE_SENTINEL).toLocalIterator():
            users_enc[row["user_id"]] = encode_user_state(
                {
                    "user_cat_accum": dict(row["user_cat_accum"] or {}),
                    "user_subcat_accum": dict(row["user_subcat_accum"] or {}),
                    "user_vec_accum": row["user_vec_accum"],
                    "user_weight_accum": float(row["user_weight_accum"] or 0.0),
                    "user_n_clicks": int(row["user_n_clicks"] or 0),
                    "user_n_impressions": int(row["user_n_impressions"] or 0),
                    "user_last_click_ts": float(
                        row["user_last_click_ts"]
                        if row["user_last_click_ts"] is not None
                        else float("nan")
                    ),
                }
            )

        meta = {
            "variant": variant,
            "t_ref": t_ref,
            "snapshot_ts": cut_ts,
            "cut_bucket": cut_bucket,
            "bucket_seconds": bucket,
            "spec_hash": spec_hash(params),
            "feature_params": json.loads(params.to_json()),
            "n_users": len(users_enc),
            "n_items": len(items_enc),
        }
        snapshot = LocalFeatureStore(users_enc, items_enc, meta)
        snap_path = cfg.paths.artifacts / "feature_snapshot.json"
        snapshot.save(snap_path)
        log.info(
            "snapshot: %s users, %s items -> %s (%.1f MiB)",
            f"{len(users_enc):,}", f"{len(items_enc):,}", snap_path,
            snap_path.stat().st_size / (1 << 20),
        )

        (cfg.paths.artifacts / "feature_params.json").write_text(params.to_json(), encoding="utf-8")
        (cfg.paths.artifacts / "vocab.json").write_text(
            json.dumps({"category": category_vocab, "subcategory": subcategory_vocab}, indent=2),
            encoding="utf-8",
        )

        report = {
            **meta,
            "n_impressions": n_impressions,
            "n_news": n_news,
            "elapsed_seconds": round(time.perf_counter() - started, 1),
            "embeddings": bool(embeddings),
        }
        (cfg.paths.reports / "features.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        log.info("done in %.1fs", time.perf_counter() - started)
    finally:
        spark.stop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
