"""PySpark pipeline: raw MIND TSV -> point-in-time training matrix.

Point-in-time correctness is enforced in two different ways, chosen to fit the
shape of each aggregate:

* **Item statistics** (impressions, clicks) are computed with a bucketed
  cumulative window. Events are folded into hourly buckets, then each bucket
  reads ``rowsBetween(unboundedPreceding, -1)`` over the *earlier* buckets
  only. Bucketing before the window is what removes same-timestamp leakage:
  with a raw ``rangeBetween(..., -1)`` on seconds, two impressions of the same
  item in the same second can see each other, and on a click-logging system
  where a click and its impression share a timestamp that is exactly the leak
  that inflates offline CTR features. Cost: item counters are up to one bucket
  stale at training time. That is a deliberate trade -- serving is stale too.

* **User state** is replayed chronologically per user in
  :mod:`feedrank.features.user_state`, via ``applyInPandas``. Sequential
  replay makes the "snapshot before, then fold in" ordering explicit and
  testable, instead of hiding it in a window frame boundary.

Train and dev are replayed together in one chronological pass, because MIND's
dev window follows the train window in time and the same users appear in both.
Restarting user state at the split boundary would hand every dev user an
artificially cold profile that serving would never see.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Iterator

import numpy as np
import pandas as pd

from feedrank.config import Config
from feedrank.features.contract import FeatureParams, compute_feature_frame
from feedrank.features.user_state import UserState, replay_user, seed_from_history

log = logging.getLogger(__name__)

FINAL_STATE_SENTINEL = "__final__"


# ---------------------------------------------------------------------------
# Session
# ---------------------------------------------------------------------------

def build_session(cfg: Config):
    from pyspark.sql import SparkSession

    builder = (
        SparkSession.builder.appName(cfg.spark.app_name)
        .master(cfg.spark.master)
        .config("spark.driver.memory", cfg.spark.driver_memory)
        .config("spark.sql.shuffle.partitions", str(cfg.spark.shuffle_partitions))
        # Every timestamp in this project is UTC, on every path. MIND stamps
        # carry no zone, so pinning the session zone is what keeps the Spark
        # parse and the Python `parse_mind_time` parse in agreement.
        .config("spark.sql.session.timeZone", "UTC")
        .config("spark.sql.legacy.timeParserPolicy", "LEGACY")
        .config("spark.sql.execution.arrow.pyspark.enabled", "true")
        .config("spark.sql.execution.arrow.maxRecordsPerBatch", "20000")
    )
    spark = builder.getOrCreate()
    spark.sparkContext.setLogLevel("WARN")
    return spark


def write_table(df, path: Path, *, mode: str = "overwrite") -> None:
    """Write parquet, falling back to a local pandas write.

    Spark's native writer needs a Hadoop ``winutils.exe`` on Windows for the
    output committer's permission calls. Rather than make a Windows dev box a
    prerequisite for running this project, we fall back to streaming the
    partitions out through pyarrow. On Linux and on a cluster the native path
    is taken and this branch never runs.
    """
    path = Path(path)
    try:
        df.write.mode(mode).parquet(path.as_uri())
        return
    except Exception as exc:  # noqa: BLE001 - environment-dependent, not logic
        log.warning("native Spark parquet write failed (%s); using local fallback", exc)

    import pyarrow as pa
    import pyarrow.parquet as pq

    if path.exists():
        import shutil

        shutil.rmtree(path) if path.is_dir() else path.unlink()
    path.mkdir(parents=True, exist_ok=True)

    writer: pq.ParquetWriter | None = None
    try:
        for i, batch in enumerate(_iter_pandas_batches(df)):
            if batch.empty:
                continue
            table = pa.Table.from_pandas(batch, preserve_index=False)
            if writer is None:
                writer = pq.ParquetWriter(path / "part-00000.parquet", table.schema)
            writer.write_table(table)
    finally:
        if writer is not None:
            writer.close()


def _iter_pandas_batches(df, rows: int = 200_000) -> Iterator[pd.DataFrame]:
    buf: list[dict[str, Any]] = []
    for row in df.toLocalIterator():
        buf.append(row.asDict(recursive=True))
        if len(buf) >= rows:
            yield pd.DataFrame(buf)
            buf = []
    yield pd.DataFrame(buf)


# ---------------------------------------------------------------------------
# Ingest
# ---------------------------------------------------------------------------

def load_news(spark, paths: list[Path]):
    from pyspark.sql import functions as F
    from pyspark.sql.types import StringType, StructField, StructType

    schema = StructType(
        [
            StructField("news_id", StringType()),
            StructField("category", StringType()),
            StructField("subcategory", StringType()),
            StructField("title", StringType()),
            StructField("abstract", StringType()),
            StructField("url", StringType()),
            StructField("title_entities", StringType()),
            StructField("abstract_entities", StringType()),
        ]
    )
    df = (
        spark.read.option("sep", "\t")
        .option("quote", "")          # MIND titles contain bare quotes
        .option("mode", "PERMISSIVE")
        .schema(schema)
        .csv([str(p / "news.tsv") for p in paths])
        .dropDuplicates(["news_id"])
    )
    return df.select(
        "news_id",
        F.coalesce(F.col("category"), F.lit("unknown")).alias("category"),
        F.coalesce(F.col("subcategory"), F.lit("unknown")).alias("subcategory"),
        F.coalesce(F.col("title"), F.lit("")).alias("title"),
        F.coalesce(F.col("abstract"), F.lit("")).alias("abstract"),
    )


def load_behaviors(spark, path: Path, split: str):
    from pyspark.sql import functions as F
    from pyspark.sql.types import StringType, StructField, StructType

    schema = StructType(
        [
            StructField("impression_id", StringType()),
            StructField("user_id", StringType()),
            StructField("time", StringType()),
            StructField("history", StringType()),
            StructField("impressions", StringType()),
        ]
    )
    df = (
        spark.read.option("sep", "\t")
        .option("quote", "")
        .schema(schema)
        .csv(str(path / "behaviors.tsv"))
    )
    return (
        df.filter(F.col("impressions").isNotNull())
        .withColumn(
            "request_ts",
            F.unix_timestamp(F.to_timestamp("time", "M/d/yyyy h:mm:ss a")).cast("double"),
        )
        .withColumn("split", F.lit(split))
        # A malformed timestamp must not silently become epoch 0 and reorder
        # the entire replay.
        .filter(F.col("request_ts").isNotNull())
        .select("impression_id", "user_id", "request_ts", "history", "impressions", "split")
    )


def explode_candidates(behaviors):
    """behaviors -> one row per (impression, candidate) with label and position."""
    from pyspark.sql import functions as F

    items = F.split(F.col("impressions"), " ")
    return (
        behaviors.select(
            "impression_id",
            "user_id",
            "request_ts",
            "split",
            F.posexplode(items).alias("position", "entry"),
        )
        .filter(F.col("entry") != "")
        .withColumn("item_id", F.regexp_extract("entry", r"^(.*)-([01])$", 1))
        .withColumn("label", F.regexp_extract("entry", r"^(.*)-([01])$", 2).cast("int"))
        .filter(F.col("item_id") != "")
        .drop("entry")
    )


# ---------------------------------------------------------------------------
# Item point-in-time statistics
# ---------------------------------------------------------------------------

def item_pit_stats(candidates, bucket_seconds: int):
    """Cumulative item impressions/clicks strictly before each event's bucket.

    Returns ``(bucketed_candidates, per_bucket_counts, cumulative_stats,
    first_seen)``; the per-bucket counts are handed back because
    :func:`item_snapshot` needs them to build the online store's view.
    """
    from pyspark.sql import Window
    from pyspark.sql import functions as F

    bucketed = candidates.withColumn(
        "bucket", F.floor(F.col("request_ts") / F.lit(bucket_seconds)).cast("long")
    )

    per_bucket = bucketed.groupBy("item_id", "bucket").agg(
        F.count(F.lit(1)).alias("b_impressions"),
        F.sum("label").alias("b_clicks"),
    )

    # Frame excludes the current bucket, so no event can see its own hour.
    w = (
        Window.partitionBy("item_id")
        .orderBy("bucket")
        .rowsBetween(Window.unboundedPreceding, -1)
    )
    stats = (
        per_bucket.withColumn("item_impressions", F.coalesce(F.sum("b_impressions").over(w), F.lit(0)))
        .withColumn("item_clicks", F.coalesce(F.sum("b_clicks").over(w), F.lit(0)))
        .select("item_id", "bucket", "item_impressions", "item_clicks")
    )

    # `first_seen` is a global minimum, which looks like a leak and is not: the
    # row being featurised is itself an impression of that item, so the global
    # minimum is necessarily <= this row's timestamp. No future information can
    # enter through a min that the present already bounds.
    first_seen = candidates.groupBy("item_id").agg(
        F.min("request_ts").alias("item_first_seen_ts")
    )
    return bucketed, per_bucket, stats, first_seen


# ---------------------------------------------------------------------------
# User state replay (grouped map)
# ---------------------------------------------------------------------------

def _state_schema():
    from pyspark.sql.types import (
        ArrayType,
        DoubleType,
        FloatType,
        IntegerType,
        MapType,
        StringType,
        StructField,
        StructType,
    )

    return StructType(
        [
            StructField("impression_id", StringType()),
            StructField("user_id", StringType()),
            StructField("request_ts", DoubleType()),
            StructField("user_cat_accum", MapType(StringType(), DoubleType())),
            StructField("user_subcat_accum", MapType(StringType(), DoubleType())),
            StructField("user_vec_accum", ArrayType(FloatType())),
            StructField("user_weight_accum", DoubleType()),
            StructField("user_n_clicks", IntegerType()),
            StructField("user_n_impressions", IntegerType()),
            StructField("user_last_click_ts", DoubleType()),
        ]
    )


def _make_replay_fn(bc_meta, bc_emb, lam: float, t_ref: float, seed_ts: float, cut_ts: float):
    """Build the per-user replay closure handed to ``applyInPandas``.

    Besides one row per impression, each user emits a sentinel row holding
    **state as of ``cut_ts``** -- the state after every event strictly before
    the cutoff and no others. That is the snapshot the online store is loaded
    with, and materialising it here (inside the same replay that produced the
    training rows) is what lets the parity check compare like with like: a
    request arriving in the cutoff bucket sees exactly the state that the
    training row for that bucket saw.

    Taking the *terminal* state instead would be subtly wrong for parity. The
    terminal state includes the user's own last impression, whereas the
    training row for that impression was built from the state before it -- so
    the two would differ by one impression's worth of clicks, and the parity
    check would report a failure that is really correct behaviour.
    """

    def replay(pdf: pd.DataFrame) -> pd.DataFrame:
        item_meta: dict[str, tuple[str, str]] = bc_meta.value
        embeddings: dict[str, np.ndarray] = bc_emb.value if bc_emb is not None else {}

        pdf = pdf.sort_values("request_ts", kind="mergesort")
        user_id = pdf["user_id"].iloc[0]

        state = UserState()
        # MIND's History column is the same for every row of a user within a
        # split; take the longest non-empty one as the pre-log profile.
        hist_raw = ""
        for h in pdf["history"].fillna(""):
            if len(h) > len(hist_raw):
                hist_raw = h
        if hist_raw:
            seed_from_history(
                state,
                hist_raw.split(),
                seed_ts=seed_ts,
                item_meta=item_meta,
                embeddings=embeddings,
                lam=lam,
                t_ref=t_ref,
            )

        impressions: list[tuple[float, list[tuple[str, int]]]] = []
        for ts, entries in zip(pdf["request_ts"], pdf["impressions"].fillna("")):
            parsed: list[tuple[str, int]] = []
            for tok in entries.split():
                item, _, lab = tok.rpartition("-")
                if item and lab in ("0", "1"):
                    parsed.append((item, int(lab)))
            impressions.append((float(ts), parsed))

        rows: list[dict[str, Any]] = []
        ids = list(pdf["impression_id"])
        # `replay_user` mutates the state object we pass in, so after the loop
        # `state` holds the terminal state without a second pass.
        snap_at_cut: dict[str, Any] | None = None
        for (ts, snap), imp_id in zip(
            replay_user(
                impressions,
                item_meta=item_meta,
                embeddings=embeddings,
                lam=lam,
                t_ref=t_ref,
                initial=state,
            ),
            ids,
        ):
            rows.append({"impression_id": imp_id, "user_id": user_id, "request_ts": ts, **snap})
            if snap_at_cut is None and ts >= cut_ts:
                snap_at_cut = snap

        if snap_at_cut is None:
            # No impression at or after the cutoff, so every event this user has
            # is already folded in: the terminal state *is* the state at cut.
            snap_at_cut = state.snapshot()

        rows.append(
            {
                "impression_id": FINAL_STATE_SENTINEL,
                "user_id": user_id,
                "request_ts": cut_ts,
                **snap_at_cut,
            }
        )

        out = pd.DataFrame(rows)
        out["user_vec_accum"] = out["user_vec_accum"].apply(
            lambda v: None if v is None else [float(x) for x in v]
        )
        return out

    return replay


def build_user_states(spark, behaviors, item_meta: dict, embeddings: dict, params: FeatureParams,
                      t_ref: float, seed_ts: float, cut_ts: float):
    sc = spark.sparkContext
    bc_meta = sc.broadcast(item_meta)
    bc_emb = sc.broadcast(embeddings) if embeddings else None
    fn = _make_replay_fn(bc_meta, bc_emb, params.lam, t_ref, seed_ts, cut_ts)
    return behaviors.groupBy("user_id").applyInPandas(fn, schema=_state_schema())


def item_snapshot(per_bucket_stats, cut_bucket: int):
    """Item counters as of the cutoff: every bucket strictly before it.

    Deliberately the same quantity a training row in the cutoff bucket reads,
    so the online store and that row agree exactly.
    """
    from pyspark.sql import functions as F

    return (
        per_bucket_stats.filter(F.col("bucket") < cut_bucket)
        .groupBy("item_id")
        .agg(
            F.sum("b_impressions").cast("double").alias("item_impressions"),
            F.sum("b_clicks").cast("double").alias("item_clicks"),
        )
    )


# ---------------------------------------------------------------------------
# Feature assembly
# ---------------------------------------------------------------------------

def _make_feature_fn(bc_emb, params: FeatureParams, t_ref: float):
    """Apply the *shared* feature contract to each Arrow batch."""

    def apply(batches: Iterator[pd.DataFrame]) -> Iterator[pd.DataFrame]:
        embeddings: dict[str, np.ndarray] = bc_emb.value if bc_emb is not None else {}
        for pdf in batches:
            if pdf.empty:
                continue
            pdf = pdf.copy()
            pdf["t_ref"] = t_ref
            pdf["item_vec"] = [embeddings.get(i) for i in pdf["item_id"]]
            # This is the only feature computation in the training path, and it
            # is the same call the FastAPI handler makes.
            feats = compute_feature_frame(pdf, params)
            keep = pdf[["impression_id", "user_id", "item_id", "label", "position",
                        "split", "request_ts"]].reset_index(drop=True)
            yield pd.concat([keep, feats.reset_index(drop=True)], axis=1)

    return apply


def assemble_features(spark, candidates, states, news, stats, first_seen,
                      embeddings: dict, params: FeatureParams, t_ref: float,
                      category_vocab: dict[str, int], subcategory_vocab: dict[str, int]):
    from pyspark.sql import functions as F
    from pyspark.sql.types import (
        DoubleType, FloatType, IntegerType, StringType, StructField, StructType,
    )

    from feedrank.features.contract import FEATURE_ORDER

    cat_map = F.create_map([F.lit(x) for kv in category_vocab.items() for x in kv])
    sub_map = F.create_map([F.lit(x) for kv in subcategory_vocab.items() for x in kv])

    news_feat = news.select(
        F.col("news_id").alias("item_id"),
        F.col("category").alias("item_category"),
        F.col("subcategory").alias("item_subcategory"),
        # Vocab ids start at 1; 0 is the OOV bucket, so LightGBM sees only
        # non-negative integers for its categorical splits.
        F.coalesce(cat_map[F.col("category")], F.lit(0)).alias("item_category_id"),
        F.coalesce(sub_map[F.col("subcategory")], F.lit(0)).alias("item_subcategory_id"),
        F.size(F.split(F.trim(F.col("title")), r"\s+")).alias("item_title_len"),
        F.size(F.split(F.trim(F.col("abstract")), r"\s+")).alias("item_abstract_len"),
    )

    joined = (
        candidates.join(
            states.filter(F.col("impression_id") != FINAL_STATE_SENTINEL).drop("user_id", "request_ts"),
            on="impression_id",
            how="inner",
        )
        .join(stats, on=["item_id", "bucket"], how="left")
        .join(first_seen, on="item_id", how="left")
        .join(F.broadcast(news_feat), on="item_id", how="left")
        .fillna(
            {
                "item_impressions": 0,
                "item_clicks": 0,
                "item_category": "unknown",
                "item_subcategory": "unknown",
                "item_category_id": -1,
                "item_subcategory_id": -1,
                "item_title_len": 0,
                "item_abstract_len": 0,
            }
        )
    )

    out_schema = StructType(
        [
            StructField("impression_id", StringType()),
            StructField("user_id", StringType()),
            StructField("item_id", StringType()),
            StructField("label", IntegerType()),
            StructField("position", IntegerType()),
            StructField("split", StringType()),
            StructField("request_ts", DoubleType()),
        ]
        + [StructField(name, FloatType()) for name in FEATURE_ORDER]
    )

    bc_emb = spark.sparkContext.broadcast(embeddings) if embeddings else None
    fn = _make_feature_fn(bc_emb, params, t_ref)
    return joined.mapInPandas(fn, schema=out_schema)
