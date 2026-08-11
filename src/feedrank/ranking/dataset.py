"""Load the Spark-produced feature table into memory for training.

The split is temporal, never random: dev is the last day of the window and
train is everything before it. A random split of a feed log leaks in two
directions at once -- the same impression's siblings land on both sides, and
future item popularity informs past predictions -- and it inflates AUC enough
to make the model look finished when it is not.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from feedrank.features.contract import FEATURE_ORDER

log = logging.getLogger(__name__)

ID_COLUMNS = ("impression_id", "user_id", "item_id", "label", "position", "split", "request_ts")


@dataclass
class TrainingData:
    train: pd.DataFrame
    dev: pd.DataFrame

    @property
    def X_train(self) -> np.ndarray:
        return self.train[list(FEATURE_ORDER)].to_numpy(dtype=np.float32)

    @property
    def y_train(self) -> np.ndarray:
        return self.train["label"].to_numpy(dtype=np.int32)

    @property
    def X_dev(self) -> np.ndarray:
        return self.dev[list(FEATURE_ORDER)].to_numpy(dtype=np.float32)

    @property
    def y_dev(self) -> np.ndarray:
        return self.dev["label"].to_numpy(dtype=np.int32)

    def describe(self) -> str:
        def ctr(d: pd.DataFrame) -> float:
            return float(d["label"].mean()) if len(d) else float("nan")

        return (
            f"train {len(self.train):,} rows / {self.train['impression_id'].nunique():,} impressions "
            f"(CTR {ctr(self.train):.4f}) | "
            f"dev {len(self.dev):,} rows / {self.dev['impression_id'].nunique():,} impressions "
            f"(CTR {ctr(self.dev):.4f})"
        )


def read_feature_table(path: Path) -> pd.DataFrame:
    """Read the parquet directory written by the Spark job."""
    path = Path(path)
    files = sorted(path.glob("*.parquet")) if path.is_dir() else [path]
    if not files:
        raise FileNotFoundError(
            f"no parquet files under {path} -- run `python scripts/build_features.py` first"
        )
    frames = [pd.read_parquet(f) for f in files]
    return pd.concat(frames, ignore_index=True)


def load_training_data(path: Path, *, holdout_hours: float | None = None) -> TrainingData:
    """Split the feature table into train/dev.

    Uses the ``split`` column written by the pipeline (MIND's own train/dev
    windows). ``holdout_hours`` instead carves the final N hours off the
    combined table, which is the right knob when running on a single window.
    """
    frame = read_feature_table(path)
    missing = [c for c in FEATURE_ORDER if c not in frame.columns]
    if missing:
        raise KeyError(f"feature table is missing columns {missing}; rebuild features")

    if holdout_hours is not None:
        cutoff = frame["request_ts"].max() - holdout_hours * 3600.0
        train = frame[frame["request_ts"] < cutoff]
        dev = frame[frame["request_ts"] >= cutoff]
    else:
        train = frame[frame["split"] == "train"]
        dev = frame[frame["split"] == "dev"]

    if len(dev) == 0:
        raise ValueError("dev split is empty -- check the split column or holdout_hours")

    # A row in dev whose impression also appears in train would mean the
    # temporal split was not applied at impression granularity.
    overlap = set(train["impression_id"].unique()) & set(dev["impression_id"].unique())
    if overlap:
        raise ValueError(
            f"{len(overlap)} impressions appear in both train and dev -- the split is leaking"
        )

    log.info("train %d rows, dev %d rows", len(train), len(dev))
    return TrainingData(train=train.reset_index(drop=True), dev=dev.reset_index(drop=True))
