"""Project paths and run configuration.

Everything that varies between "run it on my laptop against MIND-small" and
"run it on a cluster against MIND-large" lives here, so no other module has to
know the difference.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import yaml

from feedrank.features.contract import FeatureParams

REPO_ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class Paths:
    root: Path = REPO_ROOT

    @property
    def data(self) -> Path:
        return self.root / "data"

    @property
    def raw(self) -> Path:
        return self.data / "raw"

    @property
    def processed(self) -> Path:
        return self.data / "processed"

    @property
    def artifacts(self) -> Path:
        return self.root / "artifacts"

    @property
    def reports(self) -> Path:
        return self.root / "reports"

    def variant_raw(self, variant: str) -> Path:
        return self.raw / variant

    def ensure(self) -> None:
        for p in (self.data, self.raw, self.processed, self.artifacts, self.reports):
            p.mkdir(parents=True, exist_ok=True)


@dataclass(frozen=True)
class SparkConfig:
    app_name: str = "feedrank-features"
    master: str = "local[*]"
    driver_memory: str = "4g"
    shuffle_partitions: int = 16
    # Bucket width for point-in-time item statistics. Impression at time t uses
    # only buckets strictly before t's bucket, so this is also the maximum
    # staleness of an item counter at training time.
    stats_bucket_seconds: int = 3600


@dataclass(frozen=True)
class RetrievalConfig:
    model_name: str = "sentence-transformers/all-MiniLM-L6-v2"
    embed_batch_size: int = 256
    max_seq_chars: int = 512
    # HNSW build/search parameters.
    hnsw_m: int = 32
    hnsw_ef_construction: int = 200
    hnsw_ef_search: int = 128
    top_k: int = 200


@dataclass(frozen=True)
class RankingConfig:
    model: str = "lightgbm"  # "lightgbm" | "dcnv2"
    num_leaves: int = 63
    learning_rate: float = 0.05
    n_estimators: int = 600
    min_child_samples: int = 50
    subsample: float = 0.8
    colsample_bytree: float = 0.8
    early_stopping_rounds: int = 50
    # DCNv2
    dcn_embed_dim: int = 16
    dcn_cross_layers: int = 3
    dcn_hidden: tuple[int, ...] = (256, 128)
    dcn_dropout: float = 0.1
    dcn_epochs: int = 6
    dcn_batch_size: int = 4096
    dcn_lr: float = 1e-3


@dataclass(frozen=True)
class ServingConfig:
    host: str = "127.0.0.1"
    port: int = 8000
    redis_url: str = "redis://localhost:6379/0"
    # When Redis is unreachable, fall back to an in-process snapshot of the same
    # state. Keeps the demo runnable without a Redis server; production would
    # set this False and fail fast.
    allow_local_store: bool = True
    candidate_k: int = 200
    return_k: int = 10
    runtime: str = "auto"  # "auto" | "onnx" | "native"


@dataclass(frozen=True)
class Config:
    variant: str = "small"  # "small" | "large" | "synthetic"
    seed: int = 17
    paths: Paths = field(default_factory=Paths)
    features: FeatureParams = field(default_factory=FeatureParams)
    spark: SparkConfig = field(default_factory=SparkConfig)
    retrieval: RetrievalConfig = field(default_factory=RetrievalConfig)
    ranking: RankingConfig = field(default_factory=RankingConfig)
    serving: ServingConfig = field(default_factory=ServingConfig)

    @classmethod
    def load(cls, path: str | os.PathLike[str] | None = None, **overrides: Any) -> "Config":
        """Load `config/default.yaml` (or `path`), then apply keyword overrides."""
        if path is None:
            path = REPO_ROOT / "config" / "default.yaml"
        path = Path(path)
        raw: dict[str, Any] = {}
        if path.exists():
            raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}

        cfg = cls(
            variant=raw.get("variant", cls.variant),
            seed=raw.get("seed", cls.seed),
            paths=Paths(root=Path(raw["root"]) if raw.get("root") else REPO_ROOT),
            features=FeatureParams(**(raw.get("features") or {})),
            spark=SparkConfig(**(raw.get("spark") or {})),
            retrieval=RetrievalConfig(**(raw.get("retrieval") or {})),
            ranking=RankingConfig(**(raw.get("ranking") or {})),
            serving=ServingConfig(**(raw.get("serving") or {})),
        )
        if overrides:
            cfg = replace(cfg, **overrides)
        return cfg


def load_config(path: str | os.PathLike[str] | None = None, **overrides: Any) -> Config:
    return Config.load(path, **overrides)
