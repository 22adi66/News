"""Content embeddings for news items.

One embedding space serves two purposes: the FAISS retrieval index and the
``user_item_cos`` ranking feature. Keeping them in the same space means the
user vector cached in Redis is usable for both, so a request does one state
fetch rather than two.

Vectors are L2-normalised at write time. Cosine similarity is then a plain
inner product, which is what lets the FAISS index use ``METRIC_INNER_PRODUCT``
and what makes the cosine in the feature contract a dot product too.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np

log = logging.getLogger(__name__)


def _normalise(mat: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    return mat / np.maximum(norms, 1e-12)


@dataclass
class EmbeddingStore:
    """Item ids aligned with an (N, D) float32 matrix of unit vectors."""

    item_ids: list[str]
    vectors: np.ndarray
    model_name: str

    def __post_init__(self) -> None:
        if len(self.item_ids) != len(self.vectors):
            raise ValueError(
                f"{len(self.item_ids)} ids vs {len(self.vectors)} vectors -- "
                "the index and the id list must stay aligned"
            )

    @property
    def dim(self) -> int:
        return int(self.vectors.shape[1])

    def as_dict(self) -> dict[str, np.ndarray]:
        return {i: v for i, v in zip(self.item_ids, self.vectors)}

    def save(self, directory: Path) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        np.save(directory / "item_vectors.npy", self.vectors.astype(np.float32))
        (directory / "item_ids.json").write_text(json.dumps(self.item_ids), encoding="utf-8")
        (directory / "embedding_meta.json").write_text(
            json.dumps({"model_name": self.model_name, "dim": self.dim, "count": len(self.item_ids)}),
            encoding="utf-8",
        )

    @classmethod
    def load(cls, directory: Path) -> "EmbeddingStore":
        directory = Path(directory)
        vectors = np.load(directory / "item_vectors.npy")
        item_ids = json.loads((directory / "item_ids.json").read_text(encoding="utf-8"))
        meta = json.loads((directory / "embedding_meta.json").read_text(encoding="utf-8"))
        return cls(item_ids=item_ids, vectors=vectors, model_name=meta["model_name"])


def _hashing_encoder(texts: list[str], dim: int, seed: int) -> np.ndarray:
    """Deterministic fallback when sentence-transformers is unavailable.

    Hashed word/char n-grams projected to `dim` with a fixed random matrix.
    Weaker than a real encoder but same shape and same semantics, so the rest
    of the pipeline is exercised faithfully. Runs are labelled with the model
    name ``hashing-fallback`` so no metric can be mistaken for a transformer
    result.
    """
    from sklearn.feature_extraction.text import HashingVectorizer

    vec = HashingVectorizer(
        n_features=2 ** 18, alternate_sign=False, ngram_range=(1, 2), norm="l2"
    )
    sparse = vec.transform(texts)
    rng = np.random.default_rng(seed)
    proj = rng.normal(0.0, 1.0 / np.sqrt(dim), size=(sparse.shape[1], dim)).astype(np.float32)
    return _normalise(np.asarray(sparse @ proj, dtype=np.float32))


def encode_news(
    item_ids: list[str],
    titles: list[str],
    abstracts: list[str],
    *,
    model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
    batch_size: int = 256,
    max_chars: int = 512,
    seed: int = 17,
    allow_fallback: bool = True,
) -> EmbeddingStore:
    """Encode ``title. abstract`` for each item into a unit vector."""
    texts = [
        (f"{t.strip()}. {a.strip()}" if a and a.strip() else t.strip())[:max_chars]
        for t, a in zip(titles, abstracts)
    ]

    try:
        from sentence_transformers import SentenceTransformer

        log.info("encoding %d items with %s", len(texts), model_name)
        model = SentenceTransformer(model_name)
        vectors = model.encode(
            texts,
            batch_size=batch_size,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=True,
        ).astype(np.float32)
        return EmbeddingStore(item_ids=item_ids, vectors=vectors, model_name=model_name)
    except Exception as exc:  # noqa: BLE001 - missing dep or no model download
        if not allow_fallback:
            raise
        log.warning("sentence-transformers unavailable (%s); using hashing fallback", exc)
        vectors = _hashing_encoder(texts, dim=384, seed=seed)
        return EmbeddingStore(item_ids=item_ids, vectors=vectors, model_name="hashing-fallback")
