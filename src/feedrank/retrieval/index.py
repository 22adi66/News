"""FAISS HNSW candidate index.

Retrieval narrows ~50k live items to `top_k` candidates before the ranker
runs, because scoring the full catalogue per request is what actually blows
the latency budget -- the ranker cost is linear in candidates.

HNSW rather than IVF: no training step, graceful with a catalogue that turns
over daily, and its recall/latency knob (``efSearch``) is adjustable at query
time without a rebuild. The trade is memory (the graph is held in RAM) and a
slower build.

A brute-force numpy backend implements the same interface. It is exact, so it
also serves as the recall oracle when we measure what HNSW gives up --
:func:`CandidateIndex.recall_at_k`.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np

log = logging.getLogger(__name__)


class CandidateIndex:
    """Top-k inner-product search over unit vectors."""

    def __init__(self, item_ids: list[str], backend: str, index, vectors: np.ndarray | None = None,
                 ef_search: int = 128):
        self.item_ids = item_ids
        self.backend = backend
        self._index = index
        self._vectors = vectors
        self._ef_search = ef_search
        self._id_to_pos = {i: p for p, i in enumerate(item_ids)}

    # -- construction -------------------------------------------------------

    @classmethod
    def build(
        cls,
        item_ids: list[str],
        vectors: np.ndarray,
        *,
        m: int = 32,
        ef_construction: int = 200,
        ef_search: int = 128,
        force_backend: str | None = None,
    ) -> "CandidateIndex":
        vectors = np.ascontiguousarray(vectors, dtype=np.float32)
        if force_backend != "numpy":
            try:
                import faiss

                index = faiss.IndexHNSWFlat(vectors.shape[1], m, faiss.METRIC_INNER_PRODUCT)
                index.hnsw.efConstruction = ef_construction
                index.hnsw.efSearch = ef_search
                log.info("building HNSW (M=%d, efC=%d) over %d vectors", m, ef_construction, len(item_ids))
                index.add(vectors)
                return cls(item_ids, "faiss-hnsw", index, vectors, ef_search)
            except ImportError:
                log.warning("faiss not installed; using exact numpy backend")
        return cls(item_ids, "numpy-flat", None, vectors, ef_search)

    # -- query --------------------------------------------------------------

    def search(self, query: np.ndarray, k: int) -> tuple[list[list[str]], np.ndarray]:
        """Return (ids per query, scores). Queries should be unit vectors."""
        query = np.atleast_2d(np.ascontiguousarray(query, dtype=np.float32))
        k = min(k, len(self.item_ids))
        if self.backend == "faiss-hnsw":
            self._index.hnsw.efSearch = self._ef_search
            scores, idx = self._index.search(query, k)
        else:
            sims = query @ self._vectors.T
            idx = np.argpartition(-sims, kth=k - 1, axis=1)[:, :k]
            rows = np.arange(len(query))[:, None]
            order = np.argsort(-sims[rows, idx], axis=1)
            idx = idx[rows, order]
            scores = sims[rows, idx]
        ids = [[self.item_ids[j] for j in row if j >= 0] for row in idx]
        return ids, scores

    def vector_for(self, item_id: str) -> np.ndarray | None:
        pos = self._id_to_pos.get(item_id)
        return None if pos is None or self._vectors is None else self._vectors[pos]

    @property
    def ef_search(self) -> int:
        return self._ef_search

    @ef_search.setter
    def ef_search(self, value: int) -> None:
        self._ef_search = int(value)

    # -- evaluation ---------------------------------------------------------

    def recall_at_k(self, queries: np.ndarray, k: int, *, exact_index: "CandidateIndex" | None = None) -> float:
        """Fraction of the exact top-k that this index returns.

        Quantifies precisely what the approximate index costs, so "we use HNSW"
        is a measured decision rather than an assumption.
        """
        if self._vectors is None:
            raise RuntimeError("recall requires the raw vectors")
        exact = exact_index or CandidateIndex(self.item_ids, "numpy-flat", None, self._vectors)
        got, _ = self.search(queries, k)
        want, _ = exact.search(queries, k)
        hits = sum(len(set(g) & set(w)) for g, w in zip(got, want))
        return hits / max(1, len(want) * k)

    # -- persistence --------------------------------------------------------

    def save(self, directory: Path, *, with_vectors: bool = False) -> None:
        """Persist the index.

        ``with_vectors`` defaults to False because the index is normally built
        from an :class:`~feedrank.retrieval.embed.EmbeddingStore` saved in the
        same directory; writing the matrix twice would double the artifact size
        (78 MB on MIND-small) for no benefit. :meth:`load` reads the store's
        copy when no private one is present.
        """
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        (directory / "index_meta.json").write_text(
            json.dumps(
                {"backend": self.backend, "count": len(self.item_ids), "ef_search": self._ef_search}
            ),
            encoding="utf-8",
        )
        (directory / "index_item_ids.json").write_text(json.dumps(self.item_ids), encoding="utf-8")
        if self.backend == "faiss-hnsw":
            import faiss

            faiss.write_index(self._index, str(directory / "candidates.faiss"))
        if with_vectors and self._vectors is not None:
            np.save(directory / "index_vectors.npy", self._vectors)

    @classmethod
    def load(cls, directory: Path) -> "CandidateIndex":
        directory = Path(directory)
        meta = json.loads((directory / "index_meta.json").read_text(encoding="utf-8"))
        item_ids = json.loads((directory / "index_item_ids.json").read_text(encoding="utf-8"))
        vectors = None
        for candidate in ("index_vectors.npy", "item_vectors.npy"):
            vec_path = directory / candidate
            if vec_path.exists():
                vectors = np.load(vec_path)
                break
        if vectors is not None and len(vectors) != len(item_ids):
            raise ValueError(
                f"vector matrix has {len(vectors)} rows but the index lists "
                f"{len(item_ids)} items -- the artifact directory is inconsistent"
            )
        faiss_path = directory / "candidates.faiss"
        if meta["backend"] == "faiss-hnsw" and faiss_path.exists():
            import faiss

            index = faiss.read_index(str(faiss_path))
            return cls(item_ids, "faiss-hnsw", index, vectors, meta.get("ef_search", 128))
        return cls(item_ids, "numpy-flat", None, vectors, meta.get("ef_search", 128))
