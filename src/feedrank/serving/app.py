"""FastAPI feed-ranking service.

Request path: fetch user state -> retrieve candidates (FAISS, unless the caller
supplies a slate) -> fetch item state (one MGET) -> build features through the
*shared* contract -> score -> sort -> truncate.

Two things are deliberate:

* The whole candidate set is featurised and scored as one batch. Scoring 200
  candidates one at a time would spend all its time in Python overhead; as a
  single (200, D) matrix it is one BLAS-shaped call.
* ``/debug/features`` returns the feature vector the service actually computed.
  That is what `feedrank.parity` compares against the training matrix, so the
  parity check reads the real serving path rather than a reconstruction of it.
"""

from __future__ import annotations

import logging
import os
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from feedrank.config import Config, load_config
from feedrank.features.contract import FEATURE_ORDER, compute_feature_frame
from feedrank.monitoring.latency import LatencyRecorder
from feedrank.ranking.model import load_ranker
from feedrank.retrieval.index import CandidateIndex
from feedrank.serving.feature_store import open_store
from feedrank.serving.runtime import ScoringRuntime

log = logging.getLogger(__name__)

# Item-state fields the online store holds. `item_vec` is not among them: it
# comes from the in-process index, not from Redis.
_ITEM_STATE_KEYS = (
    "item_category",
    "item_subcategory",
    "item_category_id",
    "item_subcategory_id",
    "item_clicks",
    "item_impressions",
    "item_first_seen_ts",
    "item_title_len",
    "item_abstract_len",
)


# ---------------------------------------------------------------------------
# Schemas
# ---------------------------------------------------------------------------

class RankRequest(BaseModel):
    user_id: str
    request_ts: float | None = Field(
        default=None,
        description="Unix seconds. Defaults to the snapshot time so a demo "
                    "request is scored in the same regime the model was trained in.",
    )
    candidate_ids: list[str] | None = Field(
        default=None, description="Explicit slate. Omit to retrieve with FAISS."
    )
    k: int | None = Field(default=None, description="How many items to return.")
    explain: bool = False


class RankedItem(BaseModel):
    item_id: str
    score: float
    category: str | None = None
    retrieval_score: float | None = None


class RankResponse(BaseModel):
    user_id: str
    request_ts: float
    items: list[RankedItem]
    n_candidates: int
    timings_ms: dict[str, float]
    backend: str


class FeatureDebugRequest(BaseModel):
    user_id: str
    item_ids: list[str]
    request_ts: float


class FeatureDebugResponse(BaseModel):
    feature_order: list[str]
    rows: list[dict[str, float]]
    item_ids: list[str]


# ---------------------------------------------------------------------------
# Service state
# ---------------------------------------------------------------------------

class ServiceState:
    def __init__(self, cfg: Config):
        self.cfg = cfg
        art_dir = cfg.paths.artifacts
        self.artifact = load_ranker(art_dir / "ranker")
        self.runtime = ScoringRuntime.load(
            self.artifact, art_dir / "ranker", prefer=cfg.serving.runtime
        )
        self.store = open_store(cfg)
        self.index = CandidateIndex.load(art_dir / "index")
        self.meta = self.store.get_meta()
        self.t_ref = float(self.meta.get("t_ref", 0.0))
        self.default_ts = float(self.meta.get("snapshot_ts", self.t_ref))
        self.latency = LatencyRecorder()
        log.info(
            "ready: ranker=%s backend=%s store=%s index=%s items=%d",
            self.artifact.kind, self.runtime.backend, self.store.backend,
            self.index.backend, len(self.index.item_ids),
        )

    # -- the request path ---------------------------------------------------

    def rank(self, req: RankRequest) -> tuple[list[dict[str, Any]], dict[str, float], int]:
        cfg = self.cfg
        timings: dict[str, float] = {}
        ts = req.request_ts if req.request_ts is not None else self.default_ts

        t0 = time.perf_counter()
        user_state = self.store.get_user(req.user_id)
        timings["user_state"] = (time.perf_counter() - t0) * 1e3

        t0 = time.perf_counter()
        retrieval_scores: dict[str, float] = {}
        if req.candidate_ids:
            candidates = list(dict.fromkeys(req.candidate_ids))
        else:
            candidates, retrieval_scores = self._retrieve(user_state, cfg.serving.candidate_k)
        timings["retrieval"] = (time.perf_counter() - t0) * 1e3

        if not candidates:
            return [], timings, 0

        t0 = time.perf_counter()
        item_states = self.store.get_items(candidates)
        timings["item_state"] = (time.perf_counter() - t0) * 1e3

        t0 = time.perf_counter()
        frame = self._build_frame(user_state, item_states, candidates, ts)
        X = compute_feature_frame(frame, self.artifact.params).to_numpy(dtype=np.float32)
        timings["features"] = (time.perf_counter() - t0) * 1e3

        t0 = time.perf_counter()
        scores = self.runtime.predict(X)
        timings["score"] = (time.perf_counter() - t0) * 1e3

        t0 = time.perf_counter()
        k = req.k or cfg.serving.return_k
        top = np.argsort(-scores, kind="stable")[:k]
        items = [
            {
                "item_id": candidates[i],
                "score": float(scores[i]),
                "category": item_states[i].get("item_category"),
                "retrieval_score": retrieval_scores.get(candidates[i]),
            }
            for i in top
        ]
        timings["sort"] = (time.perf_counter() - t0) * 1e3
        return items, timings, len(candidates)

    def _retrieve(self, user_state: dict, k: int) -> tuple[list[str], dict[str, float]]:
        vec = user_state.get("user_vec_accum")
        weight = float(user_state.get("user_weight_accum") or 0.0)
        if vec is None or weight <= 0:
            # Cold user: no vector to query with. Fall back to the head of the
            # catalogue so the request still returns a rankable slate; the
            # ranker's popularity features then do the ordering.
            return list(self.index.item_ids[:k]), {}
        query = np.asarray(vec, dtype=np.float32) / weight
        norm = np.linalg.norm(query)
        if norm < 1e-9:
            return list(self.index.item_ids[:k]), {}
        ids, scores = self.index.search((query / norm)[None, :], k)
        return ids[0], {i: float(s) for i, s in zip(ids[0], scores[0])}

    def _build_frame(self, user_state: dict, item_states: list[dict], candidates: list[str],
                     ts: float) -> pd.DataFrame:
        """Assemble the exact column contract the Spark job assembles.

        Built as one dict of full-length columns and handed to the DataFrame
        constructor in a single call. Assigning the twenty-odd columns one at a
        time instead costs ~10 ms per request on a 200-candidate slate: every
        ``frame[col] = ...`` reallocates the block manager and re-runs pandas'
        option lookups, and at this size that overhead dwarfs the arithmetic it
        is wrapping.

        The per-user values are repeated by reference (``[value] * n``), which
        keeps the accumulator dicts identical objects across rows -- what the
        memoisation in the feature contract keys on.
        """
        n = len(candidates)
        cols: dict[str, Any] = {
            key: [state.get(key) for state in item_states] for key in _ITEM_STATE_KEYS
        }
        cols["item_id"] = candidates
        cols["request_ts"] = [ts] * n
        cols["t_ref"] = [self.t_ref] * n
        for key, value in user_state.items():
            cols[key] = [value] * n
        cols["item_vec"] = [self.index.vector_for(i) for i in candidates]
        return pd.DataFrame(cols, copy=False)


# ---------------------------------------------------------------------------
# App
# ---------------------------------------------------------------------------

def create_app(cfg: Config | None = None) -> FastAPI:
    cfg = cfg or load_config()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.svc = ServiceState(cfg)
        yield

    app = FastAPI(title="feedrank", version="0.1.0", lifespan=lifespan)

    @app.get("/healthz")
    def healthz() -> dict[str, Any]:
        svc: ServiceState = app.state.svc
        return {
            "status": "ok",
            "ranker": svc.artifact.kind,
            "runtime": svc.runtime.backend,
            "store": svc.store.backend,
            "index": svc.index.backend,
            "n_items": len(svc.index.item_ids),
            "spec_hash": svc.artifact.spec,
        }

    @app.get("/model")
    def model() -> dict[str, Any]:
        svc: ServiceState = app.state.svc
        return {
            "kind": svc.artifact.kind,
            "spec_hash": svc.artifact.spec,
            "feature_order": list(svc.artifact.feature_order),
            "feature_params": svc.artifact.params.to_json(),
            "metrics": svc.artifact.metrics,
            "calibration": svc.artifact.calibration,
        }

    @app.get("/metrics")
    def metrics() -> dict[str, Any]:
        svc: ServiceState = app.state.svc
        return svc.latency.snapshot()

    @app.post("/rank", response_model=RankResponse)
    def rank(req: RankRequest) -> RankResponse:
        svc: ServiceState = app.state.svc
        started = time.perf_counter()
        try:
            items, timings, n_candidates = svc.rank(req)
        except Exception as exc:  # noqa: BLE001
            log.exception("ranking failed")
            raise HTTPException(status_code=500, detail=str(exc)) from exc
        total = (time.perf_counter() - started) * 1e3
        svc.latency.record(total, n_candidates)
        timings["total"] = total
        return RankResponse(
            user_id=req.user_id,
            request_ts=req.request_ts if req.request_ts is not None else svc.default_ts,
            items=[RankedItem(**i) for i in items],
            n_candidates=n_candidates,
            timings_ms={k: round(v, 3) for k, v in timings.items()},
            backend=svc.runtime.backend,
        )

    @app.post("/debug/features", response_model=FeatureDebugResponse)
    def debug_features(req: FeatureDebugRequest) -> FeatureDebugResponse:
        """The feature vector this service computes, for parity checking."""
        svc: ServiceState = app.state.svc
        user_state = svc.store.get_user(req.user_id)
        item_states = svc.store.get_items(req.item_ids)
        frame = svc._build_frame(user_state, item_states, req.item_ids, req.request_ts)
        feats = compute_feature_frame(frame, svc.artifact.params)
        return FeatureDebugResponse(
            feature_order=list(FEATURE_ORDER),
            rows=[{k: float(v) for k, v in row.items()} for _, row in feats.iterrows()],
            item_ids=req.item_ids,
        )

    return app


def _default_app() -> FastAPI:
    cfg_path = os.environ.get("FEEDRANK_CONFIG")
    return create_app(load_config(Path(cfg_path) if cfg_path else None))


app = _default_app()
