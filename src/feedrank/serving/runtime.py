"""Scoring runtime: ONNX when it is provably equivalent, native otherwise.

Exporting a model to ONNX is easy; *proving the export did not change the
model* is the part that matters, and it is skipped often enough that a
serving-time regression from a silent conversion difference is a real failure
mode. :func:`export_onnx` converts, then re-scores a held-out sample through
both paths and refuses the artifact if the maximum absolute probability
difference exceeds ``tolerance``.

So the backend recorded in the latency report is a measured outcome, not a
claim: if the ONNX graph disagreed with LightGBM, the service runs native and
says so.

Measured on this project (see `reports/metrics.json`): the LightGBM export does
*not* pass. 99.7% of rows agree to ~5e-8, but roughly 0.3% diverge by up to
0.6 in probability. The cause is precision, not a converter bug: ONNX's
``TreeEnsemble`` stores split thresholds as float32 while LightGBM keeps them
as float64. Several of these features are exact ratios that pile up on discrete
values (``cat_affinity`` is exactly 0 or exactly 1 for a large share of rows),
and LightGBM places thresholds at midpoints that round, in float32, to the data
value itself -- so ``x <= threshold`` flips and the row lands in a different
leaf with an unrelated prediction.

A max-only gate would look like a rounding nit here; the percentile breakdown
is what shows it is a bimodal "mostly exact, occasionally a different leaf"
failure, which is not something to wave through on a model that ranks a feed.
The DCNv2 export is dense float arithmetic with no branch decisions and passes
cleanly, so it serves through ONNX.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np

log = logging.getLogger(__name__)

ONNX_FILENAME = "ranker.onnx"
ONNX_REPORT = "onnx_export.json"


@dataclass
class ExportResult:
    ok: bool
    reason: str
    max_abs_diff: float | None = None
    n_checked: int = 0
    # The max alone cannot distinguish "uniformly slightly off" from "almost
    # exact except for a handful of rows that flipped a tree branch" -- and
    # those two call for different decisions, so record the shape of the
    # disagreement, not just its worst point.
    diff_percentiles: dict[str, float] | None = None
    n_exceeding: int = 0
    frac_exceeding: float = 0.0

    def as_dict(self) -> dict:
        return {
            "ok": self.ok,
            "reason": self.reason,
            "max_abs_diff": self.max_abs_diff,
            "n_checked": self.n_checked,
            "diff_percentiles": self.diff_percentiles,
            "n_exceeding": self.n_exceeding,
            "frac_exceeding": self.frac_exceeding,
        }


def export_onnx(artifact, sample: np.ndarray, directory: Path, *, tolerance: float = 1e-4) -> ExportResult:
    """Convert the ranker to ONNX and verify it against the native model."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    target = directory / ONNX_FILENAME
    n_features = len(artifact.feature_order)
    sample = np.ascontiguousarray(sample[:4096], dtype=np.float32)

    try:
        if artifact.kind == "lightgbm":
            # Must be onnxmltools' own FloatTensorType -- the converter type-checks
            # against its copy and rejects the identical class from
            # onnxconverter_common.
            from onnxmltools.convert.common.data_types import FloatTensorType
            from onnxmltools.convert import convert_lightgbm

            onnx_model = convert_lightgbm(
                artifact.model,
                initial_types=[("input", FloatTensorType([None, n_features]))],
                zipmap=False,
                target_opset=15,
            )
        elif artifact.kind == "dcnv2":
            import torch

            dummy = torch.from_numpy(sample[:8])
            torch.onnx.export(
                artifact.model,
                dummy,
                target.as_posix(),
                input_names=["input"],
                output_names=["logit"],
                dynamic_axes={"input": {0: "batch"}, "logit": {0: "batch"}},
                opset_version=18,
            )
            onnx_model = None
        else:
            return ExportResult(False, f"no exporter for kind {artifact.kind!r}")

        if onnx_model is not None:
            target.write_bytes(onnx_model.SerializeToString())
    except Exception as exc:  # noqa: BLE001 - converter availability varies
        return ExportResult(False, f"conversion failed: {exc}")

    # -- verification ------------------------------------------------------
    try:
        import onnxruntime as ort

        sess = ort.InferenceSession(str(target), providers=["CPUExecutionProvider"])
        # Compare *raw* model output: the calibrator is applied outside the
        # graph on both paths, so including it would mask a graph difference
        # behind a monotone squash.
        onnx_scores = _run_session(sess, sample, artifact.kind)
        native_scores = artifact.predict_raw(sample)
        deltas = np.abs(onnx_scores - native_scores)
        diff = float(np.max(deltas))
    except Exception as exc:  # noqa: BLE001
        target.unlink(missing_ok=True)
        return ExportResult(False, f"verification failed: {exc}")

    pct = {
        f"p{q:g}": float(np.percentile(deltas, q)) for q in (50, 90, 99, 99.9)
    }
    n_bad = int((deltas > tolerance).sum())
    frac_bad = float(n_bad / max(1, deltas.size))

    if not np.isfinite(diff) or diff > tolerance:
        target.unlink(missing_ok=True)
        return ExportResult(
            False,
            f"ONNX output diverges from native by {diff:.3g} (> {tolerance:g}) on "
            f"{n_bad}/{deltas.size} rows ({100 * frac_bad:.3f}%); keeping native",
            diff,
            len(sample),
            pct,
            n_bad,
            frac_bad,
        )

    result = ExportResult(
        True, "verified against native model", diff, len(sample), pct, n_bad, frac_bad
    )
    (directory / ONNX_REPORT).write_text(json.dumps(result.as_dict(), indent=2), encoding="utf-8")
    log.info("ONNX export verified: max|delta| = %.3g over %d rows", diff, len(sample))
    return result


def _run_session(sess, X: np.ndarray, kind: str) -> np.ndarray:
    name = sess.get_inputs()[0].name
    outputs = sess.run(None, {name: np.ascontiguousarray(X, dtype=np.float32)})
    if kind == "dcnv2":
        logits = np.asarray(outputs[0]).ravel()
        return 1.0 / (1.0 + np.exp(-logits))
    # LightGBM binary export emits [label, probabilities]; take P(click).
    for out in outputs:
        arr = np.asarray(out)
        if arr.ndim == 2 and arr.shape[1] == 2:
            return arr[:, 1].astype(np.float64)
    arr = np.asarray(outputs[-1]).ravel()
    return arr.astype(np.float64)


class ScoringRuntime:
    """Uniform ``predict`` over whichever backend is actually in use."""

    def __init__(self, artifact, backend: str, session=None):
        self.artifact = artifact
        self.backend = backend
        self._session = session
        self._input = session.get_inputs()[0].name if session is not None else None

    @classmethod
    def load(cls, artifact, directory: Path, *, prefer: str = "auto") -> "ScoringRuntime":
        directory = Path(directory)
        onnx_path = directory / ONNX_FILENAME
        if prefer in ("auto", "onnx") and onnx_path.exists():
            try:
                import onnxruntime as ort

                opts = ort.SessionOptions()
                # A feed request scores a few hundred rows; the work is too
                # small to parallelise profitably, and letting ORT spin up
                # threads per request adds scheduling jitter straight into p99.
                opts.intra_op_num_threads = 1
                opts.inter_op_num_threads = 1
                sess = ort.InferenceSession(
                    str(onnx_path), sess_options=opts, providers=["CPUExecutionProvider"]
                )
                return cls(artifact, "onnx", sess)
            except Exception as exc:  # noqa: BLE001
                log.warning("failed to open ONNX session (%s); using native", exc)
        if prefer == "onnx":
            raise RuntimeError(f"ONNX runtime requested but unavailable at {onnx_path}")
        return cls(artifact, "native")

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Calibrated probabilities, whichever backend produced the raw score."""
        if self.backend == "onnx":
            raw = _run_session(self._session, X, self.artifact.kind)
            return self.artifact.apply_calibration(raw)
        return self.artifact.predict(X)
