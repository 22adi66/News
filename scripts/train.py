"""Train the ranker, evaluate it, and export a verified serving artifact.

    python scripts/train.py --model lightgbm
    python scripts/train.py --model dcnv2

Three-way temporal split, not two:

    |-------------- train ---------------|--- valid ---|--- dev ---|
                                          ^             ^
                       early stopping +   |             |  reported metrics
                       calibration fit ---'             '--- untouched until the end

The usual two-way split uses dev for early stopping *and* for the headline
number, which quietly tunes the model on the set it is scored against. Carving
a `valid` slice off the end of the train window costs a little training data and
buys a dev number that nothing was selected on.

Every model is reported alongside a random and a pure-popularity scorer, because
an AUC on feed data means little without knowing what popularity alone gets.
"""

from __future__ import annotations

import argparse
import json
import logging
import time

import numpy as np

import _bootstrap  # noqa: F401
from _bootstrap import setup_logging

from feedrank.config import load_config
from feedrank.features.contract import FEATURE_ORDER, FeatureParams
from feedrank.monitoring.calibration import calibration_report
from feedrank.ranking.dataset import TrainingData, load_training_data
from feedrank.ranking.metrics import evaluate
from feedrank.ranking.model import fit_platt, train_ranker
from feedrank.serving.runtime import export_onnx

log = logging.getLogger("train")


def temporal_split(frame, valid_frac: float):
    """Split off the last `valid_frac` of the train window, by time.

    Split at an impression boundary: two rows of the same impression landing on
    opposite sides would let the model see part of a slate it is validated on.
    """
    cutoff = frame["request_ts"].quantile(1.0 - valid_frac)
    fit = frame[frame["request_ts"] < cutoff]
    valid = frame[frame["request_ts"] >= cutoff]
    overlap = set(fit["impression_id"]) & set(valid["impression_id"])
    if overlap:
        valid = valid[~valid["impression_id"].isin(overlap)]
    return fit.reset_index(drop=True), valid.reset_index(drop=True)


def baseline_scores(dev, rng: np.random.Generator) -> dict[str, np.ndarray]:
    return {
        "random": rng.random(len(dev)),
        # "Just show what's popular": smoothed item CTR with no personalisation.
        "popularity": dev["item_ctr_smoothed"].to_numpy(dtype=np.float64),
    }


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default=None, choices=["lightgbm", "dcnv2"])
    p.add_argument("--holdout-hours", type=float, default=None)
    p.add_argument("--valid-frac", type=float, default=0.15)
    p.add_argument("--no-onnx", action="store_true")
    p.add_argument("--no-calibration", action="store_true")
    args = p.parse_args()

    setup_logging()
    cfg = load_config()
    cfg.paths.ensure()
    kind = args.model or cfg.ranking.model

    params_path = cfg.paths.artifacts / "feature_params.json"
    if not params_path.exists():
        raise SystemExit("missing artifacts/feature_params.json -- run scripts/build_features.py first")
    params = FeatureParams.from_json(params_path.read_text(encoding="utf-8"))
    vocab = json.loads((cfg.paths.artifacts / "vocab.json").read_text(encoding="utf-8"))

    data = load_training_data(cfg.paths.processed / "features", holdout_hours=args.holdout_hours)
    log.info(data.describe())

    fit_frame, valid_frame = temporal_split(data.train, args.valid_frac)
    if len(valid_frame) == 0:
        raise SystemExit("validation slice is empty -- lower --valid-frac")
    inner = TrainingData(train=fit_frame, dev=valid_frame)
    log.info(
        "fit %s rows / valid %s rows / dev %s rows",
        f"{len(fit_frame):,}", f"{len(valid_frame):,}", f"{len(data.dev):,}",
    )

    t0 = time.perf_counter()
    artifact = train_ranker(
        inner,
        cfg=cfg.ranking,
        params=params,
        category_vocab=vocab["category"],
        subcategory_vocab=vocab["subcategory"],
        seed=cfg.seed,
        kind=kind,
    )
    train_s = time.perf_counter() - t0
    log.info("trained %s in %.1fs", kind, train_s)

    # -- calibration, fitted on the validation slice ------------------------
    raw_valid = artifact.predict_raw(inner.X_dev)
    pre = calibration_report(inner.y_dev, raw_valid)
    if not args.no_calibration:
        try:
            artifact.calibrator = fit_platt(raw_valid, inner.y_dev)
            post = calibration_report(inner.y_dev, artifact.predict(inner.X_dev))
            log.info(
                "calibrator a=%.4f b=%.4f | valid Brier skill %+.4f -> %+.4f",
                artifact.calibrator["a"], artifact.calibrator["b"],
                pre.skill_score, post.skill_score,
            )
        except ValueError as exc:
            log.warning("skipping calibration: %s", exc)

    # -- evaluation on the untouched dev split ------------------------------
    dev = data.dev.copy()
    scores = artifact.predict(data.X_dev)
    dev["score"] = scores
    model_metrics = evaluate(dev)
    log.info("%s dev: %s", kind, model_metrics.summary())

    rng = np.random.default_rng(cfg.seed)
    baselines = {}
    for name, s in baseline_scores(dev, rng).items():
        tmp = dev.copy()
        tmp["score"] = s
        m = evaluate(tmp)
        baselines[name] = m.as_dict()
        log.info("%-12s dev: %s", name, m.summary())

    calib = calibration_report(data.y_dev, scores)
    calib_raw = calibration_report(data.y_dev, artifact.predict_raw(data.X_dev))
    log.info("dev calibration (calibrated): %s", calib.summary().splitlines()[0])
    log.info("dev calibration (raw):        %s", calib_raw.summary().splitlines()[0])

    importance = {}
    if kind == "lightgbm":
        gains = artifact.model.feature_importance(importance_type="gain")
        importance = {
            name: float(g)
            for name, g in sorted(zip(FEATURE_ORDER, gains), key=lambda kv: -kv[1])
        }
        top = list(importance.items())[:8]
        log.info("top features by gain: %s", ", ".join(f"{n} ({g:,.0f})" for n, g in top))

    artifact.metrics = {
        "model": model_metrics.as_dict(),
        "baselines": baselines,
        "train_seconds": round(train_s, 2),
        "n_fit_rows": int(len(fit_frame)),
        "n_valid_rows": int(len(valid_frame)),
        "n_dev_rows": int(len(data.dev)),
        "feature_importance_gain": importance,
    }
    artifact.calibration = calib.as_dict()

    out = cfg.paths.artifacts / "ranker"
    artifact.save(out)
    log.info("saved artifact to %s", out)

    export = None
    if not args.no_onnx:
        result = export_onnx(artifact, data.X_dev, out)
        export = result.as_dict()
        if result.ok:
            log.info("ONNX export verified (max|delta| = %.3g)", result.max_abs_diff)
        else:
            log.warning("ONNX not used: %s", result.reason)

    report = {
        "variant": cfg.variant,
        "model": kind,
        "spec_hash": artifact.spec,
        "metrics": artifact.metrics,
        "calibrator": artifact.calibrator,
        "calibration_dev": {k: v for k, v in calib.as_dict().items() if k != "bins"},
        "calibration_dev_raw": {k: v for k, v in calib_raw.as_dict().items() if k != "bins"},
        "calibration_bins": calib.as_dict()["bins"],
        "onnx_export": export,
        "feature_params": json.loads(params.to_json()),
    }
    # metrics.json always describes the artifact currently in artifacts/ranker;
    # the per-kind copy is kept so models stay comparable across runs.
    (cfg.paths.reports / "metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    (cfg.paths.reports / f"metrics_{kind}.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )

    lines = [
        f"# Ranking report -- {cfg.variant} / {kind}",
        "",
        model_metrics.summary(),
        "",
        "Baselines (identical grouped protocol):",
    ]
    for name, m in baselines.items():
        lines.append(
            f"  {name:<12} grouped AUC {m['grouped_auc']:.4f} | nDCG@10 {m['ndcg_at_10']:.4f}"
        )
    lines += [
        "",
        f"Brier skill on dev: raw {calib_raw.skill_score:+.4f} -> calibrated {calib.skill_score:+.4f}",
        "",
        calib.summary(),
    ]
    (cfg.paths.reports / "ranking.txt").write_text("\n".join(lines), encoding="utf-8")
    log.info("wrote %s", cfg.paths.reports / "metrics.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
