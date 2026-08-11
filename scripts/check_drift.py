"""Feature drift (PSI) and score calibration over the evaluation window.

    python scripts/check_drift.py

Reference is the train window, current is dev -- consecutive in time, which is
the comparison a daily monitoring job actually makes. Bin edges come from the
reference only; see feedrank.monitoring.drift for why that matters.
"""

from __future__ import annotations

import argparse
import json
import logging

import numpy as np

import _bootstrap  # noqa: F401
from _bootstrap import setup_logging

from feedrank.config import load_config
from feedrank.features.contract import FEATURE_ORDER
from feedrank.monitoring.calibration import calibration_report
from feedrank.monitoring.drift import psi_report
from feedrank.ranking.dataset import load_training_data
from feedrank.ranking.model import load_ranker

log = logging.getLogger("check_drift")


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--bins", type=int, default=10)
    p.add_argument("--holdout-hours", type=float, default=None)
    p.add_argument("--fail-on-significant", action="store_true",
                   help="Exit non-zero if any feature lands in the 'significant' band.")
    args = p.parse_args()

    setup_logging()
    cfg = load_config()
    cfg.paths.ensure()

    data = load_training_data(cfg.paths.processed / "features", holdout_hours=args.holdout_hours)
    drift = psi_report(data.train, data.dev, list(FEATURE_ORDER), bins=args.bins)

    print()
    print(drift.summary())
    print()

    payload: dict = {"drift": drift.as_dict()}

    # Score drift and calibration decay: the same questions asked of the model's
    # output rather than its input. A stable input distribution with a drifting
    # score distribution points at the model; both drifting points at the data.
    ranker_dir = cfg.paths.artifacts / "ranker"
    if (ranker_dir / "ranker_meta.json").exists():
        artifact = load_ranker(ranker_dir)
        train_scores = artifact.predict(data.X_train)
        dev_scores = artifact.predict(data.X_dev)

        from feedrank.monitoring.drift import band, population_stability_index

        score_psi, _, _, _ = population_stability_index(train_scores, dev_scores, bins=args.bins)
        print(f"score PSI train -> dev: {score_psi:.4f} ({band(score_psi)})")

        cal_train = calibration_report(data.y_train, train_scores)
        cal_dev = calibration_report(data.y_dev, dev_scores)
        print(
            f"Brier skill: train {cal_train.skill_score:+.4f} -> dev {cal_dev.skill_score:+.4f} | "
            f"ECE {cal_train.ece:.4f} -> {cal_dev.ece:.4f}"
        )
        print(
            f"mean predicted {np.mean(dev_scores):.4f} vs observed {np.mean(data.y_dev):.4f} on dev"
        )
        print()
        print(cal_dev.summary())

        payload["score_psi"] = score_psi
        payload["calibration_train"] = {k: v for k, v in cal_train.as_dict().items() if k != "bins"}
        payload["calibration_dev"] = cal_dev.as_dict()
    else:
        log.warning("no ranker artifact; reporting feature drift only")

    (cfg.paths.reports / "drift.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    (cfg.paths.reports / "drift.txt").write_text(drift.summary(), encoding="utf-8")
    log.info("wrote %s", cfg.paths.reports / "drift.json")

    if args.fail_on_significant and any(f.band == "significant" for f in drift.features):
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
