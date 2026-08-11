"""Compare training-time and serving-time feature vectors.

    python scripts/serve.py &
    python scripts/check_parity.py --rows 500

Exits non-zero on any violation, so it works as a release gate.

Rows are restricted to the cutoff bucket (see --cut-bucket-only). That is the
only window where the offline row and the online snapshot describe the same
instant: the snapshot holds state as of the cutoff, so a row from Tuesday
legitimately disagrees with it and comparing them would report a failure that
is really correct behaviour.
"""

from __future__ import annotations

import argparse
import json
import logging

import _bootstrap  # noqa: F401
from _bootstrap import setup_logging

from feedrank.config import load_config
from feedrank.parity.check import DEFAULT_ATOL, DEFAULT_RTOL, run_parity_check, write_report
from feedrank.ranking.dataset import read_feature_table

log = logging.getLogger("check_parity")


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--url", default=None, help="Service base URL.")
    p.add_argument("--rows", type=int, default=500)
    p.add_argument("--atol", type=float, default=DEFAULT_ATOL)
    p.add_argument("--rtol", type=float, default=DEFAULT_RTOL)
    p.add_argument("--all-rows", action="store_true",
                   help="Compare across the whole table. Expected to fail: see the module docstring.")
    args = p.parse_args()

    setup_logging()
    cfg = load_config()
    url = args.url or f"http://{cfg.serving.host}:{cfg.serving.port}"

    features = read_feature_table(cfg.paths.processed / "features")
    meta = json.loads((cfg.paths.reports / "features.json").read_text(encoding="utf-8"))
    cut_ts = float(meta["snapshot_ts"])
    bucket = int(meta["bucket_seconds"])

    if not args.all_rows:
        # The cutoff bucket, and within it each user's first impression -- at
        # that point no event has occurred since the snapshot was taken, on
        # either the user or the item side.
        in_bucket = features[
            (features["request_ts"] >= cut_ts) & (features["request_ts"] < cut_ts + bucket)
        ]
        if in_bucket.empty:
            raise SystemExit(
                f"no rows in the cutoff bucket [{cut_ts}, {cut_ts + bucket}) -- "
                "rebuild features or pass --all-rows"
            )
        # Every candidate of that impression, not one row per user: `idxmin`
        # would pick a single row and shrink the comparison ~20x.
        first_ts = in_bucket.groupby("user_id")["request_ts"].transform("min")
        candidates = in_bucket[in_bucket["request_ts"] == first_ts]
        log.info(
            "cutoff bucket holds %s rows across %s users; comparing up to %d",
            f"{len(in_bucket):,}", f"{candidates['user_id'].nunique():,}", args.rows,
        )
    else:
        candidates = features
        log.warning("--all-rows: differences from snapshot staleness are expected")

    report = run_parity_check(
        candidates,
        url,
        n_rows=args.rows,
        seed=cfg.seed,
        atol=args.atol,
        rtol=args.rtol,
        as_of_latest=False,   # already restricted above
    )
    print()
    print(report.summary())
    print()

    out = cfg.paths.reports / "parity.json"
    write_report(report, out)
    log.info("wrote %s", out)
    return 0 if report.passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
