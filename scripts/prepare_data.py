"""Fetch MIND, or generate the synthetic stand-in.

    python scripts/prepare_data.py --variant small
    python scripts/prepare_data.py --variant synthetic --users 4000 --items 3000
"""

from __future__ import annotations

import argparse
import logging

import _bootstrap  # noqa: F401
from _bootstrap import setup_logging

from feedrank.config import load_config
from feedrank.data.mind import ensure_dataset
from feedrank.data.synthetic import SyntheticSpec, generate

log = logging.getLogger("prepare_data")


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--variant", default=None, choices=["small", "large", "synthetic"])
    p.add_argument("--users", type=int, default=4000)
    p.add_argument("--items", type=int, default=3000)
    p.add_argument("--train-days", type=int, default=6)
    p.add_argument("--dev-days", type=int, default=1)
    args = p.parse_args()

    setup_logging()
    cfg = load_config()
    variant = args.variant or cfg.variant
    cfg.paths.ensure()

    if variant == "synthetic":
        spec = SyntheticSpec(
            n_users=args.users,
            n_items=args.items,
            train_days=args.train_days,
            dev_days=args.dev_days,
            seed=cfg.seed,
        )
        log.info("generating synthetic MIND-format data (%d users, %d items)", spec.n_users, spec.n_items)
        dirs = generate(cfg.paths.raw, spec)
    else:
        log.info("ensuring MIND-%s under %s", variant, cfg.paths.raw)
        dirs = ensure_dataset(cfg.paths.raw, variant)

    for split, path in dirs.items():
        behaviors = path / "behaviors.tsv"
        news = path / "news.tsv"
        n_beh = sum(1 for _ in behaviors.open(encoding="utf-8", errors="replace"))
        n_news = sum(1 for _ in news.open(encoding="utf-8", errors="replace"))
        log.info("%-5s %s: %s impressions, %s news", split, path, f"{n_beh:,}", f"{n_news:,}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
