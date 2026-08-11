"""Run the ranking service.

    python scripts/serve.py --port 8000

Single worker by default: the p99 numbers in reports/latency.json are
per-process figures, and adding workers would measure the machine's core count
rather than the request path.
"""

from __future__ import annotations

import argparse

import _bootstrap  # noqa: F401
from _bootstrap import setup_logging

from feedrank.config import load_config


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--host", default=None)
    p.add_argument("--port", type=int, default=None)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--log-level", default="info")
    args = p.parse_args()

    setup_logging()
    cfg = load_config()

    import uvicorn

    uvicorn.run(
        "feedrank.serving.app:app",
        host=args.host or cfg.serving.host,
        port=args.port or cfg.serving.port,
        workers=args.workers,
        log_level=args.log_level,
        access_log=False,   # access logging dominates the latency it measures
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
