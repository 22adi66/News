"""Run the whole pipeline end to end.

    python scripts/run_all.py --variant synthetic
    python scripts/run_all.py --variant small --model lightgbm

Stages: data -> embeddings -> features -> train -> (serve) -> parity -> loadtest
-> drift. The serving stages start the API themselves, wait for /healthz, and
shut it down afterwards, so the parity and latency reports are produced against
a service this script owns rather than whatever happens to be on the port.
"""

from __future__ import annotations

import argparse
import logging
import subprocess
import sys
import time
from pathlib import Path

import _bootstrap  # noqa: F401
from _bootstrap import setup_logging

from feedrank.config import load_config

log = logging.getLogger("run_all")
SCRIPTS = Path(__file__).resolve().parent


def run(name: str, *args: str) -> None:
    cmd = [sys.executable, str(SCRIPTS / name), *args]
    log.info("$ %s", " ".join([Path(cmd[1]).name, *args]))
    t0 = time.perf_counter()
    result = subprocess.run(cmd, cwd=SCRIPTS.parent)
    if result.returncode != 0:
        raise SystemExit(f"{name} failed with exit code {result.returncode}")
    log.info("  %s finished in %.1fs", name, time.perf_counter() - t0)


def wait_for_health(url: str, timeout: float = 180.0) -> bool:
    import httpx

    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            if httpx.get(f"{url}/healthz", timeout=2.0).status_code == 200:
                return True
        except Exception:  # noqa: BLE001 - not up yet
            pass
        time.sleep(1.0)
    return False


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--variant", default="synthetic")
    p.add_argument("--model", default="lightgbm", choices=["lightgbm", "dcnv2"])
    p.add_argument("--users", type=int, default=1500, help="Synthetic users.")
    p.add_argument("--items", type=int, default=900, help="Synthetic items.")
    p.add_argument("--requests", type=int, default=1500)
    p.add_argument("--concurrency", type=int, default=1)
    p.add_argument("--skip-data", action="store_true")
    p.add_argument("--skip-serving", action="store_true",
                   help="Skip the parity and latency stages (no API is started).")
    args = p.parse_args()

    setup_logging()
    cfg = load_config()
    started = time.perf_counter()

    if not args.skip_data:
        run("prepare_data.py", "--variant", args.variant,
            "--users", str(args.users), "--items", str(args.items))
    run("build_embeddings.py", "--variant", args.variant)
    run("build_features.py", "--variant", args.variant)
    run("train.py", "--model", args.model)

    if not args.skip_serving:
        url = f"http://{cfg.serving.host}:{cfg.serving.port}"
        log.info("starting service at %s", url)
        server = subprocess.Popen(
            [sys.executable, str(SCRIPTS / "serve.py"), "--port", str(cfg.serving.port)],
            cwd=SCRIPTS.parent,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        try:
            if not wait_for_health(url):
                raise SystemExit("service did not become healthy in time")
            log.info("service healthy")
            run("check_parity.py", "--rows", "1000")
            run("loadtest.py", "--requests", str(args.requests),
                "--concurrency", str(args.concurrency), "--candidates", "0",
                "--label", f"faiss_c{args.concurrency}")
        finally:
            server.terminate()
            try:
                server.wait(timeout=15)
            except subprocess.TimeoutExpired:
                server.kill()
            log.info("service stopped")

    run("check_drift.py")

    log.info("pipeline complete in %.1fs", time.perf_counter() - started)
    log.info("reports written to %s", cfg.paths.reports)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
