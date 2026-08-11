"""MIND dataset acquisition and schema.

MIND (Microsoft News Dataset) is released under the Microsoft Research License
Terms for non-commercial research use. This module only downloads it; the
license is the user's to accept. See https://msnews.github.io/.

Layout after `ensure_dataset`::

    data/raw/<variant>/train/{behaviors.tsv,news.tsv}
    data/raw/<variant>/dev/{behaviors.tsv,news.tsv}
"""

from __future__ import annotations

import logging
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import requests

log = logging.getLogger(__name__)

# behaviors.tsv is headerless; these are the documented columns.
BEHAVIORS_COLUMNS = ("impression_id", "user_id", "time", "history", "impressions")

# news.tsv is headerless too.
NEWS_COLUMNS = (
    "news_id",
    "category",
    "subcategory",
    "title",
    "abstract",
    "url",
    "title_entities",
    "abstract_entities",
)

_MIRRORS = (
    "https://mind201910small.blob.core.windows.net/release",
    "https://recodatasets.z20.web.core.windows.net/newsrec",
)

_ARCHIVES = {
    "small": {"train": "MINDsmall_train.zip", "dev": "MINDsmall_dev.zip"},
    "large": {"train": "MINDlarge_train.zip", "dev": "MINDlarge_dev.zip"},
}

MIND_EPOCH_FORMAT = "%m/%d/%Y %I:%M:%S %p"


def parse_mind_time(value: str) -> float:
    """Parse MIND's ``11/15/2019 6:13:42 AM`` into unix seconds (UTC).

    MIND timestamps carry no timezone; we read them as UTC consistently on
    every path so offline and online agree on `request_ts`.
    """
    dt = datetime.strptime(value.strip(), MIND_EPOCH_FORMAT).replace(tzinfo=timezone.utc)
    return dt.timestamp()


def _download(url: str, dest: Path, chunk: int = 1 << 20) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    with requests.get(url, stream=True, timeout=60) as r:
        r.raise_for_status()
        total = int(r.headers.get("content-length", 0))
        seen = 0
        with tmp.open("wb") as fh:
            for block in r.iter_content(chunk_size=chunk):
                fh.write(block)
                seen += len(block)
                if total:
                    pct = 100 * seen / total
                    print(f"\r  {dest.name}: {seen >> 20}/{total >> 20} MiB ({pct:.0f}%)",
                          end="", flush=True)
        print()
    tmp.replace(dest)


def _fetch_split(variant: str, split: str, target: Path) -> None:
    archive = _ARCHIVES[variant][split]
    zip_path = target.parent / archive
    if not zip_path.exists():
        last_error: Exception | None = None
        for mirror in _MIRRORS:
            url = f"{mirror}/{archive}"
            try:
                log.info("downloading %s", url)
                _download(url, zip_path)
                break
            except Exception as exc:  # noqa: BLE001 - try the next mirror
                last_error = exc
                log.warning("mirror failed (%s): %s", mirror, exc)
        else:
            raise RuntimeError(
                f"could not download {archive} from any mirror. Download it "
                f"manually from https://msnews.github.io/ and place it at "
                f"{zip_path}."
            ) from last_error

    target.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path) as zf:
        zf.extractall(target)


def ensure_dataset(root: Path, variant: str = "small") -> dict[str, Path]:
    """Download and unpack MIND if absent. Returns {split: directory}.

    ``variant="synthetic"`` is handled by :mod:`feedrank.data.synthetic` and is
    rejected here so a missing generation step cannot be mistaken for a
    download failure.
    """
    if variant == "synthetic":
        raise ValueError(
            "variant 'synthetic' is generated, not downloaded -- "
            "run `python scripts/make_synthetic.py` first."
        )
    if variant not in _ARCHIVES:
        raise ValueError(f"unknown MIND variant {variant!r}; expected one of {list(_ARCHIVES)}")

    out: dict[str, Path] = {}
    for split in ("train", "dev"):
        target = root / variant / split
        if not (target / "behaviors.tsv").exists():
            _fetch_split(variant, split, target)
        out[split] = target
    return out
