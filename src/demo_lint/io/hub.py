"""Resolve a dataset source: a local directory, or a Hugging Face Hub repo id (downloaded).

Depends on: huggingface_hub. Network access happens only in `fetch_hub_dataset`, which the CLI
calls explicitly; nothing else in the package touches the network.
"""

from __future__ import annotations

import re
from pathlib import Path

from demo_lint.errors import DatasetFormatError

REPO_ID = r"^[A-Za-z0-9][\w.-]*/[\w.-]+$"


def is_hub_id(source: str) -> bool:
    return not Path(source).exists() and bool(re.match(REPO_ID, source))


def fetch_hub_dataset(repo_id: str, *, cache_dir: Path | None, revision: str | None = None) -> Path:
    """Download (or reuse the cached snapshot of) a Hub dataset repo; return its local root."""
    from huggingface_hub import snapshot_download

    path = snapshot_download(repo_id, repo_type="dataset", revision=revision, cache_dir=cache_dir)
    return Path(path)


def resolve_source(source: str, *, cache_dir: Path | None) -> Path:
    if Path(source).is_dir():
        return Path(source)
    if is_hub_id(source):
        return fetch_hub_dataset(source, cache_dir=cache_dir)
    raise DatasetFormatError(f"{source}: not a directory and not a Hub repo id (owner/name)")
