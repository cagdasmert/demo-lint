"""Write a cleaned copy of a dataset with LeRobot's own editing tools (FR-8).

Depends on: lerobot (optional extra `demo-lint[fix]`). Never writes into the source root:
`delete_episodes` builds a new dataset in `out`, and stats are recomputed there.
"""

from __future__ import annotations

import logging
import shutil
from pathlib import Path
from typing import Any

from demo_lint.errors import DemoLintError, MissingDependencyError

log = logging.getLogger(__name__)


def _tools() -> tuple[Any, Any]:
    try:
        from lerobot.datasets import dataset_tools
        from lerobot.datasets.lerobot_dataset import LeRobotDataset
    except ImportError as exc:
        raise MissingDependencyError(
            "`demo-lint fix` uses LeRobot's dataset tools: `uv pip install 'demo-lint[fix]'`"
        ) from exc
    return dataset_tools, LeRobotDataset


def write_without_episodes(
    src: Path, out: Path, drop: list[int], *, recompute_stats: bool, repo_id: str | None = None
) -> None:
    """Copy `src` to `out` minus the `drop` episodes (re-indexed), optionally recomputing the
    numeric statistics in meta/stats.json from the remaining data."""
    dataset_tools, lerobot_dataset = _tools()
    if out.exists() and any(out.iterdir()):
        raise DemoLintError(f"{out} exists and is not empty")
    if out.resolve() == src.resolve():
        raise DemoLintError("--out must differ from the source dataset")
    out_repo = repo_id or f"local/{out.name}"
    if drop:
        source = lerobot_dataset(repo_id=f"local/{src.name}", root=src)
        cleaned = dataset_tools.delete_episodes(
            source, episode_indices=sorted(drop), output_dir=out, repo_id=out_repo
        )
    else:
        log.info("no episodes to drop; copying %s", src)
        shutil.copytree(src, out, ignore=shutil.ignore_patterns(".cache", "demo_lint_faults.json"))
        cleaned = lerobot_dataset(repo_id=out_repo, root=out)
    if recompute_stats:
        dataset_tools.recompute_stats(cleaned, skip_image_video=True)


def load_with_lerobot(root: Path) -> int:
    """Open a dataset with LeRobotDataset (AT-4 smoke check); return its episode count."""
    _, lerobot_dataset = _tools()
    ds = lerobot_dataset(repo_id=f"local/{root.name}", root=root)
    _ = ds[0]
    _ = ds[len(ds) - 1]
    return int(ds.meta.total_episodes)
