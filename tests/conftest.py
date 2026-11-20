from __future__ import annotations

import hashlib
from pathlib import Path

import pytest

from demo_lint.pipeline import make_synthetic_dataset


def tree_hash(root: Path) -> str:
    h = hashlib.sha256()
    for p in sorted(root.rglob("*")):
        if p.is_file():
            h.update(str(p.relative_to(root)).encode())
            h.update(p.read_bytes())
    return h.hexdigest()


@pytest.fixture(scope="session")
def small_dataset(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """3 clean synthetic episodes, one camera (the PRD §12 fixture)."""
    return make_synthetic_dataset(tmp_path_factory.mktemp("small") / "ds", n_episodes=3, seed=1)


@pytest.fixture(scope="session")
def multi_dataset(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """12 clean synthetic episodes, two cameras: enough for one episode per fault."""
    return make_synthetic_dataset(
        tmp_path_factory.mktemp("multi") / "ds",
        n_episodes=12,
        seconds=4.0,
        cameras=("observation.images.front", "observation.images.wrist"),
        seed=7,
    )
