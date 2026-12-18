from __future__ import annotations

import json
from pathlib import Path

import pytest

from demo_lint.errors import UnsupportedVersionError
from demo_lint.io.dataset import iter_episode_data, load_meta
from demo_lint.io.video import decode_gray_segment


def test_load_meta(small_dataset: Path) -> None:
    m = load_meta(small_dataset)
    assert m.codebase_version == "v3.0" and m.fps == 30
    assert len(m.episodes) == 3 and m.video_keys == ("observation.images.front",)
    assert m.tasks == {0: "pick the cube"}
    e1 = m.episodes[1]
    assert e1.videos["observation.images.front"].from_s == pytest.approx(m.episodes[0].length / 30)


def test_episode_rows_and_video_segments_line_up(small_dataset: Path) -> None:
    m = load_meta(small_dataset)
    for e, d in zip(m.episodes, iter_episode_data(m), strict=True):
        assert d.episode_index == e.episode_index
        assert d.state is not None and d.state.shape == (e.length, 6)
        seg = decode_gray_segment(e.videos["observation.images.front"], m.fps)
        assert seg.frames.shape == (e.length, 48, 64)


def test_version_gate(small_dataset: Path, tmp_path: Path) -> None:
    import shutil

    root = tmp_path / "old"
    shutil.copytree(small_dataset, root)
    info = json.loads((root / "meta/info.json").read_text())
    info["codebase_version"] = "v1.6"  # v2.x and v3.0 are read; older layouts are not
    (root / "meta/info.json").write_text(json.dumps(info))
    with pytest.raises(UnsupportedVersionError, match="v1.6"):
        load_meta(root)
