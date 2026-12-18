"""LeRobot v2.0 / v2.1 input: a v3 synthetic dataset rewritten in the v2 layout reads back to
the same metadata and the same lint verdicts."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
import pyarrow.compute as pc
import pyarrow.parquet as pq
import pytest

from demo_lint.config import Settings
from demo_lint.core.stats import RunningStats
from demo_lint.errors import DatasetFormatError, DemoLintError
from demo_lint.io.dataset import iter_episode_data, load_meta
from demo_lint.io.v3_writer import encode_video, gray_to_rgb, write_json
from demo_lint.io.video import decode_gray_segment
from demo_lint.pipeline import lint, realign, recompute_stats, trim_idle

DATA = "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet"
VIDEO = "videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4"


def to_v2(src: Path, out: Path, version: str) -> Path:
    """Rewrite a v3 dataset at `src` as a v2.0 or v2.1 dataset at `out` (videos re-encoded)."""
    meta = load_meta(src)
    info = json.loads((src / "meta" / "info.json").read_text())
    info |= {"codebase_version": version, "data_path": DATA, "video_path": VIDEO}
    info |= {"chunks_size": 1000, "total_chunks": 1}
    write_json(out / "meta" / "info.json", info)
    table = pq.read_table(meta.episodes[0].data_file)
    episodes, ep_stats = [], []
    for e in meta.episodes:
        part = table.filter(pc.equal(table["episode_index"], e.episode_index))
        path = out / DATA.format(episode_chunk=0, episode_index=e.episode_index)
        path.parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(part, path)
        for cam, seg in e.videos.items():
            spec = meta.features[cam].shape  # (H, W, 3)
            gray = decode_gray_segment(seg, meta.fps, size=(spec[1], spec[0])).frames
            encode_video(
                out / VIDEO.format(episode_chunk=0, video_key=cam, episode_index=e.episode_index),
                (gray_to_rgb(f) for f in gray),
                fps=meta.fps,
                width=spec[1],
                height=spec[0],
            )
        episodes.append(
            {"episode_index": e.episode_index, "tasks": list(e.tasks), "length": e.length}
        )
    for d in iter_episode_data(meta):
        st = {}
        for f, x in d.numeric.items():
            r = RunningStats()
            r.update(x)
            st[f] = {k: v.tolist() for k, v in r.finalize().items()}
        ep_stats.append({"episode_index": d.episode_index, "stats": st})
    lines = lambda rows: "".join(json.dumps(r) + "\n" for r in rows)  # noqa: E731
    (out / "meta" / "episodes.jsonl").write_text(lines(episodes))
    tasks = [{"task_index": i, "task": t} for i, t in sorted(meta.tasks.items())]
    (out / "meta" / "tasks.jsonl").write_text(lines(tasks))
    if version == "v2.1":
        (out / "meta" / "episodes_stats.jsonl").write_text(lines(ep_stats))
    else:
        shutil.copy(src / "meta" / "stats.json", out / "meta" / "stats.json")
    return out


@pytest.fixture(scope="module")
def v21(multi_dataset: Path, tmp_path_factory: pytest.TempPathFactory) -> Path:
    return to_v2(multi_dataset, tmp_path_factory.mktemp("v21") / "ds", "v2.1")


SETTINGS = Settings.load(thumbnails=False, backend="python")


def test_v21_metadata_matches_v3(multi_dataset: Path, v21: Path) -> None:
    a, b = load_meta(v21), load_meta(multi_dataset)
    assert a.codebase_version == "v2.1" and a.fps == b.fps and a.features == b.features
    assert a.tasks == b.tasks
    assert [(e.episode_index, e.length, e.tasks, e.from_index, e.to_index) for e in a.episodes] == [
        (e.episode_index, e.length, e.tasks, e.from_index, e.to_index) for e in b.episodes
    ]
    e = a.episodes[3]
    seg = e.videos["observation.images.front"]
    assert seg.path.name == "episode_000003.mp4" and seg.from_s == 0.0
    assert seg.to_s == pytest.approx(e.length / a.fps)
    for d2, d3 in zip(iter_episode_data(a), iter_episode_data(b), strict=True):
        np.testing.assert_array_equal(d2.state, d3.state)
    # v2.1 stats: per-episode stats aggregated as LeRobot does = stats over all frames
    full = recompute_stats(b)
    for feat in ("observation.state", "action"):
        for k in ("mean", "std", "min", "max"):
            np.testing.assert_allclose(a.stats[feat][k], full[feat][k], rtol=1e-9, atol=1e-9)


def test_v21_lints_like_v3(multi_dataset: Path, v21: Path) -> None:
    r2, r3 = lint(v21, SETTINGS), lint(multi_dataset, SETTINGS)
    assert [e.verdicts for e in r2.episodes] == [e.verdicts for e in r3.episodes]
    assert r2.dataset_verdicts == r3.dataset_verdicts
    assert r2.dataset.codebase_version == "v2.1"


def test_v20_reads_stats_json(multi_dataset: Path, tmp_path: Path) -> None:
    v20 = to_v2(multi_dataset, tmp_path / "v20", "v2.0")
    meta = load_meta(v20)
    assert meta.codebase_version == "v2.0"
    np.testing.assert_array_equal(
        meta.stats["action"]["mean"], load_meta(multi_dataset).stats["action"]["mean"]
    )


def test_editing_commands_refuse_v2_with_the_way_out(v21: Path, tmp_path: Path) -> None:
    with pytest.raises(DemoLintError, match="convert_dataset_v21_to_v30"):
        realign(v21, tmp_path / "a", {"observation.images.front": 2.0})
    with pytest.raises(DemoLintError, match="push-to-hub=false"):
        trim_idle(v21, tmp_path / "b", {})
    assert not (tmp_path / "a").exists() and not (tmp_path / "b").exists()


def test_bad_jsonl_and_unknown_versions(v21: Path, tmp_path: Path) -> None:
    broken = tmp_path / "broken"
    shutil.copytree(v21, broken)
    (broken / "meta" / "episodes.jsonl").write_text('{"episode_index": 0, "length": 3}\nnot json\n')
    with pytest.raises(DatasetFormatError, match=r"episodes.jsonl:2"):
        load_meta(broken)
    info = json.loads((broken / "meta" / "info.json").read_text())
    (broken / "meta" / "info.json").write_text(json.dumps(info | {"codebase_version": "v1.6"}))
    with pytest.raises(DemoLintError, match="v2.0, v2.1, v3.0"):
        load_meta(broken)
