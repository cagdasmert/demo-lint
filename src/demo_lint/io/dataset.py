"""LeRobotDataset reader, read-only; never writes into the dataset root.

v3.0: meta/info.json, meta/stats.json, meta/tasks.parquet, meta/episodes/*.parquet, multi-episode
data and video files.
v2.0 / v2.1: meta/info.json, meta/episodes.jsonl, meta/tasks.jsonl, one data parquet and one mp4
per camera for each episode (paths from info.json's data_path/video_path templates, chunked by
`chunks_size`). Stats: v2.0's meta/stats.json, or for v2.1 the per-episode
meta/episodes_stats.jsonl aggregated the way LeRobot does it (count-weighted mean, pooled
variance, min of mins, max of maxes). Both map onto the same DatasetMeta, so every check runs
unchanged; a v2 episode's video segment is its whole file, from 0 s.

Depends on: numpy, pyarrow. All format knowledge lives in this module (PRD §10: loader isolated).
"""

from __future__ import annotations

import json
import logging
from collections import defaultdict
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from demo_lint.errors import DatasetFormatError, UnsupportedVersionError
from demo_lint.types import (
    DatasetMeta,
    EpisodeData,
    EpisodeMeta,
    FeatureSpec,
    FloatArray,
    VideoSegment,
)

log = logging.getLogger(__name__)

SUPPORTED_VERSIONS = ("v2.0", "v2.1", "v3.0")
V2_VERSIONS = ("v2.0", "v2.1")
NUMERIC_DTYPES = {"float32", "float64", "float16", "int64", "int32", "int16", "int8", "bool"}
BOOKKEEPING = ("timestamp", "frame_index", "episode_index", "index", "task_index")


def load_meta(root: Path) -> DatasetMeta:
    """Read every metadata file of a v2.0, v2.1 or v3.0 dataset rooted at `root`."""
    info_path = root / "meta" / "info.json"
    if not info_path.is_file():
        raise DatasetFormatError(f"{root}: no meta/info.json (is this a LeRobot dataset?)")
    info = json.loads(info_path.read_text())
    version = str(info.get("codebase_version", "?"))
    if version not in SUPPORTED_VERSIONS:
        raise UnsupportedVersionError(
            f"{root}: codebase_version {version} not supported; need one of "
            f"{', '.join(SUPPORTED_VERSIONS)}"
        )
    fps = float(info["fps"])
    features = {
        name: FeatureSpec(
            name=name,
            dtype=str(spec["dtype"]),
            shape=tuple(int(s) for s in spec.get("shape", ())),
            names=_names(spec.get("names")),
        )
        for name, spec in info["features"].items()
    }
    video_keys = tuple(k for k, f in features.items() if f.dtype == "video")
    codecs = {k: (info["features"][k].get("info") or {}).get("video.codec") for k in video_keys}
    if version in V2_VERSIONS:
        stats = (
            _load_stats(root / "meta" / "stats.json")
            if (root / "meta" / "stats.json").is_file()
            else _aggregate_episode_stats(root / "meta" / "episodes_stats.jsonl")
        )
        tasks = _load_tasks_jsonl(root / "meta" / "tasks.jsonl")
        episodes = _load_episodes_v2(
            root,
            fps=fps,
            data_path=str(info["data_path"]),
            video_path=str(info.get("video_path") or ""),
            chunks_size=int(info.get("chunks_size", 1000)),
            video_keys=video_keys,
            codecs=codecs,
        )
    else:
        stats = _load_stats(root / "meta" / "stats.json")
        tasks = _load_tasks(root / "meta" / "tasks.parquet")
        episodes = _load_episodes(
            root,
            data_path=str(info["data_path"]),
            video_path=str(info.get("video_path") or ""),
            video_keys=video_keys,
            codecs=codecs,
        )
    return DatasetMeta(
        root=root,
        codebase_version=version,
        robot_type=info.get("robot_type"),
        fps=fps,
        features=features,
        video_keys=video_keys,
        total_episodes=int(info.get("total_episodes", len(episodes))),
        total_frames=int(info.get("total_frames", sum(e.length for e in episodes))),
        stats=stats,
        tasks=tasks,
        episodes=episodes,
    )


def numeric_features(meta: DatasetMeta) -> tuple[str, ...]:
    return tuple(k for k, f in meta.features.items() if f.dtype in NUMERIC_DTYPES)


def iter_episode_data(
    meta: DatasetMeta, episodes: Sequence[EpisodeMeta] | None = None
) -> Iterator[EpisodeData]:
    """Yield one EpisodeData per episode, grouped by data file (each file is read once).

    Peak memory is one data file's numeric columns (v3 caps files at data_files_size_in_mb; v2
    has one file per episode).
    """
    eps = list(meta.episodes if episodes is None else episodes)
    by_file: dict[Path, list[EpisodeMeta]] = defaultdict(list)
    for e in eps:
        by_file[e.data_file].append(e)
    cols = list(numeric_features(meta))
    for path, file_eps in by_file.items():
        table = read_data_table(path, cols)
        ep_col = table.column("episode_index").to_numpy()
        for e in file_eps:
            rows = np.flatnonzero(ep_col == e.episode_index)
            if rows.size == 0:
                raise DatasetFormatError(f"{path}: no rows for episode {e.episode_index}")
            yield episode_from_table(meta, e.episode_index, table.take(pa.array(rows)))


def read_data_table(path: Path, columns: Sequence[str]) -> pa.Table:
    if not path.is_file():
        raise DatasetFormatError(f"missing data file {path}")
    schema = pq.read_schema(path)
    present = [c for c in columns if c in schema.names]
    if "episode_index" not in present:
        raise DatasetFormatError(f"{path}: no episode_index column")
    return pq.read_table(path, columns=present)


def episode_from_table(meta: DatasetMeta, episode_index: int, table: pa.Table) -> EpisodeData:
    numeric: dict[str, FloatArray] = {}
    for name in table.column_names:
        numeric[name] = column_to_numpy(table.column(name))
    if "timestamp" not in numeric:
        raise DatasetFormatError(f"episode {episode_index}: no timestamp column")
    ts = numeric["timestamp"].reshape(-1)
    state = numeric.get(meta.state_key) if meta.state_key else None
    action = numeric.get(meta.action_key) if meta.action_key else None
    return EpisodeData(
        episode_index=episode_index,
        timestamps=ts,
        state=_as_2d(state),
        action=_as_2d(action),
        numeric=numeric,
    )


def column_to_numpy(col: pa.ChunkedArray) -> FloatArray:
    """Scalar column -> (T,), list / fixed-size-list column -> (T, D); always float64."""
    arr = col.combine_chunks() if isinstance(col, pa.ChunkedArray) else col
    if pa.types.is_list(arr.type) or pa.types.is_large_list(arr.type):
        n = len(arr)
        flat = pc.list_flatten(arr).to_numpy(zero_copy_only=False).astype(np.float64)
        if n == 0:
            return np.zeros((0, 0))
        out: FloatArray = flat.reshape(n, -1)
        return out
    if pa.types.is_fixed_size_list(arr.type):
        n = len(arr)
        flat = arr.flatten().to_numpy(zero_copy_only=False).astype(np.float64)
        fixed: FloatArray = flat.reshape(n, arr.type.list_size)
        return fixed
    return np.asarray(arr.to_numpy(zero_copy_only=False), dtype=np.float64)


def _as_2d(x: FloatArray | None) -> FloatArray | None:
    if x is None:
        return None
    return x[:, None] if x.ndim == 1 else x


def _names(raw: Any) -> tuple[str, ...] | None:
    if isinstance(raw, list) and all(isinstance(n, str) for n in raw):
        return tuple(raw)
    if isinstance(raw, dict):  # older layouts: {"motors": [...]}
        vals = next(iter(raw.values()), None)
        if isinstance(vals, list):
            return tuple(str(v) for v in vals)
    return None


def _load_stats(path: Path) -> dict[str, dict[str, FloatArray]]:
    if not path.is_file():
        log.debug("%s missing; L013 will report it", path)
        return {}
    raw = json.loads(path.read_text())
    out: dict[str, dict[str, FloatArray]] = {}
    for feat, stats in raw.items():
        if not isinstance(stats, dict):
            continue
        out[feat] = {k: np.asarray(v, dtype=np.float64) for k, v in stats.items()}
    return out


def _load_tasks(path: Path) -> dict[int, str]:
    if not path.is_file():
        return {}
    t = pq.read_table(path)
    if "task_index" not in t.column_names:
        raise DatasetFormatError(f"{path}: no task_index column")
    str_cols = [n for n in t.column_names if pa.types.is_string(t.schema.field(n).type)]
    if not str_cols:
        raise DatasetFormatError(f"{path}: no task string column")
    idx = t.column("task_index").to_pylist()
    names = t.column(str_cols[0]).to_pylist()
    return {int(i): str(s) for i, s in zip(idx, names, strict=True)}


def _load_episodes(
    root: Path,
    *,
    data_path: str,
    video_path: str,
    video_keys: tuple[str, ...],
    codecs: dict[str, str | None],
) -> tuple[EpisodeMeta, ...]:
    files = sorted((root / "meta" / "episodes").glob("chunk-*/file-*.parquet"))
    if not files:
        raise DatasetFormatError(f"{root}: no meta/episodes/chunk-*/file-*.parquet")
    wanted = ["episode_index", "length", "tasks", "data/chunk_index", "data/file_index"]
    wanted += ["dataset_from_index", "dataset_to_index"]
    for k in video_keys:
        wanted += [f"videos/{k}/{c}" for c in ("chunk_index", "file_index")]
        wanted += [f"videos/{k}/{c}" for c in ("from_timestamp", "to_timestamp")]
    rows: list[dict[str, Any]] = []
    for f in files:
        names = pq.read_schema(f).names
        missing = [c for c in wanted if c not in names]
        if missing:
            raise DatasetFormatError(f"{f}: missing columns {missing}")
        rows.extend(pq.read_table(f, columns=wanted).to_pylist())
    rows.sort(key=lambda r: int(r["episode_index"]))
    episodes = []
    for r in rows:
        data_file = root / data_path.format(
            chunk_index=int(r["data/chunk_index"]), file_index=int(r["data/file_index"])
        )
        videos = {
            k: VideoSegment(
                path=root
                / video_path.format(
                    video_key=k,
                    chunk_index=int(r[f"videos/{k}/chunk_index"]),
                    file_index=int(r[f"videos/{k}/file_index"]),
                ),
                from_s=float(r[f"videos/{k}/from_timestamp"]),
                to_s=float(r[f"videos/{k}/to_timestamp"]),
                codec=codecs.get(k),
            )
            for k in video_keys
        }
        episodes.append(
            EpisodeMeta(
                episode_index=int(r["episode_index"]),
                length=int(r["length"]),
                tasks=tuple(str(t) for t in (r["tasks"] or ())),
                data_file=data_file,
                from_index=int(r["dataset_from_index"]),
                to_index=int(r["dataset_to_index"]),
                videos=videos,
            )
        )
    return tuple(episodes)


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        raise DatasetFormatError(f"missing {path}")
    out = []
    for n, line in enumerate(path.read_text().splitlines(), 1):
        if not line.strip():
            continue
        try:
            item = json.loads(line)
        except json.JSONDecodeError as exc:
            raise DatasetFormatError(f"{path}:{n}: not JSON ({exc.msg})") from exc
        if not isinstance(item, dict):
            raise DatasetFormatError(f"{path}:{n}: expected an object")
        out.append(item)
    return out


def _load_tasks_jsonl(path: Path) -> dict[int, str]:
    if not path.is_file():
        return {}
    return {int(r["task_index"]): str(r["task"]) for r in _read_jsonl(path)}


def _aggregate_episode_stats(path: Path) -> dict[str, dict[str, FloatArray]]:
    """v2.1: dataset stats from meta/episodes_stats.jsonl, combined as LeRobot combines them."""
    if not path.is_file():
        log.debug("%s missing; L013 will report it", path)
        return {}
    per_feat: dict[str, list[dict[str, FloatArray]]] = defaultdict(list)
    for row in _read_jsonl(path):
        for feat, st in (row.get("stats") or {}).items():
            if isinstance(st, dict) and {"mean", "std", "min", "max", "count"} <= set(st):
                per_feat[feat].append({k: np.asarray(v, dtype=np.float64) for k, v in st.items()})
    out: dict[str, dict[str, FloatArray]] = {}
    for feat, items in per_feat.items():
        counts = np.stack([np.ravel(i["count"])[:1] for i in items]).reshape(-1)
        means = np.stack([i["mean"] for i in items])
        var = np.stack([i["std"] ** 2 for i in items])
        w = counts.reshape((-1,) + (1,) * (means.ndim - 1))
        total = float(counts.sum())
        mean = (means * w).sum(axis=0) / total
        pooled = ((var + (means - mean) ** 2) * w).sum(axis=0) / total
        out[feat] = {
            "mean": mean,
            "std": np.sqrt(pooled),
            "min": np.min(np.stack([i["min"] for i in items]), axis=0),
            "max": np.max(np.stack([i["max"] for i in items]), axis=0),
            "count": np.array([total]),
        }
    return out


def _load_episodes_v2(
    root: Path,
    *,
    fps: float,
    data_path: str,
    video_path: str,
    chunks_size: int,
    video_keys: tuple[str, ...],
    codecs: dict[str, str | None],
) -> tuple[EpisodeMeta, ...]:
    rows = sorted(
        _read_jsonl(root / "meta" / "episodes.jsonl"), key=lambda r: int(r["episode_index"])
    )
    if not rows:
        raise DatasetFormatError(f"{root}: meta/episodes.jsonl lists no episodes")
    episodes = []
    start = 0
    for r in rows:
        ep, length = int(r["episode_index"]), int(r["length"])
        chunk = ep // max(1, chunks_size)
        videos = {
            k: VideoSegment(
                path=root / video_path.format(episode_chunk=chunk, video_key=k, episode_index=ep),
                from_s=0.0,
                to_s=length / fps,
                codec=codecs.get(k),
            )
            for k in video_keys
        }
        tasks = r.get("tasks") or ()
        episodes.append(
            EpisodeMeta(
                episode_index=ep,
                length=length,
                tasks=tuple(str(t) for t in ([tasks] if isinstance(tasks, str) else tasks)),
                data_file=root / data_path.format(episode_chunk=chunk, episode_index=ep),
                from_index=start,
                to_index=start + length,
                videos=videos,
            )
        )
        start += length
    return tuple(episodes)
