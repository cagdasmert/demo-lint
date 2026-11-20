"""LeRobotDataset v3.0 reader: meta/info.json, meta/stats.json, meta/tasks.parquet,
meta/episodes/*.parquet, data/*.parquet. Read-only; never writes into the dataset root.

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

SUPPORTED_VERSIONS = ("v3.0",)
NUMERIC_DTYPES = {"float32", "float64", "float16", "int64", "int32", "int16", "int8", "bool"}
BOOKKEEPING = ("timestamp", "frame_index", "episode_index", "index", "task_index")


def load_meta(root: Path) -> DatasetMeta:
    """Read every metadata file of a v3.0 dataset rooted at `root`."""
    info_path = root / "meta" / "info.json"
    if not info_path.is_file():
        raise DatasetFormatError(f"{root}: no meta/info.json (is this a LeRobot dataset?)")
    info = json.loads(info_path.read_text())
    version = str(info.get("codebase_version", "?"))
    if version not in SUPPORTED_VERSIONS:
        hint = " (v2.1 support is planned, FR-10)" if version.startswith("v2") else ""
        raise UnsupportedVersionError(
            f"{root}: codebase_version {version} not supported; need {SUPPORTED_VERSIONS}{hint}"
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

    Peak memory is one data file's numeric columns (v3 caps files at data_files_size_in_mb).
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
