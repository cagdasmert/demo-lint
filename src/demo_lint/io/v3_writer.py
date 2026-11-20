"""Write LeRobotDataset v3.0 files: info.json, stats.json, tasks, episodes metadata, data, video.

Depends on: numpy, pyarrow, av. Used by the corruption injector (rewrites data + meta of a copy)
and the synthetic-dataset generator. `fix` does NOT use this; it goes through LeRobot's own tools.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any, cast

import av
import numpy as np
import numpy.typing as npt
import pyarrow as pa
import pyarrow.parquet as pq
from av.video.stream import VideoStream

from demo_lint.types import FloatArray, GrayU8


def write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=4) + "\n")


def stats_to_json(stats: dict[str, dict[str, FloatArray]]) -> dict[str, dict[str, list[Any]]]:
    out: dict[str, dict[str, list[Any]]] = {}
    for feat, st in stats.items():
        out[feat] = {}
        for k, v in st.items():
            arr = np.asarray(v)
            out[feat][k] = arr.astype(np.int64).tolist() if k == "count" else arr.tolist()
    return out


def write_stats(root: Path, stats: dict[str, dict[str, FloatArray]]) -> None:
    write_json(root / "meta" / "stats.json", stats_to_json(stats))


def write_tasks(root: Path, tasks: dict[int, str]) -> None:
    """meta/tasks.parquet as LeRobot writes it: task_index column + pandas index of task strings."""
    order = sorted(tasks)
    table = pa.table(
        {
            "task_index": pa.array(order, pa.int64()),
            "__index_level_0__": pa.array([tasks[i] for i in order], pa.string()),
        }
    )
    pandas_meta = {
        "index_columns": ["__index_level_0__"],
        "column_indexes": [],
        "columns": [
            {
                "name": "task_index",
                "field_name": "task_index",
                "pandas_type": "int64",
                "numpy_type": "int64",
                "metadata": None,
            },
            {
                "name": "task",
                "field_name": "__index_level_0__",
                "pandas_type": "unicode",
                "numpy_type": "object",
                "metadata": None,
            },
        ],
        "creator": {"library": "pyarrow", "version": pa.__version__},
        "pandas_version": "2.2.3",
    }
    table = table.replace_schema_metadata({b"pandas": json.dumps(pandas_meta).encode()})
    path = root / "meta" / "tasks.parquet"
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(table, path)


def write_parquet(path: Path, table: pa.Table) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(table, path)


def frames_table(columns: dict[str, FloatArray], dtypes: dict[str, str]) -> pa.Table:
    """Build a data-file table. (T,) arrays -> scalar columns, (T, D) -> list<element> columns."""
    arrays: dict[str, pa.Array] = {}
    for name, arr in columns.items():
        dtype = dtypes.get(name, "float32")
        pa_type = pa.from_numpy_dtype(np.dtype(dtype))
        if arr.ndim == 2:
            flat = pa.array(arr.astype(dtype).reshape(-1), type=pa_type)
            offsets = pa.array(np.arange(0, arr.size + 1, arr.shape[1], dtype=np.int32))
            arrays[name] = pa.ListArray.from_arrays(offsets, flat).cast(
                pa.list_(pa.field("element", pa_type))
            )
        else:
            arrays[name] = pa.array(arr.astype(dtype), type=pa_type)
    return pa.table(arrays)


def encode_video(
    path: Path,
    frames: Iterable[npt.NDArray[np.uint8]],
    *,
    fps: float,
    width: int,
    height: int,
    codec: str = "libx264",
    gop: int = 10,
) -> int:
    """Encode (H, W, 3) uint8 RGB frames to an mp4; returns the number of frames written."""
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with av.open(str(path), mode="w") as out:
        stream = cast(VideoStream, out.add_stream(codec, rate=round(fps)))
        stream.width, stream.height, stream.pix_fmt = width, height, "yuv420p"
        stream.codec_context.gop_size = gop
        if codec == "libx264":
            stream.options = {"crf": "18", "preset": "veryfast", "tune": "zerolatency"}
        for rgb in frames:
            frame = av.VideoFrame.from_ndarray(np.ascontiguousarray(rgb), format="rgb24")
            frame.pts = n
            for packet in stream.encode(frame):
                out.mux(packet)
            n += 1
        for packet in stream.encode(None):
            out.mux(packet)
    return n


def gray_to_rgb(frames: GrayU8) -> npt.NDArray[np.uint8]:
    return np.repeat(frames[..., None], 3, axis=-1)


def episodes_meta_table(rows: Sequence[dict[str, Any]], video_keys: Sequence[str]) -> pa.Table:
    """meta/episodes table with the columns load_meta (and LeRobot) read."""
    cols: dict[str, pa.Array] = {
        "episode_index": pa.array([r["episode_index"] for r in rows], pa.int64()),
        "data/chunk_index": pa.array([r.get("data/chunk_index", 0) for r in rows], pa.int64()),
        "data/file_index": pa.array([r.get("data/file_index", 0) for r in rows], pa.int64()),
        "dataset_from_index": pa.array([r["dataset_from_index"] for r in rows], pa.int64()),
        "dataset_to_index": pa.array([r["dataset_to_index"] for r in rows], pa.int64()),
    }
    for k in video_keys:
        for c, typ in (
            ("chunk_index", pa.int64()),
            ("file_index", pa.int64()),
            ("from_timestamp", pa.float64()),
            ("to_timestamp", pa.float64()),
        ):
            col = f"videos/{k}/{c}"
            cols[col] = pa.array([r.get(col, 0) for r in rows], typ)
    cols["tasks"] = pa.array([list(r["tasks"]) for r in rows], pa.list_(pa.string()))
    cols["length"] = pa.array([r["length"] for r in rows], pa.int64())
    extra = sorted({k for r in rows for k in r} - set(cols))
    for k in extra:
        cols[k] = pa.array([r.get(k) for r in rows])
    return pa.table(cols)
