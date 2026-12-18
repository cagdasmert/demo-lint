"""Read ROS 2 bags in MCAP format: joint streams to numpy, camera topics to RGB frames.

Depends on: mcap, mcap-ros2-support (the `ros2` extra; CDR decoding without a ROS install), av
(JPEG/PNG decoding). No business logic: alignment to rows lives in core/resample.py.

Supported messages:
- joint streams: sensor_msgs/msg/JointState (`position`, reordered by `name`),
  std_msgs/msg/Float64MultiArray and Float32MultiArray (`data`, in order; no header, so their
  time is the log time);
- cameras: sensor_msgs/msg/CompressedImage (jpeg/png) and sensor_msgs/msg/Image (rgb8, bgr8,
  rgba8, bgra8, mono8).
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

from demo_lint.errors import DatasetFormatError, MissingDependencyError
from demo_lint.types import FloatArray

JOINT_TYPES = (
    "sensor_msgs/msg/JointState",
    "std_msgs/msg/Float64MultiArray",
    "std_msgs/msg/Float32MultiArray",
)
IMAGE_TYPES = ("sensor_msgs/msg/CompressedImage", "sensor_msgs/msg/Image")
RGB = npt.NDArray[np.uint8]


@dataclass(frozen=True, slots=True)
class JointStream:
    t_ns: npt.NDArray[np.int64]  # (N,) message time, file order
    values: FloatArray  # (N, D)
    names: tuple[str, ...]  # D joint names ("0", "1", ... for arrays without names)
    header_time: bool  # True: t_ns is the header stamp; False: the recorder's log time


@dataclass(frozen=True, slots=True)
class ImageStream:
    t_ns: npt.NDArray[np.int64]  # (N,) per image, file order
    width: int
    height: int
    header_time: bool


@dataclass(frozen=True, slots=True)
class _Msg:
    ros_msg: Any
    kind: str  # message type, e.g. sensor_msgs/msg/JointState
    log_time_ns: int


def _messages(path: Path, topic: str) -> Iterator[_Msg]:
    """Decoded messages of one topic, in file order."""
    try:
        from mcap.reader import make_reader
        from mcap_ros2.decoder import DecoderFactory
    except ImportError as exc:  # pragma: no cover - exercised without the extra
        raise MissingDependencyError(
            "reading MCAP needs the ros2 extra: uv sync --extra ros2 "
            "(or pip install 'demo-lint[ros2]')"
        ) from exc
    with path.open("rb") as f:
        reader = make_reader(f, decoder_factories=[DecoderFactory()])
        for schema, _, message, decoded in reader.iter_decoded_messages(
            [topic], log_time_order=False
        ):
            yield _Msg(decoded, schema.name if schema else "", int(message.log_time))


def topic_types(path: Path) -> dict[str, str]:
    """Topic -> message type of every channel in the bag."""
    try:
        from mcap.reader import make_reader
    except ImportError as exc:  # pragma: no cover
        raise MissingDependencyError("reading MCAP needs the ros2 extra") from exc
    with path.open("rb") as f:
        summary = make_reader(f).get_summary()
    if summary is None:
        raise DatasetFormatError(f"{path}: no MCAP summary (file truncated?)")
    return {
        c.topic: summary.schemas[c.schema_id].name
        for c in summary.channels.values()
        if c.schema_id in summary.schemas
    }


def _pick_times(
    stamps: list[int], logs: list[int], time: str
) -> tuple[npt.NDArray[np.int64], bool]:
    """Header stamps when asked for and every one is set; the recorder's log times otherwise."""
    use_header = time == "header" and all(stamps)
    return np.asarray(stamps if use_header else logs, dtype=np.int64), use_header


def _stamp(msg: Any) -> int:
    header = getattr(msg, "header", None)
    if header is None:
        return 0
    return int(header.stamp.sec) * 1_000_000_000 + int(header.stamp.nanosec)


def read_joint_stream(path: Path, topic: str, *, time: str = "header") -> JointStream:
    """Every message of a joint topic, in file order. time: 'header' (the message stamps, if
    every message has one) or 'log' (the recorder's receive time)."""
    stamps: list[int] = []
    logs: list[int] = []
    rows: list[list[float]] = []
    names: tuple[str, ...] | None = None
    for m in _messages(path, topic):
        msg, kind = m.ros_msg, m.kind
        if kind == "sensor_msgs/msg/JointState":
            these = tuple(str(n) for n in msg.name)
            vals = [float(v) for v in msg.position]
            if names is None:
                names = these or tuple(str(i) for i in range(len(vals)))
            elif these and these != names:
                order = {n: i for i, n in enumerate(these)}
                if not set(names) <= set(order):
                    raise DatasetFormatError(
                        f"{path} {topic}: joint names change mid-bag ({names} -> {these})"
                    )
                vals = [vals[order[n]] for n in names]
        elif kind in ("std_msgs/msg/Float64MultiArray", "std_msgs/msg/Float32MultiArray"):
            vals = [float(v) for v in msg.data]
            names = names or tuple(str(i) for i in range(len(vals)))
        else:
            raise DatasetFormatError(f"{path} {topic}: {kind} is not a joint type {JOINT_TYPES}")
        if len(vals) != len(names):
            raise DatasetFormatError(f"{path} {topic}: {len(vals)} values for {len(names)} names")
        stamps.append(_stamp(msg))
        logs.append(int(m.log_time_ns))
        rows.append(vals)
    if not rows or names is None:
        raise DatasetFormatError(f"{path}: no messages on {topic}")
    t, header = _pick_times(stamps, logs, time)
    return JointStream(t, np.asarray(rows, dtype=np.float64), names, header_time=header)


def read_image_stream(path: Path, topic: str, *, time: str = "header") -> ImageStream:
    """Times and size of a camera topic, in file order; only the first picture is decoded."""
    stamps: list[int] = []
    logs: list[int] = []
    size: tuple[int, int] | None = None
    for m in _messages(path, topic):
        if m.kind not in IMAGE_TYPES:
            raise DatasetFormatError(f"{path} {topic}: {m.kind} is not an image type")
        stamps.append(_stamp(m.ros_msg))
        logs.append(int(m.log_time_ns))
        if size is None:
            h, w = decode_image(m.kind, m.ros_msg).shape[:2]
            size = (w, h)
    if size is None:
        raise DatasetFormatError(f"{path}: no messages on {topic}")
    t, header = _pick_times(stamps, logs, time)
    return ImageStream(t, size[0], size[1], header)


def iter_frames(path: Path, topic: str, picks: Sequence[int]) -> Iterator[RGB]:
    """RGB frames of the topic's messages at file-order positions `picks` (non-decreasing;
    repeats yield the same frame again). Decodes each picked message once."""
    want = iter(picks)
    nxt = next(want, None)
    for i, m in enumerate(_messages(path, topic)):
        if nxt is None:
            return
        if i < nxt:
            continue
        frame = decode_image(m.kind, m.ros_msg)
        while nxt == i:
            yield frame
            nxt = next(want, None)
    if nxt is not None:
        raise DatasetFormatError(f"{path} {topic}: message {nxt} requested past the end")


def decode_image(kind: str, msg: Any) -> RGB:
    """(H, W, 3) uint8 RGB of a CompressedImage or Image message."""
    if kind == "sensor_msgs/msg/CompressedImage":
        fmt = str(msg.format).lower()
        codec = "png" if "png" in fmt else "mjpeg"
        return _decode_compressed(bytes(msg.data), codec)
    enc = str(msg.encoding).lower()
    h, w, step = int(msg.height), int(msg.width), int(msg.step)
    buf = np.frombuffer(bytes(msg.data), dtype=np.uint8)
    channels = {"rgb8": 3, "bgr8": 3, "rgba8": 4, "bgra8": 4, "mono8": 1}.get(enc)
    if channels is None:
        raise DatasetFormatError(f"image encoding {enc!r} not supported (rgb8/bgr8/rgba8/mono8)")
    rows = buf[: h * step].reshape(h, step)[:, : w * channels].reshape(h, w, channels)
    if enc == "mono8":
        return np.repeat(rows, 3, axis=2)
    rgb = rows[..., :3]
    return np.ascontiguousarray(rgb[..., ::-1] if enc.startswith("bgr") else rgb)


def _decode_compressed(data: bytes, codec: str) -> RGB:
    import av

    ctx: Any = av.CodecContext.create(codec, "r")
    frames = ctx.decode(av.Packet(data)) or ctx.decode(None)
    if not frames:
        raise DatasetFormatError(f"could not decode a {codec} image of {len(data)} bytes")
    return np.asarray(frames[0].to_ndarray(format="rgb24"), dtype=np.uint8)
