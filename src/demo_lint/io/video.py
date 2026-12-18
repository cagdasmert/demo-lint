"""Decode one episode's segment of a (multi-episode) video file to small grayscale frames.

Depends on: numpy, av (PyAV). Full-resolution frames never leave libav: swscale downsizes each
decoded frame to `size` grayscale before it becomes a numpy array.
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from typing import cast

import av
import numpy as np
import numpy.typing as npt
from av.video.codeccontext import VideoCodecContext
from av.video.stream import VideoStream

from demo_lint.errors import VideoDecodeError
from demo_lint.types import GrayU8, VideoSegment

DEFAULT_SIZE = (64, 48)  # width, height: enough for motion energy, cheap to decode
THUMB_SIZE = (160, 120)

INSTALL_HINT = (
    "PyAV's bundled ffmpeg must have a decoder for this codec (AV1 needs libdav1d or libaom). "
    "Try `uv pip install --upgrade av`, or build PyAV against a system ffmpeg that has it."
)


@dataclass(frozen=True, slots=True)
class GraySegment:
    frames: GrayU8  # (N, H, W) uint8
    pts_s: npt.NDArray[np.float64]  # (N,) float64 presentation times, seconds, file timeline
    thumbnail_jpeg: bytes | None
    source_pixels: int = 0  # width * height of the decoded video before downscaling


def decode_gray_segment(
    segment: VideoSegment,
    fps: float,
    *,
    size: tuple[int, int] = DEFAULT_SIZE,
    thumbnail: bool = False,
    threads: int = 0,
) -> GraySegment:
    """Decode frames with pts in [from_s, to_s) (half-frame tolerance) as (N, H, W) uint8 gray.

    `threads`: libav decoder threads (0 = libav default). With many episodes decoded in parallel,
    1-2 threads per decoder is usually faster than letting every decoder spawn one per core.
    """
    half = 0.5 / fps
    start, stop = segment.from_s - half, segment.to_s - half
    width, height = size
    try:
        container = av.open(str(segment.path))
    except (av.error.FFmpegError, OSError) as exc:
        raise VideoDecodeError(f"cannot open {segment.path}: {exc}") from exc
    try:
        stream = container.streams.video[0]
        _configure_decoder(stream, threads, segment)
        tb = float(stream.time_base) if stream.time_base else 1.0 / fps
        source_pixels = int(stream.codec_context.width or 0) * int(stream.codec_context.height or 0)
        if segment.from_s > 0:
            container.seek(int(max(segment.from_s - 1.0, 0.0) / tb), stream=stream, backward=True)
        out: list[npt.NDArray[np.uint8]] = []
        pts: list[float] = []
        thumb: bytes | None = None
        mid = 0.5 * (segment.from_s + segment.to_s)
        for frame in container.decode(stream):
            if frame.pts is None:
                continue
            t = float(frame.pts) * tb
            if t < start:
                continue
            if t >= stop:
                break
            small = frame.reformat(width=width, height=height, format="gray", interpolation="AREA")
            out.append(np.asarray(small.to_ndarray(), dtype=np.uint8))
            pts.append(t)
            if thumbnail and thumb is None and t >= mid:
                thumb = encode_jpeg(frame)
    except av.error.FFmpegError as exc:
        raise VideoDecodeError(f"decode failed in {segment.path}: {exc}. {INSTALL_HINT}") from exc
    finally:
        container.close()
    frames = np.stack(out) if out else np.zeros((0, height, width), dtype=np.uint8)
    return GraySegment(
        np.ascontiguousarray(frames), np.asarray(pts, dtype=np.float64), thumb, source_pixels
    )


def encode_jpeg(frame: av.VideoFrame, *, size: tuple[int, int] = THUMB_SIZE) -> bytes:
    """Encode one decoded frame as a small JPEG (for report thumbnails)."""
    w, h = size
    small = frame.reformat(width=w, height=h, format="yuvj420p")
    ctx = cast(VideoCodecContext, av.CodecContext.create("mjpeg", "w"))
    ctx.width, ctx.height, ctx.pix_fmt = w, h, "yuvj420p"
    ctx.time_base = frame.time_base or Fraction(1, 30)
    ctx.options = {"q": "6"}
    packets = list(ctx.encode(small)) + list(ctx.encode(None))
    return b"".join(bytes(p) for p in packets)


def _configure_decoder(stream: VideoStream, threads: int, seg: VideoSegment) -> None:
    if stream.codec_context is None:
        raise VideoDecodeError(f"{seg.path}: no decoder for codec {seg.codec!r}. {INSTALL_HINT}")
    stream.thread_type = "AUTO"
    if threads > 0:
        stream.codec_context.thread_count = threads
