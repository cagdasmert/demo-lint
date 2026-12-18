"""Local review server: play flagged episodes at the flagged moment and record keep/drop.

Depends on: stdlib http.server, numpy, demo_lint.io.{dataset,decisions}, demo_lint.types.
Binds to loopback only. Videos are addressed by (camera index, episode) and resolved through the
dataset's own metadata, so no request path ever reaches the filesystem directly.
"""

from __future__ import annotations

import json
import logging
import re
import threading
from dataclasses import dataclass, field
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib.resources import files
from pathlib import Path
from typing import Any

import numpy as np

from demo_lint.io.dataset import iter_episode_data
from demo_lint.io.decisions import Decisions, write_decisions
from demo_lint.types import CHECKS, DatasetMeta, FloatArray

log = logging.getLogger(__name__)

CHUNK = 1 << 16
LOCAL_HOSTS = ("127.0.0.1", "localhost", "[::1]")
VIDEO_RE = r"^/video/(\d+)/(\d+)$"
SIGNALS_RE = r"^/api/episode/(\d+)/signals$"
RANGE_RE = r"^bytes=(\d*)-(\d*)$"


def finding_marks(finding: dict[str, Any], fps: float, duration_s: float) -> list[dict[str, Any]]:
    """Time ranges (episode seconds) a finding points at, for the timeline. [] = whole episode."""
    d = finding.get("details") or {}
    check = finding["check"]
    frame = 1.0 / fps
    marks: list[dict[str, Any]] = []
    if check in ("L001", "L002") and d.get("first_rows"):
        for row in str(d["first_rows"]).split(","):
            if row.strip():
                t = int(row) * frame
                marks.append({"t0": t, "t1": t + frame, "label": f"{check} row {row}"})
    elif check == "L005":
        head, tail = float(d.get("head_s") or 0), float(d.get("tail_s") or 0)
        if d.get("trim_head_frames"):
            marks.append({"t0": 0.0, "t1": head, "label": f"idle head {head:.1f} s"})
        if d.get("trim_tail_frames"):
            marks.append(
                {"t0": duration_s - tail, "t1": duration_s, "label": f"idle tail {tail:.1f} s"}
            )
    elif check in ("L006", "L015") and d.get("start_s") is not None:
        t0 = float(d["start_s"])
        what = "state frozen" if check == "L006" else f"{finding.get('camera') or 'camera'} frozen"
        marks.append({"t0": t0, "t1": t0 + float(d.get("duration_s") or 0), "label": what})
    elif check in ("L017", "L018", "L019") and d.get("start_s") is not None:
        t0 = float(d["start_s"])
        what = {
            "L017": f"{d.get('feature', 'value')} NaN/Inf",
            "L018": f"{d.get('joint_name', 'action')} jump",
            "L019": f"{d.get('joint_name', 'joint')} beyond limit",
        }[check]
        # at least one frame wide so the mark is visible on the timeline
        t1 = t0 + max(float(d.get("duration_s") or 0), 1.0 / fps)
        marks.append({"t0": t0, "t1": t1, "label": what})
    for m in marks:
        m["check"] = check
        m["t0"], m["t1"] = round(max(0.0, m["t0"]), 3), round(min(duration_s, m["t1"]), 3)
    return marks


def build_queue(
    report: dict[str, Any],
    meta: DatasetMeta,
    proposed: dict[int, tuple[str, ...]],
    *,
    include_all: bool = False,
) -> list[dict[str, Any]]:
    """Episodes to review, in index order: those with any flag (or every episode).

    `proposed` is what `fix` would drop without a reviewer: episode -> checks.
    """
    by_ep: dict[int, list[dict[str, Any]]] = {}
    for f in report["findings"]:
        if f.get("episode") is not None:
            by_ep.setdefault(int(f["episode"]), []).append(f)
    metas = {e.episode_index: e for e in meta.episodes}
    queue: list[dict[str, Any]] = []
    for e in report["episodes"]:
        ep = int(e["episode_index"])
        flags = sorted(c for c, v in e["verdicts"].items() if v == "flag")
        if not flags and not include_all:
            continue
        em = metas.get(ep)
        if em is None:
            continue
        dur = float(e["duration_s"])
        findings = [
            f | {"marks": finding_marks(f, meta.fps, dur)}
            for f in sorted(by_ep.get(ep, []), key=lambda f: f["check"])
        ]
        explained = any(
            f["check"] == "L004" and (f.get("details") or {}).get("explained_by_systematic_offset")
            for f in findings
        )
        queue.append(
            {
                "episode": ep,
                "length": e["length"],
                "duration_s": dur,
                "tasks": e["tasks"],
                "verdicts": e["verdicts"],
                "flags": flags,
                "severity": max(
                    (CHECKS[c].severity.rank for c in flags if c in CHECKS), default=-1
                ),
                "findings": findings,
                "lags": e.get("lags", {}),
                "proposed": "drop" if ep in proposed else "keep",
                "proposed_why": list(proposed.get(ep, ())),
                "explained": explained,
                "videos": {
                    cam: {"from_s": seg.from_s, "to_s": seg.to_s} for cam, seg in em.videos.items()
                },
            }
        )
    return queue


def _rows(x: FloatArray | None) -> list[list[float]] | None:
    return None if x is None else np.round(x, 5).tolist()


@dataclass
class ReviewApp:
    meta: DatasetMeta
    report: dict[str, Any]
    queue: list[dict[str, Any]]
    decisions: Decisions
    decisions_path: Path
    lock: threading.Lock = field(default_factory=threading.Lock)

    def state(self) -> dict[str, Any]:
        ds = self.report["dataset"]
        return {
            "dataset": {
                "source": ds["source"],
                "fps": self.meta.fps,
                "robot_type": ds.get("robot_type"),
                "total_episodes": len(self.meta.episodes),
            },
            "cameras": list(self.meta.video_keys),
            "checks": {
                c: {"title": s.title, "severity": s.severity.value} for c, s in CHECKS.items()
            },
            "dataset_findings": [f for f in self.report["findings"] if f.get("episode") is None],
            "queue": self.queue,
            "decisions": self._decisions_payload(),
            "decisions_path": str(self.decisions_path),
        }

    def _decisions_payload(self) -> dict[str, dict[str, str]]:
        return {
            str(ep): {"decision": d.choice, "note": d.note}
            for ep, d in self.decisions.episodes.items()
        }

    def decide(self, episode: int, choice: str | None, note: str) -> dict[str, Any]:
        if episode not in {q["episode"] for q in self.queue}:
            raise ValueError(f"episode {episode} is not in the review queue")
        with self.lock:
            self.decisions.set(episode, choice, note)
            write_decisions(self.decisions, self.decisions_path)
            return self._decisions_payload()

    def signals(self, episode: int) -> dict[str, Any]:
        em = next((e for e in self.meta.episodes if e.episode_index == episode), None)
        if em is None:
            raise KeyError(episode)
        data = next(iter_episode_data(self.meta, [em]))
        names: dict[str, list[str] | None] = {}
        for key in (self.meta.state_key, self.meta.action_key):
            if key:
                n = self.meta.features[key].names
                names[key] = list(n) if n else None
        t0 = float(data.timestamps[0]) if data.timestamps.size else 0.0
        return {
            "episode": episode,
            "t": np.round(data.timestamps - t0, 5).tolist(),
            "state": _rows(data.state),
            "action": _rows(data.action),
            "state_names": names.get(self.meta.state_key or ""),
            "action_names": names.get(self.meta.action_key or ""),
        }

    def video_path(self, cam_index: int, episode: int) -> Path:
        cam = self.meta.video_keys[cam_index]
        em = next(e for e in self.meta.episodes if e.episode_index == episode)
        return em.videos[cam].path


def _page() -> bytes:
    return files("demo_lint.io").joinpath("review_page.html").read_bytes()


def make_handler(app: ReviewApp) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        server_version = "demo-lint-review"

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002 (stdlib name)
            log.debug("%s " + format, self.address_string(), *args)

        def _host_ok(self) -> bool:
            host = (self.headers.get("Host") or "").rsplit(":", 1)[0]
            return host in LOCAL_HOSTS or host == "[::1]"

        def _send(self, code: int, body: bytes, ctype: str) -> None:
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _json(self, obj: Any, code: int = 200) -> None:
            self._send(code, json.dumps(obj).encode(), "application/json")

        def _error(self, code: HTTPStatus, msg: str) -> None:
            self._json({"error": msg}, code.value)

        def do_GET(self) -> None:  # noqa: N802 (stdlib name)
            if not self._host_ok():
                return self._error(HTTPStatus.FORBIDDEN, "loopback only")
            path = self.path.split("?", 1)[0]
            try:
                if path in ("/", "/index.html"):
                    return self._send(200, _page(), "text/html; charset=utf-8")
                if path == "/api/state":
                    return self._json(app.state())
                if m := re.match(SIGNALS_RE, path):
                    return self._json(app.signals(int(m.group(1))))
                if m := re.match(VIDEO_RE, path):
                    return self._video(app.video_path(int(m.group(1)), int(m.group(2))))
            except (KeyError, IndexError, StopIteration):
                return self._error(HTTPStatus.NOT_FOUND, "no such episode or camera")
            return self._error(HTTPStatus.NOT_FOUND, "not found")

        def do_POST(self) -> None:  # noqa: N802 (stdlib name)
            if not self._host_ok():
                return self._error(HTTPStatus.FORBIDDEN, "loopback only")
            if self.path != "/api/decision":
                return self._error(HTTPStatus.NOT_FOUND, "not found")
            try:
                n = int(self.headers.get("Content-Length") or 0)
                body = json.loads(self.rfile.read(min(n, 1 << 16)) or b"{}")
                choice = body.get("decision")
                payload = app.decide(int(body["episode"]), choice, str(body.get("note", ""))[:500])
            except (KeyError, TypeError, ValueError) as exc:
                return self._error(HTTPStatus.BAD_REQUEST, str(exc))
            return self._json({"decisions": payload})

        def _video(self, path: Path) -> None:
            size = path.stat().st_size
            start, end = 0, size - 1
            rng = self.headers.get("Range")
            m = re.match(RANGE_RE, rng.strip()) if rng else None
            if rng and not m:
                return self._error(HTTPStatus.REQUESTED_RANGE_NOT_SATISFIABLE, "bad range")
            if m:
                a, b = m.groups()
                if a:
                    start, end = int(a), min(int(b), size - 1) if b else size - 1
                elif b:
                    start = max(0, size - int(b))
                if start > end or start >= size:
                    self.send_response(HTTPStatus.REQUESTED_RANGE_NOT_SATISFIABLE)
                    self.send_header("Content-Range", f"bytes */{size}")
                    self.end_headers()
                    return None
            self.send_response(HTTPStatus.PARTIAL_CONTENT if m else HTTPStatus.OK)
            self.send_header("Content-Type", "video/mp4")
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("Content-Length", str(end - start + 1))
            if m:
                self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
            self.end_headers()
            try:
                with path.open("rb") as fh:
                    fh.seek(start)
                    left = end - start + 1
                    while left > 0:
                        buf = fh.read(min(CHUNK, left))
                        if not buf:
                            break
                        self.wfile.write(buf)
                        left -= len(buf)
            except (BrokenPipeError, ConnectionResetError):
                pass  # the browser cancels range requests while seeking
            return None

    return Handler


def serve(app: ReviewApp, host: str = "127.0.0.1", port: int = 8766) -> ThreadingHTTPServer:
    """Bind the server (port 0 picks a free one). The caller runs serve_forever()."""
    if host not in ("127.0.0.1", "localhost", "::1"):
        raise ValueError("the review server binds to loopback only")
    httpd = ThreadingHTTPServer((host, port), make_handler(app))
    httpd.daemon_threads = True
    return httpd
