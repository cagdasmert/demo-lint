from __future__ import annotations

import http.client
import json
import threading
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from demo_lint.cli import main
from demo_lint.config import Settings
from demo_lint.core.faults import parse_faults
from demo_lint.errors import DemoLintError
from demo_lint.io.dataset import load_meta
from demo_lint.io.decisions import Decisions, read_decisions, write_decisions
from demo_lint.io.json_report import report_to_dict
from demo_lint.io.review_server import ReviewApp, build_queue, finding_marks, serve
from demo_lint.pipeline import FixPlan, apply_decisions, inject, lint, plan_fix_from_report

SETTINGS = Settings.load(workers=4, backend="python", thumbnails=False)


def _f(check: str, **details: Any) -> dict[str, Any]:
    return {"check": check, "episode": 0, "details": details}


def test_marks_point_at_the_flagged_moments() -> None:
    gap = finding_marks(_f("L001", first_rows="30,60"), fps=30.0, duration_s=10.0)
    assert [(m["t0"], m["check"]) for m in gap] == [(1.0, "L001"), (2.0, "L001")]
    idle = finding_marks(
        _f("L005", head_s=0.4, tail_s=2.0, trim_head_frames=0, trim_tail_frames=60),
        fps=30.0,
        duration_s=10.0,
    )
    assert [(m["t0"], m["t1"]) for m in idle] == [(8.0, 10.0)]  # only the side that is trimmed
    frz = finding_marks(_f("L006", start_s=3.0, duration_s=0.8), fps=30.0, duration_s=10.0)
    assert [(m["t0"], m["t1"]) for m in frz] == [(3.0, 3.8)]
    cam = finding_marks(
        _f("L015", start_s=4.0, duration_s=1.0) | {"camera": "wrist"}, fps=30.0, duration_s=10.0
    )
    assert [(m["t0"], m["t1"], m["label"]) for m in cam] == [(4.0, 5.0, "wrist frozen")]
    jump = finding_marks(
        _f("L018", start_s=2.0, duration_s=0.033, joint_name="gripper.pos"),
        fps=30.0,
        duration_s=10.0,
    )
    assert [(m["t0"], m["label"]) for m in jump] == [(2.0, "gripper.pos jump")]
    assert finding_marks(_f("L004", lag_frames=3.0), fps=30.0, duration_s=10.0) == []


def test_decisions_round_trip_and_reject_unknown_choice(tmp_path: Path) -> None:
    d = Decisions(dataset="ds", report="r.json")
    d.set(3, "drop", "camera freezes")
    d.set(5, "keep")
    d.set(5, None)  # clear
    path = tmp_path / "decisions.json"
    write_decisions(d, path)
    back = read_decisions(path)
    assert back.choices() == {3: "drop"}
    assert back.episodes[3].note == "camera freezes"
    assert not list(tmp_path.glob(".decisions-*"))  # no temp file left behind
    with pytest.raises(ValueError):
        d.set(1, "maybe")


def test_reviewer_decisions_override_the_plan() -> None:
    plan = FixPlan(drop={1: ("L004",), 2: ("L006",)}, keep=8)
    out = apply_decisions(plan, {1: "keep", 7: "drop", 2: "drop"}, total_episodes=10)
    assert out.drop == {2: ("L006", "review"), 7: ("review",)}
    assert out.keep == 8
    with pytest.raises(DemoLintError):
        apply_decisions(plan, {10: "drop"}, total_episodes=10)


@pytest.fixture
def server(multi_dataset: Path, tmp_path: Path) -> Iterator[tuple[int, ReviewApp, Path]]:
    out = tmp_path / "inj"
    inject(multi_dataset, out, parse_faults("shift:4,freeze:0.8s"), per_fault=1, seed=2)
    data = report_to_dict(lint(out, SETTINGS))
    meta = load_meta(out)
    plan = plan_fix_from_report(data, len(meta.episodes), ["L003", "L004", "L006"])
    path = tmp_path / "decisions.json"
    app = ReviewApp(
        meta, data, build_queue(data, meta, plan.drop), Decisions(str(out), "report.json"), path
    )
    httpd = serve(app, port=0)
    th = threading.Thread(target=httpd.serve_forever, daemon=True)
    th.start()
    try:
        yield httpd.server_address[1], app, path
    finally:
        httpd.shutdown()
        httpd.server_close()


def _req(
    port: int, method: str, path: str, body: Any = None, headers: dict[str, str] | None = None
) -> tuple[int, dict[str, str], bytes]:
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    payload = None if body is None else json.dumps(body).encode()
    hdrs = {"Content-Type": "application/json"} | (headers or {})
    conn.request(method, path, body=payload, headers=hdrs)
    r = conn.getresponse()
    out = r.status, dict(r.getheaders()), r.read()
    conn.close()
    return out


def test_server_queue_signals_video_and_decisions(server: tuple[int, ReviewApp, Path]) -> None:
    port, app, path = server
    code, _, body = _req(port, "GET", "/")
    assert code == 200 and b"demo-lint review" in body

    code, _, body = _req(port, "GET", "/api/state")
    state = json.loads(body)
    queue = state["queue"]
    assert code == 200 and queue, "injected faults must put episodes in the queue"
    assert {"L004", "L006"} <= {c for q in queue for c in q["flags"]}
    frozen = next(q for q in queue if "L006" in q["flags"])
    assert frozen["proposed"] == "drop"
    assert any(m["check"] == "L006" for f in frozen["findings"] for m in f["marks"])

    ep = frozen["episode"]
    sig = json.loads(_req(port, "GET", f"/api/episode/{ep}/signals")[2])
    assert len(sig["t"]) == frozen["length"] and sig["t"][0] == 0.0
    assert len(sig["state"]) == frozen["length"]

    size = app.video_path(0, ep).stat().st_size
    code, hdrs, body = _req(port, "GET", f"/video/0/{ep}", headers={"Range": "bytes=0-99"})
    assert code == 206 and len(body) == 100
    assert hdrs["Content-Range"] == f"bytes 0-99/{size}"
    assert _req(port, "GET", f"/video/9/{ep}")[0] == 404
    assert _req(port, "GET", "/video/0/999")[0] == 404
    assert _req(port, "GET", "/../pyproject.toml")[0] == 404

    code, _, body = _req(port, "POST", "/api/decision", {"episode": ep, "decision": "keep"})
    assert code == 200 and json.loads(body)["decisions"][str(ep)]["decision"] == "keep"
    assert read_decisions(path).choices() == {ep: "keep"}
    not_queued = next(
        e for e in range(len(app.meta.episodes)) if e not in {q["episode"] for q in queue}
    )
    assert (
        _req(port, "POST", "/api/decision", {"episode": not_queued, "decision": "drop"})[0] == 400
    )
    assert _req(port, "POST", "/api/decision", {"episode": ep, "decision": "nope"})[0] == 400
    # a page on another origin that resolves to 127.0.0.1 (DNS rebinding) is refused
    evil = {"Host": "evil.example:80"}
    assert _req(port, "POST", "/api/decision", {"episode": ep, "decision": "drop"}, evil)[0] == 403


def test_fix_dry_run_applies_decisions(
    multi_dataset: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out = tmp_path / "inj"
    inject(multi_dataset, out, parse_faults("freeze:0.8s"), per_fault=1, seed=2)
    report = tmp_path / "report.json"
    assert main(["check", str(out), "--json", str(report), "--quiet", "--no-thumbnails"]) == 0
    flagged = json.loads(report.read_text())["summary"]["episodes_flagged"]["L006"]
    assert flagged
    dec = Decisions(str(out), str(report))
    dec.set(flagged[0], "keep")
    write_decisions(dec, tmp_path / "decisions.json")
    capsys.readouterr()
    args = ["fix", str(out), "--report", str(report), "--out", str(tmp_path / "fixed")]
    assert main([*args, "--dry-run", "--decisions", str(tmp_path / "decisions.json")]) == 0
    text = capsys.readouterr().out
    assert f"drop episode {flagged[0]:4d}" not in text
    assert "1 kept that the checks would drop" in text
    assert not (tmp_path / "fixed").exists()
