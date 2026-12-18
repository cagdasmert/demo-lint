"""report.json: a stable, versioned schema (bump SCHEMA_VERSION on any breaking change).

Depends on: stdlib. `report_to_dict` is the schema; `write_json_report` and `read_json_report`
are the I/O.
"""

from __future__ import annotations

import dataclasses
import json
import math
from pathlib import Path
from typing import Any

from demo_lint import __version__
from demo_lint.types import CHECKS, Finding, Report

SCHEMA_VERSION = 1


def _num(x: float) -> float | None:
    return None if not math.isfinite(x) else round(float(x), 4)


def finding_to_dict(f: Finding) -> dict[str, Any]:
    return {
        "check": f.check,
        "severity": f.severity.value,
        "episode": f.episode,
        "camera": f.camera,
        "message": f.message,
        "details": f.details,
    }


def report_to_dict(report: Report) -> dict[str, Any]:
    rec_s = sum(e.duration_s for e in report.episodes)
    flagged = {c: report.flagged_episodes(c) for c in CHECKS if CHECKS[c].scope == "episode"}
    return {
        "schema_version": SCHEMA_VERSION,
        "tool": {"name": "demo-lint", "version": __version__, "backend": report.backend},
        "dataset": dataclasses.asdict(report.dataset) | {"cameras": list(report.dataset.cameras)},
        "thresholds": dataclasses.asdict(report.thresholds),
        "summary": {
            "severity_counts": report.severity_counts(),
            "episodes_checked": len(report.episodes),
            "episodes_flagged": flagged,
            "dataset_verdicts": {k: v.value for k, v in report.dataset_verdicts.items()},
            "elapsed_s": round(report.elapsed_s, 3),
            "recording_s": round(rec_s, 3),
            "realtime_factor": round(rec_s / report.elapsed_s, 1) if report.elapsed_s else None,
            "workers": report.workers,
        },
        "findings": [finding_to_dict(f) for f in report.findings],
        "episodes": [
            {
                "episode_index": e.episode_index,
                "length": e.length,
                "duration_s": round(e.duration_s, 3),
                "tasks": list(e.tasks),
                "verdicts": {k: v.value for k, v in sorted(e.verdicts.items())},
                "video_frames": e.video_frames,
                "idle_head_s": None if e.idle_head_s is None else round(e.idle_head_s, 3),
                "idle_tail_s": None if e.idle_tail_s is None else round(e.idle_tail_s, 3),
                "lags": {
                    cam: {
                        "lag_frames": _num(est.lag_frames),
                        "peak": _num(est.peak),
                        "prominence": _num(est.prominence),
                        "confident": est.confident,
                        "ambiguous": est.ambiguous,
                    }
                    for cam, est in e.lags.items()
                },
            }
            for e in report.episodes
        ],
    }


def write_json_report(report: Report, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report_to_dict(report), indent=1) + "\n")


def read_json_report(path: Path) -> dict[str, Any]:
    data: dict[str, Any] = json.loads(path.read_text())
    if data.get("schema_version") != SCHEMA_VERSION:
        raise ValueError(
            f"{path}: report schema {data.get('schema_version')}, need {SCHEMA_VERSION}"
        )
    return data
