"""decisions.json: a reviewer's keep/drop verdict per episode, read by `fix --decisions`.

Depends on: stdlib. Writes are atomic (temp file + rename) so a crash never leaves half a file.
"""

from __future__ import annotations

import json
import os
import tempfile
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

DECISIONS_SCHEMA = 1
CHOICES = ("keep", "drop")


@dataclass(slots=True)
class Decision:
    choice: str  # "keep" or "drop"
    note: str = ""
    decided_at: str = ""


@dataclass(slots=True)
class Decisions:
    dataset: str
    report: str
    episodes: dict[int, Decision] = field(default_factory=dict)

    def choices(self) -> dict[int, str]:
        return {ep: d.choice for ep, d in self.episodes.items()}

    def set(self, episode: int, choice: str | None, note: str = "") -> None:
        """Record `choice` for `episode`; None clears it."""
        if choice is None:
            self.episodes.pop(episode, None)
            return
        if choice not in CHOICES:
            raise ValueError(f"decision must be one of {CHOICES}, got {choice!r}")
        stamp = datetime.now(UTC).isoformat(timespec="seconds")
        self.episodes[episode] = Decision(choice, note, stamp)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": DECISIONS_SCHEMA,
            "dataset": self.dataset,
            "report": self.report,
            "episodes": {
                str(ep): {"decision": d.choice, "note": d.note, "decided_at": d.decided_at}
                for ep, d in sorted(self.episodes.items())
            },
        }


def read_decisions(path: Path) -> Decisions:
    data: dict[str, Any] = json.loads(path.read_text())
    if data.get("schema_version") != DECISIONS_SCHEMA:
        raise ValueError(
            f"{path}: decisions schema {data.get('schema_version')}, need {DECISIONS_SCHEMA}"
        )
    out = Decisions(dataset=str(data.get("dataset", "")), report=str(data.get("report", "")))
    for ep, d in data.get("episodes", {}).items():
        choice = d.get("decision")
        if choice not in CHOICES:
            raise ValueError(f"{path}: episode {ep}: bad decision {choice!r}")
        note, stamp = str(d.get("note", "")), str(d.get("decided_at", ""))
        out.episodes[int(ep)] = Decision(choice, note, stamp)
    return out


def load_or_new(path: Path, *, dataset: str, report: str) -> Decisions:
    return read_decisions(path) if path.is_file() else Decisions(dataset=dataset, report=report)


def write_decisions(decisions: Decisions, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=".decisions-", suffix=".json")
    try:
        with os.fdopen(fd, "w") as fh:
            json.dump(decisions.to_dict(), fh, indent=1)
            fh.write("\n")
        Path(tmp).replace(path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise
