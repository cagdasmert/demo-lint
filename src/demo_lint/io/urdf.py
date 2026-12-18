"""Read joint limits from a URDF file. No business logic.

Only <joint type="revolute|prismatic"> elements with a <limit lower=.. upper=..> are kept
(continuous joints have no limits). Files with a DOCTYPE or entity declarations are refused:
URDFs do not need them, and they are how XML parsers get tricked into expanding or fetching
content.
"""

from __future__ import annotations

import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path

from demo_lint.errors import DemoLintError


@dataclass(frozen=True, slots=True)
class UrdfJoint:
    name: str
    kind: str  # "revolute" (radians) or "prismatic" (metres)
    lower: float
    upper: float


def read_urdf_limits(path: Path) -> list[UrdfJoint]:
    """Limited joints of the URDF at `path`, in file order."""
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as exc:
        raise DemoLintError(f"cannot read URDF {path}: {exc}") from exc
    if "<!DOCTYPE" in text or "<!ENTITY" in text:
        raise DemoLintError(f"{path}: DOCTYPE/ENTITY declarations are not accepted in a URDF")
    try:
        root = ET.fromstring(text)
    except ET.ParseError as exc:
        raise DemoLintError(f"{path}: not valid XML ({exc})") from exc
    out = []
    for j in root.iter("joint"):
        kind = j.get("type", "")
        limit = j.find("limit")
        if kind not in ("revolute", "prismatic") or limit is None:
            continue
        try:
            lower, upper = float(limit.get("lower", "")), float(limit.get("upper", ""))
        except ValueError as exc:
            raise DemoLintError(f"{path}: joint {j.get('name')!r} has a bad <limit>") from exc
        out.append(UrdfJoint(str(j.get("name")), kind, lower, upper))
    if not out:
        raise DemoLintError(f"{path}: no revolute or prismatic joint with a <limit>")
    return out
