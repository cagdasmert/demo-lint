"""Joint limits (L019): state or action outside the robot's URDF joint limits.

The hard part is not the comparison but putting both sides in the same units. LeRobot records
joint positions in one of three conventions, and info.json does not say which:

- degrees (older SO-100 datasets, or calibration with degrees enabled),
- -100..100 of the range seen during calibration (LeRobot's default for arm joints in its
  newer calibration; the gripper then uses 0..100),
- radians (other robots).

-100..100 cannot be compared with a URDF at all: the angle of "100" is whatever the operator
reached while calibrating. `guess_units` recognises it (every arm value within +/-100 and some
reaching it exactly) so the check is skipped with a reason instead of flagging everything.
"""

from __future__ import annotations

import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np

from demo_lint.types import FloatArray

UNITS = ("auto", "deg", "rad", "range")


@dataclass(frozen=True, slots=True)
class Violation:
    joint: int
    rows: int  # frames outside the limit (beyond the tolerance)
    first_row: int
    excess: float  # worst distance beyond the limit, in data units
    side: str  # "lower" or "upper"


def match_joints(
    names: Sequence[str],
    urdf_names: Sequence[str],
    overrides: Mapping[str, str] | None = None,
) -> list[str | None]:
    """URDF joint for each dataset column name, or None.

    An override (dataset name -> URDF name) wins. Otherwise the dataset name, lowercased and
    without a '.pos' / '_pos' suffix, must equal a URDF joint name or end with it after a
    separator ('main_shoulder_pan' -> 'shoulder_pan'); the longest such URDF name wins.
    """
    overrides = overrides or {}
    by_lower = {u.lower(): u for u in urdf_names}
    out: list[str | None] = []
    for n in names:
        if n in overrides:
            out.append(overrides[n] if overrides[n] in urdf_names else None)
            continue
        key = re.sub(r"[._]pos$", "", n.lower())
        hits = [
            u
            for lu, u in by_lower.items()
            if key == lu or (key.endswith(lu) and key[-len(lu) - 1] in "._-/")
        ]
        out.append(max(hits, key=len) if hits else None)
    return out


def guess_units(x: FloatArray, gripper: Sequence[bool]) -> str:
    """'range', 'deg' or 'rad' for joint positions x (T, D) of revolute joints.

    'range' when every non-gripper value lies within +/-100 and some non-gripper joint touches
    +/-100 (to 0.01): LeRobot's calibrated -100..100 range clamps there. 'deg' when any value
    is beyond 2*pi + 0.5; 'rad' otherwise.
    """
    arm = np.asarray(x, dtype=np.float64)[:, [not g for g in gripper]]
    arm = arm[np.isfinite(arm).all(axis=1)] if arm.size else arm
    if arm.size:
        peak = float(np.abs(arm).max())
        if peak <= 100.0 + 1e-6 and peak >= 100.0 - 0.01:
            return "range"
    finite = np.asarray(x, dtype=np.float64)
    finite = finite[np.isfinite(finite)]
    if finite.size and float(np.abs(finite).max()) > 2 * math.pi + 0.5:
        return "deg"
    return "rad"


def to_data_units(value: float, kind: str, units: str) -> float:
    """A URDF limit (radians for revolute, metres for prismatic) in the dataset's units."""
    if kind == "revolute" and units == "deg":
        return math.degrees(value)
    return value


def find_violations(
    x: FloatArray, lower: FloatArray, upper: FloatArray, tol: FloatArray
) -> list[Violation]:
    """Per joint, frames where x is below lower - tol or above upper + tol.

    x: (T, D); lower, upper, tol: (D,), NaN for joints without a limit. Non-finite cells are
    ignored (L017 reports them).
    """
    out: list[Violation] = []
    arr = np.asarray(x, dtype=np.float64)
    for j in range(arr.shape[1]):
        if not (np.isfinite(lower[j]) and np.isfinite(upper[j])):
            continue
        col = arr[:, j]
        below = np.where(np.isfinite(col), (lower[j] - tol[j]) - col, -np.inf)
        above = np.where(np.isfinite(col), col - (upper[j] + tol[j]), -np.inf)
        for side, over in (("lower", below), ("upper", above)):
            rows = np.flatnonzero(over > 0)
            if rows.size:
                worst = float((over[rows] + tol[j]).max())
                out.append(Violation(j, int(rows.size), int(rows[0]), worst, side))
    return out
