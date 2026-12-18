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

from demo_lint.types import FloatArray, JointRange

UNITS = ("auto", "deg", "rad", "range")


# SO-ARM100 family (SO-100 and SO-101) in LeRobot's calibration, radians. From
# TheRobotStudio/SO-ARM100 Simulation/SO101/so101_new_calib.urdf (Apache-2.0), whose zero is the
# middle of each joint's range, as LeRobot's calibration puts it. LeRobot drives SO-100 and SO-101
# followers with one class (so_follower) and one calibration, and records SO-101 datasets as
# robot_type "so100_follower", so both presets are the same. Simulation/SO100/so100.urdf is not
# used: its zero is elsewhere (shoulder_lift 0..3.5 rad), and every episode of LeRobot's SO-100
# recordings falls outside it by 75-90 degrees on two joints; pass it with --urdf if your data
# uses its convention.
_SO_ARM = (
    JointRange("shoulder_pan", "revolute", -1.91986, 1.91986),
    JointRange("shoulder_lift", "revolute", -1.74533, 1.74533),
    JointRange("elbow_flex", "revolute", -1.69, 1.69),
    JointRange("wrist_flex", "revolute", -1.65806, 1.65806),
    JointRange("wrist_roll", "revolute", -2.74385, 2.84121),
    JointRange("gripper", "revolute", -0.174533, 1.74533),
)
PRESETS: dict[str, tuple[JointRange, ...]] = {"so100": _SO_ARM, "so101": _SO_ARM}
PRESET_SOURCE = "TheRobotStudio/SO-ARM100 so101_new_calib.urdf"


def preset_for(robot_type: str | None) -> str | None:
    """Built-in preset for an info.json robot_type: 'so100', 'so100_follower', 'SO101_Leader',
    'bi_so100_follower' ... -> 'so100' / 'so101'; anything else -> None."""
    m = re.match(r"^(?:bi_)?so[-_]?(100|101)(?:$|[-_])", (robot_type or "").strip().lower())
    return f"so{m[1]}" if m else None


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


def guess_units(episodes: Sequence[FloatArray], gripper: Sequence[bool]) -> str:
    """'range', 'deg' or 'rad' for joint positions of revolute joints, one (T, D) per episode.

    Each episode votes, so a few corrupted frames cannot flip the answer for the dataset:
    - 'range' when more episodes have a non-gripper joint exactly at +/-100 (to 0.01; LeRobot's
      calibrated -100..100 range clamps there) than have one beyond it. Measured: 26 of 50
      episodes of a -100..100 dataset touch it, none exceeds it; no episode of two degree
      datasets touches it.
    - else 'deg' when most episodes have a value beyond 2*pi + 0.5, else 'rad'.
    """
    keep = [not g for g in gripper]
    touch = over = wide = 0
    for x in episodes:
        a = np.asarray(x, dtype=np.float64)
        a = a.reshape(a.shape[0], -1)
        arm = np.abs(a[:, keep]) if any(keep) else np.abs(a)
        arm = arm[np.isfinite(arm)]
        finite = np.abs(a[np.isfinite(a)])
        if arm.size:
            touch += bool((np.abs(arm - 100.0) <= 0.01).any())
            over += bool(arm.max() > 100.01)
        if finite.size:
            wide += bool(finite.max() > 2 * math.pi + 0.5)
    if touch > over:
        return "range"
    return "deg" if wide > len(episodes) / 2 else "rad"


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
