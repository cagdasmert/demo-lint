"""Settings objects and loading. No business logic."""

from __future__ import annotations

import dataclasses
import os
import tomllib
from dataclasses import dataclass, field
from pathlib import Path

from demo_lint.errors import DemoLintError
from demo_lint.types import Thresholds


@dataclass(frozen=True, slots=True)
class Settings:
    thresholds: Thresholds = field(default_factory=Thresholds)
    workers: int = 0  # 0: one per CPU core
    backend: str = "auto"  # "python", "rust" or "auto" (rust when demo_lint_core is importable)
    thumbnails: bool = True
    hub_cache: Path | None = None  # where Hub datasets are downloaded; None: HF default cache
    urdf: Path | None = None  # robot URDF for L019 joint limits; None: L019 is skipped
    joint_units: str = "auto"  # dataset joint units for L019: auto, deg, rad or range
    joint_map: dict[str, str] = field(default_factory=dict)  # dataset column -> URDF joint
    robot: str = (
        "auto"  # L019 built-in limits when no URDF: auto (from robot_type), none, so100, so101
    )
    policies: str = ""  # L020: comma-separated policies to judge ("act,pi0", "all"); "": none

    @classmethod
    def load(cls, path: Path | None = None, **overrides: object) -> Settings:
        """Defaults, then the [thresholds]/[run] tables of a TOML file, then non-None overrides."""
        data: dict[str, object] = {}
        if path is not None:
            data = tomllib.loads(path.read_text())
        thr_table = data.get("thresholds", {})
        run_table = data.get("run", {})
        urdf_table = data.get("urdf", {})
        if not (
            isinstance(thr_table, dict)
            and isinstance(run_table, dict)
            and isinstance(urdf_table, dict)
        ):
            raise DemoLintError(f"{path}: [thresholds], [run] and [urdf] must be tables")
        joint_map = urdf_table.get("joints", {})
        if not isinstance(joint_map, dict):
            raise DemoLintError(f"{path}: [urdf] joints must be a table of column = joint")
        known = {f.name for f in dataclasses.fields(Thresholds)}
        unknown = set(thr_table) - known
        if unknown:
            raise DemoLintError(f"{path}: unknown thresholds {sorted(unknown)}")
        thresholds = Thresholds(**thr_table)
        env_cache = os.environ.get("DEMO_LINT_HUB_CACHE")
        values: dict[str, object] = {
            "thresholds": thresholds,
            "workers": int(run_table.get("workers", 0)),
            "backend": str(run_table.get("backend", "auto")),
            "thumbnails": bool(run_table.get("thumbnails", True)),
            "policies": _policies(run_table.get("policies", "")),
            "hub_cache": Path(env_cache) if env_cache else None,
            "urdf": _relative(path, urdf_table.get("path")),
            "joint_units": str(urdf_table.get("units", "auto")),
            "robot": str(urdf_table.get("robot", "auto")),
            "joint_map": {str(k): str(v) for k, v in joint_map.items()},
        }
        values.update({k: v for k, v in overrides.items() if v is not None})
        if values["backend"] not in {"python", "rust", "auto"}:
            raise DemoLintError(f"backend must be python, rust or auto, got {values['backend']!r}")
        if values["robot"] not in {"auto", "none", "so100", "so101"}:
            raise DemoLintError(
                f"robot must be auto, none, so100 or so101, got {values['robot']!r}"
            )
        if values["joint_units"] not in {"auto", "deg", "rad", "range"}:
            raise DemoLintError(
                f"joint units must be auto, deg, rad or range, got {values['joint_units']!r}"
            )
        return cls(**values)  # type: ignore[arg-type]

    def resolved_workers(self) -> int:
        return self.workers if self.workers > 0 else max(1, os.cpu_count() or 1)


def _relative(config: Path | None, value: object) -> Path | None:
    """A path from the config file, relative to the file's folder."""
    if value is None:
        return None
    p = Path(str(value)).expanduser()
    return p if p.is_absolute() or config is None else config.parent / p


def _policies(value: object) -> str:
    """[run] policies as a string or a list of strings -> 'a,b'."""
    if isinstance(value, list):
        return ",".join(str(v) for v in value)
    return str(value)


@dataclass(frozen=True, slots=True)
class McapTopics:
    """Which topics of a ROS 2 bag become a LeRobot dataset (`demo-lint import-mcap`).

    TOML:
        [mcap]
        state = "/follower/joint_states"     # JointState or Float64MultiArray; the row clock
        action = "/leader/joint_states"      # optional
        task = "pick the cube"
        time = "header"                      # header stamps, or "log" (recorder time)
        fps = 30                             # optional; default: the state stream's rate
        robot_type = "so101_follower"        # optional; info.json robot_type
        [mcap.cameras]                       # feature observation.images.<name> = topic
        front = "/camera/front/image_raw/compressed"
    """

    state: str
    action: str | None = None
    cameras: dict[str, str] = field(default_factory=dict)
    task: str = ""
    time: str = "header"
    fps: float | None = None
    robot_type: str | None = None

    @classmethod
    def load(cls, path: Path) -> McapTopics:
        data = tomllib.loads(path.read_text())
        table = data.get("mcap")
        if not isinstance(table, dict) or not isinstance(table.get("state"), str):
            raise DemoLintError(f'{path}: needs an [mcap] table with state = "<topic>"')
        cams = table.get("cameras", {})
        if not isinstance(cams, dict) or not all(isinstance(v, str) for v in cams.values()):
            raise DemoLintError(f"{path}: [mcap.cameras] must map names to topics")
        unknown = set(table) - {"state", "action", "cameras", "task", "time", "fps", "robot_type"}
        if unknown:
            raise DemoLintError(f"{path}: unknown [mcap] keys {sorted(unknown)}")
        time = str(table.get("time", "header"))
        if time not in {"header", "log"}:
            raise DemoLintError(f"{path}: time must be header or log, got {time!r}")
        fps = table.get("fps")
        return cls(
            state=table["state"],
            action=None if table.get("action") is None else str(table["action"]),
            cameras={str(k): str(v) for k, v in cams.items()},
            task=str(table.get("task", "")),
            time=time,
            fps=None if fps is None else float(fps),
            robot_type=None if table.get("robot_type") is None else str(table["robot_type"]),
        )
