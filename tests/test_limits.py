from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from demo_lint.config import Settings
from demo_lint.core.limits import find_violations, guess_units, match_joints
from demo_lint.errors import DemoLintError
from demo_lint.io.dataset import iter_episode_data, load_meta
from demo_lint.io.urdf import read_urdf_limits
from demo_lint.pipeline import lint


def _urdf(path: Path, limits: dict[str, tuple[float, float]], extra: str = "") -> Path:
    joints = "".join(
        f'<joint name="{n}" type="revolute"><limit lower="{lo}" upper="{hi}" effort="1" '
        f'velocity="1"/></joint>'
        for n, (lo, hi) in limits.items()
    )
    path.write_text(
        f'<?xml version="1.0"?>{extra}<robot name="r">{joints}'
        '<joint name="free" type="continuous"/></robot>'
    )
    return path


def test_urdf_limits_are_read_and_entities_refused(tmp_path: Path) -> None:
    joints = read_urdf_limits(_urdf(tmp_path / "a.urdf", {"shoulder_pan": (-1.0, 1.5)}))
    assert [(j.name, j.kind, j.lower, j.upper) for j in joints] == [
        ("shoulder_pan", "revolute", -1.0, 1.5)
    ]
    bad = _urdf(tmp_path / "b.urdf", {"a": (0, 1)}, extra='<!DOCTYPE r [<!ENTITY x "y">]>')
    with pytest.raises(DemoLintError, match="DOCTYPE"):
        read_urdf_limits(bad)


def test_dataset_names_match_urdf_joints() -> None:
    urdf = ["shoulder_pan", "shoulder_lift", "pan", "gripper"]
    names = ["shoulder_pan.pos", "main_shoulder_lift", "Gripper_pos", "elbow", "x"]
    assert match_joints(names, urdf, {"x": "pan"}) == [
        "shoulder_pan",
        "shoulder_lift",
        "gripper",
        None,
        "pan",
    ]


def test_units_guess() -> None:
    grip = [False, False, True]
    calibrated = [np.array([[-100.0, 20.0, 0.0], [40.0, 99.0, 100.0]]), np.array([[3.0, 5.0, 1.0]])]
    degrees = [np.array([[-120.0, 20.0, 0.0], [40.0, 99.0, 30.0]])] * 3
    radians = [np.array([[-1.5, 0.2, 0.0], [0.4, 2.9, 1.0]])] * 3
    assert guess_units(calibrated, grip) == "range"
    assert guess_units(degrees, grip) == "deg"
    assert guess_units(radians, grip) == "rad"
    # one corrupted episode does not flip the vote
    spike = np.array([[180.0, 20.0, 0.0]])
    assert guess_units([*calibrated, calibrated[0], spike], grip) == "range"
    assert guess_units([*radians, np.array([[90.0, 0.0, 0.0]])], grip) == "rad"


def test_violations_per_joint_and_side() -> None:
    x = np.array([[0.0, 5.0], [11.5, 5.0], [12.0, -3.0], [0.0, np.nan]])
    lo, hi, tol = np.array([-10.0, -2.0]), np.array([10.0, np.nan]), np.array([1.0, 1.0])
    out = find_violations(x, lo, hi, tol)  # joint 1 has no upper limit: not checked
    assert [(v.joint, v.side, v.rows, v.first_row, v.excess) for v in out] == [
        (0, "upper", 2, 1, 2.0)
    ]


def test_episodes_beyond_a_limit_are_flagged(multi_dataset: Path, tmp_path: Path) -> None:
    limit_deg = 50.0
    urdf = _urdf(
        tmp_path / "robot.urdf",
        {
            "shoulder_pan": (-math.radians(limit_deg), math.radians(limit_deg)),
            "shoulder_lift": (-3.0, 3.0),
        },
    )
    meta = load_meta(multi_dataset)
    want = set()
    for d in iter_episode_data(meta):
        pan = np.concatenate([d.state[:, 0], d.action[:, 0]])
        if np.abs(pan).max() > limit_deg + 1.0:
            want.add(d.episode_index)
    assert want, "fixture should have episodes beyond the limit"
    report = lint(multi_dataset, Settings.load(thumbnails=False, urdf=urdf))
    assert set(report.flagged_episodes("L019")) == want
    notes = [f.message for f in report.dataset_findings if f.check == "L019"]
    assert any("no URDF joint for" in m and "gripper.pos" in m for m in notes)
    f = next(f for e in report.episodes for f in e.findings if f.check == "L019")
    assert f.details["urdf_joint"] == "shoulder_pan" and float(f.details["excess"]) > 1.0


def test_calibrated_range_and_missing_urdf_skip(multi_dataset: Path, tmp_path: Path) -> None:
    urdf = _urdf(tmp_path / "robot.urdf", {"shoulder_pan": (-0.1, 0.1)})
    plain = lint(multi_dataset, Settings.load(thumbnails=False))
    assert {e.verdicts["L019"].value for e in plain.episodes} == {"skip"}
    ranged = lint(multi_dataset, Settings.load(thumbnails=False, urdf=urdf, joint_units="range"))
    assert {e.verdicts["L019"].value for e in ranged.episodes} == {"skip"}
    assert any("-100..100" in f.message for f in ranged.dataset_findings if f.check == "L019")


def test_config_urdf_table(tmp_path: Path) -> None:
    cfg = tmp_path / "demo.toml"
    cfg.write_text(
        '[urdf]\npath = "robots/so101.urdf"\nunits = "deg"\n'
        '[urdf.joints]\n"main_pan" = "shoulder_pan"\n'
    )
    s = Settings.load(cfg)
    assert s.urdf == tmp_path / "robots" / "so101.urdf"
    assert (s.joint_units, s.joint_map) == ("deg", {"main_pan": "shoulder_pan"})


def test_robot_type_presets() -> None:
    from demo_lint.core.limits import PRESETS, preset_for

    assert preset_for("so100") == "so100"
    assert preset_for("so100_follower") == "so100"
    assert preset_for("SO101_Leader") == "so101"
    assert preset_for("bi_so100_follower") == "so100"
    assert preset_for("so1000") is None
    assert preset_for("koch_follower") is None and preset_for(None) is None
    names = [j.name for j in PRESETS["so101"]]
    assert names == [
        "shoulder_pan",
        "shoulder_lift",
        "elbow_flex",
        "wrist_flex",
        "wrist_roll",
        "gripper",
    ]


def test_built_in_limits_apply_without_a_urdf(multi_dataset: Path) -> None:
    import dataclasses

    from demo_lint.pipeline import joint_limit_spec

    meta = load_meta(multi_dataset)  # robot_type "synthetic_so101": no preset
    assert joint_limit_spec(meta, Settings.load()) == (None, [])
    so = dataclasses.replace(meta, robot_type="so100_follower")
    spec, notes = joint_limit_spec(so, Settings.load())
    assert spec is not None and spec.units == "deg" and "built-in so100" in spec.source
    assert "robot_type 'so100_follower'" in notes[0].message
    assert spec.upper["action"][0] == pytest.approx(math.degrees(1.91986))
    assert joint_limit_spec(so, Settings.load(robot="none")) == (None, [])
    forced, _ = joint_limit_spec(meta, Settings.load(robot="so101"))
    assert forced is not None and "--robot" in forced.source
    report = lint(multi_dataset, Settings.load(thumbnails=False, robot="so101"))
    assert {e.verdicts["L019"].value for e in report.episodes} <= {"pass", "flag"}
