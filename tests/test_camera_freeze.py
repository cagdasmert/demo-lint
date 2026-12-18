from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from demo_lint.config import Settings
from demo_lint.core.faults import expected_checks, parse_faults
from demo_lint.core.stillness import (
    find_video_freezes,
    repeated_frame_rate,
    span_motion_energy,
)
from demo_lint.io.json_report import report_to_dict
from demo_lint.pipeline import MANIFEST_NAME, inject, lint, score
from demo_lint.types import Thresholds

from .conftest import tree_hash

SETTINGS = Settings.load(workers=4, backend="python", thumbnails=False)
SCALE = np.ones(2)


def _moving(t: int) -> np.ndarray:
    return np.stack([np.linspace(0, 1, t), np.linspace(1, 0, t)], axis=1)


def _frames(n: int, frozen: tuple[int, int] | None = None, seed: int = 0) -> np.ndarray:
    """A moving gradient with sensor noise; frames in `frozen` [a, b) repeat frame a."""
    rng = np.random.default_rng(seed)
    x = np.arange(64)[None, :] + np.arange(48)[:, None]
    out = np.stack([((x + 2 * t) % 200 + rng.normal(0, 1.5, x.shape)) for t in range(n)])
    out = np.clip(out, 0, 255).astype(np.uint8)
    if frozen:
        a, b = frozen
        out[a:b] = out[a]
    return out


def test_frozen_picture_while_the_arm_moves_is_found() -> None:
    se = span_motion_energy(_frames(100, (40, 61)), 15)
    out = find_video_freezes(se, 15, _moving(100), SCALE)
    assert [(f.start_frame, f.n_frames) for f in out] == [(40, 21)]
    assert out[0].travel > 0.05


def test_frozen_picture_of_a_still_scene_is_not_a_fault() -> None:
    se = span_motion_energy(_frames(100, (40, 61)), 15)
    assert find_video_freezes(se, 15, np.zeros((100, 2)), SCALE) == []


def test_short_freezes_and_repeated_frames_pass() -> None:
    frames = _frames(300, (100, 111))  # 11 frames: under the 16-frame window
    frames[1::2][:60] = frames[0::2][:60]  # 2nd half of a pair repeats: half frame rate
    se = span_motion_energy(frames, 15)
    assert find_video_freezes(se, 15, _moving(300), SCALE) == []
    energy = np.ones(299)
    energy[::6] = 0.0  # a 25 fps sensor recorded at 30 fps: one repeat in six
    assert repeated_frame_rate(energy) == pytest.approx(50 / 299)


def test_action_motion_counts_when_the_state_is_stalled_too() -> None:
    se = span_motion_energy(_frames(100, (40, 61)), 15)
    out = find_video_freezes(se, 15, np.zeros((100, 2)), SCALE, action=_moving(100))
    assert len(out) == 1


def test_expected_checks_follow_the_threshold() -> None:
    th = Thresholds()
    assert expected_checks(parse_faults("camfreeze:1s")[0], th) == ("L015",)
    assert expected_checks(parse_faults("camfreeze:0.3s")[0], th) == ()


def test_injected_camera_freeze_is_found_exactly(multi_dataset: Path, tmp_path: Path) -> None:
    before = tree_hash(multi_dataset)
    out = tmp_path / "frozen"
    m = inject(multi_dataset, out, parse_faults("camfreeze:1s"), per_fault=3, seed=11)
    assert tree_hash(multi_dataset) == before
    frozen = {e["episode"] for e in m["episodes"]}
    assert all(e["camera"] == "observation.images.front" for e in m["episodes"])

    report = lint(out, SETTINGS)
    assert set(report.flagged_episodes("L015")) == frozen
    for f in report.findings:
        if f.check == "L015" and f.episode is not None:
            entry = next(e for e in m["episodes"] if e["episode"] == f.episode)
            assert f.camera == entry["camera"]
            assert (
                abs(float(f.details["start_s"]) - entry["start_s"]) <= 0.2
            )  # noisy synthetic video: a few frames before look alike
    baseline = report_to_dict(lint(multi_dataset, SETTINGS))
    manifest = json.loads((out / MANIFEST_NAME).read_text())
    sc = score(report_to_dict(report), manifest, baseline)["L015"]
    assert (sc.tp, sc.fp, sc.fn) == (3, 0, 0)
    info = json.loads((out / "meta" / "info.json").read_text())
    assert info["features"]["observation.images.front"]["info"]["video.codec"] == "h264"


def test_threshold_scales_with_camera_resolution() -> None:
    from demo_lint.core.stillness import freeze_eps

    assert freeze_eps(0.12, 640 * 480) == pytest.approx(0.12)
    assert freeze_eps(0.12, 160 * 120) == pytest.approx(0.48)
    assert freeze_eps(0.12, 0) == pytest.approx(0.12)
