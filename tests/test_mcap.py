"""ROS 2 / MCAP import: synthetic bags (JointState + CompressedImage) become a v3 dataset that
lints clean, and timing faults recorded in a bag surface as the checks that own them."""

from __future__ import annotations

from dataclasses import dataclass, field
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("mcap_ros2")

import av
from mcap_ros2.writer import Writer

from demo_lint.cli import main
from demo_lint.config import McapTopics, Settings
from demo_lint.core import synthetic
from demo_lint.core.resample import hold, nominal_fps
from demo_lint.errors import DemoLintError
from demo_lint.io.dataset import iter_episode_data, load_meta
from demo_lint.pipeline import import_mcap, lint

DEPS = """
================================================================================
MSG: std_msgs/Header
builtin_interfaces/Time stamp
string frame_id
================================================================================
MSG: builtin_interfaces/Time
int32 sec
uint32 nanosec
"""
JOINT_STATE = (
    "std_msgs/Header header\nstring[] name\nfloat64[] position\nfloat64[] velocity\n"
    "float64[] effort" + DEPS
)
COMPRESSED = "std_msgs/Header header\nstring format\nuint8[] data" + DEPS
IMAGE = (
    "std_msgs/Header header\nuint32 height\nuint32 width\nstring encoding\nuint8 is_bigendian\n"
    "uint32 step\nuint8[] data" + DEPS
)
ARRAY = """std_msgs/MultiArrayLayout layout
float64[] data
================================================================================
MSG: std_msgs/MultiArrayLayout
std_msgs/MultiArrayDimension[] dim
uint32 data_offset
================================================================================
MSG: std_msgs/MultiArrayDimension
string label
uint32 size
uint32 stride
"""
FPS = 30
T0 = 1_700_000_000 * 10**9
TOPICS = McapTopics(
    state="/follower/joint_states",
    action="/leader/joint_states",
    cameras={"front": "/camera/front/compressed"},
    task="pick the cube",
    robot_type="synthetic_so101",
)


@dataclass
class BagFaults:
    state_gap: tuple[int, int] | None = None  # (row, missing rows): state messages not recorded
    state_back: int | None = None  # row whose stamp steps back 2 frames
    camera_drop: tuple[int, int] | None = None  # (row, frames) the camera did not deliver
    camera_lag: int = 0  # picture content k frames behind its stamp
    action_array: bool = False  # action as Float64MultiArray (no header: log time)
    raw_image: str | None = None  # sensor_msgs/Image with this encoding instead of PNG
    skip: set[int] = field(default_factory=set)


def _png(rgb: np.ndarray) -> bytes:
    enc = av.CodecContext.create("png", "w")
    enc.width, enc.height, enc.pix_fmt = rgb.shape[1], rgb.shape[0], "rgb24"
    enc.time_base = Fraction(1, FPS)
    frame = av.VideoFrame.from_ndarray(rgb, format="rgb24")
    return b"".join(bytes(p) for p in enc.encode(frame) + enc.encode(None))


def _header(ns: int) -> dict:
    return {"stamp": {"sec": ns // 10**9, "nanosec": ns % 10**9}, "frame_id": ""}


def write_bag(path: Path, seed: int, faults: BagFaults | None = None, n: int = 120) -> Path:
    f = faults or BagFaults()
    ep = synthetic.episode(n, FPS, seed=seed, width=96, height=72)
    names = list(synthetic.JOINT_NAMES)
    step = 10**9 // FPS
    with path.open("wb") as fh:
        w = Writer(fh)
        js = w.register_msgdef("sensor_msgs/msg/JointState", JOINT_STATE)
        arr = w.register_msgdef("std_msgs/msg/Float64MultiArray", ARRAY)
        cam = (
            w.register_msgdef("sensor_msgs/msg/Image", IMAGE)
            if f.raw_image
            else w.register_msgdef("sensor_msgs/msg/CompressedImage", COMPRESSED)
        )
        for r in range(n):
            t = T0 + r * step
            if f.state_back is not None and r == f.state_back:
                t -= 2 * step
            gap = f.state_gap is not None and f.state_gap[0] <= r < sum(f.state_gap)
            if not gap:
                msg = {
                    "header": _header(t),
                    "name": names,
                    "position": ep.state[r].tolist(),
                    "velocity": [],
                    "effort": [],
                }
                w.write_message(TOPICS.state, js, msg, log_time=t + 1000)
            if f.action_array:
                layout = {"dim": [], "data_offset": 0}
                w.write_message(
                    TOPICS.action,
                    arr,
                    {"layout": layout, "data": ep.action[r].tolist()},
                    log_time=t - 500_000,
                )
            else:
                rev = names[::-1]  # out of order on purpose: the importer reorders by name
                msg = {
                    "header": _header(t - 500_000),
                    "name": rev,
                    "position": ep.action[r][::-1].tolist(),
                    "velocity": [],
                    "effort": [],
                }
                w.write_message(TOPICS.action, js, msg, log_time=t - 400_000)
            drop = f.camera_drop is not None and f.camera_drop[0] <= r < sum(f.camera_drop)
            if drop:
                continue
            gray = ep.frames[max(0, r - f.camera_lag)]
            rgb = np.repeat(gray[..., None], 3, axis=2)
            if f.raw_image == "mono8":
                body = {
                    "height": 72,
                    "width": 96,
                    "encoding": "mono8",
                    "is_bigendian": 0,
                    "step": 96,
                    "data": gray.tobytes(),
                }
            elif f.raw_image == "bgr8":
                body = {
                    "height": 72,
                    "width": 96,
                    "encoding": "bgr8",
                    "is_bigendian": 0,
                    "step": 96 * 3,
                    "data": rgb[..., ::-1].tobytes(),
                }
            else:
                body = {"format": "png", "data": _png(rgb)}
            w.write_message(
                TOPICS.cameras["front"], cam, {"header": _header(t)} | body, log_time=t + 2000
            )
        w.finish()
    return path


def test_hold_and_rate() -> None:
    # the 4th message is stamped before the 3rd: it counts from where it sits in the file (30)
    src = np.array([10, 20, 30, 25, 40])
    h = hold(src, np.array([5, 12, 29, 35, 50]))
    assert h.picks.tolist() == [0, 0, 1, 3, 4] and h.before_first == 1
    assert nominal_fps(np.arange(0, 10**9, 10**9 // 30)) == 30.0


@pytest.fixture(scope="module")
def bags(tmp_path_factory: pytest.TempPathFactory) -> list[Path]:
    d = tmp_path_factory.mktemp("bags")
    faults = {
        5: BagFaults(state_gap=(60, 6)),
        6: BagFaults(camera_drop=(50, 25)),
        7: BagFaults(camera_lag=4),
    }
    return [write_bag(d / f"ep{i:02d}.mcap", seed=10 + i, faults=faults.get(i)) for i in range(9)]


@pytest.fixture(scope="module")
def imported(bags: list[Path], tmp_path_factory: pytest.TempPathFactory) -> Path:
    out = tmp_path_factory.mktemp("imported") / "ds"
    import_mcap(bags, out, TOPICS)
    return out


def test_import_writes_a_v3_dataset(imported: Path) -> None:
    meta = load_meta(imported)
    assert meta.codebase_version == "v3.0" and meta.fps == FPS and len(meta.episodes) == 9
    assert meta.features["observation.state"].names == synthetic.JOINT_NAMES
    assert meta.features["action"].names == synthetic.JOINT_NAMES  # reordered by name
    assert meta.episodes[5].length == 120 - 6
    assert {"q01", "q99"} <= set(meta.stats["action"])
    first = next(iter_episode_data(meta))
    ep = synthetic.episode(120, FPS, seed=10, width=96, height=72)
    np.testing.assert_allclose(first.state, ep.state, atol=1e-4)
    np.testing.assert_allclose(first.action, ep.action, atol=1e-4)
    np.testing.assert_allclose(first.timestamps, np.arange(120) / FPS, atol=1e-5)


def test_bag_faults_surface_as_their_checks(imported: Path) -> None:
    r = lint(imported, Settings.load(thumbnails=False, backend="python"))
    assert r.flagged_episodes("L001") == [5]  # 6 state messages missing
    assert r.flagged_episodes("L015") == [6]  # camera delivered nothing for 25 frames
    assert 7 in r.flagged_episodes("L004")  # picture content 4 frames behind
    clean = [e for e in r.episodes if e.episode_index < 5]
    assert all(v.value in ("pass", "skip", "unknown") for e in clean for v in e.verdicts.values())


def test_other_message_types(tmp_path: Path) -> None:
    bag = write_bag(
        tmp_path / "a.mcap", seed=3, faults=BagFaults(action_array=True, raw_image="bgr8")
    )
    mono = write_bag(
        tmp_path / "b.mcap", seed=4, faults=BagFaults(action_array=True, raw_image="mono8")
    )
    out = tmp_path / "ds"
    m = import_mcap([bag, mono], out, TOPICS)
    assert m["episodes"][0]["action"]["time"] == "log"  # arrays have no header
    meta = load_meta(out)
    assert meta.features["action"].names == ("0", "1", "2", "3", "4", "5")
    d = next(iter_episode_data(meta))
    ep = synthetic.episode(120, FPS, seed=3, width=96, height=72)
    np.testing.assert_allclose(d.action, ep.action, atol=1e-4)


def test_out_of_order_stamp_reaches_l002(tmp_path: Path) -> None:
    bags = [write_bag(tmp_path / f"{i}.mcap", seed=i, n=90) for i in range(3)]
    bags.append(write_bag(tmp_path / "back.mcap", seed=9, faults=BagFaults(state_back=40), n=90))
    out = tmp_path / "ds"
    import_mcap(bags, out, TOPICS)
    r = lint(out, Settings.load(thumbnails=False, backend="python"))
    assert r.flagged_episodes("L002") == [3]


def test_topics_file_and_cli(
    bags: list[Path], tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    cfg = tmp_path / "topics.toml"
    cfg.write_text(
        '[mcap]\nstate = "/follower/joint_states"\naction = "/leader/joint_states"\n'
        'task = "pick"\n[mcap.cameras]\nfront = "/camera/front/compressed"\n'
    )
    t = McapTopics.load(cfg)
    assert t.cameras == {"front": "/camera/front/compressed"} and t.time == "header"
    bad = tmp_path / "bad.toml"
    bad.write_text('[mcap]\nstate = "/s"\ncamera = "/x"\n')
    with pytest.raises(DemoLintError, match="unknown"):
        McapTopics.load(bad)
    assert main(["import-mcap", str(bags[0]), "--list"]) == 0
    assert "sensor_msgs/msg/JointState" in capsys.readouterr().out
    out = tmp_path / "cli"
    assert (
        main(["import-mcap", str(bags[0]), str(bags[1]), "--topics", str(cfg), "--out", str(out)])
        == 0
    )
    assert len(load_meta(out).episodes) == 2 and (out / "demo_lint_import.json").is_file()
