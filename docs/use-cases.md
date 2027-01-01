# Use cases

Each section is a complete workflow: who it is for, the commands, and what to look for.

- [1. Clean a dataset before training](#1-clean-a-dataset-before-training)
- [2. Check a recording session before you go home](#2-check-a-recording-session-before-you-go-home)
- [3. Repair a camera that runs late](#3-repair-a-camera-that-runs-late)
- [4. Trim idle starts and ends](#4-trim-idle-starts-and-ends)
- [5. Gate datasets in CI](#5-gate-datasets-in-ci)
- [6. Can this policy train on this dataset?](#6-can-this-policy-train-on-this-dataset)
- [7. Check joint limits of your robot](#7-check-joint-limits-of-your-robot)
- [8. Vet a public dataset from the Hub](#8-vet-a-public-dataset-from-the-hub)
- [9. Lint ROS 2 recordings](#9-lint-ros-2-recordings)
- [10. Measure how well demo-lint works on your data](#10-measure-how-well-demo-lint-works-on-your-data)

The full path from raw recording to a training-ready dataset combines several of these:

```mermaid
flowchart TD
    rec(["Recorded dataset"]) --> check1["check --out report"]
    check1 --> q1{"systematic camera<br/>offset (L004)?"}
    q1 -- yes --> realign["realign<br/>shift the camera back"]
    realign --> check2["check the aligned copy"]
    q1 -- no --> review
    check2 --> review["review<br/>keep / drop flagged episodes"]
    review --> fix["fix --decisions --recompute-stats"]
    fix --> q2{"idle heads / tails<br/>(L005)?"}
    q2 -- yes --> trim["trim --keep-s 0.5"]
    q2 -- no --> final
    trim --> final["check again"]
    final --> train(["Train"])
```

Order matters: judge sync (L004, `realign`, `fix`) on untrimmed data, and trim last.
Trimming removes the still stretches at the edges, which hold little motion signal, but the
lag estimate is more reliable with the whole episode.

## 1. Clean a dataset before training

**For:** anyone about to spend GPU hours on a dataset they recorded or collected.

```bash
demo-lint check ./data/pick --out out/pick
demo-lint review ./data/pick --report out/pick/report.json
demo-lint fix ./data/pick --report out/pick/report.json \
  --decisions out/pick/decisions.json --recompute-stats --out ./data/pick_clean
demo-lint check ./data/pick_clean
```

**What to look for**

- Errors in L003, L004, L006, L015, L016, L017: these episodes contain wrong data and are
  dropped by default.
- Warnings in L005, L007, L018, L019: worth a look in `review`, but often fine to keep. Add
  them to `--drop` if you want them gone.
- L013 *Stale stats.json*: `--recompute-stats` fixes it in the output.

```mermaid
sequenceDiagram
    actor You
    participant DL as demo-lint
    participant Data as ./data/pick
    participant Out as ./data/pick_clean
    You->>DL: check --out out/pick
    DL->>Data: read (never written)
    DL-->>You: table + report.json + report.html
    You->>DL: review --report
    DL-->>You: page at 127.0.0.1, flagged moments
    You->>DL: a = keep, x = drop
    DL-->>You: decisions.json
    You->>DL: fix --decisions --recompute-stats
    DL->>Out: LeRobot writes the kept episodes
    You->>DL: check ./data/pick_clean
    DL-->>You: clean summary
```

## 2. Check a recording session before you go home

**For:** operators recording with a teleoperation rig.

Problems such as a camera that lags or a follower arm that stops responding are cheap to fix
while the rig is still set up, and expensive a week later. Run a quick check on the session:

```bash
demo-lint check ./data/session_2026_12_18 --quiet
```

`--quiet` prints only the summary. Typical session-level findings and what they mean for the
rig:

| Finding | Likely cause at the rig |
|---|---|
| L004 systematic offset on one camera | camera latency (USB bandwidth, buffering, encoding) |
| L001 gaps in many episodes | dropped frames: CPU or disk too slow at the recording frame rate |
| L006 freeze | follower arm not responding (torque off, cable, overload) |
| L007 follower lag far from the rest | a motor or controller misbehaving in some episodes |
| L015 frozen camera | a camera that stopped delivering new frames |
| `info`: a camera repeats N% of frames | the camera delivers fewer fps than recorded |

## 3. Repair a camera that runs late

**For:** datasets where one camera is consistently a few frames behind the robot state.

If `check` reports a *systematic offset* for a camera, the delay comes from the recording
setup and is the same in most episodes. Instead of dropping those episodes, shift the camera
back:

```bash
demo-lint check ./data/pick --out out/pick
demo-lint realign ./data/pick --report out/pick/report.json --dry-run --out ./data/pick_aligned
demo-lint realign ./data/pick --report out/pick/report.json --out ./data/pick_aligned
demo-lint check ./data/pick_aligned --out out/aligned
```

Or give the offset yourself, in frames (positive = video late):

```bash
demo-lint realign ./data/pick --offset wrist=2 --out ./data/pick_aligned
```

How it works:

```mermaid
flowchart LR
    subgraph before["Before: wrist camera +2 frames late"]
        r0["row t"] --> f0["wrist frame t<br/>(shows t − 2)"]
    end
    subgraph after["After realign"]
        r1["row t"] --> f1["wrist frame t + 2<br/>(shows t)"]
    end
    before --> after
```

- Only metadata changes: the camera's segment start moves by whole frames. Videos are copied,
  not re-encoded.
- Each episode loses the few edge rows that would point outside its own video segment.
- Offsets are rounded to whole frames, because LeRobot reads frames by exact timestamp.
  A remaining sub-frame lag (for example 0.4 frames) is normal.

## 4. Trim idle starts and ends

**For:** datasets where the operator waits before starting or after finishing.

A second of a motionless robot at each end teaches a policy to wait. `trim` cuts each idle
head and tail down to `--keep-s` seconds (default 0.5):

```bash
demo-lint trim ./data/pick_clean --report out/clean/report.json --out ./data/pick_trimmed
```

- All cameras move with the data, so synchronisation is unchanged.
- Episodes with no motion at all are left as they are; drop them with `fix` instead.

## 5. Gate datasets in CI

**For:** teams that publish datasets or train on a schedule.

`--fail-on` turns findings into an exit code:

```bash
demo-lint check ./data/pick --fail-on error --quiet --json out/report.json
```

| Exit code | Meaning |
|---|---|
| `0` | no finding at or above `--fail-on` |
| `1` | at least one finding at or above `--fail-on` |
| `2` | usage error or unreadable dataset |

A GitHub Actions job could look like this:

```yaml
- uses: actions/setup-python@v5
  with:
    python-version: "3.12"
- name: Lint dataset
  run: |
    pip install demo-lint
    demo-lint check ./data/pick --fail-on error --quiet --out out/report
- uses: actions/upload-artifact@v4
  if: always()
  with:
    name: demo-lint-report
    path: out/report
```

Use a `--config` file to pin thresholds and policies so the gate does not change silently.
See [Configuration](configuration.md).

## 6. Can this policy train on this dataset?

**For:** choosing or switching policies (ACT, Diffusion, SmolVLA, Pi0, Pi0.5).

```bash
demo-lint check ./data/pick --policy pi05 --fail-on error
demo-lint check ./data/pick --policy all
```

L020 checks what each policy needs at LeRobot's default settings: cameras or environment
state, state and action dimensions (the VLAs pad to 32), task strings, normalization
statistics (for example Pi0.5's `q01`/`q99` quantiles) and whether action chunks fit in the
episodes. Without `--policy`, L020 lists which policies would train as an `info` finding;
with `--policy`, blocking problems for the named policies become errors.

## 7. Check joint limits of your robot

**For:** catching calibration errors and impossible poses.

SO-100 and SO-101 limits are built in and chosen from `robot_type` in `info.json`. For any
other robot, give its URDF:

```bash
demo-lint check ./data/koch_pick --urdf ./urdf/koch.urdf
```

If the dataset's column names differ from the URDF joint names, map them in a config file
(see [Configuration](configuration.md#urdf)). If a joint is out of limits in many episodes,
demo-lint reports a calibration or units problem once instead of flagging every episode.

## 8. Vet a public dataset from the Hub

**For:** deciding whether to train on, or fine-tune with, someone else's data.

```bash
demo-lint check lerobot/svla_so100_pickplace --out out/svla
```

The dataset is downloaded once into the Hugging Face cache (or `DEMO_LINT_HUB_CACHE`). Set
`HF_HUB_OFFLINE=1` to make sure nothing is fetched again. Open `out/svla/report.html` to
browse thumbnails and lag plots without downloading anything else.

Every command accepts a Hub repo id in place of a folder. The editing commands (`fix`,
`realign`, `trim`) read the downloaded copy and write the result to `--out`; the Hub
dataset itself is never changed.

## 9. Lint ROS 2 recordings

**For:** robots recorded with `ros2 bag record` in MCAP format.

Install the extra and list what a bag contains:

```bash
uv tool install "demo-lint[ros2]"
demo-lint import-mcap ./bags --list
```

Write a topic map, `topics.toml`:

```toml
[mcap]
state = "/follower/joint_states"   # JointState or Float64MultiArray; one row per message
action = "/leader/joint_states"    # optional
task = "pick the cube"
time = "header"                    # header stamps, or "log" (recorder time)

[mcap.cameras]
front = "/camera/front/image_raw/compressed"   # -> observation.images.front
```

Import (one bag = one episode) and check:

```bash
demo-lint import-mcap ./bags --topics topics.toml --out ./data/ros_pick
demo-lint check ./data/ros_pick
```

```mermaid
flowchart LR
    bags[("ROS 2 bags<br/>.mcap, one per episode")] --> imp["import-mcap<br/>topic map"]
    imp --> hold["state = row clock<br/>action, cameras: latest message<br/>at or before each row"]
    hold --> v3[("LeRobot v3.0 dataset<br/>+ demo_lint_import.json")]
    v3 --> chk["check"]
```

Because the state stream is the clock and nothing is resampled, missing or out-of-order
state messages remain visible to L001/L002, and a camera that drops frames shows up as L015.
The import manifest records how many rows each stream had to fill in.

## 10. Measure how well demo-lint works on your data

**For:** tuning thresholds, or trusting the tool on a new robot.

Take a clean dataset, inject known faults, and score the report against the ground truth:

```bash
demo-lint check ./clean --out out/clean
demo-lint inject ./clean --faults shift:3,drop:2,idle:2s,freeze:0.8s,camfreeze:1s --out ./corrupt
demo-lint check ./corrupt --out out/corrupt
demo-lint score out/corrupt/report.json ./corrupt/demo_lint_faults.json --baseline out/clean/report.json
```

`score` prints precision and recall per check. `--baseline` excludes flags that were already
in the clean dataset. Fault types are listed in the [CLI reference](cli.md#inject).

```mermaid
flowchart LR
    clean[("clean dataset")] --> inj["inject --faults"]
    inj --> corrupt[("corrupted copy<br/>+ demo_lint_faults.json")]
    corrupt --> chk["check"]
    clean --> base["check (baseline)"]
    chk --> sc["score"]
    base --> sc
    corrupt -. manifest .-> sc
    sc --> pr["precision / recall per check"]
```
