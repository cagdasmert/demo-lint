# Checks

demo-lint has 14 checks. Each one answers a single question about an episode or about the
whole dataset, and returns one of four verdicts:

| Verdict | Terminal | Meaning |
|---|---|---|
| flag | `X` | the problem is present |
| unknown | `?` | too little signal to judge; never counted as a pass |
| pass | `.` | the problem is absent |
| skip | `-` | not applicable (no camera, no action column, no URDF…) |

Flags come with a **finding**: a severity (`error`, `warn` or `info`), a message, and
details such as the camera, the frame and measured values. `info` findings are context, not
problems, and never fail `--fail-on`.

| ID | Severity | Scope | Check | `fix` drops by default |
|---|---|---|---|---|
| [L001](#l001-timestamp-gaps) | error | episode | Timestamp gaps | |
| [L002](#l002-non-monotonic--duplicate-timestamps) | error | episode | Non-monotonic / duplicate timestamps | |
| [L003](#l003-video--data-length-mismatch) | error | episode | Video / data length mismatch | yes |
| [L004](#l004-camera--state-desync) | error | episode + dataset | Camera / state desync | yes |
| [L005](#l005-idle-head--tail) | warn | episode | Idle head / tail | |
| [L006](#l006-mid-episode-freeze) | error | episode | Mid-episode freeze | yes |
| [L007](#l007-action-to-state-tracking) | warn | episode + dataset | Action-to-state tracking | |
| [L015](#l015-frozen-camera) | error | episode | Frozen camera | yes |
| [L016](#l016-duplicate-episode) | error | episode | Duplicate episode | yes |
| [L017](#l017-nan--inf-values) | error | episode | NaN / Inf values | yes |
| [L018](#l018-action-jump) | warn | episode + dataset | Action jump | |
| [L019](#l019-outside-urdf-joint-limits) | warn | episode + dataset | Outside URDF joint limits | |
| [L013](#l013-stale-statsjson) | error | dataset | Stale `stats.json` | — |
| [L020](#l020-policy-compatibility) | error | dataset | Policy compatibility | — |

Every threshold named below is a field of `Thresholds` and can be changed in a config file,
see [Configuration](configuration.md).

## Joint-range units

Joint positions come in degrees, radians, or LeRobot's −100..100 calibration range, and the
gripper often in 0..100. To use one threshold for all of them, motion checks divide every
joint by its **range**: the spread of its finite values in the dataset. A threshold of 0.02
therefore means "2% of how far this joint moves in this dataset".

A few glitched rows would stretch max − min, so when max − min is more than `scale_stretch`
(1.25) times the spread between the 0.1% and 99.9% quantiles (`scale_tail`), the quantile
spread is used instead. A joint that never moves gets a range of 1.

```mermaid
flowchart LR
    raw["joint values<br/>deg, rad or −100..100"] --> rng{"max − min ><br/>1.25 × quantile spread?"}
    rng -- no --> r1["range = max − min"]
    rng -- yes --> r2["range = q99.9 − q0.1"]
    r1 --> div["value / range<br/>= range units"]
    r2 --> div
```

---

## L001 Timestamp gaps

**Catches:** dropped frames. The recorder missed one or more frames, so the robot appears to
jump forward in time.

**Method:** a gap is a step between consecutive `timestamp` values larger than
`gap_factor / fps`.

| Threshold | Default | Meaning |
|---|---|---|
| `gap_factor` | 1.5 | a step above 1.5 frame periods is a gap |

## L002 Non-monotonic / duplicate timestamps

**Catches:** time that goes backwards or stands still: rows recorded twice, or appended out
of order.

**Method:** any step `timestamp[t] − timestamp[t−1] ≤ 0`.

## L003 Video / data length mismatch

**Catches:** a camera whose episode segment has more or fewer frames than the episode has data
rows, so rows and pictures no longer line up.

**Method:** decode the camera's segment and compare the frame count with the row count.

| Threshold | Default | Meaning |
|---|---|---|
| `length_mismatch_frames` | 1 | flag when the counts differ by more than 1 |

## L004 Camera / state desync

**Catches:** a camera that shows the world earlier or later than `observation.state` says it
is. A policy trained on it learns to act on stale (or future) pictures.

**Method:** both the robot and the camera "move" at the same moments. demo-lint measures how
much each one moves per frame and finds the time shift that best lines the two up.

```mermaid
flowchart TB
    s["observation.state<br/>(T, D)"] --> es["state motion energy<br/>E_s(t) = ‖(q_t − q_t−1) / range‖"]
    v["camera segment"] --> g["decode to 64×48 gray"] --> ev["video motion energy<br/>E_v(t) = mean |I_t − I_t−1|"]
    es --> n1["robust normalize<br/>median / MAD, clip ±6"]
    ev --> n2["robust normalize"]
    n1 --> ncc["normalized cross-correlation<br/>for every shift k in ±0.5 s"]
    n2 --> ncc
    ncc --> pk["pick the peak<br/>near-ties go to the peak closest to 0<br/>parabolic fit → sub-frame lag"]
    pk --> conf{"peak ≥ 0.3, not on the<br/>search edge, not ambiguous,<br/>episode long enough?"}
    conf -- no --> unk["unknown"]
    conf -- yes --> est["lag estimate<br/>(+ = video late)"]
```

The [README figure](../assets/l004_lag.svg) shows this on a real episode: the camera curve
trails the state curve, and the correlation peaks at +2.2 frames. An independent measurement
puts the same episode at +1.7 frames.

**Judging, in two steps.** Each episode gets a lag estimate first. Then, per camera, the
estimates of the whole dataset are summarised:

```mermaid
flowchart TD
    all["confident lags of one camera<br/>across episodes (≥ 5 needed)"] --> mode["typical lag = mode<br/>spread = MAD around the mode"]
    mode --> sys{"typical lag > 1 frame AND<br/>most episodes > 1 frame from 0 AND<br/>most within 1 frame of typical?"}
    sys -- yes --> sysf["dataset finding:<br/>systematic offset"]
    ep["one episode's lag"] --> abs{"|lag| > 1 frame?"}
    abs -- yes --> flag["flag"]
    abs -- no --> z{"robust z vs typical<br/>> 3?"}
    z -- yes --> flag
    z -- no --> pass["pass"]
    flag --> ex{"systematic offset AND<br/>within 1 frame of typical?"}
    sysf -.-> ex
    ex -- yes --> exp["flag, explained by the offset<br/>fix keeps it, realign repairs it"]
    ex -- no --> sup{"≥ 80% of resamples<br/>also out of range?"}
    sup -- yes --> real["flag: this episode is off"]
    sup -- no --> unk["unknown"]
```

- The absolute rule (|lag| > 1 frame) depends only on the episode itself, so bad episodes
  elsewhere can never flip a good one.
- The outlier rule (robust z) adds flags for episodes far from the camera's typical lag. It is
  centred on the mode, because a minority of bad episodes drags the median but not the mode.
- One episode is a small sample, and its best shift can land a few frames off by chance. So
  demo-lint rebuilds the estimate 200 times from randomly drawn pieces of the episode, each about
  0.5 s long. A flag stands only when at least `desync_min_support` of the rebuilds are also more
  than 1 frame off, on the same side. Otherwise the verdict is `unknown`, and `fix` keeps the episode.
- With a **systematic offset**, the recording setup is at fault, not the episodes. `fix`
  keeps episodes explained by it, and `realign` shifts it out.

**Unknown** when the robot moves too little (peak below `desync_min_peak`), when the best
shift is at the edge of the search window, when a distinct peak closer to zero is almost as
good (`desync_ambiguity`), when the episode is shorter than `desync_min_windows` search
windows, or when too few resamples agree (`desync_min_support`).

| Threshold | Default | Meaning |
|---|---|---|
| `desync_max_lag_frames` | 1.0 | absolute limit, frames |
| `desync_robust_z` | 3.0 | outlier limit against the camera's typical lag |
| `desync_search_s` | 0.5 | shifts searched: ±0.5 s |
| `desync_min_peak` | 0.3 | minimum correlation to trust the estimate |
| `desync_tie_margin` | 0.03 | peaks within this of the best are tied; the one nearest 0 wins |
| `desync_ambiguity` | 0.06 | a farther peak that beats a closer one by less than this → unknown |
| `desync_min_support` | 0.8 | share of resamples that must agree before a single episode is flagged; 0 turns the rule off |
| `desync_mad_floor_frames` | 0.25 | floor for the spread in the z rule |
| `desync_min_confident` | 5 | confident episodes needed before dataset statistics are used |
| `desync_min_windows` | 3.0 | minimum episode length in search windows |

**How far to trust it:** the [cross-check](../bench/results/l004_crosscheck_2027-01-01.md) compared
L004 with an independent lag measurement on 7 public datasets. Systematic offsets and flags on
late cameras mostly held up. The few single-episode flags left on cameras that are in sync were
mostly false, so look at those in `demo-lint review` before dropping the episodes.

**Known limits:** a single episode that is off by only 2 frames, or whose camera is early rather
than late, often ends up `unknown`; cameras that repeat frames
(delivering fewer fps than recorded) smear the estimate slightly. demo-lint reports such a
camera as an `info` finding.

## L005 Idle head / tail

**Catches:** the robot standing still at the start or end of an episode, for example while
the operator gets ready. A policy trained on it learns to wait.

**Method:** count frames at each end during which neither state nor action leaves a small
box around its starting (or final) value, in joint-range units.

| Threshold | Default | Meaning |
|---|---|---|
| `idle_min_s` | 1.0 | flag an idle head or tail longer than 1 s |
| `idle_eps` | 0.02 | "still" = within 2% of the joint's range |

**Repair:** `demo-lint trim` cuts idle edges down to 0.5 s.

## L006 Mid-episode freeze

**Catches:** the follower arm stops responding: its state stays exactly constant while the
commanded action keeps moving. The recorded pictures and commands no longer match the robot.

**Method:** a run of rows longer than `freeze_min_s` where the state is bit-constant (within
`freeze_state_tol`) while the action travels more than `freeze_action_eps`. The first
`freeze_response_s` of action movement is ignored, since the follower needs time to react.

| Threshold | Default | Meaning |
|---|---|---|
| `freeze_min_s` | 0.5 | minimum freeze length |
| `freeze_state_tol` | 1e-6 | state change still counted as constant, range units |
| `freeze_action_eps` | 0.02 | action travel needed to call it a freeze |
| `freeze_response_s` | 0.2 | follower response time excluded |

## L007 Action-to-state tracking

**Catches:** an episode where the follower arm follows the commanded action differently from
the rest of the dataset: much later, or never reaching the command (a weak motor, a
collision, a controller fault).

**Method:** per episode, the follower lag is the shift that best correlates action velocity
with state velocity (searched from −15 to +30 frames), refined to a fraction of a frame. The
residual is how far each arm joint stays from the shifted command. The gripper is left out:
grasping an object stops it short of the command by design.

Flagged when the lag is far from the dataset median (more than `tracking_lag_floor` frames and
`tracking_robust_z` robust deviations), or when an arm joint's residual is more than
`tracking_residual_ratio` times that joint's median and above `tracking_residual_floor`.

| Threshold | Default |
|---|---|
| `tracking_min_lag`, `tracking_max_lag` | −15, 30 frames |
| `tracking_min_peak` | 0.5 |
| `tracking_lag_floor` | 1.5 frames |
| `tracking_robust_z` | 5.0 |
| `tracking_residual_ratio` | 3.0 |
| `tracking_residual_floor` | 0.03 range units |
| `tracking_min_confident` | 5 episodes |

The dataset's typical follower lag is reported as an `info` finding.

## L015 Frozen camera

**Catches:** a camera whose picture stops changing while the arm moves: a stalled driver, a
USB hiccup, a frame buffer repeating its last image.

**Method:** compare each frame with the frame `camera_freeze_min_s` later (64×48 grayscale).
If they are practically identical while state or action travel in between, the camera was
frozen. The pixel threshold is scaled for the camera's resolution.

| Threshold | Default | Meaning |
|---|---|---|
| `camera_freeze_min_s` | 0.5 | minimum frozen time |
| `camera_freeze_eps` | 0.2 | mean gray-level difference counted as unchanged (for 640×480; scaled by √(640·480 / pixels)) |
| `camera_freeze_travel` | 0.05 | arm travel during the window, range units |
| `camera_repeat_info_rate` | 0.05 | report (as `info`) a camera that repeats at least 5% of its frames |

## L016 Duplicate episode

**Catches:** the same demonstration saved twice, also when the copy was trimmed by a few
frames or re-saved with sensor noise.

**Method:** either signal is enough:

- **motion:** the episode's state and action rows (range units) match an earlier episode's
  within `duplicate_eps`, after a shift of up to `duplicate_max_shift_s`, over at least
  `duplicate_min_overlap` of the longer episode;
- **video:** a camera segment overlaps an earlier episode's segment of the same video file.

Episodes that barely move are not compared: a robot resting in the same pose twice is not a
copied demonstration.

| Threshold | Default |
|---|---|
| `duplicate_eps` | 0.01 range units (mean absolute difference) |
| `duplicate_max_shift_s` | 0.5 s |
| `duplicate_min_overlap` | 0.8 |
| `duplicate_min_travel` | 0.05 range units |

The later episode is flagged; the first one is kept.

## L017 NaN / Inf values

**Catches:** non-finite numbers in any numeric column. One NaN in an action turns a whole
normalized training batch into NaN.

**Method:** scan every numeric column. The other checks then run on a copy where bad cells
are filled in by linear interpolation, so a single bad cell does not hide other problems.

## L018 Action jump

**Catches:** one frame where a commanded joint leaps far from its neighbours: a dropped or
corrupted packet from the leader arm, an encoder misread, an angle wrapping around ±π.

**Method:** per joint, a one-frame step is a jump when it exceeds `jump_ratio` times the
dataset's `jump_quantile` step of that joint and `jump_min` range units. Normal fast motion
spreads the same distance over several frames. The gripper, which snaps open and closed,
gets its own scale.

An all-zero last action row (padding written by some recorders, not a command) is left out
and counted in an `info` finding.

| Threshold | Default | Meaning |
|---|---|---|
| `jump_quantile` | 0.99 | reference step: the joint's 99th percentile |
| `jump_ratio` | 6.0 | a jump is 6× the reference step… |
| `jump_min` | 0.1 | …and at least 10% of the joint's range |
| `jump_min_steps` | 300 | judged only with at least 300 steps in the dataset |

## L019 Outside URDF joint limits

**Catches:** joint positions past the robot's physical limits: miscalibration, a wrong zero,
or mixed-up units.

**Method:** compare every state and action value with the URDF limits, converted to the
dataset's units.

```mermaid
flowchart TD
    src{"limits from"} --> urdf["--urdf FILE"]
    src --> builtin["built-in SO-100 / SO-101<br/>(robot_type or --robot)"]
    src --> none["none → skip"]
    urdf --> units
    builtin --> units
    units{"dataset units<br/>(--joint-units or auto)"} -- "deg / rad" --> cmp["compare per joint<br/>tolerance 1° or 2 mm"]
    units -- "−100..100 range" --> skip["skip with a reason:<br/>no fixed angle to compare"]
    cmp --> sys{"same joint over the limit<br/>in ≥ 25% of episodes?"}
    sys -- yes --> one["one dataset finding:<br/>calibration or URDF zero/units"]
    sys -- no --> per["flag the episodes"]
```

LeRobot's newer calibration records arm joints as −100..100 of the range seen during
calibration. That cannot be compared with a URDF (what angle "100" means depends on the
operator), so L019 is skipped with a reason instead of flagging everything.

| Threshold | Default |
|---|---|
| `joint_limit_tol_deg` | 1.0° (revolute joints) |
| `joint_limit_tol_m` | 0.002 m (prismatic joints) |
| `joint_limit_systematic` | 0.25 of episodes |

The built-in SO-100/SO-101 limits come from `so101_new_calib.urdf` in
[TheRobotStudio/SO-ARM100](https://github.com/TheRobotStudio/SO-ARM100) (Apache-2.0).

## L013 Stale `stats.json`

**Catches:** normalization statistics that no longer match the data, typically after
episodes were added, removed or edited without recomputing them. Training then normalizes with
the wrong mean and spread.

**Method:** recompute mean, std, min and max of every numeric feature from the data (streaming,
bounded memory) and compare with `meta/stats.json`. Also flags a missing `stats.json`,
features without statistics and frame counts that differ.

| Threshold | Default | Meaning |
|---|---|---|
| `stats_rel_tol` | 0.01 | flag values that differ by more than 1% |

**Repair:** `demo-lint fix --recompute-stats`.

## L020 Policy compatibility

**Catches:** datasets a policy cannot train on as they are, found before the training run
crashes or silently trains badly.

**Method:** the requirements of LeRobot's policy configurations and processors at their
default settings:

| Policy | Requires |
|---|---|
| ACT | at least one camera or `observation.environment_state` |
| Diffusion | as ACT, plus `observation.state` and all cameras the same shape |
| SmolVLA, Pi0, Pi0.5 | state and action of at most 32 dimensions; a task string for every sample |
| all | the statistics their normalization needs (mean/std, min/max, or Pi0.5's q01/q99 quantiles) for each listed feature |
| all | episodes at least one action chunk long (ACT 100, Diffusion 64, VLAs 50 steps); shorter ones give only padded samples |

Each issue either *blocks* training (it raises) or *degrades* it (it trains, worse than it
could). Without `--policy`, L020 reports an `info` line listing which policies would train. With
`--policy act,pi05` (or `all`), blocking problems for those policies become errors.
