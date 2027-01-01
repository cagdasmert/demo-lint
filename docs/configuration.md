# Configuration

Most runs need no configuration. Use a config file to pin thresholds for CI, to give a robot's
URDF and joint mapping, or to choose policies for L020.

- [Where settings come from](#where-settings-come-from)
- [Config file](#config-file)
- [`[thresholds]`](#thresholds)
- [`[run]`](#run)
- [`[urdf]`](#urdf)
- [ROS 2 topic map](#ros-2-topic-map)
- [Environment variables](#environment-variables)

## Where settings come from

```mermaid
flowchart LR
    d["built-in defaults<br/>(Thresholds, Settings)"] --> f["--config FILE<br/>[thresholds] [run] [urdf]"]
    f --> c["command-line options<br/>--workers, --backend, --urdf, --policy…"]
    c --> s["effective settings<br/>(thresholds saved in report.json)"]
```

Later sources win. Command-line options override the file; the file overrides the defaults.
The thresholds actually used are written into every `report.json`, so a report always says
how it was produced.

## Config file

A TOML file passed with `--config` to `check`, `review`, `fix`, `realign`, `trim` or `inject`:

```toml
[thresholds]
desync_max_lag_frames = 1.5   # tolerate up to 1.5 frames of camera lag
idle_min_s = 2.0              # only flag idle edges longer than 2 s

[run]
workers = 8
backend = "auto"              # auto | python | rust
thumbnails = true             # thumbnails in report.html
policies = ["act", "pi05"]    # L020; or "act,pi05", or "all"

[urdf]
path = "robots/koch.urdf"     # relative to this file
units = "auto"                # auto | deg | rad | range
robot = "auto"                # built-in limits when no path: auto | none | so100 | so101

[urdf.joints]                 # dataset column name = URDF joint name
"shoulder_pan.pos" = "joint_1"
"shoulder_lift.pos" = "joint_2"
```

Unknown threshold names are an error, so a typo cannot silently fall back to a default.

## `[thresholds]`

Every field of `Thresholds` (`src/demo_lint/types.py`) can be set here. They are explained
per check in [Checks](checks.md). The full list with defaults:

| Check | Threshold | Default |
|---|---|---|
| L001 | `gap_factor` | 1.5 |
| L003 | `length_mismatch_frames` | 1 |
| L004 | `desync_max_lag_frames` | 1.0 |
| L004 | `desync_robust_z` | 3.0 |
| L004 | `desync_search_s` | 0.5 |
| L004 | `desync_min_peak` | 0.3 |
| L004 | `desync_tie_margin` | 0.03 |
| L004 | `desync_ambiguity` | 0.06 |
| L004 | `desync_min_support` | 0.8 |
| L004 | `desync_mad_floor_frames` | 0.25 |
| L004 | `desync_min_confident` | 5 |
| L004 | `desync_min_windows` | 3.0 |
| L005 | `idle_min_s` | 1.0 |
| L005 | `idle_eps` | 0.02 |
| L006 | `freeze_min_s` | 0.5 |
| L006 | `freeze_state_tol` | 1e-6 |
| L006 | `freeze_action_eps` | 0.02 |
| L006 | `freeze_response_s` | 0.2 |
| L015 | `camera_freeze_min_s` | 0.5 |
| L015 | `camera_freeze_eps` | 0.2 |
| L015 | `camera_freeze_travel` | 0.05 |
| L015 | `camera_repeat_info_rate` | 0.05 |
| L016 | `duplicate_eps` | 0.01 |
| L016 | `duplicate_max_shift_s` | 0.5 |
| L016 | `duplicate_min_overlap` | 0.8 |
| L016 | `duplicate_min_travel` | 0.05 |
| all motion checks | `scale_tail` | 0.001 |
| all motion checks | `scale_stretch` | 1.25 |
| L018 | `jump_quantile` | 0.99 |
| L018 | `jump_ratio` | 6.0 |
| L018 | `jump_min` | 0.1 |
| L018 | `jump_min_steps` | 300 |
| L007 | `tracking_min_lag` | −15 |
| L007 | `tracking_max_lag` | 30 |
| L007 | `tracking_min_peak` | 0.5 |
| L007 | `tracking_lag_floor` | 1.5 |
| L007 | `tracking_robust_z` | 5.0 |
| L007 | `tracking_residual_ratio` | 3.0 |
| L007 | `tracking_residual_floor` | 0.03 |
| L007 | `tracking_min_confident` | 5 |
| L019 | `joint_limit_tol_deg` | 1.0 |
| L019 | `joint_limit_tol_m` | 0.002 |
| L019 | `joint_limit_systematic` | 0.25 |
| L013 | `stats_rel_tol` | 0.01 |

The defaults were tuned on injected faults in real SO-100/SO-101 datasets (100% precision and
recall in the injected-corruption benchmark) and checked on ten public datasets. Change them
when your data differs, and use `inject` + `score` to see the effect (see
[Use cases](use-cases.md#10-measure-how-well-demo-lint-works-on-your-data)).

## `[run]`

| Key | Default | Command-line equivalent |
|---|---|---|
| `workers` | 0 (one per CPU core) | `--workers` |
| `backend` | `"auto"` | `--backend` |
| `thumbnails` | `true` | `--no-thumbnails` |
| `policies` | `""` (none) | `--policy` |

## `[urdf]`

Joint limits for L019.

| Key | Default | Meaning |
|---|---|---|
| `path` | none | URDF file, relative to the config file. Same as `--urdf` |
| `units` | `"auto"` | units of the dataset's joint positions: `deg`, `rad`, `range` (LeRobot's −100..100), or `auto` to detect. Same as `--joint-units` |
| `robot` | `"auto"` | built-in limits when no URDF: `so100`, `so101`, `none`, or `auto` from `robot_type`. Same as `--robot` |
| `[urdf.joints]` | empty | dataset column name → URDF joint name, when they differ |

How a joint is matched and compared:

```mermaid
flowchart TD
    col["dataset column<br/>e.g. shoulder_pan.pos"] --> map{"in [urdf.joints]?"}
    map -- yes --> j["that URDF joint"]
    map -- no --> name["URDF joint matching the name<br/>without .pos, lowercased"]
    j --> u{"units"}
    name --> u
    u -- deg --> cmpd["limits converted to degrees"]
    u -- rad --> cmpr["limits in radians"]
    u -- "range (−100..100)" --> skip["L019 skipped:<br/>no fixed angle"]
    cmpd --> res["compare with<br/>tolerance"]
    cmpr --> res
```

Without a mapping, a column matches the URDF joint whose name equals the column name
(lowercased, without a `.pos` / `_pos` suffix) or ends it after a separator, so
`main_shoulder_pan` matches `shoulder_pan`. Columns without a match are not checked.

Only revolute and prismatic joints with a `<limit lower upper>` are used; continuous joints
have no limits. URDF files with a DOCTYPE or entity declarations are refused.

## ROS 2 topic map

`demo-lint import-mcap --topics topics.toml` reads an `[mcap]` table:

```toml
[mcap]
state = "/follower/joint_states"      # required; JointState or Float64MultiArray; the row clock
action = "/leader/joint_states"       # optional
task = "pick the cube"                # task string for every episode
time = "header"                       # "header" stamps, or "log" (recorder time)
fps = 30                              # optional; default: the state stream's rate
robot_type = "so101_follower"         # optional; written to info.json

[mcap.cameras]                        # observation.images.<name> = topic
front = "/camera/front/image_raw/compressed"
wrist = "/camera/wrist/image_raw"
```

- With `time = "header"`, demo-lint falls back to log time for a stream whose header stamps
  are zero or missing.
- If the action topic is a `JointState` with the same joint names as the state in another
  order, it is reordered to match. Different joint names are an error.
- All bags must have the same camera sizes.
- Unknown keys are an error.

## Environment variables

| Variable | Effect |
|---|---|
| `DEMO_LINT_HUB_CACHE` | folder for Hub downloads (default: the Hugging Face cache) |
| `HF_HUB_OFFLINE=1` | never touch the network; Hub ids must already be downloaded |
| `HF_TOKEN` | Hugging Face token, for private or gated datasets you have access to |
