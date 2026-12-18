# CLI reference

```
demo-lint [-h] [--version] [-v] COMMAND ...
```

| Command | What it does | Writes |
|---|---|---|
| [`check`](#check) | lint a dataset | reports only (optional) |
| [`review`](#review) | local page to watch flagged episodes and mark keep/drop | `decisions.json` |
| [`fix`](#fix) | new dataset without flagged episodes (via LeRobot) | new dataset |
| [`realign`](#realign) | new dataset with each camera's systematic offset shifted out | new dataset |
| [`trim`](#trim) | new dataset with idle heads/tails cut down | new dataset |
| [`import-mcap`](#import-mcap) | ROS 2 bags to a LeRobot v3.0 dataset | new dataset |
| [`inject`](#inject) | copy of a clean dataset with known faults | new dataset + manifest |
| [`score`](#score) | precision/recall of a report against an inject manifest | nothing |

How the commands connect:

```mermaid
flowchart LR
    bags[("ROS 2 bags")] -- import-mcap --> ds
    ds[("dataset<br/>folder or Hub id")] -- check --> rep[("report.json<br/>report.html")]
    rep -- review --> dec[("decisions.json")]
    ds -- "fix --report --decisions" --> clean[("cleaned dataset")]
    rep -.-> clean
    dec -.-> clean
    ds -- "realign --report" --> aligned[("aligned dataset")]
    rep -.-> aligned
    ds -- "trim --report" --> trimmed[("trimmed dataset")]
    rep -.-> trimmed
    ds -- inject --> corrupt[("corrupted copy<br/>+ demo_lint_faults.json")]
    corrupt -- "check, then score" --> pr["precision / recall"]
```

**Common rules**

- `DATASET` is a local folder (LeRobot v3.0, v2.1 or v2.0) or a Hugging Face Hub repo id
  (`owner/name`), downloaded once into the Hugging Face cache or `DEMO_LINT_HUB_CACHE`.
- No command writes into `DATASET`. `--out` must be a new or empty folder.
- `fix`, `realign`, `trim` and `inject` need a v3.0 source. On v2 they stop and print the
  LeRobot conversion command.
- `-v` / `--verbose` (before the command) prints debug logging.
- Options shared by several commands:

| Option | Meaning |
|---|---|
| `--config FILE` | TOML with `[thresholds]`, `[run]` and `[urdf]` tables; see [Configuration](configuration.md) |
| `--workers N` | parallel episodes; default one per CPU core |
| `--backend {auto,python,rust}` | signal kernels; `auto` uses Rust when installed. Results are identical |
| `--dry-run` | print the plan, write nothing (`fix`, `realign`, `trim`) |

**Exit codes:** `0` ok, `1` findings at or above `--fail-on` (`check` only), `2` usage or
dataset error.

---

## check

Lint a dataset. Read-only.

```
demo-lint check DATASET [--out DIR] [--json FILE] [--html FILE]
                [--fail-on {error,warn}] [--quiet] [--episodes 0,3,7]
                [--no-thumbnails] [--urdf FILE] [--robot {auto,none,so100,so101}]
                [--joint-units {auto,deg,rad,range}] [--policy LIST]
                [--config FILE] [--workers N] [--backend {auto,python,rust}]
```

| Option | Meaning |
|---|---|
| `--out DIR` | write `DIR/report.json` and `DIR/report.html` |
| `--json FILE`, `--html FILE` | write one report to a chosen path |
| `--fail-on {error,warn}` | exit 1 if any finding has this severity or higher (for CI). `info` never fails |
| `--quiet` | summary only, no per-episode table |
| `--episodes LIST` | check a comma-separated subset, e.g. `0,3,7`. Dataset-relative checks then compare only within that subset |
| `--no-thumbnails` | skip the thumbnails in `report.html` (a little faster) |
| `--urdf FILE` | robot URDF for joint limits (L019); overrides `--robot` |
| `--robot {auto,none,so100,so101}` | built-in limits when no URDF; `auto` reads `robot_type` from `info.json` |
| `--joint-units {auto,deg,rad,range}` | units of joint positions for L019; `auto` detects them |
| `--policy LIST` | policies to judge for L020: `act`, `diffusion`, `smolvla`, `pi0`, `pi05`, comma-separated, or `all`. Blocking issues become errors |

Examples:

```bash
demo-lint check lerobot/svla_so101_pickplace
demo-lint check ./data/pick --out out/pick
demo-lint check ./data/pick --fail-on error --quiet
demo-lint check ./data/koch --urdf koch.urdf
demo-lint check ./data/pick --policy pi05 --fail-on error
```

## review

Serve a local page (127.0.0.1 only) that plays each flagged episode's cameras in sync,
starting at the flagged moment, with joint trajectories and a playhead below the video. For
L004 a second line shows the state the late camera is really showing.

```
demo-lint review DATASET [--report FILE] [--decisions FILE] [--drop CHECKS] [--all]
                 [--port PORT] [--no-open] [--config FILE] [--workers N] [--backend ...]
```

| Option | Meaning |
|---|---|
| `--report FILE` | `report.json` from `check`; without it, the dataset is linted first |
| `--decisions FILE` | where verdicts are saved; default `decisions.json` next to the report (or in the current folder) |
| `--drop CHECKS` | the checks `fix` would drop by, to show what happens to undecided episodes |
| `--all` | queue every episode, not only flagged ones |
| `--port PORT` | port to listen on (default 8766) |
| `--no-open` | do not open a browser |

Keys on the page:

| Key | Action |
|---|---|
| `j` / `↓`, `k` / `↑` | next / previous episode |
| `space` | play / pause |
| `,` `.` | one frame back / forward |
| `←` `→` | one second back / forward |
| `m` | jump to the next flagged moment |
| `s` | speed 1× → ½× → ¼× |
| `a` | keep, go to the next undecided episode |
| `x` | drop, go to the next undecided episode |
| `u` | clear the decision |
| `n` | write a note (`Enter` saves) |
| `h` | show undecided episodes only |
| `?` / `Esc` | help |

## fix

Write a new dataset without the flagged episodes, using LeRobot's own dataset tools. Needs
the `fix` extra.

```
demo-lint fix DATASET --out DIR [--report FILE] [--decisions FILE] [--drop CHECKS]
              [--recompute-stats] [--dry-run] [--config FILE] [--workers N] [--backend ...]
```

| Option | Meaning |
|---|---|
| `--out DIR` | the new dataset (required) |
| `--report FILE` | reuse this `report.json` instead of linting again |
| `--decisions FILE` | `decisions.json` from `review`: `keep` rescues an episode the checks would drop, `drop` removes one they would keep; undecided episodes follow the checks |
| `--drop CHECKS` | checks whose flagged episodes are removed. Default `L003,L004,L006,L015,L016,L017`. Any episode-level check may be listed; L013 and L020 are dataset-level and cannot |
| `--recompute-stats` | recompute `meta/stats.json` of the new dataset |
| `--dry-run` | print which episodes would be dropped and why |

Episodes whose only L004 finding is explained by the camera's systematic offset are not
dropped for L004: `realign` repairs them.

How the drop list is decided:

```mermaid
flowchart TD
    ep["episode"] --> f{"flagged by a check<br/>in --drop?"}
    f -- no --> keep1["keep"]
    f -- yes --> l4{"only L004, explained by<br/>a systematic offset?"}
    l4 -- yes --> keep1
    l4 -- no --> drop1["drop"]
    keep1 --> d{"decisions.json"}
    drop1 --> d
    d -- "keep" --> K["keep"]
    d -- "drop" --> D["drop (reason: review)"]
    d -- "undecided" --> same["as planned"]
```

## realign

Write a copy with each camera's systematic offset shifted out. Only metadata and parquet rows
change; videos are copied, not re-encoded.

```
demo-lint realign DATASET --out DIR [--report FILE] [--offset CAMERA=FRAMES ...]
                  [--dry-run] [--config FILE] [--workers N] [--backend ...]
```

| Option | Meaning |
|---|---|
| `--report FILE` | take the offsets from the systematic-offset findings of this report; without it (and without `--offset`), the dataset is linted to measure them |
| `--offset CAMERA=FRAMES` | the lag to remove, e.g. `wrist=2` (positive = video late). Repeatable; overrides the report. `CAMERA` is the full key or its last part |

Offsets are rounded to whole frames. Each episode loses the edge rows that would point outside
its own video segment, and timestamps are re-based to 0. Lint the copy again afterwards.

## trim

Write a copy with idle heads and tails (L005) cut down. All cameras move with the data, so
synchronisation is unchanged.

```
demo-lint trim DATASET --out DIR [--report FILE] [--keep-s SECONDS] [--dry-run]
               [--config FILE] [--workers N] [--backend ...]
```

| Option | Meaning |
|---|---|
| `--report FILE` | `report.json` of this dataset; without it, the dataset is linted first |
| `--keep-s SECONDS` | stillness left at each trimmed edge (default 0.5) |

Episodes with no motion at all are left as they are (drop them with `fix`). Judge sync on the
untrimmed data and trim last.

## import-mcap

Write ROS 2 bags (`.mcap`, one bag per episode) as a LeRobot v3.0 dataset. Needs the `ros2`
extra; no ROS installation is required.

```
demo-lint import-mcap BAGS... [--topics FILE] [--out DIR] [--list]
```

| Option | Meaning |
|---|---|
| `BAGS` | `.mcap` files, or folders searched for them |
| `--topics FILE` | TOML topic map, see [Configuration](configuration.md#ros-2-topic-map) |
| `--out DIR` | the new dataset |
| `--list` | print each bag's topics and message types, write nothing |

Supported messages:

- joint streams: `sensor_msgs/msg/JointState` (`position`, reordered by name),
  `std_msgs/msg/Float64MultiArray` and `Float32MultiArray` (`data`, in order; these have no
  header, so their time is the log time);
- cameras: `sensor_msgs/msg/CompressedImage` (jpeg, png) and `sensor_msgs/msg/Image`
  (`rgb8`, `bgr8`, `rgba8`, `bgra8`, `mono8`).

The state stream is the row clock. Action and cameras contribute their latest message at or
before each row (zero-order hold). `demo_lint_import.json` in the output records the topics
and how many rows each stream had to fill in.

## inject

Write a copy of a clean dataset with known faults, plus a ground-truth manifest
`demo_lint_faults.json`. Used to measure precision and recall.

```
demo-lint inject DATASET --faults SPEC --out DIR [--per-fault N] [--fraction F]
                 [--seed N] [--config FILE]
```

| Option | Meaning |
|---|---|
| `--faults SPEC` | comma-separated `kind:value` list, see below |
| `--per-fault N` | episodes per fault |
| `--fraction F` | episodes per fault as a fraction of the dataset (default 0.1) |
| `--seed N` | random seed for picking episodes |

| Fault | Value | Effect | Should trigger |
|---|---|---|---|
| `shift:K` | frames | state shifted K frames against video | L004 |
| `drop:N` | frames | N rows removed | L001 (+ L003 if N > 1) |
| `dup:N` | frames | N rows duplicated | L002 (+ L003 if N > 1) |
| `idle:Ss` | seconds | still head inserted | L005 |
| `freeze:Ss` | seconds | state frozen while action moves | L006 |
| `camfreeze:Ss` | seconds | camera picture frozen while the arm moves | L015 |
| `copy:N` | frames | episode replaced by a copy of another, N head frames trimmed | L016 |
| `nan:N` | cells | N cells of an action joint set to NaN mid-episode | L017 |
| `jump:X` | joint ranges | one-frame spike in an action joint | L018 |
| `lag:K` | frames | action moved K frames earlier | L007 |
| `bias:X` | joint ranges | constant offset added to every action joint | L007 |
| `stale:F` | fraction | `stats.json` computed without the last F of the episodes | L013 |

Seconds accept `s` or `ms` (`idle:2s`, `freeze:800ms`). `lag` and `bias` need an action
column.

## score

Precision and recall of a report against an `inject` manifest.

```
demo-lint score REPORT MANIFEST [--baseline REPORT]
```

| Argument | Meaning |
|---|---|
| `REPORT` | `report.json` of the corrupted dataset |
| `MANIFEST` | `demo_lint_faults.json` written by `inject` |
| `--baseline REPORT` | `report.json` of the clean source: flags already present there are excluded |

Output: one line per check with true positives, false positives, false negatives, excluded
episodes, precision and recall. Side effects that a fault may legitimately cause in other
checks (for example L004 around a dropped row) are counted as neither.
