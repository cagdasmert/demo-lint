# Outputs

| File | Written by | Read by |
|---|---|---|
| [terminal table](#terminal) | `check` | you |
| [`report.json`](#reportjson) | `check --out` / `--json` | `review`, `fix`, `realign`, `trim`, `score`, your scripts |
| [`report.html`](#reporthtml) | `check --out` / `--html` | a browser |
| [`decisions.json`](#decisionsjson) | `review` | `fix --decisions` |
| [`demo_lint_faults.json`](#demo_lint_faultsjson) | `inject` | `score` |
| [`demo_lint_import.json`](#demo_lint_importjson) | `import-mcap` | you |

```mermaid
erDiagram
    REPORT ||--o{ EPISODE : "episodes[]"
    REPORT ||--o{ FINDING : "findings[]"
    REPORT ||--|| SUMMARY : summary
    REPORT ||--|| DATASET : dataset
    EPISODE ||--o{ LAG : "lags{camera}"
    EPISODE }o--o{ FINDING : "episode index"
    DECISIONS ||--o{ DECISION : "episodes{index}"
    DECISION }o--|| EPISODE : "same index"
    REPORT {
        int schema_version
        object tool
        object thresholds
    }
    EPISODE {
        int episode_index
        int length
        float duration_s
        object verdicts
        float idle_head_s
        float idle_tail_s
    }
    FINDING {
        string check
        string severity
        int episode
        string camera
        string message
        object details
    }
    LAG {
        float lag_frames
        float peak
        float prominence
        bool confident
        bool ambiguous
    }
    DECISION {
        string decision
        string note
        string decided_at
    }
```

## Terminal

See [Getting started](getting-started.md#reading-the-terminal-output). `--quiet` prints only
the summary.

## report.json

A stable, versioned schema: `schema_version` is bumped on any breaking change.

```json
{
  "schema_version": 1,
  "tool": {"name": "demo-lint", "version": "0.1.0", "backend": "rust"},
  "dataset": {
    "source": "lerobot/svla_so101_pickplace",
    "root": "/path/to/the/local/copy",
    "codebase_version": "v3.0",
    "robot_type": "so100_follower",
    "fps": 30.0,
    "total_episodes": 50,
    "total_frames": 11939,
    "cameras": ["observation.images.up", "observation.images.side"]
  },
  "thresholds": {"gap_factor": 1.5, "...": "every threshold used"},
  "summary": {
    "severity_counts": {"info": 4, "warn": 20, "error": 23},
    "episodes_checked": 50,
    "episodes_flagged": {"L001": [], "L004": [3, 5, 7], "L005": [1, 5, 6], "...": []},
    "dataset_verdicts": {"L013": "pass", "L020": "pass", "L004": "pass"},
    "elapsed_s": 3.094,
    "recording_s": 397.967,
    "realtime_factor": 128.6,
    "workers": 14
  },
  "findings": [
    {
      "check": "L004",
      "severity": "error",
      "episode": 3,
      "camera": "observation.images.up",
      "message": "observation.images.up: video lags state by +3.10 frames (+103 ms), peak 0.54",
      "details": {
        "lag_frames": 3.1,
        "lag_ms": 103.3,
        "deviation_frames": 3.074,
        "explained_by_systematic_offset": false,
        "robust_z": 7.09,
        "support": 0.965,
        "peak": 0.539,
        "prominence": 0.708
      }
    }
  ],
  "episodes": [
    {
      "episode_index": 3,
      "length": 183,
      "duration_s": 6.1,
      "tasks": ["pink lego brick into the transparent box"],
      "verdicts": {"L001": "pass", "L004": "flag", "L005": "pass", "...": "..."},
      "video_frames": {"observation.images.up": 183, "observation.images.side": 183},
      "idle_head_s": 0.433,
      "idle_tail_s": 0.733,
      "lags": {
        "observation.images.up": {
          "lag_frames": 3.1001, "peak": 0.5394, "prominence": 0.7084,
          "confident": true, "ambiguous": false
        }
      }
    }
  ]
}
```

| Field | Meaning |
|---|---|
| `dataset.source` | what was passed on the command line (path or Hub id) |
| `dataset.root` | the local folder that was read |
| `thresholds` | every threshold used for this run |
| `summary.episodes_flagged` | per episode-level check, the flagged episode indices |
| `summary.dataset_verdicts` | L013, L020, and L004 at dataset level (`flag` = a camera has a systematic offset) |
| `summary.realtime_factor` | recording time ÷ run time |
| `findings[].episode` | `null` for dataset-level findings |
| `findings[].details` | check-specific values (lags, frame numbers, joints, policies…) |
| `episodes[].verdicts` | `pass`, `flag`, `unknown` or `skip` per check |
| `episodes[].lags` | the L004 estimate per camera. Positive `lag_frames` = the video is late |

Non-finite numbers are written as `null`.

Example: list the episodes flagged by L004 with `jq`:

```bash
jq '.summary.episodes_flagged.L004' out/report/report.json
```

Or the lag of every flagged camera:

```bash
jq -r '.findings[] | select(.check=="L004" and .episode!=null)
       | "\(.episode)\t\(.camera)\t\(.details.lag_frames)"' out/report/report.json
```

## report.html

One self-contained file: no network access, no external scripts, light and dark themes.

- a header with the dataset summary and the run (time, backend, workers);
- one card per check with its count; click a card to show only the episodes it flagged, or
  tick "flagged only";
- dataset-level findings;
- one row per episode: verdicts, a mid-episode frame, a state-versus-video motion sparkline,
  the L004 lag and the findings;
- click a row to expand its L004 cross-correlation plot, one curve per camera.

Use `--no-thumbnails` to make it smaller.

## decisions.json

Written by `review` as you decide, atomically (temporary file, then rename).

```json
{
  "schema_version": 1,
  "dataset": "data/pick",
  "report": "out/pick/report.json",
  "episodes": {
    "7":  {"decision": "drop", "note": "gripper slips", "decided_at": "2026-12-18T14:02:11+00:00"},
    "15": {"decision": "keep", "note": "", "decided_at": "2026-12-18T14:03:40+00:00"}
  }
}
```

`fix --decisions` applies it on top of the automatic plan: `keep` rescues an episode the
checks would drop, `drop` removes one they would keep (reason `review`), undecided episodes
follow the checks. Episode numbers not in the dataset are an error.

## demo_lint_faults.json

Written by `inject` into the corrupted copy: the ground truth for `score`.

```json
{
  "schema_version": 1,
  "source": "./clean",
  "seed": 0,
  "thresholds": {"...": "..."},
  "episodes": [
    {"episode": 12, "fault": "shift", "param": 3.0, "label": "shift:3",
     "expected": ["L004"], "allowed": ["L005"]}
  ]
}
```

- `expected`: checks that must flag this episode. Empty when the fault is too weak to be
  detectable under the thresholds (for example an idle head shorter than `idle_min_s`).
- `allowed`: checks that may fire as a side effect, counted as neither right nor wrong.

## demo_lint_import.json

Written by `import-mcap` into the new dataset:

```json
{
  "schema_version": 1,
  "fps": 30.0,
  "topics": {"state": "/follower/joint_states", "...": "..."},
  "episodes": [
    {
      "episode": 0,
      "bag": "bags/ep_000.mcap",
      "rows": 912,
      "duration_s": 30.4,
      "state_rate_hz": 30.0,
      "time": "header",
      "action": {"messages": 912, "rate_hz": 30.0, "rows_before_first": 0,
                 "max_age_ms": 34.1, "time": "header"},
      "observation.images.front": {"messages": 905, "rate_hz": 30.0,
                 "rows_before_first": 2, "max_age_ms": 67.0, "time": "header"}
    }
  ]
}
```

Per episode: the bag, its rows (one per state message), duration and state rate. Per other
stream: how many messages it had, its rate, how many rows came before its first message
(filled with that first message), and the oldest message a row had to reuse (`max_age_ms`).
A large `max_age_ms` on a camera means it dropped frames; check L015 in the report.
