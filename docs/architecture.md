# Architecture

demo-lint is a Python package (`src/demo_lint`) with an optional Rust extension
(`rust/`, published as `demo_lint_core`). This page explains how the code is organised, how
data flows through a `check` run, and why it is built this way.

- [Design principles](#design-principles)
- [Layers](#layers)
- [Module map](#module-map)
- [The `check` pipeline](#the-check-pipeline)
- [Episode-level and dataset-level checks](#episode-level-and-dataset-level-checks)
- [Writing commands](#writing-commands)
- [Python and Rust backends](#python-and-rust-backends)
- [Reading datasets](#reading-datasets)
- [Concurrency and memory](#concurrency-and-memory)
- [Safety properties](#safety-properties)
- [Testing](#testing)

## Design principles

1. **The source dataset is read-only.** No command writes into the dataset it reads. Commands
   that change data (`fix`, `realign`, `trim`, `inject`) write a new dataset to `--out` and
   refuse a non-empty or identical output folder.
2. **Report first, act second.** `check` only reports. Every editing command can take the
   `report.json` of an earlier `check`, so a human can read (or `review`) what will happen
   before anything is written. Every editing command also has `--dry-run`.
3. **Unit-free thresholds.** Joint positions come in degrees, radians or LeRobot's −100..100
   calibration range. Motion checks therefore work in *joint-range units*: each joint is
   divided by its observed range, so one threshold fits every robot.
4. **"Unknown" is not "pass".** A check that has too little signal (a robot that hardly
   moves, a very short episode, a correlation peak that resampling does not repeat) says `unknown` instead of guessing.
5. **Dataset-relative judgement.** Many checks compare an episode with the rest of its
   dataset (typical camera lag, typical follower lag, typical action step), so a quirk shared
   by the whole recording setup is reported once, not on every episode.
6. **Pure core, thin I/O.** All detection logic is pure numpy over arrays. File formats,
   video decoding, the network and the CLI sit at the edges and can be swapped or tested in
   isolation.

## Layers

```mermaid
flowchart TB
    cli["cli.py<br/>argparse entry point"]
    pipeline["pipeline.py<br/>lint, fix, realign, trim, inject, score, import_mcap"]
    config["config.py<br/>Settings, McapTopics (TOML)"]
    io["io/<br/>dataset readers, video decode, Hub, reports,<br/>review server, MCAP reader, writers"]
    core["core/<br/>pure numpy: checks, signals, statistics,<br/>edge edits, fault transforms"]
    types["types.py<br/>dataclasses, check catalogue, Thresholds"]
    rust["demo_lint_core (Rust, optional)<br/>signal kernels"]

    cli --> pipeline
    cli --> config
    pipeline --> io
    pipeline --> core
    pipeline --> config
    core -. "Kernels interface" .-> rust
    io --> types
    core --> types
    config --> types
```

The dependency rules (kept by convention; check them when adding an import):

| Layer | May import | Must not import |
|---|---|---|
| `types.py`, `errors.py` | numpy, stdlib | anything else in the package |
| `core/` | `types`, `errors`, numpy | `io`, `config`, `pipeline`, `cli` |
| `io/` | `types`, `errors`, third-party I/O libraries | `core`, `pipeline`, `cli` |
| `config.py` | `types`, `errors` | `core`, `io`, `pipeline`, `cli` |
| `pipeline.py` | `core`, `io`, `config`, `types` | `cli` |
| `cli.py` | everything | — |

Because `core/` never touches files, every check can be unit-tested with plain arrays, and
modules such as `core/desync.py` can be copied into another project unchanged.

## Module map

### `core/` — detection logic

| Module | Purpose | Checks |
|---|---|---|
| `checks.py` | Turns signals into verdicts and findings; the `Kernels` interface; dataset-level finalizers | all |
| `timestamps.py` | Gaps and non-monotonic timestamps | L001, L002 |
| `desync.py` | Motion energies, robust normalization, NCC lag with sub-frame refinement, block-bootstrap support, dataset lag statistics | L004 |
| `stillness.py` | Idle head/tail, mid-episode freeze, frozen camera | L005, L006, L015 |
| `tracking.py` | Follower lag and residual from action and state velocities | L007 |
| `stats.py` | Streaming mean/std/min/max (Chan et al.), comparison with `stats.json` | L013 |
| `duplicates.py` | Shifted row matching and shared video segments | L016 |
| `finite.py` | NaN/Inf detection and interpolation for the other checks | L017 |
| `jumps.py` | One-frame action steps relative to the dataset's step distribution | L018 |
| `limits.py` | URDF limits, unit detection (deg / rad / −100..100), built-in SO-100/101 limits | L019 |
| `policies.py` | Requirements of ACT, Diffusion, SmolVLA, Pi0, Pi0.5 | L020 |
| `realign.py` | Edge edits: shift a camera, trim idle rows | — |
| `resample.py` | Zero-order hold of asynchronous ROS 2 streams onto the state clock | — |
| `faults.py` | Known-fault transforms for `inject` | — |
| `synthetic.py` | Synthetic teleoperation episodes with a rendered arm video | — |
| `rust_kernels.py` | Adapter from the Rust extension to the `Kernels` interface | — |

### `io/` — files, video, network

| Module | Purpose |
|---|---|
| `dataset.py` | Read-only LeRobotDataset reader for v3.0, v2.1 and v2.0; all format knowledge lives here |
| `video.py` | PyAV decode of one episode's segment to 64×48 grayscale, plus thumbnails |
| `hub.py` | Resolve a local path or download a Hugging Face Hub repo (the only network access) |
| `json_report.py` | `report.json` schema (`schema_version: 1`) |
| `html_report.py` | Self-contained `report.html` |
| `review_server.py`, `review_page.html` | Loopback-only review page for `demo-lint review` |
| `decisions.py` | `decisions.json` (keep/drop verdicts), written atomically |
| `lerobot_edit.py` | `fix` through LeRobot's own `delete_episodes` / `recompute_stats` |
| `v3_writer.py` | Writes v3.0 files for `inject`, `import-mcap` and synthetic datasets |
| `mcap_reader.py` | ROS 2 bag reading without a ROS install |
| `urdf.py` | Joint limits from a URDF (DOCTYPE and entities refused) |

## The `check` pipeline

```mermaid
sequenceDiagram
    autonumber
    participant CLI as cli.py
    participant Hub as io/hub.py
    participant P as pipeline.lint
    participant DS as io/dataset.py
    participant Pool as Thread pool
    participant V as io/video.py
    participant C as core/checks.py
    participant R as io reports

    CLI->>Hub: resolve dataset (path or repo id)
    Hub-->>CLI: local root
    CLI->>P: lint(root, settings)
    P->>DS: load_meta (info, stats, tasks, episodes)
    P->>P: recompute stats (L013), joint limits (L019), joint ranges
    loop each episode (streamed)
        P->>DS: read episode parquet rows
        P->>Pool: submit job(episode)
        Pool->>V: decode camera segments to 64×48 gray
        Pool->>C: check_episode (L001–L007, L015, L017–L019)
        C-->>Pool: EpisodeResult
    end
    P->>C: finalize_desync (dataset lag stats, L004 verdicts)
    P->>C: finalize_duplicates (L016)
    P->>C: finalize_tracking (L007), finalize_jumps (L018)
    P->>C: stats (L013), policies (L020), limit notes
    P-->>CLI: Report
    CLI->>R: terminal table, report.json, report.html
```

Inside one episode job the data takes this path:

```mermaid
flowchart LR
    parquet[("episode rows<br/>timestamps, state, action")] --> fin["L017 NaN / Inf<br/>interpolate bad cells"]
    fin --> ts["L001 gaps<br/>L002 monotonic"]
    fin --> es["state motion energy<br/>‖Δq / range‖"]
    fin --> still["L005 idle head/tail<br/>L006 freeze"]
    fin --> trk["L007 tracking<br/>lag + residual"]
    fin --> jmp["L018 action steps"]
    fin --> lim["L019 joint limits"]
    video[("camera segment")] --> gray["decode 64×48 gray"]
    gray --> ev["video motion energy<br/>mean |I_t − I_t−1|"]
    gray --> cam["L015 frozen camera"]
    gray --> len["L003 frame count"]
    es --> ncc["L004 NCC over ±0.5 s<br/>sub-frame peak"]
    ev --> ncc
```

## Episode-level and dataset-level checks

Some checks can only be judged with the whole dataset in view. They run in two phases:

```mermaid
flowchart TB
    subgraph phase1["Phase 1: per episode (parallel)"]
        e1["episode 0<br/>lag estimate, tracking, steps"]
        e2["episode 1"]
        e3["episode N"]
    end
    subgraph phase2["Phase 2: dataset finalizers"]
        d4["L004: typical lag per camera<br/>systematic offset?"]
        d16["L016: compare motion and<br/>video segments across episodes"]
        d7["L007: median follower lag<br/>and residual per joint"]
        d18["L018: dataset step quantile<br/>per joint"]
        d13["L013: recomputed vs stored stats"]
        d20["L020: policy requirements"]
    end
    e1 & e2 & e3 --> d4 & d16 & d7 & d18
    d4 --> v["final per-episode verdicts<br/>+ dataset findings"]
    d16 --> v
    d7 --> v
    d18 --> v
    d13 --> v
    d20 --> v
```

Example: if a wrist camera is 3 frames late in almost every episode, phase 2 reports one
dataset-level *systematic offset* finding and marks the episodes' L004 flags as explained by
it. `fix` then keeps those episodes, and `realign` can shift the offset out.

## Writing commands

All writing commands share the same shape: plan from a report, show the plan, write a copy.

```mermaid
flowchart LR
    src[("source dataset<br/>(never modified)")] --> lint["check / report.json"]
    lint --> plan["plan<br/>(--dry-run prints it)"]
    dec[("decisions.json<br/>from review")] -.-> plan
    plan --> fixc["fix<br/>LeRobot delete_episodes"]
    plan --> rea["realign<br/>move camera segment starts"]
    plan --> trimc["trim<br/>cut idle edge rows"]
    fixc --> out1[("new dataset")]
    rea --> out2[("new dataset")]
    trimc --> out3[("new dataset")]
```

- **`fix`** uses LeRobot's own editing tools (`lerobot.datasets.dataset_tools`), so the output
  is exactly what LeRobot itself would write. It needs the `fix` extra.
- **`realign`** and **`trim`** only edit metadata and parquet rows. Video files are copied,
  never re-encoded: a camera is shifted by moving where its segment starts, in whole frames,
  because LeRobot looks frames up by exact timestamp. Rows at the episode edges that would
  point outside the episode's own video segment are dropped.
- **`inject`** writes a corrupted copy and a ground-truth manifest
  (`demo_lint_faults.json`); `score` compares a report against it.

## Python and Rust backends

The numeric hot spots are behind a small interface, `core.checks.Kernels`:

```mermaid
classDiagram
    class Kernels {
        name
        find_gaps()
        find_non_monotonic()
        video_motion_energy()
        state_motion_energy()
        estimate_lag()
        idle_head_tail()
        find_freezes()
    }
    class PythonKernels {
        pure numpy reference
    }
    class RustKernels {
        demo_lint_core
        PyO3 + numpy + rayon
    }
    Kernels <|.. PythonKernels
    Kernels <|.. RustKernels
    class check_episode {
        uses Kernels only
    }
    check_episode --> Kernels
```

- The Python functions are the reference ("oracle") implementation.
- The Rust extension implements the same arithmetic. `tests/test_golden.py` checks that both
  give identical verdicts and findings on real and injected data.
- `--backend auto` (the default) uses Rust when `demo_lint_core` is importable and Python
  otherwise.

Both backends run at the same overall speed, because decoding video dominates. PyAV releases
the GIL while decoding, so plain threads scale across cores. Rust was kept only for the signal
kernels, where it costs little to maintain; it does not decode video.

## Reading datasets

`io/dataset.py` maps every supported format onto the same `DatasetMeta` and `EpisodeData`
types, so no check knows which format it is looking at.

```mermaid
flowchart LR
    v3["LeRobot v3.0<br/>multi-episode parquet + video files<br/>meta/episodes/*.parquet"] --> meta
    v21["LeRobot v2.1<br/>per-episode parquet + mp4<br/>episodes_stats.jsonl"] --> meta
    v20["LeRobot v2.0<br/>per-episode parquet + mp4<br/>stats.json"] --> meta
    bag["ROS 2 bags (.mcap)"] -- "import-mcap" --> v3
    meta["DatasetMeta<br/>EpisodeMeta + VideoSegment"] --> checks["checks"]
```

- **v3.0:** many episodes share one data file and one video file per camera; each episode's
  rows and video time span come from `meta/episodes/*.parquet`.
- **v2.0 / v2.1:** one data file and one mp4 per camera per episode; the video segment is the
  whole file. v2.1's per-episode statistics are aggregated the way LeRobot does it.
- **ROS 2 bags** are first converted to v3.0 by `import-mcap`, then checked like any other
  dataset.

Writing commands (`fix`, `realign`, `trim`, `inject`) need a v3.0 source and stop with the
LeRobot conversion command otherwise.

## Concurrency and memory

- Episodes are read one at a time and handed to a thread pool (`--workers`, default one per
  CPU core). At most `2 × workers` episodes are in flight, so memory stays bounded by a few
  episodes, not the dataset size.
- Video is decoded straight to 64×48 grayscale; full-resolution frames are never kept.
- `stats.json` is recomputed in a streaming way (parallel variance merge), so L013 also uses
  bounded memory.

## Safety properties

- **No writes to the source**, and `--out` must be new or empty and differ from the source.
- **Network only in `io/hub.py`**, when the dataset argument is a Hub repo id. Set
  `HF_HUB_OFFLINE=1` to forbid it. `DEMO_LINT_HUB_CACHE` sets the download folder.
- **Review server on loopback only** (`127.0.0.1`), with a Host-header check; videos are
  addressed by camera index and episode number through the dataset's metadata, never by a
  path from the request.
- **URDF parsing refuses DOCTYPE and entity declarations**, which closes the usual XML
  expansion and external-fetch tricks.
- **`decisions.json` is written atomically** (temporary file and rename).

## Testing

| What | Where |
|---|---|
| Unit tests per check, on synthetic arrays and synthetic datasets | `tests/test_*.py` |
| Rust = Python on real and injected data | `tests/test_golden.py` |
| `fix` output loads in `LeRobotDataset`, source unchanged | `tests/test_fix.py` (`pytest -m slow`) |
| Injected-corruption precision and recall on real datasets | `bench/at1_injected.py`, `bench/results/` |
| Throughput | `bench/results/at3_*.md` |
| Field survey on 10 public datasets | `bench/results/at5_2026-12-18.md` |
