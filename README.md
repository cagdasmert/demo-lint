# demo-lint

**What:** `demo-lint <dataset>` finds the episodes of a LeRobotDataset (v3.0, v2.0/v2.1, or ROS 2 bags via `import-mcap`) that will hurt
training (desynced cameras, frozen followers, dropped frames, idle time, stale stats), says why,
and writes a cleaned copy.
**Run:** `uvx demo-lint check lerobot/svla_so101_pickplace --out out/report`
**Worth stealing:** `core/desync.py`, sub-frame camera↔signal lag from motion-energy
cross-correlation. It's pure numpy and lifts into any project that has a video and a sensor
stream.

![demo-lint check on lerobot/svla_so101_pickplace: one row per episode, one mark per check, then a summary per check](assets/check.svg)

**The signature check, L004.** A camera that runs a few frames behind the robot teaches a policy
to act on stale pictures. demo-lint measures that delay per episode by cross-correlating how much
the robot moves with how much the image changes:

![L004: robot-state motion and camera-image motion over time, the camera curve trailing; the correlation-vs-shift curve peaks at +2.2 frames](assets/l004_lag.svg)

**Documentation:** [Getting started](docs/getting-started.md) ·
[Use cases](docs/use-cases.md) · [CLI reference](docs/cli.md) · [Checks](docs/checks.md) ·
[Configuration](docs/configuration.md) · [Outputs](docs/outputs.md) ·
[Architecture](docs/architecture.md)

---

## Install

```bash
uvx demo-lint check lerobot/svla_so101_pickplace   # run it without installing
uv tool install demo-lint                          # or: pip install demo-lint
uv tool install "demo-lint[fix,ros2,rust]"         # + lerobot for `fix`, ROS 2 bags, Rust kernels
```

Needs Python 3.12 or newer. To work on demo-lint itself, clone the repository and run `uv sync`
(`--all-extras` also builds the Rust kernels in `rust/`, which needs a Rust toolchain).

## Use

```bash
demo-lint check lerobot/svla_so101_pickplace                 # Hub repo id (downloaded once)
demo-lint check ./data/my_so101_pick --fail-on error         # CI: exit 1 on any error
demo-lint check ./data/my_so101_pick --out out/report        # report.json + report.html
demo-lint inject ./clean --faults shift:3,drop:2,idle:2s,freeze:0.8s,camfreeze:1s,copy:5,nan:3,jump:0.5,lag:3,bias:0.1,stale:0.2 --out ./corrupt
demo-lint score out/corrupt/report.json ./corrupt/demo_lint_faults.json --baseline out/clean/report.json
demo-lint check ./data/my_koch_pick --urdf koch.urdf   # joint limits (L019); SO-100/101 have them built in
demo-lint check ./data/my_so101_pick --policy pi05 --fail-on error   # can Pi0.5 train on it? (L020)
demo-lint fix ./data/my_so101_pick --drop L003,L004,L006,L015,L016,L017 --recompute-stats --out ./data/my_so101_pick_clean
demo-lint realign ./data/my_so101_pick --report out/report/report.json --out ./aligned  # shift a camera's systematic lag out
demo-lint review ./data/my_so101_pick --report out/report/report.json   # watch flagged episodes, keep/drop
demo-lint trim ./aligned --report out/aligned/report.json --out ./trimmed   # cut idle heads/tails to 0.5 s
demo-lint fix ./data/my_so101_pick --report out/report/report.json --decisions out/report/decisions.json --out ./clean
```

Exit codes: `0` ok, `1` findings at or above `--fail-on`, `2` usage or dataset error.

Formats:
- `check` and `review` read LeRobot v3.0, v2.1 and v2.0.
- `fix`, `trim`, `realign` and `inject` write v3.0 and need a v3.0 source. On a v2 source they
  stop with the conversion command. LeRobot's converter takes v2.1, works in place and pushes
  to the Hub by default, so run it on a copy with `--push-to-hub=false`.
- `import-mcap BAGS --topics topics.toml --out DIR` writes ROS 2 bags (`.mcap`, one per
  episode) as a v3.0 dataset. Install it with `pip install "demo-lint[ros2]"`. `--list` prints each
  bag's topics. The topic map is a TOML file:

  ```toml
  [mcap]
  state = "/follower/joint_states"   # JointState or Float64MultiArray; one row per message
  action = "/leader/joint_states"    # optional
  task = "pick the cube"
  time = "header"                    # header stamps, or "log" (recorder time)
  [mcap.cameras]
  front = "/camera/front/image_raw/compressed"   # -> observation.images.front
  ```

  Action and cameras hold their latest message at or before each state row, so missing or
  out-of-order state messages stay visible to L001/L002 and a camera that drops frames shows up
  as L015.

Outputs:
- **Terminal:** a per-episode table with one mark per check, plus a summary.
- **`report.json`:** a stable, versioned schema (`schema_version: 1`).
- **`report.html`:** one self-contained file (light and dark themes) with per-episode rows,
  mid-episode thumbnails, state-vs-video motion sparklines, and a click-to-expand L004
  correlation plot.
- **`demo-lint realign`:** when a camera is late by the same amount in most episodes, it
  writes a copy with that camera shifted back by whole frames. Only metadata changes and the
  video files are untouched; each episode loses the few edge frames the shift leaves without
  video. Lint the copy again afterwards.
- **`demo-lint trim`:** cuts idle heads and tails (L005) down to `--keep-s` (default 0.5 s)
  instead of dropping the episode. All cameras move with the data, so sync is unchanged; video
  files are untouched. Episodes with no motion at all are left for `fix` to drop. Judge sync
  (L004, `realign`, `fix`) on the untrimmed data and trim last.
- **`demo-lint review`:** a local page on 127.0.0.1 that plays each flagged episode's
  cameras in sync, starting at the flagged moment. Below the video it draws the joint
  trajectories with a playhead; for L004 a second line marks the state the lagging camera is
  really showing. You mark each episode keep (`a`) or drop (`x`) and the page moves to the
  next one; press `?` for all keys. Verdicts go to `decisions.json`. `fix --decisions`
  applies them: "keep" rescues an episode the checks would drop, "drop" removes one they
  would keep, and undecided episodes follow the checks.

## Checks

| id | severity | check | catches |
|---|---|---|---|
| L001 | error | Timestamp gaps | dropped frames: a step above 1.5 frame periods |
| L002 | error | Non-monotonic / duplicate timestamps | time stepping back or standing still |
| L003 | error | Video / data length mismatch | a camera with more or fewer frames than data rows |
| L004 | error | Camera / state desync | a camera ahead of or behind the robot state, measured to sub-frame precision |
| L005 | warn | Idle head / tail | more than 1 s without motion at the start or end |
| L006 | error | Mid-episode freeze | state stuck while the action keeps moving |
| L007 | warn | Action-to-state tracking | a follower lagging or missing the commanded action more than the rest of the dataset |
| L015 | error | Frozen camera | a picture that stops changing while the arm moves |
| L016 | error | Duplicate episode | the same recording saved twice (also trimmed copies) |
| L017 | error | NaN / Inf values | non-finite numbers in any numeric column |
| L018 | warn | Action jump | a one-frame leap in a commanded joint (glitch, wrap-around) |
| L019 | warn | Outside URDF joint limits | joint positions past the robot's limits (SO-100/101 built in, or `--urdf`) |
| L013 | error | Stale `stats.json` | normalization stats that no longer match the data |
| L020 | error | Policy compatibility | features or stats a policy (ACT, Diffusion, SmolVLA, Pi0, Pi0.5) needs but the dataset lacks |

Every threshold is a field of `Thresholds` in `src/demo_lint/types.py` and can be set in a
`--config` TOML (`[thresholds]`).
How each check works: [docs/checks.md](docs/checks.md).

## Layout

```
src/demo_lint/
  types.py        dataclasses, check catalogue, thresholds
  core/           pure logic: timestamps, stats, desync (L004), stillness (L005/L006),
                  realign (edge edits behind `realign` and `trim`),
                  faults (injector transforms), resample (MCAP streams → rows),
                  checks (verdicts/findings), synthetic,
                  rust_kernels (adapter for the optional Rust extension)
  io/             dataset (v3 and v2 reader), mcap_reader (ROS 2 bags),
                  video (PyAV decode → 64×48 gray), v3_writer, hub,
                  json_report, html_report, lerobot_edit (fix via LeRobot's dataset tools),
                  decisions + review_server + review_page.html (`demo-lint review`)
  pipeline.py     lint, inject, realign, trim, score, fix, import_mcap, write_v3_dataset
  cli.py          argparse entry point
rust/             demo_lint_core: the same signal kernels in Rust (PyO3 + numpy + rayon)
bench/            AT-1 (injected corruption), AT-3 (throughput) and L004 cross-check scripts; results/
tests/            pytest; `-m slow` runs the LeRobot round-trip (AT-4)
```

## Acceptance tests

| AT | Status | Evidence |
|---|---|---|
| AT-1 injected corruption | partly met: 3 real datasets × 3 severities, 100% precision and recall on every check, but the L004 shift sweep misses its 95% recall target. It catches every episode shifted by +3 or +5 frames, 56% at +2, and few that are early (33% at −3, 5% at −2); 0 false flags | `bench/results/at1_2027-01-02.md` (`bench/at1_injected.py`) |
| L004 cross-check | an independent lag measurement agrees on whether a camera is late for 13 of 14 cameras; 89% of flags on late cameras confirmed; the few flags left on in-sync cameras (11) are mostly false | `bench/results/l004_crosscheck_2027-01-01.md` (`bench/l004_crosscheck.py`) |
| AT-2 Rust = Python | pass: identical verdicts and findings, max lag diff 0 frames (real data + injected set) | `tests/test_golden.py` |
| AT-3 ≥ 20× real time | pass: ~150× for 2 cameras, ~100× equivalent for 3 cameras at 640×480 (M4 Pro) | `bench/results/at3_*.md` |
| AT-4 `fix` round-trip | pass: loads with `LeRobotDataset`, exactly the kept episodes, recomputed stats, source hash unchanged | `tests/test_fix.py` (`-m slow`) |
| AT-5 field survey | not met: 10 public datasets, no crashes; of 30 sampled flagged episodes 18 confirmed, 3 false (L018, now fixed), 9 L004 lags too small to confirm by eye: 60% strict, 86% of those judged (target 80%). Judged by Claude from frame sheets, not by a person | `bench/results/at5_2026-12-18.md` |

## Why the Rust core is small

Measured on an M4 Pro with 14 threads: PyAV decodes the AV1 640×480 streams of
`svla_so101_pickplace` to 64×48 gray at about 10,000 frames/s. That is ~150× real time for its
2 cameras, or ~100× for 3 cameras: 5× above the 20× target.

PyAV releases the GIL while decoding, so plain threads suffice and multiprocessing is not
needed. Rust is kept only where it pays, so the core **shrank to the signal kernels**:
motion energy, NCC lag, gaps, monotonicity, idle and freeze. It does not decode video. Both
backends run at the same speed, because decoding dominates. The Rust core exists, is
golden-tested against the Python oracle, and is used automatically when installed
(`--backend python|rust|auto`).

## License

Copyright 2026 cagdasmert. Apache License 2.0, see [LICENSE](LICENSE) and [NOTICE](NOTICE).

The built-in SO-100/SO-101 joint limits (L019) are values from the `so101_new_calib.urdf` of
[TheRobotStudio/SO-ARM100](https://github.com/TheRobotStudio/SO-ARM100), also Apache-2.0. The
README images (made by `bench/readme_assets.py`) show `lerobot/svla_so101_pickplace` and
`StrandsAgents/so101_arm2_fill_wrist` (both Apache-2.0).
