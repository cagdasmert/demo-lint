# Getting started

This page takes you from installing demo-lint to a cleaned dataset in about ten minutes.

- [Requirements](#requirements)
- [Install](#install)
- [Your first check](#your-first-check)
- [Reading the terminal output](#reading-the-terminal-output)
- [Saving a report](#saving-a-report)
- [Looking at flagged episodes](#looking-at-flagged-episodes)
- [Writing a cleaned copy](#writing-a-cleaned-copy)
- [Next steps](#next-steps)

## Requirements

- Python 3.12 or newer and [uv](https://docs.astral.sh/uv/) (recommended) or pip.
- A LeRobot dataset: a local folder in LeRobot v3.0, v2.1 or v2.0 format, or a Hugging Face
  Hub repo id such as `lerobot/svla_so101_pickplace`.
- Optional: a Rust toolchain, only to build the Rust kernels yourself. Linux and Apple Silicon
  macOS have prebuilt wheels.

## Install

```bash
uv tool install demo-lint      # or: pip install demo-lint
```

To try it without installing, put `uvx` in front: `uvx demo-lint check <dataset>`.

This installs the core: numpy, pyarrow, PyAV (video decoding) and huggingface_hub. That
is enough for `check`, `review`, `realign`, `trim`, `inject` and `score`.

Optional extras add features:

| Extra | Adds | Needed for |
|---|---|---|
| `fix` | LeRobot (`lerobot[dataset]`) | `demo-lint fix` |
| `ros2` | `mcap`, `mcap-ros2-support` | `demo-lint import-mcap` |
| `rust` | `demo-lint-core` | faster signal kernels; results are identical |

```bash
uv tool install "demo-lint[fix]"              # one extra
uv tool install "demo-lint[fix,ros2,rust]"    # all of them
```

Check the install:

```bash
demo-lint --version
```

To work on demo-lint itself, use a clone. There, `uv run demo-lint` replaces `demo-lint` in the
examples below:

```bash
git clone https://github.com/cagdasmert/demo-lint.git
cd demo-lint
uv sync                        # --extra fix for one extra, --all-extras for all of them
uv run demo-lint --version
```

## Your first check

Point `check` at a Hub dataset. It is downloaded once into the Hugging Face cache, then read
from disk:

```bash
demo-lint check lerobot/svla_so101_pickplace
```

Or at a local folder:

```bash
demo-lint check ./data/my_so101_pick
```

`check` never changes the dataset. A 50-episode, two-camera dataset takes a few seconds on a
laptop: demo-lint decodes video to tiny grayscale frames and checks episodes in parallel.

## Reading the terminal output

![demo-lint check terminal output](../assets/check.svg)

The output has three parts.

**1. Header:** dataset name, format version, robot type, frame rate, episode count, total
recording time and camera names.

**2. Episode table:** one row per episode, one column per check:

| Mark | Meaning |
|---|---|
| `X` | flagged: the episode has this problem |
| `?` | unknown: too little signal to judge (e.g. the robot barely moves, or the lag estimate is unstable) |
| `.` | pass |
| `-` | not applicable (e.g. no action column, no camera) |

The `notes` column shows the first finding of a flagged episode.

**3. Summary:** for each check, its severity, how many episodes it flagged and which ones.
Dataset-level findings follow (`info` lines are context, not problems), then the totals and
the run time.

What the checks mean is explained in [Checks](checks.md).

## Saving a report

```bash
demo-lint check ./data/my_so101_pick --out out/report
```

This writes two files:

- `out/report/report.json`: every verdict and finding, in a stable schema that the other
  commands read. See [Outputs](outputs.md).
- `out/report/report.html`: one self-contained page with thumbnails, motion sparklines and,
  for L004, the correlation plot. Open it in any browser; it needs no network.

## Looking at flagged episodes

Numbers are not always enough. `review` opens a local page that plays each flagged episode at
the flagged moment and lets you decide:

```bash
demo-lint review ./data/my_so101_pick --report out/report/report.json
```

Press `a` to keep an episode, `x` to drop it, `j`/`k` to move between episodes and `?` for
all keys. Your verdicts are saved to `out/report/decisions.json` as you go.

## Writing a cleaned copy

`fix` writes a new dataset without the episodes that should not be trained on. It needs the
`fix` extra.

Preview first:

```bash
demo-lint fix ./data/my_so101_pick --report out/report/report.json --dry-run --out ./clean
```

Then write it, applying your review verdicts and recomputing `stats.json`:

```bash
demo-lint fix ./data/my_so101_pick \
  --report out/report/report.json \
  --decisions out/report/decisions.json \
  --recompute-stats \
  --out ./data/my_so101_pick_clean
```

By default `fix` drops episodes flagged by L003, L004, L006, L015, L016 and L017: the problems
that make an episode wrong, not just untidy. Episodes whose only L004 problem is the camera's
systematic offset are kept, because `realign` can repair them.

Check the result again:

```bash
demo-lint check ./data/my_so101_pick_clean
```

## Next steps

- [Use cases](use-cases.md): complete workflows, such as cleaning before training, a CI
  gate, or importing ROS 2 bags.
- [CLI reference](cli.md): every command and option.
- [Configuration](configuration.md): thresholds, URDF joint limits, policies.
