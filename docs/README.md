# demo-lint documentation

demo-lint finds the episodes of a robot demonstration dataset (LeRobot format, or ROS 2 bags)
that will hurt training, explains why, and writes a cleaned copy.

## What problem it solves

Imitation-learning policies copy what is in their demonstrations, including the mistakes. A
camera that runs three frames late, a follower arm that froze for half a second, a demo saved
twice, a second of waiting at the start: none of these crash training, so they go unnoticed,
and the policy quietly learns them. Checking by hand means watching hours of video.

demo-lint reads the data and the video together and flags those episodes in seconds.

```mermaid
flowchart LR
    rec(["Teleoperation<br/>recording"]) --> ds[("LeRobot dataset<br/>or ROS 2 bags")]
    ds --> check["demo-lint check"]
    check --> report["report<br/>terminal · JSON · HTML"]
    report --> review["review<br/>watch, keep / drop"]
    review --> clean["fix · realign · trim"]
    clean --> train(["Training-ready<br/>dataset"])
```

## Contents

| Page | Read it to… |
|---|---|
| [Getting started](getting-started.md) | install demo-lint and clean your first dataset |
| [Use cases](use-cases.md) | follow complete workflows: before training, CI gate, late camera, ROS 2… |
| [CLI reference](cli.md) | look up every command and option |
| [Checks](checks.md) | understand what each of the 14 checks catches and how it decides |
| [Configuration](configuration.md) | tune thresholds, give a URDF, pick policies, map ROS 2 topics |
| [Outputs](outputs.md) | read `report.json`, `report.html`, `decisions.json` and the manifests |
| [Architecture](architecture.md) | see how the code is organised and why |
| [Releasing](releasing.md) | publish a new version to PyPI |

## At a glance

| | |
|---|---|
| **Input** | LeRobot v3.0, v2.1, v2.0 (local folder or Hugging Face Hub id); ROS 2 MCAP bags via `import-mcap` |
| **Checks** | 14: timing, sync, stillness, tracking, cameras, duplicates, bad values, joint limits, statistics, policy fit |
| **Output** | terminal table, `report.json` (stable schema), self-contained `report.html` |
| **Actions** | `review` (local page), `fix` (drop episodes), `realign` (shift a late camera), `trim` (cut idle edges) |
| **Safety** | never writes to the source dataset; network only to download Hub datasets |
| **Speed** | about 100–150× real time on a laptop, with Python or the optional Rust kernels |
| **Licence** | Apache-2.0 |
