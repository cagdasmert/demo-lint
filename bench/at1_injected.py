"""AT-1: injected-corruption precision/recall per check.

For every clean dataset and severity level, write one corrupted copy carrying every fault type
(each on its own random episodes), lint it, and score it against the injection manifest. Flags
the clean baseline already raises are excluded (they are real defects, not injected ones).

    uv run python bench/at1_injected.py data/hub/A data/hub/B data/hub/C --work out/at1
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import shutil
import time
from collections import defaultdict
from pathlib import Path

from demo_lint.config import Settings
from demo_lint.core.faults import parse_faults
from demo_lint.io.json_report import report_to_dict
from demo_lint.pipeline import inject, lint, score

SEVERITIES = [
    "shift:2,drop:1,dup:1,idle:1.5s,freeze:0.6s,camfreeze:0.6s,copy:0,nan:1,jump:0.3,lag:2,bias:0.05,stale:0.1",
    "shift:3,drop:2,dup:2,idle:2s,freeze:0.8s,camfreeze:1s,copy:5,nan:3,jump:0.5,lag:3,bias:0.1,stale:0.2",
    "shift:5,drop:5,dup:4,idle:3s,freeze:1.5s,camfreeze:2s,copy:12,nan:10,jump:1,lag:6,bias:0.2,stale:0.3",
]
TARGET = {"precision": 0.90, "recall": 0.95}
SWEEP_SHIFTS = (-3, -2, 2, 3, 5)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("datasets", nargs="+", type=Path)
    ap.add_argument("--work", type=Path, default=Path("out/at1"))
    ap.add_argument("--fraction", type=float, default=0.08, help="episodes per fault")
    ap.add_argument("--backend", default="auto")
    ap.add_argument("--keep", action="store_true", help="keep corrupted copies")
    args = ap.parse_args()
    settings = Settings.load(backend=args.backend, thumbnails=False)
    totals: dict[str, list[int]] = defaultdict(lambda: [0, 0, 0])
    shift_by_k: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    runs = []
    t0 = time.perf_counter()
    for ds in args.datasets:
        baseline = report_to_dict(lint(ds, settings))
        for level, spec in enumerate(SEVERITIES):
            out = args.work / f"{ds.name}_s{level}"
            shutil.rmtree(out, ignore_errors=True)
            manifest = inject(ds, out, parse_faults(spec), fraction=args.fraction, seed=100 + level)
            report = report_to_dict(lint(out, settings))
            sc = score(report, manifest, baseline)
            flagged = set(report["summary"]["episodes_flagged"]["L004"])
            pre = set(baseline["summary"]["episodes_flagged"]["L004"]) | {
                e["episode_index"]
                for e in baseline["episodes"]
                if e["verdicts"].get("L004") == "unknown"
            }
            for e in manifest["episodes"]:
                if e["fault"] == "shift" and e["episode"] not in pre:
                    k = e["label"]
                    shift_by_k[k][0] += e["episode"] in flagged
                    shift_by_k[k][1] += 1
            for c, s in sc.items():
                totals[c][0] += s.tp
                totals[c][1] += s.fp
                totals[c][2] += s.fn
            runs.append(
                {
                    "dataset": ds.name,
                    "severity": spec,
                    "scores": {c: dataclasses.asdict(s) for c, s in sc.items()},
                }
            )
            print(
                f"{ds.name:32s} level {level}: "
                + "  ".join(f"{c} {s.tp}/{s.fp}/{s.fn}" for c, s in sc.items()),
                flush=True,
            )
            if not args.keep:
                shutil.rmtree(out, ignore_errors=True)

    # L004 sweep: shift 15% of episodes (a minority, so the dataset median stays put) by k frames
    sweep: dict[int, list[int]] = defaultdict(lambda: [0, 0, 0])  # k -> hit, evaluable, fp
    sweep_unknown: dict[str, int] = {}
    for ds in args.datasets:
        baseline = report_to_dict(lint(ds, settings))
        pre = set(baseline["summary"]["episodes_flagged"]["L004"])
        unknown = {
            e["episode_index"]
            for e in baseline["episodes"]
            if e["verdicts"].get("L004") == "unknown"
        }
        sweep_unknown[ds.name] = len(unknown)
        pre |= unknown  # the check said it cannot judge these: not evaluable
        for k in SWEEP_SHIFTS:
            for seed in (1, 2, 3, 4):
                out = args.work / f"{ds.name}_shift{k}_{seed}"
                shutil.rmtree(out, ignore_errors=True)
                m = inject(ds, out, parse_faults(f"shift:{k}"), fraction=0.15, seed=seed * 7 + k)
                rep = report_to_dict(lint(out, settings))
                flagged = set(rep["summary"]["episodes_flagged"]["L004"])
                shifted = {e["episode"] for e in m["episodes"]}
                sweep[k][0] += len((shifted - pre) & flagged)
                sweep[k][1] += len(shifted - pre)
                sweep[k][2] += len(flagged - pre - shifted)
                shutil.rmtree(out, ignore_errors=True)
        print(f"{ds.name:32s} L004 sweep done", flush=True)

    lines = [
        "| check | TP | FP | FN | precision | recall | AT-1 |",
        "|---|---|---|---|---|---|---|",
    ]
    ok_all = True
    for c in sorted(totals):
        tp, fp, fn = totals[c]
        p = tp / (tp + fp) if tp + fp else float("nan")
        r = tp / (tp + fn) if tp + fn else float("nan")
        ok = (tp + fp == 0 or p >= TARGET["precision"]) and (tp + fn == 0 or r >= TARGET["recall"])
        ok_all &= ok
        lines.append(
            f"| {c} | {tp} | {fp} | {fn} | {p:.1%} | {r:.1%} | {'pass' if ok else 'FAIL'} |"
        )
    lines += [
        "",
        "L004 sweep (15% of episodes shifted per run, 4 seeds per dataset):",
        "",
        "| shift (frames) | detected / evaluable | recall | false flags on unshifted |",
        "|---|---|---|---|",
    ]
    for k, (hit, n, fp) in sorted(sweep.items()):
        ok = n == 0 or hit / n >= TARGET["recall"]
        ok_all &= ok if abs(k) >= 2 else True
        lines.append(
            f"| {k:+d} | {hit} / {n} | {hit / n:.1%} | {fp} |"
            if n
            else f"| {k:+d} | 0 / 0 | - | {fp} |"
        )
    lines.append(
        "\nNot evaluable (L004 `unknown` on the clean dataset: too short or no motion): "
        + ", ".join(f"{k} {v}" for k, v in sweep_unknown.items())
    )
    lines += ["", "| L004 shift (matrix runs) | detected / evaluable | recall |", "|---|---|---|"]
    for k in sorted(shift_by_k, key=lambda s: float(s.split(":")[1])):
        hit, n = shift_by_k[k]
        lines.append(f"| {k} | {hit} / {n} | {hit / n:.1%} |" if n else f"| {k} | 0 / 0 | - |")
    table = "\n".join(lines)
    print(
        "\n" + table + f"\n\nAT-1 overall: {'PASS' if ok_all else 'FAIL'} "
        f"({time.perf_counter() - t0:.0f} s)"
    )
    stamp = time.strftime("%Y-%m-%d")
    (Path("bench/results") / f"at1_{stamp}.md").write_text(
        f"# AT-1 injected corruption ({stamp})\n\nDatasets: "
        + ", ".join(d.name for d in args.datasets)
        + f"\n\nSeverities (one corrupted copy each, {args.fraction:.0%} of episodes per "
        "fault):\n\n"
        + "\n".join(f"- `{s}`" for s in SEVERITIES)
        + "\n\n"
        + table
        + f"\n\nAT-1 overall: **{'PASS' if ok_all else 'FAIL'}**\n"
    )
    (Path("bench/results") / f"at1_{stamp}.json").write_text(json.dumps(runs, indent=1))


if __name__ == "__main__":
    main()
