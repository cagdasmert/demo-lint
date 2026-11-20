"""AT-5 helper: lint public datasets, then sample flagged episodes for manual video review.

Lints each dataset (local path or Hub repo id), writes report.json + report.html per dataset,
and a review sheet with N randomly sampled flagged (episode, check) pairs. Watch each one in the
HTML report or LeRobot's visualizer and fill in the "confirmed" column; field precision is
confirmed / reviewed (AT-5 target >= 80 %).

    uv run python bench/survey.py lerobot/svla_so101_pickplace lerobot/svla_so100_pickplace ... \
        --out out/survey --sample 30
"""

from __future__ import annotations

import argparse
import random
import time
import traceback
from pathlib import Path

from demo_lint.config import Settings
from demo_lint.io.html_report import write_html_report
from demo_lint.io.hub import resolve_source
from demo_lint.io.json_report import write_json_report
from demo_lint.pipeline import lint


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("datasets", nargs="+")
    ap.add_argument("--out", type=Path, default=Path("out/survey"))
    ap.add_argument("--sample", type=int, default=30)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    settings = Settings.load()
    pool: list[tuple[str, int, str, str]] = []
    status: list[str] = []
    for source in args.datasets:
        name = source.replace("/", "__")
        try:
            root = resolve_source(source, cache_dir=settings.hub_cache)
            report = lint(root, settings, source=source)
        except Exception as exc:  # survey must finish: record the crash and move on
            status.append(f"| {source} | CRASH: {type(exc).__name__}: {exc} | | | |")
            traceback.print_exc()
            continue
        out = args.out / name
        write_json_report(report, out / "report.json")
        write_html_report(report, out / "report.html")
        counts = report.severity_counts()
        flagged_eps = {f.episode for f in report.findings if f.episode is not None}
        status.append(
            f"| {source} | ok | {len(report.episodes)} | {len(flagged_eps)} | "
            f"{counts['error']} / {counts['warn']} |"
        )
        for f in report.findings:
            if f.episode is not None:
                pool.append((source, f.episode, f.check, f.message))
        print(f"{source}: {len(report.episodes)} episodes, {len(flagged_eps)} flagged", flush=True)
    rng = random.Random(args.seed)
    sample = rng.sample(pool, min(args.sample, len(pool)))
    lines = [
        f"# AT-5 field survey ({time.strftime('%Y-%m-%d')})",
        "",
        "| dataset | result | episodes | flagged episodes | errors / warnings |",
        "|---|---|---|---|---|",
        *status,
        "",
        f"## Review sheet ({len(sample)} sampled findings, seed {args.seed})",
        "",
        "Open `<dataset>/report.html`, click the episode, watch the video; mark y / n.",
        "",
        "| # | dataset | episode | check | finding | confirmed (y/n) |",
        "|---|---|---|---|---|---|",
        *[f"| {i + 1} | {s} | {e} | {c} | {m} | |" for i, (s, e, c, m) in enumerate(sample)],
    ]
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "review.md").write_text("\n".join(lines) + "\n")
    print(f"wrote {args.out / 'review.md'}")


if __name__ == "__main__":
    main()
