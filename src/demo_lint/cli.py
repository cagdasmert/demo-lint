"""Command-line entrypoint: demo-lint check | inject | fix | score."""

from __future__ import annotations

import argparse
import json
import logging
import math
import sys
from collections.abc import Sequence
from pathlib import Path

from demo_lint import __version__
from demo_lint.config import Settings
from demo_lint.core.faults import parse_faults
from demo_lint.errors import DemoLintError
from demo_lint.io.dataset import load_meta
from demo_lint.io.hub import resolve_source
from demo_lint.io.json_report import read_json_report, write_json_report
from demo_lint.pipeline import (
    MANIFEST_NAME,
    explained_desync,
    fix,
    inject,
    lint,
    plan_fix,
    plan_fix_from_flags,
    recording_seconds,
    score,
)
from demo_lint.types import CHECKS, Report, Severity, Verdict

log = logging.getLogger("demo_lint")

EXIT_OK, EXIT_FINDINGS, EXIT_USAGE = 0, 1, 2
MARK = {Verdict.PASS: ".", Verdict.FLAG: "X", Verdict.UNKNOWN: "?", Verdict.SKIP: "-"}


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.WARNING,
        format="%(levelname)s %(name)s: %(message)s",
    )
    try:
        return int(args.func(args))
    except DemoLintError as exc:
        print(f"demo-lint: error: {exc}", file=sys.stderr)
        return EXIT_USAGE


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="demo-lint", description=__doc__)
    p.add_argument("--version", action="version", version=f"demo-lint {__version__}")
    p.add_argument("-v", "--verbose", action="store_true")
    sub = p.add_subparsers(required=True, metavar="command")

    c = sub.add_parser("check", help="lint a dataset (local path or Hub repo id)")
    c.add_argument("dataset")
    c.add_argument("--config", type=Path, help="TOML with [thresholds] and [run] tables")
    c.add_argument(
        "--fail-on",
        choices=["error", "warn"],
        default=None,
        help="exit 1 if any finding at or above this severity (for CI)",
    )
    c.add_argument("--json", type=Path, default=None, help="write report.json here")
    c.add_argument("--html", type=Path, default=None, help="write report.html here")
    c.add_argument(
        "--out", type=Path, default=None, help="directory for report.json + report.html (shorthand)"
    )
    c.add_argument("--workers", type=int, default=None)
    c.add_argument("--backend", choices=["auto", "python", "rust"], default=None)
    c.add_argument("--episodes", type=str, default=None, help="comma-separated subset, e.g. 0,3,7")
    c.add_argument("--no-thumbnails", action="store_true")
    c.add_argument("--quiet", action="store_true", help="summary only, no per-episode table")
    c.set_defaults(func=cmd_check)

    i = sub.add_parser("inject", help="write a copy of a clean dataset with known faults")
    i.add_argument("dataset")
    i.add_argument(
        "--faults", required=True, help="e.g. shift:3,drop:2,dup:2,idle:2s,freeze:0.8s,stale:0.2"
    )
    i.add_argument("--out", type=Path, required=True)
    i.add_argument("--per-fault", type=int, default=None, help="episodes per fault")
    i.add_argument(
        "--fraction",
        type=float,
        default=0.1,
        help="episodes per fault as a fraction of the dataset (default 0.1)",
    )
    i.add_argument("--seed", type=int, default=0)
    i.add_argument("--config", type=Path)
    i.set_defaults(func=cmd_inject)

    f = sub.add_parser("fix", help="write a new dataset without flagged episodes (via LeRobot)")
    f.add_argument("dataset")
    f.add_argument(
        "--drop",
        default="L003,L004,L006",
        help="checks whose flagged episodes are removed (default L003,L004,L006)",
    )
    f.add_argument(
        "--recompute-stats",
        action="store_true",
        help="recompute numeric stats in meta/stats.json of the new dataset",
    )
    f.add_argument("--out", type=Path, required=True)
    f.add_argument(
        "--report",
        type=Path,
        default=None,
        help="reuse this report.json's flags instead of linting again",
    )
    f.add_argument("--dry-run", action="store_true", help="print the plan, write nothing")
    f.add_argument("--config", type=Path)
    f.add_argument("--workers", type=int, default=None)
    f.add_argument("--backend", choices=["auto", "python", "rust"], default=None)
    f.set_defaults(func=cmd_fix)

    s = sub.add_parser("score", help="precision/recall of a report against an inject manifest")
    s.add_argument("report", type=Path, help="report.json of the corrupted dataset")
    s.add_argument("manifest", type=Path, help="demo_lint_faults.json written by inject")
    s.add_argument(
        "--baseline",
        type=Path,
        default=None,
        help="report.json of the clean source (pre-existing flags are excluded)",
    )
    s.set_defaults(func=cmd_score)
    return p


def _settings(args: argparse.Namespace) -> Settings:
    return Settings.load(
        args.config,
        workers=args.workers,
        backend=args.backend,
        thumbnails=False if getattr(args, "no_thumbnails", False) else None,
    )


def cmd_check(args: argparse.Namespace) -> int:
    settings = _settings(args)
    root = resolve_source(args.dataset, cache_dir=settings.hub_cache)
    episodes = [int(x) for x in args.episodes.split(",")] if args.episodes else None
    report = lint(root, settings, source=args.dataset, episodes=episodes)
    print_summary(report, per_episode=not args.quiet)
    json_path, html_path = args.json, args.html
    if args.out is not None:
        args.out.mkdir(parents=True, exist_ok=True)
        json_path = json_path or args.out / "report.json"
        html_path = html_path or args.out / "report.html"
    if json_path:
        write_json_report(report, json_path)
        print(f"wrote {json_path}")
    if html_path:
        from demo_lint.io.html_report import write_html_report

        write_html_report(report, html_path)
        print(f"wrote {html_path}")
    return exit_code(report, args.fail_on)


def cmd_inject(args: argparse.Namespace) -> int:
    settings = Settings.load(args.config)
    root = resolve_source(args.dataset, cache_dir=settings.hub_cache)
    manifest = inject(
        root,
        args.out,
        parse_faults(args.faults),
        per_fault=args.per_fault,
        fraction=args.fraction,
        seed=args.seed,
        thresholds=settings.thresholds,
    )
    for e in manifest["episodes"]:
        print(
            f"  episode {e['episode']:4d}  {e['label']:12s} expect {','.join(e['expected']) or '-'}"
        )
    for f in manifest["dataset"]:
        print(f"  dataset       {f['label']:12s} expect {','.join(f['expected'])}")
    print(f"wrote {args.out} and {args.out / MANIFEST_NAME}")
    return EXIT_OK


def cmd_fix(args: argparse.Namespace) -> int:
    settings = Settings.load(
        args.config, workers=args.workers, backend=args.backend, thumbnails=False
    )
    root = resolve_source(args.dataset, cache_dir=settings.hub_cache)
    checks = [c.strip().upper() for c in args.drop.split(",") if c.strip()]
    if args.report:
        data = read_json_report(args.report)
        findings = [(f["episode"], f["check"], f["details"]) for f in data["findings"]]
        plan = plan_fix_from_flags(
            data["summary"]["episodes_flagged"],
            len(load_meta(root).episodes),
            checks,
            keep=explained_desync(findings),
        )
    else:
        plan = plan_fix(lint(root, settings, source=args.dataset), checks)
    for ep, why in sorted(plan.drop.items()):
        print(f"  drop episode {ep:4d}  ({', '.join(why)})")
    print(
        f"{len(plan.drop)} episode(s) dropped, {plan.keep} kept"
        + (", stats recomputed" if args.recompute_stats else "")
    )
    if args.dry_run:
        return EXIT_OK
    fix(root, args.out, plan, recompute=args.recompute_stats)
    print(f"wrote {args.out}")
    return EXIT_OK


def cmd_score(args: argparse.Namespace) -> int:
    report = read_json_report(args.report)
    manifest = json.loads(args.manifest.read_text())
    baseline = read_json_report(args.baseline) if args.baseline else None
    scores = score(report, manifest, baseline)
    print("check   TP  FP  FN  excl  precision  recall")
    for c, sc in scores.items():
        print(
            f"{c}  {sc.tp:4d} {sc.fp:3d} {sc.fn:3d} {sc.excluded:5d}  {_pct(sc.precision):>9s}"
            f"  {_pct(sc.recall):>6s}"
        )
    return EXIT_OK


def _pct(x: float) -> str:
    return "-" if math.isnan(x) else f"{x:.0%}"


def exit_code(report: Report, fail_on: str | None) -> int:
    if fail_on is None:
        return EXIT_OK
    floor = Severity(fail_on).rank
    return EXIT_FINDINGS if any(f.severity.rank >= floor for f in report.findings) else EXIT_OK


def print_summary(report: Report, *, per_episode: bool = True) -> None:
    d = report.dataset
    rec = recording_seconds(report)
    print(
        f"{d.source}  ({d.codebase_version}, {d.robot_type or '?'}, {d.fps:g} fps, "
        f"{len(report.episodes)} episodes, {rec / 60:.1f} min, cameras: "
        f"{', '.join(c.split('.')[-1] for c in d.cameras) or 'none'})"
    )
    ids = [c for c in CHECKS if CHECKS[c].scope == "episode"]
    if per_episode:
        print()
        print("  ep  frames   dur  " + " ".join(ids) + "  notes")
        for e in report.episodes:
            marks = "  ".join(f"{MARK[e.verdicts.get(c, Verdict.SKIP)]:^3}" for c in ids)
            notes = "; ".join(f"{f.check} {f.message}" for f in e.findings)
            if len(notes) > 110:
                notes = notes[:107] + "..."
            print(f"{e.episode_index:4d} {e.length:6d} {e.duration_s:5.1f}s  {marks}  {notes}")
        print("  (X flag, ? unknown: too little motion to judge, . pass, - not applicable)")
    print()
    for c in ids:
        flagged = report.flagged_episodes(c)
        unknown = [e.episode_index for e in report.episodes if e.verdicts.get(c) == Verdict.UNKNOWN]
        extra = f", {len(unknown)} unknown" if unknown else ""
        shown = ", ".join(map(str, flagged[:12])) + (" ..." if len(flagged) > 12 else "")
        print(
            f"  {c} {CHECKS[c].severity.value:5s} {CHECKS[c].title:40s} "
            f"{len(flagged):3d} flagged{extra}" + (f"  [{shown}]" if flagged else "")
        )
    for f in report.dataset_findings:
        print(f"  {f.check} {f.severity.value:5s} {f.message}")
    if report.dataset_verdicts.get("L013") == Verdict.PASS:
        print(f"  L013 {CHECKS['L013'].severity.value:5s} {CHECKS['L013'].title:40s}  pass")
    counts = report.severity_counts()
    rtf = rec / report.elapsed_s if report.elapsed_s else float("nan")
    print(
        f"\n{counts['error']} error(s), {counts['warn']} warning(s), {counts['info']} info "
        f"in {report.elapsed_s:.1f} s ({rtf:.0f}x real time, {report.backend} backend, "
        f"{report.workers} workers)"
    )


if __name__ == "__main__":
    sys.exit(main())
