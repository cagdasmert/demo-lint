"""Command-line entrypoint: demo-lint check | review | realign | trim | inject | fix | score."""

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
    REALIGN_MANIFEST,
    TRIM_MANIFEST,
    FixPlan,
    apply_decisions,
    fix,
    inject,
    lint,
    offsets_from_report,
    plan_fix,
    plan_fix_from_report,
    plan_idle_trim,
    plan_realign,
    realign,
    recording_seconds,
    require_v3,
    score,
    trim_idle,
)
from demo_lint.types import CHECKS, Report, Severity, Verdict

log = logging.getLogger("demo_lint")

EXIT_OK, EXIT_FINDINGS, EXIT_USAGE = 0, 1, 2
DEFAULT_DROP = "L003,L004,L006,L015,L016,L017"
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
    c.add_argument(
        "--urdf",
        type=Path,
        default=None,
        help="robot URDF for joint limits (L019); overrides --robot",
    )
    c.add_argument(
        "--robot",
        choices=["auto", "none", "so100", "so101"],
        default=None,
        help="built-in joint limits for L019 when no --urdf is given (default: auto, from "
        "info.json robot_type)",
    )
    c.add_argument(
        "--policy",
        default=None,
        help="policies to judge for L020: act, diffusion, smolvla, pi0, pi05 (comma-separated) "
        "or all; blocking issues become errors",
    )
    c.add_argument(
        "--joint-units",
        choices=["auto", "deg", "rad", "range"],
        default=None,
        help="units of state/action joint positions for L019 (default: auto-detect)",
    )
    c.set_defaults(func=cmd_check)

    m = sub.add_parser(
        "import-mcap",
        help="write ROS 2 bags (.mcap, one per episode) as a LeRobot v3.0 dataset",
    )
    m.add_argument("bags", nargs="+", type=Path, help=".mcap files, or folders searched for them")
    m.add_argument("--topics", type=Path, help="TOML with an [mcap] topic map (see docs)")
    m.add_argument("--out", type=Path, help="new dataset folder")
    m.add_argument("--list", action="store_true", help="print each bag's topics and types")
    m.set_defaults(func=cmd_import_mcap)

    r = sub.add_parser(
        "review", help="local page to watch flagged episodes and mark them keep or drop"
    )
    r.add_argument("dataset")
    r.add_argument(
        "--report", type=Path, default=None, help="report.json from `check` (else lint now)"
    )
    r.add_argument(
        "--decisions",
        type=Path,
        default=None,
        help="where keep/drop verdicts are saved (default: decisions.json next to the report)",
    )
    r.add_argument(
        "--drop",
        default=DEFAULT_DROP,
        help="checks `fix` drops by, to show what happens without review",
    )
    r.add_argument("--all", action="store_true", help="queue every episode, not only flagged ones")
    r.add_argument("--port", type=int, default=8766)
    r.add_argument("--no-open", action="store_true", help="do not open a browser")
    r.add_argument("--config", type=Path)
    r.add_argument("--workers", type=int, default=None)
    r.add_argument("--backend", choices=["auto", "python", "rust"], default=None)
    r.set_defaults(func=cmd_review)

    a = sub.add_parser(
        "realign",
        help="write a copy with each camera's systematic offset shifted out (no re-encoding)",
    )
    a.add_argument("dataset")
    a.add_argument("--out", type=Path, required=True)
    a.add_argument(
        "--report", type=Path, default=None, help="take offsets from this report.json (else lint)"
    )
    a.add_argument(
        "--offset",
        action="append",
        default=[],
        metavar="CAMERA=FRAMES",
        help="lag to remove, e.g. wrist=2 (repeatable; overrides the report; + = video late)",
    )
    a.add_argument("--dry-run", action="store_true", help="print the plan, write nothing")
    a.add_argument("--config", type=Path)
    a.add_argument("--workers", type=int, default=None)
    a.add_argument("--backend", choices=["auto", "python", "rust"], default=None)
    a.set_defaults(func=cmd_realign)

    t = sub.add_parser(
        "trim", help="write a copy with idle heads/tails (L005) cut down, sync unchanged"
    )
    t.add_argument("dataset")
    t.add_argument("--out", type=Path, required=True)
    t.add_argument(
        "--report", type=Path, default=None, help="report.json of this dataset (else lint)"
    )
    t.add_argument(
        "--keep-s",
        type=float,
        default=0.5,
        help="seconds of stillness left at each trimmed edge (default 0.5)",
    )
    t.add_argument("--dry-run", action="store_true", help="print the plan, write nothing")
    t.add_argument("--config", type=Path)
    t.add_argument("--workers", type=int, default=None)
    t.add_argument("--backend", choices=["auto", "python", "rust"], default=None)
    t.set_defaults(func=cmd_trim)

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
        default=DEFAULT_DROP,
        help=f"checks whose flagged episodes are removed (default {DEFAULT_DROP})",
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
    f.add_argument(
        "--decisions",
        type=Path,
        default=None,
        help="decisions.json from `review`: keep/drop verdicts override the automatic plan",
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
        urdf=getattr(args, "urdf", None),
        joint_units=getattr(args, "joint_units", None),
        robot=getattr(args, "robot", None),
        policies=getattr(args, "policy", None),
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


def cmd_import_mcap(args: argparse.Namespace) -> int:
    from demo_lint.config import McapTopics
    from demo_lint.io.mcap_reader import topic_types
    from demo_lint.pipeline import import_mcap

    bags: list[Path] = []
    for b in args.bags:
        bags += sorted(b.rglob("*.mcap")) if b.is_dir() else [b]
    if not bags:
        raise DemoLintError("no .mcap files found")
    if args.list or args.topics is None:
        for b in bags[:3] if not args.list else bags:
            print(b)
            for topic, kind in sorted(topic_types(b).items()):
                print(f"  {topic:48s} {kind}")
        if args.topics is None and not args.list:
            print("\npass --topics topics.toml with an [mcap] table (docs/checks.md, MCAP input)")
            return EXIT_USAGE
        return EXIT_OK
    if args.out is None:
        raise DemoLintError("--out is required")
    manifest = import_mcap(bags, args.out, McapTopics.load(args.topics))
    for e in manifest["episodes"]:
        late = [
            f"{k.split('.')[-1]} {v['rows_before_first']} rows before its first message"
            for k, v in e.items()
            if isinstance(v, dict) and v["rows_before_first"]
        ]
        print(
            f"  ep {e['episode']:3d}  {e['rows']:5d} rows  {e['duration_s']:6.1f} s  "
            f"{e['state_rate_hz']:g} Hz  {e['time']} time"
            + (f"  ({'; '.join(late)})" if late else "")
        )
    print(f"wrote {args.out} at {manifest['fps']:g} fps; check it: demo-lint check {args.out}")
    return EXIT_OK


def cmd_inject(args: argparse.Namespace) -> int:
    settings = Settings.load(args.config)
    root = resolve_source(args.dataset, cache_dir=settings.hub_cache)
    require_v3(load_meta(root), "inject")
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
    checks = _drop_checks(args.drop)
    source_meta = load_meta(root)
    require_v3(source_meta, "fix")
    total = len(source_meta.episodes)
    if args.report:
        plan = plan_fix_from_report(read_json_report(args.report), total, checks)
    else:
        plan = plan_fix(lint(root, settings, source=args.dataset), checks)
    if args.decisions:
        plan = _with_decisions(plan, args.decisions, total)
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


def _drop_checks(spec: str) -> list[str]:
    return [c.strip().upper() for c in spec.split(",") if c.strip()]


def _with_decisions(plan: FixPlan, path: Path, total: int) -> FixPlan:
    from demo_lint.io.decisions import read_decisions

    choices = read_decisions(path).choices()
    after = apply_decisions(plan, choices, total)
    rescued = sorted(set(plan.drop) - set(after.drop))
    added = sorted(set(after.drop) - set(plan.drop))
    print(
        f"{len(choices)} reviewer decision(s) from {path}: {len(rescued)} kept that the checks"
        f" would drop, {len(added)} dropped that the checks would keep"
    )
    return after


def cmd_review(args: argparse.Namespace) -> int:
    import webbrowser

    from demo_lint.io.decisions import load_or_new
    from demo_lint.io.json_report import report_to_dict
    from demo_lint.io.review_server import ReviewApp, build_queue, serve

    settings = Settings.load(
        args.config, workers=args.workers, backend=args.backend, thumbnails=False
    )
    root = resolve_source(args.dataset, cache_dir=settings.hub_cache)
    meta = load_meta(root)
    if args.report:
        data = read_json_report(args.report)
    else:
        print("no --report given: linting first")
        data = report_to_dict(lint(root, settings, source=args.dataset))
    plan = plan_fix_from_report(data, len(meta.episodes), _drop_checks(args.drop))
    path = args.decisions or (args.report.parent if args.report else Path.cwd()) / "decisions.json"
    decisions = load_or_new(path, dataset=str(args.dataset), report=str(args.report or ""))
    if decisions.dataset and decisions.dataset != str(args.dataset):
        log.warning("%s was written for %s, not %s", path, decisions.dataset, args.dataset)
    queue = build_queue(data, meta, plan.drop, include_all=args.all)
    app = ReviewApp(meta, data, queue, decisions, path)
    httpd = serve(app, port=args.port)
    url = f"http://127.0.0.1:{httpd.server_address[1]}/"
    print(
        f"reviewing {len(queue)} episode(s) of {args.dataset}; decisions are saved to {path}\n"
        f"open {url}  (Ctrl-C to stop; then: demo-lint fix {args.dataset} --decisions {path}"
        f"{' --report ' + str(args.report) if args.report else ''} --out <dir>)"
    )
    if not args.no_open:
        webbrowser.open(url)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print()
    finally:
        httpd.server_close()
    print(f"{len(decisions.episodes)} decision(s) in {path}")
    return EXIT_OK


def _parse_offsets(specs: list[str], cameras: tuple[str, ...]) -> dict[str, float]:
    out: dict[str, float] = {}
    for spec in specs:
        name, sep, value = spec.partition("=")
        matches = [c for c in cameras if name in (c, c.split(".")[-1])]
        if not sep or len(matches) != 1:
            raise DemoLintError(
                f"--offset {spec!r}: want CAMERA=FRAMES with CAMERA one of "
                + ", ".join(c.split(".")[-1] for c in cameras)
            )
        try:
            out[matches[0]] = float(value)
        except ValueError:
            raise DemoLintError(f"--offset {spec!r}: {value!r} is not a number") from None
    return out


def cmd_realign(args: argparse.Namespace) -> int:
    from demo_lint.io.json_report import report_to_dict

    settings = Settings.load(
        args.config, workers=args.workers, backend=args.backend, thumbnails=False
    )
    root = resolve_source(args.dataset, cache_dir=settings.hub_cache)
    meta = load_meta(root)
    require_v3(meta, "realign")
    offsets: dict[str, float] = {}
    if args.report or not args.offset:
        if args.report:
            data = read_json_report(args.report)
        else:
            print("no --report or --offset given: linting to measure the offsets")
            data = report_to_dict(lint(root, settings, source=args.dataset))
        offsets = offsets_from_report(data)
    offsets.update(_parse_offsets(args.offset, meta.video_keys))
    if not offsets:
        print("no camera has a systematic offset; nothing to realign")
        return EXIT_OK
    shifts, plans = plan_realign(meta, offsets)
    fps = meta.fps
    for cam, lag in sorted(offsets.items()):
        k = shifts.get(cam, 0)
        print(
            f"  {cam}: measured {lag:+.2f} frames -> shift {k:+d} frames ({1e3 * k / fps:+.0f} ms),"
            f" residual {lag - k:+.2f}"
        )
    if not shifts:
        print("every offset rounds to 0 frames; nothing to realign")
        return EXIT_OK
    trimmed = sum(p.head + p.tail for p in plans.values() if p.changed)
    skipped = [p for p in plans.values() if p.skipped]
    heads = {p.head for p in plans.values() if p.changed}
    tails = {p.tail for p in plans.values() if p.changed}
    print(
        f"{sum(p.changed for p in plans.values())} episode(s) realigned, "
        f"{trimmed} edge frame(s) trimmed in all (head {_span(heads)}, tail {_span(tails)}"
        " per episode); video files are copied unchanged"
    )
    for p in skipped:
        print(f"  episode {p.episode_index:4d} left as is: {p.skipped}")
    if args.dry_run:
        return EXIT_OK
    realign(root, args.out, offsets)
    print(
        f"wrote {args.out} and {args.out / REALIGN_MANIFEST}\n"
        f"check it: demo-lint check {args.out} --out <dir>"
    )
    return EXIT_OK


def cmd_trim(args: argparse.Namespace) -> int:
    from demo_lint.io.json_report import report_to_dict

    settings = Settings.load(
        args.config, workers=args.workers, backend=args.backend, thumbnails=False
    )
    root = resolve_source(args.dataset, cache_dir=settings.hub_cache)
    meta = load_meta(root)
    require_v3(meta, "trim")
    if args.report:
        data = read_json_report(args.report)
    else:
        print("no --report given: linting to find idle heads and tails")
        data = report_to_dict(lint(root, settings, source=args.dataset))
    plans = plan_idle_trim(meta, data, keep_s=args.keep_s)
    fps = meta.fps
    done = [p for p in plans.values() if p.changed]
    for p in sorted(done, key=lambda p: p.episode_index):
        print(
            f"  episode {p.episode_index:4d}  cut head {p.head / fps:4.1f} s,"
            f" tail {p.tail / fps:4.1f} s"
        )
    for p in sorted(plans.values(), key=lambda p: p.episode_index):
        if p.skipped:
            print(f"  episode {p.episode_index:4d}  left as is: {p.skipped} (drop it with fix)")
    cut = sum(p.head + p.tail for p in done)
    print(
        f"{len(done)} episode(s) trimmed, {cut} frame(s) ({cut / fps:.1f} s) cut, keeping "
        f"{args.keep_s:g} s of stillness at each trimmed edge; video files are copied unchanged"
    )
    if not done or args.dry_run:
        return EXIT_OK
    trim_idle(root, args.out, data, keep_s=args.keep_s)
    print(
        f"wrote {args.out} and {args.out / TRIM_MANIFEST}\n"
        f"check it: demo-lint check {args.out} --out <dir>"
    )
    return EXIT_OK


def _span(values: set[int]) -> str:
    if not values:
        return "0"
    lo, hi = min(values), max(values)
    return str(lo) if lo == hi else f"{lo}-{hi}"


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
    for c in ("L013", "L020"):
        if report.dataset_verdicts.get(c) == Verdict.PASS:
            print(f"  {c} {CHECKS[c].severity.value:5s} {CHECKS[c].title:40s}  pass")
    counts = report.severity_counts()
    rtf = rec / report.elapsed_s if report.elapsed_s else float("nan")
    print(
        f"\n{counts['error']} error(s), {counts['warn']} warning(s), {counts['info']} info "
        f"in {report.elapsed_s:.1f} s ({rtf:.0f}x real time, {report.backend} backend, "
        f"{report.workers} workers)"
    )


if __name__ == "__main__":
    sys.exit(main())
