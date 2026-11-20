"""AT-3: lint throughput as a multiple of real time, with the machine recorded.

NFR-1 is stated for 3 cameras at 30 fps, 640x480. Decoding dominates, so the result is also
reported as decoded frames/s and the equivalent real-time factor for 3 such cameras.

    uv run python bench/throughput.py data/hub/lerobot__svla_so101_pickplace --repeat 3
"""

from __future__ import annotations

import argparse
import os
import platform
import subprocess
import time
from pathlib import Path

import av

from demo_lint.config import Settings
from demo_lint.io.dataset import load_meta
from demo_lint.pipeline import lint


def machine() -> str:
    cpu = platform.processor()
    try:
        cpu = subprocess.run(
            ["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True, check=True
        ).stdout.strip()
        mem = (
            int(
                subprocess.run(
                    ["sysctl", "-n", "hw.memsize"], capture_output=True, text=True, check=True
                ).stdout
            )
            / 2**30
        )
        cpu += f", {os.cpu_count()} cores, {mem:.0f} GB"
    except (OSError, subprocess.CalledProcessError, ValueError):
        pass
    return (
        f"{cpu}; {platform.system()} {platform.release()}; Python {platform.python_version()}; "
        f"PyAV {av.__version__} (ffmpeg {av.ffmpeg_version_info})"
        if hasattr(av, "ffmpeg_version_info")
        else f"{cpu}; PyAV {av.__version__}"
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("datasets", nargs="+", type=Path)
    ap.add_argument("--repeat", type=int, default=3)
    args = ap.parse_args()
    rows = [
        "| dataset | cameras | backend | recording | lint (best) | real time | frames/s "
        "| equiv. 3 cam @30 fps |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for ds in args.datasets:
        meta = load_meta(ds)
        info = meta.features[meta.video_keys[0]].shape if meta.video_keys else ()
        for backend in ("python", "rust"):
            best = float("inf")
            rec = 0.0
            for _ in range(args.repeat):
                t0 = time.perf_counter()
                r = lint(ds, Settings.load(backend=backend))  # thumbnails on: the real workload
                best = min(best, time.perf_counter() - t0)
                rec = sum(e.duration_s for e in r.episodes)
            frames = sum(sum(e.video_frames.values()) for e in r.episodes)
            fps = frames / best
            rows.append(
                f"| {ds.name} | {len(meta.video_keys)} x {info[1]}x{info[0]} | {r.backend} "
                f"| {rec / 60:.1f} min | {best:.2f} s | {rec / best:.0f}x | {fps:,.0f} "
                f"| {fps / (3 * 30):.0f}x |"
            )
            print(rows[-1], flush=True)
    stamp = time.strftime("%Y-%m-%d")
    text = (
        f"# AT-3 throughput ({stamp})\n\nMachine: {machine()}\n\nNFR-1 target: >= 20x real "
        "time for 3 cameras at 30 fps, 640x480.\n\n" + "\n".join(rows) + "\n"
    )
    Path("bench/results").mkdir(parents=True, exist_ok=True)
    (Path("bench/results") / f"at3_{stamp}.md").write_text(text)
    print("\n" + text)


if __name__ == "__main__":
    main()
