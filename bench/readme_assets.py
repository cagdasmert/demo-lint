"""Generate the README images in assets/ from real runs.

    uv run python bench/readme_assets.py data/hub/lerobot__svla_so101_pickplace \
        data/hub/StrandsAgents__so101_arm2_fill_wrist

- assets/check.svg: the terminal output of `demo-lint check` on the first dataset (episode table,
  cut to the first rows, plus the summary), drawn as SVG text.
- assets/l004_lag.svg: the L004 method on one flagged episode of the second dataset: a few
  frames, state vs. video motion energy over the most active seconds, and the NCC-vs-lag curve
  with the estimated lag. The default episode's lag is confirmed by an independent method
  (bench/l004_crosscheck.py: +1.7 frames).

Both datasets are Apache-2.0 (their Hugging Face dataset cards).
"""

from __future__ import annotations

import argparse
import base64
import contextlib
import dataclasses
import io
import re
from fractions import Fraction
from html import escape
from pathlib import Path

import av
import numpy as np

from demo_lint.cli import main as cli_main
from demo_lint.core import desync
from demo_lint.io.dataset import iter_episode_data, load_meta
from demo_lint.io.video import decode_gray_segment
from demo_lint.pipeline import motion_scales
from demo_lint.types import Thresholds

ASSETS = Path(__file__).resolve().parents[1] / "assets"

# terminal palette (GitHub dark-ish)
BG, FG, DIM = "#0d1117", "#c9d1d9", "#6e7681"
RED, AMBER, GREEN, BLUE, CYAN = "#ff7b72", "#d29922", "#3fb950", "#58a6ff", "#79c0ff"


# --------------------------------------------------------------------------------------------
# terminal SVG
# --------------------------------------------------------------------------------------------


def run_check(root: Path) -> list[str]:
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        cli_main(["check", str(root), "--no-thumbnails"])
    return buf.getvalue().rstrip("\n").splitlines()


def pick_lines(lines: list[str], rows: int) -> list[str]:
    """Title, table header, the first `rows` episode rows, an ellipsis, the summary block."""
    head_end = next(i for i, ln in enumerate(lines) if ln.strip().startswith("ep "))
    table = [i for i, ln in enumerate(lines) if re.match(r"^\s+\d+\s+\d+\s", ln)]
    summary = next(i for i, ln in enumerate(lines) if ln.strip().startswith("(X flag"))
    out = lines[: head_end + 1] + [lines[i] for i in table[:rows]]
    out += ["  ⋮"] + lines[summary:]
    return out


def colour_line(line: str) -> str:
    """XML-escaped line with tspans: verdict marks, severities, check ids, numbers in notes."""
    if re.match(r"^\s+\d+\s+\d+\s+[\d.]+s", line):  # episode row
        m = re.match(r"^(\s+\d+\s+\d+\s+[\d.]+s)((?:\s+[.X?-])+)(\s*)(.*)$", line)
        if m:
            marks = re.sub(
                r"[.X?-]",
                lambda c: {
                    "X": f'<tspan fill="{RED}" font-weight="bold">X</tspan>',
                    "?": f'<tspan fill="{AMBER}">?</tspan>',
                    ".": f'<tspan fill="{GREEN}">.</tspan>',
                    "-": f'<tspan fill="{DIM}">-</tspan>',
                }[c.group(0)],
                m.group(2),
            )
            note = escape(m.group(4))
            note = re.sub(r"(L0\d\d)", rf'<tspan fill="{CYAN}">\1</tspan>', note)
            return f'{escape(m.group(1))}{marks}{m.group(3)}<tspan fill="{DIM}">{note}</tspan>'
    s = escape(line)
    s = re.sub(r"^(\s+L0\d\d)", rf'<tspan fill="{CYAN}">\1</tspan>', s)
    s = re.sub(r"\b(error)\b(?= )", rf'<tspan fill="{RED}">\1</tspan>', s, count=1)
    s = re.sub(r"\b(warn)\b(?= )", rf'<tspan fill="{AMBER}">\1</tspan>', s, count=1)
    s = re.sub(r"\b(info)\b(?= )", rf'<tspan fill="{BLUE}">\1</tspan>', s, count=1)
    s = re.sub(r"(\d+ flagged)", rf'<tspan fill="{RED}">\1</tspan>', s)
    s = re.sub(r"(\b0 flagged)", rf'<tspan fill="{GREEN}">\1</tspan>', s)
    return re.sub(r"\b(pass)$", rf'<tspan fill="{GREEN}">\1</tspan>', s)


def terminal_svg(lines: list[str], command: str, *, width_chars: int = 110) -> str:
    cw, lh, pad, top = 7.2, 17.0, 16.0, 44.0
    lines = [ln if len(ln) <= width_chars else ln[: width_chars - 1] + "…" for ln in lines]
    w = pad * 2 + cw * width_chars
    h = top + lh * (len(lines) + 1) + pad
    body = [
        f'<text x="{pad}" y="{top + lh * 0.2:.1f}"><tspan fill="{GREEN}">$</tspan> '
        f'<tspan fill="{FG}">{escape(command)}</tspan></text>'
    ]
    for i, ln in enumerate(lines):
        y = top + lh * (i + 1.4)
        body.append(f'<text x="{pad}" y="{y:.1f}" xml:space="preserve">{colour_line(ln)}</text>')
    dots = "".join(
        f'<circle cx="{pad + 6 + 18 * k}" cy="16" r="6" fill="{c}"/>'
        for k, c in enumerate(("#ff5f56", "#ffbd2e", "#27c93f"))
    )
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w:.0f} {h:.0f}" '
        f'width="{w:.0f}" height="{h:.0f}" role="img" aria-label="demo-lint check output">'
        f'<rect width="100%" height="100%" rx="8" fill="{BG}"/>{dots}'
        f'<g font-family="ui-monospace,SFMono-Regular,Menlo,Consolas,monospace" font-size="12" '
        f'fill="{FG}">{"".join(body)}</g></svg>\n'
    )


# --------------------------------------------------------------------------------------------
# L004 figure
# --------------------------------------------------------------------------------------------


def decode_rgb(seg, fps: float, w: int, h: int) -> list[np.ndarray]:
    half = 0.5 / fps
    out: list[np.ndarray] = []
    with av.open(str(seg.path)) as c:
        s = c.streams.video[0]
        tb = float(s.time_base)
        if seg.from_s > 0:
            c.seek(int(max(seg.from_s - 1.0, 0) / tb), stream=s, backward=True)
        for f in c.decode(s):
            if f.pts is None:
                continue
            t = f.pts * tb
            if t < seg.from_s - half:
                continue
            if t >= seg.to_s - half:
                break
            out.append(f.reformat(width=w, height=h, format="rgb24").to_ndarray())
    return out


def jpeg_b64(rgb: np.ndarray) -> str:
    enc = av.CodecContext.create("mjpeg", "w")
    enc.width, enc.height, enc.pix_fmt = rgb.shape[1], rgb.shape[0], "yuvj420p"
    enc.time_base = Fraction(1, 30)
    enc.options = {"q": "3"}
    frame = av.VideoFrame.from_ndarray(np.ascontiguousarray(rgb), format="rgb24").reformat(
        format="yuvj420p"
    )
    data = b"".join(bytes(p) for p in enc.encode(frame) + enc.encode(None))
    return base64.b64encode(data).decode()


def lag_svg(root: Path, episode: int, camera: str, window_s: float, source: str) -> str:
    """Three panels: wrist frames across a window, state vs. video motion energy in that window,
    and the NCC-vs-lag curve of the whole episode with the estimated lag (the L004 method)."""
    meta = load_meta(root)
    em = next(e for e in meta.episodes if e.episode_index == episode)
    d = next(iter_episode_data(meta, [em]))
    seg = em.videos[camera]
    gray = decode_gray_segment(seg, meta.fps).frames
    n = min(gray.shape[0], d.state.shape[0])
    th = Thresholds()  # same joint scale as `demo-lint check`
    scale = motion_scales(meta, tail=th.scale_tail, stretch=th.scale_stretch)[meta.state_key]
    es = desync.robust_normalize(desync.state_motion_energy(d.state[:n], scale))
    ev = desync.robust_normalize(desync.video_motion_energy(gray[:n]))
    max_lag = round(0.5 * meta.fps)
    est = desync.estimate_lag(es, ev, max_lag=max_lag)
    curve = est.curve
    boot = desync.resample_lags(es, ev, max_lag=max_lag)
    est = dataclasses.replace(est, resampled=boot)
    support = desync.lag_support(est, reference=0.0, max_lag_frames=th.desync_max_lag_frames)

    # window: the most active stretch of the state (largest summed energy)
    wn = int(window_s * meta.fps)
    act = np.convolve(np.clip(es, 0, None), np.ones(wn), mode="valid")
    lo = int(np.argmax(act))
    hi = lo + wn

    W, font = 880, 'font-family="-apple-system,Segoe UI,Helvetica,Arial,sans-serif"'
    pad, strip_n = 20, 6
    fw = (W - 2 * pad - (strip_n - 1) * 6) / strip_n
    fh = fw * 0.75
    rgb = decode_rgb(seg, meta.fps, 192, 144)
    y_strip = 52
    y_a, ha = y_strip + fh + 40, 170
    y_b, hb = y_a + ha + 56, 150
    H = y_b + hb + 50
    p = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H:.0f}" width="{W}" '
        f'height="{H:.0f}" role="img" aria-label="L004: the camera lags the robot state">',
        '<rect width="100%" height="100%" rx="8" fill="#ffffff"/>',
        f'<text x="{pad}" y="28" {font} font-size="16" font-weight="600" fill="#1f2328">'
        f"L004: this camera shows each motion {est.lag_frames:+.1f} frames "
        f"({est.lag_frames / meta.fps * 1000:+.0f} ms) after the robot reports it</text>",
    ]
    for k, fi in enumerate(np.linspace(lo, hi - 1, strip_n).round().astype(int)):
        x = pad + k * (fw + 6)
        p.append(
            f'<image x="{x:.1f}" y="{y_strip}" width="{fw:.1f}" height="{fh:.1f}" '
            f'href="data:image/jpeg;base64,{jpeg_b64(rgb[fi])}"/>'
        )
        p.append(
            f'<rect x="{x:.1f}" y="{y_strip + fh - 20:.1f}" width="58" height="20" '
            'fill="#000000" fill-opacity="0.6"/>'
        )
        p.append(
            f'<text x="{x + 6:.1f}" y="{y_strip + fh - 7:.1f}" {font} font-size="11" '
            f'fill="#ffffff">t = {fi / meta.fps:.1f} s'
            "</text>"
        )

    def poly(
        vals: np.ndarray,
        x0: float,
        w: float,
        y0: float,
        h: float,
        lo_v: float,
        hi_v: float,
        colour: str,
        width: float = 2.0,
    ) -> str:
        xs = x0 + np.arange(vals.size) / max(vals.size - 1, 1) * w
        ys = y0 + h - (np.clip(vals, lo_v, hi_v) - lo_v) / (hi_v - lo_v) * h
        pts = " ".join(f"{a:.1f},{b:.1f}" for a, b in zip(xs, ys, strict=True))
        return (
            f'<polyline points="{pts}" fill="none" stroke="{colour}" '
            f'stroke-width="{width}" stroke-linejoin="round"/>'
        )

    # panel A: energies in the window
    ax0, aw = pad + 40, W - 2 * pad - 40
    k3 = np.ones(3) / 3  # display only: a 3-frame mean hides repeated-frame zeros
    a_s = np.convolve(es, k3, mode="same")[lo:hi]
    a_v = np.convolve(ev, k3, mode="same")[lo:hi]
    lo_v = float(min(a_s.min(), a_v.min()))
    hi_v = float(max(a_s.max(), a_v.max()))
    p.append(
        f'<text x="{pad}" y="{y_a - 14}" {font} font-size="13" fill="#1f2328">'
        f'<tspan font-weight="600">Motion over time.</tspan> '
        f'<tspan fill="#0969da">robot state</tspan> and '
        f'<tspan fill="#bc4c00">camera image</tspan> (3-frame mean): the camera curve '
        "trails the state curve</text>"
    )
    p.append(f'<rect x="{ax0}" y="{y_a}" width="{aw}" height="{ha}" fill="#f6f8fa"/>')
    for f in range(0, wn, int(meta.fps // 2)):  # the last sample is wn - 1
        x = ax0 + f / max(wn - 1, 1) * aw
        p.append(
            f'<line x1="{x:.1f}" y1="{y_a}" x2="{x:.1f}" y2="{y_a + ha}" '
            'stroke="#d0d7de" stroke-width="1"/>'
        )
        p.append(
            f'<text x="{x:.1f}" y="{y_a + ha + 15}" {font} font-size="11" fill="#57606a" '
            f'text-anchor="middle">{(lo + f) / meta.fps:.1f} s</text>'
        )
    p.append(poly(a_s, ax0, aw, y_a + 6, ha - 12, lo_v, hi_v, "#0969da"))
    p.append(poly(a_v, ax0, aw, y_a + 6, ha - 12, lo_v, hi_v, "#bc4c00"))

    # panel B: NCC vs lag
    bx0, bw = pad + 40, W - 2 * pad - 40
    p.append(
        f'<text x="{pad}" y="{y_b - 14}" {font} font-size="13" fill="#1f2328">'
        '<tspan font-weight="600">How well they match when the camera is shifted.</tspan> '
        f"Correlation peaks at {est.lag_frames:+.2f} frames (peak {est.peak:.2f}); "
        f"{support:.0%} of resamples are past 1 frame</text>"
    )
    p.append(f'<rect x="{bx0}" y="{y_b}" width="{bw}" height="{hb}" fill="#f6f8fa"/>')
    c_lo, c_hi = float(min(curve.min(), 0.0)), float(max(curve.max(), 0.1))
    for k in range(-max_lag, max_lag + 1, 5):
        x = bx0 + (k + max_lag) / (2 * max_lag) * bw
        p.append(
            f'<line x1="{x:.1f}" y1="{y_b}" x2="{x:.1f}" y2="{y_b + hb}" '
            'stroke="#d0d7de" stroke-width="1"/>'
        )
        p.append(
            f'<text x="{x:.1f}" y="{y_b + hb + 15}" {font} font-size="11" fill="#57606a" '
            f'text-anchor="middle">{k:+d}</text>'
        )
    p.append(
        f'<text x="{bx0 + bw:.1f}" y="{y_b + hb + 32}" {font} font-size="11" '
        'fill="#57606a" text-anchor="end">camera shift (frames)</text>'
    )
    band = [bx0 + (v + max_lag) / (2 * max_lag) * bw for v in (-1, 1)]
    p.append(
        f'<rect x="{band[0]:.1f}" y="{y_b}" width="{band[1] - band[0]:.1f}" '
        f'height="{hb}" fill="#2da44e" fill-opacity="0.12"/>'
    )
    p.append(
        f'<text x="{(band[0] + band[1]) / 2:.1f}" y="{y_b + hb - 8}" {font} font-size="11" '
        'fill="#1a7f37" text-anchor="middle">in sync</text>'
    )
    p.append(poly(curve, bx0, bw, y_b + 6, hb - 12, c_lo, c_hi, "#6e7781", 2.2))
    xl = bx0 + (est.lag_frames + max_lag) / (2 * max_lag) * bw
    p.append(
        f'<line x1="{xl:.1f}" y1="{y_b}" x2="{xl:.1f}" y2="{y_b + hb}" stroke="#cf222e" '
        'stroke-width="2" stroke-dasharray="5 4"/>'
    )
    p.append(
        f'<text x="{xl + 6:.1f}" y="{y_b + hb - 8}" {font} font-size="12" fill="#cf222e">'
        f"{est.lag_frames:+.1f} frames</text>"
    )
    p.append(
        f'<text x="{pad}" y="{H - 14:.0f}" {font} font-size="11" fill="#8c959f">'
        f"{escape(source)} (Apache-2.0), episode {episode}, "
        f"{escape(camera)}, {meta.fps:g} fps. Energies robust-normalized as in "
        "core/desync.py.</text>"
    )
    p.append("</svg>\n")
    return "".join(p)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("check_dataset", type=Path)
    ap.add_argument("lag_dataset", type=Path)
    ap.add_argument("--rows", type=int, default=12)
    ap.add_argument("--episode", type=int, default=14)
    ap.add_argument("--camera", default="observation.images.wrist")
    ap.add_argument("--lag-source", default="StrandsAgents/so101_arm2_fill_wrist")
    ap.add_argument("--window", type=float, default=3.0, help="seconds shown in the energy plot")
    args = ap.parse_args()
    ASSETS.mkdir(exist_ok=True)

    lines = pick_lines(run_check(args.check_dataset), args.rows)
    lines[0] = re.sub(r"^\S+", "lerobot/svla_so101_pickplace", lines[0])
    svg = terminal_svg(lines, "demo-lint check lerobot/svla_so101_pickplace")
    (ASSETS / "check.svg").write_text(svg)
    print("wrote", ASSETS / "check.svg", f"{len(svg) / 1e3:.0f} kB")

    svg = lag_svg(args.lag_dataset, args.episode, args.camera, args.window, args.lag_source)
    (ASSETS / "l004_lag.svg").write_text(svg)
    print("wrote", ASSETS / "l004_lag.svg", f"{len(svg) / 1e3:.0f} kB")


if __name__ == "__main__":
    main()
