"""report.html: one self-contained page (no network) with per-episode rows, thumbnails,
state-vs-video motion sparklines, and the L004 cross-correlation plot.

Depends on: numpy. `render_html` builds the string; `write_html_report` writes it.
"""

from __future__ import annotations

import base64
import html
import json
from pathlib import Path
from typing import Any

import numpy as np

from demo_lint import __version__
from demo_lint.types import CHECKS, EpisodeResult, FloatArray, Report, Verdict

SPARK_POINTS = 160
EPISODE_CHECKS = [c for c in CHECKS if CHECKS[c].scope == "episode"]
VERDICT_ICON = {"flag": "✕", "pass": "✓", "unknown": "?", "skip": "–"}


def _pool(x: FloatArray | None, n: int = SPARK_POINTS) -> list[float]:
    """Max-pool to <= n points, scaled to 0..1 by the 99th percentile."""
    if x is None or x.size == 0:
        return []
    if x.size > n:
        edges = np.linspace(0, x.size, n + 1).astype(int)
        x = np.array([x[a:b].max() for a, b in zip(edges[:-1], edges[1:], strict=True) if b > a])
    top = float(np.percentile(x, 99)) or float(x.max()) or 1.0
    return [round(float(v), 3) for v in np.clip(x / top, 0, 1)]


def _esc(s: object) -> str:
    return html.escape(str(s), quote=True)


def _episode_payload(e: EpisodeResult) -> dict[str, Any]:
    cams = sorted(e.lags) or sorted(e.video_energy)
    return {
        "s": _pool(e.state_energy),
        "v": {c: _pool(e.video_energy.get(c)) for c in cams},
        "dur": round(e.duration_s, 3),
        "lags": {
            c: {
                "lag": round(est.lag_frames, 3),
                "peak": round(est.peak, 3),
                "conf": est.confident,
                "x": [int(v) for v in est.lags],
                "y": [round(float(v), 3) for v in est.curve],
            }
            for c, est in e.lags.items()
        },
    }


def _chip(check: str, verdict: Verdict) -> str:
    sev = CHECKS[check].severity.value
    cls = {"flag": f"flag-{sev}", "pass": "pass", "unknown": "unknown", "skip": "skip"}[
        verdict.value
    ]
    title = f"{check} {CHECKS[check].title}: {verdict.value}"
    return (
        f'<span class="chip {cls}" title="{_esc(title)}">'
        f'<span aria-hidden="true">{VERDICT_ICON[verdict.value]}</span>{check[1:]}</span>'
    )


def _row(e: EpisodeResult, cameras: tuple[str, ...]) -> str:
    flagged = [c for c, v in e.verdicts.items() if v == Verdict.FLAG]
    chips = "".join(_chip(c, e.verdicts.get(c, Verdict.SKIP)) for c in EPISODE_CHECKS)
    thumbs = "".join(
        f'<img src="data:image/jpeg;base64,{base64.b64encode(e.thumbnails[c]).decode()}" '
        f'alt="{_esc(c)} mid-episode frame" title="{_esc(c)}" width="80" height="60">'
        for c in cameras
        if c in e.thumbnails
    )
    lag_txt = " ".join(
        f'<span class="lag {"" if est.confident else "muted"}" title="{_esc(c)}">'
        f"{_esc(c.split('.')[-1])} {est.lag_frames:+.1f}</span>"
        for c, est in sorted(e.lags.items())
    )
    notes = "".join(f"<li><b>{f.check}</b> {_esc(f.message)}</li>" for f in e.findings)
    return (
        f'<tr class="ep" data-ep="{e.episode_index}" data-flags="{" ".join(flagged)}">'
        f'<td class="num">{e.episode_index}</td>'
        f'<td class="num">{e.length}<div class="sub">{e.duration_s:.1f} s</div></td>'
        f'<td class="chips">{chips}</td>'
        f'<td class="thumbs">{thumbs}</td>'
        f'<td><svg class="spark" data-ep="{e.episode_index}" viewBox="0 0 240 40" '
        f'preserveAspectRatio="none" role="img" aria-label="state and video motion"></svg></td>'
        f'<td class="lags">{lag_txt}</td>'
        f'<td class="notes"><ul>{notes}</ul></td></tr>'
        f'<tr class="detail" data-for="{e.episode_index}" hidden><td colspan="7">'
        f'<div class="detail-grid"><div><h4>Motion energy, normalized</h4>'
        f'<svg class="spark big" data-ep="{e.episode_index}" viewBox="0 0 600 120" '
        f'preserveAspectRatio="none"></svg></div><div><h4>L004 cross-correlation '
        f'(lag in frames, + = video lags state)</h4><svg class="xcorr" data-ep="{e.episode_index}" '
        f'viewBox="0 0 420 160"></svg></div></div></td></tr>'
    )


def render_html(report: Report) -> str:
    d = report.dataset
    rec_s = sum(e.duration_s for e in report.episodes)
    counts = report.severity_counts()
    cams = d.cameras
    payload = {
        "fps": d.fps,
        "cams": list(cams),
        "maxLag": report.thresholds.desync_max_lag_frames,
        "eps": {str(e.episode_index): _episode_payload(e) for e in report.episodes},
    }
    cards = []
    for c in EPISODE_CHECKS:
        n = len(report.flagged_episodes(c))
        unk = sum(1 for e in report.episodes if e.verdicts.get(c) == Verdict.UNKNOWN)
        sev = CHECKS[c].severity.value
        state = f"flag-{sev}" if n else "pass"
        cards.append(
            f'<button class="card {state}" data-filter="{c}" aria-pressed="false">'
            f'<span class="cid">{c}</span><span class="ctitle">{_esc(CHECKS[c].title)}</span>'
            f'<span class="cnum">{n}</span><span class="csub">flagged · {sev}'
            f"{f' · {unk} unknown' if unk else ''}</span></button>"
        )
    for c in ("L013", "L020"):
        v = report.dataset_verdicts.get(c, Verdict.SKIP)
        cards.append(
            f'<div class="card {"flag-error" if v == Verdict.FLAG else "pass"}">'
            f'<span class="cid">{c}</span><span class="ctitle">{_esc(CHECKS[c].title)}</span>'
            f'<span class="cnum">{VERDICT_ICON[v.value]}</span>'
            f'<span class="csub">dataset · {v.value}</span></div>'
        )
    ds_findings = (
        "".join(
            f'<li class="sev-{f.severity.value}"><b>{f.check}</b> {_esc(f.message)}</li>'
            for f in report.dataset_findings
        )
        or "<li>None.</li>"
    )
    legend_cams = "".join(
        f'<span class="key"><i style="background:var(--series-{i + 1})"></i>'
        f"{_esc(c.split('.')[-1])}</span>"
        for i, c in enumerate(cams)
    )
    rows = "".join(_row(e, cams) for e in report.episodes)
    return TEMPLATE.format(
        title=_esc(f"demo-lint · {d.source}"),
        source=_esc(d.source),
        meta=_esc(
            f"{d.codebase_version} · {d.robot_type or 'robot ?'} · {d.fps:g} fps · "
            f"{len(report.episodes)} episodes · {rec_s / 60:.1f} min · "
            f"cameras: {', '.join(c.split('.')[-1] for c in cams) or 'none'}"
        ),
        run=_esc(
            f"{counts['error']} errors · {counts['warn']} warnings · linted in "
            f"{report.elapsed_s:.1f} s ({rec_s / max(report.elapsed_s, 1e-9):.0f}× real time, "
            f"{report.backend}) · demo-lint {__version__}"
        ),
        cards="".join(cards),
        ds_findings=ds_findings,
        legend_cams=legend_cams,
        rows=rows,
        data=json.dumps(payload, separators=(",", ":")).replace("</", "<\\/"),
        css=CSS,
        js=JS,
    )


def write_html_report(report: Report, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(render_html(report), encoding="utf-8")


CSS = """
:root{color-scheme:light;--surface:#fcfcfb;--surface-2:#f3f2ef;--line:#e2e1dc;
--text-primary:#0b0b0b;--text-secondary:#52514e;--text-muted:#7a7974;
--series-1:#2a78d6;--series-2:#eb6834;--series-3:#1baf7a;
--good:#0ca30c;--good-text:#006300;--warning:#fab219;--critical:#d03b3b;--accent:#2a78d6}
@media (prefers-color-scheme:dark){:root:where(:not([data-theme="light"])){color-scheme:dark;
--surface:#1a1a19;--surface-2:#242422;--line:#383835;--text-primary:#f0efec;
--text-secondary:#c3c2b7;--text-muted:#94938c;--series-1:#3987e5;--series-2:#d95926;
--series-3:#199e70;--good-text:#0ca30c;--accent:#3987e5}}
:root[data-theme="dark"]{color-scheme:dark;--surface:#1a1a19;--surface-2:#242422;--line:#383835;
--text-primary:#f0efec;--text-secondary:#c3c2b7;--text-muted:#94938c;--series-1:#3987e5;
--series-2:#d95926;--series-3:#199e70;--good-text:#0ca30c;--accent:#3987e5}
*{box-sizing:border-box}
body{margin:0;background:var(--surface);color:var(--text-primary);
font:14px/1.45 ui-sans-serif,system-ui,-apple-system,"Segoe UI",sans-serif}
main{max-width:1280px;margin:0 auto;padding:24px 16px 64px}
h1{font-size:20px;margin:0 0 4px;word-break:break-all}
h2{font-size:15px;margin:28px 0 10px}h4{font-size:12px;font-weight:600;margin:0 0 6px;
color:var(--text-secondary)}
.meta,.run,.sub,.csub,.muted{color:var(--text-secondary)}.run{font-size:12px;margin-top:2px}
.cards{display:grid;grid-template-columns:repeat(auto-fill,minmax(150px,1fr));gap:8px;margin-top:16px}
.card{display:flex;flex-direction:column;align-items:flex-start;text-align:left;gap:2px;
padding:10px 12px;border:1px solid var(--line);border-left:4px solid var(--good);
border-radius:8px;background:var(--surface-2);color:inherit;font:inherit}
button.card{cursor:pointer}button.card[aria-pressed="true"]{outline:2px solid var(--accent)}
.card.flag-error{border-left-color:var(--critical)}.card.flag-warn{border-left-color:var(--warning)}
.cid{font-size:11px;color:var(--text-muted);font-variant-numeric:tabular-nums}
.ctitle{font-size:12px;font-weight:600}.cnum{font-size:22px;font-weight:650;
font-variant-numeric:tabular-nums}.csub{font-size:11px}
ul.ds{margin:0;padding-left:18px}ul.ds li{margin:2px 0}
.toolbar{display:flex;flex-wrap:wrap;gap:12px;align-items:center;margin:8px 0}
.toolbar label{color:var(--text-secondary)}.keys{display:flex;gap:12px;font-size:12px;
color:var(--text-secondary)}.key i{display:inline-block;width:12px;height:3px;border-radius:2px;
margin-right:5px;vertical-align:middle}
.tablewrap{overflow-x:auto;border:1px solid var(--line);border-radius:8px}
table{border-collapse:collapse;width:100%;min-width:980px}
th{position:sticky;top:0;background:var(--surface-2);text-align:left;font-size:12px;font-weight:600;
color:var(--text-secondary);padding:8px;border-bottom:1px solid var(--line)}
td{padding:6px 8px;border-bottom:1px solid var(--line);vertical-align:middle}
tr.ep{cursor:pointer}tr.ep:hover{background:var(--surface-2)}
.num{font-variant-numeric:tabular-nums;text-align:right;white-space:nowrap}
.chips{white-space:nowrap}.chip{display:inline-flex;gap:2px;align-items:center;font-size:11px;
font-variant-numeric:tabular-nums;padding:1px 5px;margin:1px;border-radius:4px;
border:1px solid var(--line);color:var(--text-muted)}
.chip.pass{color:var(--good-text)}.chip.flag-error{background:var(--critical);color:#fff;
border-color:var(--critical)}.chip.flag-warn{background:var(--warning);color:#1a1a19;
border-color:var(--warning)}.chip.unknown{border-style:dashed;color:var(--text-secondary)}
.thumbs{white-space:nowrap}.thumbs img{border-radius:4px;margin-right:4px;display:inline-block;
vertical-align:middle;background:var(--line)}
svg.spark{width:240px;height:40px;display:block;overflow:visible}
svg.spark.big{width:100%;height:120px}svg.xcorr{width:100%;max-width:420px;height:auto}
.lags{font-size:12px;font-variant-numeric:tabular-nums;white-space:nowrap}.lag{display:block}
.notes ul{margin:0;padding-left:16px;font-size:12px}.notes li{margin:1px 0}
.detail td{background:var(--surface-2)}.detail-grid{display:grid;
grid-template-columns:minmax(0,3fr) minmax(0,2fr);gap:24px;padding:8px 4px}
.axis{stroke:var(--line);stroke-width:1}.grid{stroke:var(--line);stroke-width:1;stroke-dasharray:2 3}
.band{fill:var(--good);opacity:.14}.tick{fill:var(--text-muted);font-size:10px}
.cross{stroke:var(--text-muted);stroke-width:1}
#tip{position:fixed;pointer-events:none;background:var(--surface);color:var(--text-primary);
border:1px solid var(--line);border-radius:6px;padding:4px 8px;font-size:12px;
box-shadow:0 2px 8px rgba(0,0,0,.15);display:none;z-index:9;font-variant-numeric:tabular-nums}
@media (max-width:720px){.detail-grid{grid-template-columns:1fr}}
"""

JS = r"""
const D = JSON.parse(document.getElementById('data').textContent);
const tip = document.getElementById('tip');
const NS = 'http://www.w3.org/2000/svg';
const css = n => getComputedStyle(document.documentElement).getPropertyValue(n).trim();
function el(tag, attrs, parent){const e=document.createElementNS(NS,tag);
  for(const k in attrs)e.setAttribute(k,attrs[k]);if(parent)parent.appendChild(e);return e;}
function path(vals, w, h, pad){if(!vals.length)return '';const n=vals.length;
  return vals.map((v,i)=>`${i?'L':'M'}${(i/(n-1||1))*w},${pad+(1-v)*(h-2*pad)}`).join('');}
function drawSpark(svg){
  const ep=D.eps[svg.dataset.ep]; if(!ep) return;
  const big=svg.classList.contains('big'); const w=big?600:240, h=big?120:40, pad=big?6:3;
  svg.innerHTML=''; el('line',{x1:0,x2:w,y1:h-pad,y2:h-pad,class:'axis'},svg);
  const cam=D.cams[0]; const v=cam?ep.v[cam]||[]:[];
  if(ep.s.length) el('path',{d:path(ep.s,w,h,pad),fill:'none',stroke:'var(--series-1)',
    'stroke-width':big?2:1.5,'vector-effect':'non-scaling-stroke'},svg);
  if(v.length) el('path',{d:path(v,w,h,pad),fill:'none',stroke:'var(--series-2)',
    'stroke-width':big?2:1.5,'vector-effect':'non-scaling-stroke',opacity:.9},svg);
  const cross=el('line',{y1:0,y2:h,class:'cross','vector-effect':'non-scaling-stroke'},svg);
  cross.style.display='none';
  svg.onmousemove=ev=>{const r=svg.getBoundingClientRect();const f=Math.min(1,Math.max(0,(ev.clientX-r.left)/r.width));
    cross.setAttribute('x1',f*w);cross.setAttribute('x2',f*w);cross.style.display='';
    const at=a=>a.length?a[Math.round(f*(a.length-1))].toFixed(2):'–';
    tip.innerHTML=`t ${(f*ep.dur).toFixed(1)} s<br><span style="color:var(--series-1)">━</span> state ${at(ep.s)}`+
      (cam?`<br><span style="color:var(--series-2)">━</span> ${cam.split('.').pop()} video ${at(v)}`:'');
    showTip(ev);};
  svg.onmouseleave=()=>{cross.style.display='none';hideTip();};
}
function drawXcorr(svg){
  const ep=D.eps[svg.dataset.ep]; if(!ep) return; svg.innerHTML='';
  const W=420,H=160,L=32,R=8,T=8,B=22; const cams=Object.keys(ep.lags).sort();
  if(!cams.length){el('text',{x:10,y:20,class:'tick'},svg).textContent='no video';return;}
  const xs=ep.lags[cams[0]].x; const x0=xs[0], x1=xs[xs.length-1];
  const all=cams.flatMap(c=>ep.lags[c].y); const lo=Math.max(-1,Math.min(0,...all)-0.05);
  const hi=Math.min(1,Math.max(...all)+0.05);
  const X=v=>L+(v-x0)/(x1-x0)*(W-L-R), Y=v=>T+(1-(v-lo)/(hi-lo))*(H-T-B);
  el('rect',{x:X(-D.maxLag),y:T,width:X(D.maxLag)-X(-D.maxLag),height:H-T-B,class:'band'},svg);
  for(const g of [-1,-0.75,-0.5,-0.25,0,0.25,0.5,0.75,1].filter(g=>g>=lo&&g<=hi)){el('line',{x1:L,x2:W-R,y1:Y(g),y2:Y(g),class:g===0?'axis':'grid'},svg);
    el('text',{x:L-4,y:Y(g)+3,'text-anchor':'end',class:'tick'},svg).textContent=g;}
  for(let t=Math.ceil(x0/5)*5;t<=x1;t+=5){el('text',{x:X(t),y:H-6,'text-anchor':'middle',class:'tick'},svg).textContent=t;}
  el('line',{x1:X(0),x2:X(0),y1:T,y2:H-B,class:'grid'},svg);
  cams.forEach(c=>{const s=ep.lags[c]; const i=D.cams.indexOf(c);
    const col=`var(--series-${(i%3)+1})`;
    el('path',{d:s.x.map((x,k)=>`${k?'L':'M'}${X(x)},${Y(s.y[k])}`).join(''),fill:'none',stroke:col,'stroke-width':2},svg);
    el('circle',{cx:X(s.lag),cy:Y(s.peak),r:4.5,fill:col,stroke:'var(--surface-2)','stroke-width':2},svg);});
  const cross=el('line',{y1:T,y2:H-B,class:'cross'},svg); cross.style.display='none';
  svg.onmousemove=ev=>{const r=svg.getBoundingClientRect();const px=(ev.clientX-r.left)/r.width*W;
    const lag=Math.round(x0+(px-L)/(W-L-R)*(x1-x0)); if(lag<x0||lag>x1){hideTip();return;}
    cross.setAttribute('x1',X(lag));cross.setAttribute('x2',X(lag));cross.style.display='';
    tip.innerHTML=`lag ${lag>0?'+':''}${lag} frames (${(lag/D.fps*1000).toFixed(0)} ms)`+cams.map(c=>{const s=ep.lags[c];
      const k=s.x.indexOf(lag);return `<br>${c.split('.').pop()}: NCC ${k>=0?s.y[k].toFixed(2):'–'}`+
      ` · est ${s.lag>0?'+':''}${s.lag.toFixed(2)}${s.conf?'':' (unknown)'}`;}).join('');showTip(ev);};
  svg.onmouseleave=()=>{cross.style.display='none';hideTip();};
}
function showTip(ev){tip.style.display='block';const x=Math.min(ev.clientX+14,innerWidth-tip.offsetWidth-8);
  tip.style.left=x+'px';tip.style.top=(ev.clientY+14)+'px';}
function hideTip(){tip.style.display='none';}
document.querySelectorAll('svg.spark:not(.big)').forEach(drawSpark);
document.querySelectorAll('tr.ep').forEach(tr=>tr.addEventListener('click',()=>{
  const d=document.querySelector(`tr.detail[data-for="${tr.dataset.ep}"]`); d.hidden=!d.hidden;
  if(!d.hidden){d.querySelectorAll('svg.spark').forEach(drawSpark);d.querySelectorAll('svg.xcorr').forEach(drawXcorr);}}));
let active=null; const onlyFlagged=document.getElementById('only');
function applyFilter(){document.querySelectorAll('tr.ep').forEach(tr=>{const f=tr.dataset.flags.split(' ').filter(Boolean);
  const show=active?f.includes(active):(!onlyFlagged.checked||f.length>0);tr.hidden=!show;
  if(!show)document.querySelector(`tr.detail[data-for="${tr.dataset.ep}"]`).hidden=true;});}
document.querySelectorAll('button.card').forEach(b=>b.addEventListener('click',()=>{
  active=active===b.dataset.filter?null:b.dataset.filter;
  document.querySelectorAll('button.card').forEach(x=>x.setAttribute('aria-pressed',x.dataset.filter===active));
  applyFilter();}));
onlyFlagged.addEventListener('change',applyFilter);
"""

TEMPLATE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>{title}</title><style>{css}</style></head>
<body><main>
<h1>{source}</h1><div class="meta">{meta}</div><div class="run">{run}</div>
<div class="cards">{cards}</div>
<h2>Dataset-level findings</h2><ul class="ds">{ds_findings}</ul>
<h2>Episodes</h2>
<div class="toolbar"><label><input type="checkbox" id="only"> flagged only</label>
<span class="muted">Click a check card to filter, a row to see its L004 correlation.</span>
<span class="keys"><span class="key"><i style="background:var(--series-1)"></i>state motion</span>
<span class="key"><i style="background:var(--series-2)"></i>video motion (first camera)</span></span>
<span class="keys">correlation: {legend_cams}</span></div>
<div class="tablewrap"><table>
<thead><tr><th>ep</th><th>frames</th><th>checks</th><th>mid-episode frame</th>
<th>motion energy</th><th>lag (frames)</th><th>findings</th></tr></thead>
<tbody>{rows}</tbody></table></div>
</main><div id="tip" role="tooltip"></div>
<script type="application/json" id="data">{data}</script>
<script>{js}</script>
</body></html>
"""
