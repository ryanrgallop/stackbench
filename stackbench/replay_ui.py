from __future__ import annotations

import json
from typing import Any


def render_replay_html(*, embedded_bundle: dict[str, Any] | None = None) -> str:
    boot_block = (
        f"window.__STACKBENCH_EMBEDDED__ = {json.dumps(embedded_bundle, ensure_ascii=False)};"
        if embedded_bundle is not None
        else "window.__STACKBENCH_EMBEDDED__ = null;"
    )
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>StackBench Replay</title>
<style>
  :root {{
    --bg: #090b10;
    --surface: #11151e;
    --surface-2: #161b26;
    --border: #222938;
    --text: #eef2f8;
    --muted: #8a94a8;
    --a: #38bdf8;
    --b: #f59e0b;
    --green: #22c55e;
    --red: #ef4444;
    --mono: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
    --sans: -apple-system, BlinkMacSystemFont, "Inter", "Segoe UI", Roboto, sans-serif;
  }}
  * {{ box-sizing: border-box; }}
  html, body {{
    margin: 0;
    min-height: 100%;
    background: var(--bg);
    color: var(--text);
    font-family: var(--sans);
    font-size: 14px;
    line-height: 1.5;
  }}
  body.broadcast .chrome {{ display: none !important; }}
  body.broadcast .shell {{ padding-top: 12px; }}

  .shell {{
    min-height: 100vh;
    max-width: 1640px;
    margin: 0 auto;
    padding: 16px 24px 90px;
    display: flex;
    flex-direction: column;
    gap: 16px;
  }}

  .header {{
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 14px;
    flex-wrap: wrap;
  }}
  .title-group {{
    display: flex;
    align-items: baseline;
    gap: 12px;
    flex-wrap: wrap;
  }}
  .title {{
    font-size: 17px;
    font-weight: 600;
    letter-spacing: -0.015em;
  }}
  .subtitle {{
    color: var(--muted);
    font-size: 13px;
    font-family: var(--mono);
  }}
  .controls {{
    display: flex;
    align-items: center;
    gap: 8px;
    flex-wrap: wrap;
  }}
  .case-select {{
    background: var(--surface);
    color: var(--text);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 6px 10px;
    font-size: 12.5px;
    max-width: 520px;
    cursor: pointer;
  }}
  .seg {{
    display: inline-flex;
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 3px;
    gap: 2px;
  }}
  .seg button {{
    background: transparent;
    border: none;
    color: var(--muted);
    padding: 5px 12px;
    border-radius: 6px;
    font-size: 12.5px;
    font-weight: 500;
    cursor: pointer;
  }}
  .seg button.active {{
    background: var(--surface-2);
    color: var(--text);
    box-shadow: inset 0 0 0 1px var(--border);
  }}
  .btn {{
    background: var(--surface);
    color: var(--text);
    border: 1px solid var(--border);
    padding: 6px 12px;
    border-radius: 7px;
    font-size: 12.5px;
    cursor: pointer;
  }}
  .btn:hover {{ border-color: #364158; }}
  .btn.active {{ border-color: var(--a); color: var(--a); }}

  .brief-bar {{
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 12px 16px;
    display: flex;
    justify-content: space-between;
    align-items: flex-start;
    gap: 16px;
  }}
  .brief-text {{
    color: #cbd5e1;
    font-size: 13px;
    white-space: pre-wrap;
    flex: 1;
  }}

  .split {{
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 18px;
    flex: 1;
  }}
  .split.single {{
    grid-template-columns: 1fr;
    max-width: 1080px;
    width: 100%;
    margin: 0 auto;
  }}
  @media (max-width: 1050px) {{
    .split {{ grid-template-columns: 1fr; }}
  }}
  .card {{
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 18px 20px;
    display: flex;
    flex-direction: column;
    gap: 14px;
  }}
  .card.a {{ border-top: 3px solid var(--a); }}
  .card.b {{ border-top: 3px solid var(--b); }}

  .lane-top {{
    display: flex;
    justify-content: space-between;
    align-items: flex-start;
    gap: 12px;
  }}
  .model-title {{ font-size: 16px; font-weight: 600; word-break: break-word; }}
  .model-meta {{ font-family: var(--mono); font-size: 12px; color: var(--muted); margin-top: 2px; word-break: break-word; }}

  .badge {{
    font-family: var(--mono);
    font-size: 12px;
    padding: 4px 10px;
    border-radius: 999px;
    border: 1px solid var(--border);
    background: var(--surface-2);
    white-space: nowrap;
  }}
  .badge.pass {{ color: var(--green); border-color: rgba(34,197,94,0.35); background: rgba(34,197,94,0.08); }}
  .badge.fail {{ color: var(--red); border-color: rgba(239,68,68,0.35); background: rgba(239,68,68,0.08); }}
  .badge.a {{ color: var(--a); border-color: rgba(56,189,248,0.35); }}
  .badge.b {{ color: var(--b); border-color: rgba(245,158,11,0.35); }}

  .metrics-line {{
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 12px;
    font-family: var(--mono);
    font-size: 12.5px;
    color: var(--muted);
    padding-bottom: 10px;
    border-bottom: 1px solid var(--border);
    flex-wrap: wrap;
  }}
  .metrics-line strong {{ color: var(--text); font-weight: 600; }}

  .think-bar-wrap {{ display: flex; flex-direction: column; gap: 5px; }}
  .think-bar-head {{
    display: flex;
    justify-content: space-between;
    font-family: var(--mono);
    font-size: 11.5px;
    color: var(--muted);
  }}
  .bar-track {{
    height: 6px;
    background: #1c2230;
    border-radius: 999px;
    overflow: hidden;
    display: flex;
  }}
  .bar-think {{ background: #818cf8; }}
  .bar-act {{ background: #34d399; }}

  .focus-box {{
    background: #0b0e14;
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 16px 18px;
    min-height: 310px;
    max-height: 440px;
    overflow-y: auto;
    display: flex;
    flex-direction: column;
    gap: 12px;
  }}
  .focus-kicker {{
    font-family: var(--mono);
    font-size: 11.5px;
    color: var(--muted);
    display: flex;
    justify-content: space-between;
    gap: 8px;
  }}
  .prose-trace {{
    font-size: 14px;
    line-height: 1.6;
    color: #dbe4f3;
    white-space: pre-wrap;
    word-break: break-word;
  }}
  .code-block {{
    margin: 0;
    font-family: var(--mono);
    font-size: 12.5px;
    line-height: 1.5;
    color: #cbd5e1;
    white-space: pre-wrap;
    word-break: break-word;
  }}
  .diff-del {{
    background: rgba(239,68,68,0.12);
    color: #fca5a5;
    padding: 8px 10px;
    border-radius: 6px;
    font-family: var(--mono);
    font-size: 12px;
    white-space: pre-wrap;
  }}
  .diff-add {{
    background: rgba(34,197,94,0.12);
    color: #86efac;
    padding: 8px 10px;
    border-radius: 6px;
    font-family: var(--mono);
    font-size: 12px;
    white-space: pre-wrap;
  }}

  /* Check Grids */
  .m-grid {{ display: flex; flex-direction: column; gap: 10px; }}
  .m-row {{ display: flex; align-items: center; gap: 12px; }}
  .m-name {{ font-family: var(--mono); font-size: 12px; color: var(--muted); width: 46px; }}
  .m-dots {{ display: flex; gap: 6px; flex-wrap: wrap; }}
  .dot {{ width: 18px; height: 18px; border-radius: 4px; cursor: pointer; }}
  .dot.pass {{ background: rgba(34,197,94,0.85); }}
  .dot.fail {{ background: rgba(239,68,68,0.85); }}
  .check-list {{ display: flex; flex-direction: column; gap: 7px; font-family: var(--mono); font-size: 12px; }}
  .check-row {{ display: flex; justify-content: space-between; gap: 10px; padding: 6px 9px; border-radius: 6px; background: var(--surface); }}
  .check-detail {{
    margin-top: 8px;
    padding: 10px 12px;
    background: var(--surface);
    border-radius: 6px;
    font-family: var(--mono);
    font-size: 12px;
    color: var(--muted);
  }}

  /* Spacious 70/30 Visual Stage */
  .stage-grid {{
    display: grid;
    grid-template-columns: 1.85fr 1fr;
    gap: 18px;
    align-items: start;
  }}
  @media (max-width: 1120px) {{
    .stage-grid {{ grid-template-columns: 1fr; }}
  }}
  .screen-frame {{
    position: relative;
    width: 100%;
    aspect-ratio: 1440 / 900;
    background: #06080c;
    border-radius: 10px;
    overflow: hidden;
    border: 1px solid var(--border);
  }}
  .screen-frame img {{
    width: 100%;
    height: 100%;
    object-fit: contain;
    display: block;
  }}
  .gt-box {{
    position: absolute;
    border: 2px dashed #22c55e;
    background: rgba(34,197,94,0.14);
    pointer-events: none;
  }}
  .crosshair {{
    position: absolute;
    transform: translate(-50%, -50%);
    pointer-events: none;
  }}
  .crosshair-ring {{
    width: 26px;
    height: 26px;
    border-radius: 50%;
    border: 3px solid currentColor;
    box-shadow: 0 0 0 3px rgba(0,0,0,0.72);
  }}
  .crosshair-tag {{
    position: absolute;
    left: 32px;
    top: -4px;
    font-family: var(--mono);
    font-size: 12px;
    font-weight: 600;
    padding: 3px 8px;
    border-radius: 5px;
    background: rgba(9,11,16,0.94);
    border: 1px solid currentColor;
    white-space: nowrap;
  }}

  /* Perf Charts */
  .chart-grid {{
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 18px;
  }}
  /* Universal Swimlane & Depth Radar */
  .swim-card {{
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 14px 18px;
    margin-bottom: 14px;
    display: flex;
    flex-direction: column;
    gap: 10px;
  }}
  .swim-legend {{
    display: flex;
    flex-wrap: wrap;
    gap: 12px;
    font-family: var(--mono);
    font-size: 11px;
    color: var(--muted);
  }}
  .swim-swatch {{
    width: 9px;
    height: 9px;
    border-radius: 2px;
    display: inline-block;
    margin-right: 5px;
  }}
  .swim-row-head {{
    display: flex;
    justify-content: space-between;
    align-items: baseline;
    flex-wrap: wrap;
    gap: 8px;
    font-size: 12px;
    margin-bottom: 4px;
  }}
  .swim-bar {{
    height: 22px;
    background: #0b0e14;
    border: 1px solid var(--border);
    border-radius: 6px;
    display: flex;
    overflow: hidden;
    position: relative;
  }}
  .swim-seg {{
    height: 100%;
    border-right: 1px solid rgba(9, 11, 16, 0.75);
    cursor: pointer;
    min-width: 3px;
  }}
  .swim-seg:hover {{ opacity: 0.85; outline: 1px solid #fff; z-index: 2; }}
  .swim-seg.active {{ outline: 2px solid #ffffff; z-index: 3; }}
  .seg-prefill {{ background: #64748b; }}
  .seg-read {{ background: #38bdf8; }}
  .seg-edit {{ background: #f59e0b; }}
  .seg-test {{ background: #22c55e; }}
  .seg-error {{ background: #ef4444; }}
  .seg-summary {{ background: #a78bfa; }}
  .depth-bar-wrap {{
    position: relative;
    height: 22px;
    background: #0b0e14;
    border: 1px solid var(--border);
    border-radius: 5px;
    margin: 6px 0;
  }}
  .depth-pin {{
    position: absolute;
    top: 3px;
    width: 9px;
    height: 14px;
    border-radius: 3px;
    transform: translateX(-50%);
  }}
  @media (max-width: 1050px) {{
    .chart-grid {{ grid-template-columns: 1fr; }}
  }}
  .chart-svg {{ width: 100%; height: 280px; display: block; }}

  /* Floating Video-Player Transport Dock */
  .dock {{
    position: fixed;
    left: 50%;
    bottom: 14px;
    transform: translateX(-50%);
    width: min(1140px, calc(100vw - 32px));
    background: rgba(17, 21, 30, 0.95);
    backdrop-filter: blur(10px);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 10px 16px;
    display: flex;
    align-items: center;
    gap: 10px;
    box-shadow: 0 12px 32px rgba(0,0,0,0.45);
    z-index: 50;
  }}
  .scrub-wrap {{
    position: relative;
    flex: 1;
    display: flex;
    align-items: center;
    height: 28px;
  }}
  .scrub-wrap input[type=range] {{
    width: 100%;
    accent-color: var(--a);
    cursor: pointer;
    position: relative;
    z-index: 2;
  }}
  .ticks {{
    position: absolute;
    left: 6px;
    right: 6px;
    bottom: 0;
    height: 6px;
    pointer-events: none;
  }}
  .tick {{
    position: absolute;
    width: 6px;
    height: 6px;
    border-radius: 50%;
    transform: translateX(-50%);
    pointer-events: auto;
    cursor: pointer;
  }}
  .tick.a {{ background: var(--a); }}
  .tick.b {{ background: var(--b); }}
  .tick.err {{ background: var(--red); }}

  .hidden {{ display: none !important; }}
</style>
</head>
<body>
<div class="shell">
  <div class="header">
    <div class="title-group">
      <div class="title" id="viewTitle">StackBench Replay</div>
      <div class="subtitle" id="viewSub">Loading run data...</div>
    </div>

    <div class="controls chrome">
      <select class="case-select" id="caseSelect" aria-label="Select benchmark case"></select>
      <div class="seg" id="focusSeg">
        <button class="active" data-focus="action">Action &amp; Diff</button>
        <button data-focus="trace">Thinking Trace</button>
        <button data-focus="scorecard">Scorecard</button>
      </div>
      <button class="btn" id="btnBrief">Task Brief</button>
      <button class="btn" id="btnBroadcast" title="Hide controls for 16:9 capture (Shortcut: F)">Clean View (F)</button>
    </div>
  </div>

  <div class="brief-bar hidden" id="briefBar">
    <div class="brief-text" id="briefText"></div>
    <button class="btn" id="closeBrief">Hide</button>
  </div>

  <div id="stageRoot"></div>
</div>

<div class="dock" id="dock"></div>

<script>
{boot_block}

const esc = s => String(s ?? '').replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;');
const fmtTime = sec => {{
  const s = Math.max(0, Math.round(Number(sec || 0)));
  return `${{Math.floor(s/60)}}:${{String(s%60).padStart(2,'0')}}`;
}};

let INDEX = null;
let CURRENT_CASE = null;
let focusMode = 'action';
let syncMode = 'step';
let cursor = 0;
let playing = false;
let timer = null;
let showGt = true;
let webSlot = 'a';

function stopPlay() {{
  playing = false;
  if (timer) clearInterval(timer);
  timer = null;
}}

async function fetchIndex() {{
  if (window.__STACKBENCH_EMBEDDED__) return window.__STACKBENCH_EMBEDDED__.index;
  const r = await fetch('/api/index');
  return await r.json();
}}

async function fetchCase(entry) {{
  if (window.__STACKBENCH_EMBEDDED__) {{
    const key = `${{entry.track}}::${{entry.case_id}}::${{entry.repeat}}`;
    return window.__STACKBENCH_EMBEDDED__.cases[key];
  }}
  const p = new URLSearchParams({{
    track: entry.track,
    case_id: entry.case_id,
    repeat: String(entry.repeat),
  }});
  const r = await fetch('/api/case?' + p.toString());
  return await r.json();
}}

function stepFor(run) {{
  const steps = run.steps || [];
  if (!steps.length) return {{ step: null, idx: 0, finished: true }};
  if (syncMode === 'step') {{
    const idx = Math.min(Math.round(cursor), steps.length - 1);
    return {{ step: steps[idx], idx, finished: Math.round(cursor) >= steps.length - 1 }};
  }}
  let idx = 0;
  for (let i = 0; i < steps.length; i++) {{
    if (Number(steps[i].elapsed_s || 0) <= cursor) idx = i; else break;
  }}
  return {{ step: steps[idx], idx, finished: cursor >= Number(run.total_s || 0) }};
}}

function renderScorecardContent(run, slotKey) {{
  const checks = run.checks || {{}};
  const entries = Object.entries(checks);
  if (entries.length >= 20) {{
    const byGroup = {{}};
    entries.forEach(([k, v]) => {{
      const g = k.includes('::') ? k.split('::')[0].replace('test_', '').toUpperCase() : 'ALL';
      (byGroup[g] = byGroup[g] || []).push([k, v]);
    }});
    const rows = Object.keys(byGroup).sort().map(g => `
      <div class="m-row">
        <span class="m-name">${{esc(g)}}</span>
        <div class="m-dots">${{byGroup[g].map(([k, v]) =>
          `<span class="dot ${{v ? 'pass' : 'fail'}}" data-k="${{esc(k)}}" data-v="${{v ? 'PASS' : 'FAIL'}}"></span>`
        ).join('')}}</div>
      </div>
    `).join('');
    return `
      <div class="focus-kicker"><span>Deterministic Checks</span><span>${{run.checks_passed}} / ${{run.checks_total}} passed</span></div>
      <div class="m-grid">${{rows}}</div>
      <div class="check-detail" id="cd-${{slotKey}}">Hover or click any square to inspect the check name.</div>
    `;
  }}
  if (entries.length > 0) {{
    return `
      <div class="focus-kicker"><span>Deterministic Checks</span><span>${{run.checks_passed}} / ${{run.checks_total}} passed</span></div>
      <div class="check-list">
        ${{entries.map(([k, v]) => `<div class="check-row"><span>${{esc(k)}}</span><span style="color:${{v ? 'var(--green)' : 'var(--red)'}}">${{v ? 'PASS' : 'FAIL'}}</span></div>`).join('')}}
      </div>
    `;
  }}
  const reasons = (run.failure_reasons || []);
  return `
    <div class="focus-kicker"><span>Grade Summary</span><span>${{esc(run.status)}} (${{run.checks_passed}}/${{run.checks_total}})</span></div>
    <div class="prose-trace">${{reasons.length ? 'Failure reasons:\\n- ' + reasons.join('\\n- ') : 'All checks passed cleanly.'}}</div>
  `;
}}

function bindScorecardHover(container, slotKey) {{
  container.querySelectorAll('.dot').forEach(d => {{
    const show = () => {{
      const el = document.getElementById('cd-' + slotKey);
      if (!el) return;
      el.textContent = `${{d.dataset.v}}  ${{d.dataset.k}}`;
      el.style.color = d.dataset.v === 'PASS' ? 'var(--green)' : 'var(--red)';
    }};
    d.addEventListener('mouseenter', show);
    d.addEventListener('click', show);
  }});
}}

function renderSwimlaneStrip(c) {{
  const runs = [['a', c.a], ['b', c.b]].filter(([, r]) => r);
  if (!runs.length) return '';
  const maxTime = Math.max(1, ...runs.map(([, r]) => Number(r.total_s || 1)));

  const rowsHtml = runs.map(([slot, r]) => {{
    const steps = r.steps || [];
    const curState = stepFor(r);
    let segsHtml = '';
    if (steps.length >= 2) {{
      let prevT = 0;
      segsHtml = steps.map((st, idx) => {{
        const elapsed = Number(st.elapsed_s || 0);
        const dur = Number(st.step_s || 0) > 0 ? Number(st.step_s) : Math.max(0.3, elapsed - prevT);
        prevT = Math.max(prevT, elapsed);
        const pct = Math.max(1.2, (dur / maxTime) * 100);
        const kind = st.swim_kind || (st.misclick ? 'error' : 'read');
        const isAct = idx === curState.idx;
        const pos = syncMode === 'step' ? idx : elapsed;
        return `<div class="swim-seg seg-${{kind}} ${{isAct ? 'active' : ''}}" style="width:${{pct}}%" data-slot="${{slot}}" data-pos="${{pos}}" title="Step ${{st.step}}: ${{esc(st.phase)}} (${{dur.toFixed(1)}}s)"></div>`;
      }}).join('');
    }} else {{
      const tot = Math.max(0.5, Number(r.total_s || 1));
      const ttft = Math.min(tot, Number(r.ttft_s || 0));
      const gen = Math.max(0, tot - ttft);
      const st0 = steps[0] || {{}};
      const rTok = Number(st0.reasoning_tokens || 0);
      const vTok = Number(st0.visible_tokens || 0);
      const sumTok = Math.max(1, rTok + vTok);
      const parts = [];
      if (ttft > 0.05) parts.push(['prefill', ttft, `Prefill / TTFT (${{ttft.toFixed(2)}}s)`]);
      if (rTok > 0) parts.push(['summary', gen * (rTok / sumTok), `Reasoning (${{rTok}} tok)`]);
      parts.push([r.status === 'pass' ? 'test' : 'error', Math.max(0.1, rTok > 0 ? gen * (vTok / sumTok) : gen), `Answer (${{r.status}})`]);
      segsHtml = parts.map(([k, d, tip]) => `<div class="swim-seg seg-${{k}}" style="width:${{(d / maxTime) * 100}}%" data-slot="${{slot}}" data-pos="0" title="${{esc(tip)}}"></div>`).join('');
    }}
    return `<div>
      <div class="swim-row-head">
        <span><strong>${{esc(r.label)}}</strong> <span style="color:var(--muted);font-family:var(--mono);font-size:11px;">(${{esc(r.hardware)}})</span></span>
        <span style="font-family:var(--mono);font-size:11.5px;color:var(--muted);">${{r.checks_passed}}/${{r.checks_total}} ${{esc(r.status)}} | ${{r.total_s}}s</span>
      </div>
      <div class="swim-bar">${{segsHtml}}</div>
    </div>`;
  }}).join('');

  return `<div class="swim-card">
    <div class="swim-legend">
      <span><span class="swim-swatch seg-prefill"></span>Prefill</span>
      <span><span class="swim-swatch seg-read"></span>Read / Nav</span>
      <span><span class="swim-swatch seg-edit"></span>Edit / Click</span>
      <span><span class="swim-swatch seg-test"></span>Tests / Pass</span>
      <span><span class="swim-swatch seg-error"></span>Error / Fail</span>
      <span><span class="swim-swatch seg-summary"></span>Reasoning / Final</span>
    </div>
    ${{rowsHtml}}
  </div>`;
}}

function bindSwimClicks(container, isWeb) {{
  container.querySelectorAll('.swim-seg').forEach(seg => {{
    seg.onclick = () => {{
      stopPlay();
      if (isWeb && seg.dataset.slot) webSlot = seg.dataset.slot;
      cursor = Number(seg.dataset.pos || 0);
      renderCurrentCase();
    }};
  }});
}}

function renderCodingStage(c) {{
  const root = document.getElementById('stageRoot');
  const runs = [['a', c.a], ['b', c.b]].filter(([, r]) => r);
  root.innerHTML = `${{renderSwimlaneStrip(c)}}<div class="split ${{runs.length === 1 ? 'single' : ''}}">
    ${{runs.map(([slot]) => `<div class="card ${{slot}}" id="lane-${{slot}}"></div>`).join('')}}
  </div>`;
  bindSwimClicks(root, false);

  runs.forEach(([slot, run]) => {{
    const el = document.getElementById('lane-' + slot);
    const {{ step, finished }} = stepFor(run);
    if (!step) {{
      el.innerHTML = `<div class="model-title">${{esc(run.label)}}</div><div class="model-meta">No transcript steps recorded for this case.</div>`;
      return;
    }}
    const tot = Number(step.cum_reasoning || 0) + Number(step.cum_visible || 0);
    const thinkPct = tot > 0 ? Math.round((Number(step.cum_reasoning || 0) / tot) * 100) : 0;

    let extraStrip = '';
    if (c.track === 'ruler' && run.ruler_meta && (run.ruler_meta.positions || []).length) {{
      const pinCol = run.status === 'pass' ? 'var(--green)' : 'var(--red)';
      const pins = run.ruler_meta.positions.map(p => `<div class="depth-pin" style="left:${{p * 100}}%;background:${{pinCol}};" title="Position ${{(p * 100).toFixed(1)}}%"></div>`).join('');
      extraStrip = `<div style="font-family:var(--mono);font-size:11.5px;color:var(--muted);">RULER Context Depth Map (0% to 100%, actual prompt: ${{run.ruler_meta.actual_prompt_tokens || 'n/a'}} tok)</div><div class="depth-bar-wrap">${{pins}}</div>`;
    }} else if (c.track === 'legal' && run.legal_meta) {{
      const lm = run.legal_meta;
      extraStrip = `<div class="metrics-line" style="border-bottom:none;padding-bottom:0;">
        <span>Presence F1 <strong>${{lm.presence_f1 ?? 'n/a'}}</strong></span>
        <span>Grounded Recall <strong>${{lm.grounded_recall ?? 'n/a'}}</strong></span>
        <span>Abstention <strong>${{lm.abstention_accuracy ?? 'n/a'}}</strong></span>
        <span>Hallucinated <strong>${{lm.hallucinated_quotes ?? 0}}</strong></span>
      </div>`;
    }}

    let bodyHtml = '';
    if (focusMode === 'trace') {{
      const txt = step.reasoning || step.assistant_text ||
        `This step used ${{step.reasoning_tokens || 0}} reasoning tokens (raw thinking text not recorded in this run).`;
      bodyHtml = `
        <div class="focus-kicker"><span>Thinking Trace</span><span>+${{step.reasoning_tokens || 0}} tok on step ${{step.step}}</span></div>
        <div class="prose-trace">${{esc(txt)}}</div>
      `;
    }} else if (focusMode === 'scorecard' || (c.track === 'legal' && focusMode === 'action' && Object.keys(run.checks || {{}}).length >= 20)) {{
      bodyHtml = renderScorecardContent(run, slot);
    }} else {{
      const tcs = step.tool_calls || [];
      if (!tcs.length) {{
        bodyHtml = `
          <div class="focus-kicker"><span>Assistant Output</span><span>${{esc(step.stop_reason || 'step')}}</span></div>
          <div class="prose-trace">${{esc(step.assistant_text || '(empty response)')}}</div>
        `;
      }} else {{
        const tc = tcs[0];
        const extra = tcs.length > 1 ? ` (+${{tcs.length - 1}} more)` : '';
        let inner = '';
        if (tc.diff) {{
          inner = `<div class="diff-del">- ${{esc(tc.diff.target)}}</div><div class="diff-add">+ ${{esc(tc.diff.replacement)}}</div>`;
          if (tc.detail) inner += `<pre class="code-block" style="color:var(--red);">${{esc(tc.detail)}}</pre>`;
        }} else {{
          inner = `<pre class="code-block">${{esc(tc.detail || '(no output)')}}</pre>`;
        }}
        bodyHtml = `
          <div class="focus-kicker"><span>${{esc(tc.summary)}}${{extra}}</span><span style="color:${{tc.ok ? 'var(--green)' : 'var(--red)'}}">${{tc.ok ? 'OK' : 'ERROR'}}</span></div>
          ${{inner}}
        `;
      }}
    }}

    el.innerHTML = `
      <div class="lane-top">
        <div>
          <div class="model-title">${{esc(run.label)}}</div>
          <div class="model-meta">${{esc(run.hardware)}}</div>
        </div>
        <span class="badge ${{finished ? (run.status === 'pass' ? 'pass' : 'fail') : slot}}">
          ${{finished ? `${{run.checks_passed}}/${{run.checks_total}} (${{run.status}})` : esc(step.phase || 'Step ' + step.step)}}
        </span>
      </div>
      <div class="metrics-line">
        <span>Step <strong>${{step.step}}/${{run.steps.length}}</strong></span>
        <span>Clock <strong>${{fmtTime(step.elapsed_s)}}</strong></span>
        <span>Speed <strong>${{step.decode_tok_s || 0}} tok/s</strong></span>
      </div>
      ${{extraStrip}}
      <div class="think-bar-wrap">
        <div class="think-bar-head">
          <span>Thinking ${{thinkPct}}% (${{Number(step.cum_reasoning || 0).toLocaleString()}} tok)</span>
          <span>Action ${{100 - thinkPct}}% (${{Number(step.cum_visible || 0).toLocaleString()}} tok)</span>
        </div>
        <div class="bar-track">
          <div class="bar-think" style="width:${{thinkPct}}%"></div>
          <div class="bar-act" style="width:${{100 - thinkPct}}%"></div>
        </div>
      </div>
      <div class="focus-box">${{bodyHtml}}</div>
    `;
    if (focusMode === 'scorecard' || (c.track === 'legal' && focusMode === 'action')) bindScorecardHover(el, slot);
  }});
}}

function renderWebWorkflowStage(c) {{
  const root = document.getElementById('stageRoot');
  const hasB = Boolean(c.b);
  if (!hasB) webSlot = 'a';
  const run = webSlot === 'b' && c.b ? c.b : c.a;
  if (!run) {{ root.innerHTML = '<div class="card">No data for this case.</div>'; return; }}

  const frames = run.steps || [];
  const idx = Math.min(Math.round(cursor), Math.max(0, frames.length - 1));
  const step = frames[idx] || {{}};
  const imgUrl = step.image_url || run.initial_image_url || '';

  const color = step.misclick ? 'var(--red)' : (webSlot === 'b' ? 'var(--b)' : 'var(--a)');
  let overlayHtml = '';
  if (step.click_x !== null && step.click_x !== undefined && step.click_y !== null && step.click_y !== undefined) {{
    const elText = step.clicked_element && step.clicked_element.text ? ` · ${{step.clicked_element.text.slice(0, 28)}}` : '';
    const tagTxt = `${{step.misclick ? 'MISCLICK' : 'CLICK'}}${{elText}}`;
    overlayHtml = `<div class="crosshair" style="left:${{step.click_x / 10}}%; top:${{step.click_y / 10}}%; color:${{color}};">
      <div class="crosshair-ring"></div>
      <div class="crosshair-tag">${{esc(tagTxt)}}</div>
    </div>`;
  }}

  const slotSwitch = hasB ? `
    <div class="seg" style="margin-bottom:4px;">
      <button class="${{webSlot === 'a' ? 'active' : ''}}" id="wfSlotA">A: ${{esc(c.a.label)}} (${{c.a.checks_passed}}/${{c.a.checks_total}})</button>
      <button class="${{webSlot === 'b' ? 'active' : ''}}" id="wfSlotB">B: ${{esc(c.b.label)}} (${{c.b.checks_passed}}/${{c.b.checks_total}})</button>
    </div>` : '';

  const sideBody = focusMode === 'scorecard'
    ? renderScorecardContent(run, webSlot)
    : `
      <div class="focus-kicker"><span>Thinking Trace</span><span>${{esc(step.action_summary || 'Initial Screen')}}</span></div>
      <div class="prose-trace">${{esc(step.reasoning || step.assistant_text || '(No reasoning trace on this step)')}}</div>
    `;

  root.innerHTML = `${{renderSwimlaneStrip(c)}}<div class="stage-grid">
    <div class="card" style="padding:14px;">
      ${{slotSwitch}}
      <div class="screen-frame">
        ${{imgUrl ? `<img src="${{imgUrl}}" alt="Browser step frame" />` : '<div style="padding:40px;color:var(--muted);">No frame PNG saved for this step.</div>'}}
        ${{overlayHtml}}
      </div>
    </div>
    <div class="card ${{webSlot}}">
      <div class="lane-top">
        <div>
          <div class="model-title">${{esc(run.label)}}</div>
          <div class="model-meta">${{esc(run.hardware)}}</div>
        </div>
        <span class="badge ${{run.status === 'pass' ? 'pass' : 'fail'}}">${{run.checks_passed}}/${{run.checks_total}} ${{esc(run.status)}}</span>
      </div>
      <div class="metrics-line">
        <span>Step <strong>${{step.step ?? 0}}/${{Math.max(0, frames.length - 1)}}</strong></span>
        <span>Clock <strong>${{fmtTime(step.elapsed_s || 0)}}</strong></span>
        <span>Misclicks <strong style="color:${{(step.misclicks_total || 0) > 0 ? 'var(--red)' : 'var(--text)'}}">${{step.misclicks_total || 0}}</strong></span>
      </div>
      <div class="focus-box">${{sideBody}}</div>
    </div>
  </div>`;
  bindSwimClicks(root, true);

  if (hasB) {{
    document.getElementById('wfSlotA').onclick = () => {{ webSlot = 'a'; cursor = 0; renderCurrentCase(); }};
    document.getElementById('wfSlotB').onclick = () => {{ webSlot = 'b'; cursor = 0; renderCurrentCase(); }};
  }}
}}

function renderVisionStage(c) {{
  const root = document.getElementById('stageRoot');
  const runA = c.a;
  const runB = c.b;
  const ref = runA || runB;
  const screens = (c.vision_meta && c.vision_meta.screens) || [];
  const stepsCount = Math.max(screens.length, (runA && runA.steps.length) || 0, (runB && runB.steps.length) || 0, 1);
  const idx = Math.min(Math.round(cursor), stepsCount - 1);

  const imgUrl = (screens[idx] && screens[idx].url)
    || (runA && runA.steps[idx] && runA.steps[idx].image_url)
    || (runB && runB.steps[idx] && runB.steps[idx].image_url)
    || '';

  let ovHtml = '';
  if (showGt && screens[idx] && screens[idx].boxes && screens[idx].viewport) {{
    const [vw, vh] = screens[idx].viewport;
    screens[idx].boxes.forEach(b => {{
      ovHtml += `<div class="gt-box" style="left:${{b[0]/vw*100}}%;top:${{b[1]/vh*100}}%;width:${{(b[2]-b[0])/vw*100}}%;height:${{(b[3]-b[1])/vh*100}}%;"></div>`;
    }});
  }}
  [['a', runA, 'var(--a)'], ['b', runB, 'var(--b)']].forEach(([slot, r, color]) => {{
    if (!r) return;
    const tr = (r.trajectory || [])[idx];
    if (tr && tr.x !== null && tr.x !== undefined && tr.y !== null && tr.y !== undefined) {{
      ovHtml += `<div class="crosshair" style="left:${{tr.x/10}}%;top:${{tr.y/10}}%;color:${{color}};">
        <div class="crosshair-ring"></div>
        <div class="crosshair-tag">${{slot.toUpperCase()}} ${{tr.hit ? 'HIT' : 'MISS'}}</div>
      </div>`;
    }}
  }});

  const sA = runA && runA.steps[idx];
  const sB = runB && runB.steps[idx];
  const fmtTrace = (slot, run, st) => {{
    if (!run) return '';
    const bits = [];
    if (st && st.action_summary) bits.push(`Action: ${{st.action_summary}}`);
    if (st && st.reasoning) bits.push(`[Thinking]\n${{st.reasoning}}`);
    if (st && st.assistant_text) bits.push(`[Output]\n${{st.assistant_text}}`);
    const body = bits.join('\n\n') || 'No thinking trace recorded on this run.';
    const color = slot === 'a' ? 'var(--a)' : 'var(--b)';
    return `<div class="focus-box" style="margin-top:10px;">
      <div class="focus-kicker"><span style="color:${{color}}">${{slot.toUpperCase()}} · ${{esc(run.label)}}</span><span>${{st ? (st.reasoning_tokens || 0) + 'r / ' + (st.visible_tokens || 0) + 'v tok' : ''}}</span></div>
      <div class="prose-trace">${{esc(body)}}</div>
    </div>`;
  }};
  const hasBoxes = Boolean(screens[idx] && screens[idx].boxes && screens[idx].boxes.length);

  root.innerHTML = `<div class="stage-grid">
    <div class="card" style="padding:14px;">
      <div class="screen-frame">
        ${{imgUrl ? `<img src="${{imgUrl}}" alt="Vision fixture" />` : '<div style="padding:40px;color:var(--muted);">No image available for this case.</div>'}}
        ${{ovHtml}}
      </div>
    </div>
    <div class="card">
      <div class="lane-top">
        <div>
          <div class="model-title">Turn ${{idx + 1}} of ${{stepsCount}}</div>
          <div class="model-meta">${{esc(c.case_id)}}</div>
        </div>
        ${{hasBoxes ? `<label style="font-size:12px;color:var(--muted);cursor:pointer;"><input type="checkbox" id="vGtChk" ${{showGt ? 'checked' : ''}} /> Target box</label>` : ''}}
      </div>
      <div class="metrics-line">
        ${{runA ? `<span style="color:var(--a)">A: <strong>${{runA.checks_passed}}/${{runA.checks_total}} ${{runA.status}}</strong> (${{runA.total_s}}s)</span>` : ''}}
        ${{runB ? `<span style="color:var(--b)">B: <strong>${{runB.checks_passed}}/${{runB.checks_total}} ${{runB.status}}</strong> (${{runB.total_s}}s)</span>` : ''}}
      </div>
      ${{fmtTrace('a', runA, sA)}}
      ${{fmtTrace('b', runB, sB)}}
    </div>
  </div>`;
  const gtEl = document.getElementById('vGtChk');
  if (gtEl) gtEl.onchange = e => {{ showGt = e.target.checked; renderVisionStage(c); }};
}}

function svgLineChart(title, seriesA, seriesB, xKey, yKey, xFmt, yFmt) {{
  const allPts = [...(seriesA || []), ...(seriesB || [])].filter(p => typeof p[yKey] === 'number');
  if (!allPts.length) return `<div class="card"><div class="model-title">${{esc(title)}}</div><div class="model-meta">No perf points recorded.</div></div>`;
  const xs = Array.from(new Set(allPts.map(p => Number(p[xKey])))).sort((a, b) => a - b);
  const maxY = Math.max(...allPts.map(p => Number(p[yKey])), 1) * 1.12;
  const W = 540, H = 250, padL = 54, padR = 20, padT = 22, padB = 34;
  const xPos = v => padL + (xs.length > 1 ? (xs.indexOf(Number(v)) / (xs.length - 1)) : 0.5) * (W - padL - padR);
  const yPos = v => padT + (1 - (Number(v) / maxY)) * (H - padT - padB);

  const mkPath = (arr, color) => {{
    const pts = (arr || []).filter(p => typeof p[yKey] === 'number');
    if (!pts.length) return '';
    const d = pts.map((p, i) => `${{i ? 'L' : 'M'}}${{xPos(p[xKey]).toFixed(1)}},${{yPos(p[yKey]).toFixed(1)}}`).join(' ');
    const dots = pts.map(p => `<circle cx="${{xPos(p[xKey]).toFixed(1)}}" cy="${{yPos(p[yKey]).toFixed(1)}}" r="4" fill="${{color}}" />`).join('');
    return `<path d="${{d}}" fill="none" stroke="${{color}}" stroke-width="2.5" />${{dots}}`;
  }};
  const xLabels = xs.map(x => `<text x="${{xPos(x).toFixed(1)}}" y="${{H - 10}}" text-anchor="middle" fill="#8a94a8" font-size="11" font-family="monospace">${{xFmt(x)}}</text>`).join('');
  const yTicks = [0, 0.5, 1].map(f => {{
    const val = maxY * f;
    const y = yPos(val);
    return `<line x1="${{padL}}" y1="${{y}}" x2="${{W - padR}}" y2="${{y}}" stroke="#222938" stroke-dasharray="3,3" />
      <text x="${{padL - 8}}" y="${{y + 4}}" text-anchor="end" fill="#8a94a8" font-size="11" font-family="monospace">${{yFmt(val)}}</text>`;
  }}).join('');

  return `<div class="card">
    <div class="model-title">${{esc(title)}}</div>
    <svg class="chart-svg" viewBox="0 0 ${{W}} ${{H}}">
      ${{yTicks}}
      ${{xLabels}}
      ${{mkPath(seriesA, '#38bdf8')}}
      ${{mkPath(seriesB, '#f59e0b')}}
    </svg>
  </div>`;
}}

function renderPerfStage() {{
  const root = document.getElementById('stageRoot');
  const pA = (INDEX.perf && INDEX.perf.a) || {{ prefill: [], decode: [] }};
  const pB = (INDEX.perf && INDEX.perf.b) || {{ prefill: [], decode: [] }};
  const proseA = (pA.decode || []).filter(r => r.prompt_kind === 'prose');
  const proseB = (pB.decode || []).filter(r => r.prompt_kind === 'prose');
  root.innerHTML = `<div class="chart-grid">
    ${{svgLineChart('Cold Prefill TTFT (s)', pA.prefill, pB.prefill, 'target_tokens', 'cold_ttft_s', x => Math.round(x/1024)+'k', y => y.toFixed(1)+'s')}}
    ${{svgLineChart('Depth Decode Throughput (tok/s)', pA.prefill, pB.prefill, 'target_tokens', 'depth_decode_tok_s', x => Math.round(x/1024)+'k', y => Math.round(y))}}
    ${{svgLineChart('Aggregate Decode Scaling (tok/s)', proseA, proseB, 'concurrency', 'aggregate_tok_s', x => 'c'+x, y => Math.round(y))}}
    ${{svgLineChart('Warm Prefix Speedup (x)', pA.prefill, pB.prefill, 'target_tokens', 'cache_speedup', x => Math.round(x/1024)+'k', y => y.toFixed(1)+'x')}}
  </div>`;
}}

function renderDock() {{
  const dock = document.getElementById('dock');
  if (!CURRENT_CASE || CURRENT_CASE.track === 'perf') {{
    dock.classList.add('hidden');
    return;
  }}
  dock.classList.remove('hidden');

  if (CURRENT_CASE.track === 'web_workflow' || CURRENT_CASE.track === 'webarena') {{
    const run = (webSlot === 'b' && CURRENT_CASE.b) ? CURRENT_CASE.b : CURRENT_CASE.a;
    const total = Math.max(1, (run && run.steps ? run.steps.length : 1));
    const maxV = total - 1;
    const ticks = (run && run.markers ? run.markers : []).map(m => {{
      const pos = maxV > 0 ? (m.idx / maxV) * 100 : 0;
      return `<span class="tick ${{m.kind === 'err' ? 'err' : webSlot}}" style="left:${{pos}}%" data-pos="${{m.idx}}" title="Step ${{m.idx}}: ${{esc(m.label)}}"></span>`;
    }}).join('');
    dock.innerHTML = `
      <button class="btn" id="dPlay">${{playing ? 'Pause' : 'Play'}}</button>
      <button class="btn" id="dPrev">&larr;</button>
      <button class="btn" id="dNext">&rarr;</button>
      <div class="scrub-wrap">
        <input type="range" id="dScrub" min="0" max="${{maxV}}" value="${{Math.round(cursor)}}" />
        <div class="ticks">${{ticks}}</div>
      </div>
      <span style="font-family:var(--mono);font-size:12px;">Frame ${{Math.round(cursor)}} / ${{maxV}}</span>
    `;
    document.getElementById('dPlay').onclick = () => {{
      if (playing) {{ stopPlay(); renderDock(); return; }}
      playing = true; renderDock();
      timer = setInterval(() => {{
        cursor += 1;
        if (cursor >= maxV) {{ cursor = maxV; stopPlay(); }}
        renderCurrentCase();
      }}, 900);
    }};
    document.getElementById('dPrev').onclick = () => {{ stopPlay(); cursor = Math.max(0, cursor - 1); renderCurrentCase(); }};
    document.getElementById('dNext').onclick = () => {{ stopPlay(); cursor = Math.min(maxV, cursor + 1); renderCurrentCase(); }};
    document.getElementById('dScrub').oninput = e => {{ stopPlay(); cursor = Number(e.target.value); renderCurrentCase(); }};
    dock.querySelectorAll('.tick').forEach(tk => tk.onclick = () => {{ stopPlay(); cursor = Number(tk.dataset.pos); renderCurrentCase(); }});
    return;
  }}

  if (CURRENT_CASE.track === 'vision' || CURRENT_CASE.track === 'gui_grounding' || CURRENT_CASE.track === 'image_reading') {{
    const screens = (CURRENT_CASE.vision_meta && CURRENT_CASE.vision_meta.screens) || [];
    const n = Math.max(screens.length, (CURRENT_CASE.a && CURRENT_CASE.a.steps.length) || 1);
    dock.innerHTML = Array.from({{ length: n }}, (_, i) =>
      `<button class="btn ${{Math.round(cursor) === i ? 'active' : ''}}" data-vi="${{i}}">Screen ${{i + 1}}</button>`
    ).join('') + `<span style="flex:1"></span><span style="font-family:var(--mono);font-size:12px;color:var(--muted);">Vision CUA Replay</span>`;
    dock.querySelectorAll('[data-vi]').forEach(b => b.onclick = () => {{ cursor = Number(b.dataset.vi); renderCurrentCase(); }});
    return;
  }}

  const runA = CURRENT_CASE.a;
  const runB = CURRENT_CASE.b;
  const maxSteps = Math.max((runA && runA.steps.length) || 1, (runB && runB.steps.length) || 1);
  const maxTime = Math.max((runA && runA.total_s) || 1, (runB && runB.total_s) || 1);
  const maxV = syncMode === 'step' ? Math.max(0, maxSteps - 1) : Math.ceil(maxTime);
  const label = syncMode === 'step' ? `Step ${{Math.round(cursor) + 1}}/${{maxSteps}}` : `${{fmtTime(cursor)}} / ${{fmtTime(maxTime)}}`;

  const ticks = [];
  [['a', runA], ['b', runB]].forEach(([slot, r]) => {{
    if (!r || !r.markers) return;
    r.markers.forEach(m => {{
      const stepObj = r.steps[Math.min(m.idx, r.steps.length - 1)];
      if (!stepObj) return;
      const pos = syncMode === 'step'
        ? (maxSteps > 1 ? (m.idx / (maxSteps - 1)) * 100 : 0)
        : (Number(stepObj.elapsed_s || 0) / Math.max(1, maxTime)) * 100;
      const targetPos = syncMode === 'step' ? m.idx : Number(stepObj.elapsed_s || 0);
      ticks.push(`<span class="tick ${{m.kind === 'err' ? 'err' : slot}}" style="left:${{pos}}%" data-pos="${{targetPos}}" title="${{slot.toUpperCase()}} Step ${{stepObj.step}}: ${{esc(m.label)}}"></span>`);
    }});
  }});

  dock.innerHTML = `
    <button class="btn" id="dPlay">${{playing ? 'Pause' : 'Play'}}</button>
    <button class="btn" id="dPrev">&larr;</button>
    <button class="btn" id="dNext">&rarr;</button>
    <div class="scrub-wrap">
      <input type="range" id="dScrub" min="0" max="${{maxV}}" value="${{Math.round(cursor)}}" />
      <div class="ticks">${{ticks.join('')}}</div>
    </div>
    <span style="font-family:var(--mono);font-size:12px;min-width:96px;text-align:right;">${{label}}</span>
    <button class="btn" id="dSync">${{syncMode === 'step' ? 'Step Sync' : 'Clock Sync'}}</button>
  `;
  document.getElementById('dPlay').onclick = () => {{
    if (playing) {{ stopPlay(); renderDock(); return; }}
    playing = true; renderDock();
    timer = setInterval(() => {{
      cursor += syncMode === 'step' ? 1 : Math.max(2, Math.round(maxTime / 80));
      if (cursor >= maxV) {{ cursor = maxV; stopPlay(); }}
      renderCurrentCase();
    }}, 320);
  }};
  document.getElementById('dPrev').onclick = () => {{ stopPlay(); cursor = Math.max(0, cursor - (syncMode === 'step' ? 1 : 15)); renderCurrentCase(); }};
  document.getElementById('dNext').onclick = () => {{ stopPlay(); cursor = Math.min(maxV, cursor + (syncMode === 'step' ? 1 : 15)); renderCurrentCase(); }};
  document.getElementById('dScrub').oninput = e => {{ stopPlay(); cursor = Number(e.target.value); renderCurrentCase(); }};
  document.getElementById('dSync').onclick = () => {{ stopPlay(); syncMode = syncMode === 'step' ? 'time' : 'step'; cursor = 0; renderCurrentCase(); }};
  dock.querySelectorAll('.tick').forEach(tk => tk.onclick = () => {{ stopPlay(); cursor = Number(tk.dataset.pos); renderCurrentCase(); }});
}}

function renderCurrentCase() {{
  if (!CURRENT_CASE) return;
  const c = CURRENT_CASE;
  document.getElementById('viewTitle').textContent = `${{c.track}} / ${{c.case_id}}`;
  if (c.track === 'perf') {{
    const legA = INDEX.run_a ? `A (blue): ${{INDEX.run_a.label}}` : '';
    const legB = INDEX.run_b ? `   vs   B (amber): ${{INDEX.run_b.label}}` : '';
    document.getElementById('viewSub').textContent = legA + legB;
  }} else {{
    const parts = [];
    if (c.a) parts.push(`A: ${{c.a.checks_passed}}/${{c.a.checks_total}} (${{c.a.total_s}}s)`);
    if (c.b) parts.push(`B: ${{c.b.checks_passed}}/${{c.b.checks_total}} (${{c.b.total_s}}s)`);
    document.getElementById('viewSub').textContent = parts.join('   vs   ');
  }}
  document.getElementById('briefText').textContent = c.objective || `Track: ${{c.track}} | Case: ${{c.case_id}}`;

  const isVision = c.track === 'vision' || c.track === 'gui_grounding' || c.track === 'image_reading';
  const showFocus = c.track !== 'perf' && !isVision;
  document.getElementById('focusSeg').classList.toggle('hidden', !showFocus);

  if (c.track === 'perf') renderPerfStage();
  else if (c.track === 'web_workflow' || c.track === 'webarena') renderWebWorkflowStage(c);
  else if (isVision) renderVisionStage(c);
  else renderCodingStage(c);
  renderDock();
}}

async function selectCaseByIdx(idx) {{
  stopPlay();
  cursor = 0;
  const entry = INDEX.cases[idx];
  if (!entry) return;
  if (entry.track === 'perf') {{
    CURRENT_CASE = {{ track: 'perf', case_id: 'throughput_curves', objective: 'Prefill TTFT, depth-decode TPS, and concurrency scaling curves.', a: null, b: null }};
  }} else {{
    CURRENT_CASE = await fetchCase(entry);
  }}
  renderCurrentCase();
}}

async function boot() {{
  INDEX = await fetchIndex();
  const sel = document.getElementById('caseSelect');
  sel.innerHTML = INDEX.cases.map((c, idx) => {{
    const sA = c.a ? `${{c.a.checks_passed}}/${{c.a.checks_total}}` : '-';
    const sB = c.b ? ` vs ${{c.b.checks_passed}}/${{c.b.checks_total}}` : '';
    return `<option value="${{idx}}">[${{c.track}}] ${{c.case_id}} (${{sA}}${{sB}})</option>`;
  }}).join('');
  sel.onchange = e => selectCaseByIdx(Number(e.target.value));

  document.querySelectorAll('#focusSeg button').forEach(b => b.onclick = () => {{
    document.querySelectorAll('#focusSeg button').forEach(x => x.classList.remove('active'));
    b.classList.add('active');
    focusMode = b.dataset.focus;
    renderCurrentCase();
  }});
  document.getElementById('btnBrief').onclick = () => document.getElementById('briefBar').classList.toggle('hidden');
  document.getElementById('closeBrief').onclick = () => document.getElementById('briefBar').classList.add('hidden');
  document.getElementById('btnBroadcast').onclick = () => document.body.classList.toggle('broadcast');
  window.addEventListener('keydown', e => {{
    if (e.target.tagName === 'INPUT' || e.target.tagName === 'SELECT') return;
    if (e.key === 'f' || e.key === 'F') document.body.classList.toggle('broadcast');
  }});

  if (INDEX.cases.length) await selectCaseByIdx(0);
}}

boot();
</script>
</body>
</html>
"""
