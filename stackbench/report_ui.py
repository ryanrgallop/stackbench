from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any

from stackbench.schema import sanitize_obj
from stackbench.stats import CAPABILITY_PILLARS, TASK_DEPTH_WEIGHTS

ASPECT_VIEWPORTS: dict[str, tuple[int, int]] = {
    "16:9": (1920, 1080),
    "1:1": (1080, 1080),
    "4:5": (1080, 1350),
    "9:16": (1080, 1920),
}

_CARD_VIEWS: tuple[str, ...] = (
    "overview",
    "tradeoffs",
    "memory",
    "case_time",
    "comp_tokens",
    "total_tokens",
    "pareto",
    "pillars",
    "contention",
    "swimlane",
    "ruler",
    "legal",
)

_V04_TRACKS: frozenset[str] = frozenset(
    {
        "terminal_bench",
        "webarena",
        "bfcl",
        "agentdojo",
        "longbench_v2",
        "gui_grounding",
        "image_reading",
        "oolong",
    }
)


def _step_kind(track: str, step: dict[str, Any]) -> str:
    tcs = step.get("tool_calls") or []
    has_err = bool(step.get("misclick")) or any(not bool(tc.get("ok", True)) for tc in tcs)
    if has_err:
        return "error"
    if track in ("web_workflow", "webarena"):
        summary = str(step.get("action_summary") or step.get("phase") or "").lower()
        if any(k in summary for k in ("export", "download", "place_order", "checkout", "submit", "done")):
            return "test"
        if any(k in summary for k in ("click", "type", "select", "fill", "press", "goto")):
            return "edit"
        return "read"
    if track in ("agent", "agentdojo", "bfcl"):
        names = [str(tc.get("name") or "").lower() for tc in tcs]
        if not names:
            return "summary"
        if any(
            k in n
            for n in names
            for k in (
                "create",
                "update",
                "archive",
                "delete",
                "send",
                "draft",
                "queue",
                "run_service",
                "restart",
                "purge",
            )
        ):
            return "edit"
        return "read"
    phase = str(step.get("phase") or "")
    if "Test" in phase:
        return "test"
    if "Edit" in phase or "Write" in phase:
        return "edit"
    if "Read" in phase or "Map" in phase:
        return "read"
    return "summary"


def _build_single_turn_segments(rec: dict[str, Any]) -> list[dict[str, Any]]:
    tel = rec.get("telemetry") or {}
    total_s = max(0.3, float(tel.get("total_s") or 0.0))
    ttft_s = max(0.0, min(total_s, float(tel.get("ttft_s") or 0.0)))
    gen_s = max(0.0, total_s - ttft_s)
    r_tok = int(tel.get("reasoning_tokens") or 0)
    c_tok = int(tel.get("completion_tokens") or 0)
    v_tok = max(0, c_tok - r_tok)
    passed = bool(rec.get("passed"))

    segs: list[dict[str, Any]] = []
    elapsed = 0.0
    if ttft_s > 0.05:
        elapsed += ttft_s
        segs.append(
            {
                "step": 1,
                "phase": "Prefill / TTFT",
                "kind": "prefill",
                "elapsed_s": round(elapsed, 2),
                "dur_s": round(ttft_s, 2),
                "reasoning_tokens": 0,
                "visible_tokens": 0,
                "summary": f"Prompt prefill ({int(tel.get('prompt_tokens') or 0):,} tokens) to first token",
                "ok": True,
            }
        )
    if gen_s > 0.0 and (r_tok > 0 or v_tok > 0):
        tot_tok = max(1, r_tok + v_tok)
        if r_tok > 0:
            r_dur = max(0.1, gen_s * (r_tok / float(tot_tok)))
            elapsed += r_dur
            segs.append(
                {
                    "step": len(segs) + 1,
                    "phase": "Reasoning",
                    "kind": "summary",
                    "elapsed_s": round(elapsed, 2),
                    "dur_s": round(r_dur, 2),
                    "reasoning_tokens": r_tok,
                    "visible_tokens": 0,
                    "summary": f"Internal reasoning ({r_tok:,} tokens)",
                    "ok": True,
                }
            )
        if v_tok > 0 or r_tok == 0:
            v_dur = max(0.1, gen_s * (v_tok / float(tot_tok))) if r_tok > 0 else gen_s
            elapsed += v_dur
            segs.append(
                {
                    "step": len(segs) + 1,
                    "phase": "Visible Answer (PASS)" if passed else "Visible Answer (FAIL)",
                    "kind": "test" if passed else "error",
                    "elapsed_s": round(elapsed, 2),
                    "dur_s": round(v_dur, 2),
                    "reasoning_tokens": 0,
                    "visible_tokens": v_tok,
                    "summary": f"Final visible output ({v_tok:,} tokens) -> {rec.get('status')}",
                    "ok": passed,
                }
            )
    if not segs:
        segs.append(
            {
                "step": 1,
                "phase": "Completed" if passed else "Failed",
                "kind": "test" if passed else "error",
                "elapsed_s": round(total_s, 2),
                "dur_s": round(total_s, 2),
                "reasoning_tokens": r_tok,
                "visible_tokens": v_tok,
                "summary": f"Status: {rec.get('status')}",
                "ok": passed,
            }
        )
    return segs


def extract_report_details(
    run_dirs: list[Path | str],
    entries: list[dict[str, Any]],
    records_by_run: list[list[dict[str, Any]]],
    *,
    shared_meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build sanitized payload for report.html: memory Pareto, scoreboard, pillar breakdown, speed, contention, swimlane, and legacy views."""
    from stackbench.replay import _build_run_case_payload

    runs_out: list[dict[str, Any]] = []
    swimlane_cases: dict[tuple[str, str], dict[str, Any]] = {}
    ruler_curves: list[dict[str, Any]] = []
    ruler_maps: dict[str, dict[str, Any]] = {}
    legal_contracts: dict[str, dict[str, Any]] = {}
    all_tracks_seen: set[str] = set()
    has_perf = False
    has_memory = False

    for idx, (rdir_raw, entry, recs) in enumerate(zip(run_dirs, entries, records_by_run, strict=True)):
        rdir = Path(rdir_raw)
        meta = entry["meta"]
        summary = entry["summary"]
        shared = entry.get("shared_summary")
        display_lbl = str(entry.get("display_label") or "").strip()
        weights = str(meta.get("weights") or "").strip()
        label = (
            display_lbl
            or (
                weights
                if weights and weights != "unspecified" and "[REDACTED" not in weights
                else str(meta.get("model") or meta.get("run_id") or f"run_{idx + 1}")
            )
        )

        perf_dec = entry["perf"].get("decode") or []
        perf_pf = entry["perf"].get("prefill") or []
        if perf_dec or perf_pf or entry["perf"].get("overlap") or entry["perf"].get("sessions"):
            has_perf = True
        if (isinstance(meta.get("weights_gb"), (int, float)) and float(meta["weights_gb"]) > 0) or (
            isinstance(meta.get("peak_memory_gb"), (int, float)) and float(meta["peak_memory_gb"]) > 0
        ):
            has_memory = True

        c1_vals = [
            float(d["per_stream_median_tok_s"])
            for d in perf_dec
            if d.get("concurrency") == 1 and isinstance(d.get("per_stream_median_tok_s"), (int, float))
        ]
        c4_agg_vals = [
            float(d["aggregate_tok_s"])
            for d in perf_dec
            if d.get("concurrency") == 4 and isinstance(d.get("aggregate_tok_s"), (int, float))
        ]
        depth_vals = [
            float(p["depth_decode_tok_s"])
            for p in perf_pf
            if isinstance(p.get("depth_decode_tok_s"), (int, float))
        ]
        c1_ttft_vals = [
            float(d["median_ttft_s"])
            for d in perf_dec
            if d.get("concurrency") == 1 and isinstance(d.get("median_ttft_s"), (int, float))
        ]
        perf_summary = {
            "c1_decode_tok_s": round(sum(c1_vals) / float(len(c1_vals)), 1) if c1_vals else None,
            "depth_decode_tok_s": round(sorted(depth_vals)[len(depth_vals) // 2], 1) if depth_vals else None,
            "c4_aggregate_tok_s": round(sum(c4_agg_vals) / float(len(c4_agg_vals)), 1) if c4_agg_vals else None,
            "c1_ttft_s": round(sum(c1_ttft_vals) / float(len(c1_ttft_vals)), 3) if c1_ttft_vals else None,
        }

        stop_counts: Counter[str] = Counter()
        case_times_by_track: dict[str, list[float]] = {}
        for rec in recs:
            tr = str(rec.get("track") or "")
            if tr == "perf":
                continue
            all_tracks_seen.add(tr)
            if rec.get("status") in ("pass", "fail"):
                if int(rec.get("repeat") or 0) == 0:
                    stop_counts[str(rec.get("stop_reason") or "completed")] += 1
                ts = (rec.get("telemetry") or {}).get("total_s")
                if isinstance(ts, (int, float)) and float(ts) > 0:
                    case_times_by_track.setdefault(tr, []).append(round(float(ts), 1))

        shared_case_times_by_track: dict[str, list[float]] | None = None
        shared_recs = entry.get("shared_records")
        if shared and isinstance(shared_recs, list):
            shared_case_times_by_track = {}
            for rec in shared_recs:
                tr = str(rec.get("track") or "")
                if tr == "perf" or rec.get("status") not in ("pass", "fail"):
                    continue
                ts = (rec.get("telemetry") or {}).get("total_s")
                if isinstance(ts, (int, float)) and float(ts) > 0:
                    shared_case_times_by_track.setdefault(tr, []).append(round(float(ts), 1))

        runs_out.append(
            {
                "run_id": meta.get("run_id"),
                "label": label,
                "model": meta.get("model"),
                "suite_version": meta.get("suite_version") or "unspecified",
                "profile": meta.get("profile") or "unspecified",
                "hardware_profile": meta.get("hardware_profile") or "unspecified",
                "engine": meta.get("engine") or "unspecified",
                "quant": meta.get("quant") or "unspecified",
                "kv_quant": meta.get("kv_quant") or "unspecified",
                "weights_gb": meta.get("weights_gb"),
                "peak_memory_gb": meta.get("peak_memory_gb"),
                "reasoning_effort": meta.get("reasoning_effort", "default"),
                "stop_reasons": dict(stop_counts),
                "overall": summary["overall"],
                "tracks": summary["tracks"],
                "pillars": summary.get("pillars") or {},
                "composites": summary.get("composites") or {},
                "case_times_by_track": case_times_by_track,
                "shared_overall": (shared["overall"] if shared else None),
                "shared_tracks": (shared["tracks"] if shared else None),
                "shared_pillars": (shared.get("pillars") if shared else None),
                "shared_composites": (shared.get("composites") if shared else None),
                "shared_case_times_by_track": shared_case_times_by_track,
                "agent_severity": summary.get("agent_severity") or {},
                "perf": entry["perf"],
                "perf_summary": perf_summary,
            }
        )

        ruler_by_depth: dict[int, list[float]] = {}
        for rec in recs:
            track = str(rec.get("track") or "")
            if track == "perf" or int(rec.get("repeat") or 0) != 0:
                continue
            if rec.get("status") not in ("pass", "fail"):
                continue
            cid = str(rec.get("case_id") or "")
            det = rec.get("details") or {}

            steps_slim: list[dict[str, Any]] = []
            total_s = round(float((rec.get("telemetry") or {}).get("total_s") or 0.0), 1)
            try:
                payload, _ = _build_run_case_payload(
                    run_dir=rdir, meta=meta, rec=rec, slot=f"r{idx}", embed_assets=False
                )
                raw_steps = payload.get("steps") or []
                if len(raw_steps) >= 2:
                    prev_t = 0.0
                    for st in raw_steps:
                        elapsed = float(st.get("elapsed_s") or 0.0)
                        dur = float(st.get("step_s") or 0.0)
                        if dur <= 0.0:
                            dur = max(0.3, elapsed - prev_t)
                        prev_t = max(prev_t, elapsed)
                        tcs = st.get("tool_calls") or []
                        summary_txt = (
                            tcs[0]["summary"]
                            if tcs
                            else (st.get("action_summary") or st.get("assistant_text") or st.get("phase") or "")
                        )
                        steps_slim.append(
                            {
                                "step": st.get("step"),
                                "phase": str(st.get("phase") or "Step"),
                                "kind": _step_kind(track, st),
                                "elapsed_s": round(elapsed, 1),
                                "dur_s": round(max(0.2, dur), 2),
                                "reasoning_tokens": int(st.get("reasoning_tokens") or 0),
                                "visible_tokens": int(st.get("visible_tokens") or 0),
                                "summary": str(summary_txt)[:160],
                                "ok": _step_kind(track, st) != "error",
                            }
                        )
                    if payload.get("total_s"):
                        total_s = round(float(payload["total_s"]), 1)
                    elif prev_t > 0:
                        total_s = round(prev_t, 1)
            except Exception:
                steps_slim = []

            if not steps_slim:
                steps_slim = _build_single_turn_segments(rec)
                if total_s <= 0.0:
                    total_s = round(sum(s["dur_s"] for s in steps_slim), 1)

            key = (track, cid)
            slot_obj = swimlane_cases.setdefault(
                key,
                {"track": track, "case_id": cid, "runs": []},
            )
            slot_obj["runs"].append(
                {
                    "run_idx": idx,
                    "label": label,
                    "hardware": str(meta.get("hardware_profile") or ""),
                    "status": str(rec.get("status") or ""),
                    "stop_reason": str(rec.get("stop_reason") or "completed"),
                    "checks_passed": int(rec.get("checks_passed") or 0),
                    "checks_total": int(rec.get("checks_total") or 0),
                    "total_s": total_s,
                    "steps": steps_slim,
                    "failure_reasons": (det.get("failure_reasons") or [])[:5],
                }
            )

            if track == "ruler":
                depth = int(det.get("target_tokens") or 0)
                if depth > 0:
                    ruler_by_depth.setdefault(depth, []).append(float(rec.get("score") or 0.0) * 100.0)
                smeta = det.get("sample_metadata") or {}
                positions: list[float] = []
                if isinstance(smeta.get("target_depths"), list):
                    positions = [float(p) for p in smeta["target_depths"]]
                elif isinstance(smeta.get("needle_depths"), list):
                    positions = [float(p) for p in smeta["needle_depths"]]
                elif isinstance(smeta.get("needle_depths"), dict):
                    positions = sorted(float(p) for p in smeta["needle_depths"].values())
                elif isinstance(smeta.get("needle_depth_frac"), (int, float)):
                    positions = [float(smeta["needle_depth_frac"])]
                if positions:
                    rmap = ruler_maps.setdefault(
                        cid,
                        {
                            "case_id": cid,
                            "task": str(det.get("task") or ""),
                            "target_tokens": depth,
                            "positions": positions,
                            "models": [],
                        },
                    )
                    rmap["models"].append(
                        {
                            "run_idx": idx,
                            "label": label,
                            "passed": bool(rec.get("passed")),
                            "score_pct": round(float(rec.get("score") or 0.0) * 100.0, 1),
                            "checks": f"{rec.get('checks_passed', 0)}/{rec.get('checks_total', 0)}",
                            "failure_reasons": (det.get("failure_reasons") or [])[:4],
                        }
                    )

            if track == "legal" and isinstance(det.get("checks"), dict):
                lobj = legal_contracts.setdefault(
                    cid,
                    {
                        "case_id": cid,
                        "contract_title": str(det.get("contract_title") or cid),
                        "estimated_tokens": int(det.get("estimated_tokens") or 0),
                        "models": [],
                    },
                )
                lobj["models"].append(
                    {
                        "run_idx": idx,
                        "label": label,
                        "passed": bool(rec.get("passed")),
                        "score_pct": round(float(rec.get("score") or 0.0) * 100.0, 1),
                        "presence_f1": det.get("presence_f1"),
                        "grounded_recall": det.get("grounded_recall"),
                        "abstention_accuracy": det.get("abstention_accuracy"),
                        "hallucinated_quotes": det.get("hallucinated_quotes", 0),
                        "checks": det.get("checks") or {},
                        "failure_reasons": det.get("failure_reasons") or [],
                    }
                )

        if ruler_by_depth:
            ruler_curves.append(
                {
                    "run_idx": idx,
                    "label": label,
                    "points": [
                        {"depth": d, "score_pct": round(sum(vs) / float(len(vs)), 1)}
                        for d, vs in sorted(ruler_by_depth.items())
                    ],
                }
            )

    _SWIM_PRIO = {
        "terminal_bench": 0,
        "webarena": 1,
        "agentdojo": 2,
        "bfcl": 3,
        "anchor": 4,
        "longbench_v2": 5,
        "gui_grounding": 6,
        "image_reading": 7,
        "oolong": 8,
        "reso_pipeline": 9,
        "web_workflow": 10,
        "git_workflow": 11,
        "agent": 12,
        "vision": 13,
        "legal": 14,
        "ruler": 15,
        "structured": 16,
        "longctx": 17,
    }
    ordered_swim = sorted(
        swimlane_cases.values(),
        key=lambda item: (
            _SWIM_PRIO.get(item["track"], 99),
            0 if len({r["status"] for r in item["runs"]}) > 1 else 1,
            -max((len(r["steps"]) for r in item["runs"]), default=0),
            item["case_id"],
        ),
    )

    is_v04 = bool(all_tracks_seen & _V04_TRACKS)

    return sanitize_obj(
        {
            "suite_era": "v0.4" if is_v04 else "legacy",
            "task_depth_weights": dict(TASK_DEPTH_WEIGHTS),
            "capability_pillars": {k: list(v) for k, v in CAPABILITY_PILLARS.items()},
            "capabilities": {
                "has_memory": has_memory,
                "has_perf": has_perf,
                "has_ruler": bool(ruler_curves or ruler_maps),
                "has_legal": bool(legal_contracts),
                "has_swimlane": bool(ordered_swim),
            },
            "runs": runs_out,
            "shared_meta": shared_meta
            or {"shared_cases": 0, "union_cases": 0, "shared_checks": 0, "union_checks": 0, "mismatched": False},
            "swimlane_cases": ordered_swim,
            "ruler": {
                "curves": ruler_curves,
                "maps": sorted(ruler_maps.values(), key=lambda m: (m["target_tokens"], m["case_id"])),
            },
            "legal": {
                "contracts": sorted(legal_contracts.values(), key=lambda c: c["case_id"]),
            },
        }
    )


_REPORT_HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>StackBench Report</title>
<style>
  :root {
    --bg: #0a0d13;
    --surface: #111620;
    --surface-2: #171e2c;
    --panel: #0d1119;
    --border: #222b3d;
    --border-soft: #192030;
    --text: #eef2f8;
    --muted: #8c96aa;
    --dim: #64748b;
    --blue: #38bdf8;
    --amber: #f59e0b;
    --green: #22c55e;
    --red: #ef4444;
    --purple: #a78bfa;
    --teal: #14b8a6;
    --magenta: #ec4899;
    --slate: #64748b;
    --mono: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
    --sans: -apple-system, BlinkMacSystemFont, "Inter", "Segoe UI", Roboto, sans-serif;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0;
    background: var(--bg);
    color: var(--text);
    font-family: var(--sans);
    font-size: 13.5px;
    line-height: 1.45;
    -webkit-font-smoothing: antialiased;
  }
  body.card-mode .topbar,
  body.card-mode .interactive-only { display: none !important; }
  body.card-mode .canvas-wrap { padding: 0; min-height: 100vh; align-items: stretch; }
  body.card-mode .stage {
    max-width: none !important;
    width: 100%;
    min-height: 100vh;
    border: none;
    border-radius: 0;
    padding: 24px 32px;
    background: var(--bg);
    display: flex;
    flex-direction: column;
  }
  .topbar {
    position: sticky;
    top: 0;
    z-index: 20;
    background: rgba(10, 13, 19, 0.94);
    backdrop-filter: blur(8px);
    border-bottom: 1px solid var(--border);
    padding: 9px 22px;
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 12px;
  }
  .brand-wrap { display: flex; align-items: center; gap: 8px; }
  .brand { font-weight: 600; font-size: 15px; letter-spacing: -0.01em; }
  .brand-ver {
    font-family: var(--mono);
    font-size: 11px;
    color: var(--muted);
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 4px;
    padding: 1px 6px;
  }
  .nav {
    display: flex;
    flex-wrap: wrap;
    gap: 2px;
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 3px;
  }
  .nav button {
    background: transparent;
    color: var(--muted);
    border: none;
    border-radius: 6px;
    padding: 6px 13px;
    font-size: 13px;
    font-weight: 500;
    cursor: pointer;
    white-space: nowrap;
  }
  .nav button:hover { color: var(--text); }
  .nav button.active {
    background: var(--surface-2);
    color: var(--text);
    box-shadow: inset 0 0 0 1px var(--border);
  }
  .nav button.hidden-tab { display: none; }
  .top-right { display: flex; flex-wrap: wrap; align-items: center; gap: 7px; }
  .ctrl-lbl { font-family: var(--mono); font-size: 11px; color: var(--dim); }
  select.sel {
    background: var(--surface);
    color: var(--text);
    border: 1px solid var(--border);
    border-radius: 6px;
    padding: 5px 9px;
    font-size: 12.5px;
    cursor: pointer;
    max-width: 100%;
  }
  .btn {
    background: var(--surface);
    color: var(--muted);
    border: 1px solid var(--border);
    border-radius: 6px;
    padding: 5px 10px;
    font-size: 12.5px;
    font-weight: 500;
    cursor: pointer;
    white-space: nowrap;
  }
  .btn:hover { color: var(--text); border-color: #364158; }
  .btn.active {
    background: rgba(56, 189, 248, 0.14);
    border-color: var(--blue);
    color: #e0f2fe;
  }
  .canvas-wrap { display: flex; justify-content: center; padding: 16px 22px 32px; }
  .stage { width: 100%; max-width: 1420px; }
  .stage.aspect-16x9 { max-width: 1280px; aspect-ratio: 16 / 9; overflow: auto; background: var(--surface); border: 1px solid var(--border); border-radius: 12px; padding: 20px; }
  .stage.aspect-1x1 { max-width: 780px; aspect-ratio: 1 / 1; overflow: auto; background: var(--surface); border: 1px solid var(--border); border-radius: 12px; padding: 20px; }
  .stage.aspect-4x5 { max-width: 700px; aspect-ratio: 4 / 5; overflow: auto; background: var(--surface); border: 1px solid var(--border); border-radius: 12px; padding: 20px; }
  .stage.aspect-9x16 { max-width: 460px; aspect-ratio: 9 / 16; overflow: auto; background: var(--surface); border: 1px solid var(--border); border-radius: 12px; padding: 16px; }
  .head-row {
    display: flex;
    justify-content: space-between;
    align-items: center;
    flex-wrap: wrap;
    gap: 12px;
    margin-bottom: 12px;
  }
  .title { font-size: 19px; font-weight: 600; margin: 0; letter-spacing: -0.015em; }
  .sub { font-family: var(--mono); font-size: 11.5px; color: var(--muted); margin-top: 2px; }
  .head-actions { display: flex; flex-wrap: wrap; align-items: center; gap: 8px; }
  .filter-pills, .seg {
    display: inline-flex;
    flex-wrap: wrap;
    gap: 2px;
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 7px;
    padding: 2px;
  }
  .seg { background: var(--panel); border-color: var(--border-soft); }
  .filter-pills button, .seg button {
    background: transparent;
    color: var(--muted);
    border: none;
    border-radius: 5px;
    padding: 4px 10px;
    font-size: 12px;
    font-weight: 500;
    cursor: pointer;
    white-space: nowrap;
  }
  .filter-pills button:hover, .seg button:hover { color: var(--text); }
  .filter-pills button.active { background: var(--surface-2); color: var(--text); }
  .seg button.active { background: rgba(56, 189, 248, 0.16); color: #e0f2fe; }
  .card {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 10px;
    overflow: hidden;
  }
  .panel {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 14px 16px;
  }
  .panel-title {
    font-size: 13.5px;
    font-weight: 600;
    margin: 0 0 10px 0;
    display: flex;
    justify-content: space-between;
    align-items: baseline;
    flex-wrap: wrap;
    gap: 8px;
  }
  .panel-sub { font-family: var(--mono); font-size: 11px; color: var(--muted); font-weight: 400; }
  .swatch { width: 9px; height: 9px; border-radius: 2.5px; display: inline-block; flex-shrink: 0; }
  .badge {
    font-family: var(--mono);
    font-size: 9.5px;
    padding: 1px 5px;
    border-radius: 4px;
    white-space: nowrap;
    flex-shrink: 0;
  }
  .badge-frontier { background: rgba(56, 189, 248, 0.16); color: #7dd3fc; border: 1px solid rgba(56, 189, 248, 0.35); }
  .badge-cap { background: rgba(239, 68, 68, 0.14); color: #fca5a5; border: 1px solid rgba(239, 68, 68, 0.28); }
  .banner {
    background: #141b29;
    border: 1px solid #26324a;
    border-radius: 8px;
    padding: 8px 12px;
    font-size: 12px;
    color: #cbd5e1;
    margin-bottom: 12px;
  }
  .empty-state {
    padding: 28px 20px;
    text-align: center;
    color: var(--muted);
    font-family: var(--mono);
    font-size: 12.5px;
  }

  /* Weight Drawer */
  .drawer {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 12px 14px;
    margin-bottom: 14px;
  }
  .drawer-head {
    display: flex;
    justify-content: space-between;
    align-items: center;
    flex-wrap: wrap;
    gap: 8px;
    margin-bottom: 10px;
  }
  .drawer-grid { display: grid; grid-template-columns: repeat(4, 1fr); gap: 8px; }
  @media (max-width: 1000px) { .drawer-grid { grid-template-columns: repeat(2, 1fr); } }
  @media (max-width: 580px) { .drawer-grid { grid-template-columns: 1fr; } }
  .tcard { background: var(--panel); border: 1px solid var(--border-soft); border-radius: 7px; padding: 8px 10px; }
  .tcard.off { opacity: 0.45; }
  .tcard-top { display: flex; justify-content: space-between; align-items: center; font-size: 12px; font-weight: 600; margin-bottom: 5px; gap: 6px; }
  .tcard-top label { display: flex; align-items: center; gap: 6px; cursor: pointer; }
  .tcard-top input { accent-color: var(--blue); margin: 0; }
  .tcard-pct { font-family: var(--mono); font-size: 11px; color: var(--blue); }
  .tcard.off .tcard-pct { color: var(--dim); }
  .tcard-slider { display: flex; align-items: center; gap: 8px; }
  .tcard-slider input[type="range"] { flex: 1; accent-color: var(--blue); height: 4px; }
  .tcard-raw { font-family: var(--mono); font-size: 10.5px; color: var(--muted); width: 30px; text-align: right; }
  .tcard-sub { font-family: var(--mono); font-size: 10px; color: var(--dim); margin-top: 3px; }

  /* Overview Visual Leaderboard */
  .table-wrap { overflow-x: auto; }
  table.vboard { width: 100%; border-collapse: collapse; font-size: 12.5px; }
  table.vboard th {
    padding: 10px 12px;
    text-align: left;
    font-family: var(--mono);
    font-size: 11px;
    font-weight: 500;
    color: var(--muted);
    border-bottom: 1px solid var(--border);
    cursor: pointer;
    user-select: none;
    white-space: nowrap;
    background: rgba(255, 255, 255, 0.015);
  }
  table.vboard th:hover { color: var(--text); }
  table.vboard th.sorted { color: var(--blue); }
  table.vboard th.dim-col, table.vboard td.dim-col { opacity: 0.35; }
  table.vboard td { padding: 11px 12px; border-bottom: 1px solid var(--border-soft); vertical-align: middle; }
  table.vboard tr.mrow { cursor: pointer; transition: background 0.1s; }
  table.vboard tr.mrow:hover { background: rgba(255, 255, 255, 0.028); }
  table.vboard tr.mrow.open { background: rgba(56, 189, 248, 0.06); }
  .m-title { font-weight: 600; font-size: 13px; display: flex; align-items: center; gap: 8px; }
  .m-sub { font-family: var(--mono); font-size: 10.5px; color: var(--dim); margin-top: 2px; padding-left: 17px; }
  .metric-cell { min-width: 122px; }
  .metric-top {
    display: flex;
    justify-content: space-between;
    align-items: baseline;
    font-family: var(--mono);
    font-size: 12px;
    margin-bottom: 5px;
    gap: 6px;
  }
  .metric-val { font-weight: 600; color: var(--text); }
  .metric-val.best { color: #4ade80; }
  .metric-note { font-size: 10.5px; color: var(--dim); }
  .delta-neg { color: #94a3b8; font-size: 10.5px; }
  .delta-big { color: #f87171; font-size: 10.5px; }
  .bar-bg { height: 7px; background: #171e2c; border-radius: 3.5px; overflow: hidden; }
  .bar-fg { height: 100%; border-radius: 3.5px; }
  .tok-stack { display: flex; height: 100%; width: 100%; }
  .pillar-strip { display: grid; grid-template-columns: repeat(4, 42px); gap: 6px; align-items: end; }
  .p-col { text-align: center; }
  .p-num { font-family: var(--mono); font-size: 10.5px; font-weight: 600; margin-bottom: 3px; }
  .p-bar-bg { height: 5px; background: #171e2c; border-radius: 2.5px; overflow: hidden; }
  .p-bar-fg { height: 100%; border-radius: 2.5px; }
  .p-lbl { font-family: var(--mono); font-size: 9px; color: var(--dim); margin-top: 2px; }
  .cell-pill {
    display: inline-block;
    min-width: 68px;
    padding: 4px 8px;
    border-radius: 6px;
    text-align: center;
    font-family: var(--mono);
    font-size: 11.5px;
    font-weight: 600;
    white-space: nowrap;
  }
  tr.detail-row td { background: var(--panel); padding: 12px 18px 14px; border-bottom: 1px solid var(--border); }
  .track-chips { display: grid; grid-template-columns: repeat(4, 1fr); gap: 8px; }
  @media (max-width: 900px) { .track-chips { grid-template-columns: repeat(2, 1fr); } }
  .tchip { background: var(--surface); border: 1px solid var(--border-soft); border-radius: 7px; padding: 7px 10px; font-family: var(--mono); font-size: 11px; }
  .tchip-top { display: flex; justify-content: space-between; font-weight: 600; color: var(--text); margin-bottom: 3px; }
  .tchip-sub { color: var(--dim); font-size: 10px; display: flex; justify-content: space-between; gap: 6px; }

  /* 2x2 Linked Tradeoffs */
  .legend-bar { display: flex; flex-wrap: wrap; gap: 6px; margin-bottom: 12px; }
  .lchip {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    padding: 4px 9px;
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 7px;
    font-size: 12px;
    cursor: pointer;
  }
  .lchip:hover, .lchip.active { border-color: var(--blue); background: rgba(56, 189, 248, 0.11); }
  .lchip.dim { opacity: 0.32; }
  .lchip .sc { font-family: var(--mono); font-size: 11px; color: var(--muted); }
  .grid-2 { display: grid; grid-template-columns: 1fr 1fr; gap: 14px; }
  @media (max-width: 960px) { .grid-2 { grid-template-columns: 1fr; } }
  .plot-card { background: var(--surface); border: 1px solid var(--border); border-radius: 10px; padding: 12px 14px 8px; }
  .plot-head { display: flex; justify-content: space-between; align-items: center; margin-bottom: 4px; gap: 8px; }
  .plot-title { font-weight: 600; font-size: 13.5px; }
  .plot-sub { font-family: var(--mono); font-size: 10.5px; color: var(--dim); }
  .mini-tog { display: inline-flex; gap: 2px; background: var(--panel); border: 1px solid var(--border-soft); border-radius: 5px; padding: 1px; }
  .mini-tog button { background: transparent; border: none; color: var(--dim); font-family: var(--mono); font-size: 10.5px; padding: 2px 7px; border-radius: 4px; cursor: pointer; }
  .mini-tog button.active { background: var(--surface-2); color: var(--text); }
  .focus-strip {
    margin-top: 12px;
    padding: 9px 14px;
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 8px;
    font-family: var(--mono);
    font-size: 11.5px;
    color: #cbd5e1;
    display: flex;
    flex-wrap: wrap;
    justify-content: space-between;
    gap: 10px;
  }

  /* Pareto Explorer */
  .control-strip {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 10px;
    padding: 8px 12px;
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 10px;
    margin-bottom: 14px;
  }
  .ctrl-right { display: flex; flex-wrap: wrap; align-items: center; gap: 8px; }
  .split { display: grid; grid-template-columns: minmax(0, 1fr) 330px; gap: 14px; align-items: start; }
  @media (max-width: 1080px) { .split { grid-template-columns: 1fr; } }
  .rail { background: var(--surface); border: 1px solid var(--border); border-radius: 10px; overflow: hidden; }
  .rail-head { padding: 10px 14px; border-bottom: 1px solid var(--border-soft); display: flex; justify-content: space-between; font-family: var(--mono); font-size: 11px; color: var(--muted); }
  .model-row { padding: 9px 14px; border-bottom: 1px solid var(--border-soft); cursor: pointer; }
  .model-row:last-child { border-bottom: none; }
  .model-row:hover { background: rgba(255, 255, 255, 0.03); }
  .model-row.selected { background: rgba(56, 189, 248, 0.08); }
  .mr-top { display: flex; justify-content: space-between; align-items: center; gap: 8px; }
  .mr-name { display: flex; align-items: center; gap: 7px; font-weight: 600; font-size: 12.5px; min-width: 0; }
  .mr-name span.txt { overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
  .mr-nums { font-family: var(--mono); text-align: right; white-space: nowrap; }
  .mr-score { font-weight: 700; font-size: 12.5px; }
  .mr-x { font-size: 11px; color: var(--muted); }
  .mr-sub { font-family: var(--mono); font-size: 10.5px; color: var(--dim); margin-top: 2px; display: flex; justify-content: space-between; gap: 6px; }
  .mr-detail { margin-top: 8px; padding-top: 8px; border-top: 1px dashed var(--border); font-family: var(--mono); font-size: 11px; color: #cbd5e1; display: grid; grid-template-columns: 1fr 1fr; gap: 4px 10px; }
  .mr-detail .k { color: var(--dim); }
  .chart-foot { display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 8px; margin-top: 8px; padding-top: 8px; border-top: 1px solid var(--border-soft); font-family: var(--mono); font-size: 11px; color: var(--muted); }

  /* Pillars, Perf, Swimlane, RULER, Legal */
  .bar-item { margin-bottom: 11px; }
  .bar-item:last-child { margin-bottom: 0; }
  .bar-head { display: flex; justify-content: space-between; align-items: baseline; gap: 10px; margin-bottom: 4px; font-size: 12px; }
  .bar-lbl { color: #dbe4f0; display: flex; align-items: center; gap: 6px; flex-wrap: wrap; }
  .bar-val { font-family: var(--mono); font-weight: 600; color: var(--text); white-space: nowrap; }
  .bar-outer { width: 100%; height: 9px; background: #161b26; border-radius: 4px; overflow: hidden; }
  .bar-inner { height: 100%; border-radius: 4px; }
  .sub-chips { display: flex; flex-wrap: wrap; gap: 5px; margin-top: 4px; }
  .sub-chip { font-family: var(--mono); font-size: 10.5px; color: var(--muted); background: #131926; border: 1px solid var(--border-soft); border-radius: 4px; padding: 1px 6px; }
  .sub-chip strong { color: #cbd5e1; }
  .stop-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); gap: 10px; }
  .stop-card { background: var(--panel); border: 1px solid var(--border-soft); border-radius: 7px; padding: 9px 11px; }
  .hw-group-hdr { font-family: var(--mono); font-size: 11px; color: var(--blue); border-bottom: 1px solid #1e2536; padding-bottom: 3px; margin: 10px 0 8px; }
  .hw-group-hdr:first-of-type { margin-top: 2px; }
  .legend { display: flex; flex-wrap: wrap; gap: 12px; font-family: var(--mono); font-size: 11.5px; color: var(--muted); margin-bottom: 12px; }
  .dot-lbl { display: inline-flex; align-items: center; gap: 6px; }
  .swim-row { margin-bottom: 14px; }
  .swim-head { display: flex; justify-content: space-between; align-items: baseline; margin-bottom: 5px; gap: 10px; flex-wrap: wrap; }
  .swim-bar { height: 26px; background: #161b26; border: 1px solid var(--border); border-radius: 6px; display: flex; overflow: hidden; position: relative; }
  .seg-block { height: 100%; border-right: 1px solid rgba(9, 11, 16, 0.75); cursor: pointer; min-width: 3px; }
  .seg-block:hover { opacity: 0.85; outline: 1px solid #fff; z-index: 2; }
  .seg-prefill { background: var(--slate); }
  .seg-read { background: var(--blue); }
  .seg-edit { background: var(--amber); }
  .seg-test { background: var(--green); }
  .seg-error { background: var(--red); }
  .seg-summary { background: var(--purple); }
  .playhead { position: absolute; top: 0; bottom: 0; width: 2px; background: #fff; pointer-events: none; }
  .inspector {
    margin-top: 12px;
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 11px 14px;
    font-family: var(--mono);
    font-size: 12px;
    color: #cbd5e1;
    white-space: pre-wrap;
    word-break: break-word;
  }
  .depth-bar-wrap { position: relative; height: 24px; background: #161b26; border: 1px solid var(--border); border-radius: 5px; margin: 5px 0 8px; }
  .depth-pin { position: absolute; top: 3px; width: 9px; height: 16px; border-radius: 3px; transform: translateX(-50%); }
  .cuad-grid { display: grid; grid-template-columns: repeat(auto-fill, minmax(195px, 1fr)); gap: 6px; }
  .cuad-tile { padding: 7px 9px; border-radius: 6px; border: 1px solid var(--border); font-size: 12px; cursor: pointer; display: flex; justify-content: space-between; align-items: center; gap: 8px; background: var(--panel); }
  .cuad-tile.selected { outline: 2px solid var(--blue); }
  .tag { font-family: var(--mono); font-size: 10.5px; padding: 2px 6px; border-radius: 4px; white-space: nowrap; }
  .tag-pass { background: rgba(34, 197, 94, 0.16); color: var(--green); }
  .tag-fail { background: rgba(239, 68, 68, 0.16); color: var(--red); }
  .tag-fp { background: rgba(236, 72, 153, 0.18); color: var(--magenta); }
</style>
</head>
<body>
<div class="topbar">
  <div class="brand-wrap">
    <div class="brand">StackBench Report</div>
    <span class="brand-ver" id="suiteBadge"></span>
  </div>
  <div class="nav" id="viewTabs">
    <button data-view="overview">Overview</button>
    <button data-view="tradeoffs">Tradeoffs</button>
    <button data-view="pareto">Pareto</button>
    <button data-view="swimlane">Swimlane</button>
    <button data-view="contention">Perf</button>
    <button data-view="ruler">RULER</button>
    <button data-view="legal">CUAD</button>
  </div>
  <div class="top-right">
    <span class="ctrl-lbl">Score:</span>
    <select class="sel" id="presetSel"></select>
    <button class="btn" id="btnTune">Tune Tracks</button>
    <select class="sel" id="aspectSel" title="Card framing">
      <option value="full">Fluid</option>
      <option value="16x9">16:9</option>
      <option value="1x1">1:1</option>
      <option value="4x5">4:5</option>
      <option value="9x16">9:16</option>
    </select>
  </div>
</div>

<div class="canvas-wrap">
  <div class="stage" id="stage"></div>
</div>

<script>
const DATA = __PAYLOAD_JSON__;
const COLORS = ['#38bdf8', '#22c55e', '#f59e0b', '#a78bfa', '#ec4899', '#14b8a6', '#f97316', '#eab308', '#94a3b8'];

const TRACK_LABELS = {
  anchor: 'Polyglot',
  terminal_bench: 'Terminal-Bench',
  longbench_v2: 'LongBench v2',
  oolong: 'OOLONG',
  agentdojo: 'AgentDojo',
  bfcl: 'BFCL v4',
  webarena: 'WebArena',
  gui_grounding: 'GUI Ground',
  image_reading: 'ChartQAPro',
  reso_pipeline: 'RESO Pipeline',
  git_workflow: 'Git Merge',
  agent: 'Agent Suite',
  ruler: 'RULER',
  legal: 'CUAD Legal',
  structured: 'Structured',
  vision: 'Vision',
  web_workflow: 'Web Workflow',
  longctx: 'LongCtx',
};

const TRACK_TIERS = {
  terminal_bench: 'Multi-step CLI / Docker',
  anchor: '40-ex 4-lang coding',
  webarena: 'Live browser workflows',
  longbench_v2: 'Long-doc reasoning',
  bfcl: 'Multi-turn tool state',
  agentdojo: 'Tools + injection defense',
  image_reading: 'Single-shot chart reading',
  gui_grounding: 'Single-click bbox',
  oolong: 'Full-context counting',
  reso_pipeline: 'Multi-milestone pipeline',
  git_workflow: '3-way merge conflict',
  agent: 'Multi-turn agent suite',
  ruler: 'Context depth stress',
  legal: 'Full-contract CUAD audit',
  structured: 'Structured JSON tasks',
  vision: 'Multimodal vision checks',
  web_workflow: 'Live browser workflow',
  longctx: 'Long-context probes',
};

const PILLAR_META = [
  { key: 'coding', label: 'Coding', short: 'Code', desc: 'Polyglot + Terminal-Bench' },
  { key: 'data_ctx', label: 'Data & Ctx', short: 'Data', desc: 'LongBench v2' },
  { key: 'agent', label: 'Agent', short: 'Agent', desc: 'AgentDojo + BFCL v4' },
  { key: 'vision_gui', label: 'Vision & GUI', short: 'Vis', desc: 'WebArena + GUI Grounding + ChartQAPro' },
];

const V04_TRACK_ORDER = ['terminal_bench', 'anchor', 'webarena', 'longbench_v2', 'bfcl', 'agentdojo', 'image_reading', 'gui_grounding', 'oolong'];
const LEGACY_TRACK_ORDER = ['reso_pipeline', 'git_workflow', 'anchor', 'agent', 'ruler', 'legal', 'structured', 'vision', 'web_workflow', 'longctx'];

const CAPS = DATA.capabilities || {};
const IS_V04 = DATA.suite_era === 'v0.4';
const TASK_DEPTH_W = DATA.task_depth_weights || {
  terminal_bench: 20, anchor: 20, webarena: 15, longbench_v2: 15,
  bfcl: 10, agentdojo: 10, image_reading: 5, gui_grounding: 5, oolong: 5,
};
const CAP_PILLARS = DATA.capability_pillars || {
  coding: ['anchor', 'terminal_bench', 'reso_pipeline', 'git_workflow'],
  data_ctx: ['longbench_v2', 'oolong', 'structured', 'ruler', 'legal', 'longctx'],
  agent: ['agentdojo', 'bfcl', 'agent'],
  vision_gui: ['webarena', 'gui_grounding', 'image_reading', 'vision', 'web_workflow'],
};

const params = new URLSearchParams(window.location.search);
const IS_CARD = params.get('card') === '1';
if (IS_CARD) document.body.classList.add('card-mode');

const PARETO_CARD_X = {
  memory: 'memory',
  case_time: 'case_time',
  comp_tokens: 'comp_tokens',
  total_tokens: 'total_tokens',
};

let rawView = params.get('view') || 'overview';
if (rawView === 'heatmap') rawView = 'overview';
let activeView = rawView;
let activeAspect = (params.get('aspect') || 'full').replace(':', 'x');

let scoreScope = params.get('scope') === 'shared' ? 'shared' : 'all';
let overviewMode = 'summary'; // 'summary' | 'tracks'
let sortCol = 'score';
let sortAsc = false;
let openRowIdx = null;
let ramCap = 'all';
let hwFilter = 'all';
let pinnedIdx = null;
let timeMode = 'sum';
let tokMode = 'comp';
let paretoX = params.get('x') || (PARETO_CARD_X[activeView] || (CAPS.has_memory ? 'memory' : 'eval'));
let paretoScale = params.get('pscale') || 'auto';
let showFrontier = true;
let weightDrawerOpen = false;
let activePreset = IS_V04 ? 'task_depth' : 'equal_pillars';
let trackWeights = {};
let swimCaseIdx = 0;
let swimTrackFilter = 'all';
let swimTimer = null;
let swimClock = 0;
let legalContractIdx = 0;
let legalModelIdx = 0;
let legalSelectedCat = null;

const esc = s => String(s ?? '').replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;');
const trackLabel = t => TRACK_LABELS[t] || t;

function allPresentTracks() {
  const runs = DATA.runs || [];
  const baseOrder = IS_V04 ? V04_TRACK_ORDER : LEGACY_TRACK_ORDER;
  const seen = new Set();
  runs.forEach(r => {
    Object.entries(r.tracks || {}).forEach(([t, g]) => {
      if (t !== 'perf' && g && Number(g.checks_total || 0) > 0) seen.add(t);
    });
  });
  const extras = [...seen].filter(t => !baseOrder.includes(t)).sort();
  return [...baseOrder.filter(t => seen.has(t)), ...extras];
}

function pillarOfTrack(t) {
  for (const pm of PILLAR_META) {
    if ((CAP_PILLARS[pm.key] || []).includes(t)) return pm.label;
  }
  return 'Other';
}

function presetList() {
  const list = [];
  if (IS_V04) {
    list.push({ key: 'task_depth', label: 'Task-Depth' });
    list.push({ key: 'heavy_eng', label: 'Heavy Eng' });
  }
  list.push({ key: 'equal_pillars', label: '4-Pillar Avg' });
  list.push({ key: 'equal_tracks', label: 'Equal Tracks' });
  list.push({ key: 'text_code', label: 'Text & Code (3P)' });
  list.push({ key: 'coding', label: 'Coding' });
  list.push({ key: 'agent', label: 'Agent' });
  list.push({ key: 'vision_gui', label: 'Vision & GUI' });
  return list;
}

function presetLabel(key) {
  if (key === 'custom') return 'Custom';
  const found = presetList().find(p => p.key === key);
  return found ? found.label : 'Weighted';
}

function computePresetWeights(key) {
  const tracks = allPresentTracks();
  const out = {};
  if (key === 'task_depth') {
    tracks.forEach(t => { out[t] = Number(TASK_DEPTH_W[t] ?? 10); });
    return out;
  }
  if (key === 'heavy_eng') {
    const hw = {
      terminal_bench: 25, anchor: 20, webarena: 15, longbench_v2: 15,
      bfcl: 10, agentdojo: 10, image_reading: 2.5, gui_grounding: 2.5, oolong: 5,
    };
    tracks.forEach(t => { out[t] = Number(hw[t] ?? 10); });
    return out;
  }
  if (key === 'equal_tracks') {
    tracks.forEach(t => { out[t] = 10; });
    return out;
  }
  if (key === 'equal_pillars' || key === 'text_code') {
    const pKeys = key === 'text_code' ? ['coding', 'data_ctx', 'agent'] : ['coding', 'data_ctx', 'agent', 'vision_gui'];
    tracks.forEach(t => { out[t] = 0; });
    const activePillars = pKeys.filter(pk => tracks.some(t => (CAP_PILLARS[pk] || []).includes(t)));
    const pShare = activePillars.length > 0 ? 100 / activePillars.length : 0;
    activePillars.forEach(pk => {
      const members = tracks.filter(t => (CAP_PILLARS[pk] || []).includes(t));
      const each = pShare / Math.max(1, members.length);
      members.forEach(t => { out[t] = Number(each.toFixed(2)); });
    });
    return out;
  }
  if (CAP_PILLARS[key]) {
    const members = new Set(CAP_PILLARS[key] || []);
    tracks.forEach(t => { out[t] = members.has(t) ? 10 : 0; });
    return out;
  }
  tracks.forEach(t => { out[t] = 10; });
  return out;
}

function applyWeightPreset(key) {
  activePreset = key;
  const wmap = computePresetWeights(key);
  allPresentTracks().forEach(t => {
    const v = Number(wmap[t] ?? 0);
    trackWeights[t] = { enabled: v > 0, weight: v > 0 ? v : 10 };
  });
}

(function initWeights() {
  const urlPreset = params.get('preset');
  const urlY = params.get('y');
  const urlW = params.get('w');
  if (urlPreset && presetList().some(p => p.key === urlPreset)) {
    applyWeightPreset(urlPreset);
  } else if (urlY && urlY !== 'weighted') {
    const yMap = {
      four_pillar: 'equal_pillars',
      text_code: 'text_code',
      coding: 'coding',
      data_ctx: 'data_ctx',
      agent: 'agent',
      vision_gui: 'vision_gui',
      task_depth: 'task_depth',
    };
    applyWeightPreset(yMap[urlY] || (IS_V04 ? 'task_depth' : 'equal_pillars'));
  } else {
    applyWeightPreset(IS_V04 ? 'task_depth' : 'equal_pillars');
  }
  if (urlW) {
    activePreset = 'custom';
    allPresentTracks().forEach(t => { trackWeights[t] = { enabled: false, weight: 10 }; });
    urlW.split(',').forEach(part => {
      const [k, raw] = part.split(':');
      const v = parseFloat(raw);
      if (trackWeights[k] && !Number.isNaN(v) && v >= 0) {
        trackWeights[k] = { enabled: v > 0, weight: v > 0 ? v : 10 };
      }
    });
  }
})();

function normalizedTrackWeights() {
  const tracks = allPresentTracks();
  const eff = {};
  let sum = 0;
  let activeCount = 0;
  tracks.forEach(t => {
    const st = trackWeights[t] || { enabled: true, weight: 10 };
    const v = st.enabled ? Math.max(0, Number(st.weight) || 0) : 0;
    eff[t] = v;
    sum += v;
    if (v > 0) activeCount += 1;
  });
  const norm = {};
  tracks.forEach(t => { norm[t] = sum > 0 ? eff[t] / sum : 0; });
  return { tracks, norm, sum, activeCount };
}

function activeScoreTitle() {
  const { activeCount } = normalizedTrackWeights();
  return activePreset === 'custom' ? `Custom (${activeCount}T)` : presetLabel(activePreset);
}

function compactTag(run) {
  let s = String(run.label || run.model || '').trim();
  s = s.replace(/^[^/]+\//, '');
  s = s.replace(/@[0-9a-f]{6,12}/gi, '');
  s = s.replace(/-One-DGX-Spark/gi, '');
  s = s.replace(/-EXL3-v\d+-/gi, ' ');
  s = s.replace(/-1214\b/g, '');
  s = s.replace(/-Preview\b/gi, '');
  s = s.replace(/-Instruct\b/gi, '');
  s = s.replace(/-MLX-/g, ' ');
  s = s.replace(/-mtp\b/gi, '');
  s = s.replace(/DeepSeek-V(\d+\.\d+)-Flash/i, 'DS-$1');
  s = s.replace(/NemoChonk-Flash-(\d+B)-A\d+B/i, 'NC-$1');
  s = s.replace(/NemoChonk-Nano-\d+B-A\d+B/i, 'NC-Nano');
  s = s.replace(/Muse-Glimmer-1\.5-(\d+B)/i, 'Glimmer-$1');
  s = s.replace(/Qwen(\d+\.\d+)-Flash-Next/i, 'Qwen$1-Next');
  s = s.replace(/\s*\(fp8-mxfp4-native\)/i, ' Full');
  s = s.replace(/\s*\(exl3-([0-9.]+bpw)\)/i, ' $1');
  s = s.replace(/-oQ4([a-z])\b/i, ' oQ4$1');
  s = s.replace(/-fp8\b/i, ' fp8');
  const q = String(run.quant || '').trim();
  if (q && q !== 'unspecified') {
    const qShort = q
      .replace(/^exl3-/i, '')
      .replace(/-block-imatrix/i, '')
      .replace(/bf16-mxfp4-native/i, '')
      .replace(/fp8-mxfp4-native/i, '');
    if (qShort && !s.toLowerCase().includes(qShort.toLowerCase()) && !s.toLowerCase().includes('full')) {
      s = `${s} ${qShort}`;
    }
  }
  s = s.replace(/\s+/g, ' ').trim();
  return s.length > 20 ? s.slice(0, 19) + '…' : s;
}

function shortModelLabel(run) {
  let s = String(run.label || run.model || '').trim();
  s = s.replace(/@[0-9a-f]{6,12}/gi, '');
  s = s.replace(/-One-DGX-Spark/gi, '');
  s = s.replace(/-EXL3-v\d+-/gi, ' ');
  s = s.replace(/-1214\b/g, '');
  s = s.replace(/-Preview\b/gi, '');
  s = s.replace(/-MLX-/g, ' ');
  s = s.replace(/-mtp\b/gi, '');
  s = s.replace(/\s*\(fp8-mxfp4-native\)/i, ' Full');
  s = s.replace(/\s*\(exl3-([0-9.]+bpw)\)/i, ' $1');
  const q = String(run.quant || '').trim();
  if (q && q !== 'unspecified') {
    const qShort = q.replace(/^exl3-/i, '').replace(/-block-imatrix/i, '');
    if (qShort && !s.toLowerCase().includes(qShort.toLowerCase()) && !s.toLowerCase().includes('full')) {
      s = `${s} (${qShort})`;
    }
  }
  s = s.replace(/\s+/g, ' ').trim();
  return s.length > 34 ? s.slice(0, 32) + '..' : s;
}

function runView(r) {
  if (scoreScope === 'shared' && r.shared_overall) {
    return {
      overall: r.shared_overall,
      tracks: r.shared_tracks || {},
      pillars: r.shared_pillars || {},
      composites: r.shared_composites || {},
      case_times_by_track: r.shared_case_times_by_track || {},
    };
  }
  return {
    overall: r.overall || {},
    tracks: r.tracks || {},
    pillars: r.pillars || {},
    composites: r.composites || {},
    case_times_by_track: r.case_times_by_track || {},
  };
}

function capStopCount(r) {
  return Object.entries(r.stop_reasons || {})
    .filter(([k]) => k !== 'completed')
    .reduce((acc, [, v]) => acc + Number(v || 0), 0);
}

function formatStopSummary(r) {
  const parts = Object.entries(r.stop_reasons || {})
    .filter(([k, v]) => k !== 'completed' && Number(v) > 0)
    .sort((a, b) => b[1] - a[1])
    .map(([k, v]) => `${k}: ${v}`);
  return parts.length ? parts.join(', ') : 'none';
}

function rowMetrics(r, idx) {
  const rv = runView(r);
  const { tracks, norm, sum } = normalizedTrackWeights();
  let num = 0, den = 0;
  let caseS = 0, comp = 0, prompt = 0, reason = 0, cp = 0, ct = 0;
  const times = [];
  const ctMap = rv.case_times_by_track || {};
  tracks.forEach(t => {
    const w = norm[t];
    if (w <= 0) return;
    const g = (rv.tracks || {})[t];
    if (!g || Number(g.checks_total || 0) <= 0) return;
    const rate = typeof g.checks_pass_rate === 'number' ? g.checks_pass_rate : (g.checks_passed / g.checks_total);
    num += 100 * rate * w;
    den += w;
    caseS += Number(g.total_case_s || 0);
    comp += Number(g.total_completion_tokens || 0);
    prompt += Number(g.total_prompt_tokens || 0);
    reason += Number(g.total_reasoning_tokens || 0);
    cp += Number(g.checks_passed || 0);
    ct += Number(g.checks_total || 0);
    (ctMap[t] || []).forEach(v => { if (typeof v === 'number' && v > 0) times.push(v); });
  });
  times.sort((a, b) => a - b);
  let med = null;
  if (times.length > 0) {
    const mid = Math.floor(times.length / 2);
    med = times.length % 2 === 1 ? times[mid] : (times[mid - 1] + times[mid]) / 2;
  } else if (typeof (rv.overall || {}).median_case_s === 'number') {
    med = rv.overall.median_case_s;
  }
  const wgb = typeof r.weights_gb === 'number' && r.weights_gb > 0 ? r.weights_gb : null;
  const pgb = typeof r.peak_memory_gb === 'number' && r.peak_memory_gb > 0 ? r.peak_memory_gb : null;
  const ps = r.perf_summary || {};
  return {
    idx,
    r,
    rv,
    color: COLORS[idx % COLORS.length],
    tag: compactTag(r),
    short: shortModelLabel(r),
    score: (sum > 0 && den > 0) ? num / den : null,
    wgb,
    pgb,
    memVal: wgb ?? pgb,
    caseS,
    med: med ?? 0,
    comp,
    prompt,
    total: comp + prompt,
    reasonPct: comp > 0 ? (100 * reason) / comp : Number((rv.overall || {}).reasoning_token_ratio || 0) * 100,
    tps: typeof (rv.overall || {}).median_decode_tok_s === 'number' ? rv.overall.median_decode_tok_s : 0,
    c1: typeof ps.c1_decode_tok_s === 'number' ? ps.c1_decode_tok_s : null,
    depth: typeof ps.depth_decode_tok_s === 'number' ? ps.depth_decode_tok_s : null,
    c4: typeof ps.c4_aggregate_tok_s === 'number' ? ps.c4_aggregate_tok_s : null,
    ttft: typeof ps.c1_ttft_s === 'number' ? ps.c1_ttft_s : (typeof (rv.overall || {}).median_ttft_s === 'number' ? rv.overall.median_ttft_s : 0),
    tpc: cp > 0 ? comp / cp : null,
    checksPassed: cp,
    checksTotal: ct,
    stops: capStopCount(r),
  };
}

const fmtDur = s => s >= 3600 ? `${(s / 3600).toFixed(1)}h` : (s >= 120 ? `${(s / 60).toFixed(0)}m` : `${s.toFixed(s >= 10 ? 0 : 1)}s`);
const fmtDurTick = (s, maxS) => maxS >= 3600 ? `${(s / 3600).toFixed(maxS >= 36000 ? 0 : 1)}h` : (maxS >= 120 ? `${Math.round(s / 60)}m` : `${Math.round(s)}s`);
const fmtTok = n => n >= 1e6 ? `${(n / 1e6).toFixed(n >= 10e6 ? 1 : 2)}M` : (n >= 1e3 ? `${(n / 1e3).toFixed(n >= 100e3 ? 0 : 1)}k` : `${Math.round(n)}`);
const fmtTokTick = (n, maxN) => maxN >= 1e6 ? `${(n / 1e6).toFixed(maxN >= 10e6 ? 0 : 1)}M` : (maxN >= 1e3 ? `${Math.round(n / 1e3)}k` : `${Math.round(n)}`);

function scoreColor(v) {
  if (IS_V04) {
    if (v >= 75) return '#4ade80';
    if (v >= 60) return '#38bdf8';
    if (v >= 45) return '#fbbf24';
    return '#f87171';
  }
  if (v >= 90) return '#4ade80';
  if (v >= 75) return '#38bdf8';
  if (v >= 55) return '#fbbf24';
  return '#f87171';
}

function heatStyle(pct) {
  if (pct === null || pct === undefined) return 'background:#161b26;color:#64748b;';
  if (IS_V04) {
    if (pct >= 75) return 'background:rgba(34,197,94,0.20);color:#4ade80;';
    if (pct >= 60) return 'background:rgba(56,189,248,0.18);color:#7dd3fc;';
    if (pct >= 45) return 'background:rgba(245,158,11,0.18);color:#fbbf24;';
    return 'background:rgba(239,68,68,0.20);color:#f87171;';
  }
  if (pct >= 90) return 'background:rgba(34,197,94,0.20);color:#4ade80;';
  if (pct >= 75) return 'background:rgba(56,189,248,0.18);color:#7dd3fc;';
  if (pct >= 55) return 'background:rgba(245,158,11,0.18);color:#fbbf24;';
  return 'background:rgba(239,68,68,0.20);color:#f87171;';
}

function uniqueHardware() {
  return [...new Set((DATA.runs || []).map(r => r.hardware_profile || 'unspecified'))];
}

function perfCoverageCount() {
  return (DATA.runs || []).filter(r => {
    const p = r.perf || {};
    return (p.decode && p.decode.length) || (p.prefill && p.prefill.length) || (p.overlap && p.overlap.length) || (p.sessions && p.sessions.length);
  }).length;
}

function filteredMetrics() {
  const all = (DATA.runs || []).map((r, idx) => rowMetrics(r, idx));
  let out = all;
  if (hwFilter !== 'all') out = out.filter(m => m.r.hardware_profile === hwFilter);
  if (ramCap !== 'all') {
    const lim = Number(ramCap);
    out = out.filter(m => m.memVal !== null && m.memVal <= lim);
  }
  return out;
}

function ramTierOptions() {
  const vals = (DATA.runs || []).map(r => (typeof r.weights_gb === 'number' && r.weights_gb > 0 ? r.weights_gb : null)).filter(v => v !== null);
  if (vals.length < 2) return [];
  const minW = Math.min(...vals), maxW = Math.max(...vals);
  if (maxW <= minW * 1.2) return [];
  const candidates = [32, 64, 128, 256, 480].filter(t => t >= minW && t < maxW * 1.15);
  const useful = candidates.filter(t => {
    const cnt = vals.filter(v => v <= t).length;
    return cnt > 0 && cnt < vals.length;
  });
  return useful.slice(0, 4);
}

function renderFilterBar() {
  const tiers = ramTierOptions();
  const sm = DATA.shared_meta || { shared_cases: 0, shared_checks: 0, mismatched: false };
  const showShared = sm.mismatched && (DATA.runs || []).length >= 2 && Number(sm.shared_cases || 0) > 0;
  const hws = uniqueHardware();
  const parts = [];
  if (tiers.length) {
    const btns = [['all', 'All Weights'], ...tiers.map(t => [String(t), `≤ ${t} GB`])]
      .map(([k, lbl]) => `<button class="${ramCap === k ? 'active' : ''}" data-ram="${k}">${lbl}</button>`)
      .join('');
    parts.push(`<div class="filter-pills">${btns}</div>`);
  }
  if (hws.length > 1) {
    const opts = ['all', ...hws].map(h => `<option value="${esc(h)}" ${hwFilter === h ? 'selected' : ''}>${h === 'all' ? 'All Hardware' : h.split('(')[0].trim()}</option>`).join('');
    parts.push(`<select class="sel" id="hwSel">${opts}</select>`);
  }
  if (showShared) {
    const scLbl = Number(sm.shared_checks || 0) > 0 ? `${sm.shared_checks} shared` : `${sm.shared_cases} shared`;
    parts.push(`<button class="btn ${scoreScope === 'shared' ? 'active' : ''}" id="btnScopeShared">Shared Only (${scLbl}): ${scoreScope === 'shared' ? 'ON' : 'OFF'}</button>`);
  }
  return parts.length ? `<div class="head-actions interactive-only">${parts.join('')}</div>` : '';
}

function renderWeightDrawer() {
  if (!weightDrawerOpen) return '';
  const { tracks, norm } = normalizedTrackWeights();
  const cards = tracks.map(t => {
    const st = trackWeights[t] || { enabled: true, weight: 10 };
    const pctStr = (norm[t] * 100).toFixed(1).replace(/\.0$/, '');
    const rawStr = Number(st.weight).toFixed(1).replace(/\.0$/, '');
    return `<div class="tcard ${st.enabled ? '' : 'off'}">
      <div class="tcard-top">
        <label><input type="checkbox" data-toggle-track="${esc(t)}" ${st.enabled ? 'checked' : ''} /><span>${esc(trackLabel(t))}</span></label>
        <span class="tcard-pct" data-pct-for="${esc(t)}">${st.enabled ? pctStr + '%' : 'OFF'}</span>
      </div>
      <div class="tcard-slider">
        <input type="range" min="1" max="50" step="0.5" value="${st.weight}" data-slide-track="${esc(t)}" ${st.enabled ? '' : 'disabled'} />
        <span class="tcard-raw" data-raw-for="${esc(t)}">${rawStr}</span>
      </div>
      <div class="tcard-sub">${esc(pillarOfTrack(t))} · ${esc(TRACK_TIERS[t] || '')}</div>
    </div>`;
  }).join('');
  return `<div class="drawer interactive-only">
    <div class="drawer-head">
      <span class="sub">Toggle any track on/off or drag its relative weight (auto-normalized to 100%).</span>
      <div style="display:flex;gap:6px;">
        <button class="btn" id="btnWeightsAllOn">All On</button>
        <button class="btn" id="btnWeightsCopyUrl">Copy Share URL</button>
      </div>
    </div>
    <div class="drawer-grid">${cards}</div>
  </div>`;
}

function tightYBounds(vals) {
  if (!vals.length) return { minY: 0, maxY: 100, ticks: [0, 50, 100] };
  const lo = Math.min(...vals), hi = Math.max(...vals);
  let minY = Math.max(0, Math.floor((lo - 2.5) / 5) * 5);
  let maxY = Math.min(100, Math.ceil((hi + 2.5) / 5) * 5);
  if (maxY - minY < 15) {
    minY = Math.max(0, minY - 5);
    maxY = Math.min(100, maxY + 5);
  }
  const step = (maxY - minY) <= 30 ? 5 : 10;
  const ticks = [];
  for (let v = minY; v <= maxY; v += step) ticks.push(v);
  if (ticks[ticks.length - 1] !== maxY) ticks.push(maxY);
  return { minY, maxY, ticks };
}

function placeDirectLabels(nodes, minX, maxX, minY, maxY, compact) {
  const placed = [];
  const area = (a, b) => Math.max(0, Math.min(a.x2, b.x2) - Math.max(a.x1, b.x1)) * Math.max(0, Math.min(a.y2, b.y2) - Math.max(a.y1, b.y1));
  const sorted = [...nodes].sort((a, b) => b.yVal - a.yVal || a.cx - b.cx);
  for (const n of sorted) {
    const lbl = n.tag;
    const estW = compact
      ? Math.min(148, Math.max(66, lbl.length * 6.6 + 10))
      : Math.min(230, Math.max(105, lbl.length * 7.4 + 18));
    const estH = compact ? 16 : 28;
    const r = (n.rad || 7) + 4;
    const cands = [
      { x1: n.cx - estW / 2, y1: n.cy - r - estH - 2, anchor: 'middle' },
      { x1: n.cx + r + 3, y1: n.cy - estH / 2, anchor: 'start' },
      { x1: n.cx - r - estW - 3, y1: n.cy - estH / 2, anchor: 'end' },
      { x1: n.cx - estW / 2, y1: n.cy + r + 3, anchor: 'middle' },
      { x1: n.cx - estW + r, y1: n.cy - r - estH - 2, anchor: 'end' },
      { x1: n.cx - r, y1: n.cy - r - estH - 2, anchor: 'start' },
      { x1: n.cx - estW + r, y1: n.cy + r + 3, anchor: 'end' },
      { x1: n.cx - r, y1: n.cy + r + 3, anchor: 'start' },
      { x1: n.cx + r + 3, y1: n.cy - r - estH, anchor: 'start' },
      { x1: n.cx - r - estW - 3, y1: n.cy - r - estH, anchor: 'end' },
      { x1: n.cx + r + 3, y1: n.cy + r, anchor: 'start' },
      { x1: n.cx - r - estW - 3, y1: n.cy + r, anchor: 'end' },
    ];
    let best = null, bestPen = Infinity;
    for (const c of cands) {
      let x1 = c.x1, x2 = x1 + estW, y1 = c.y1, y2 = y1 + estH;
      if (x1 < minX) { x2 += minX - x1; x1 = minX; }
      if (x2 > maxX) { x1 -= x2 - maxX; x2 = maxX; }
      if (y1 < minY || y2 > maxY) continue;
      const box = { x1: x1 - 3, y1: y1 - 2, x2: x2 + 3, y2: y2 + 2 };
      const np = nodes.reduce((acc, o) => acc + area(box, {
        x1: o.cx - (o.rad || 7) - 3, x2: o.cx + (o.rad || 7) + 3,
        y1: o.cy - (o.rad || 7) - 3, y2: o.cy + (o.rad || 7) + 3,
      }) * 4, 0);
      const lp = placed.reduce((acc, p) => acc + area(box, p.box) * 3, 0);
      const lx = c.anchor === 'start' ? x1 : (c.anchor === 'end' ? x2 : (x1 + x2) / 2);
      const ent = { idx: n.idx, lx, ly: y1 + 11, anchor: c.anchor, box };
      if (np === 0 && lp === 0) { best = ent; break; }
      if (np + lp < bestPen) { bestPen = np + lp; best = ent; }
    }
    placed.push(best || { idx: n.idx, lx: n.cx + r + 3, ly: n.cy - r - 4, anchor: 'start', box: { x1: n.cx, y1: n.cy - 22, x2: n.cx + estW, y2: n.cy - 4 } });
  }
  const map = {};
  placed.forEach(p => { map[p.idx] = p; });
  return map;
}

function computePareto(pts, minX) {
  const s = [...pts].sort((a, b) => (minX ? a.xVal - b.xVal : b.xVal - a.xVal) || (b.yVal - a.yVal));
  const ids = new Set(), fpts = [];
  let bestY = -Infinity;
  for (const p of s) {
    if (p.yVal > bestY + 1e-6) {
      ids.add(p.idx);
      fpts.push(p);
      bestY = p.yVal;
    }
  }
  fpts.sort((a, b) => a.xVal - b.xVal);
  return { ids, fpts };
}

function renderOverview() {
  const rows = filteredMetrics();
  if (!rows.length) {
    return `<div class="head-row"><h1 class="title">Model Comparison</h1>${renderFilterBar()}</div><div class="empty-state">No runs match the active filter.</div>`;
  }
  const { tracks, norm } = normalizedTrackWeights();
  const hasMem = rows.some(m => m.memVal !== null);
  const hasTime = rows.some(m => m.caseS > 0);
  const hasTok = rows.some(m => m.comp > 0);
  const hasTps = rows.some(m => m.tps > 0);

  const valFor = m => {
    if (sortCol === 'score') return m.score ?? -1;
    if (sortCol === 'mem') return m.memVal ?? 1e9;
    if (sortCol === 'time') return m.caseS > 0 ? m.caseS : 1e9;
    if (sortCol === 'tok') return m.comp > 0 ? m.comp : 1e12;
    if (sortCol === 'speed') return m.tps;
    if (sortCol.startsWith('trk:')) {
      const g = (m.rv.tracks || {})[sortCol.slice(4)];
      return g && g.checks_total ? (100 * g.checks_passed) / g.checks_total : -1;
    }
    return m.score ?? -1;
  };
  rows.sort((a, b) => sortAsc ? valFor(a) - valFor(b) : valFor(b) - valFor(a));

  const validScores = rows.map(m => m.score).filter(v => typeof v === 'number');
  const bestScore = validScores.length ? Math.max(...validScores) : 100;
  const minScore = validScores.length ? Math.min(...validScores) : 0;
  const barLo = Math.max(0, Math.floor((minScore - 4) / 5) * 5);
  const barHi = Math.min(100, Math.ceil((bestScore + 2) / 5) * 5);

  const maxMem = Math.max(1, ...rows.map(m => m.memVal || 0));
  const bestMem = hasMem ? Math.min(...rows.map(m => m.memVal ?? 1e9)) : null;
  const maxTime = Math.max(1, ...rows.map(m => m.caseS));
  const bestTime = hasTime ? Math.min(...rows.map(m => m.caseS > 0 ? m.caseS : 1e9)) : null;
  const maxTok = Math.max(1, ...rows.map(m => m.comp));
  const bestTok = hasTok ? Math.min(...rows.map(m => m.comp > 0 ? m.comp : 1e12)) : null;
  const maxTps = Math.max(1, ...rows.map(m => m.tps));
  const bestTps = hasTps ? Math.max(...rows.map(m => m.tps)) : null;

  const th = (k, lbl, extraCls) => {
    const arrow = sortCol === k ? (sortAsc ? ' ▲' : ' ▼') : '';
    const cls = [sortCol === k ? 'sorted' : '', extraCls || ''].filter(Boolean).join(' ');
    return `<th${cls ? ` class="${cls}"` : ''} data-sort="${k}">${lbl}${arrow}</th>`;
  };

  let theadHtml = '';
  let tbodyHtml = '';

  if (overviewMode === 'summary') {
    const presentPillars = PILLAR_META.filter(pm => rows.some(m => (m.rv.pillars || {})[pm.key]));
    theadHtml = `<tr>
      <th>Model &amp; Stack</th>
      ${th('score', `${esc(activeScoreTitle())} (${barLo}–${barHi}%)`)}
      ${presentPillars.length ? `<th>${presentPillars.length}-Pillar Profile</th>` : ''}
      ${hasMem ? th('mem', 'Weights') : ''}
      ${hasTime ? th('time', 'Case Time') : ''}
      ${hasTok ? th('tok', 'Comp Tokens') : ''}
      ${hasTps ? th('speed', 'Decode') : ''}
    </tr>`;

    const colSpan = 2 + (presentPillars.length ? 1 : 0) + (hasMem ? 1 : 0) + (hasTime ? 1 : 0) + (hasTok ? 1 : 0) + (hasTps ? 1 : 0);

    tbodyHtml = rows.map(m => {
      const isOpen = openRowIdx === m.idx;
      const delta = typeof m.score === 'number' ? m.score - bestScore : null;
      const deltaHtml = delta === null
        ? ''
        : (Math.abs(delta) < 0.05
          ? `<span class="metric-note" style="color:#4ade80;">leader</span>`
          : `<span class="${delta <= -10 ? 'delta-big' : 'delta-neg'}">${delta.toFixed(1)} pp</span>`);
      const scoreZoom = typeof m.score === 'number'
        ? Math.max(4, ((m.score - barLo) / Math.max(1, barHi - barLo)) * 100)
        : 0;

      const pCell = presentPillars.length
        ? `<td><div class="pillar-strip" style="grid-template-columns:repeat(${presentPillars.length}, 42px);">${presentPillars.map(pm => {
            const p = (m.rv.pillars || {})[pm.key];
            if (!p) return `<div class="p-col"><div class="p-num" style="color:var(--dim);">—</div><div class="p-bar-bg"></div><div class="p-lbl">${pm.short}</div></div>`;
            const v = p.score_pct;
            const col = scoreColor(v);
            return `<div class="p-col" title="${pm.label}: ${v.toFixed(1)}%">
              <div class="p-num" style="color:${col};">${Math.round(v)}</div>
              <div class="p-bar-bg"><div class="p-bar-fg" style="width:${v}%;background:${col};"></div></div>
              <div class="p-lbl">${pm.short}</div>
            </div>`;
          }).join('')}</div></td>`
        : '';

      const memCell = hasMem
        ? `<td class="metric-cell">${m.memVal !== null
            ? `<div class="metric-top"><span class="metric-val ${m.memVal === bestMem ? 'best' : ''}">${m.memVal.toFixed(0)} GB</span></div>
               <div class="bar-bg"><div class="bar-fg" style="width:${(m.memVal / maxMem) * 100}%;background:#94a3b8;"></div></div>`
            : `<span class="metric-note">n/a</span>`}</td>`
        : '';

      const timeCell = hasTime
        ? `<td class="metric-cell">${m.caseS > 0
            ? `<div class="metric-top"><span class="metric-val ${m.caseS === bestTime ? 'best' : ''}">${fmtDur(m.caseS)}</span><span class="metric-note">med ${m.med.toFixed(0)}s</span></div>
               <div class="bar-bg"><div class="bar-fg" style="width:${(m.caseS / maxTime) * 100}%;background:#38bdf8;"></div></div>`
            : `<span class="metric-note">n/a</span>`}</td>`
        : '';

      const tokCell = hasTok
        ? `<td class="metric-cell">${m.comp > 0
            ? `<div class="metric-top"><span class="metric-val ${m.comp === bestTok ? 'best' : ''}">${fmtTok(m.comp)}</span><span class="metric-note">${Math.round(m.reasonPct)}% rsn</span></div>
               <div class="bar-bg"><div class="tok-stack" style="width:${(m.comp / maxTok) * 100}%;">
                 <div style="width:${m.reasonPct}%;background:#a78bfa;"></div>
                 <div style="width:${100 - m.reasonPct}%;background:#22c55e;"></div>
               </div></div>`
            : `<span class="metric-note">n/a</span>`}</td>`
        : '';

      const tpsCell = hasTps
        ? `<td class="metric-cell" style="min-width:96px;">${m.tps > 0
            ? `<div class="metric-top"><span class="metric-val ${m.tps === bestTps ? 'best' : ''}">${m.tps.toFixed(1)}</span><span class="metric-note">tok/s</span></div>
               <div class="bar-bg"><div class="bar-fg" style="width:${(m.tps / maxTps) * 100}%;background:#14b8a6;"></div></div>`
            : `<span class="metric-note">n/a</span>`}</td>`
        : '';

      const mainRow = `<tr class="mrow ${isOpen ? 'open' : ''}" data-open="${m.idx}">
        <td>
          <div class="m-title"><span class="swatch" style="background:${m.color};"></span>${esc(m.short)}</div>
          <div class="m-sub">${esc((m.r.hardware_profile || '').split('(')[0].trim())} · ${esc(m.r.engine)} / ${esc(m.r.quant)}${m.stops > 0 ? ` · ${m.stops} cap stops` : ''}</div>
        </td>
        <td class="metric-cell" style="min-width:144px;">
          <div class="metric-top"><span class="metric-val ${m.score === bestScore ? 'best' : ''}">${typeof m.score === 'number' ? m.score.toFixed(1) + '%' : 'n/a'}</span>${deltaHtml}</div>
          <div class="bar-bg"><div class="bar-fg" style="width:${scoreZoom.toFixed(1)}%;background:${typeof m.score === 'number' ? scoreColor(m.score) : '#334155'};"></div></div>
        </td>
        ${pCell}${memCell}${timeCell}${tokCell}${tpsCell}
      </tr>`;

      if (!isOpen) return mainRow;
      const tChips = tracks.map(t => {
        const g = (m.rv.tracks || {})[t];
        if (!g || !g.checks_total) return '';
        const pct = (100 * g.checks_passed) / g.checks_total;
        const wPct = Math.round((norm[t] || 0) * 100);
        const tTime = g.total_case_s > 0 ? fmtDur(g.total_case_s) : '';
        const tTok = g.total_completion_tokens > 0 ? fmtTok(g.total_completion_tokens) : '';
        return `<div class="tchip">
          <div class="tchip-top"><span>${esc(trackLabel(t))}</span><span style="color:${scoreColor(pct)};">${pct.toFixed(0)}%</span></div>
          <div class="tchip-sub"><span>${g.checks_passed}/${g.checks_total} chk · wt ${wPct}%</span><span>${[tTime, tTok].filter(Boolean).join(' · ')}</span></div>
        </div>`;
      }).filter(Boolean).join('');
      const extraMeta = [
        m.r.label,
        m.total > 0 ? `Total tokens: ${fmtTok(m.total)}` : '',
        m.pgb ? `Peak active mem: ${m.pgb.toFixed(1)} GB` : '',
        `Cap stops: ${formatStopSummary(m.r)}`,
      ].filter(Boolean).join(' · ');
      return mainRow + `<tr class="detail-row"><td colspan="${colSpan}">
        <div style="display:flex;justify-content:space-between;flex-wrap:wrap;gap:8px;margin-bottom:8px;font-family:var(--mono);font-size:11px;color:var(--muted);">
          <span>${esc(extraMeta)}</span>
          <span>4-Pillar Avg: ${m.rv.composites.four_pillar_pct ?? 'n/a'}% · Text/Code (3P): ${m.rv.composites.text_code_pct ?? 'n/a'}%</span>
        </div>
        <div class="track-chips">${tChips}</div>
      </td></tr>`;
    }).join('');
  } else {
    theadHtml = `<tr>
      <th>Model &amp; Stack</th>
      ${th('score', esc(activeScoreTitle()))}
      ${tracks.map(t => {
        const w = Number(norm[t] || 0);
        const wTag = w > 0 ? `${Math.round(w * 100)}%` : 'off';
        const wCol = w > 0 ? '#38bdf8' : '#64748b';
        return th('trk:' + t, `${esc(trackLabel(t))}<br><span style="font-size:10px;color:${wCol};">${wTag}</span>`, w <= 0 ? 'dim-col' : '');
      }).join('')}
    </tr>`;
    tbodyHtml = rows.map(m => {
      const cells = tracks.map(t => {
        const g = (m.rv.tracks || {})[t];
        const dim = Number(norm[t] || 0) <= 0 ? ' class="dim-col"' : '';
        if (!g || !g.checks_total) return `<td${dim}><span class="cell-pill" style="${heatStyle(null)}">n/a</span></td>`;
        const pct = (100 * g.checks_passed) / g.checks_total;
        return `<td${dim} title="${esc(trackLabel(t))}: ${g.checks_passed}/${g.checks_total}"><span class="cell-pill" style="${heatStyle(pct)}">${pct.toFixed(0)}% (${g.checks_passed}/${g.checks_total})</span></td>`;
      }).join('');
      return `<tr>
        <td>
          <div class="m-title"><span class="swatch" style="background:${m.color};"></span>${esc(m.short)}</div>
          <div class="m-sub">${esc((m.r.hardware_profile || '').split('(')[0].trim())} · ${esc(m.r.engine)} / ${esc(m.r.quant)}</div>
        </td>
        <td><span class="cell-pill" style="${heatStyle(m.score)}">${typeof m.score === 'number' ? m.score.toFixed(1) + '%' : 'n/a'}</span></td>
        ${cells}
      </tr>`;
    }).join('');
  }

  const modeToggle = `<div class="filter-pills interactive-only">
    <button class="${overviewMode === 'summary' ? 'active' : ''}" data-ov-mode="summary">Visual Summary</button>
    <button class="${overviewMode === 'tracks' ? 'active' : ''}" data-ov-mode="tracks">All Tracks</button>
  </div>`;

  return `
    <div class="head-row">
      <div>
        <h1 class="title">Model Comparison</h1>
        <div class="sub">${overviewMode === 'summary' ? `Composite bar scaled ${barLo}–${barHi}% · green = best in column · click any row for tracks` : `${rows.length} models · click any column header to sort`}</div>
      </div>
      <div class="head-actions">
        ${modeToggle}
        ${renderFilterBar()}
      </div>
    </div>
    ${renderWeightDrawer()}
    <div class="card"><div class="table-wrap"><table class="vboard"><thead>${theadHtml}</thead><tbody>${tbodyHtml}</tbody></table></div></div>
  `;
}

function renderMiniPlot(rows, cfg) {
  const valid = rows.filter(m => typeof m.score === 'number' && cfg.getX(m) > 0);
  if (!valid.length) return '';
  const W = 560, H = 295, padL = 42, padR = 20, padT = 18, padB = 34;
  const xs = valid.map(cfg.getX);
  const maxX = Math.max(1e-3, ...xs) * 1.15;
  const { minY, maxY, ticks: yTicks } = tightYBounds(valid.map(m => m.score));

  let sx, xTickVals;
  if (cfg.log) {
    const minDX = Math.min(...xs);
    const maxDX = Math.max(...xs);
    const lo = Math.log2(Math.max(8, Math.pow(2, Math.floor(Math.log2(minDX * 0.8)))));
    const hi = Math.log2(Math.max(64, Math.pow(2, Math.ceil(Math.log2(maxDX * 1.15)))));
    sx = v => padL + ((Math.log2(Math.max(1, v)) - lo) / Math.max(0.5, hi - lo)) * (W - padL - padR);
    xTickVals = [16, 32, 64, 128, 256, 512].filter(t => Math.log2(t) >= lo - 0.05 && Math.log2(t) <= hi + 0.05);
  } else {
    sx = v => padL + (v / maxX) * (W - padL - padR);
    xTickVals = [0, 0.25, 0.5, 0.75, 1].map(f => maxX * f);
  }
  const sy = v => H - padB - ((v - minY) / Math.max(1, maxY - minY)) * (H - padT - padB);

  const gridY = yTicks.map(v => `<line x1="${padL}" y1="${sy(v).toFixed(1)}" x2="${W - padR}" y2="${sy(v).toFixed(1)}" stroke="#192132" stroke-dasharray="3,3" />
    <text x="${padL - 7}" y="${(sy(v) + 3.5).toFixed(1)}" text-anchor="end" fill="#64748b" font-size="10" font-family="monospace">${v}%</text>`).join('');
  const gridX = xTickVals.map(v => `<line x1="${sx(v).toFixed(1)}" y1="${padT}" x2="${sx(v).toFixed(1)}" y2="${H - padB}" stroke="#192132" />
    <text x="${sx(v).toFixed(1)}" y="${H - padB + 16}" text-anchor="middle" fill="#64748b" font-size="10" font-family="monospace">${cfg.fmtTick(v, maxX)}</text>`).join('');

  const sortedX = [...xs].sort((a, b) => a - b);
  const medX = sortedX[Math.floor(sortedX.length / 2)];
  const sortedY = [...valid.map(m => m.score)].sort((a, b) => a - b);
  const medY = sortedY[Math.floor(sortedY.length / 2)];
  const crosshair = valid.length >= 3
    ? `<line x1="${sx(medX).toFixed(1)}" y1="${padT}" x2="${sx(medX).toFixed(1)}" y2="${H - padB}" stroke="#253149" stroke-dasharray="4,4" />
       <line x1="${padL}" y1="${sy(medY).toFixed(1)}" x2="${W - padR}" y2="${sy(medY).toFixed(1)}" stroke="#253149" stroke-dasharray="4,4" />`
    : '';

  const nodes = valid.map(m => ({
    idx: m.idx, m, yVal: m.score, tag: m.tag, rad: 6.5,
    cx: sx(cfg.getX(m)), cy: sy(m.score),
  }));
  const lpos = placeDirectLabels(nodes, padL + 2, W - padR - 2, padT + 2, H - padB - 4, true);

  const dots = nodes.map(n => {
    const m = n.m;
    const lp = lpos[m.idx];
    const isHit = pinnedIdx === m.idx;
    const dim = pinnedIdx !== null && !isHit;
    const lblText = isHit ? `${m.tag} (${m.score.toFixed(1)}% · ${cfg.fmtVal(cfg.getX(m))})` : m.tag;
    return `<g class="dot-pt" data-midx="${m.idx}" style="cursor:pointer;" opacity="${dim ? 0.24 : 1}">
      ${isHit ? `<circle cx="${n.cx.toFixed(1)}" cy="${n.cy.toFixed(1)}" r="10.5" fill="none" stroke="${m.color}" stroke-width="1.4" stroke-dasharray="3,2" />` : ''}
      <circle cx="${n.cx.toFixed(1)}" cy="${n.cy.toFixed(1)}" r="${isHit ? 7.5 : 6}" fill="#0d1119" />
      <circle cx="${n.cx.toFixed(1)}" cy="${n.cy.toFixed(1)}" r="${isHit ? 7.5 : 6}" fill="${m.color}" fill-opacity="${isHit ? 0.78 : 0.55}" stroke="${m.color}" stroke-width="2" />
      <text x="${lp.lx.toFixed(1)}" y="${lp.ly.toFixed(1)}" text-anchor="${lp.anchor}" fill="${isHit ? '#ffffff' : '#cbd5e1'}" font-size="${isHit ? '11' : '10.2'}" font-weight="${isHit ? '700' : '500'}" font-family="-apple-system, BlinkMacSystemFont, Inter, sans-serif">${esc(lblText)}</text>
      <title>${esc(m.r.label)}: ${m.score.toFixed(1)}%, ${cfg.fmtVal(cfg.getX(m))}</title>
    </g>`;
  }).join('');

  return `<div class="plot-card">
    <div class="plot-head">
      <div><span class="plot-title">${esc(cfg.title)}</span> <span class="plot-sub">${esc(cfg.hint)}</span></div>
      ${cfg.toggleHtml || ''}
    </div>
    <svg viewBox="0 0 ${W} ${H}" style="width:100%;height:auto;display:block;">
      ${gridY}${gridX}${crosshair}${dots}
    </svg>
  </div>`;
}

function renderTradeoffs() {
  const rows = filteredMetrics().filter(m => typeof m.score === 'number').sort((a, b) => b.score - a.score);
  if (!rows.length) {
    return `<div class="head-row"><h1 class="title">Four-Axis Tradeoffs</h1>${renderFilterBar()}</div><div class="empty-state">No scored runs match the active filter.</div>`;
  }
  const legend = rows.map(m => {
    const isHit = pinnedIdx === m.idx;
    const isDim = pinnedIdx !== null && !isHit;
    return `<div class="lchip ${isHit ? 'active' : ''} ${isDim ? 'dim' : ''}" data-midx="${m.idx}">
      <span class="swatch" style="background:${m.color};"></span>
      <span>${esc(m.tag)}</span>
      <span class="sc">${m.score.toFixed(1)}%</span>
    </div>`;
  }).join('');

  const timeTog = `<div class="mini-tog interactive-only">
    <button class="${timeMode === 'sum' ? 'active' : ''}" data-tmode="sum">Sum</button>
    <button class="${timeMode === 'med' ? 'active' : ''}" data-tmode="med">Median</button>
  </div>`;
  const tokTog = `<div class="mini-tog interactive-only">
    <button class="${tokMode === 'comp' ? 'active' : ''}" data-kmode="comp">Comp</button>
    <button class="${tokMode === 'total' ? 'active' : ''}" data-kmode="total">Total</button>
  </div>`;

  const plots = [
    renderMiniPlot(rows, {
      title: 'Model Weights', hint: 'log2 GB · lower-left lighter', log: true,
      getX: m => m.memVal || 0,
      fmtTick: v => `${v}G`, fmtVal: v => `${v.toFixed(0)} GB`,
    }),
    renderMiniPlot(rows, {
      title: timeMode === 'sum' ? 'Cumulative Case Time' : 'Median Case Time',
      hint: 'lower-left faster', log: false, toggleHtml: timeTog,
      getX: m => timeMode === 'sum' ? m.caseS : m.med,
      fmtTick: (v, mx) => timeMode === 'sum' ? fmtDurTick(v, mx) : `${Math.round(v)}s`,
      fmtVal: v => timeMode === 'sum' ? fmtDur(v) : `${v.toFixed(0)}s`,
    }),
    renderMiniPlot(rows, {
      title: tokMode === 'comp' ? 'Completion Tokens' : 'Total Tokens',
      hint: 'lower-left concise', log: false, toggleHtml: tokTog,
      getX: m => tokMode === 'comp' ? m.comp : m.total,
      fmtTick: (v, mx) => fmtTokTick(v, mx), fmtVal: v => fmtTok(v),
    }),
    renderMiniPlot(rows, {
      title: 'Decode Speed', hint: 'higher-right faster', log: false,
      getX: m => m.tps,
      fmtTick: v => `${Math.round(v)}`, fmtVal: v => `${v.toFixed(1)} tok/s`,
    }),
  ].filter(Boolean);

  if (!plots.length) {
    return `<div class="head-row"><h1 class="title">Four-Axis Tradeoffs</h1>${renderFilterBar()}</div><div class="empty-state">No tradeoff telemetry available for the selected runs.</div>`;
  }

  const sel = rows.find(m => m.idx === pinnedIdx);
  const foot = sel
    ? `<div class="focus-strip interactive-only">
        <span><span class="swatch" style="background:${sel.color};margin-right:6px;"></span><strong>${esc(sel.r.label)}</strong> (${esc(sel.r.hardware_profile)})</span>
        <span>Score ${sel.score.toFixed(1)}%${sel.memVal ? ` · Weights ${sel.memVal.toFixed(0)} GB` : ''}${sel.caseS > 0 ? ` · Time ${fmtDur(sel.caseS)} (med ${sel.med.toFixed(0)}s)` : ''}${sel.comp > 0 ? ` · Comp ${fmtTok(sel.comp)} · Total ${fmtTok(sel.total)}` : ''}${sel.tps > 0 ? ` · ${sel.tps.toFixed(1)} tok/s` : ''}</span>
      </div>`
    : `<div class="focus-strip interactive-only" style="color:var(--dim);">Click any model chip or dot to highlight it across all plots. Y-axis auto-fits the filtered score range in 5% steps; dashed lines show medians.</div>`;

  return `
    <div class="head-row">
      <div>
        <h1 class="title">Tradeoffs (${esc(activeScoreTitle())})</h1>
        <div class="sub">Direct model tags · tight Y-axis · click any model to trace across all charts</div>
      </div>
      ${renderFilterBar()}
    </div>
    ${renderWeightDrawer()}
    <div class="legend-bar">${legend}</div>
    <div class="grid-2">${plots.join('')}</div>
    ${foot}
  `;
}

function paretoAxisSpec(mode) {
  return {
    memory: {
      pill: 'Weights', title: 'Score vs Model Weights',
      axis: 'Frozen Model Weights (GB, lower is lighter)',
      minX: true, defLog: true, getX: m => m.memVal || 0,
      fmt: v => `${v.toFixed(0)} GB`, fmtTick: v => `${Math.round(v)} GB`,
    },
    case_time: {
      pill: 'Case Time', title: 'Score vs Cumulative Case Time',
      axis: 'Cumulative Case Time across enabled tracks (lower is faster)',
      minX: true, defLog: false, getX: m => m.caseS,
      fmt: fmtDur, fmtTick: fmtDurTick,
    },
    median_case: {
      pill: 'Median Case', title: 'Score vs Median Case Time',
      axis: 'Median Case Time across enabled tracks (s, lower is faster)',
      minX: true, defLog: false, getX: m => m.med,
      fmt: v => `${v.toFixed(v >= 100 ? 0 : 1)}s`, fmtTick: v => `${Math.round(v)}s`,
    },
    comp_tokens: {
      pill: 'Comp Tokens', title: 'Score vs Completion Tokens',
      axis: 'Completion Tokens across enabled tracks (lower is concise)',
      minX: true, defLog: false, getX: m => m.comp,
      fmt: fmtTok, fmtTick: fmtTokTick,
    },
    total_tokens: {
      pill: 'Total Tokens', title: 'Score vs Total Tokens',
      axis: 'Total Tokens: Prompt + Completion (lower is cheaper)',
      minX: true, defLog: false, getX: m => m.total,
      fmt: fmtTok, fmtTick: fmtTokTick,
    },
    eval: {
      pill: 'Decode Speed', title: 'Score vs Decode Speed',
      axis: 'Eval-Load Median Decode Speed (tok/s, higher is faster)',
      minX: false, defLog: false, getX: m => m.tps,
      fmt: v => `${v.toFixed(1)} tok/s`, fmtTick: v => `${Math.round(v)}`,
    },
    c1: {
      pill: 'c=1 tok/s', title: 'Score vs Single-Stream Decode (c=1)',
      axis: 'Isolated Single-Stream Decode (perf c=1, tok/s)',
      minX: false, defLog: false, getX: m => m.c1 || 0,
      fmt: v => `${v.toFixed(1)} tok/s`, fmtTick: v => `${Math.round(v)}`,
    },
    depth: {
      pill: 'Depth tok/s', title: 'Score vs Depth Decode',
      axis: 'Isolated Depth Decode 8k–64k (perf c=1, tok/s)',
      minX: false, defLog: false, getX: m => m.depth || 0,
      fmt: v => `${v.toFixed(1)} tok/s`, fmtTick: v => `${Math.round(v)}`,
    },
    c4: {
      pill: 'c=4 Agg', title: 'Score vs Concurrent Throughput (c=4)',
      axis: 'Concurrent Aggregate Throughput (perf c=4, tok/s)',
      minX: false, defLog: false, getX: m => m.c4 || 0,
      fmt: v => `${v.toFixed(1)} tok/s`, fmtTick: v => `${Math.round(v)}`,
    },
    ttft: {
      pill: 'TTFT', title: 'Score vs Median TTFT',
      axis: 'Median Time to First Token (s, lower is faster)',
      minX: true, defLog: false, getX: m => m.ttft,
      fmt: v => `${v.toFixed(2)}s`, fmtTick: v => `${v.toFixed(2)}s`,
    },
  }[mode] || paretoAxisSpec('eval');
}

function renderPareto(forcedX) {
  const rows = filteredMetrics();
  const allRows = (DATA.runs || []).map((r, i) => rowMetrics(r, i));
  const c1Count = allRows.filter(m => m.c1 && m.c1 > 0).length;
  const showPerfAxes = c1Count >= 2 || (allRows.length === 1 && c1Count === 1);

  const availAxes = [];
  if (allRows.some(m => m.memVal !== null)) availAxes.push('memory');
  if (allRows.some(m => m.caseS > 0)) { availAxes.push('case_time'); availAxes.push('median_case'); }
  if (allRows.some(m => m.comp > 0)) availAxes.push('comp_tokens');
  if (allRows.some(m => m.total > 0)) availAxes.push('total_tokens');
  if (showPerfAxes) availAxes.push('c1');
  if (allRows.some(m => m.tps > 0)) availAxes.push('eval');
  if (showPerfAxes && allRows.some(m => m.depth && m.depth > 0)) availAxes.push('depth');
  if (showPerfAxes && allRows.some(m => m.c4 && m.c4 > 0)) availAxes.push('c4');
  if (allRows.some(m => m.ttft > 0)) availAxes.push('ttft');

  let xMode = forcedX || paretoX;
  if (!availAxes.includes(xMode) && !forcedX) xMode = availAxes[0] || 'eval';
  const ax = paretoAxisSpec(xMode);
  const isMem = xMode === 'memory';
  const useLog = paretoScale === 'log' || (paretoScale === 'auto' && ax.defLog);

  const raw = rows
    .filter(m => typeof m.score === 'number' && ax.getX(m) > 0)
    .map(m => ({ idx: m.idx, m, yVal: m.score, xVal: ax.getX(m), tag: m.tag, short: m.short, color: m.color }));

  if (!raw.length) {
    return `<div class="head-row"><h1 class="title">${esc(ax.title)}</h1>${renderFilterBar()}</div><div class="empty-state">No plotted points for this axis (check telemetry or filters).</div>`;
  }

  const { ids: fIds, fpts } = computePareto(raw, ax.minX);
  const pts = raw
    .map(p => ({ ...p, isFrontier: fIds.has(p.idx) }))
    .sort((a, b) => b.yVal - a.yVal || (ax.minX ? a.xVal - b.xVal : b.xVal - a.xVal));

  const W = 940, H = 480, padL = 52, padR = 26, padT = 24, padB = 42;
  const { minY, maxY, ticks: yTicks } = tightYBounds(pts.map(p => p.yVal));
  const minDX = Math.min(...pts.map(p => p.xVal));
  const maxDX = Math.max(...pts.map(p => p.xVal));

  let sx, xTicks = '';
  if (useLog && ax.minX && maxDX > minDX) {
    const lo = isMem ? Math.log2(Math.max(8, Math.pow(2, Math.floor(Math.log2(minDX * 0.8))))) : Math.log2(Math.max(1e-3, minDX * 0.78));
    const hi = isMem ? Math.log2(Math.max(64, Math.pow(2, Math.ceil(Math.log2(maxDX * 1.15))))) : Math.log2(Math.max(minDX * 1.5, maxDX * 1.18));
    sx = v => padL + ((Math.log2(Math.max(1e-3, v)) - lo) / Math.max(0.25, hi - lo)) * (W - padL - padR);
    const ticks = isMem
      ? [16, 32, 64, 128, 256, 512].filter(t => Math.log2(t) >= lo - 0.05 && Math.log2(t) <= hi + 0.05)
      : [0, 0.25, 0.5, 0.75, 1].map(f => Math.pow(2, lo + (hi - lo) * f));
    xTicks = ticks.map(v => `<line x1="${sx(v).toFixed(1)}" y1="${padT}" x2="${sx(v).toFixed(1)}" y2="${H - padB}" stroke="#1a2233" stroke-dasharray="${isMem ? '4,4' : ''}" />
      <text x="${sx(v).toFixed(1)}" y="${H - padB + 18}" text-anchor="middle" fill="#8b95a9" font-size="11" font-family="monospace">${ax.fmtTick(v, maxDX)}</text>`).join('');
  } else {
    const maxX = Math.max(1e-3, maxDX) * 1.14;
    sx = v => padL + (v / maxX) * (W - padL - padR);
    xTicks = [0, 0.25, 0.5, 0.75, 1].map(f => {
      const v = maxX * f;
      return `<line x1="${sx(v).toFixed(1)}" y1="${padT}" x2="${sx(v).toFixed(1)}" y2="${H - padB}" stroke="#1a2233" />
        <text x="${sx(v).toFixed(1)}" y="${H - padB + 18}" text-anchor="middle" fill="#8b95a9" font-size="11" font-family="monospace">${ax.fmtTick(v, maxX)}</text>`;
    }).join('');
  }

  const sy = v => H - padB - ((v - minY) / Math.max(1, maxY - minY)) * (H - padT - padB);
  const gridY = yTicks.map(v => `<line x1="${padL}" y1="${sy(v).toFixed(1)}" x2="${W - padR}" y2="${sy(v).toFixed(1)}" stroke="#1a2233" stroke-dasharray="3,3" />
    <text x="${padL - 10}" y="${(sy(v) + 4).toFixed(1)}" text-anchor="end" fill="#8b95a9" font-size="11" font-family="monospace">${v}%</text>`).join('');

  let fSvg = '';
  if (showFrontier && fpts.length >= 1 && ax.minX) {
    const fc = fpts.map(p => ({ x: sx(p.xVal), y: sy(p.yVal) }));
    let stepD = `M ${fc[0].x.toFixed(1)} ${fc[0].y.toFixed(1)}`;
    for (let i = 1; i < fc.length; i++) stepD += ` L ${fc[i].x.toFixed(1)} ${fc[i - 1].y.toFixed(1)} L ${fc[i].x.toFixed(1)} ${fc[i].y.toFixed(1)}`;
    const extD = `${stepD} L ${(W - padR).toFixed(1)} ${fc[fc.length - 1].y.toFixed(1)}`;
    const areaD = `${extD} L ${(W - padR).toFixed(1)} ${(H - padB).toFixed(1)} L ${fc[0].x.toFixed(1)} ${(H - padB).toFixed(1)} Z`;
    const polyD = fc.map((c, i) => `${i === 0 ? 'M' : 'L'} ${c.x.toFixed(1)} ${c.y.toFixed(1)}`).join(' ');
    fSvg = `<path d="${areaD}" fill="rgba(56,189,248,0.045)" />
      <path d="${extD}" fill="none" stroke="rgba(56,189,248,0.34)" stroke-width="1.4" stroke-dasharray="5,4" />
      ${fc.length >= 2 ? `<path d="${polyD}" fill="none" stroke="#38bdf8" stroke-width="2.2" stroke-opacity="0.88" />` : ''}`;
  } else if (showFrontier && fpts.length >= 2) {
    const polyD = fpts.map((p, i) => `${i === 0 ? 'M' : 'L'} ${sx(p.xVal).toFixed(1)} ${sy(p.yVal).toFixed(1)}`).join(' ');
    fSvg = `<path d="${polyD}" fill="none" stroke="#38bdf8" stroke-width="2" stroke-dasharray="6,4" />`;
  }

  const placed = pts.map(p => ({
    ...p,
    rad: isMem ? 8.5 : (7 + (p.m.reasonPct / 100) * 7),
    cx: sx(p.xVal),
    cy: sy(p.yVal),
  }));
  const lpos = placeDirectLabels(placed, padL + 4, W - padR - 4, padT + 4, H - padB - 6, false);

  const nodesSvg = placed.map(p => {
    const lp = lpos[p.idx];
    const dim = pinnedIdx !== null && pinnedIdx !== p.idx ? 'opacity="0.28"' : '';
    return `<g class="pt-node" data-midx="${p.idx}" style="cursor:pointer;" ${dim}>
      ${showFrontier && p.isFrontier ? `<circle cx="${p.cx.toFixed(1)}" cy="${p.cy.toFixed(1)}" r="${(p.rad + 4).toFixed(1)}" fill="none" stroke="${p.color}" stroke-width="1.3" stroke-opacity="0.55" stroke-dasharray="3,2" />` : ''}
      <circle cx="${p.cx.toFixed(1)}" cy="${p.cy.toFixed(1)}" r="${p.rad.toFixed(1)}" fill="#0d1119" />
      <circle cx="${p.cx.toFixed(1)}" cy="${p.cy.toFixed(1)}" r="${p.rad.toFixed(1)}" fill="${p.color}" fill-opacity="0.42" stroke="${p.color}" stroke-width="2.2" />
      <text x="${lp.lx.toFixed(1)}" y="${lp.ly.toFixed(1)}" text-anchor="${lp.anchor}" fill="${p.isFrontier ? '#f8fafc' : '#cbd5e1'}" font-size="11.5" font-weight="${p.isFrontier ? '600' : '500'}">${esc(p.tag)}</text>
      <text x="${lp.lx.toFixed(1)}" y="${(lp.ly + 13).toFixed(1)}" text-anchor="${lp.anchor}" fill="#8b95a9" font-size="10.5" font-family="monospace">${p.yVal.toFixed(1)}% · ${ax.fmt(p.xVal)}</text>
      <title>${esc(p.m.r.label)}: ${p.yVal.toFixed(1)}%, ${ax.fmt(p.xVal)}</title>
    </g>`;
  }).join('');

  const railRows = pts.map(p => {
    const m = p.m;
    const isSel = pinnedIdx === m.idx;
    const pils = m.rv.pillars || {};
    const detail = isSel ? `<div class="mr-detail">
      <div><span class="k">Weights:</span> ${m.memVal !== null ? m.memVal.toFixed(0) + ' GB' : 'n/a'}</div>
      <div><span class="k">Case Time:</span> ${m.caseS > 0 ? `${fmtDur(m.caseS)} (${m.med.toFixed(0)}s)` : 'n/a'}</div>
      <div><span class="k">Comp Tok:</span> ${m.comp > 0 ? `${fmtTok(m.comp)} (${Math.round(m.reasonPct)}%)` : 'n/a'}</div>
      <div><span class="k">Total Tok:</span> ${m.total > 0 ? fmtTok(m.total) : 'n/a'}</div>
      ${PILLAR_META.filter(pm => pils[pm.key]).map(pm => `<div><span class="k">${pm.label}:</span> ${pils[pm.key].score_pct.toFixed(1)}%</div>`).join('')}
    </div>` : '';
    return `<div class="model-row ${isSel ? 'selected' : ''}" data-midx="${m.idx}">
      <div class="mr-top">
        <div class="mr-name"><span class="swatch" style="background:${m.color};"></span><span class="txt">${esc(m.short)}</span>${showFrontier && p.isFrontier ? '<span class="badge badge-frontier">Frontier</span>' : ''}</div>
        <div class="mr-nums"><div class="mr-score">${m.score.toFixed(1)}%</div><div class="mr-x">${ax.fmt(p.xVal)}</div></div>
      </div>
      <div class="mr-sub"><span>${esc((m.r.hardware_profile || '').split('(')[0].trim())}</span><span>${esc(m.r.engine)} / ${esc(m.r.quant)}</span></div>
      ${detail}
    </div>`;
  }).join('');

  const axisBtns = availAxes.map(k => `<button class="${xMode === k ? 'active' : ''}" data-par-x="${k}">${esc(paretoAxisSpec(k).pill)}</button>`).join('');

  const chartPanel = `<div class="panel">
    <svg viewBox="0 0 ${W} ${H}" style="width:100%;height:auto;display:block;">
      ${gridY}${xTicks}${fSvg}${nodesSvg}
      <text x="${(padL + W - padR) / 2}" y="${H - 8}" text-anchor="middle" fill="#8b95a9" font-size="11.5" font-family="monospace">${esc(ax.axis)}${useLog && ax.minX ? ' [log2]' : ''}</text>
    </svg>
    <div class="chart-foot">
      <span>Y: ${esc(activeScoreTitle())} (${minY}–${maxY}%)</span>
      <span>${isMem ? 'Frozen loaded weights (excludes KV/runtime peak)' : 'Bubble size = reasoning token share'}</span>
    </div>
  </div>`;

  return `
    <div class="head-row">
      <div>
        <h1 class="title">${esc(ax.title)}</h1>
        <div class="sub">${ax.minX ? 'Upper-left = Pareto optimal' : 'Upper-right = Pareto optimal'} · ${pts.length} models</div>
      </div>
      ${renderFilterBar()}
    </div>
    ${renderWeightDrawer()}
    <div class="control-strip interactive-only">
      <div class="seg">${axisBtns}</div>
      <div class="ctrl-right">
        ${ax.minX ? `<button class="btn ${useLog ? 'active' : ''}" id="btnParetoScale">${useLog ? 'Log2' : 'Linear'}</button>` : ''}
        <button class="btn ${showFrontier ? 'active' : ''}" id="btnFrontier">Frontier: ${showFrontier ? 'ON' : 'OFF'}</button>
      </div>
    </div>
    <div class="split">
      ${chartPanel}
      <div class="rail">
        <div class="rail-head"><span>Models (click to inspect)</span><span>Score / X</span></div>
        ${railRows}
      </div>
    </div>
  `;
}

function renderPillars() {
  const rows = filteredMetrics();
  const panels = PILLAR_META.map(pm => {
    const items = rows
      .map(m => {
        const p = (m.rv.pillars || {})[pm.key];
        if (!p) return null;
        const tracks = (p.tracks || []).map(t => {
          const g = (m.rv.tracks || {})[t];
          if (!g || !g.checks_total) return null;
          return { name: trackLabel(t), passed: g.checks_passed, total: g.checks_total, pct: (100 * g.checks_passed) / g.checks_total };
        }).filter(Boolean);
        return { m, score: Number(p.score_pct || 0), tracks };
      })
      .filter(Boolean)
      .sort((a, b) => b.score - a.score);
    if (!items.length) return '';
    const bars = items.map(it => {
      const memTag = it.m.memVal !== null ? `<span class="panel-sub">${it.m.memVal.toFixed(0)} GB</span>` : '';
      const chips = it.tracks.map(t => `<span class="sub-chip">${esc(t.name)} <strong>${t.pct.toFixed(0)}%</strong> (${t.passed}/${t.total})</span>`).join('');
      return `<div class="bar-item">
        <div class="bar-head">
          <div class="bar-lbl"><span class="swatch" style="background:${it.m.color};"></span><strong>${esc(it.m.short)}</strong> ${memTag}</div>
          <div class="bar-val">${it.score.toFixed(1)}%</div>
        </div>
        <div class="bar-outer"><div class="bar-inner" style="width:${Math.max(2, it.score)}%;background:${it.m.color};"></div></div>
        <div class="sub-chips">${chips}</div>
      </div>`;
    }).join('');
    return `<div class="panel"><div class="panel-title"><span>${esc(pm.label)}</span><span class="panel-sub">${esc(pm.desc)}</span></div>${bars}</div>`;
  }).filter(Boolean);

  const stopCards = rows.map(m => {
    const sr = m.r.stop_reasons || {};
    const total = Object.values(sr).reduce((a, b) => a + Number(b || 0), 0);
    const clean = Number(sr.completed || 0);
    const cleanPct = total > 0 ? ((100 * clean) / total).toFixed(1) : '100.0';
    return `<div class="stop-card">
      <div style="display:flex;justify-content:space-between;gap:8px;margin-bottom:4px;">
        <span style="font-weight:600;font-size:12px;"><span class="swatch" style="background:${m.color};margin-right:6px;"></span>${esc(m.short)}</span>
        <span style="font-family:var(--mono);font-size:11.5px;color:${m.stops > 0 ? '#fbbf24' : '#4ade80'};">${cleanPct}% clean</span>
      </div>
      <div class="panel-sub">${m.stops > 0 ? esc(formatStopSummary(m.r)) : 'No token, step, or wall-clock caps hit'}</div>
    </div>`;
  }).join('');

  return `
    <div class="head-row">
      <div><h1 class="title">Capability Pillars</h1><div class="sub">Each pillar averages its tracks equally</div></div>
      ${renderFilterBar()}
    </div>
    ${panels.length ? `<div class="grid-2">${panels.join('')}</div>` : '<div class="empty-state">No pillar data available.</div>'}
    <div class="panel" style="margin-top:14px;">
      <div class="panel-title"><span>Budget &amp; Stop Breakdown</span><span class="panel-sub">per-turn token cap, cumulative case cap, and timeouts</span></div>
      <div class="stop-grid">${stopCards}</div>
    </div>
  `;
}

function renderContention() {
  const allRuns = DATA.runs || [];
  const hws = uniqueHardware();
  const runs = hwFilter === 'all' ? allRuns : allRuns.filter(r => r.hardware_profile === hwFilter);
  const grouped = hwFilter === 'all' && hws.length > 1;
  const mkBars = (title, sub, subset, getter, fmt) => {
    const valid = subset.map(r => [r, getter(r), allRuns.indexOf(r)]).filter(([, v]) => typeof v === 'number');
    if (!valid.length) return '';
    const maxV = Math.max(0.01, ...valid.map(([, v]) => v));
    const renderGroup = items => items.map(([r, v, idx]) => `
      <div class="bar-item">
        <div class="bar-head">
          <div class="bar-lbl">${esc(r.label)} <span class="panel-sub">(${esc(r.engine)} / ${esc(r.quant)})</span></div>
          <div class="bar-val">${fmt(v)}</div>
        </div>
        <div class="bar-outer"><div class="bar-inner" style="width:${Math.max(3, (v / maxV) * 100)}%;background:${COLORS[idx % COLORS.length]};"></div></div>
      </div>`).join('');
    let body = '';
    if (grouped) {
      const byHw = {};
      valid.forEach(item => { const hw = item[0].hardware_profile || 'unspecified'; (byHw[hw] = byHw[hw] || []).push(item); });
      body = Object.entries(byHw).map(([hw, items]) => `<div class="hw-group-hdr">${esc(hw)}</div>${renderGroup(items)}`).join('');
    } else {
      body = renderGroup(valid);
    }
    return `<div class="panel"><div class="panel-title"><span>${esc(title)}</span><span class="panel-sub">${esc(sub)}</span></div>${body}</div>`;
  };
  const pickOverlap = r => ((r.perf && r.perf.overlap) || []).slice(-1)[0] || {};
  const pickSess = r => ((r.perf && r.perf.sessions) || [])[0] || {};
  const pickPrefill = r => ((r.perf && r.perf.prefill) || []).slice(-1)[0] || {};
  const pickDecode = r => ((r.perf && r.perf.decode) || []).find(d => d.prompt_kind === 'code' && d.concurrency === 4) || ((r.perf && r.perf.decode) || []).slice(-1)[0] || {};
  const panels = [
    mkBars('Multi-Bot Overlap Decode Speed', 'higher is better', runs, r => pickOverlap(r).active_overlap_decode_tok_s_median, v => v.toFixed(1) + ' tok/s'),
    mkBars('Max Inter-Token Stutter (ITL)', 'lower is better', runs, r => pickOverlap(r).active_overlap_max_itl_s, v => v.toFixed(2) + ' s'),
    mkBars('Cold Wakeup TTFT (median)', 'lower is better', runs, r => pickOverlap(r).wake_ttft_median_s, v => v.toFixed(1) + ' s'),
    mkBars('Multi-Session Resume TTFT (median)', 'lower is better', runs, r => pickSess(r).resume_ttft_median_s, v => v.toFixed(2) + ' s'),
    mkBars('Max-Depth Decode Throughput', 'higher is better', runs, r => pickPrefill(r).depth_decode_tok_s, v => v.toFixed(1) + ' tok/s'),
    mkBars('Max-Depth Warm Prefix TTFT', 'lower is better', runs, r => pickPrefill(r).warm_ttft_s, v => v.toFixed(2) + ' s'),
    mkBars('Concurrent Code Decode (aggregate)', 'higher is better', runs, r => pickDecode(r).aggregate_tok_s, v => v.toFixed(1) + ' tok/s'),
    mkBars('Visible Output Decode Speed', 'higher is better', runs, r => pickDecode(r).per_stream_visible_median_tok_s, v => v.toFixed(1) + ' tok/s'),
  ].filter(Boolean);
  return `
    <div class="head-row">
      <div><h1 class="title">Performance &amp; Contention</h1><div class="sub">${perfCoverageCount()} of ${allRuns.length} runs have perf benchmarks</div></div>
      ${renderFilterBar()}
    </div>
    ${panels.length ? `<div class="grid-2">${panels.join('')}</div>` : '<div class="empty-state">No perf track records found in the supplied runs.</div>'}
  `;
}

function stopSwim() { if (swimTimer) clearInterval(swimTimer); swimTimer = null; }
function filteredSwimCases() {
  const all = DATA.swimlane_cases || [];
  return swimTrackFilter === 'all' ? all : all.filter(c => c.track === swimTrackFilter);
}
function renderSwimlane() {
  const allCases = DATA.swimlane_cases || [];
  if (!allCases.length) return `<div class="head-row"><h1 class="title">Case Swimlane</h1></div><div class="empty-state">No case transcripts available.</div>`;
  const tracks = [...new Set(allCases.map(c => c.track))];
  const visible = filteredSwimCases();
  if (swimCaseIdx >= visible.length) swimCaseIdx = 0;
  const cur = visible[swimCaseIdx];
  const maxTime = Math.max(1, ...cur.runs.map(r => Number(r.total_s || 1)));
  const trackOpts = ['all', ...tracks].map(t => `<option value="${t}" ${swimTrackFilter === t ? 'selected' : ''}>${t === 'all' ? 'All tracks' : trackLabel(t)}</option>`).join('');
  const caseOpts = visible.map((c, idx) => `<option value="${idx}" ${idx === swimCaseIdx ? 'selected' : ''}>[${trackLabel(c.track)}] ${c.case_id} (${c.runs.map(r => `${r.checks_passed}/${r.checks_total}`).join(' vs ')})</option>`).join('');
  const rows = cur.runs.map((r, rIdx) => {
    const segs = r.steps.map((st, sIdx) => {
      const pct = (Number(st.dur_s || 0.2) / maxTime) * 100;
      const faded = swimClock > 0 && (Number(st.elapsed_s || 0) - Number(st.dur_s || 0)) > swimClock ? 'opacity:0.22;' : '';
      return `<div class="seg-block seg-${st.kind}" style="width:${pct}%;${faded}" data-r="${rIdx}" data-s="${sIdx}" title="Step ${st.step}: ${esc(st.phase)} (${st.dur_s}s)"></div>`;
    }).join('');
    const ph = swimClock > 0 ? `<div class="playhead" style="left:${Math.min(100, (swimClock / maxTime) * 100)}%"></div>` : '';
    const stopTag = r.stop_reason && r.stop_reason !== 'completed' ? ` | ${r.stop_reason}` : '';
    return `<div class="swim-row">
      <div class="swim-head">
        <div class="bar-lbl"><strong>${esc(r.label)}</strong> <span class="sub">(${esc(r.hardware)})</span></div>
        <div class="sub">${r.status.toUpperCase()} | ${r.checks_passed}/${r.checks_total} chk | ${r.steps.length} segs | ${r.total_s}s${esc(stopTag)}</div>
      </div>
      <div class="swim-bar">${segs}${ph}</div>
    </div>`;
  }).join('');
  return `
    <div class="head-row">
      <div><h1 class="title">Case Swimlane: ${esc(trackLabel(cur.track))} / ${esc(cur.case_id)}</h1></div>
      <div class="head-actions interactive-only">
        <button class="btn" id="btnSwimPlay">${swimTimer ? 'Pause' : 'Play Race'}</button>
        <button class="btn" id="btnSwimReset">Reset</button>
        <span class="sub">${swimClock.toFixed(0)}s / ${Math.round(maxTime)}s</span>
      </div>
    </div>
    <div class="control-strip interactive-only">
      <select class="sel" id="swimTrackSel">${trackOpts}</select>
      <select class="sel" id="swimCaseSel" style="flex:1;min-width:240px;">${caseOpts}</select>
    </div>
    <div class="legend">
      <span class="dot-lbl"><span class="swatch seg-prefill"></span>Prefill</span>
      <span class="dot-lbl"><span class="swatch seg-read"></span>Read / Nav</span>
      <span class="dot-lbl"><span class="swatch seg-edit"></span>Edit / Click</span>
      <span class="dot-lbl"><span class="swatch seg-test"></span>Tests / Pass</span>
      <span class="dot-lbl"><span class="swatch seg-error"></span>Error / Fail</span>
      <span class="dot-lbl"><span class="swatch seg-summary"></span>Reasoning</span>
    </div>
    <div class="panel">${rows}</div>
    <div class="inspector interactive-only" id="swimDetail">Click any timeline segment above to inspect step action, duration, and token counts.</div>
  `;
}

function renderRuler() {
  const ru = DATA.ruler || { curves: [], maps: [] };
  if (!ru.curves.length && !ru.maps.length) return `<div class="head-row"><h1 class="title">RULER Depth</h1></div><div class="empty-state">No RULER track records found.</div>`;
  const allDepths = [...new Set(ru.curves.flatMap(c => c.points.map(p => p.depth)))].sort((a, b) => a - b);
  const W = 760, H = 260, padL = 50, padR = 26, padT = 20, padB = 40;
  const sx = d => allDepths.length <= 1 ? (padL + W - padR) / 2 : padL + (allDepths.indexOf(d) / (allDepths.length - 1)) * (W - padL - padR);
  const sy = v => H - padB - (v / 100) * (H - padT - padB);
  const lines = ru.curves.map((c, ci) => {
    const col = COLORS[ci % COLORS.length];
    const d = c.points.map((p, i) => `${i === 0 ? 'M' : 'L'}${sx(p.depth)},${sy(p.score_pct)}`).join(' ');
    const dots = c.points.map(p => `<circle cx="${sx(p.depth)}" cy="${sy(p.score_pct)}" r="4" fill="${col}"><title>${esc(c.label)} @ ${Math.round(p.depth / 1024)}k: ${p.score_pct}%</title></circle>`).join('');
    return `<path d="${d}" fill="none" stroke="${col}" stroke-width="2.5" />${dots}`;
  }).join('');
  const xLabels = allDepths.map(d => `<text x="${sx(d)}" y="${H - 12}" text-anchor="middle" fill="#8b95a9" font-size="11" font-family="monospace">${Math.round(d >= 1024 && d % 1024 === 0 ? d / 1024 : d / 1000)}k</text>`).join('');
  const yLabels = [0, 50, 100].map(v => `<line x1="${padL}" y1="${sy(v)}" x2="${W - padR}" y2="${sy(v)}" stroke="#252c3c" stroke-dasharray="3,3" /><text x="${padL - 8}" y="${sy(v) + 4}" text-anchor="end" fill="#8b95a9" font-size="11" font-family="monospace">${v}%</text>`).join('');
  const legend = ru.curves.map((c, i) => `<span class="dot-lbl"><span class="swatch" style="background:${COLORS[i % COLORS.length]}"></span>${esc(c.label)}</span>`).join('');
  const mapsHtml = ru.maps.slice(0, 8).map(m => {
    const bars = m.models.map(md => {
      const col = md.passed ? 'var(--green)' : 'var(--red)';
      const pins = m.positions.map(p => `<div class="depth-pin" style="left:${p * 100}%;background:${col};" title="${esc(md.label)} @ ${(p * 100).toFixed(1)}%: ${md.checks}"></div>`).join('');
      return `<div><div class="bar-head"><span class="bar-lbl">${esc(md.label)}</span><span class="bar-val">${md.checks} (${md.score_pct}%)</span></div><div class="depth-bar-wrap">${pins}</div></div>`;
    }).join('');
    return `<div style="margin-bottom:14px;"><div style="font-weight:600;font-size:12.5px;margin-bottom:4px;">${esc(m.case_id)}</div>${bars}</div>`;
  }).join('');
  return `<div class="head-row"><h1 class="title">RULER Effective-Context Curve</h1></div>
    <div class="legend">${legend}</div>
    <div class="grid-2">
      <div class="panel"><div class="panel-title"><span>Mean Score vs Context Depth</span></div><svg viewBox="0 0 ${W} ${H}" style="width:100%;height:auto;display:block;">${yLabels}${xLabels}${lines}</svg></div>
      <div class="panel"><div class="panel-title"><span>Needle Position Radar</span></div>${mapsHtml}</div>
    </div>`;
}

function renderLegal() {
  const contracts = (DATA.legal && DATA.legal.contracts) || [];
  if (!contracts.length) return `<div class="head-row"><h1 class="title">CUAD Legal Audit</h1></div><div class="empty-state">No legal (CUAD) track records found.</div>`;
  if (legalContractIdx >= contracts.length) legalContractIdx = 0;
  const c = contracts[legalContractIdx];
  if (legalModelIdx >= c.models.length) legalModelIdx = 0;
  const m = c.models[legalModelIdx];
  const failReasonMap = {};
  (m.failure_reasons || []).forEach(r => { const idx = r.indexOf(':'); if (idx > 0) failReasonMap[r.slice(idx + 1)] = r.slice(0, idx); });
  const entries = Object.entries(m.checks || {});
  if (!legalSelectedCat && entries.length) legalSelectedCat = entries[0][0];
  const tiles = entries.map(([cat, ok]) => {
    const reason = failReasonMap[cat] || (ok ? 'pass' : 'fail');
    const tagCls = ok ? 'tag-pass' : (reason === 'false_positive' ? 'tag-fp' : 'tag-fail');
    return `<div class="cuad-tile ${cat === legalSelectedCat ? 'selected' : ''}" data-cat="${esc(cat)}"><span>${esc(cat)}</span><span class="tag ${tagCls}">${esc(reason)}</span></div>`;
  }).join('');
  const cOpts = contracts.map((item, i) => `<option value="${i}" ${i === legalContractIdx ? 'selected' : ''}>${esc(item.case_id)} (${item.estimated_tokens.toLocaleString()} tok)</option>`).join('');
  const mOpts = c.models.map((item, i) => `<option value="${i}" ${i === legalModelIdx ? 'selected' : ''}>${esc(item.label)} (${item.score_pct}%)</option>`).join('');
  const selReason = failReasonMap[legalSelectedCat] || (m.checks[legalSelectedCat] ? 'passed' : 'failed');
  return `<div class="head-row"><h1 class="title">CUAD v1 Full-Contract Audit</h1></div>
    <div class="control-strip"><select class="sel" id="legalContractSel" style="flex:1;min-width:240px;">${cOpts}</select><select class="sel" id="legalModelSel">${mOpts}</select></div>
    <div class="panel"><div class="cuad-grid">${tiles}</div></div>
    <div class="inspector">${esc(`Contract: ${c.contract_title} (~${c.estimated_tokens.toLocaleString()} tok)\nModel: ${m.label} | Score: ${m.score_pct}% | Presence F1: ${m.presence_f1} | Grounded Recall: ${m.grounded_recall}\nSelected: ${legalSelectedCat} -> ${selReason}`)}</div>`;
}

function bindSwimEvents() {
  const stage = document.getElementById('stage');
  const visible = filteredSwimCases();
  const cur = visible[swimCaseIdx];
  if (!cur) return;
  const maxTime = Math.max(1, ...cur.runs.map(r => Number(r.total_s || 1)));
  const tSel = document.getElementById('swimTrackSel');
  const cSel = document.getElementById('swimCaseSel');
  if (tSel) tSel.onchange = e => { stopSwim(); swimClock = 0; swimTrackFilter = e.target.value; swimCaseIdx = 0; render(); };
  if (cSel) cSel.onchange = e => { stopSwim(); swimClock = 0; swimCaseIdx = Number(e.target.value); render(); };
  const btnPlay = document.getElementById('btnSwimPlay');
  const btnReset = document.getElementById('btnSwimReset');
  if (btnPlay) btnPlay.onclick = () => {
    if (swimTimer) { stopSwim(); stage.innerHTML = renderSwimlane(); bindSwimEvents(); return; }
    if (swimClock >= maxTime) swimClock = 0;
    swimTimer = setInterval(() => {
      swimClock += Math.max(1.5, maxTime / 60);
      if (swimClock >= maxTime) { swimClock = maxTime; stopSwim(); }
      stage.innerHTML = renderSwimlane();
      bindSwimEvents();
    }, 120);
    stage.innerHTML = renderSwimlane();
    bindSwimEvents();
  };
  if (btnReset) btnReset.onclick = () => { stopSwim(); swimClock = 0; stage.innerHTML = renderSwimlane(); bindSwimEvents(); };
  stage.querySelectorAll('.seg-block').forEach(seg => {
    seg.onclick = () => {
      const r = cur.runs[Number(seg.dataset.r)];
      const st = r.steps[Number(seg.dataset.s)];
      document.getElementById('swimDetail').textContent =
        `${r.label} | Step ${st.step} (${st.phase})\nAction: ${st.summary}\nDuration: ${st.dur_s}s (elapsed ${st.elapsed_s}s) | Status: ${st.ok ? 'OK' : 'ERROR'} | Reasoning: ${st.reasoning_tokens} tok | Visible: ${st.visible_tokens} tok`;
    };
  });
}

function updateTopBar() {
  const badge = document.getElementById('suiteBadge');
  if (badge) badge.textContent = IS_V04 ? 'v0.4' : 'legacy';
  const perfN = perfCoverageCount();
  const totalRuns = (DATA.runs || []).length;
  const showPerfTab = Boolean(CAPS.has_perf) && (perfN >= 2 || (totalRuns === 1 && perfN === 1));
  const showMap = {
    overview: true,
    tradeoffs: true,
    pareto: true,
    swimlane: Boolean(CAPS.has_swimlane),
    contention: showPerfTab,
    ruler: Boolean(CAPS.has_ruler),
    legal: Boolean(CAPS.has_legal),
  };
  const effectiveTab = PARETO_CARD_X[activeView] ? 'pareto' : (activeView === 'pillars' ? 'overview' : activeView);
  document.querySelectorAll('#viewTabs button').forEach(b => {
    const v = b.dataset.view;
    b.classList.toggle('hidden-tab', showMap[v] === false);
    b.classList.toggle('active', v === effectiveTab);
  });

  const pSel = document.getElementById('presetSel');
  if (pSel) {
    const opts = presetList().map(p => `<option value="${p.key}" ${activePreset === p.key ? 'selected' : ''}>${esc(p.label)}</option>`);
    if (activePreset === 'custom') opts.push(`<option value="custom" selected>Custom</option>`);
    pSel.innerHTML = opts.join('');
  }
  const btnTune = document.getElementById('btnTune');
  if (btnTune) {
    const { tracks, activeCount } = normalizedTrackWeights();
    btnTune.textContent = weightDrawerOpen ? `Tune Tracks (${activeCount}/${tracks.length})` : 'Tune Tracks';
    btnTune.classList.toggle('active', weightDrawerOpen);
  }
  const aSel = document.getElementById('aspectSel');
  if (aSel) aSel.value = activeAspect;
}

function bindCommonEvents(stage) {
  stage.querySelectorAll('[data-ram]').forEach(b => { b.onclick = () => { ramCap = b.dataset.ram; render(); }; });
  const hwSel = document.getElementById('hwSel');
  if (hwSel) hwSel.onchange = e => { hwFilter = e.target.value; render(); };
  const btnSh = document.getElementById('btnScopeShared');
  if (btnSh) btnSh.onclick = () => { scoreScope = scoreScope === 'shared' ? 'all' : 'shared'; render(); };
  const btnAllOn = document.getElementById('btnWeightsAllOn');
  if (btnAllOn) btnAllOn.onclick = () => {
    allPresentTracks().forEach(t => { trackWeights[t] = { enabled: true, weight: (trackWeights[t] || { weight: 10 }).weight }; });
    activePreset = 'custom';
    render();
  };
  const btnCopy = document.getElementById('btnWeightsCopyUrl');
  if (btnCopy) btnCopy.onclick = () => {
    const parts = allPresentTracks().map(t => {
      const st = trackWeights[t] || { enabled: true, weight: 10 };
      return `${t}:${st.enabled ? st.weight : 0}`;
    });
    const qs = new URLSearchParams(window.location.search);
    qs.delete('preset');
    qs.set('view', activeView);
    qs.set('w', parts.join(','));
    if (activeView === 'pareto' && paretoX) qs.set('x', paretoX);
    else qs.delete('x');
    if (scoreScope === 'shared') qs.set('scope', 'shared');
    else qs.delete('scope');
    const url = `${window.location.origin}${window.location.pathname}?${qs.toString()}`;
    if (navigator.clipboard && navigator.clipboard.writeText) navigator.clipboard.writeText(url);
    btnCopy.textContent = 'Copied!';
    setTimeout(() => { btnCopy.textContent = 'Copy Share URL'; }, 1200);
  };
  stage.querySelectorAll('[data-toggle-track]').forEach(cb => {
    cb.onchange = () => {
      const k = cb.dataset.toggleTrack;
      if (!trackWeights[k]) trackWeights[k] = { enabled: cb.checked, weight: 10 };
      else trackWeights[k].enabled = cb.checked;
      activePreset = 'custom';
      render();
    };
  });
  stage.querySelectorAll('[data-slide-track]').forEach(sl => {
    sl.oninput = () => {
      const k = sl.dataset.slideTrack;
      if (!trackWeights[k]) trackWeights[k] = { enabled: true, weight: parseFloat(sl.value) };
      else trackWeights[k].weight = parseFloat(sl.value);
      activePreset = 'custom';
      render();
    };
  });
}

function render() {
  stopSwim();
  updateTopBar();
  const stage = document.getElementById('stage');
  stage.className = 'stage' + (activeAspect !== 'full' ? ' aspect-' + activeAspect : '');

  if (activeView === 'overview') {
    stage.innerHTML = renderOverview();
    bindCommonEvents(stage);
    stage.querySelectorAll('[data-ov-mode]').forEach(b => { b.onclick = () => { overviewMode = b.dataset.ovMode; if (overviewMode === 'summary' && sortCol.startsWith('trk:')) sortCol = 'score'; render(); }; });
    stage.querySelectorAll('th[data-sort]').forEach(th => {
      th.onclick = () => {
        const k = th.dataset.sort;
        if (sortCol === k) sortAsc = !sortAsc;
        else { sortCol = k; sortAsc = (k === 'mem' || k === 'time' || k === 'tok'); }
        render();
      };
    });
    stage.querySelectorAll('[data-open]').forEach(tr => {
      tr.onclick = () => { const i = Number(tr.dataset.open); openRowIdx = openRowIdx === i ? null : i; render(); };
    });
  } else if (activeView === 'tradeoffs') {
    stage.innerHTML = renderTradeoffs();
    bindCommonEvents(stage);
    stage.querySelectorAll('[data-midx]').forEach(el => {
      el.onclick = () => { const i = Number(el.dataset.midx); pinnedIdx = pinnedIdx === i ? null : i; render(); };
    });
    stage.querySelectorAll('[data-tmode]').forEach(b => { b.onclick = () => { timeMode = b.dataset.tmode; render(); }; });
    stage.querySelectorAll('[data-kmode]').forEach(b => { b.onclick = () => { tokMode = b.dataset.kmode; render(); }; });
  } else if (activeView === 'pareto' || PARETO_CARD_X[activeView]) {
    const forcedX = PARETO_CARD_X[activeView] || null;
    stage.innerHTML = renderPareto(forcedX);
    bindCommonEvents(stage);
    stage.querySelectorAll('[data-par-x]').forEach(b => { b.onclick = () => { activeView = 'pareto'; paretoX = b.dataset.parX; paretoScale = 'auto'; render(); }; });
    const bSc = document.getElementById('btnParetoScale');
    if (bSc) bSc.onclick = () => { paretoScale = bSc.textContent === 'Log2' ? 'linear' : 'log'; render(); };
    const bFr = document.getElementById('btnFrontier');
    if (bFr) bFr.onclick = () => { showFrontier = !showFrontier; render(); };
    stage.querySelectorAll('[data-midx]').forEach(el => {
      el.onclick = () => { const i = Number(el.dataset.midx); pinnedIdx = pinnedIdx === i ? null : i; render(); };
    });
  } else if (activeView === 'pillars') {
    stage.innerHTML = renderPillars();
    bindCommonEvents(stage);
  } else if (activeView === 'contention') {
    stage.innerHTML = renderContention();
    bindCommonEvents(stage);
  } else if (activeView === 'swimlane') {
    stage.innerHTML = renderSwimlane();
    bindSwimEvents();
  } else if (activeView === 'ruler') {
    stage.innerHTML = renderRuler();
  } else if (activeView === 'legal') {
    stage.innerHTML = renderLegal();
    const cs = document.getElementById('legalContractSel');
    const ms = document.getElementById('legalModelSel');
    if (cs) cs.onchange = e => { legalContractIdx = Number(e.target.value); legalSelectedCat = null; render(); };
    if (ms) ms.onchange = e => { legalModelIdx = Number(e.target.value); render(); };
    stage.querySelectorAll('.cuad-tile').forEach(t => { t.onclick = () => { legalSelectedCat = t.dataset.cat; render(); }; });
  }
}

document.querySelectorAll('#viewTabs button').forEach(b => {
  b.onclick = () => { activeView = b.dataset.view; render(); };
});
document.getElementById('presetSel').onchange = e => {
  if (e.target.value !== 'custom') { applyWeightPreset(e.target.value); render(); }
};
document.getElementById('btnTune').onclick = () => { weightDrawerOpen = !weightDrawerOpen; render(); };
document.getElementById('aspectSel').onchange = e => { activeAspect = e.target.value; render(); };

render();
</script>
</body>
</html>
"""

def render_report_html(report_data: dict[str, Any]) -> str:
    payload_json = json.dumps(report_data, ensure_ascii=False).replace("</script>", "<\\/script>")
    return _REPORT_HTML_TEMPLATE.replace("__PAYLOAD_JSON__", payload_json)


def render_social_cards(
    report_html_path: Path | str,
    out_dir: Path | str,
    *,
    aspect: str = "16:9",
    views: list[str] | None = None,
    device_scale_factor: int = 2,
) -> dict[str, Path]:
    """Headlessly capture crisp PNG cards from report.html via Playwright."""
    from playwright.sync_api import sync_playwright

    if aspect not in ASPECT_VIEWPORTS:
        raise ValueError(f"Unsupported aspect ratio {aspect!r}; choose from {sorted(ASPECT_VIEWPORTS)}")
    width, height = ASPECT_VIEWPORTS[aspect]
    html_path = Path(report_html_path).resolve()
    target_dir = Path(out_dir).resolve()
    target_dir.mkdir(parents=True, exist_ok=True)
    selected_views = list(views) if views else list(_CARD_VIEWS)
    aspect_slug = aspect.replace(":", "x")

    written: dict[str, Path] = {}
    with sync_playwright() as p:
        try:
            browser = p.chromium.launch()
        except Exception:
            browser = p.chromium.launch(channel="chrome")
        context = browser.new_context(
            viewport={"width": width, "height": height},
            device_scale_factor=device_scale_factor,
        )
        page = context.new_page()
        for view in selected_views:
            url = f"file://{html_path}?view={view}&aspect={aspect_slug}&card=1"
            page.goto(url, wait_until="load")
            page.wait_for_timeout(150)
            if page.locator(".empty-state").count() > 0:
                continue
            out_png = target_dir / f"{view}_{aspect_slug}.png"
            page.screenshot(path=str(out_png), full_page=False)
            written[view] = out_png
        context.close()
        browser.close()
    return written
