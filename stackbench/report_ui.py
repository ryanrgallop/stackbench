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
    "memory",
    "heatmap",
    "pillars",
    "pareto",
    "case_time",
    "comp_tokens",
    "total_tokens",
    "memory_speed",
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
    --bg: #090b10;
    --surface: #11151e;
    --surface-2: #171c28;
    --panel: #0c1018;
    --border: #232b3b;
    --border-soft: #1a2130;
    --text: #eef2f8;
    --muted: #8b95a9;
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
    font-size: 14px;
    line-height: 1.45;
    -webkit-font-smoothing: antialiased;
  }
  body.card-mode .toolbar,
  body.card-mode .interactive-only { display: none !important; }
  body.card-mode .canvas-wrap { padding: 0; min-height: 100vh; align-items: stretch; }
  body.card-mode .stage {
    max-width: none !important;
    width: 100%;
    min-height: 100vh;
    border: none;
    border-radius: 0;
    padding: 26px 34px;
    display: flex;
    flex-direction: column;
  }
  .toolbar {
    position: sticky;
    top: 0;
    z-index: 20;
    background: rgba(9, 11, 16, 0.94);
    backdrop-filter: blur(8px);
    border-bottom: 1px solid var(--border);
    padding: 11px 20px;
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 10px;
  }
  .brand-wrap { display: flex; align-items: baseline; gap: 8px; }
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
  .tabs, .aspects {
    display: flex;
    flex-wrap: wrap;
    gap: 3px;
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 3px;
  }
  .tabs button, .aspects button {
    background: transparent;
    color: var(--muted);
    border: none;
    border-radius: 6px;
    padding: 6px 11px;
    font-size: 12.5px;
    font-weight: 500;
    cursor: pointer;
    white-space: nowrap;
  }
  .tabs button.active, .aspects button.active {
    background: var(--surface-2);
    color: var(--text);
    box-shadow: inset 0 0 0 1px var(--border);
  }
  .tabs button.hidden-tab { display: none; }
  .canvas-wrap {
    display: flex;
    justify-content: center;
    padding: 20px;
  }
  .stage {
    width: 100%;
    max-width: 1380px;
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 22px 24px;
  }
  .stage.aspect-16x9 { max-width: 1280px; aspect-ratio: 16 / 9; overflow: auto; }
  .stage.aspect-1x1 { max-width: 780px; aspect-ratio: 1 / 1; overflow: auto; }
  .stage.aspect-4x5 { max-width: 700px; aspect-ratio: 4 / 5; overflow: auto; }
  .stage.aspect-9x16 { max-width: 460px; aspect-ratio: 9 / 16; overflow: auto; }
  .stage-head {
    display: flex;
    justify-content: space-between;
    align-items: baseline;
    flex-wrap: wrap;
    gap: 10px;
    margin-bottom: 14px;
    padding-bottom: 12px;
    border-bottom: 1px solid var(--border);
  }
  .stage-title { font-size: 18px; font-weight: 600; margin: 0; letter-spacing: -0.015em; }
  .stage-meta { font-family: var(--mono); font-size: 12px; color: var(--muted); }
  .controls-row {
    display: flex;
    flex-wrap: wrap;
    gap: 6px;
    align-items: center;
    margin-bottom: 14px;
  }
  .ctrl-group {
    display: inline-flex;
    flex-wrap: wrap;
    gap: 4px;
    align-items: center;
    padding-right: 8px;
    margin-right: 4px;
    border-right: 1px solid var(--border-soft);
  }
  .ctrl-group:last-child { border-right: none; padding-right: 0; margin-right: 0; }
  .ctrl-lbl {
    font-family: var(--mono);
    font-size: 11px;
    color: var(--dim);
    margin-right: 3px;
  }
  select.ctrl-select {
    background: var(--panel);
    color: var(--text);
    border: 1px solid var(--border);
    border-radius: 6px;
    padding: 5px 9px;
    font-size: 12px;
    max-width: 100%;
  }
  .btn {
    background: var(--surface-2);
    color: var(--muted);
    border: 1px solid var(--border);
    border-radius: 6px;
    padding: 5px 10px;
    font-size: 12px;
    font-weight: 500;
    cursor: pointer;
  }
  .btn:hover { color: var(--text); border-color: #364158; }
  .btn.active {
    background: rgba(56, 189, 248, 0.12);
    border-color: var(--blue);
    color: #e0f2fe;
  }
  .table-wrap { overflow-x: auto; }
  table {
    width: 100%;
    border-collapse: collapse;
    font-family: var(--mono);
    font-size: 12px;
  }
  th, td {
    padding: 9px 9px;
    border-bottom: 1px solid var(--border-soft);
    text-align: right;
    vertical-align: middle;
  }
  th {
    color: var(--muted);
    font-weight: 500;
    cursor: pointer;
    user-select: none;
    white-space: nowrap;
    border-bottom: 1px solid var(--border);
  }
  th:hover { color: var(--text); }
  th:first-child, td:first-child {
    text-align: left;
    font-family: var(--sans);
    min-width: 240px;
    white-space: normal;
  }
  .model-name {
    font-weight: 600;
    color: var(--text);
    font-size: 13px;
    word-break: break-word;
    display: flex;
    align-items: center;
    gap: 7px;
  }
  .model-sub {
    font-family: var(--mono);
    font-size: 11px;
    color: var(--muted);
    margin-top: 2px;
    white-space: normal;
  }
  .cell-pill {
    display: inline-block;
    min-width: 72px;
    padding: 4px 8px;
    border-radius: 6px;
    text-align: center;
    font-weight: 600;
    white-space: nowrap;
  }
  .mem-cell {
    font-family: var(--mono);
    font-size: 11.5px;
    color: #cbd5e1;
    white-space: nowrap;
  }
  .mem-cell .dim { color: var(--dim); }
  .grid-2 {
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 14px;
  }
  .grid-3 {
    display: grid;
    grid-template-columns: repeat(3, 1fr);
    gap: 10px;
  }
  @media (max-width: 900px) {
    .grid-2, .grid-3 { grid-template-columns: 1fr; }
    .canvas-wrap { padding: 10px; }
    .stage { padding: 14px 14px; }
  }
  .panel {
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 14px 16px;
  }
  .panel-title {
    font-size: 13.5px;
    font-weight: 600;
    margin: 0 0 12px 0;
    display: flex;
    justify-content: space-between;
    align-items: baseline;
    flex-wrap: wrap;
    gap: 8px;
  }
  .panel-sub {
    font-family: var(--mono);
    font-size: 11.5px;
    color: var(--muted);
    font-weight: 400;
  }
  .bar-item { margin-bottom: 12px; }
  .bar-item:last-child { margin-bottom: 0; }
  .bar-head {
    display: flex;
    justify-content: space-between;
    align-items: baseline;
    gap: 10px;
    margin-bottom: 4px;
    font-size: 12px;
  }
  .bar-lbl {
    color: #dbe4f0;
    word-break: break-word;
    line-height: 1.3;
    display: flex;
    align-items: center;
    gap: 6px;
    flex-wrap: wrap;
  }
  .bar-val {
    font-family: var(--mono);
    font-weight: 600;
    color: var(--text);
    white-space: nowrap;
  }
  .bar-outer {
    width: 100%;
    height: 10px;
    background: #161b26;
    border-radius: 4px;
    overflow: hidden;
  }
  .bar-inner { height: 100%; border-radius: 4px; }
  .sub-chips {
    display: flex;
    flex-wrap: wrap;
    gap: 6px;
    margin-top: 5px;
  }
  .sub-chip {
    font-family: var(--mono);
    font-size: 10.5px;
    color: var(--muted);
    background: #131926;
    border: 1px solid var(--border-soft);
    border-radius: 4px;
    padding: 1px 6px;
    white-space: nowrap;
  }
  .sub-chip strong { color: #cbd5e1; font-weight: 600; }
  .hw-group-hdr {
    font-family: var(--mono);
    font-size: 11px;
    color: var(--blue);
    border-bottom: 1px solid #1e2536;
    padding-bottom: 3px;
    margin: 10px 0 8px;
  }
  .hw-group-hdr:first-of-type { margin-top: 2px; }
  .banner {
    background: #141b29;
    border: 1px solid #26324a;
    border-radius: 8px;
    padding: 8px 12px;
    font-size: 12px;
    color: #cbd5e1;
    margin-bottom: 12px;
  }
  .legend {
    display: flex;
    flex-wrap: wrap;
    gap: 12px;
    font-family: var(--mono);
    font-size: 11.5px;
    color: var(--muted);
    margin-bottom: 12px;
  }
  .legend-card {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 10px;
    padding: 7px 10px;
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 7px;
    font-size: 12px;
    cursor: pointer;
  }
  .legend-card:hover { border-color: #3a4660; }
  .legend-card.frontier { border-color: rgba(56, 189, 248, 0.45); }
  .legend-left { min-width: 0; }
  .legend-name {
    font-weight: 600;
    color: var(--text);
    display: flex;
    align-items: center;
    gap: 6px;
    flex-wrap: wrap;
  }
  .legend-meta {
    font-family: var(--mono);
    font-size: 10.5px;
    color: var(--muted);
    margin-top: 2px;
  }
  .legend-right {
    font-family: var(--mono);
    text-align: right;
    white-space: nowrap;
  }
  .legend-score { font-weight: 700; font-size: 12.5px; color: var(--text); }
  .legend-mem { font-size: 11px; color: var(--muted); }
  .badge {
    font-family: var(--mono);
    font-size: 10px;
    padding: 1px 5px;
    border-radius: 4px;
    white-space: nowrap;
  }
  .badge-frontier { background: rgba(56, 189, 248, 0.16); color: #7dd3fc; border: 1px solid rgba(56, 189, 248, 0.35); }
  .badge-slice { background: rgba(245, 158, 11, 0.14); color: #fcd34d; border: 1px solid rgba(245, 158, 11, 0.30); }
  .badge-cap { background: rgba(239, 68, 68, 0.14); color: #fca5a5; border: 1px solid rgba(239, 68, 68, 0.28); }
  .dot-lbl { display: inline-flex; align-items: center; gap: 6px; }
  .swatch { width: 9px; height: 9px; border-radius: 3px; display: inline-block; flex-shrink: 0; }
  .swim-row { margin-bottom: 16px; }
  .swim-head {
    display: flex;
    justify-content: space-between;
    align-items: baseline;
    margin-bottom: 6px;
    gap: 10px;
    flex-wrap: wrap;
  }
  .swim-bar {
    height: 28px;
    background: #161b26;
    border: 1px solid var(--border);
    border-radius: 6px;
    display: flex;
    overflow: hidden;
    position: relative;
  }
  .seg-block {
    height: 100%;
    border-right: 1px solid rgba(9, 11, 16, 0.75);
    cursor: pointer;
    min-width: 3px;
  }
  .seg-block:hover { opacity: 0.85; outline: 1px solid #fff; z-index: 2; }
  .seg-prefill { background: var(--slate); }
  .seg-read { background: var(--blue); }
  .seg-edit { background: var(--amber); }
  .seg-test { background: var(--green); }
  .seg-error { background: var(--red); }
  .seg-summary { background: var(--purple); }
  .playhead {
    position: absolute;
    top: 0;
    bottom: 0;
    width: 2px;
    background: #ffffff;
    pointer-events: none;
  }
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
  .depth-bar-wrap {
    position: relative;
    height: 24px;
    background: #161b26;
    border: 1px solid var(--border);
    border-radius: 5px;
    margin: 5px 0 8px;
  }
  .depth-pin {
    position: absolute;
    top: 3px;
    width: 9px;
    height: 16px;
    border-radius: 3px;
    transform: translateX(-50%);
  }
  .cuad-grid {
    display: grid;
    grid-template-columns: repeat(auto-fill, minmax(195px, 1fr));
    gap: 6px;
  }
  .cuad-tile {
    padding: 7px 9px;
    border-radius: 6px;
    border: 1px solid var(--border);
    font-size: 12px;
    cursor: pointer;
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 8px;
    background: var(--panel);
  }
  .cuad-tile.selected { outline: 2px solid var(--blue); }
  .tag {
    font-family: var(--mono);
    font-size: 10.5px;
    padding: 2px 6px;
    border-radius: 4px;
    white-space: nowrap;
  }
  .tag-pass { background: rgba(34,197,94,0.16); color: var(--green); }
  .tag-fail { background: rgba(239,68,68,0.16); color: var(--red); }
  .tag-fp { background: rgba(236,72,153,0.18); color: var(--magenta); }
  .empty-state {
    padding: 28px 20px;
    text-align: center;
    color: var(--muted);
    font-family: var(--mono);
    font-size: 12.5px;
  }
  .stop-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(220px, 1fr));
    gap: 10px;
  }
  .stop-card {
    background: var(--surface);
    border: 1px solid var(--border-soft);
    border-radius: 7px;
    padding: 9px 11px;
  }
  .weight-drawer {
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 12px 14px;
    margin-bottom: 12px;
  }
  .weight-drawer.collapsed { display: none; }
  .weight-drawer-head {
    display: flex;
    justify-content: space-between;
    align-items: center;
    flex-wrap: wrap;
    gap: 8px;
    margin-bottom: 10px;
  }
  .weight-grid {
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    gap: 8px;
  }
  @media (max-width: 1020px) { .weight-grid { grid-template-columns: repeat(2, 1fr); } }
  @media (max-width: 580px) { .weight-grid { grid-template-columns: 1fr; } }
  .track-card {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 8px 10px;
    transition: opacity 0.12s, border-color 0.12s;
  }
  .track-card.disabled {
    opacity: 0.45;
    border-color: var(--border-soft);
  }
  .track-card-top {
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 6px;
    margin-bottom: 6px;
  }
  .track-toggle {
    display: flex;
    align-items: center;
    gap: 6px;
    cursor: pointer;
    user-select: none;
    font-size: 12.5px;
    font-weight: 600;
    color: var(--text);
  }
  .track-toggle input {
    accent-color: var(--blue);
    cursor: pointer;
    margin: 0;
  }
  .track-pct {
    font-family: var(--mono);
    font-size: 11.5px;
    font-weight: 600;
    color: var(--blue);
    white-space: nowrap;
  }
  .track-card.disabled .track-pct { color: var(--dim); }
  .track-slider-row {
    display: flex;
    align-items: center;
    gap: 8px;
  }
  .track-slider-row input[type="range"] {
    flex: 1;
    accent-color: var(--blue);
    cursor: pointer;
    height: 4px;
  }
  .track-raw {
    font-family: var(--mono);
    font-size: 11px;
    color: var(--muted);
    width: 34px;
    text-align: right;
  }
  .track-sub {
    font-family: var(--mono);
    font-size: 10px;
    color: var(--dim);
    margin-top: 3px;
  }
  .formula-bar {
    font-family: var(--mono);
    font-size: 11px;
    color: var(--muted);
    background: var(--panel);
    border: 1px solid var(--border-soft);
    border-radius: 6px;
    padding: 6px 10px;
    margin-bottom: 12px;
    display: flex;
    justify-content: space-between;
    flex-wrap: wrap;
    gap: 8px;
  }
  th.dim-col, td.dim-col { opacity: 0.35; }
</style>
</head>
<body>
<div class="toolbar">
  <div class="brand-wrap">
    <div class="brand">StackBench Report</div>
    <span class="brand-ver" id="suiteBadge"></span>
  </div>
  <div class="tabs" id="viewTabs">
    <button data-view="memory">Score vs Memory</button>
    <button data-view="heatmap">Scoreboard</button>
    <button data-view="pillars">Pillar Breakdown</button>
    <button data-view="pareto">Quality vs Speed</button>
    <button data-view="contention">Perf &amp; Contention</button>
    <button data-view="swimlane">Case Swimlane</button>
    <button data-view="ruler">RULER Depth</button>
    <button data-view="legal">CUAD Legal</button>
  </div>
  <div class="aspects" id="aspectTabs">
    <button class="active" data-aspect="full">Fluid</button>
    <button data-aspect="16x9">16:9</button>
    <button data-aspect="1x1">1:1</button>
    <button data-aspect="4x5">4:5</button>
    <button data-aspect="9x16">9:16</button>
  </div>
</div>

<div class="canvas-wrap">
  <div class="stage" id="stage"></div>
</div>

<script>
const DATA = __PAYLOAD_JSON__;
const COLORS = ['#38bdf8', '#22c55e', '#f59e0b', '#a78bfa', '#ec4899', '#14b8a6', '#f97316', '#eab308'];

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
  { key: 'coding', label: 'Coding', desc: 'Polyglot + Terminal-Bench' },
  { key: 'data_ctx', label: 'Data & Ctx', desc: 'LongBench v2' },
  { key: 'agent', label: 'Agent', desc: 'AgentDojo + BFCL v4' },
  { key: 'vision_gui', label: 'Vision & GUI', desc: 'WebArena + GUI Grounding + ChartQAPro' },
];

const V04_TRACK_ORDER = [
  'terminal_bench',
  'anchor',
  'webarena',
  'longbench_v2',
  'bfcl',
  'agentdojo',
  'image_reading',
  'gui_grounding',
  'oolong',
];
const LEGACY_TRACK_ORDER = [
  'reso_pipeline',
  'git_workflow',
  'anchor',
  'agent',
  'ruler',
  'legal',
  'structured',
  'vision',
  'web_workflow',
  'longctx',
];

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

let activeView = params.get('view') || (CAPS.has_memory ? 'memory' : 'heatmap');
let activeAspect = (params.get('aspect') || 'full').replace(':', 'x');
if (params.get('card') === '1') document.body.classList.add('card-mode');

let sortCol = 'weighted';
let scoreScope = params.get('scope') === 'shared' ? 'shared' : 'all';
let heatmapMode = 'pillars';
let hwFilter = 'all';
let paretoX = params.get('x') || 'c1';
let paretoY = params.get('y') || 'weighted';
let paretoScale = params.get('pscale') || 'linear';
let memoryY = params.get('y') || 'weighted';
let memoryScale = params.get('scale') || 'auto';
let memoryBasis = params.get('basis') || 'range';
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

function allPresentTracks() {
  const runs = DATA.runs || [];
  const baseOrder = IS_V04 ? V04_TRACK_ORDER : LEGACY_TRACK_ORDER;
  const seen = new Set();
  runs.forEach(r => {
    const trks = r.tracks || {};
    Object.entries(trks).forEach(([t, g]) => {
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
  list.push({ key: 'equal_pillars', label: 'Equal Pillars' });
  list.push({ key: 'equal_tracks', label: 'Equal Tracks' });
  list.push({ key: 'text_code', label: 'Text & Code' });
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
  if (key === 'coding' || key === 'data_ctx' || key === 'agent' || key === 'vision_gui') {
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
  } else if (urlY && urlY !== 'c1_speed' && urlY !== 'weighted') {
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
    memoryY = 'weighted';
    paretoY = 'weighted';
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
  tracks.forEach(t => {
    norm[t] = sum > 0 ? eff[t] / sum : 0;
  });
  return { tracks, norm, sum, activeCount };
}

function weightedTrackScore(rv) {
  const { tracks, norm, sum } = normalizedTrackWeights();
  if (sum <= 0) return null;
  let num = 0;
  let den = 0;
  tracks.forEach(t => {
    const w = norm[t];
    if (w <= 0) return;
    const g = (rv.tracks || {})[t];
    if (g && Number(g.checks_total || 0) > 0) {
      const rate = typeof g.checks_pass_rate === 'number' ? g.checks_pass_rate : (g.checks_passed / g.checks_total);
      num += 100 * rate * w;
      den += w;
    }
  });
  return den > 0 ? num / den : null;
}

function activeScoreTitle() {
  const { activeCount } = normalizedTrackWeights();
  if (activePreset === 'custom') return `Custom (${activeCount}T)`;
  return presetLabel(activePreset);
}

function weightSummaryText() {
  const { tracks, norm, activeCount } = normalizedTrackWeights();
  if (activeCount === 0) return 'No tracks enabled';
  const parts = tracks
    .filter(t => norm[t] > 0)
    .map(t => `${trackLabel(t)} ${Math.round(norm[t] * 100)}%`);
  return `${presetLabel(activePreset)}: ${parts.join(' · ')}`;
}

function renderWeightControlsHtml(extraRightHtml) {
  const { tracks, norm, activeCount } = normalizedTrackWeights();
  const presetBtns = presetList().map(p =>
    `<button class="btn ${activePreset === p.key ? 'active' : ''}" data-w-preset="${p.key}">${esc(p.label)}</button>`
  ).join('') + (activePreset === 'custom' ? `<button class="btn active" data-w-preset="custom" disabled>Custom</button>` : '');

  const cards = tracks.map(t => {
    const st = trackWeights[t] || { enabled: true, weight: 10 };
    const pctStr = (norm[t] * 100).toFixed(1).replace(/\.0$/, '');
    const rawStr = Number(st.weight).toFixed(1).replace(/\.0$/, '');
    const tier = TRACK_TIERS[t] || pillarOfTrack(t);
    return `<div class="track-card ${st.enabled ? '' : 'disabled'}" data-track-card="${esc(t)}">
      <div class="track-card-top">
        <label class="track-toggle">
          <input type="checkbox" data-toggle-track="${esc(t)}" ${st.enabled ? 'checked' : ''} />
          <span>${esc(trackLabel(t))}</span>
        </label>
        <span class="track-pct" data-pct-for="${esc(t)}">${st.enabled ? pctStr + '%' : 'OFF'}</span>
      </div>
      <div class="track-slider-row">
        <input type="range" min="1" max="50" step="0.5" value="${st.weight}" data-slide-track="${esc(t)}" ${st.enabled ? '' : 'disabled'} />
        <span class="track-raw" data-raw-for="${esc(t)}">${rawStr}</span>
      </div>
      <div class="track-sub">${esc(pillarOfTrack(t))} · ${esc(tier)}</div>
    </div>`;
  }).join('');

  return `
    <div class="controls-row interactive-only">
      <div class="ctrl-group">
        <span class="ctrl-lbl">Weights:</span>
        ${presetBtns}
      </div>
      <div class="ctrl-group">
        <button class="btn ${weightDrawerOpen ? 'active' : ''}" id="btnToggleWeightDrawer">Tune Tracks (${activeCount}/${tracks.length})</button>
        ${extraRightHtml || ''}
      </div>
    </div>
    <div class="weight-drawer interactive-only ${weightDrawerOpen ? '' : 'collapsed'}" id="weightDrawer">
      <div class="weight-drawer-head">
        <span class="stage-meta">Toggle any test set on/off or drag its relative weight (auto-normalized to 100%).</span>
        <div style="display:flex;gap:6px;flex-wrap:wrap;">
          <button class="btn" id="btnWeightsAllOn">All On</button>
          <button class="btn" id="btnWeightsCopyUrl">Copy Share URL</button>
        </div>
      </div>
      <div class="weight-grid">${cards}</div>
    </div>
    <div class="formula-bar">
      <span id="formulaBarText">${esc(weightSummaryText())}</span>
      <span>${scoreScope === 'shared' ? 'Strict shared-case intersection' : 'All scored checks'}</span>
    </div>
  `;
}

function updateWeightReadouts() {
  const { tracks, norm, activeCount } = normalizedTrackWeights();
  tracks.forEach(t => {
    const st = trackWeights[t] || { enabled: true, weight: 10 };
    const pctEl = document.querySelector(`[data-pct-for="${t}"]`);
    if (pctEl) pctEl.textContent = st.enabled ? `${(norm[t] * 100).toFixed(1).replace(/\.0$/, '')}%` : 'OFF';
    const rawEl = document.querySelector(`[data-raw-for="${t}"]`);
    if (rawEl) rawEl.textContent = Number(st.weight).toFixed(1).replace(/\.0$/, '');
  });
  const fb = document.getElementById('formulaBarText');
  if (fb) fb.textContent = weightSummaryText();
  const btn = document.getElementById('btnToggleWeightDrawer');
  if (btn) btn.textContent = `Tune Tracks (${activeCount}/${tracks.length})`;
  document.querySelectorAll('[data-w-preset]').forEach(b => {
    b.classList.toggle('active', b.dataset.wPreset === activePreset);
  });
}

function bindWeightEvents(onBodyRefresh) {
  document.querySelectorAll('[data-w-preset]').forEach(btn => {
    if (btn.disabled) return;
    btn.onclick = () => {
      applyWeightPreset(btn.dataset.wPreset);
      if (activeView === 'memory_speed') activeView = 'memory';
      memoryY = 'weighted';
      paretoY = 'weighted';
      render();
    };
  });
  const btnDrawer = document.getElementById('btnToggleWeightDrawer');
  if (btnDrawer) {
    btnDrawer.onclick = () => { weightDrawerOpen = !weightDrawerOpen; render(); };
  }
  const btnAllOn = document.getElementById('btnWeightsAllOn');
  if (btnAllOn) {
    btnAllOn.onclick = () => {
      allPresentTracks().forEach(t => {
        if (!trackWeights[t]) trackWeights[t] = { enabled: true, weight: 10 };
        else trackWeights[t].enabled = true;
      });
      activePreset = 'custom';
      render();
    };
  }
  const btnCopy = document.getElementById('btnWeightsCopyUrl');
  if (btnCopy) {
    btnCopy.onclick = () => {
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
  }
  document.querySelectorAll('[data-toggle-track]').forEach(cb => {
    cb.onchange = () => {
      const k = cb.dataset.toggleTrack;
      if (!trackWeights[k]) trackWeights[k] = { enabled: cb.checked, weight: 10 };
      else trackWeights[k].enabled = cb.checked;
      activePreset = 'custom';
      render();
    };
  });
  document.querySelectorAll('[data-slide-track]').forEach(sl => {
    sl.oninput = () => {
      const k = sl.dataset.slideTrack;
      if (!trackWeights[k]) trackWeights[k] = { enabled: true, weight: parseFloat(sl.value) };
      else trackWeights[k].weight = parseFloat(sl.value);
      activePreset = 'custom';
      updateWeightReadouts();
      if (onBodyRefresh) onBodyRefresh();
    };
  });
}

const esc = s => String(s ?? '').replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;');

function trackLabel(t) {
  return TRACK_LABELS[t] || t;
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
  if (run.quant && run.quant !== 'unspecified' && !s.toLowerCase().includes(run.quant.toLowerCase())) {
    const q = String(run.quant).replace(/^exl3-/i, '');
    if (!s.toLowerCase().includes(q.toLowerCase()) && !s.toLowerCase().includes('full')) {
      s = `${s} (${q})`;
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

function uniqueHardware() {
  return [...new Set((DATA.runs || []).map(r => r.hardware_profile || 'unspecified'))];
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

function stopSwim() {
  if (swimTimer) clearInterval(swimTimer);
  swimTimer = null;
}

function yMetricValue(rv, r, key) {
  if (key === 'weighted') return weightedTrackScore(rv);
  if (key === 'four_pillar') return typeof rv.composites.four_pillar_pct === 'number' ? rv.composites.four_pillar_pct : null;
  if (key === 'text_code') return typeof rv.composites.text_code_pct === 'number' ? rv.composites.text_code_pct : null;
  if (key === 'coding' || key === 'data_ctx' || key === 'agent' || key === 'vision_gui') {
    const p = (rv.pillars || {})[key];
    return p && typeof p.score_pct === 'number' ? p.score_pct : null;
  }
  if (key === 'c1_speed') {
    const ps = r.perf_summary || {};
    return typeof ps.c1_decode_tok_s === 'number' ? ps.c1_decode_tok_s : r.overall.median_decode_tok_s;
  }
  return rv.overall.checks_total ? (100 * rv.overall.checks_passed) / rv.overall.checks_total : null;
}

function yMetricLabel(key) {
  if (key === 'weighted') return `${activeScoreTitle()} (%)`;
  return {
    four_pillar: '4-Pillar Avg (%)',
    text_code: 'Text/Code 3-Pillar (%)',
    coding: 'Coding Pillar (%)',
    data_ctx: 'Data & Ctx Pillar (%)',
    agent: 'Agent Pillar (%)',
    vision_gui: 'Vision & GUI Pillar (%)',
    raw: 'Raw Checks (%)',
    c1_speed: 'Decode Speed (tok/s)',
  }[key] || 'Score (%)';
}

function computePareto(points, minimizeX) {
  const sorted = [...points].sort((a, b) => {
    const dx = minimizeX ? a.xRank - b.xRank : b.xRank - a.xRank;
    if (Math.abs(dx) > 1e-6) return dx;
    return b.yVal - a.yVal;
  });
  const frontierIds = new Set();
  const frontierPts = [];
  let bestY = -Infinity;
  for (const pt of sorted) {
    if (pt.yVal > bestY + 1e-6) {
      frontierIds.add(pt.idx);
      frontierPts.push(pt);
      bestY = pt.yVal;
    }
  }
  frontierPts.sort((a, b) => a.xRank - b.xRank);
  return { frontierIds, frontierPts };
}

function placeLabels(nodes, boxW, boxH, minX, maxX, minY, maxY) {
  const placed = [];
  const overlapArea = (a, b) => {
    const ox = Math.max(0, Math.min(a.x2, b.x2) - Math.max(a.x1, b.x1));
    const oy = Math.max(0, Math.min(a.y2, b.y2) - Math.max(a.y1, b.y1));
    return ox * oy;
  };
  const sorted = [...nodes].sort((a, b) => b.yVal - a.yVal || a.cx - b.cx);

  for (const n of sorted) {
    const estW = Math.min(280, Math.max(120, n.shortLabel.length * 7.4 + 18));
    const estH = 30;
    const myR = (n.rad || 12) + 6;
    const rightAnchor = n.px !== undefined ? Math.max(n.cx, n.px) : n.cx;
    const candidates = [
      { x1: n.cx - estW / 2, y1: n.cy - myR - estH - 4, anchor: 'middle' },
      { x1: rightAnchor + myR + 4, y1: n.cy - estH / 2, anchor: 'start' },
      { x1: n.cx - myR - estW - 4, y1: n.cy - estH / 2, anchor: 'end' },
      { x1: n.cx - estW / 2, y1: n.cy + myR + 6, anchor: 'middle' },
      { x1: n.cx - estW + myR, y1: n.cy - myR - estH - 4, anchor: 'end' },
      { x1: n.cx - myR, y1: n.cy - myR - estH - 4, anchor: 'start' },
      { x1: n.cx - estW + myR, y1: n.cy + myR + 6, anchor: 'end' },
      { x1: n.cx - myR, y1: n.cy + myR + 6, anchor: 'start' },
      { x1: rightAnchor + myR + 4, y1: n.cy - myR - estH, anchor: 'start' },
      { x1: rightAnchor + myR + 4, y1: n.cy + myR - 2, anchor: 'start' },
      { x1: n.cx - myR - estW - 4, y1: n.cy - myR - estH, anchor: 'end' },
      { x1: n.cx - myR - estW - 4, y1: n.cy + myR - 2, anchor: 'end' },
      { x1: n.cx - estW / 2, y1: n.cy - myR - estH - 30, anchor: 'middle' },
      { x1: n.cx - estW / 2, y1: n.cy + myR + 32, anchor: 'middle' },
    ];
    let chosen = null;
    let bestFallback = null;
    let bestPenalty = Infinity;
    for (const c of candidates) {
      let x1 = c.x1;
      let x2 = x1 + estW;
      let y1 = c.y1;
      let y2 = y1 + estH;
      if (x1 < minX) {
        const shift = minX - x1;
        x1 += shift;
        x2 += shift;
      }
      if (x2 > maxX) {
        const shift = x2 - maxX;
        x1 -= shift;
        x2 -= shift;
      }
      if (y1 < minY || y2 > maxY) continue;
      const box = { x1: x1 - 4, y1: y1 - 3, x2: x2 + 4, y2: y2 + 3 };
      const nodePenalty = nodes.reduce((acc, o) => {
        const padR = (o.rad || 12) + 4;
        const obox = {
          x1: o.cx - padR,
          x2: (o.px !== undefined ? Math.max(o.cx, o.px) : o.cx) + padR,
          y1: o.cy - padR,
          y2: o.cy + padR,
        };
        return acc + overlapArea(box, obox) * 3;
      }, 0);
      const labelPenalty = placed.reduce((acc, p) => acc + overlapArea(box, p.box) * 2, 0);
      const lx = c.anchor === 'start' ? x1 : (c.anchor === 'end' ? x2 : (x1 + x2) / 2);
      const entry = { idx: n.idx, lx, ly: y1 + 12, anchor: c.anchor, box };
      if (nodePenalty === 0 && labelPenalty === 0) {
        chosen = entry;
        break;
      }
      const penalty = nodePenalty + labelPenalty;
      if (penalty < bestPenalty) {
        bestPenalty = penalty;
        bestFallback = entry;
      }
    }
    if (!chosen) {
      if (bestFallback) {
        chosen = bestFallback;
      } else {
        const x1 = Math.max(minX, Math.min(maxX - estW, rightAnchor + myR + 6));
        const y1 = Math.max(minY, Math.min(maxY - estH, n.cy - myR - estH - 4));
        chosen = {
          idx: n.idx,
          lx: x1,
          ly: y1 + 12,
          anchor: 'start',
          box: { x1: x1 - 4, y1: y1 - 3, x2: x1 + estW + 4, y2: y1 + estH + 3 },
        };
      }
    }
    placed.push(chosen);
  }
  const byIdx = {};
  placed.forEach(p => { byIdx[p.idx] = p; });
  return byIdx;
}

function capStopCount(r) {
  const sr = r.stop_reasons || {};
  return Object.entries(sr)
    .filter(([k]) => k !== 'completed')
    .reduce((acc, [, v]) => acc + Number(v || 0), 0);
}

function formatStopSummary(r) {
  const sr = r.stop_reasons || {};
  const parts = Object.entries(sr)
    .filter(([k, v]) => k !== 'completed' && Number(v) > 0)
    .sort((a, b) => b[1] - a[1])
    .map(([k, v]) => `${k}: ${v}`);
  return parts.length ? parts.join(', ') : 'none';
}

function sharedLabelText(sm) {
  if (Number(sm.shared_checks || 0) > 0) {
    return `${sm.shared_checks} shared checks`;
  }
  return `${sm.shared_cases} shared cases`;
}

function renderMemoryBody(forcedY) {
  const allRuns = DATA.runs || [];
  const hws = uniqueHardware();
  if (hwFilter !== 'all' && !hws.includes(hwFilter)) hwFilter = 'all';
  const runs = hwFilter === 'all' ? allRuns : allRuns.filter(r => r.hardware_profile === hwFilter);
  const sm = DATA.shared_meta || { shared_cases: 0, union_cases: 0, shared_checks: 0, union_checks: 0, mismatched: false };

  const yMode = forcedY || memoryY;
  const isSpeed = yMode === 'c1_speed';

  const hasAnyMem = runs.some(r =>
    (typeof r.weights_gb === 'number' && r.weights_gb > 0) ||
    (typeof r.peak_memory_gb === 'number' && r.peak_memory_gb > 0)
  );
  if (!hasAnyMem) {
    return `<div class="empty-state">No memory footprint metadata (weights_gb / peak_memory_gb) recorded on these runs yet. Pass --weights-gb and --peak-memory-gb to stackbench run.</div>`;
  }

  const rawPts = runs
    .map(r => {
      const wgb = typeof r.weights_gb === 'number' && r.weights_gb > 0 ? r.weights_gb : null;
      const pgb = typeof r.peak_memory_gb === 'number' && r.peak_memory_gb > 0 ? r.peak_memory_gb : null;
      const xBase = wgb ?? pgb;
      if (xBase === null) return null;
      const xPeak = pgb !== null && pgb > xBase ? pgb : null;
      const xRank = memoryBasis === 'peak' ? (xPeak ?? xBase) : xBase;
      const rv = runView(r);
      const yVal = yMetricValue(rv, r, yMode);
      if (typeof yVal !== 'number' || Number.isNaN(yVal)) return null;
      const checksTot = Number((r.overall || {}).checks_total || 0);
      const sharedChk = Number(sm.shared_checks || 0);
      const isPartialSlice = sm.mismatched && scoreScope === 'all' && sharedChk > 0 && checksTot > 0 && checksTot !== 331;
      return {
        idx: allRuns.indexOf(r),
        label: r.label,
        shortLabel: shortModelLabel(r),
        hw: r.hardware_profile,
        engine: r.engine,
        quant: r.quant,
        kvQuant: r.kv_quant || 'unspecified',
        wgb,
        pgb,
        xBase,
        xPeak,
        xRank,
        yVal,
        isPartialSlice,
        checksTot,
        color: COLORS[allRuns.indexOf(r) % COLORS.length],
      };
    })
    .filter(Boolean);

  if (!rawPts.length) {
    return `<div class="empty-state">Enable at least one test set above to compute weighted scores.</div>`;
  }

  const { frontierIds, frontierPts } = computePareto(rawPts, true);
  const pts = rawPts
    .map(p => ({ ...p, isFrontier: frontierIds.has(p.idx) }))
    .sort((a, b) => b.yVal - a.yVal || a.xRank - b.xRank)
    .map((p, i) => ({ ...p, num: i + 1 }));

  const minDataX = Math.min(...pts.map(p => p.xBase));
  const maxDataX = Math.max(...pts.map(p => (memoryBasis === 'loaded' ? p.xBase : (p.xPeak ?? p.xBase))));
  const useLog = memoryScale === 'log' || (memoryScale === 'auto' && maxDataX / Math.max(1, minDataX) >= 3.5);

  const W = 1040, H = 415, padL = 62, padR = 34, padT = 32, padB = 46;

  let sx;
  let tierLines = '';
  let xAxisTicks = '';

  if (useLog) {
    const logMin = Math.log2(Math.max(8, Math.pow(2, Math.floor(Math.log2(minDataX * 0.78)))));
    const logMax = Math.log2(Math.max(64, Math.pow(2, Math.ceil(Math.log2(maxDataX * 1.18)))));
    sx = v => padL + ((Math.log2(Math.max(1, v)) - logMin) / Math.max(0.5, logMax - logMin)) * (W - padL - padR);
    const tiers = [16, 32, 64, 128, 256, 512].filter(t => Math.log2(t) >= logMin - 0.01 && Math.log2(t) <= logMax + 0.01);
    tierLines = tiers.map(t => `
      <line x1="${sx(t).toFixed(1)}" y1="${padT}" x2="${sx(t).toFixed(1)}" y2="${H - padB}" stroke="#252f44" stroke-dasharray="4,4" />
      <text x="${sx(t).toFixed(1)}" y="${padT - 10}" text-anchor="middle" fill="#64748b" font-size="11" font-family="monospace">${t} GB</text>
    `).join('');
    xAxisTicks = tiers.map(t => `
      <text x="${sx(t).toFixed(1)}" y="${H - padB + 18}" text-anchor="middle" fill="#8b95a9" font-size="11" font-family="monospace">${t} GB</text>
    `).join('');
  } else {
    const tiers = [32, 64, 128, 256, 512].filter(t => t <= maxDataX * 1.3);
    const maxX = Math.max(maxDataX * 1.12, tiers.length ? tiers[tiers.length - 1] * 1.05 : 64);
    sx = v => padL + (v / Math.max(1, maxX)) * (W - padL - padR);
    tierLines = tiers.map(t => `
      <line x1="${sx(t).toFixed(1)}" y1="${padT}" x2="${sx(t).toFixed(1)}" y2="${H - padB}" stroke="#252f44" stroke-dasharray="4,4" />
      <text x="${sx(t).toFixed(1)}" y="${padT - 10}" text-anchor="middle" fill="#64748b" font-size="11" font-family="monospace">${t} GB</text>
    `).join('');
    const xStep = maxX <= 96 ? 16 : (maxX <= 192 ? 32 : (maxX <= 320 ? 64 : 128));
    const ticks = [];
    for (let v = 0; v <= maxX; v += xStep) ticks.push(v);
    xAxisTicks = ticks.map(v => `
      <text x="${sx(v).toFixed(1)}" y="${H - padB + 18}" text-anchor="middle" fill="#8b95a9" font-size="11" font-family="monospace">${v} GB</text>
    `).join('');
  }

  let minY = 0, maxY = 100;
  if (isSpeed) {
    maxY = Math.max(20, Math.ceil((Math.max(...pts.map(p => p.yVal)) * 1.18) / 20) * 20);
    minY = 0;
  } else {
    const minDataY = Math.min(...pts.map(p => p.yVal));
    const maxDataY = Math.max(...pts.map(p => p.yVal));
    minY = Math.max(0, Math.floor((minDataY - 8) / 10) * 10);
    maxY = Math.min(100, Math.ceil((maxDataY + 8) / 10) * 10);
    if (maxY - minY < 25) {
      minY = Math.max(0, minY - 10);
      maxY = Math.min(100, maxY + 10);
    }
  }

  const sy = v => H - padB - ((v - minY) / Math.max(1, maxY - minY)) * (H - padT - padB);
  const yStep = isSpeed ? Math.max(10, Math.round(maxY / 4 / 10) * 10) : (maxY - minY <= 40 ? 10 : 20);
  const yTickVals = [];
  for (let v = minY; v <= maxY; v += yStep) yTickVals.push(v);
  if (yTickVals[yTickVals.length - 1] !== maxY) yTickVals.push(maxY);

  const gridY = yTickVals.map(v => `
    <line x1="${padL}" y1="${sy(v).toFixed(1)}" x2="${W - padR}" y2="${sy(v).toFixed(1)}" stroke="#1e2536" stroke-dasharray="3,3" />
    <text x="${padL - 10}" y="${(sy(v) + 4).toFixed(1)}" text-anchor="end" fill="#8b95a9" font-size="11" font-family="monospace">${isSpeed ? `${v}` : `${v}%`}</text>
  `).join('');

  let frontierSvg = '';
  if (frontierPts.length >= 1) {
    const fCoords = frontierPts.map(p => ({ x: sx(p.xRank), y: sy(p.yVal) }));
    const rightEdge = W - padR;
    const baseEdge = H - padB;
    let stepD = `M ${fCoords[0].x.toFixed(1)} ${fCoords[0].y.toFixed(1)}`;
    for (let i = 1; i < fCoords.length; i++) {
      stepD += ` L ${fCoords[i].x.toFixed(1)} ${fCoords[i - 1].y.toFixed(1)} L ${fCoords[i].x.toFixed(1)} ${fCoords[i].y.toFixed(1)}`;
    }
    const last = fCoords[fCoords.length - 1];
    const extD = `${stepD} L ${rightEdge.toFixed(1)} ${last.y.toFixed(1)}`;
    const areaD = `${extD} L ${rightEdge.toFixed(1)} ${baseEdge.toFixed(1)} L ${fCoords[0].x.toFixed(1)} ${baseEdge.toFixed(1)} Z`;
    const polyD = fCoords.map((c, i) => `${i === 0 ? 'M' : 'L'} ${c.x.toFixed(1)} ${c.y.toFixed(1)}`).join(' ');
    frontierSvg = `
      <path d="${areaD}" fill="rgba(56, 189, 248, 0.045)" />
      <path d="${extD}" fill="none" stroke="rgba(56, 189, 248, 0.36)" stroke-width="1.5" stroke-dasharray="5,4" />
      ${fCoords.length >= 2 ? `<path d="${polyD}" fill="none" stroke="#38bdf8" stroke-width="2.2" stroke-opacity="0.88" />` : ''}
    `;
  }

  const placedNodes = pts.map(p => {
    const cx = sx(memoryBasis === 'peak' ? (p.xPeak ?? p.xBase) : p.xBase);
    const cy = sy(p.yVal);
    const px = memoryBasis === 'range' && p.xPeak !== null ? sx(p.xPeak) : cx;
    return { ...p, cx, cy, px };
  });

  const labelPos = placeLabels(placedNodes, W, H, padL + 6, W - padR - 6, padT + 4, H - padB - 6);

  const nodesSvg = placedNodes.map(p => {
    const showRange = memoryBasis === 'range' && p.xPeak !== null;
    const rangeSvg = showRange ? `
      <line x1="${p.cx.toFixed(1)}" y1="${p.cy.toFixed(1)}" x2="${p.px.toFixed(1)}" y2="${p.cy.toFixed(1)}" stroke="${p.color}" stroke-width="3" stroke-opacity="0.55" stroke-linecap="round" />
      <circle cx="${p.px.toFixed(1)}" cy="${p.cy.toFixed(1)}" r="5.5" fill="#0c1018" stroke="${p.color}" stroke-width="2.2" />
    ` : '';
    const haloSvg = p.isFrontier
      ? `<circle cx="${p.cx.toFixed(1)}" cy="${p.cy.toFixed(1)}" r="15.5" fill="none" stroke="${p.color}" stroke-width="1.3" stroke-opacity="0.5" stroke-dasharray="3,2" />`
      : '';
    const lp = labelPos[p.idx];
    const yStr = isSpeed ? `${p.yVal.toFixed(1)} tok/s` : `${p.yVal.toFixed(1)}%`;
    const xStr = memoryBasis === 'peak'
      ? `${(p.xPeak ?? p.xBase).toFixed(1)} GB`
      : `${p.xBase.toFixed(1)} GB`;
    const kvNote = p.xPeak !== null ? ` -> ${p.xPeak.toFixed(1)} GB peak` : '';
    return `<g class="mem-node" data-idx="${p.idx}" style="cursor:pointer;">
      ${rangeSvg}
      ${haloSvg}
      <circle cx="${p.cx.toFixed(1)}" cy="${p.cy.toFixed(1)}" r="10.5" fill="#0c1018" />
      <circle cx="${p.cx.toFixed(1)}" cy="${p.cy.toFixed(1)}" r="10.5" fill="${p.color}" fill-opacity="0.34" stroke="${p.color}" stroke-width="2.2" />
      <text x="${p.cx.toFixed(1)}" y="${(p.cy + 3.8).toFixed(1)}" text-anchor="middle" fill="#eef2f8" font-size="10.5" font-weight="700" font-family="monospace">${p.num}</text>
      <text x="${lp.lx.toFixed(1)}" y="${lp.ly.toFixed(1)}" text-anchor="${lp.anchor}" fill="${p.isFrontier ? '#f8fafc' : '#cbd5e1'}" font-size="11.5" font-weight="${p.isFrontier ? '600' : '500'}" font-family="-apple-system, BlinkMacSystemFont, Inter, sans-serif">${esc(p.shortLabel)}</text>
      <text x="${lp.lx.toFixed(1)}" y="${(lp.ly + 13).toFixed(1)}" text-anchor="${lp.anchor}" fill="#8b95a9" font-size="10.5" font-family="monospace">${yStr} · ${xStr}</text>
      <title>#${p.num} ${esc(p.label)}: ${yStr}, ${p.xBase.toFixed(1)} GB loaded${kvNote}</title>
    </g>`;
  }).join('');

  const legendItems = pts.map(p => {
    const yStr = isSpeed ? `${p.yVal.toFixed(1)} tok/s` : `${p.yVal.toFixed(1)}%`;
    const memStr = p.xPeak !== null
      ? `${p.xBase.toFixed(1)} -> ${p.xPeak.toFixed(1)} GB`
      : `${p.xBase.toFixed(1)} GB`;
    const fBadge = p.isFrontier ? '<span class="badge badge-frontier">Frontier</span>' : '';
    const sBadge = p.isPartialSlice ? '<span class="badge badge-slice" title="Ran pre-update v0.4 slice; toggle Shared Only for exact intersection">prior slice</span>' : '';
    return `<div class="legend-card ${p.isFrontier ? 'frontier' : ''}" data-idx="${p.idx}">
      <div class="legend-left">
        <div class="legend-name">
          <span class="swatch" style="background:${p.color};"></span>
          <span>#${p.num} ${esc(p.label)}</span>
          ${fBadge}${sBadge}
        </div>
        <div class="legend-meta">${esc(p.hw)} | ${esc(p.engine)} / ${esc(p.quant)}</div>
      </div>
      <div class="legend-right">
        <div class="legend-score">${yStr}</div>
        <div class="legend-mem">${memStr}</div>
      </div>
    </div>`;
  }).join('');

  const xAxisTitle = memoryBasis === 'peak'
    ? `Peak Active Memory (GB, ${useLog ? 'log2 scale' : 'linear scale'})`
    : (memoryBasis === 'loaded'
      ? `Loaded Weights (GB, ${useLog ? 'log2 scale' : 'linear scale'})`
      : `Memory Footprint (GB, ${useLog ? 'log2 scale' : 'linear scale'}): Loaded Weights (solid) to Peak Active (ring)`);

  return `
    <div class="panel">
      <svg viewBox="0 0 ${W} ${H}" style="width:100%;height:auto;display:block;">
        ${gridY}${tierLines}${xAxisTicks}${frontierSvg}${nodesSvg}
        <text x="${(padL + W - padR) / 2}" y="${H - 10}" text-anchor="middle" fill="#8b95a9" font-size="11.5" font-family="monospace">${esc(xAxisTitle)}</text>
      </svg>
      <div class="grid-2" style="margin-top:12px;gap:8px;">${legendItems}</div>
    </div>
    <div class="inspector interactive-only" id="memDetail">Click any model point or legend card above to inspect loaded weights, peak memory, per-pillar breakdown, and budget stop counts.</div>
  `;
}

function renderMemory(forcedY) {
  const allRuns = DATA.runs || [];
  const hws = uniqueHardware();
  if (hwFilter !== 'all' && !hws.includes(hwFilter)) hwFilter = 'all';
  const sm = DATA.shared_meta || { shared_cases: 0, union_cases: 0, shared_checks: 0, union_checks: 0, mismatched: false };
  const canShared = allRuns.length >= 2 && Number(sm.shared_cases || 0) > 0;
  if (!canShared) scoreScope = 'all';

  const yMode = forcedY || memoryY;
  const isSpeed = yMode === 'c1_speed';
  const hwOpts = ['all', ...hws].map(h => `<option value="${esc(h)}" ${hwFilter === h ? 'selected' : ''}>${h === 'all' ? 'All Hardware' : h}</option>`).join('');
  const yLabel = yMetricLabel(yMode);
  const title = isSpeed
    ? 'Memory Footprint vs Decode Speed'
    : `Score vs Memory Frontier (${IS_V04 ? 'StackBench v0.4' : 'StackBench'})`;

  const hasAnyMem = allRuns.some(r =>
    (typeof r.weights_gb === 'number' && r.weights_gb > 0) ||
    (typeof r.peak_memory_gb === 'number' && r.peak_memory_gb > 0)
  );
  if (!hasAnyMem) {
    return `<div class="stage-head"><h1 class="stage-title">Score vs Memory Frontier</h1></div>
      <div class="empty-state">No memory footprint metadata (weights_gb / peak_memory_gb) recorded on these runs yet. Pass --weights-gb and --peak-memory-gb to stackbench run.</div>`;
  }

  const minDataX = Math.min(...allRuns.map(r => r.weights_gb || r.peak_memory_gb || 1e9));
  const maxDataX = Math.max(...allRuns.map(r => (memoryBasis === 'loaded' ? (r.weights_gb || r.peak_memory_gb || 0) : (r.peak_memory_gb || r.weights_gb || 0))));
  const useLog = memoryScale === 'log' || (memoryScale === 'auto' && maxDataX / Math.max(1, minDataX) >= 3.5);

  const sliceBanner = sm.mismatched && allRuns.length >= 2 && !isSpeed
    ? `<div class="banner">${scoreScope === 'shared'
      ? `Showing strict shared intersection (${sharedLabelText(sm)} across all runs).`
      : `Note: Some runs executed a prior task slice (${sharedLabelText(sm)} shared across all runs). Use Shared Only for strict intersection scoring.`}</div>`
    : '';

  const speedToggle = `<button class="btn ${isSpeed ? 'active' : ''}" data-mem-y="${isSpeed ? 'weighted' : 'c1_speed'}">${isSpeed ? 'Mode: Speed' : 'Speed Y-Axis'}</button>`;
  const axisControls = `
    <div class="controls-row interactive-only">
      <div class="ctrl-group">
        <span class="ctrl-lbl">X:</span>
        <button class="btn ${memoryBasis === 'range' ? 'active' : ''}" data-mem-basis="range">Weights -> Peak</button>
        <button class="btn ${memoryBasis === 'loaded' ? 'active' : ''}" data-mem-basis="loaded">Weights</button>
        <button class="btn ${memoryBasis === 'peak' ? 'active' : ''}" data-mem-basis="peak">Peak</button>
      </div>
      <div class="ctrl-group">
        <button class="btn ${useLog ? 'active' : ''}" id="btnMemScale">${useLog ? 'Scale: Log2' : 'Scale: Linear'}</button>
        ${canShared && !isSpeed ? `<button class="btn ${scoreScope === 'shared' ? 'active' : ''}" id="btnMemShared">${scoreScope === 'shared' ? 'Shared Only: ON' : 'Shared Only: OFF'}</button>` : ''}
        <select class="ctrl-select" id="memHwSel">${hwOpts}</select>
        ${speedToggle}
      </div>
    </div>
  `;

  return `
    <div class="stage-head">
      <h1 class="stage-title">${title}</h1>
      <div class="stage-meta" id="stageMetaY">Y: ${esc(yLabel)} | ${scoreScope === 'shared' ? sharedLabelText(sm) : 'All scored checks'} | Upper-left = Pareto optimal</div>
    </div>
    ${sliceBanner}
    ${isSpeed ? '' : renderWeightControlsHtml('')}
    ${axisControls}
    <div id="weightBodyMount">${renderMemoryBody(forcedY)}</div>
  `;
}

function renderHeatmapBody() {
  const runs = [...(DATA.runs || [])];
  const { norm } = normalizedTrackWeights();
  const weightedLbl = activeScoreTitle();

  const pillarCols = [
    ['weighted', weightedLbl],
    ['four_pillar', '4-Pillar Avg'],
    ['text_code', 'Text/Code (3P)'],
    ['pil:coding', 'Coding'],
    ['pil:data_ctx', 'Data & Ctx'],
    ['pil:agent', 'Agent'],
    ['pil:vision_gui', 'Vision & GUI'],
  ];

  const baseOrder = IS_V04 ? V04_TRACK_ORDER : LEGACY_TRACK_ORDER;
  const extraTracks = [...new Set(runs.flatMap(r => Object.keys(runView(r).tracks || {})))]
    .filter(t => t !== 'perf' && !baseOrder.includes(t))
    .sort();
  const presentTracks = [...baseOrder, ...extraTracks].filter(t => runs.some(r => {
    const g = (runView(r).tracks || {})[t];
    return g && g.checks_total > 0;
  }));
  const trackCols = [
    ['weighted', weightedLbl],
    ...presentTracks.map(t => ['trk:' + t, trackLabel(t)]),
  ];
  const cols = heatmapMode === 'pillars' ? pillarCols : trackCols;

  const valFor = (r, key) => {
    if (key === 'memory') return typeof r.weights_gb === 'number' ? -r.weights_gb : -9999;
    const rv = runView(r);
    if (key === 'weighted') {
      const wv = weightedTrackScore(rv);
      return typeof wv === 'number' ? wv : -1;
    }
    if (key === 'four_pillar') return typeof rv.composites.four_pillar_pct === 'number' ? rv.composites.four_pillar_pct : -1;
    if (key === 'text_code') return typeof rv.composites.text_code_pct === 'number' ? rv.composites.text_code_pct : -1;
    if (key.startsWith('pil:')) {
      const p = (rv.pillars || {})[key.slice(4)];
      return p && typeof p.score_pct === 'number' ? p.score_pct : -1;
    }
    if (key.startsWith('trk:')) {
      const g = (rv.tracks || {})[key.slice(4)];
      if (!g || !g.checks_total) return -1;
      const rate = typeof g.checks_pass_rate === 'number' ? g.checks_pass_rate : (g.checks_passed / g.checks_total);
      return 100 * rate;
    }
    return -1;
  };
  runs.sort((a, b) => valFor(b, sortCol) - valFor(a, sortCol));

  const showMemCol = CAPS.has_memory;
  const memHead = showMemCol ? `<th data-sort="memory">Memory${sortCol === 'memory' ? ' v' : ''}</th>` : '';
  const capHead = heatmapMode === 'pillars' ? '<th>Cap Stops</th>' : '';
  const headHtml = memHead + cols.map(([k, lbl]) => {
    if (k.startsWith('trk:')) {
      const tname = k.slice(4);
      const w = Number(norm[tname] || 0);
      const dim = w <= 0 ? ' class="dim-col"' : '';
      const wTag = w > 0 ? `${Math.round(w * 100)}%` : 'off';
      const wCol = w > 0 ? '#38bdf8' : '#64748b';
      return `<th${dim} data-sort="${k}">${esc(lbl)}${sortCol === k ? ' v' : ''}<br><span style="font-size:10px;color:${wCol};">${wTag}</span></th>`;
    }
    return `<th data-sort="${k}">${esc(lbl)}${sortCol === k ? ' v' : ''}</th>`;
  }).join('') + capHead;

  const rowsHtml = runs.map((r, idx) => {
    const rv = runView(r);
    const origIdx = (DATA.runs || []).indexOf(r);
    const cells = cols.map(([k]) => {
      if (k === 'weighted') {
        const v = weightedTrackScore(rv);
        if (typeof v !== 'number') return `<td><span class="cell-pill" style="${heatStyle(null)}">n/a</span></td>`;
        return `<td title="${esc(weightSummaryText())}"><span class="cell-pill" style="${heatStyle(v)}">${v.toFixed(1)}%</span></td>`;
      }
      if (k === 'four_pillar' || k === 'text_code') {
        const v = k === 'four_pillar' ? rv.composites.four_pillar_pct : rv.composites.text_code_pct;
        if (typeof v !== 'number') return `<td><span class="cell-pill" style="${heatStyle(null)}">n/a</span></td>`;
        const tip = k === 'four_pillar' ? 'Equal weight across all 4 capability pillars' : 'Equal weight across Coding, Data & Ctx, and Agent';
        return `<td title="${esc(tip)}"><span class="cell-pill" style="${heatStyle(v)}">${v.toFixed(1)}%</span></td>`;
      }
      if (k.startsWith('pil:')) {
        const p = (rv.pillars || {})[k.slice(4)];
        if (!p) return `<td><span class="cell-pill" style="${heatStyle(null)}">n/a</span></td>`;
        const tip = `Tracks: ${(p.tracks || []).map(trackLabel).join(', ')} | checks: ${p.raw_checks_passed}/${p.checks_total} | non-clean stops: ${p.unclean_count || 0}`;
        return `<td title="${esc(tip)}"><span class="cell-pill" style="${heatStyle(p.score_pct)}">${p.score_pct.toFixed(1)}%</span></td>`;
      }
      const tname = k.slice(4);
      const g = (rv.tracks || {})[tname];
      const dim = Number(norm[tname] || 0) <= 0 ? ' class="dim-col"' : '';
      if (!g || !g.checks_total) return `<td${dim}><span class="cell-pill" style="${heatStyle(null)}">n/a</span></td>`;
      const pct = (100 * g.checks_passed) / g.checks_total;
      const tip = `${trackLabel(tname)}: ${g.checks_passed}/${g.checks_total} checks (${pct.toFixed(1)}%) | Clean stops: ${g.clean_completions}/${g.total_scored}`;
      return `<td${dim} title="${esc(tip)}"><span class="cell-pill" style="${heatStyle(pct)}">${pct.toFixed(0)}% (${g.checks_passed}/${g.checks_total})</span></td>`;
    }).join('');

    const memCell = showMemCol
      ? (() => {
        const w = typeof r.weights_gb === 'number' ? `${r.weights_gb.toFixed(1)}` : null;
        const p = typeof r.peak_memory_gb === 'number' ? `${r.peak_memory_gb.toFixed(1)}` : null;
        if (w && p) return `<td class="mem-cell">${w} <span class="dim">-> ${p} GB</span></td>`;
        if (w) return `<td class="mem-cell">${w} GB</td>`;
        if (p) return `<td class="mem-cell">${p} GB peak</td>`;
        return `<td class="mem-cell"><span class="dim">n/a</span></td>`;
      })()
      : '';

    const stops = capStopCount(r);
    const capCell = heatmapMode === 'pillars'
      ? `<td title="${esc(formatStopSummary(r))}" style="white-space:nowrap;">${stops > 0 ? `<span class="badge badge-cap">${stops}</span>` : '<span class="panel-sub">0</span>'}</td>`
      : '';

    const ps = r.perf_summary || {};
    const tps = typeof ps.c1_decode_tok_s === 'number'
      ? `${ps.c1_decode_tok_s.toFixed(1)} tok/s (c=1)`
      : (typeof r.overall.median_decode_tok_s === 'number' ? `${r.overall.median_decode_tok_s.toFixed(1)} tok/s (eval)` : 'n/a');
    return `<tr>
      <td>
        <div class="model-name"><span class="swatch" style="background:${COLORS[(origIdx >= 0 ? origIdx : idx) % COLORS.length]};"></span>${esc(r.label)}</div>
        <div class="model-sub">${esc(r.hardware_profile)} | ${esc(r.engine)} / ${esc(r.quant)} | ${tps}</div>
      </td>
      ${memCell}${cells}${capCell}
    </tr>`;
  }).join('');

  return `<div class="table-wrap">
    <table>
      <thead><tr><th>Model &amp; Stack</th>${headHtml}</tr></thead>
      <tbody>${rowsHtml}</tbody>
    </table>
  </div>`;
}

function renderHeatmap() {
  const runs = DATA.runs || [];
  const sm = DATA.shared_meta || { shared_cases: 0, union_cases: 0, shared_checks: 0, union_checks: 0, mismatched: false };
  const canShared = runs.length >= 2 && Number(sm.shared_cases || 0) > 0;
  if (!canShared) scoreScope = 'all';

  const mismatchBanner = sm.mismatched && runs.length >= 2
    ? `<div class="banner">Case sets differ across runs (${sharedLabelText(sm)} shared). ${scoreScope === 'shared' ? 'Showing strict shared-case intersection only.' : 'Switch to Shared Cases Only for strict apples-to-apples scoring.'}</div>`
    : '';

  return `
    <div class="stage-head">
      <h1 class="stage-title">${IS_V04 ? 'StackBench v0.4 Scoreboard' : 'Multi-Model Scoreboard'}</h1>
      <div class="stage-meta" id="stageMetaY">${runs.length} models | sorted by ${esc(activeScoreTitle())} | click any column header to sort</div>
    </div>
    ${mismatchBanner}
    ${renderWeightControlsHtml('')}
    <div class="controls-row interactive-only">
      <button class="btn ${heatmapMode === 'pillars' ? 'active' : ''}" id="btnModePillars">Capability Pillars</button>
      <button class="btn ${heatmapMode === 'tracks' ? 'active' : ''}" id="btnModeTracks">All Individual Tracks</button>
      ${canShared ? `<button class="btn ${scoreScope === 'all' ? 'active' : ''}" id="btnScopeAll">All Cases</button>
      <button class="btn ${scoreScope === 'shared' ? 'active' : ''}" id="btnScopeShared">Shared Only (${sharedLabelText(sm)})</button>` : ''}
    </div>
    <div id="weightBodyMount">${renderHeatmapBody()}</div>
  `;
}

function renderPillars() {
  const allRuns = DATA.runs || [];
  const sm = DATA.shared_meta || { shared_cases: 0, shared_checks: 0, mismatched: false };
  const canShared = allRuns.length >= 2 && Number(sm.shared_cases || 0) > 0;
  if (!canShared) scoreScope = 'all';

  const panels = PILLAR_META.map(pm => {
    const items = allRuns
      .map((r, idx) => {
        const rv = runView(r);
        const p = (rv.pillars || {})[pm.key];
        if (!p) return null;
        const tracks = (p.tracks || []).map(t => {
          const g = (rv.tracks || {})[t];
          if (!g || !g.checks_total) return null;
          const pct = (100 * g.checks_passed) / g.checks_total;
          return { name: trackLabel(t), passed: g.checks_passed, total: g.checks_total, pct };
        }).filter(Boolean);
        return {
          idx,
          r,
          score: Number(p.score_pct || 0),
          tracks,
          color: COLORS[idx % COLORS.length],
        };
      })
      .filter(Boolean)
      .sort((a, b) => b.score - a.score);

    if (!items.length) return '';

    const bars = items.map(it => {
      const memTag = typeof it.r.weights_gb === 'number' ? `<span class="panel-sub">${it.r.weights_gb.toFixed(1)} GB</span>` : '';
      const chips = it.tracks.map(t =>
        `<span class="sub-chip">${esc(t.name)} <strong>${t.pct.toFixed(0)}%</strong> (${t.passed}/${t.total})</span>`
      ).join('');
      return `<div class="bar-item">
        <div class="bar-head">
          <div class="bar-lbl"><span class="swatch" style="background:${it.color};"></span><strong>${esc(shortModelLabel(it.r))}</strong> ${memTag}</div>
          <div class="bar-val">${it.score.toFixed(1)}%</div>
        </div>
        <div class="bar-outer"><div class="bar-inner" style="width:${Math.max(2, it.score)}%;background:${it.color};"></div></div>
        <div class="sub-chips">${chips}</div>
      </div>`;
    }).join('');

    return `<div class="panel">
      <div class="panel-title"><span>${esc(pm.label)}</span><span class="panel-sub">${esc(pm.desc)}</span></div>
      ${bars}
    </div>`;
  }).filter(Boolean);

  const stopCards = allRuns.map((r, idx) => {
    const total = Object.values(r.stop_reasons || {}).reduce((a, b) => a + Number(b || 0), 0);
    const clean = Number((r.stop_reasons || {}).completed || 0);
    const stops = capStopCount(r);
    const cleanPct = total > 0 ? ((100 * clean) / total).toFixed(1) : '100.0';
    return `<div class="stop-card">
      <div style="display:flex;justify-content:space-between;align-items:baseline;gap:8px;margin-bottom:4px;">
        <span style="font-weight:600;font-size:12px;"><span class="swatch" style="background:${COLORS[idx % COLORS.length]};margin-right:6px;"></span>${esc(shortModelLabel(r))}</span>
        <span style="font-family:var(--mono);font-size:11.5px;color:${stops > 0 ? '#fbbf24' : '#4ade80'};">${cleanPct}% clean</span>
      </div>
      <div class="panel-sub">${stops > 0 ? esc(formatStopSummary(r)) : 'No token, step, or wall-clock caps hit'}</div>
    </div>`;
  }).join('');

  return `
    <div class="stage-head">
      <h1 class="stage-title">Capability Pillars in Isolation</h1>
      <div class="stage-meta">${scoreScope === 'shared' ? sharedLabelText(sm) : 'All scored checks'} | each pillar averages its tracks equally</div>
    </div>
    <div class="controls-row interactive-only">
      ${canShared ? `<button class="btn ${scoreScope === 'all' ? 'active' : ''}" id="btnPilAll">All Cases</button>
      <button class="btn ${scoreScope === 'shared' ? 'active' : ''}" id="btnPilShared">Shared Only (${sharedLabelText(sm)})</button>` : ''}
    </div>
    ${panels.length ? `<div class="grid-2">${panels.join('')}</div>` : '<div class="empty-state">No pillar data available.</div>'}
    <div class="panel" style="margin-top:14px;">
      <div class="panel-title"><span>Usability Budget &amp; Stop Breakdown</span><span class="panel-sub">per-turn token cap, cumulative case cap, and wall-clock timeouts</span></div>
      <div class="stop-grid">${stopCards}</div>
    </div>
  `;
}

function enabledTrackStats(rv) {
  const { tracks, norm } = normalizedTrackWeights();
  let totalCaseS = 0;
  let totalComp = 0;
  let totalPrompt = 0;
  let totalReason = 0;
  let checksPassed = 0;
  let checksTotal = 0;
  const caseTimes = [];
  const ctMap = rv.case_times_by_track || {};
  tracks.forEach(t => {
    if (Number(norm[t] || 0) <= 0) return;
    const g = (rv.tracks || {})[t];
    if (!g || Number(g.checks_total || 0) <= 0) return;
    totalCaseS += Number(g.total_case_s || 0);
    totalComp += Number(g.total_completion_tokens || 0);
    totalPrompt += Number(g.total_prompt_tokens || 0);
    totalReason += Number(g.total_reasoning_tokens || 0);
    checksPassed += Number(g.checks_passed || 0);
    checksTotal += Number(g.checks_total || 0);
    const arr = ctMap[t];
    if (Array.isArray(arr)) {
      arr.forEach(v => { if (typeof v === 'number' && v > 0) caseTimes.push(v); });
    }
  });
  let medianCaseS = null;
  if (caseTimes.length > 0) {
    caseTimes.sort((a, b) => a - b);
    const mid = Math.floor(caseTimes.length / 2);
    medianCaseS = caseTimes.length % 2 === 1
      ? caseTimes[mid]
      : (caseTimes[mid - 1] + caseTimes[mid]) / 2;
  } else if (typeof (rv.overall || {}).median_case_s === 'number') {
    medianCaseS = rv.overall.median_case_s;
  }
  const totalTokens = totalPrompt + totalComp;
  const reasoningPct = totalComp > 0
    ? (100 * totalReason) / totalComp
    : Number((rv.overall || {}).reasoning_token_ratio || 0) * 100;
  return {
    totalCaseS,
    medianCaseS,
    totalComp,
    totalPrompt,
    totalTokens,
    totalReason,
    reasoningPct,
    checksPassed,
    checksTotal,
    tokensPerPassedCheck: checksPassed > 0 ? totalComp / checksPassed : null,
  };
}

function fmtDuration(sec) {
  if (sec >= 3600) return `${(sec / 3600).toFixed(1)}h`;
  if (sec >= 120) return `${(sec / 60).toFixed(1)}m`;
  return `${sec.toFixed(1)}s`;
}

function fmtDurationTick(sec, maxSec) {
  if (maxSec >= 3600) return `${(sec / 3600).toFixed(maxSec >= 36000 ? 0 : 1)}h`;
  if (maxSec >= 120) return `${Math.round(sec / 60)}m`;
  return `${Math.round(sec)}s`;
}

function fmtTokens(n) {
  if (n >= 1e6) return `${(n / 1e6).toFixed(n >= 10e6 ? 1 : 2)}M`;
  if (n >= 1e3) return `${(n / 1e3).toFixed(n >= 100e3 ? 0 : 1)}k`;
  return `${Math.round(n)}`;
}

function fmtTokensTick(n, maxN) {
  if (maxN >= 1e6) return `${(n / 1e6).toFixed(maxN >= 10e6 ? 0 : 1)}M`;
  if (maxN >= 1e3) return `${Math.round(n / 1e3)}k`;
  return `${Math.round(n)}`;
}

function paretoXMeta(mode) {
  return {
    case_time: {
      axis: 'Cumulative Case Time across enabled tracks (lower is faster)',
      unit: 'case time',
      minX: true,
      isTime: true,
      isTokens: false,
      title: 'Quality vs Cumulative Case Time',
    },
    median_case: {
      axis: 'Median Case Time across enabled tracks (s, lower is faster)',
      unit: 'median case',
      minX: true,
      isTime: true,
      isTokens: false,
      title: 'Quality vs Median Case Time',
    },
    comp_tokens: {
      axis: 'Completion Tokens across enabled tracks (lower is more concise)',
      unit: 'comp tok',
      minX: true,
      isTime: false,
      isTokens: true,
      title: 'Quality vs Completion Tokens',
    },
    total_tokens: {
      axis: 'Total Tokens (Prompt + Completion) across enabled tracks (lower is cheaper)',
      unit: 'total tok',
      minX: true,
      isTime: false,
      isTokens: true,
      title: 'Quality vs Total Tokens',
    },
    c1: {
      axis: 'Isolated Single-Stream Decode (perf c=1, tok/s)',
      unit: 'tok/s (c=1)',
      minX: false,
      isTime: false,
      isTokens: false,
      title: 'Quality vs Speed Frontier',
    },
    depth: {
      axis: 'Isolated Depth Decode 8k-64k (perf c=1, tok/s)',
      unit: 'tok/s (depth)',
      minX: false,
      isTime: false,
      isTokens: false,
      title: 'Quality vs Speed Frontier',
    },
    c4: {
      axis: 'Concurrent Aggregate Throughput (perf c=4, tok/s)',
      unit: 'tok/s (c=4 agg)',
      minX: false,
      isTime: false,
      isTokens: false,
      title: 'Quality vs Speed Frontier',
    },
    eval: {
      axis: 'Eval-Load Median Decode Speed (tok/s)',
      unit: 'tok/s (eval)',
      minX: false,
      isTime: false,
      isTokens: false,
      title: 'Quality vs Speed Frontier',
    },
    ttft: {
      axis: 'Median TTFT (s, lower is faster)',
      unit: 's TTFT',
      minX: true,
      isTime: true,
      isTokens: false,
      title: 'Quality vs TTFT Frontier',
    },
  }[mode] || {
    axis: 'Decode Throughput (tok/s)',
    unit: 'tok/s',
    minX: false,
    isTime: false,
    isTokens: false,
    title: 'Quality vs Speed Frontier',
  };
}

function fmtParetoXVal(mode, v, withUnit) {
  if (mode === 'case_time') return fmtDuration(v);
  if (mode === 'median_case') return `${v.toFixed(v >= 100 ? 0 : 1)}s`;
  if (mode === 'comp_tokens') return withUnit ? `${fmtTokens(v)} comp` : fmtTokens(v);
  if (mode === 'total_tokens') return withUnit ? `${fmtTokens(v)} total` : fmtTokens(v);
  if (mode === 'ttft') return `${v.toFixed(2)}s`;
  return withUnit ? `${v.toFixed(1)} ${paretoXMeta(mode).unit}` : `${v.toFixed(1)} tok/s`;
}

function renderParetoBody(forcedX) {
  const allRuns = DATA.runs || [];
  const hws = uniqueHardware();
  if (hwFilter !== 'all' && !hws.includes(hwFilter)) hwFilter = 'all';
  const runs = hwFilter === 'all' ? allRuns : allRuns.filter(r => r.hardware_profile === hwFilter);

  const hasAllC1 = runs.length > 0 && runs.every(r => typeof (r.perf_summary || {}).c1_decode_tok_s === 'number');
  let xMode = forcedX || paretoX;
  if (xMode === 'c1' && !hasAllC1) xMode = 'eval';

  const xMeta = paretoXMeta(xMode);

  const getX = (r, rv, st) => {
    const ps = r.perf_summary || {};
    if (xMode === 'case_time') return st.totalCaseS > 0 ? st.totalCaseS : null;
    if (xMode === 'median_case') return typeof st.medianCaseS === 'number' && st.medianCaseS > 0 ? st.medianCaseS : null;
    if (xMode === 'comp_tokens') return st.totalComp > 0 ? st.totalComp : null;
    if (xMode === 'total_tokens') return st.totalTokens > 0 ? st.totalTokens : null;
    if (xMode === 'c1') return ps.c1_decode_tok_s;
    if (xMode === 'depth') return ps.depth_decode_tok_s;
    if (xMode === 'c4') return ps.c4_aggregate_tok_s;
    if (xMode === 'eval') return r.overall.median_decode_tok_s;
    return typeof ps.c1_ttft_s === 'number' ? ps.c1_ttft_s : r.overall.median_ttft_s;
  };

  const W = 1040, H = 400, padL = 62, padR = 34, padT = 28, padB = 46;
  const rawPts = runs
    .map(r => {
      const rv = runView(r);
      const st = enabledTrackStats(rv);
      const xv = getX(r, rv, st);
      if (typeof xv !== 'number' || xv <= 0 || Number.isNaN(xv)) return null;
      const yVal = yMetricValue(rv, r, paretoY);
      if (typeof yVal !== 'number' || Number.isNaN(yVal)) return null;
      return {
        idx: allRuns.indexOf(r),
        label: r.label,
        shortLabel: shortModelLabel(r),
        hw: r.hardware_profile,
        engine: r.engine,
        quant: r.quant,
        yVal,
        xVal: Number(xv),
        xRank: Number(xv),
        reason: st.reasoningPct,
        color: COLORS[allRuns.indexOf(r) % COLORS.length],
      };
    })
    .filter(Boolean);

  if (!rawPts.length) {
    return `<div class="empty-state">No plotted points (enable at least one track above or check run telemetry).</div>`;
  }

  const { frontierIds, frontierPts } = computePareto(rawPts, xMeta.minX);
  const pts = rawPts
    .map(p => ({ ...p, isFrontier: frontierIds.has(p.idx) }))
    .sort((a, b) => b.yVal - a.yVal || (xMeta.minX ? a.xVal - b.xVal : b.xVal - a.xVal))
    .map((p, i) => ({ ...p, num: i + 1 }));

  const minDataX = Math.min(...pts.map(p => p.xVal));
  const maxDataX = Math.max(...pts.map(p => p.xVal));
  const useLog = xMeta.minX && paretoScale === 'log' && maxDataX > minDataX;

  let sx;
  let xTicks = '';
  if (useLog) {
    const logMin = Math.log2(Math.max(1e-3, minDataX * 0.78));
    const logMax = Math.log2(Math.max(minDataX * 1.5, maxDataX * 1.18));
    sx = v => padL + ((Math.log2(Math.max(1e-3, v)) - logMin) / Math.max(0.25, logMax - logMin)) * (W - padL - padR);
    xTicks = [0, 0.25, 0.5, 0.75, 1].map(f => {
      const v = Math.pow(2, logMin + (logMax - logMin) * f);
      let lbl;
      if (xMode === 'case_time') lbl = fmtDurationTick(v, maxDataX);
      else if (xMode === 'median_case') lbl = `${Math.round(v)}s`;
      else if (xMode === 'comp_tokens' || xMode === 'total_tokens') lbl = fmtTokensTick(v, maxDataX);
      else if (xMode === 'ttft') lbl = `${v.toFixed(2)}s`;
      else lbl = `${Math.round(v)}`;
      return `<line x1="${sx(v).toFixed(1)}" y1="${padT}" x2="${sx(v).toFixed(1)}" y2="${H - padB}" stroke="#19202e" />
        <text x="${sx(v).toFixed(1)}" y="${H - padB + 18}" text-anchor="middle" fill="#8b95a9" font-size="11" font-family="monospace">${lbl}</text>`;
    }).join('');
  } else {
    const minX = 0;
    const maxX = Math.max(1e-3, maxDataX) * 1.15;
    sx = v => padL + ((v - minX) / Math.max(1e-6, maxX - minX)) * (W - padL - padR);
    xTicks = [0, 0.25, 0.5, 0.75, 1].map(f => {
      const v = minX + (maxX - minX) * f;
      let lbl;
      if (xMode === 'case_time') lbl = fmtDurationTick(v, maxX);
      else if (xMode === 'median_case') lbl = `${Math.round(v)}s`;
      else if (xMode === 'comp_tokens' || xMode === 'total_tokens') lbl = fmtTokensTick(v, maxX);
      else if (xMode === 'ttft') lbl = `${v.toFixed(2)}s`;
      else lbl = `${Math.round(v)}`;
      return `<line x1="${sx(v).toFixed(1)}" y1="${padT}" x2="${sx(v).toFixed(1)}" y2="${H - padB}" stroke="#19202e" />
        <text x="${sx(v).toFixed(1)}" y="${H - padB + 18}" text-anchor="middle" fill="#8b95a9" font-size="11" font-family="monospace">${lbl}</text>`;
    }).join('');
  }

  const minDataY = Math.min(...pts.map(p => p.yVal));
  const maxDataY = Math.max(...pts.map(p => p.yVal));
  let minY = Math.max(0, Math.floor((minDataY - 8) / 10) * 10);
  let maxY = Math.min(100, Math.ceil((maxDataY + 8) / 10) * 10);
  if (maxY - minY < 25) {
    minY = Math.max(0, minY - 10);
    maxY = Math.min(100, maxY + 10);
  }

  const sy = v => H - padB - ((v - minY) / Math.max(1, maxY - minY)) * (H - padT - padB);

  const yStep = maxY - minY <= 40 ? 10 : 20;
  const yTicks = [];
  for (let v = minY; v <= maxY; v += yStep) yTicks.push(v);
  if (yTicks[yTicks.length - 1] !== maxY) yTicks.push(maxY);

  const gridY = yTicks.map(v => `
    <line x1="${padL}" y1="${sy(v).toFixed(1)}" x2="${W - padR}" y2="${sy(v).toFixed(1)}" stroke="#1e2536" stroke-dasharray="3,3" />
    <text x="${padL - 10}" y="${(sy(v) + 4).toFixed(1)}" text-anchor="end" fill="#8b95a9" font-size="11" font-family="monospace">${v}%</text>
  `).join('');

  let frontierSvg = '';
  if (frontierPts.length >= 1 && xMeta.minX) {
    const fCoords = frontierPts.map(p => ({ x: sx(p.xVal), y: sy(p.yVal) }));
    const rightEdge = W - padR;
    const baseEdge = H - padB;
    let stepD = `M ${fCoords[0].x.toFixed(1)} ${fCoords[0].y.toFixed(1)}`;
    for (let i = 1; i < fCoords.length; i++) {
      stepD += ` L ${fCoords[i].x.toFixed(1)} ${fCoords[i - 1].y.toFixed(1)} L ${fCoords[i].x.toFixed(1)} ${fCoords[i].y.toFixed(1)}`;
    }
    const last = fCoords[fCoords.length - 1];
    const extD = `${stepD} L ${rightEdge.toFixed(1)} ${last.y.toFixed(1)}`;
    const areaD = `${extD} L ${rightEdge.toFixed(1)} ${baseEdge.toFixed(1)} L ${fCoords[0].x.toFixed(1)} ${baseEdge.toFixed(1)} Z`;
    const polyD = fCoords.map((c, i) => `${i === 0 ? 'M' : 'L'} ${c.x.toFixed(1)} ${c.y.toFixed(1)}`).join(' ');
    frontierSvg = `
      <path d="${areaD}" fill="rgba(56, 189, 248, 0.045)" />
      <path d="${extD}" fill="none" stroke="rgba(56, 189, 248, 0.36)" stroke-width="1.5" stroke-dasharray="5,4" />
      ${fCoords.length >= 2 ? `<path d="${polyD}" fill="none" stroke="#38bdf8" stroke-width="2.2" stroke-opacity="0.88" />` : ''}
    `;
  } else if (frontierPts.length >= 2) {
    const polyD = frontierPts.map((p, i) => `${i === 0 ? 'M' : 'L'} ${sx(p.xVal).toFixed(1)} ${sy(p.yVal).toFixed(1)}`).join(' ');
    frontierSvg = `<path d="${polyD}" fill="none" stroke="#38bdf8" stroke-width="2" stroke-dasharray="6,4" stroke-opacity="0.75" />`;
  }

  const placed = pts.map(p => ({ ...p, rad: 8.5 + (p.reason / 100) * 10, cx: sx(p.xVal), cy: sy(p.yVal) }));
  const labelPos = placeLabels(placed, W, H, padL + 6, W - padR - 6, padT + 4, H - padB - 6);

  const nodes = placed.map(p => {
    const lp = labelPos[p.idx];
    const xLbl = fmtParetoXVal(xMode, p.xVal, false);
    return `<g class="pt-node" data-idx="${p.idx}" style="cursor:pointer;">
      ${p.isFrontier ? `<circle cx="${p.cx.toFixed(1)}" cy="${p.cy.toFixed(1)}" r="${(p.rad + 4.5).toFixed(1)}" fill="none" stroke="${p.color}" stroke-width="1.3" stroke-opacity="0.5" stroke-dasharray="3,2" />` : ''}
      <circle cx="${p.cx.toFixed(1)}" cy="${p.cy.toFixed(1)}" r="${p.rad.toFixed(1)}" fill="${p.color}" fill-opacity="0.30" stroke="${p.color}" stroke-width="2.2" />
      <text x="${p.cx.toFixed(1)}" y="${(p.cy + 3.8).toFixed(1)}" text-anchor="middle" fill="#eef2f8" font-size="10.5" font-weight="700" font-family="monospace">${p.num}</text>
      <text x="${lp.lx.toFixed(1)}" y="${lp.ly.toFixed(1)}" text-anchor="${lp.anchor}" fill="${p.isFrontier ? '#f8fafc' : '#cbd5e1'}" font-size="11.5" font-weight="${p.isFrontier ? '600' : '500'}" font-family="-apple-system, BlinkMacSystemFont, Inter, sans-serif">${esc(p.shortLabel)}</text>
      <text x="${lp.lx.toFixed(1)}" y="${(lp.ly + 13).toFixed(1)}" text-anchor="${lp.anchor}" fill="#8b95a9" font-size="10.5" font-family="monospace">${p.yVal.toFixed(1)}% · ${xLbl}</text>
      <title>#${p.num} ${esc(p.label)} (${p.yVal.toFixed(1)}%, ${xLbl})</title>
    </g>`;
  }).join('');

  const legendItems = placed.map(p => {
    const xLbl = fmtParetoXVal(xMode, p.xVal, true);
    const fBadge = p.isFrontier ? '<span class="badge badge-frontier">Frontier</span>' : '';
    return `<div class="legend-card ${p.isFrontier ? 'frontier' : ''}" data-idx="${p.idx}">
      <div class="legend-left">
        <div class="legend-name"><span class="swatch" style="background:${p.color};"></span>#${p.num} ${esc(p.label)} ${fBadge}</div>
        <div class="legend-meta">${esc(p.hw)} | ${esc(p.engine)} / ${esc(p.quant)}</div>
      </div>
      <div class="legend-right">
        <div class="legend-score">${p.yVal.toFixed(1)}%</div>
        <div class="legend-mem">${xLbl}</div>
      </div>
    </div>`;
  }).join('');

  const axisSuffix = useLog ? ' [log2 scale]' : '';
  return `
    <div class="panel">
      <svg viewBox="0 0 ${W} ${H}" style="width:100%;height:auto;display:block;">
        ${gridY}${xTicks}${frontierSvg}${nodes}
        <text x="${(padL + W - padR) / 2}" y="${H - 10}" text-anchor="middle" fill="#8b95a9" font-size="11.5" font-family="monospace">${esc(xMeta.axis + axisSuffix)}</text>
      </svg>
      <div class="grid-2" style="margin-top:12px;gap:8px;">${legendItems}</div>
    </div>
    <div class="inspector interactive-only" id="paretoDetail">Click any model bubble above to inspect weighted score, case time, token counts, throughput metrics, and reasoning share.</div>
  `;
}

function renderPareto(forcedX) {
  const allRuns = DATA.runs || [];
  const hws = uniqueHardware();
  if (hwFilter !== 'all' && !hws.includes(hwFilter)) hwFilter = 'all';
  const runs = hwFilter === 'all' ? allRuns : allRuns.filter(r => r.hardware_profile === hwFilter);
  const sm = DATA.shared_meta || { shared_cases: 0, shared_checks: 0, mismatched: false };
  const canShared = allRuns.length >= 2 && Number(sm.shared_cases || 0) > 0;
  if (!canShared) scoreScope = 'all';

  const hasAllC1 = runs.length > 0 && runs.every(r => typeof (r.perf_summary || {}).c1_decode_tok_s === 'number');
  const hasAnyC1 = runs.some(r => typeof (r.perf_summary || {}).c1_decode_tok_s === 'number');
  const hasAnyCaseTime = allRuns.some(r => Number((r.overall || {}).total_case_s || 0) > 0);
  const hasAnyCompTokens = allRuns.some(r => Number((r.overall || {}).total_completion_tokens || 0) > 0);
  const hasAnyTotalTokens = allRuns.some(r => Number((r.overall || {}).total_tokens || 0) > 0 || Number((r.overall || {}).total_prompt_tokens || 0) > 0);

  let xMode = forcedX || paretoX;
  if (xMode === 'c1' && !hasAllC1) xMode = 'eval';
  const xMeta = paretoXMeta(xMode);

  const hwOpts = ['all', ...hws].map(h => `<option value="${esc(h)}" ${hwFilter === h ? 'selected' : ''}>${h === 'all' ? 'All Hardware (Full-Stack)' : h}</option>`).join('');
  const mixedHw = hwFilter === 'all' && hws.length > 1;
  const yLabel = yMetricLabel(paretoY);
  const hwBanner = mixedHw && !xMeta.isTokens
    ? `<div class="banner">Full-stack view across ${hws.length} hardware profiles. ${xMeta.isTime ? 'Case time reflects model verbosity + engine + hardware + runner concurrency combined' : 'Throughput on the X-axis reflects model + engine + hardware combined'}; filter to one rig to isolate stack behavior.</div>`
    : '';
  const paretoDir = xMeta.minX ? 'Upper-left = Pareto optimal' : 'Upper-right = Pareto optimal';

  return `
    <div class="stage-head">
      <h1 class="stage-title">${esc(xMeta.title)}${mixedHw && !xMeta.isTokens ? ' (Full-Stack)' : ''}</h1>
      <div class="stage-meta" id="stageMetaY">Y: ${esc(yLabel)} | Bubble size: reasoning token share | ${paretoDir}</div>
    </div>
    ${hwBanner}
    ${renderWeightControlsHtml('')}
    <div class="controls-row interactive-only">
      <div class="ctrl-group">
        <span class="ctrl-lbl">X:</span>
        ${hasAnyCaseTime ? `<button class="btn ${xMode === 'case_time' ? 'active' : ''}" data-par-x="case_time">Case Time</button>
        <button class="btn ${xMode === 'median_case' ? 'active' : ''}" data-par-x="median_case">Median Case</button>` : ''}
        ${hasAnyCompTokens ? `<button class="btn ${xMode === 'comp_tokens' ? 'active' : ''}" data-par-x="comp_tokens">Comp Tokens</button>` : ''}
        ${hasAnyTotalTokens ? `<button class="btn ${xMode === 'total_tokens' ? 'active' : ''}" data-par-x="total_tokens">Total Tokens</button>` : ''}
        ${hasAnyC1 ? `<button class="btn ${xMode === 'c1' ? 'active' : ''}" data-par-x="c1">c=1 tok/s</button>` : ''}
        <button class="btn ${xMode === 'eval' ? 'active' : ''}" data-par-x="eval">Eval tok/s</button>
        ${CAPS.has_perf ? `<button class="btn ${xMode === 'depth' ? 'active' : ''}" data-par-x="depth">Depth tok/s</button>
        <button class="btn ${xMode === 'c4' ? 'active' : ''}" data-par-x="c4">c=4 Agg</button>` : ''}
        <button class="btn ${xMode === 'ttft' ? 'active' : ''}" data-par-x="ttft">TTFT</button>
      </div>
      <div class="ctrl-group">
        ${xMeta.minX ? `<button class="btn ${paretoScale === 'log' ? 'active' : ''}" id="btnParetoScale">${paretoScale === 'log' ? 'Scale: Log2' : 'Scale: Linear'}</button>` : ''}
        ${canShared ? `<button class="btn ${scoreScope === 'shared' ? 'active' : ''}" id="btnParetoShared">${scoreScope === 'shared' ? 'Shared Only: ON' : 'Shared Only: OFF'}</button>` : ''}
        <select class="ctrl-select" id="paretoHwSel">${hwOpts}</select>
      </div>
    </div>
    <div id="weightBodyMount">${renderParetoBody(forcedX)}</div>
  `;
}

function renderContention() {
  const allRuns = DATA.runs || [];
  const hws = uniqueHardware();
  if (hwFilter !== 'all' && !hws.includes(hwFilter)) hwFilter = 'all';
  const runs = hwFilter === 'all' ? allRuns : allRuns.filter(r => r.hardware_profile === hwFilter);
  const grouped = hwFilter === 'all' && hws.length > 1;

  const mkBars = (title, sub, subset, getter, fmt) => {
    const valid = subset.map(r => [r, getter(r), allRuns.indexOf(r)]).filter(([, v]) => typeof v === 'number');
    if (!valid.length) return '';
    const maxV = Math.max(0.01, ...valid.map(([, v]) => v));

    const renderGroup = items => items.map(([r, v, idx]) => {
      const w = Math.max(3, (v / maxV) * 100);
      return `<div class="bar-item">
        <div class="bar-head">
          <div class="bar-lbl">${esc(r.label)} <span class="panel-sub">(${esc(r.engine)} / ${esc(r.quant)})</span></div>
          <div class="bar-val">${fmt(v)}</div>
        </div>
        <div class="bar-outer"><div class="bar-inner" style="width:${w}%;background:${COLORS[idx % COLORS.length]};"></div></div>
      </div>`;
    }).join('');

    let body = '';
    if (grouped) {
      const byHw = {};
      valid.forEach(item => {
        const hw = item[0].hardware_profile || 'unspecified';
        (byHw[hw] = byHw[hw] || []).push(item);
      });
      body = Object.entries(byHw).map(([hw, items]) =>
        `<div class="hw-group-hdr">${esc(hw)}</div>${renderGroup(items)}`
      ).join('');
    } else {
      body = renderGroup(valid);
    }
    return `<div class="panel"><div class="panel-title"><span>${esc(title)}</span><span class="panel-sub">${esc(sub)}</span></div>${body}</div>`;
  };

  const pickOverlap = r => ((r.perf && r.perf.overlap) || []).slice(-1)[0] || {};
  const pickSess = r => ((r.perf && r.perf.sessions) || [])[0] || {};
  const pickPrefill = r => ((r.perf && r.perf.prefill) || []).slice(-1)[0] || {};
  const pickDecode = r => ((r.perf && r.perf.decode) || []).find(d => d.prompt_kind === 'code' && d.concurrency === 4)
    || ((r.perf && r.perf.decode) || []).slice(-1)[0] || {};

  const panels = [
    mkBars('Multi-Bot Overlap Decode Speed', 'higher is better', runs, r => pickOverlap(r).active_overlap_decode_tok_s_median, v => v.toFixed(1) + ' tok/s'),
    mkBars('Max Inter-Token Stutter (ITL during wakeup)', 'lower is better', runs, r => pickOverlap(r).active_overlap_max_itl_s, v => v.toFixed(2) + ' s'),
    mkBars('Cold Wakeup TTFT (median)', 'lower is better', runs, r => pickOverlap(r).wake_ttft_median_s, v => v.toFixed(1) + ' s'),
    mkBars('Multi-Session Resume TTFT (median)', 'lower is better', runs, r => pickSess(r).resume_ttft_median_s, v => v.toFixed(2) + ' s'),
    mkBars('Max-Depth Decode Throughput', 'higher is better', runs, r => pickPrefill(r).depth_decode_tok_s, v => v.toFixed(1) + ' tok/s'),
    mkBars('Max-Depth Warm Prefix TTFT', 'lower is better', runs, r => pickPrefill(r).warm_ttft_s, v => v.toFixed(2) + ' s'),
    mkBars('Concurrent Code Decode (aggregate)', 'higher is better', runs, r => pickDecode(r).aggregate_tok_s, v => v.toFixed(1) + ' tok/s'),
    mkBars('Visible Output Decode Speed', 'higher is better', runs, r => pickDecode(r).per_stream_visible_median_tok_s, v => v.toFixed(1) + ' tok/s'),
  ].filter(Boolean);

  const hwOpts = ['all', ...hws].map(h => `<option value="${esc(h)}" ${hwFilter === h ? 'selected' : ''}>${h === 'all' ? 'All Hardware (Grouped by Rig)' : h}</option>`).join('');
  const hwBanner = grouped
    ? `<div class="banner">Grouped by hardware profile (${hws.join(' vs ')}). Compare speed and contention directly within the same rig; cross-rig bars reflect full stack (hardware + engine + model).</div>`
    : '';

  return `
    <div class="stage-head">
      <h1 class="stage-title">Performance &amp; Multi-Bot Contention</h1>
      <div class="stage-meta">${hwFilter === 'all' ? `${runs.length} runs across ${hws.length} hardware profile(s)` : hwFilter}</div>
    </div>
    ${hwBanner}
    <div class="controls-row interactive-only">
      <select class="ctrl-select" id="perfHwSel">${hwOpts}</select>
    </div>
    ${panels.length ? `<div class="grid-2">${panels.join('')}</div>` : '<div class="empty-state">No perf track records found in the supplied runs.</div>'}
  `;
}

function filteredSwimCases() {
  const all = DATA.swimlane_cases || [];
  if (swimTrackFilter === 'all') return all;
  return all.filter(c => c.track === swimTrackFilter);
}

function renderSwimlane() {
  const allCases = DATA.swimlane_cases || [];
  if (!allCases.length) {
    return `<div class="stage-head"><h1 class="stage-title">Case Swimlane</h1></div><div class="empty-state">No non-perf case transcripts available.</div>`;
  }
  const tracks = [...new Set(allCases.map(c => c.track))];
  const visible = filteredSwimCases();
  if (swimCaseIdx >= visible.length) swimCaseIdx = 0;
  const cur = visible[swimCaseIdx];
  const maxTime = Math.max(1, ...cur.runs.map(r => Number(r.total_s || 1)));

  const trackOpts = ['all', ...tracks].map(t => `<option value="${t}" ${swimTrackFilter === t ? 'selected' : ''}>${t === 'all' ? 'All tracks' : trackLabel(t)}</option>`).join('');
  const caseOpts = visible.map((c, idx) => {
    const scores = c.runs.map(r => `${r.checks_passed}/${r.checks_total}`).join(' vs ');
    return `<option value="${idx}" ${idx === swimCaseIdx ? 'selected' : ''}>[${trackLabel(c.track)}] ${c.case_id} (${scores})</option>`;
  }).join('');

  const rows = cur.runs.map((r, rIdx) => {
    const segs = r.steps.map((st, sIdx) => {
      const pct = (Number(st.dur_s || 0.2) / maxTime) * 100;
      const faded = swimClock > 0 && (Number(st.elapsed_s || 0) - Number(st.dur_s || 0)) > swimClock ? 'opacity:0.22;' : '';
      return `<div class="seg-block seg-${st.kind}" style="width:${pct}%;${faded}" data-r="${rIdx}" data-s="${sIdx}" title="Step ${st.step}: ${esc(st.phase)} (${st.dur_s}s)"></div>`;
    }).join('');
    const phLeft = Math.min(100, (swimClock / maxTime) * 100);
    const ph = swimClock > 0 ? `<div class="playhead" style="left:${phLeft}%"></div>` : '';
    const stopTag = r.stop_reason && r.stop_reason !== 'completed' ? ` | ${r.stop_reason}` : '';
    return `<div class="swim-row">
      <div class="swim-head">
        <div class="bar-lbl"><strong>${esc(r.label)}</strong> <span class="stage-meta">(${esc(r.hardware)})</span></div>
        <div class="stage-meta">${r.status.toUpperCase()} | ${r.checks_passed}/${r.checks_total} checks | ${r.steps.length} segs | ${r.total_s}s${esc(stopTag)}</div>
      </div>
      <div class="swim-bar">${segs}${ph}</div>
    </div>`;
  }).join('');

  return `
    <div class="stage-head">
      <h1 class="stage-title">Case Swimlane: ${esc(trackLabel(cur.track))} / ${esc(cur.case_id)}</h1>
      <div class="interactive-only" style="display:flex;gap:8px;align-items:center;flex-wrap:wrap;">
        <button class="btn" id="btnSwimPlay">${swimTimer ? 'Pause Race' : 'Play Clock Sync'}</button>
        <button class="btn" id="btnSwimReset">Reset</button>
        <span class="stage-meta">${swimClock.toFixed(0)}s / ${Math.round(maxTime)}s</span>
      </div>
    </div>
    <div class="controls-row interactive-only">
      <select class="ctrl-select" id="swimTrackSel">${trackOpts}</select>
      <select class="ctrl-select" id="swimCaseSel" style="flex:1;min-width:240px;">${caseOpts}</select>
    </div>
    <div class="legend">
      <span class="dot-lbl"><span class="swatch seg-prefill"></span>Prefill / TTFT</span>
      <span class="dot-lbl"><span class="swatch seg-read"></span>Read / Query / Nav</span>
      <span class="dot-lbl"><span class="swatch seg-edit"></span>Edit / Write / Click</span>
      <span class="dot-lbl"><span class="swatch seg-test"></span>Tests / Export / Pass</span>
      <span class="dot-lbl"><span class="swatch seg-error"></span>Error / Misclick / Fail</span>
      <span class="dot-lbl"><span class="swatch seg-summary"></span>Reasoning / Summary</span>
    </div>
    <div class="panel">${rows}</div>
    <div class="inspector interactive-only" id="swimDetail">Click any timeline segment above to inspect the tool call, phase, duration, reasoning tokens, and visible tokens.</div>
  `;
}

function renderRuler() {
  const ru = DATA.ruler || { curves: [], maps: [] };
  if (!ru.curves.length && !ru.maps.length) {
    return `<div class="stage-head"><h1 class="stage-title">RULER Effective-Context Curve &amp; Depth Map</h1></div><div class="empty-state">No RULER track records found in these runs.</div>`;
  }
  const allDepths = [...new Set(ru.curves.flatMap(c => c.points.map(p => p.depth)))].sort((a, b) => a - b);
  const W = 760, H = 260, padL = 50, padR = 26, padT = 20, padB = 40;
  const sx = d => {
    const idx = allDepths.indexOf(d);
    if (allDepths.length <= 1) return (padL + W - padR) / 2;
    return padL + (idx / (allDepths.length - 1)) * (W - padL - padR);
  };
  const sy = v => H - padB - (v / 100) * (H - padT - padB);

  const lines = ru.curves.map((c, ci) => {
    const col = COLORS[ci % COLORS.length];
    const d = c.points.map((p, i) => `${i === 0 ? 'M' : 'L'}${sx(p.depth)},${sy(p.score_pct)}`).join(' ');
    const dots = c.points.map(p => `<circle cx="${sx(p.depth)}" cy="${sy(p.score_pct)}" r="4" fill="${col}"><title>${esc(c.label)} @ ${Math.round(p.depth/1024)}k: ${p.score_pct}%</title></circle>`).join('');
    return `<path d="${d}" fill="none" stroke="${col}" stroke-width="2.5" />${dots}`;
  }).join('');

  const xLabels = allDepths.map(d => `<text x="${sx(d)}" y="${H - 12}" text-anchor="middle" fill="#8b95a9" font-size="11" font-family="monospace">${Math.round(d >= 1024 && d % 1024 === 0 ? d / 1024 : d / 1000)}k</text>`).join('');
  const yLabels = [0, 50, 100].map(v => `
    <line x1="${padL}" y1="${sy(v)}" x2="${W - padR}" y2="${sy(v)}" stroke="#252c3c" stroke-dasharray="3,3" />
    <text x="${padL - 8}" y="${sy(v) + 4}" text-anchor="end" fill="#8b95a9" font-size="11" font-family="monospace">${v}%</text>
  `).join('');

  const legend = ru.curves.map((c, i) => `<span class="dot-lbl"><span class="swatch" style="background:${COLORS[i % COLORS.length]}"></span>${esc(c.label)}</span>`).join('');

  const mapsHtml = ru.maps.slice(0, 8).map(m => {
    const bars = m.models.map(md => {
      const col = md.passed ? 'var(--green)' : 'var(--red)';
      const pins = m.positions.map(p => `<div class="depth-pin" style="left:${p * 100}%;background:${col};" title="${esc(md.label)} @ ${(p * 100).toFixed(1)}%: ${md.checks}"></div>`).join('');
      return `<div>
        <div class="bar-head"><span class="bar-lbl">${esc(md.label)}</span><span class="bar-val">${md.checks} (${md.score_pct}%)</span></div>
        <div class="depth-bar-wrap">${pins}</div>
      </div>`;
    }).join('');
    return `<div style="margin-bottom:14px;"><div style="font-weight:600;font-size:12.5px;margin-bottom:4px;">${esc(m.case_id)}</div>${bars}</div>`;
  }).join('');

  return `
    <div class="stage-head">
      <h1 class="stage-title">RULER Effective-Context Curve &amp; Depth Map</h1>
      <div class="stage-meta">NVIDIA RULER (Apache-2.0)</div>
    </div>
    <div class="legend">${legend}</div>
    <div class="grid-2">
      <div class="panel">
        <div class="panel-title"><span>Mean Score vs Context Depth</span><span class="panel-sub">0% to 100%</span></div>
        <svg viewBox="0 0 ${W} ${H}" style="width:100%;height:auto;display:block;">${yLabels}${xLabels}${lines}</svg>
      </div>
      <div class="panel">
        <div class="panel-title"><span>Needle &amp; Chain Position Radar</span><span class="panel-sub">0% to 100% context depth</span></div>
        ${mapsHtml}
      </div>
    </div>
  `;
}

function renderLegal() {
  const contracts = (DATA.legal && DATA.legal.contracts) || [];
  if (!contracts.length) {
    return `<div class="stage-head"><h1 class="stage-title">CUAD v1 Full-Contract 41-Clause Audit Grid</h1></div><div class="empty-state">No legal (CUAD) track records found in these runs.</div>`;
  }
  if (legalContractIdx >= contracts.length) legalContractIdx = 0;
  const c = contracts[legalContractIdx];
  if (legalModelIdx >= c.models.length) legalModelIdx = 0;
  const m = c.models[legalModelIdx];

  const failReasonMap = {};
  (m.failure_reasons || []).forEach(r => {
    const idx = r.indexOf(':');
    if (idx > 0) failReasonMap[r.slice(idx + 1)] = r.slice(0, idx);
  });
  const entries = Object.entries(m.checks || {});
  if (!legalSelectedCat && entries.length) legalSelectedCat = entries[0][0];

  const tiles = entries.map(([cat, ok]) => {
    const reason = failReasonMap[cat] || (ok ? 'pass' : 'fail');
    const tagCls = ok ? 'tag-pass' : (reason === 'false_positive' ? 'tag-fp' : 'tag-fail');
    return `<div class="cuad-tile ${cat === legalSelectedCat ? 'selected' : ''}" data-cat="${esc(cat)}">
      <span style="word-break:break-word;">${esc(cat)}</span>
      <span class="tag ${tagCls}">${esc(reason)}</span>
    </div>`;
  }).join('');

  const cOpts = contracts.map((item, i) => `<option value="${i}" ${i === legalContractIdx ? 'selected' : ''}>${esc(item.case_id)} (${item.estimated_tokens.toLocaleString()} tok)</option>`).join('');
  const mOpts = c.models.map((item, i) => `<option value="${i}" ${i === legalModelIdx ? 'selected' : ''}>${esc(item.label)} (${item.score_pct}%)</option>`).join('');

  const selOk = m.checks[legalSelectedCat];
  const selReason = failReasonMap[legalSelectedCat] || (selOk ? 'passed' : 'failed');
  const detailTxt = `Contract: ${c.contract_title} (~${c.estimated_tokens.toLocaleString()} tokens)
Model: ${m.label} | Score: ${m.score_pct}% | Presence F1: ${m.presence_f1} | Grounded Recall: ${m.grounded_recall} | Abstention: ${m.abstention_accuracy} | Hallucinated Quotes: ${m.hallucinated_quotes}
Selected Category: ${legalSelectedCat} -> ${selReason}`;

  return `
    <div class="stage-head">
      <h1 class="stage-title">CUAD v1 Full-Contract 41-Clause Audit Grid</h1>
      <div class="stage-meta">The Atticus Project (CC BY 4.0)</div>
    </div>
    <div class="controls-row">
      <select class="ctrl-select" id="legalContractSel" style="flex:1;min-width:240px;">${cOpts}</select>
      <select class="ctrl-select" id="legalModelSel">${mOpts}</select>
    </div>
    <div class="panel"><div class="cuad-grid">${tiles}</div></div>
    <div class="inspector">${esc(detailTxt)}</div>
  `;
}

function showMemDetail(idx) {
  const el = document.getElementById('memDetail');
  if (!el) return;
  const r = DATA.runs[idx];
  if (!r) return;
  const rv = runView(r);
  const pils = rv.pillars || {};
  const ps = r.perf_summary || {};
  const wStr = typeof r.weights_gb === 'number' ? `${r.weights_gb.toFixed(1)} GB` : 'n/a';
  const pStr = typeof r.peak_memory_gb === 'number' ? `${r.peak_memory_gb.toFixed(1)} GB` : 'n/a';
  const delta = (typeof r.weights_gb === 'number' && typeof r.peak_memory_gb === 'number')
    ? `+${(r.peak_memory_gb - r.weights_gb).toFixed(1)} GB` : 'n/a';
  const pLine = PILLAR_META
    .map(pm => `${pm.label}: ${pils[pm.key] ? pils[pm.key].score_pct.toFixed(1) + '%' : 'n/a'}`)
    .join(' | ');
  const spd = typeof ps.c1_decode_tok_s === 'number'
    ? `${ps.c1_decode_tok_s.toFixed(1)} tok/s (c=1)`
    : (typeof r.overall.median_decode_tok_s === 'number' ? `${r.overall.median_decode_tok_s.toFixed(1)} tok/s (eval)` : 'n/a');
  const wScore = weightedTrackScore(rv);
  const wScoreStr = typeof wScore === 'number' ? `${wScore.toFixed(1)}%` : 'n/a';
  el.textContent =
    `${r.label} (${r.hardware_profile}, ${r.engine} / ${r.quant}, KV: ${r.kv_quant || 'unspecified'})\n` +
    `Memory: ${wStr} weights -> ${pStr} peak (${delta} KV/runtime) | Speed: ${spd}\n` +
    `${activeScoreTitle()}: ${wScoreStr} | 4-Pillar: ${rv.composites.four_pillar_pct ?? 'n/a'}% | Text/Code (3P): ${rv.composites.text_code_pct ?? 'n/a'}% | ${pLine}\n` +
    `Budget/Cap Stops: ${formatStopSummary(r)}`;
}

function showParetoDetail(idx) {
  const el = document.getElementById('paretoDetail');
  if (!el) return;
  const r = DATA.runs[idx];
  if (!r) return;
  const rv = runView(r);
  const st = enabledTrackStats(rv);
  const pils = rv.pillars || {};
  const ps = r.perf_summary || {};
  const pLine = PILLAR_META
    .map(pm => `${pm.label}: ${pils[pm.key] ? pils[pm.key].score_pct.toFixed(1) + '%' : 'n/a'}`)
    .join(' | ');
  const wScore = weightedTrackScore(rv);
  const wScoreStr = typeof wScore === 'number' ? `${wScore.toFixed(1)}%` : 'n/a';
  const caseTimeStr = st.totalCaseS > 0 ? fmtDuration(st.totalCaseS) : 'n/a';
  const medCaseStr = typeof st.medianCaseS === 'number' ? `${st.medianCaseS.toFixed(1)}s` : 'n/a';
  const compStr = st.totalComp > 0 ? fmtTokens(st.totalComp) : 'n/a';
  const totStr = st.totalTokens > 0 ? fmtTokens(st.totalTokens) : 'n/a';
  const tpcStr = typeof st.tokensPerPassedCheck === 'number' ? `${Math.round(st.tokensPerPassedCheck).toLocaleString()} comp tok/check` : 'n/a';
  el.textContent =
    `${r.label} (${r.hardware_profile}, ${r.engine} / ${r.quant})\n` +
    `${activeScoreTitle()}: ${wScoreStr} | 4-Pillar: ${rv.composites.four_pillar_pct ?? 'n/a'}% | Text/Code (3P): ${rv.composites.text_code_pct ?? 'n/a'}% | ${pLine}\n` +
    `Case Time: ${caseTimeStr} cumulative (${medCaseStr} median) | Tokens: ${compStr} completion (${st.reasoningPct.toFixed(1)}% reasoning), ${totStr} total | ${tpcStr}\n` +
    `Perf c=1: ${ps.c1_decode_tok_s ?? 'n/a'} tok/s | Eval Load: ${Number(r.overall.median_decode_tok_s || 0).toFixed(1)} tok/s`;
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
  if (btnPlay) {
    btnPlay.onclick = () => {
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
  }
  if (btnReset) {
    btnReset.onclick = () => { stopSwim(); swimClock = 0; stage.innerHTML = renderSwimlane(); bindSwimEvents(); };
  }
  stage.querySelectorAll('.seg-block').forEach(seg => {
    seg.onclick = () => {
      const r = cur.runs[Number(seg.dataset.r)];
      const st = r.steps[Number(seg.dataset.s)];
      document.getElementById('swimDetail').textContent =
        `${r.label} | Step ${st.step} (${st.phase})\n` +
        `Action: ${st.summary}\n` +
        `Duration: ${st.dur_s}s (elapsed ${st.elapsed_s}s) | Status: ${st.ok ? 'OK' : 'ERROR'} | ` +
        `Reasoning: ${st.reasoning_tokens} tok | Visible: ${st.visible_tokens} tok`;
    };
  });
}

function updateTabVisibility() {
  const badge = document.getElementById('suiteBadge');
  if (badge) badge.textContent = IS_V04 ? 'v0.4' : 'legacy';
  const showMap = {
    memory: true,
    heatmap: true,
    pillars: true,
    pareto: true,
    contention: Boolean(CAPS.has_perf),
    swimlane: Boolean(CAPS.has_swimlane),
    ruler: Boolean(CAPS.has_ruler),
    legal: Boolean(CAPS.has_legal),
  };
  document.querySelectorAll('#viewTabs button').forEach(b => {
    const v = b.dataset.view;
    b.classList.toggle('hidden-tab', showMap[v] === false);
  });
}

const PARETO_CARD_X = {
  case_time: 'case_time',
  comp_tokens: 'comp_tokens',
  total_tokens: 'total_tokens',
};

function render() {
  stopSwim();
  updateTabVisibility();
  const effectiveTab = activeView === 'memory_speed'
    ? 'memory'
    : (PARETO_CARD_X[activeView] ? 'pareto' : activeView);
  document.querySelectorAll('#viewTabs button').forEach(b => b.classList.toggle('active', b.dataset.view === effectiveTab));
  document.querySelectorAll('#aspectTabs button').forEach(b => b.classList.toggle('active', b.dataset.aspect === activeAspect));

  const stage = document.getElementById('stage');
  stage.className = 'stage' + (activeAspect !== 'full' ? ' aspect-' + activeAspect : '');

  if (activeView === 'memory' || activeView === 'memory_speed') {
    const forced = activeView === 'memory_speed' ? 'c1_speed' : null;
    const bindMemNodes = () => {
      stage.querySelectorAll('.mem-node, .legend-card').forEach(node => {
        node.onclick = () => showMemDetail(Number(node.dataset.idx));
      });
    };
    stage.innerHTML = renderMemory(forced);
    const hwSel = document.getElementById('memHwSel');
    if (hwSel) hwSel.onchange = e => { hwFilter = e.target.value; render(); };
    stage.querySelectorAll('[data-mem-y]').forEach(btn => {
      btn.onclick = () => { activeView = 'memory'; memoryY = btn.dataset.memY; render(); };
    });
    stage.querySelectorAll('[data-mem-basis]').forEach(btn => {
      btn.onclick = () => { memoryBasis = btn.dataset.memBasis; render(); };
    });
    const bSc = document.getElementById('btnMemScale');
    if (bSc) bSc.onclick = () => {
      const isCurrentlyLog = bSc.textContent.includes('Log2');
      memoryScale = isCurrentlyLog ? 'linear' : 'log';
      render();
    };
    const bSh = document.getElementById('btnMemShared');
    if (bSh) bSh.onclick = () => { scoreScope = scoreScope === 'shared' ? 'all' : 'shared'; render(); };
    bindWeightEvents(() => {
      const mount = document.getElementById('weightBodyMount');
      if (mount) mount.innerHTML = renderMemoryBody(forced);
      const sm = DATA.shared_meta || {};
      const metaEl = document.getElementById('stageMetaY');
      if (metaEl) metaEl.textContent = `Y: ${yMetricLabel(forced || memoryY)} | ${scoreScope === 'shared' ? sharedLabelText(sm) : 'All scored checks'} | Upper-left = Pareto optimal`;
      bindMemNodes();
    });
    bindMemNodes();
  } else if (activeView === 'heatmap') {
    const bindSortHeaders = () => {
      stage.querySelectorAll('th[data-sort]').forEach(th => {
        th.onclick = () => { sortCol = th.dataset.sort; render(); };
      });
    };
    stage.innerHTML = renderHeatmap();
    bindSortHeaders();
    const bP = document.getElementById('btnModePillars');
    const bT = document.getElementById('btnModeTracks');
    const bAll = document.getElementById('btnScopeAll');
    const bSh = document.getElementById('btnScopeShared');
    if (bP) bP.onclick = () => { heatmapMode = 'pillars'; if (sortCol.startsWith('trk:')) sortCol = 'weighted'; render(); };
    if (bT) bT.onclick = () => { heatmapMode = 'tracks'; if (sortCol.startsWith('pil:')) sortCol = 'weighted'; render(); };
    if (bAll) bAll.onclick = () => { scoreScope = 'all'; render(); };
    if (bSh) bSh.onclick = () => { scoreScope = 'shared'; render(); };
    bindWeightEvents(() => {
      const mount = document.getElementById('weightBodyMount');
      if (mount) mount.innerHTML = renderHeatmapBody();
      const metaEl = document.getElementById('stageMetaY');
      if (metaEl) metaEl.textContent = `${(DATA.runs || []).length} models | sorted by ${activeScoreTitle()} | click any column header to sort`;
      bindSortHeaders();
    });
  } else if (activeView === 'pillars') {
    stage.innerHTML = renderPillars();
    const bAll = document.getElementById('btnPilAll');
    const bSh = document.getElementById('btnPilShared');
    if (bAll) bAll.onclick = () => { scoreScope = 'all'; render(); };
    if (bSh) bSh.onclick = () => { scoreScope = 'shared'; render(); };
  } else if (activeView === 'pareto' || PARETO_CARD_X[activeView]) {
    const forcedX = PARETO_CARD_X[activeView] || null;
    const bindParetoNodes = () => {
      stage.querySelectorAll('.pt-node, .legend-card').forEach(node => {
        node.onclick = () => showParetoDetail(Number(node.dataset.idx));
      });
    };
    stage.innerHTML = renderPareto(forcedX);
    const hwSel = document.getElementById('paretoHwSel');
    if (hwSel) hwSel.onchange = e => { hwFilter = e.target.value; render(); };
    stage.querySelectorAll('[data-par-x]').forEach(btn => {
      btn.onclick = () => { activeView = 'pareto'; paretoX = btn.dataset.parX; render(); };
    });
    const bPSc = document.getElementById('btnParetoScale');
    if (bPSc) bPSc.onclick = () => { paretoScale = paretoScale === 'log' ? 'linear' : 'log'; render(); };
    const bPS = document.getElementById('btnParetoShared');
    if (bPS) bPS.onclick = () => { scoreScope = scoreScope === 'shared' ? 'all' : 'shared'; render(); };
    bindWeightEvents(() => {
      const mount = document.getElementById('weightBodyMount');
      if (mount) mount.innerHTML = renderParetoBody(forcedX);
      const xMeta = paretoXMeta(forcedX || paretoX);
      const paretoDir = xMeta.minX ? 'Upper-left = Pareto optimal' : 'Upper-right = Pareto optimal';
      const metaEl = document.getElementById('stageMetaY');
      if (metaEl) metaEl.textContent = `Y: ${yMetricLabel(paretoY)} | Bubble size: reasoning token share | ${paretoDir}`;
      bindParetoNodes();
    });
    bindParetoNodes();
  } else if (activeView === 'contention') {
    stage.innerHTML = renderContention();
    const hwSel = document.getElementById('perfHwSel');
    if (hwSel) hwSel.onchange = e => { hwFilter = e.target.value; render(); };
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
    stage.querySelectorAll('.cuad-tile').forEach(t => {
      t.onclick = () => { legalSelectedCat = t.dataset.cat; render(); };
    });
  }
}

document.querySelectorAll('#viewTabs button').forEach(b => {
  b.onclick = () => { activeView = b.dataset.view; render(); };
});
document.querySelectorAll('#aspectTabs button').forEach(b => {
  b.onclick = () => { activeAspect = b.dataset.aspect; render(); };
});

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
