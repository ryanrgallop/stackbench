from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from stackbench.schema import sanitize_obj

ASPECT_VIEWPORTS: dict[str, tuple[int, int]] = {
    "16:9": (1920, 1080),
    "1:1": (1080, 1080),
    "4:5": (1080, 1350),
    "9:16": (1080, 1920),
}

_CARD_VIEWS: tuple[str, ...] = (
    "heatmap",
    "pareto",
    "memory",
    "memory_speed",
    "contention",
    "swimlane",
    "ruler",
    "legal",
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
            for k in ("create", "update", "archive", "delete", "send", "draft", "queue", "run_service", "restart", "purge")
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
    """Build sanitized payload for report.html: heatmap, Pareto, contention, universal swimlane, RULER, and CUAD."""
    from stackbench.replay import _build_run_case_payload

    runs_out: list[dict[str, Any]] = []
    swimlane_cases: dict[tuple[str, str], dict[str, Any]] = {}
    ruler_curves: list[dict[str, Any]] = []
    ruler_maps: dict[str, dict[str, Any]] = {}
    legal_contracts: dict[str, dict[str, Any]] = {}

    for idx, (rdir_raw, entry, recs) in enumerate(zip(run_dirs, entries, records_by_run, strict=True)):
        rdir = Path(rdir_raw)
        meta = entry["meta"]
        summary = entry["summary"]
        shared = entry.get("shared_summary")
        weights = str(meta.get("weights") or "").strip()
        label = (
            weights
            if weights and weights != "unspecified" and "[REDACTED" not in weights
            else str(meta.get("model") or meta.get("run_id") or f"run_{idx + 1}")
        )

        perf_dec = entry["perf"].get("decode") or []
        perf_pf = entry["perf"].get("prefill") or []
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

        runs_out.append(
            {
                "run_id": meta.get("run_id"),
                "label": label,
                "model": meta.get("model"),
                "hardware_profile": meta.get("hardware_profile") or "unspecified",
                "engine": meta.get("engine") or "unspecified",
                "quant": meta.get("quant") or "unspecified",
                "kv_quant": meta.get("kv_quant") or "unspecified",
                "weights_gb": meta.get("weights_gb"),
                "peak_memory_gb": meta.get("peak_memory_gb"),
                "reasoning_effort": meta.get("reasoning_effort", "default"),
                "overall": summary["overall"],
                "tracks": summary["tracks"],
                "pillars": summary.get("pillars") or {},
                "composites": summary.get("composites") or {},
                "shared_overall": (shared["overall"] if shared else None),
                "shared_tracks": (shared["tracks"] if shared else None),
                "shared_pillars": (shared.get("pillars") if shared else None),
                "shared_composites": (shared.get("composites") if shared else None),
                "agent_severity": summary.get("agent_severity") or {},
                "perf": entry["perf"],
                "perf_summary": perf_summary,
            }
        )

        # Collect repeat-0 records for Swimlane, RULER depth map, and CUAD 41-clause audit grid.
        ruler_by_depth: dict[int, list[float]] = {}
        for rec in recs:
            track = str(rec.get("track") or "")
            if track == "perf" or int(rec.get("repeat") or 0) != 0:
                continue
            if rec.get("status") not in ("pass", "fail"):
                continue
            cid = str(rec.get("case_id") or "")
            det = rec.get("details") or {}

            # Universal swimlane entry (uses real multi-step transcripts when present, otherwise TTFT/Reasoning/Answer bar).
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

            # RULER depth curve & needle/chain radar extraction.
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

            # CUAD 41-clause audit grid extraction.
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

    # Order swimlane cases: multi-step tracks with disagreements first so the default case is immediately interesting.
    _SWIM_PRIO = {
        "reso_pipeline": 0,
        "web_workflow": 1,
        "git_workflow": 2,
        "agent": 3,
        "anchor": 4,
        "vision": 5,
        "legal": 6,
        "ruler": 7,
        "structured": 8,
        "longctx": 9,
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

    return sanitize_obj(
        {
            "runs": runs_out,
            "shared_meta": shared_meta or {"shared_cases": 0, "union_cases": 0, "mismatched": False},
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


def render_report_html(report_data: dict[str, Any]) -> str:
    payload_json = json.dumps(report_data, ensure_ascii=False).replace("</script>", "<\\/script>")
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>StackBench Report</title>
<style>
  :root {{
    --bg: #0a0c10;
    --surface: #12161f;
    --surface-2: #181d29;
    --border: #252c3c;
    --text: #eef2f8;
    --muted: #8b95a9;
    --blue: #38bdf8;
    --amber: #f59e0b;
    --green: #22c55e;
    --red: #ef4444;
    --purple: #a78bfa;
    --slate: #64748b;
    --magenta: #ec4899;
    --mono: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
    --sans: -apple-system, BlinkMacSystemFont, "Inter", "Segoe UI", Roboto, sans-serif;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0;
    background: var(--bg);
    color: var(--text);
    font-family: var(--sans);
    font-size: 14px;
    line-height: 1.45;
  }}
  body.card-mode .toolbar,
  body.card-mode .interactive-only {{ display: none !important; }}
  body.card-mode .canvas-wrap {{ padding: 0; min-height: 100vh; align-items: stretch; }}
  body.card-mode .stage {{
    max-width: none !important;
    width: 100%;
    min-height: 100vh;
    border: none;
    border-radius: 0;
    padding: 28px 34px;
  }}
  .toolbar {{
    position: sticky;
    top: 0;
    z-index: 20;
    background: rgba(10, 12, 16, 0.94);
    backdrop-filter: blur(8px);
    border-bottom: 1px solid var(--border);
    padding: 12px 20px;
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 10px;
  }}
  .brand {{ font-weight: 600; font-size: 15px; }}
  .tabs, .aspects {{
    display: flex;
    flex-wrap: wrap;
    gap: 4px;
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 3px;
  }}
  .tabs button, .aspects button {{
    background: transparent;
    color: var(--muted);
    border: none;
    border-radius: 6px;
    padding: 6px 11px;
    font-size: 12.5px;
    font-weight: 500;
    cursor: pointer;
  }}
  .tabs button.active, .aspects button.active {{
    background: var(--surface-2);
    color: var(--text);
    box-shadow: inset 0 0 0 1px var(--border);
  }}
  .canvas-wrap {{
    display: flex;
    justify-content: center;
    padding: 20px;
  }}
  .stage {{
    width: 100%;
    max-width: 1360px;
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 22px 24px;
  }}
  .stage.aspect-16x9 {{ max-width: 1280px; aspect-ratio: 16 / 9; overflow: auto; }}
  .stage.aspect-1x1 {{ max-width: 780px; aspect-ratio: 1 / 1; overflow: auto; }}
  .stage.aspect-4x5 {{ max-width: 700px; aspect-ratio: 4 / 5; overflow: auto; }}
  .stage.aspect-9x16 {{ max-width: 460px; aspect-ratio: 9 / 16; overflow: auto; }}
  .stage-head {{
    display: flex;
    justify-content: space-between;
    align-items: baseline;
    flex-wrap: wrap;
    gap: 10px;
    margin-bottom: 16px;
    padding-bottom: 12px;
    border-bottom: 1px solid var(--border);
  }}
  .stage-title {{ font-size: 18px; font-weight: 600; margin: 0; }}
  .stage-meta {{ font-family: var(--mono); font-size: 12px; color: var(--muted); }}
  .controls-row {{ display: flex; flex-wrap: wrap; gap: 8px; align-items: center; margin-bottom: 14px; }}
  select.ctrl-select {{
    background: #0d1017;
    color: var(--text);
    border: 1px solid var(--border);
    border-radius: 7px;
    padding: 6px 10px;
    font-size: 12.5px;
    max-width: 100%;
  }}
  .btn {{
    background: var(--surface-2);
    color: var(--text);
    border: 1px solid var(--border);
    border-radius: 6px;
    padding: 6px 11px;
    font-size: 12px;
    cursor: pointer;
  }}
  .btn.active {{ border-color: var(--blue); color: var(--blue); }}
  .table-wrap {{ overflow-x: auto; }}
  table {{
    width: 100%;
    border-collapse: collapse;
    font-family: var(--mono);
    font-size: 12px;
  }}
  th, td {{
    padding: 9px 10px;
    border-bottom: 1px solid var(--border);
    text-align: right;
    vertical-align: middle;
  }}
  th {{
    color: var(--muted);
    font-weight: 500;
    cursor: pointer;
    user-select: none;
    white-space: nowrap;
  }}
  th:first-child, td:first-child {{
    text-align: left;
    font-family: var(--sans);
    min-width: 240px;
    white-space: normal;
  }}
  .model-name {{
    font-weight: 600;
    color: var(--text);
    font-size: 13px;
    word-break: break-word;
  }}
  .model-sub {{
    font-family: var(--mono);
    font-size: 11px;
    color: var(--muted);
    margin-top: 2px;
    white-space: normal;
  }}
  .cell-pill {{
    display: inline-block;
    min-width: 82px;
    padding: 4px 8px;
    border-radius: 6px;
    text-align: center;
    font-weight: 600;
    white-space: nowrap;
  }}
  .grid-2 {{
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 16px;
  }}
  @media (max-width: 860px) {{
    .grid-2 {{ grid-template-columns: 1fr; }}
  }}
  .panel {{
    background: #0d1017;
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 14px 16px;
  }}
  .panel-title {{
    font-size: 13.5px;
    font-weight: 600;
    margin: 0 0 12px 0;
    display: flex;
    justify-content: space-between;
    align-items: baseline;
    flex-wrap: wrap;
    gap: 8px;
  }}
  .panel-sub {{
    font-family: var(--mono);
    font-size: 11.5px;
    color: var(--muted);
    font-weight: 400;
  }}
  .bar-item {{ margin-bottom: 11px; }}
  .bar-head {{
    display: flex;
    justify-content: space-between;
    align-items: baseline;
    gap: 10px;
    margin-bottom: 4px;
    font-size: 12px;
  }}
  .bar-lbl {{
    color: #dbe4f0;
    word-break: break-word;
    line-height: 1.3;
  }}
  .bar-val {{
    font-family: var(--mono);
    font-weight: 600;
    color: var(--text);
    white-space: nowrap;
  }}
  .bar-outer {{
    width: 100%;
    height: 12px;
    background: #161b26;
    border-radius: 4px;
    overflow: hidden;
  }}
  .bar-inner {{ height: 100%; border-radius: 4px; }}
  .hw-group-hdr {{
    font-family: var(--mono);
    font-size: 11px;
    color: var(--blue);
    border-bottom: 1px solid #1e2536;
    padding-bottom: 3px;
    margin: 10px 0 8px;
  }}
  .hw-group-hdr:first-of-type {{ margin-top: 2px; }}
  .banner {{
    background: #1a2030;
    border: 1px solid #2e384f;
    border-radius: 8px;
    padding: 8px 12px;
    font-size: 12px;
    color: #cbd5e1;
    margin-bottom: 12px;
  }}
  .legend {{
    display: flex;
    flex-wrap: wrap;
    gap: 12px;
    font-family: var(--mono);
    font-size: 11.5px;
    color: var(--muted);
    margin-bottom: 12px;
  }}
  .dot-lbl {{ display: inline-flex; align-items: center; gap: 6px; }}
  .swatch {{ width: 10px; height: 10px; border-radius: 3px; display: inline-block; }}
  .swim-row {{ margin-bottom: 16px; }}
  .swim-head {{
    display: flex;
    justify-content: space-between;
    align-items: baseline;
    margin-bottom: 6px;
    gap: 10px;
    flex-wrap: wrap;
  }}
  .swim-bar {{
    height: 30px;
    background: #161b26;
    border: 1px solid var(--border);
    border-radius: 6px;
    display: flex;
    overflow: hidden;
    position: relative;
  }}
  .seg-block {{
    height: 100%;
    border-right: 1px solid rgba(10, 12, 16, 0.75);
    cursor: pointer;
    min-width: 3px;
  }}
  .seg-block:hover {{ opacity: 0.85; outline: 1px solid #fff; z-index: 2; }}
  .seg-prefill {{ background: var(--slate); }}
  .seg-read {{ background: var(--blue); }}
  .seg-edit {{ background: var(--amber); }}
  .seg-test {{ background: var(--green); }}
  .seg-error {{ background: var(--red); }}
  .seg-summary {{ background: var(--purple); }}
  .playhead {{
    position: absolute;
    top: 0;
    bottom: 0;
    width: 2px;
    background: #ffffff;
    pointer-events: none;
  }}
  .inspector {{
    margin-top: 12px;
    background: #0d1017;
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 12px 14px;
    font-family: var(--mono);
    font-size: 12px;
    color: #cbd5e1;
    white-space: pre-wrap;
    word-break: break-word;
  }}
  .depth-bar-wrap {{
    position: relative;
    height: 24px;
    background: #161b26;
    border: 1px solid var(--border);
    border-radius: 5px;
    margin: 5px 0 8px;
  }}
  .depth-pin {{
    position: absolute;
    top: 3px;
    width: 9px;
    height: 16px;
    border-radius: 3px;
    transform: translateX(-50%);
  }}
  .cuad-grid {{
    display: grid;
    grid-template-columns: repeat(auto-fill, minmax(195px, 1fr));
    gap: 6px;
  }}
  .cuad-tile {{
    padding: 7px 9px;
    border-radius: 6px;
    border: 1px solid var(--border);
    font-size: 12px;
    cursor: pointer;
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 8px;
    background: #0d1017;
  }}
  .cuad-tile.selected {{ outline: 2px solid var(--blue); }}
  .tag {{
    font-family: var(--mono);
    font-size: 10.5px;
    padding: 2px 6px;
    border-radius: 4px;
    white-space: nowrap;
  }}
  .tag-pass {{ background: rgba(34,197,94,0.16); color: var(--green); }}
  .tag-fail {{ background: rgba(239,68,68,0.16); color: var(--red); }}
  .tag-fp {{ background: rgba(236,72,153,0.18); color: var(--magenta); }}
  .empty-state {{
    padding: 28px 20px;
    text-align: center;
    color: var(--muted);
    font-family: var(--mono);
    font-size: 12.5px;
  }}
</style>
</head>
<body>
<div class="toolbar">
  <div class="brand">StackBench Report</div>
  <div class="tabs" id="viewTabs">
    <button class="active" data-view="heatmap">Results: Heatmap</button>
    <button data-view="pareto">Results: Quality vs Speed</button>
    <button data-view="memory">Results: Memory Footprint</button>
    <button data-view="contention">Results: Perf &amp; Contention</button>
    <button data-view="swimlane">Test: Swimlane</button>
    <button data-view="ruler">Test: RULER Depth</button>
    <button data-view="legal">Test: CUAD Legal</button>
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
const DATA = {payload_json};
const COLORS = ['#38bdf8', '#f59e0b', '#22c55e', '#a78bfa', '#ec4899', '#14b8a6', '#f97316'];

const params = new URLSearchParams(window.location.search);
let activeView = params.get('view') || 'heatmap';
let activeAspect = (params.get('aspect') || 'full').replace(':', 'x');
if (params.get('card') === '1') document.body.classList.add('card-mode');

let sortCol = 'four_pillar';
let scoreScope = 'all';
let heatmapMode = 'pillars';
let hwFilter = 'all';
let paretoX = 'c1';
let paretoY = 'four_pillar';
let memoryY = 'four_pillar';
let swimCaseIdx = 0;
let swimTrackFilter = 'all';
let swimTimer = null;
let swimClock = 0;
let legalContractIdx = 0;
let legalModelIdx = 0;
let legalSelectedCat = null;

const esc = s => String(s ?? '').replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;');

function runView(r) {{
  if (scoreScope === 'shared' && r.shared_overall) {{
    return {{
      overall: r.shared_overall,
      tracks: r.shared_tracks || {{}},
      pillars: r.shared_pillars || {{}},
      composites: r.shared_composites || {{}},
    }};
  }}
  return {{
    overall: r.overall || {{}},
    tracks: r.tracks || {{}},
    pillars: r.pillars || {{}},
    composites: r.composites || {{}},
  }};
}}

function uniqueHardware() {{
  return [...new Set((DATA.runs || []).map(r => r.hardware_profile || 'unspecified'))];
}}

function heatStyle(pct) {{
  if (pct === null || pct === undefined) return 'background:#161b26;color:#64748b;';
  if (pct >= 90) return 'background:rgba(34,197,94,0.20);color:#4ade80;';
  if (pct >= 75) return 'background:rgba(56,189,248,0.18);color:#7dd3fc;';
  if (pct >= 55) return 'background:rgba(245,158,11,0.18);color:#fbbf24;';
  return 'background:rgba(239,68,68,0.20);color:#f87171;';
}}

function stopSwim() {{
  if (swimTimer) clearInterval(swimTimer);
  swimTimer = null;
}}

function renderHeatmap() {{
  const runs = [...(DATA.runs || [])];
  const sm = DATA.shared_meta || {{ shared_cases: 0, union_cases: 0, mismatched: false }};
  const canShared = runs.length >= 2 && Number(sm.shared_cases || 0) > 0;
  if (!canShared) scoreScope = 'all';

  const pillarCols = [
    ['four_pillar', '4-Pillar Avg'],
    ['text_code', 'Text/Code (3P)'],
    ['pil:coding', 'Coding'],
    ['pil:data_ctx', 'Data & Ctx'],
    ['pil:agent', 'Agent'],
    ['pil:vision_gui', 'Vision & GUI'],
  ];

  const order = ['reso_pipeline', 'git_workflow', 'anchor', 'agent', 'ruler', 'legal', 'structured', 'vision', 'web_workflow', 'longctx'];
  const extraTracks = [...new Set(runs.flatMap(r => Object.keys(runView(r).tracks || {{}})))].filter(t => t !== 'perf' && !order.includes(t)).sort();
  const presentTracks = [...order, ...extraTracks].filter(t => runs.some(r => {{
    const g = (runView(r).tracks || {{}})[t];
    return g && g.checks_total > 0;
  }}));
  const trackCols = [['four_pillar', '4-Pillar Avg'], ['text_code', 'Text/Code (3P)'], ...presentTracks.map(t => ['trk:' + t, t])];
  const cols = heatmapMode === 'pillars' ? pillarCols : trackCols;

  const valFor = (r, key) => {{
    const rv = runView(r);
    if (key === 'four_pillar') return typeof rv.composites.four_pillar_pct === 'number' ? rv.composites.four_pillar_pct : -1;
    if (key === 'text_code') return typeof rv.composites.text_code_pct === 'number' ? rv.composites.text_code_pct : -1;
    if (key.startsWith('pil:')) {{
      const p = (rv.pillars || {{}})[key.slice(4)];
      return p && typeof p.score_pct === 'number' ? p.score_pct : -1;
    }}
    if (key.startsWith('trk:')) {{
      const g = (rv.tracks || {{}})[key.slice(4)];
      if (!g || !g.checks_total) return -1;
      const rate = typeof g.checks_pass_rate === 'number' ? g.checks_pass_rate : (g.checks_passed / g.checks_total);
      return 100 * rate;
    }}
    return -1;
  }};
  runs.sort((a, b) => valFor(b, sortCol) - valFor(a, sortCol));

  const headHtml = cols.map(([k, lbl]) =>
    `<th data-sort="${{k}}">${{esc(lbl)}}${{sortCol === k ? ' v' : ''}}</th>`
  ).join('');

  const rowsHtml = runs.map((r, idx) => {{
    const rv = runView(r);
    const cells = cols.map(([k]) => {{
      if (k === 'four_pillar' || k === 'text_code') {{
        const v = k === 'four_pillar' ? rv.composites.four_pillar_pct : rv.composites.text_code_pct;
        if (typeof v !== 'number') return `<td><span class="cell-pill" style="${{heatStyle(null)}}">n/a</span></td>`;
        const tip = k === 'four_pillar' ? 'Equal weight across scored capability pillars (clean checks)' : 'Equal weight across Coding, Data & Ctx, and Agent (clean checks)';
        return `<td title="${{esc(tip)}}"><span class="cell-pill" style="${{heatStyle(v)}}">${{v.toFixed(1)}}%</span></td>`;
      }}
      if (k.startsWith('pil:')) {{
        const p = (rv.pillars || {{}})[k.slice(4)];
        if (!p) return `<td><span class="cell-pill" style="${{heatStyle(null)}}">n/a</span></td>`;
        const star = Number(p.unclean_count || 0) > 0 ? '*' : '';
        const partialNote = p.raw_checks_passed !== p.clean_checks_passed
          ? ` | raw partial: ${{p.raw_checks_passed}}/${{p.checks_total}} (${{p.unclean_count}} non-clean stop)`
          : '';
        const tip = `Tracks: ${{(p.tracks || []).join(', ')}} | clean checks: ${{p.clean_checks_passed}}/${{p.checks_total}}${{partialNote}}`;
        return `<td title="${{esc(tip)}}"><span class="cell-pill" style="${{heatStyle(p.score_pct)}}">${{p.score_pct.toFixed(1)}}%${{star}}</span></td>`;
      }}
      const tname = k.slice(4);
      const g = (rv.tracks || {{}})[tname];
      if (!g || !g.checks_total) return `<td><span class="cell-pill" style="${{heatStyle(null)}}">n/a</span></td>`;
      const cleanCp = typeof g.clean_checks_passed === 'number' ? g.clean_checks_passed : g.checks_passed;
      const pct = (100 * cleanCp) / g.checks_total;
      const unclean = Number(g.unclean_count || 0);
      const star = unclean > 0 ? '*' : '';
      const rawNote = unclean > 0 ? ` (${{g.checks_passed}}/${{g.checks_total}} partial)` : ` (${{cleanCp}}/${{g.checks_total}})`;
      const tip = `Clean checks: ${{cleanCp}}/${{g.checks_total}} | Raw partial checks: ${{g.checks_passed}}/${{g.checks_total}} | Clean stops: ${{g.clean_completions}}/${{g.total_scored}}`;
      return `<td title="${{esc(tip)}}"><span class="cell-pill" style="${{heatStyle(pct)}}">${{pct.toFixed(0)}}%${{rawNote}}${{star}}</span></td>`;
    }}).join('');
    const ps = r.perf_summary || {{}};
    const tps = typeof ps.c1_decode_tok_s === 'number'
      ? `${{ps.c1_decode_tok_s.toFixed(1)}} tok/s (c=1)`
      : (typeof r.overall.median_decode_tok_s === 'number' ? `${{r.overall.median_decode_tok_s.toFixed(1)}} tok/s (eval)` : 'n/a');
    return `<tr>
      <td>
        <div class="model-name"><span class="swatch" style="background:${{COLORS[idx % COLORS.length]}};margin-right:7px;"></span>${{esc(r.label)}}</div>
        <div class="model-sub">${{esc(r.hardware_profile)}} | ${{esc(r.engine)}} / ${{esc(r.quant)}} | ${{tps}}</div>
      </td>
      ${{cells}}
    </tr>`;
  }}).join('');

  const mismatchBanner = sm.mismatched && runs.length >= 2
    ? `<div class="banner">Case sets differ across runs (${{sm.shared_cases}} shared cases out of ${{sm.union_cases}} unique). ${{scoreScope === 'shared' ? 'Showing strict shared-case intersection only.' : 'Switch to Shared Cases Only for strict apples-to-apples scoring.'}}</div>`
    : '';

  return `
    <div class="stage-head">
      <h1 class="stage-title">Multi-Model Scoreboard (Clean Checks)</h1>
      <div class="stage-meta">${{runs.length}} runs | non-clean stops (e.g. step budget exceeded) score 0% clean (*)</div>
    </div>
    ${{mismatchBanner}}
    <div class="controls-row interactive-only">
      <button class="btn ${{heatmapMode === 'pillars' ? 'active' : ''}}" id="btnModePillars">4 Capability Pillars</button>
      <button class="btn ${{heatmapMode === 'tracks' ? 'active' : ''}}" id="btnModeTracks">All Individual Tracks</button>
      ${{canShared ? `<button class="btn ${{scoreScope === 'all' ? 'active' : ''}}" id="btnScopeAll">All Cases</button>
      <button class="btn ${{scoreScope === 'shared' ? 'active' : ''}}" id="btnScopeShared">Shared Cases Only (${{sm.shared_cases}})</button>` : ''}}
    </div>
    <div class="table-wrap">
      <table>
        <thead><tr><th>Model &amp; Stack</th>${{headHtml}}</tr></thead>
        <tbody>${{rowsHtml}}</tbody>
      </table>
    </div>
  `;
}}

function renderPareto() {{
  const allRuns = DATA.runs || [];
  const hws = uniqueHardware();
  if (hwFilter !== 'all' && !hws.includes(hwFilter)) hwFilter = 'all';
  const runs = hwFilter === 'all' ? allRuns : allRuns.filter(r => r.hardware_profile === hwFilter);
  const sm = DATA.shared_meta || {{ shared_cases: 0, mismatched: false }};
  const canShared = allRuns.length >= 2 && Number(sm.shared_cases || 0) > 0;
  if (!canShared) scoreScope = 'all';

  const xMeta = {{
    c1: {{ axis: 'Isolated Single-Stream Decode (perf c=1, tok/s)', unit: 'tok/s (c=1)' }},
    depth: {{ axis: 'Isolated Depth Decode 8k-64k (perf c=1, tok/s)', unit: 'tok/s (depth)' }},
    c4: {{ axis: 'Concurrent Aggregate Throughput (perf c=4, tok/s)', unit: 'tok/s (c=4 agg)' }},
    eval: {{ axis: 'Parallel Eval-Load Median Decode (--workers, tok/s)', unit: 'tok/s (eval)' }},
    ttft: {{ axis: 'Median TTFT (s, lower is faster)', unit: 's TTFT' }},
  }}[paretoX] || {{ axis: 'Decode Throughput (tok/s)', unit: 'tok/s' }};

  const getX = r => {{
    const ps = r.perf_summary || {{}};
    if (paretoX === 'c1') return typeof ps.c1_decode_tok_s === 'number' ? ps.c1_decode_tok_s : r.overall.median_decode_tok_s;
    if (paretoX === 'depth') return ps.depth_decode_tok_s;
    if (paretoX === 'c4') return ps.c4_aggregate_tok_s;
    if (paretoX === 'eval') return r.overall.median_decode_tok_s;
    return typeof ps.c1_ttft_s === 'number' ? ps.c1_ttft_s : r.overall.median_ttft_s;
  }};

  const W = 900, H = 350, padL = 64, padR = 36, padT = 24, padB = 46;
  const pts = runs
    .map(r => [r, getX(r)])
    .filter(([, xv]) => typeof xv === 'number' && xv > 0)
    .map(([r, xv], i) => {{
      const rv = runView(r);
      const rawPct = rv.overall.checks_total ? (100 * rv.overall.checks_passed) / rv.overall.checks_total : 0;
      let yVal = rawPct;
      if (paretoY === 'four_pillar' && typeof rv.composites.four_pillar_pct === 'number') yVal = rv.composites.four_pillar_pct;
      else if (paretoY === 'text_code' && typeof rv.composites.text_code_pct === 'number') yVal = rv.composites.text_code_pct;
      const reason = Number(r.overall.reasoning_token_ratio || 0) * 100;
      return {{
        idx: allRuns.indexOf(r), num: i + 1, label: r.label, hw: r.hardware_profile, yVal, xVal: Number(xv), reason,
        color: COLORS[allRuns.indexOf(r) % COLORS.length],
      }};
    }});
  const minX = paretoX === 'ttft' ? Math.max(0, Math.min(...pts.map(p => p.xVal), 0) - 0.05) : 0;
  const maxX = Math.max(1, ...pts.map(p => p.xVal)) * 1.15;
  const minDataY = pts.length ? Math.min(...pts.map(p => p.yVal)) : 50;
  const minY = Math.max(0, Math.floor(minDataY / 5) * 5 - 5);
  const maxY = 100;

  const sx = v => padL + ((v - minX) / Math.max(0.01, maxX - minX)) * (W - padL - padR);
  const sy = v => H - padB - ((v - minY) / Math.max(1, maxY - minY)) * (H - padT - padB);

  const gridY = [minY, Math.round((minY + maxY) / 2), maxY].map(v => `
    <line x1="${{padL}}" y1="${{sy(v)}}" x2="${{W - padR}}" y2="${{sy(v)}}" stroke="#252c3c" stroke-dasharray="3,3" />
    <text x="${{padL - 10}}" y="${{sy(v) + 4}}" text-anchor="end" fill="#8b95a9" font-size="11" font-family="monospace">${{v}}%</text>
  `).join('');

  const xTicks = [0, 0.25, 0.5, 0.75, 1].map(f => {{
    const v = minX + (maxX - minX) * f;
    const lbl = paretoX === 'ttft' ? `${{v.toFixed(2)}}s` : `${{Math.round(v)}}`;
    return `<line x1="${{sx(v)}}" y1="${{padT}}" x2="${{sx(v)}}" y2="${{H - padB}}" stroke="#1b2130" />
      <text x="${{sx(v)}}" y="${{H - padB + 18}}" text-anchor="middle" fill="#8b95a9" font-size="11" font-family="monospace">${{lbl}}</text>`;
  }}).join('');

  const placed = pts.map(p => {{
    const rad = 8 + (p.reason / 100) * 14;
    return {{ ...p, rad, cx: sx(p.xVal), cy: sy(p.yVal) }};
  }});

  const nodes = placed.map(p => `<g class="pt-node" data-idx="${{p.idx}}" style="cursor:pointer;">
      <circle cx="${{p.cx}}" cy="${{p.cy}}" r="${{p.rad}}" fill="${{p.color}}" fill-opacity="0.30" stroke="${{p.color}}" stroke-width="2.2" />
      <text x="${{p.cx}}" y="${{p.cy + 4}}" text-anchor="middle" fill="#eef2f8" font-size="11.5" font-weight="700" font-family="monospace">${{p.num}}</text>
      <title>#${{p.num}} ${{esc(p.label)}} (${{p.yVal.toFixed(1)}}%)</title>
    </g>`).join('');

  const legendItems = placed.map(p => {{
    const xLbl = paretoX === 'ttft' ? `${{p.xVal.toFixed(2)}}s` : `${{p.xVal.toFixed(1)}} ${{xMeta.unit}}`;
    return `<div style="display:flex;align-items:baseline;justify-content:space-between;gap:10px;padding:6px 10px;background:#12161f;border:1px solid #252c3c;border-radius:6px;font-size:12px;">
      <span style="word-break:break-word;"><span class="swatch" style="background:${{p.color}};margin-right:7px;"></span><strong>#${{p.num}}</strong> ${{esc(p.label)}} <span class="panel-sub">(${{esc(p.hw)}})</span></span>
      <span style="font-family:var(--mono);color:var(--muted);white-space:nowrap;">${{p.yVal.toFixed(1)}}% | ${{xLbl}}</span>
    </div>`;
  }}).join('');

  const hwOpts = ['all', ...hws].map(h => `<option value="${{esc(h)}}" ${{hwFilter === h ? 'selected' : ''}}>${{h === 'all' ? 'All Hardware (Full-Stack)' : h}}</option>`).join('');
  const mixedHw = hwFilter === 'all' && hws.length > 1;
  const yLabel = paretoY === 'four_pillar' ? '4-Pillar Avg (clean %)' : (paretoY === 'text_code' ? 'Text/Code 3-Pillar (clean %)' : 'Raw Checks (%)');
  const hwBanner = mixedHw
    ? `<div class="banner">Full-stack view across ${{hws.length}} different hardware profiles. Throughput on the X-axis reflects model + engine + hardware combined; filter to one rig to isolate model speed.</div>`
    : '';

  return `
    <div class="stage-head">
      <h1 class="stage-title">Quality vs Speed Frontier${{mixedHw ? ' (Full-Stack)' : ''}}</h1>
      <div class="stage-meta">${{yLabel}} | ${{scoreScope === 'shared' ? `Shared cases (${{sm.shared_cases}})` : 'All cases'}}</div>
    </div>
    ${{hwBanner}}
    <div class="controls-row interactive-only">
      <select class="ctrl-select" id="paretoHwSel">${{hwOpts}}</select>
      <button class="btn ${{paretoY === 'four_pillar' ? 'active' : ''}}" id="btnY4P">Y: 4-Pillar</button>
      <button class="btn ${{paretoY === 'text_code' ? 'active' : ''}}" id="btnY3P">Y: Text/Code</button>
      <button class="btn ${{paretoY === 'raw' ? 'active' : ''}}" id="btnYRaw">Y: Raw Checks</button>
      <button class="btn ${{paretoX === 'c1' ? 'active' : ''}}" id="btnXC1">X: c=1 tok/s</button>
      <button class="btn ${{paretoX === 'depth' ? 'active' : ''}}" id="btnXDepth">X: Depth tok/s</button>
      <button class="btn ${{paretoX === 'c4' ? 'active' : ''}}" id="btnXC4">X: c=4 Agg</button>
      <button class="btn ${{paretoX === 'eval' ? 'active' : ''}}" id="btnXEval">X: Eval Load</button>
      <button class="btn ${{paretoX === 'ttft' ? 'active' : ''}}" id="btnXTtft">X: TTFT</button>
      ${{canShared ? `<button class="btn ${{scoreScope === 'shared' ? 'active' : ''}}" id="btnParetoShared">${{scoreScope === 'shared' ? 'Shared Only: ON' : 'Shared Only: OFF'}}</button>` : ''}}
    </div>
    <div class="panel">
      <div class="panel-sub" style="margin-bottom:8px;">Y-axis: ${{yLabel}}. Bubble radius: reasoning token share (%).</div>
      <svg viewBox="0 0 ${{W}} ${{H}}" style="width:100%;height:auto;display:block;">
        ${{gridY}}${{xTicks}}
        <text x="${{(padL + W - padR) / 2}}" y="${{H - 10}}" text-anchor="middle" fill="#8b95a9" font-size="12" font-family="monospace">${{xMeta.axis}}</text>
        ${{nodes}}
      </svg>
      <div class="grid-2" style="margin-top:12px;gap:8px;">${{legendItems}}</div>
    </div>
    <div class="inspector interactive-only" id="paretoDetail">Click any model bubble above to inspect 4-pillar clean scores, text/code score, isolated c=1 tok/s, depth tok/s, c=4 aggregate, and reasoning share.</div>
  `;
}}

function renderMemory(forcedY) {{
  const allRuns = DATA.runs || [];
  const hws = uniqueHardware();
  if (hwFilter !== 'all' && !hws.includes(hwFilter)) hwFilter = 'all';
  const runs = hwFilter === 'all' ? allRuns : allRuns.filter(r => r.hardware_profile === hwFilter);
  const sm = DATA.shared_meta || {{ shared_cases: 0, mismatched: false }};
  const canShared = allRuns.length >= 2 && Number(sm.shared_cases || 0) > 0;
  if (!canShared) scoreScope = 'all';

  const yMode = forcedY || memoryY;
  const isSpeed = yMode === 'c1_speed';

  const pts = runs
    .map(r => {{
      const wgb = typeof r.weights_gb === 'number' && r.weights_gb > 0 ? r.weights_gb : null;
      const pgb = typeof r.peak_memory_gb === 'number' && r.peak_memory_gb > 0 ? r.peak_memory_gb : null;
      const xBase = wgb ?? pgb;
      if (xBase === null) return null;
      const xPeak = pgb !== null && pgb > xBase ? pgb : null;
      const rv = runView(r);
      const ps = r.perf_summary || {{}};
      let yVal = null;
      if (isSpeed) {{
        yVal = typeof ps.c1_decode_tok_s === 'number' ? ps.c1_decode_tok_s : r.overall.median_decode_tok_s;
      }} else if (yMode === 'four_pillar' && typeof rv.composites.four_pillar_pct === 'number') {{
        yVal = rv.composites.four_pillar_pct;
      }} else if (yMode === 'text_code' && typeof rv.composites.text_code_pct === 'number') {{
        yVal = rv.composites.text_code_pct;
      }} else {{
        yVal = rv.overall.checks_total ? (100 * rv.overall.checks_passed) / rv.overall.checks_total : 0;
      }}
      if (typeof yVal !== 'number' || yVal <= 0) return null;
      return {{
        idx: allRuns.indexOf(r),
        label: r.label,
        hw: r.hardware_profile,
        engine: r.engine,
        quant: r.quant,
        kvQuant: r.kv_quant || 'unspecified',
        wgb,
        pgb,
        xBase,
        xPeak,
        yVal,
        color: COLORS[allRuns.indexOf(r) % COLORS.length],
      }};
    }})
    .filter(Boolean)
    .map((p, i) => ({{ ...p, num: i + 1 }}));

  if (!pts.length) {{
    return `<div class="stage-head"><h1 class="stage-title">Memory Footprint vs ${{isSpeed ? 'Speed' : 'Intelligence'}}</h1></div>
      <div class="empty-state">No memory footprint metadata (weights_gb / peak_memory_gb) recorded on these runs yet. Pass --weights-gb and --peak-memory-gb to stackbench run.</div>`;
  }}

  const W = 900, H = 350, padL = 68, padR = 36, padT = 30, padB = 46;
  const maxDataX = Math.max(...pts.map(p => p.xPeak ?? p.xBase));
  const tiers = [32, 64, 128, 256, 512].filter(t => t <= maxDataX * 1.35);
  const maxX = Math.max(maxDataX * 1.12, tiers.length ? tiers[tiers.length - 1] * 1.05 : 64);
  const minX = 0;

  let minY = 0, maxY = 100;
  if (isSpeed) {{
    maxY = Math.max(20, Math.ceil((Math.max(...pts.map(p => p.yVal)) * 1.15) / 20) * 20);
    minY = 0;
  }} else {{
    const minDataY = Math.min(...pts.map(p => p.yVal));
    minY = Math.max(0, Math.floor(minDataY / 5) * 5 - 5);
    maxY = 100;
  }}

  const sx = v => padL + ((v - minX) / Math.max(1, maxX - minX)) * (W - padL - padR);
  const sy = v => H - padB - ((v - minY) / Math.max(1, maxY - minY)) * (H - padT - padB);

  const yTickVals = [minY, Math.round((minY + maxY) / 2), maxY];
  const gridY = yTickVals.map(v => `
    <line x1="${{padL}}" y1="${{sy(v)}}" x2="${{W - padR}}" y2="${{sy(v)}}" stroke="#252c3c" stroke-dasharray="3,3" />
    <text x="${{padL - 10}}" y="${{sy(v) + 4}}" text-anchor="end" fill="#8b95a9" font-size="11" font-family="monospace">${{isSpeed ? `${{v}}` : `${{v}}%`}}</text>
  `).join('');

  const tierLines = tiers.map(t => `
    <line x1="${{sx(t)}}" y1="${{padT}}" x2="${{sx(t)}}" y2="${{H - padB}}" stroke="#2d374e" stroke-dasharray="4,4" />
    <text x="${{sx(t)}}" y="${{padT - 8}}" text-anchor="middle" fill="#64748b" font-size="10.5" font-family="monospace">${{t}} GB</text>
  `).join('');

  const xStep = maxX <= 96 ? 16 : (maxX <= 192 ? 32 : (maxX <= 320 ? 64 : 128));
  const xTickVals = [];
  for (let v = 0; v <= maxX; v += xStep) xTickVals.push(v);
  const xAxisTicks = xTickVals.map(v => `<text x="${{sx(v)}}" y="${{H - padB + 18}}" text-anchor="middle" fill="#8b95a9" font-size="11" font-family="monospace">${{v}} GB</text>`).join('');

  const nodes = pts.map(p => {{
    const cx = sx(p.xBase);
    const cy = sy(p.yVal);
    const px = p.xPeak !== null ? sx(p.xPeak) : cx;
    const rangeSvg = p.xPeak !== null ? `
      <line x1="${{cx}}" y1="${{cy}}" x2="${{px}}" y2="${{cy}}" stroke="${{p.color}}" stroke-width="3.5" stroke-opacity="0.6" stroke-linecap="round" />
      <circle cx="${{px}}" cy="${{cy}}" r="6.5" fill="#0d1118" stroke="${{p.color}}" stroke-width="2.4" />
    ` : '';
    const kvNote = p.xPeak !== null ? ` -> ${{p.xPeak.toFixed(1)}} GB peak (+${{(p.xPeak - p.xBase).toFixed(1)}} GB KV/runtime)` : '';
    return `<g class="mem-node" data-idx="${{p.idx}}" style="cursor:pointer;">
      ${{rangeSvg}}
      <circle cx="${{cx}}" cy="${{cy}}" r="12" fill="#0d1118" />
      <circle cx="${{cx}}" cy="${{cy}}" r="12" fill="${{p.color}}" fill-opacity="0.30" stroke="${{p.color}}" stroke-width="2.2" />
      <text x="${{cx}}" y="${{cy + 4}}" text-anchor="middle" fill="#eef2f8" font-size="11.5" font-weight="700" font-family="monospace">${{p.num}}</text>
      <title>#${{p.num}} ${{esc(p.label)}}: ${{p.xBase.toFixed(1)}} GB loaded${{kvNote}}</title>
    </g>`;
  }}).join('');

  const legendItems = pts.map(p => {{
    const yStr = isSpeed ? `${{p.yVal.toFixed(1)}} tok/s` : `${{p.yVal.toFixed(1)}}%`;
    const memStr = p.xPeak !== null
      ? `${{p.xBase.toFixed(1)}} → ${{p.xPeak.toFixed(1)}} GB (+${{(p.xPeak - p.xBase).toFixed(1)}})`
      : `${{p.xBase.toFixed(1)}} GB`;
    return `<div style="display:flex;align-items:baseline;justify-content:space-between;gap:10px;padding:6px 10px;background:#12161f;border:1px solid #252c3c;border-radius:6px;font-size:12px;">
      <span style="word-break:break-word;"><span class="swatch" style="background:${{p.color}};margin-right:7px;"></span><strong>#${{p.num}}</strong> ${{esc(p.label)}} <span class="panel-sub">(${{esc(p.hw)}})</span></span>
      <span style="font-family:var(--mono);color:var(--muted);white-space:nowrap;">${{yStr}} | ${{memStr}}</span>
    </div>`;
  }}).join('');

  const hwOpts = ['all', ...hws].map(h => `<option value="${{esc(h)}}" ${{hwFilter === h ? 'selected' : ''}}>${{h === 'all' ? 'All Hardware' : h}}</option>`).join('');
  const yLabel = isSpeed
    ? 'Isolated Decode Speed (perf c=1, tok/s)'
    : (yMode === 'four_pillar' ? '4-Pillar Avg (clean %)' : (yMode === 'text_code' ? 'Text/Code 3-Pillar (clean %)' : 'Raw Checks (%)'));
  const title = isSpeed ? 'Memory Footprint vs Decode Speed' : 'Memory Footprint vs Intelligence';

  return `
    <div class="stage-head">
      <h1 class="stage-title">${{title}}</h1>
      <div class="stage-meta">● Loaded weights (GB)  ──○ Peak active memory (weights + KV/runtime)</div>
    </div>
    <div class="controls-row interactive-only">
      <select class="ctrl-select" id="memHwSel">${{hwOpts}}</select>
      <button class="btn ${{yMode === 'four_pillar' ? 'active' : ''}}" id="btnMem4P">Y: 4-Pillar %</button>
      <button class="btn ${{yMode === 'text_code' ? 'active' : ''}}" id="btnMem3P">Y: Text/Code %</button>
      <button class="btn ${{yMode === 'c1_speed' ? 'active' : ''}}" id="btnMemSpd">Y: Decode Speed (c=1)</button>
      ${{canShared && !isSpeed ? `<button class="btn ${{scoreScope === 'shared' ? 'active' : ''}}" id="btnMemShared">${{scoreScope === 'shared' ? 'Shared Only: ON' : 'Shared Only: OFF'}}</button>` : ''}}
    </div>
    <div class="panel">
      <div class="panel-sub" style="margin-bottom:8px;">Y-axis: ${{yLabel}}. Dashed lines mark common local RAM/VRAM tiers (32, 64, 128, 256, 512 GB).</div>
      <svg viewBox="0 0 ${{W}} ${{H}}" style="width:100%;height:auto;display:block;">
        ${{gridY}}${{tierLines}}${{xAxisTicks}}
        <text x="${{(padL + W - padR) / 2}}" y="${{H - 10}}" text-anchor="middle" fill="#8b95a9" font-size="12" font-family="monospace">Memory Footprint (GB) — Loaded Weights ● to Peak Active ○</text>
        ${{nodes}}
      </svg>
      <div class="grid-2" style="margin-top:12px;gap:8px;">${{legendItems}}</div>
    </div>
    <div class="inspector interactive-only" id="memDetail">Click any model marker above to inspect loaded weights, peak active memory, KV/runtime overhead, and scores.</div>
  `;
}}

function renderContention() {{
  const allRuns = DATA.runs || [];
  const hws = uniqueHardware();
  if (hwFilter !== 'all' && !hws.includes(hwFilter)) hwFilter = 'all';
  const runs = hwFilter === 'all' ? allRuns : allRuns.filter(r => r.hardware_profile === hwFilter);
  const grouped = hwFilter === 'all' && hws.length > 1;

  const mkBars = (title, sub, subset, getter, fmt) => {{
    const valid = subset.map(r => [r, getter(r), allRuns.indexOf(r)]).filter(([, v]) => typeof v === 'number');
    if (!valid.length) return '';
    const maxV = Math.max(0.01, ...valid.map(([, v]) => v));

    const renderGroup = items => items.map(([r, v, idx]) => {{
      const w = Math.max(3, (v / maxV) * 100);
      return `<div class="bar-item">
        <div class="bar-head">
          <div class="bar-lbl">${{esc(r.label)}} <span class="panel-sub">(${{esc(r.engine)}} / ${{esc(r.quant)}})</span></div>
          <div class="bar-val">${{fmt(v)}}</div>
        </div>
        <div class="bar-outer"><div class="bar-inner" style="width:${{w}}%;background:${{COLORS[idx % COLORS.length]}};"></div></div>
      </div>`;
    }}).join('');

    let body = '';
    if (grouped) {{
      const byHw = {{}};
      valid.forEach(item => {{
        const hw = item[0].hardware_profile || 'unspecified';
        (byHw[hw] = byHw[hw] || []).push(item);
      }});
      body = Object.entries(byHw).map(([hw, items]) =>
        `<div class="hw-group-hdr">${{esc(hw)}}</div>${{renderGroup(items)}}`
      ).join('');
    }} else {{
      body = renderGroup(valid);
    }}
    return `<div class="panel"><div class="panel-title"><span>${{esc(title)}}</span><span class="panel-sub">${{esc(sub)}}</span></div>${{body}}</div>`;
  }};

  const pickOverlap = r => ((r.perf && r.perf.overlap) || []).slice(-1)[0] || {{}};
  const pickSess = r => ((r.perf && r.perf.sessions) || [])[0] || {{}};
  const pickPrefill = r => ((r.perf && r.perf.prefill) || []).slice(-1)[0] || {{}};
  const pickDecode = r => ((r.perf && r.perf.decode) || []).find(d => d.prompt_kind === 'code' && d.concurrency === 4)
    || ((r.perf && r.perf.decode) || []).slice(-1)[0] || {{}};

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

  const hwOpts = ['all', ...hws].map(h => `<option value="${{esc(h)}}" ${{hwFilter === h ? 'selected' : ''}}>${{h === 'all' ? 'All Hardware (Grouped by Rig)' : h}}</option>`).join('');
  const hwBanner = grouped
    ? `<div class="banner">Grouped by hardware profile (${{hws.join(' vs ')}}). Compare speed and contention directly within the same rig; cross-rig bars reflect full stack (hardware + engine + model).</div>`
    : '';

  return `
    <div class="stage-head">
      <h1 class="stage-title">Performance &amp; Multi-Bot Contention</h1>
      <div class="stage-meta">${{hwFilter === 'all' ? `${{runs.length}} runs across ${{hws.length}} hardware profile(s)` : hwFilter}}</div>
    </div>
    ${{hwBanner}}
    <div class="controls-row interactive-only">
      <select class="ctrl-select" id="perfHwSel">${{hwOpts}}</select>
    </div>
    ${{panels.length ? `<div class="grid-2">${{panels.join('')}}</div>` : '<div class="empty-state">No perf track records found in the supplied runs.</div>'}}
  `;
}}

function filteredSwimCases() {{
  const all = DATA.swimlane_cases || [];
  if (swimTrackFilter === 'all') return all;
  return all.filter(c => c.track === swimTrackFilter);
}}

function renderSwimlane() {{
  const allCases = DATA.swimlane_cases || [];
  if (!allCases.length) {{
    return `<div class="stage-head"><h1 class="stage-title">Universal Test Swimlane</h1></div><div class="empty-state">No non-perf case transcripts available.</div>`;
  }}
  const tracks = [...new Set(allCases.map(c => c.track))];
  const visible = filteredSwimCases();
  if (swimCaseIdx >= visible.length) swimCaseIdx = 0;
  const cur = visible[swimCaseIdx];
  const maxTime = Math.max(1, ...cur.runs.map(r => Number(r.total_s || 1)));

  const trackOpts = ['all', ...tracks].map(t => `<option value="${{t}}" ${{swimTrackFilter === t ? 'selected' : ''}}>${{t === 'all' ? 'All tracks' : t}}</option>`).join('');
  const caseOpts = visible.map((c, idx) => {{
    const scores = c.runs.map(r => `${{r.checks_passed}}/${{r.checks_total}}`).join(' vs ');
    return `<option value="${{idx}}" ${{idx === swimCaseIdx ? 'selected' : ''}}>[${{c.track}}] ${{c.case_id}} (${{scores}})</option>`;
  }}).join('');

  const rows = cur.runs.map((r, rIdx) => {{
    const segs = r.steps.map((st, sIdx) => {{
      const pct = (Number(st.dur_s || 0.2) / maxTime) * 100;
      const faded = swimClock > 0 && (Number(st.elapsed_s || 0) - Number(st.dur_s || 0)) > swimClock ? 'opacity:0.22;' : '';
      return `<div class="seg-block seg-${{st.kind}}" style="width:${{pct}}%;${{faded}}" data-r="${{rIdx}}" data-s="${{sIdx}}" title="Step ${{st.step}}: ${{esc(st.phase)}} (${{st.dur_s}}s)"></div>`;
    }}).join('');
    const phLeft = Math.min(100, (swimClock / maxTime) * 100);
    const ph = swimClock > 0 ? `<div class="playhead" style="left:${{phLeft}}%"></div>` : '';
    const stopTag = r.stop_reason && r.stop_reason !== 'completed' ? ` | ${{r.stop_reason}}` : '';
    return `<div class="swim-row">
      <div class="swim-head">
        <div class="bar-lbl"><strong>${{esc(r.label)}}</strong> <span class="stage-meta">(${{esc(r.hardware)}})</span></div>
        <div class="stage-meta">${{r.status.toUpperCase()}} | ${{r.checks_passed}}/${{r.checks_total}} checks | ${{r.steps.length}} segs | ${{r.total_s}}s${{esc(stopTag)}}</div>
      </div>
      <div class="swim-bar">${{segs}}${{ph}}</div>
    </div>`;
  }}).join('');

  return `
    <div class="stage-head">
      <h1 class="stage-title">Test Swimlane: ${{esc(cur.track)}} / ${{esc(cur.case_id)}}</h1>
      <div class="interactive-only" style="display:flex;gap:8px;align-items:center;flex-wrap:wrap;">
        <button class="btn" id="btnSwimPlay">${{swimTimer ? 'Pause Race' : 'Play Clock Sync'}}</button>
        <button class="btn" id="btnSwimReset">Reset</button>
        <span class="stage-meta">${{swimClock.toFixed(0)}}s / ${{Math.round(maxTime)}}s</span>
      </div>
    </div>
    <div class="controls-row interactive-only">
      <select class="ctrl-select" id="swimTrackSel">${{trackOpts}}</select>
      <select class="ctrl-select" id="swimCaseSel" style="flex:1;min-width:240px;">${{caseOpts}}</select>
    </div>
    <div class="legend">
      <span class="dot-lbl"><span class="swatch seg-prefill"></span>Prefill / TTFT</span>
      <span class="dot-lbl"><span class="swatch seg-read"></span>Read / Query / Nav</span>
      <span class="dot-lbl"><span class="swatch seg-edit"></span>Edit / Write / Click</span>
      <span class="dot-lbl"><span class="swatch seg-test"></span>Tests / Export / Pass</span>
      <span class="dot-lbl"><span class="swatch seg-error"></span>Error / Misclick / Fail</span>
      <span class="dot-lbl"><span class="swatch seg-summary"></span>Reasoning / Summary</span>
    </div>
    <div class="panel">${{rows}}</div>
    <div class="inspector interactive-only" id="swimDetail">Click any timeline segment above to inspect the tool call, phase, duration, reasoning tokens, and visible tokens.</div>
  `;
}}

function renderRuler() {{
  const ru = DATA.ruler || {{ curves: [], maps: [] }};
  if (!ru.curves.length && !ru.maps.length) {{
    return `<div class="stage-head"><h1 class="stage-title">RULER Effective-Context Curve &amp; Depth Map</h1></div><div class="empty-state">No RULER track records found in these runs yet. Run: stackbench run --track ruler --ruler-depths 32768,131072,262144,524288,900000 --model &lt;model&gt;</div>`;
  }}
  const allDepths = [...new Set(ru.curves.flatMap(c => c.points.map(p => p.depth)))].sort((a, b) => a - b);
  const W = 760, H = 260, padL = 50, padR = 26, padT = 20, padB = 40;
  const sx = d => {{
    const idx = allDepths.indexOf(d);
    if (allDepths.length <= 1) return (padL + W - padR) / 2;
    return padL + (idx / (allDepths.length - 1)) * (W - padL - padR);
  }};
  const sy = v => H - padB - (v / 100) * (H - padT - padB);

  const lines = ru.curves.map((c, ci) => {{
    const col = COLORS[ci % COLORS.length];
    const d = c.points.map((p, i) => `${{i === 0 ? 'M' : 'L'}}${{sx(p.depth)}},${{sy(p.score_pct)}}`).join(' ');
    const dots = c.points.map(p => `<circle cx="${{sx(p.depth)}}" cy="${{sy(p.score_pct)}}" r="4" fill="${{col}}"><title>${{esc(c.label)}} @ ${{Math.round(p.depth/1024)}}k: ${{p.score_pct}}%</title></circle>`).join('');
    return `<path d="${{d}}" fill="none" stroke="${{col}}" stroke-width="2.5" />${{dots}}`;
  }}).join('');

  const xLabels = allDepths.map(d => `<text x="${{sx(d)}}" y="${{H - 12}}" text-anchor="middle" fill="#8b95a9" font-size="11" font-family="monospace">${{Math.round(d >= 1024 && d % 1024 === 0 ? d / 1024 : d / 1000)}}k</text>`).join('');
  const yLabels = [0, 50, 100].map(v => `
    <line x1="${{padL}}" y1="${{sy(v)}}" x2="${{W - padR}}" y2="${{sy(v)}}" stroke="#252c3c" stroke-dasharray="3,3" />
    <text x="${{padL - 8}}" y="${{sy(v) + 4}}" text-anchor="end" fill="#8b95a9" font-size="11" font-family="monospace">${{v}}%</text>
  `).join('');

  const legend = ru.curves.map((c, i) => `<span class="dot-lbl"><span class="swatch" style="background:${{COLORS[i % COLORS.length]}}"></span>${{esc(c.label)}}</span>`).join('');

  const mapsHtml = ru.maps.slice(0, 8).map(m => {{
    const bars = m.models.map(md => {{
      const col = md.passed ? 'var(--green)' : 'var(--red)';
      const pins = m.positions.map(p => `<div class="depth-pin" style="left:${{p * 100}}%;background:${{col}};" title="${{esc(md.label)}} @ ${{(p * 100).toFixed(1)}}%: ${{md.checks}}"></div>`).join('');
      return `<div>
        <div class="bar-head"><span class="bar-lbl">${{esc(md.label)}}</span><span class="bar-val">${{md.checks}} (${{md.score_pct}}%)</span></div>
        <div class="depth-bar-wrap">${{pins}}</div>
      </div>`;
    }}).join('');
    return `<div style="margin-bottom:14px;"><div style="font-weight:600;font-size:12.5px;margin-bottom:4px;">${{esc(m.case_id)}}</div>${{bars}}</div>`;
  }}).join('');

  return `
    <div class="stage-head">
      <h1 class="stage-title">RULER Effective-Context Curve &amp; Depth Map</h1>
      <div class="stage-meta">NVIDIA RULER (Apache-2.0)</div>
    </div>
    <div class="legend">${{legend}}</div>
    <div class="grid-2">
      <div class="panel">
        <div class="panel-title"><span>Mean Score vs Context Depth</span><span class="panel-sub">0% to 100%</span></div>
        <svg viewBox="0 0 ${{W}} ${{H}}" style="width:100%;height:auto;display:block;">${{yLabels}}${{xLabels}}${{lines}}</svg>
      </div>
      <div class="panel">
        <div class="panel-title"><span>Needle &amp; Chain Position Radar</span><span class="panel-sub">0% to 100% context depth</span></div>
        ${{mapsHtml}}
      </div>
    </div>
  `;
}}

function renderLegal() {{
  const contracts = (DATA.legal && DATA.legal.contracts) || [];
  if (!contracts.length) {{
    return `<div class="stage-head"><h1 class="stage-title">CUAD v1 Full-Contract 41-Clause Audit Grid</h1></div><div class="empty-state">No legal (CUAD) track records found in these runs yet. Run: stackbench legal setup-cuad &amp;&amp; stackbench run --track legal --model &lt;model&gt;</div>`;
  }}
  if (legalContractIdx >= contracts.length) legalContractIdx = 0;
  const c = contracts[legalContractIdx];
  if (legalModelIdx >= c.models.length) legalModelIdx = 0;
  const m = c.models[legalModelIdx];

  const failReasonMap = {{}};
  (m.failure_reasons || []).forEach(r => {{
    const idx = r.indexOf(':');
    if (idx > 0) failReasonMap[r.slice(idx + 1)] = r.slice(0, idx);
  }});
  const entries = Object.entries(m.checks || {{}});
  if (!legalSelectedCat && entries.length) legalSelectedCat = entries[0][0];

  const tiles = entries.map(([cat, ok]) => {{
    const reason = failReasonMap[cat] || (ok ? 'pass' : 'fail');
    const tagCls = ok ? 'tag-pass' : (reason === 'false_positive' ? 'tag-fp' : 'tag-fail');
    return `<div class="cuad-tile ${{cat === legalSelectedCat ? 'selected' : ''}}" data-cat="${{esc(cat)}}">
      <span style="word-break:break-word;">${{esc(cat)}}</span>
      <span class="tag ${{tagCls}}">${{esc(reason)}}</span>
    </div>`;
  }}).join('');

  const cOpts = contracts.map((item, i) => `<option value="${{i}}" ${{i === legalContractIdx ? 'selected' : ''}}>${{esc(item.case_id)}} (${{item.estimated_tokens.toLocaleString()}} tok)</option>`).join('');
  const mOpts = c.models.map((item, i) => `<option value="${{i}}" ${{i === legalModelIdx ? 'selected' : ''}}>${{esc(item.label)}} (${{item.score_pct}}%)</option>`).join('');

  const selOk = m.checks[legalSelectedCat];
  const selReason = failReasonMap[legalSelectedCat] || (selOk ? 'passed' : 'failed');
  const detailTxt = `Contract: ${{c.contract_title}} (~${{c.estimated_tokens.toLocaleString()}} tokens)
Model: ${{m.label}} | Score: ${{m.score_pct}}% | Presence F1: ${{m.presence_f1}} | Grounded Recall: ${{m.grounded_recall}} | Abstention: ${{m.abstention_accuracy}} | Hallucinated Quotes: ${{m.hallucinated_quotes}}
Selected Category: ${{legalSelectedCat}} -> ${{selReason}}`;

  return `
    <div class="stage-head">
      <h1 class="stage-title">CUAD v1 Full-Contract 41-Clause Audit Grid</h1>
      <div class="stage-meta">The Atticus Project (CC BY 4.0)</div>
    </div>
    <div class="controls-row">
      <select class="ctrl-select" id="legalContractSel" style="flex:1;min-width:240px;">${{cOpts}}</select>
      <select class="ctrl-select" id="legalModelSel">${{mOpts}}</select>
    </div>
    <div class="panel"><div class="cuad-grid">${{tiles}}</div></div>
    <div class="inspector">${{esc(detailTxt)}}</div>
  `;
}}

function bindSwimEvents() {{
  const stage = document.getElementById('stage');
  const visible = filteredSwimCases();
  const cur = visible[swimCaseIdx];
  if (!cur) return;
  const maxTime = Math.max(1, ...cur.runs.map(r => Number(r.total_s || 1)));

  const tSel = document.getElementById('swimTrackSel');
  const cSel = document.getElementById('swimCaseSel');
  if (tSel) tSel.onchange = e => {{ stopSwim(); swimClock = 0; swimTrackFilter = e.target.value; swimCaseIdx = 0; render(); }};
  if (cSel) cSel.onchange = e => {{ stopSwim(); swimClock = 0; swimCaseIdx = Number(e.target.value); render(); }};

  const btnPlay = document.getElementById('btnSwimPlay');
  const btnReset = document.getElementById('btnSwimReset');
  if (btnPlay) {{
    btnPlay.onclick = () => {{
      if (swimTimer) {{ stopSwim(); stage.innerHTML = renderSwimlane(); bindSwimEvents(); return; }}
      if (swimClock >= maxTime) swimClock = 0;
      swimTimer = setInterval(() => {{
        swimClock += Math.max(1.5, maxTime / 60);
        if (swimClock >= maxTime) {{ swimClock = maxTime; stopSwim(); }}
        stage.innerHTML = renderSwimlane();
        bindSwimEvents();
      }}, 120);
      stage.innerHTML = renderSwimlane();
      bindSwimEvents();
    }};
  }}
  if (btnReset) {{
    btnReset.onclick = () => {{ stopSwim(); swimClock = 0; stage.innerHTML = renderSwimlane(); bindSwimEvents(); }};
  }}
  stage.querySelectorAll('.seg-block').forEach(seg => {{
    seg.onclick = () => {{
      const r = cur.runs[Number(seg.dataset.r)];
      const st = r.steps[Number(seg.dataset.s)];
      document.getElementById('swimDetail').textContent =
        `${{r.label}} | Step ${{st.step}} (${{st.phase}})\\n` +
        `Action: ${{st.summary}}\\n` +
        `Duration: ${{st.dur_s}}s (elapsed ${{st.elapsed_s}}s) | Status: ${{st.ok ? 'OK' : 'ERROR'}} | ` +
        `Reasoning: ${{st.reasoning_tokens}} tok | Visible: ${{st.visible_tokens}} tok`;
    }};
  }});
}}

function render() {{
  stopSwim();
  document.querySelectorAll('#viewTabs button').forEach(b => b.classList.toggle('active', b.dataset.view === activeView));
  document.querySelectorAll('#aspectTabs button').forEach(b => b.classList.toggle('active', b.dataset.aspect === activeAspect));

  const stage = document.getElementById('stage');
  stage.className = 'stage' + (activeAspect !== 'full' ? ' aspect-' + activeAspect : '');

  if (activeView === 'heatmap') {{
    stage.innerHTML = renderHeatmap();
    stage.querySelectorAll('th[data-sort]').forEach(th => {{
      th.onclick = () => {{ sortCol = th.dataset.sort; render(); }};
    }});
    const bP = document.getElementById('btnModePillars');
    const bT = document.getElementById('btnModeTracks');
    const bAll = document.getElementById('btnScopeAll');
    const bSh = document.getElementById('btnScopeShared');
    if (bP) bP.onclick = () => {{ heatmapMode = 'pillars'; if (sortCol.startsWith('trk:')) sortCol = 'four_pillar'; render(); }};
    if (bT) bT.onclick = () => {{ heatmapMode = 'tracks'; if (sortCol.startsWith('pil:')) sortCol = 'four_pillar'; render(); }};
    if (bAll) bAll.onclick = () => {{ scoreScope = 'all'; render(); }};
    if (bSh) bSh.onclick = () => {{ scoreScope = 'shared'; render(); }};
  }} else if (activeView === 'pareto') {{
    stage.innerHTML = renderPareto();
    const hwSel = document.getElementById('paretoHwSel');
    if (hwSel) hwSel.onchange = e => {{ hwFilter = e.target.value; render(); }};
    document.getElementById('btnY4P').onclick = () => {{ paretoY = 'four_pillar'; render(); }};
    document.getElementById('btnY3P').onclick = () => {{ paretoY = 'text_code'; render(); }};
    document.getElementById('btnYRaw').onclick = () => {{ paretoY = 'raw'; render(); }};
    document.getElementById('btnXC1').onclick = () => {{ paretoX = 'c1'; render(); }};
    document.getElementById('btnXDepth').onclick = () => {{ paretoX = 'depth'; render(); }};
    document.getElementById('btnXC4').onclick = () => {{ paretoX = 'c4'; render(); }};
    document.getElementById('btnXEval').onclick = () => {{ paretoX = 'eval'; render(); }};
    document.getElementById('btnXTtft').onclick = () => {{ paretoX = 'ttft'; render(); }};
    const bPS = document.getElementById('btnParetoShared');
    if (bPS) bPS.onclick = () => {{ scoreScope = scoreScope === 'shared' ? 'all' : 'shared'; render(); }};
    stage.querySelectorAll('.pt-node').forEach(node => {{
      node.onclick = () => {{
        const r = DATA.runs[Number(node.dataset.idx)];
        const rv = runView(r);
        const ps = r.perf_summary || {{}};
        const rawPct = (100 * rv.overall.checks_passed / Math.max(1, rv.overall.checks_total)).toFixed(1);
        document.getElementById('paretoDetail').textContent =
          `${{r.label}} (${{r.hardware_profile}}, ${{r.engine}} / ${{r.quant}})\\n` +
          `4-Pillar Avg: ${{rv.composites.four_pillar_pct ?? 'n/a'}}% | Text/Code (3P): ${{rv.composites.text_code_pct ?? 'n/a'}}% | Raw Checks: ${{rv.overall.checks_passed}}/${{rv.overall.checks_total}} (${{rawPct}}%)\\n` +
          `Perf c=1: ${{ps.c1_decode_tok_s ?? 'n/a'}} tok/s | Depth c=1: ${{ps.depth_decode_tok_s ?? 'n/a'}} tok/s | c=4 Agg: ${{ps.c4_aggregate_tok_s ?? 'n/a'}} tok/s | Eval Load: ${{Number(r.overall.median_decode_tok_s || 0).toFixed(1)}} tok/s | Reasoning: ${{(Number(r.overall.reasoning_token_ratio || 0) * 100).toFixed(1)}}%`;
      }};
    }});
  }} else if (activeView === 'memory' || activeView === 'memory_speed') {{
    const forced = activeView === 'memory_speed' ? 'c1_speed' : null;
    stage.innerHTML = renderMemory(forced);
    const hwSel = document.getElementById('memHwSel');
    if (hwSel) hwSel.onchange = e => {{ hwFilter = e.target.value; render(); }};
    const b4 = document.getElementById('btnMem4P');
    const b3 = document.getElementById('btnMem3P');
    const bSp = document.getElementById('btnMemSpd');
    const bSh = document.getElementById('btnMemShared');
    if (b4) b4.onclick = () => {{ activeView = 'memory'; memoryY = 'four_pillar'; render(); }};
    if (b3) b3.onclick = () => {{ activeView = 'memory'; memoryY = 'text_code'; render(); }};
    if (bSp) bSp.onclick = () => {{ activeView = 'memory'; memoryY = 'c1_speed'; render(); }};
    if (bSh) bSh.onclick = () => {{ scoreScope = scoreScope === 'shared' ? 'all' : 'shared'; render(); }};
    stage.querySelectorAll('.mem-node').forEach(node => {{
      node.onclick = () => {{
        const r = DATA.runs[Number(node.dataset.idx)];
        const rv = runView(r);
        const ps = r.perf_summary || {{}};
        const wStr = typeof r.weights_gb === 'number' ? `${{r.weights_gb.toFixed(1)}} GB` : 'n/a';
        const pStr = typeof r.peak_memory_gb === 'number' ? `${{r.peak_memory_gb.toFixed(1)}} GB` : 'n/a';
        const delta = (typeof r.weights_gb === 'number' && typeof r.peak_memory_gb === 'number')
          ? `+${{(r.peak_memory_gb - r.weights_gb).toFixed(1)}} GB` : 'n/a';
        document.getElementById('memDetail').textContent =
          `${{r.label}} (${{r.hardware_profile}}, ${{r.engine}} / ${{r.quant}}, KV: ${{r.kv_quant || 'unspecified'}})\\n` +
          `Loaded Weights: ${{wStr}} | Peak Active Memory: ${{pStr}} | KV + Runtime Overhead: ${{delta}}\\n` +
          `4-Pillar: ${{rv.composites.four_pillar_pct ?? 'n/a'}}% | Text/Code (3P): ${{rv.composites.text_code_pct ?? 'n/a'}}% | Perf c=1: ${{ps.c1_decode_tok_s ?? 'n/a'}} tok/s`;
      }};
    }});
  }} else if (activeView === 'contention') {{
    stage.innerHTML = renderContention();
    const hwSel = document.getElementById('perfHwSel');
    if (hwSel) hwSel.onchange = e => {{ hwFilter = e.target.value; render(); }};
  }} else if (activeView === 'swimlane') {{
    stage.innerHTML = renderSwimlane();
    bindSwimEvents();
  }} else if (activeView === 'ruler') {{
    stage.innerHTML = renderRuler();
  }} else if (activeView === 'legal') {{
    stage.innerHTML = renderLegal();
    const cs = document.getElementById('legalContractSel');
    const ms = document.getElementById('legalModelSel');
    if (cs) cs.onchange = e => {{ legalContractIdx = Number(e.target.value); legalSelectedCat = null; render(); }};
    if (ms) ms.onchange = e => {{ legalModelIdx = Number(e.target.value); render(); }};
    stage.querySelectorAll('.cuad-tile').forEach(t => {{
      t.onclick = () => {{ legalSelectedCat = t.dataset.cat; render(); }};
    }});
  }}
}}

document.querySelectorAll('#viewTabs button').forEach(b => {{
  b.onclick = () => {{ activeView = b.dataset.view; render(); }};
}});
document.querySelectorAll('#aspectTabs button').forEach(b => {{
  b.onclick = () => {{ activeAspect = b.dataset.aspect; render(); }};
}});

render();
</script>
</body>
</html>
"""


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
        browser = p.chromium.launch()
        context = browser.new_context(
            viewport={"width": width, "height": height},
            device_scale_factor=device_scale_factor,
        )
        page = context.new_page()
        for view in selected_views:
            url = f"file://{html_path}?view={view}&aspect={aspect_slug}&card=1"
            page.goto(url, wait_until="load")
            page.wait_for_timeout(120)
            if page.locator(".empty-state").count() > 0:
                continue
            out_png = target_dir / f"{view}_{aspect_slug}.png"
            page.screenshot(path=str(out_png), full_page=False)
            written[view] = out_png
        context.close()
        browser.close()
    return written
