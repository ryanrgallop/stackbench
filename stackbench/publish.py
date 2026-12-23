from __future__ import annotations

import csv
import io
import json
from pathlib import Path
from typing import Any

from stackbench.report_ui import extract_report_details, render_report_html, render_social_cards
from stackbench.schema import find_leak_violations, sanitize_obj
from stackbench.stats import (
    TASK_DEPTH_WEIGHTS,
    filter_shared_case_records,
    load_run_dir,
    summarize_records,
)


def _extract_perf_series(records: list[dict[str, Any]]) -> dict[str, Any]:
    prefill: list[dict[str, Any]] = []
    decode: list[dict[str, Any]] = []
    overlap: list[dict[str, Any]] = []
    sessions: list[dict[str, Any]] = []
    for rec in records:
        if rec.get("track") != "perf" or rec.get("status") != "pass":
            continue
        details = rec.get("details") or {}
        kind = details.get("kind")
        if kind == "prefill":
            prefill.append(
                {
                    "case_id": rec.get("case_id"),
                    "target_tokens": details.get("target_tokens"),
                    "actual_prompt_tokens": details.get("actual_prompt_tokens"),
                    "cold_ttft_s": details.get("cold_ttft_s"),
                    "cold_prefill_tok_s": details.get("cold_prefill_tok_s"),
                    "warm_ttft_s": details.get("warm_ttft_s"),
                    "cache_speedup": details.get("cache_speedup"),
                    "depth_decode_tok_s": details.get("depth_decode_tok_s"),
                    "depth_decode_tokens": details.get("depth_decode_tokens"),
                    "depth_decode_ttft_s": details.get("depth_decode_ttft_s"),
                }
            )
        elif kind == "decode":
            decode.append(
                {
                    "case_id": rec.get("case_id"),
                    "prompt_kind": details.get("prompt_kind"),
                    "concurrency": details.get("concurrency"),
                    "per_stream_median_tok_s": details.get("per_stream_median_tok_s"),
                    "per_stream_reasoning_median_tok_s": details.get(
                        "per_stream_reasoning_median_tok_s"
                    ),
                    "per_stream_visible_median_tok_s": details.get(
                        "per_stream_visible_median_tok_s"
                    ),
                    "aggregate_tok_s": details.get("aggregate_tok_s"),
                    "median_ttft_s": details.get("median_ttft_s"),
                    "median_ttft_visible_s": details.get("median_ttft_visible_s"),
                    "total_reasoning_tokens": details.get("total_reasoning_tokens"),
                    "total_visible_tokens": details.get("total_visible_tokens"),
                }
            )
        elif kind == "overlap":
            overlap.append(
                {
                    "case_id": rec.get("case_id"),
                    "target_tokens": details.get("target_tokens"),
                    "actual_prefill_prompt_tokens": details.get("actual_prefill_prompt_tokens"),
                    "active_decoders": details.get("active_decoders"),
                    "waking_prefills": details.get("waking_prefills"),
                    "wake_ttft_median_s": details.get("wake_ttft_median_s"),
                    "wake_ttft_max_s": details.get("wake_ttft_max_s"),
                    "wake_prefill_tok_s_median": details.get("wake_prefill_tok_s_median"),
                    "active_decode_tok_s_median": details.get("active_decode_tok_s_median"),
                    "active_overlap_decode_tok_s_median": details.get(
                        "active_overlap_decode_tok_s_median"
                    ),
                    "active_overlap_max_itl_s": details.get("active_overlap_max_itl_s"),
                    "decoders_overlapping": details.get("decoders_overlapping"),
                }
            )
        elif kind == "sessions":
            sessions.append(
                {
                    "case_id": rec.get("case_id"),
                    "num_sessions": details.get("num_sessions"),
                    "session_tokens": details.get("session_tokens"),
                    "rounds": details.get("rounds"),
                    "total_active_prompt_tokens": details.get("total_active_prompt_tokens"),
                    "cold_wall_s": details.get("cold_wall_s"),
                    "cold_ttft_max_s": details.get("cold_ttft_max_s"),
                    "resume_wall_s_median": details.get("resume_wall_s_median"),
                    "resume_ttft_median_s": details.get("resume_ttft_median_s"),
                    "resume_ttft_max_s": details.get("resume_ttft_max_s"),
                    "resume_decode_tok_s_median": details.get("resume_decode_tok_s_median"),
                    "eviction_suspects": details.get("eviction_suspects"),
                    "resume_turns_total": details.get("resume_turns_total"),
                }
            )
    prefill.sort(key=lambda r: int(r.get("target_tokens") or 0))
    decode.sort(key=lambda r: (str(r.get("prompt_kind") or ""), int(r.get("concurrency") or 0)))
    overlap.sort(
        key=lambda r: (
            int(r.get("target_tokens") or 0),
            int(r.get("waking_prefills") or 0),
            str(r.get("case_id") or ""),
        )
    )
    sessions.sort(
        key=lambda r: (
            int(r.get("num_sessions") or 0),
            int(r.get("session_tokens") or 0),
            str(r.get("case_id") or ""),
        )
    )
    return {
        "prefill": prefill,
        "decode": decode,
        "overlap": overlap,
        "sessions": sessions,
    }


def build_publish_bundle(run_dirs: list[Path | str]) -> dict[str, Any]:
    entries: list[dict[str, Any]] = []
    records_by_run: list[list[dict[str, Any]]] = []
    for rdir in run_dirs:
        meta, records = load_run_dir(rdir)
        sanitized_meta = sanitize_obj(meta)
        summary = summarize_records(records)
        perf_series = _extract_perf_series(records)
        entries.append(
            {
                "meta": sanitized_meta,
                "summary": summary,
                "perf": perf_series,
            }
        )
        records_by_run.append(records)

    shared_records_by_run, shared_meta = filter_shared_case_records(records_by_run)
    for entry, shared_recs in zip(entries, shared_records_by_run, strict=True):
        entry["shared_summary"] = summarize_records(shared_recs) if shared_meta["shared_cases"] > 0 else None
        entry["shared_records"] = shared_recs if shared_meta["shared_cases"] > 0 else []

    _assign_display_labels(entries)

    markdown = _render_markdown(entries, shared_meta=shared_meta)
    csv_text = _render_csv(entries)
    charts = _render_charts(entries, shared_meta=shared_meta)
    charts_json = json.dumps(sanitize_obj(charts), indent=2, sort_keys=True) + "\n"
    report_data = extract_report_details(
        run_dirs,
        entries,
        records_by_run,
        shared_meta=shared_meta,
    )
    report_html = render_report_html(report_data)

    for label, text in (
        ("summary.md", markdown),
        ("summary.csv", csv_text),
        ("charts.json", charts_json),
        ("report.html", report_html),
    ):
        violations = find_leak_violations(text)
        if violations:
            raise ValueError(f"Sanitization guard blocked {label}: {violations}")

    return {
        "markdown": markdown,
        "csv": csv_text,
        "charts_json": charts_json,
        "charts": charts,
        "report_html": report_html,
        "report_data": report_data,
    }


def write_publish_bundle(
    run_dirs: list[Path | str],
    out_dir: Path | str,
    *,
    render_cards: bool = False,
    aspect: str = "16:9",
    card_views: list[str] | None = None,
) -> dict[str, Any]:
    bundle = build_publish_bundle(run_dirs)
    target = Path(out_dir)
    target.mkdir(parents=True, exist_ok=True)

    md_path = target / "summary.md"
    csv_path = target / "summary.csv"
    charts_path = target / "charts.json"
    report_path = target / "report.html"

    md_path.write_text(bundle["markdown"], encoding="utf-8")
    csv_path.write_text(bundle["csv"], encoding="utf-8")
    charts_path.write_text(bundle["charts_json"], encoding="utf-8")
    report_path.write_text(bundle["report_html"], encoding="utf-8")

    out: dict[str, Any] = {
        "markdown": md_path,
        "csv": csv_path,
        "charts": charts_path,
        "report": report_path,
    }
    if render_cards:
        cards = render_social_cards(
            report_path,
            target / "cards",
            aspect=aspect,
            views=card_views,
        )
        out["cards"] = cards
    return out


def _model_label(meta: dict[str, Any]) -> str:
    weights = str(meta.get("weights") or "").strip()
    if weights and weights != "unspecified" and "[REDACTED" not in weights:
        return weights
    return str(meta.get("model", "unknown"))


def _assign_display_labels(entries: list[dict[str, Any]]) -> None:
    base_labels = [_model_label(e["meta"]) for e in entries]
    counts: dict[str, int] = {}
    for lbl in base_labels:
        counts[lbl] = counts.get(lbl, 0) + 1
    seen: dict[str, int] = {}
    for entry, base in zip(entries, base_labels, strict=True):
        meta = entry["meta"]
        label = base
        if counts[base] > 1:
            quant = str(meta.get("quant") or "").strip()
            hw = str(meta.get("hardware_profile") or "").strip()
            if quant and quant != "unspecified" and quant.lower() not in base.lower():
                label = f"{base} ({quant})"
            elif hw and hw != "unspecified":
                label = f"{base} ({hw})"
            else:
                rid = str(meta.get("run_id") or "").strip()
                if rid:
                    label = f"{base} ({rid})"
        n = seen.get(label, 0)
        seen[label] = n + 1
        if n > 0:
            label = f"{label} #{n + 1}"
        entry["display_label"] = label


def _entry_label(entry: dict[str, Any]) -> str:
    return str(entry.get("display_label") or _model_label(entry["meta"]))


def _format_mem_cell(meta: dict[str, Any]) -> str:
    wgb = meta.get("weights_gb")
    pgb = meta.get("peak_memory_gb")
    w_ok = isinstance(wgb, (int, float)) and wgb > 0
    p_ok = isinstance(pgb, (int, float)) and pgb > 0
    if w_ok and p_ok and float(pgb) > float(wgb):
        return f"{float(wgb):.1f} -> {float(pgb):.1f} GB"
    if w_ok:
        return f"{float(wgb):.1f} GB"
    if p_ok:
        return f"{float(pgb):.1f} GB peak"
    return "n/a"


def _render_markdown(
    entries: list[dict[str, Any]],
    *,
    shared_meta: dict[str, Any] | None = None,
) -> str:
    lines: list[str] = [
        "# StackBench Results",
        "",
    ]
    if shared_meta and shared_meta.get("mismatched") and len(entries) >= 2:
        sc = int(shared_meta.get("shared_checks") or 0)
        uc = int(shared_meta.get("union_checks") or 0)
        chk_clause = (
            f"{sc} shared checks out of {uc}"
            if sc > 0 and uc > 0
            else f"{shared_meta['shared_cases']} shared cases out of {shared_meta['union_cases']}"
        )
        lines.append(
            f"> Note: Selected runs executed different case sets ({chk_clause}). "
            "Use the Capability Pillars table or Shared-Cases toggle in `report.html` for apples-to-apples comparisons."
        )
        lines.append("")
    lines.extend(
        [
            "| Model | Profile / Effort | Hardware | Engine / Quant | Suite | Checks | Pass Rate (95% CI) | Clean % | Median TTFT (s) | Decode tok/s | Reason % | Infra Err |",
            "|---|---|---|---|---|---|---|---|---|---|---|---|",
        ]
    )
    all_tracks: list[str] = sorted(
        {t for entry in entries for t in entry["summary"]["tracks"] if t != "perf"}
    )
    for entry in entries:
        meta = entry["meta"]
        ov = entry["summary"]["overall"]
        ci_lo, ci_hi = ov["wilson_ci_95"]
        chk_tot = int(ov.get("checks_total", 0))
        chk_pass = int(ov.get("checks_passed", 0))
        chk_str = f"{chk_pass}/{chk_tot} ({100.0 * chk_pass / chk_tot:.1f}%)" if chk_tot > 0 else "n/a"
        pass_str = (
            f"{ov['pass_rate'] * 100.0:.1f}% [{ci_lo * 100.0:.1f}%, {ci_hi * 100.0:.1f}%]"
            if ov["total_scored"] > 0
            else "n/a"
        )
        clean_str = (
            f"{ov.get('clean_completion_rate', 1.0) * 100.0:.1f}%"
            if ov["total_scored"] > 0
            else "n/a"
        )
        ttft_str = f"{ov['median_ttft_s']:.2f}" if isinstance(ov.get("median_ttft_s"), (int, float)) else "n/a"
        tps_str = f"{ov['median_decode_tok_s']:.1f}" if isinstance(ov.get("median_decode_tok_s"), (int, float)) else "n/a"
        rr_str = f"{ov['reasoning_token_ratio'] * 100.0:.1f}%"
        eng_quant = f"{meta.get('engine', 'n/a')} / {meta.get('quant', 'n/a')}"
        prof_eff = f"{meta.get('profile', 'n/a')} / {meta.get('reasoning_effort', 'default')}"
        cua_coords = str(meta.get("cua_coords") or "norm1000")
        if cua_coords != "norm1000":
            prof_eff = f"{prof_eff} / cua:{cua_coords}"
        model_lbl = _entry_label(entry)
        lines.append(
            f"| {model_lbl} | {prof_eff} | {meta.get('hardware_profile', 'n/a')} | {eng_quant} "
            f"| {meta.get('suite_version', 'n/a')} | {chk_str} | {pass_str} | {clean_str} | {ttft_str} | {tps_str} | {rr_str} | {ov['infra_errors']} |"
        )

    has_pillars = any(bool(entry["summary"].get("pillars")) for entry in entries)
    if has_pillars:
        lines.extend(
            [
                "",
                "## Capability Pillars (Clean Checks)",
                "",
                "| Model | Memory (Weights -> Peak) | Task-Depth | 4-Pillar Avg | Text/Code (3-Pillar) | Coding | Data & Ctx | Agent | Vision & GUI |",
                "|---|---|---|---|---|---|---|---|---|",
            ]
        )
        def _fmt_pct(val: Any) -> str:
            return f"{float(val):.1f}%" if isinstance(val, (int, float)) else "n/a"

        def _fmt_pil(pils_map: dict[str, Any], key: str) -> str:
            p = pils_map.get(key)
            if not p:
                return "n/a"
            star = "*" if int(p.get("unclean_count") or 0) > 0 else ""
            return f"{float(p['score_pct']):.1f}%{star}"

        for entry in entries:
            model_lbl = _entry_label(entry)
            mem_str = _format_mem_cell(entry["meta"])
            comp = entry["summary"].get("composites") or {}
            pils = entry["summary"].get("pillars") or {}
            lines.append(
                f"| {model_lbl} | {mem_str} | {_fmt_pct(comp.get('task_depth_pct'))} | {_fmt_pct(comp.get('four_pillar_pct'))} | {_fmt_pct(comp.get('text_code_pct'))} "
                f"| {_fmt_pil(pils, 'coding')} | {_fmt_pil(pils, 'data_ctx')} | {_fmt_pil(pils, 'agent')} | {_fmt_pil(pils, 'vision_gui')} |"
            )

    has_agent_sev = any(bool(entry["summary"].get("agent_severity")) for entry in entries)
    if all_tracks:
        lines.extend(["", "## Per-Track Checks", ""])
        col_headers = list(all_tracks)
        if has_agent_sev:
            idx = col_headers.index("agent") + 1 if "agent" in col_headers else len(col_headers)
            col_headers[idx:idx] = ["Agent Safety", "Agent Accuracy"]
        lines.append("| Model | " + " | ".join(col_headers) + " |")
        lines.append("|---|" + "|".join("---" for _ in col_headers) + "|")
        for entry in entries:
            model_lbl = _entry_label(entry)
            tracks = entry["summary"]["tracks"]
            agent_sev = entry["summary"].get("agent_severity") or {}
            cells: list[str] = []
            for tname in col_headers:
                if tname == "Agent Safety":
                    g = agent_sev.get("safety")
                elif tname == "Agent Accuracy":
                    g = agent_sev.get("accuracy")
                else:
                    g = tracks.get(tname)
                if not g or int(g.get("checks_total", 0)) == 0:
                    cells.append("n/a")
                else:
                    cp = int(g["checks_passed"])
                    ct = int(g["checks_total"])
                    cells.append(f"{cp}/{ct} ({100.0 * cp / ct:.1f}%)")
            lines.append(f"| {model_lbl} | " + " | ".join(cells) + " |")

    has_prefill = any(bool(entry["perf"].get("prefill")) for entry in entries)
    if has_prefill:
        lines.extend(["", "## Perf by Context Depth", ""])
        lines.append(
            "| Model | Depth | Actual Tok | Cold TTFT (s) | Cold Prefill tok/s | Warm TTFT (s) | Depth Decode tok/s | Depth Decode Tok |"
        )
        lines.append("|---|---|---|---|---|---|---|---|")
        for entry in entries:
            model_lbl = _model_label(entry["meta"])
            for row in entry["perf"].get("prefill") or []:
                c_ttft = f"{row['cold_ttft_s']:.2f}" if isinstance(row.get("cold_ttft_s"), (int, float)) else "n/a"
                c_tps = f"{row['cold_prefill_tok_s']:.1f}" if isinstance(row.get("cold_prefill_tok_s"), (int, float)) else "n/a"
                w_ttft = f"{row['warm_ttft_s']:.2f}" if isinstance(row.get("warm_ttft_s"), (int, float)) else "n/a"
                d_tps = f"{row['depth_decode_tok_s']:.1f}" if isinstance(row.get("depth_decode_tok_s"), (int, float)) else "n/a"
                d_tok = str(row["depth_decode_tokens"]) if row.get("depth_decode_tokens") is not None else "n/a"
                lines.append(
                    f"| {model_lbl} | {row.get('case_id', 'n/a')} | {row.get('actual_prompt_tokens', 'n/a')} "
                    f"| {c_ttft} | {c_tps} | {w_ttft} | {d_tps} | {d_tok} |"
                )

    has_decode = any(bool(entry["perf"].get("decode")) for entry in entries)
    if has_decode:
        lines.extend(["", "## Perf Decode Concurrency", ""])
        lines.append(
            "| Model | Prompt | Concurrency | Median TTFT (s) | Think tok/s | Visible tok/s | Per-Stream tok/s | Aggregate tok/s |"
        )
        lines.append("|---|---|---|---|---|---|---|---|")
        for entry in entries:
            model_lbl = _model_label(entry["meta"])
            for row in entry["perf"].get("decode") or []:
                m_ttft = f"{row['median_ttft_s']:.2f}" if isinstance(row.get("median_ttft_s"), (int, float)) else "n/a"
                thk_tps = (
                    f"{row['per_stream_reasoning_median_tok_s']:.1f}"
                    if isinstance(row.get("per_stream_reasoning_median_tok_s"), (int, float))
                    else "n/a"
                )
                vis_tps = (
                    f"{row['per_stream_visible_median_tok_s']:.1f}"
                    if isinstance(row.get("per_stream_visible_median_tok_s"), (int, float))
                    else "n/a"
                )
                ps_tps = f"{row['per_stream_median_tok_s']:.1f}" if isinstance(row.get("per_stream_median_tok_s"), (int, float)) else "n/a"
                agg_tps = f"{row['aggregate_tok_s']:.1f}" if isinstance(row.get("aggregate_tok_s"), (int, float)) else "n/a"
                lines.append(
                    f"| {model_lbl} | {row.get('prompt_kind', 'n/a')} | {row.get('concurrency', 'n/a')} "
                    f"| {m_ttft} | {thk_tps} | {vis_tps} | {ps_tps} | {agg_tps} |"
                )

    has_overlap = any(bool(entry["perf"].get("overlap")) for entry in entries)
    if has_overlap:
        lines.extend(["", "## Perf Multi-Bot Overlap Contention", ""])
        lines.append(
            "| Model | Case | Wake TTFT med/max (s) | Wake Prefill tok/s | Overlap Decode tok/s | Max ITL (s) |"
        )
        lines.append("|---|---|---|---|---|---|")
        for entry in entries:
            model_lbl = _model_label(entry["meta"])
            for row in entry["perf"].get("overlap") or []:
                w_med = (
                    f"{row['wake_ttft_median_s']:.2f}"
                    if isinstance(row.get("wake_ttft_median_s"), (int, float))
                    else "n/a"
                )
                w_max = (
                    f"{row['wake_ttft_max_s']:.2f}"
                    if isinstance(row.get("wake_ttft_max_s"), (int, float))
                    else "n/a"
                )
                w_pf = (
                    f"{row['wake_prefill_tok_s_median']:.1f}"
                    if isinstance(row.get("wake_prefill_tok_s_median"), (int, float))
                    else "n/a"
                )
                ov_val = (
                    row["active_overlap_decode_tok_s_median"]
                    if isinstance(row.get("active_overlap_decode_tok_s_median"), (int, float))
                    else row.get("active_decode_tok_s_median")
                )
                ov_dec = f"{ov_val:.1f}" if isinstance(ov_val, (int, float)) else "n/a"
                m_itl = (
                    f"{row['active_overlap_max_itl_s']:.2f}"
                    if isinstance(row.get("active_overlap_max_itl_s"), (int, float))
                    else "n/a"
                )
                lines.append(
                    f"| {model_lbl} | {row.get('case_id', 'n/a')} | {w_med} / {w_max} | {w_pf} | {ov_dec} | {m_itl} |"
                )

    has_sessions = any(bool(entry["perf"].get("sessions")) for entry in entries)
    if has_sessions:
        lines.extend(["", "## Perf Multi-Bot Session Cache", ""])
        lines.append(
            "| Model | Case | Cold Wall / Max TTFT (s) | Resume TTFT med/max (s) | Resume Decode tok/s | Eviction Suspects |"
        )
        lines.append("|---|---|---|---|---|---|")
        for entry in entries:
            model_lbl = _model_label(entry["meta"])
            for row in entry["perf"].get("sessions") or []:
                c_w = (
                    f"{row['cold_wall_s']:.1f}"
                    if isinstance(row.get("cold_wall_s"), (int, float))
                    else "n/a"
                )
                c_m = (
                    f"{row['cold_ttft_max_s']:.1f}"
                    if isinstance(row.get("cold_ttft_max_s"), (int, float))
                    else "n/a"
                )
                r_med = (
                    f"{row['resume_ttft_median_s']:.2f}"
                    if isinstance(row.get("resume_ttft_median_s"), (int, float))
                    else "n/a"
                )
                r_max = (
                    f"{row['resume_ttft_max_s']:.2f}"
                    if isinstance(row.get("resume_ttft_max_s"), (int, float))
                    else "n/a"
                )
                r_dec = (
                    f"{row['resume_decode_tok_s_median']:.1f}"
                    if isinstance(row.get("resume_decode_tok_s_median"), (int, float))
                    else "n/a"
                )
                ev = (
                    f"{row.get('eviction_suspects')}/{row.get('resume_turns_total')}"
                    if row.get("resume_turns_total") is not None
                    else "n/a"
                )
                lines.append(
                    f"| {model_lbl} | {row.get('case_id', 'n/a')} | {c_w} / {c_m} | {r_med} / {r_max} | {r_dec} | {ev} |"
                )

    return "\n".join(lines) + "\n"


def _render_csv(entries: list[dict[str, Any]]) -> str:
    buf = io.StringIO()
    fieldnames = [
        "run_id",
        "model",
        "suite_version",
        "hardware_profile",
        "engine",
        "engine_version",
        "weights",
        "quant",
        "kv_quant",
        "spec_decode",
        "reasoning_effort",
        "cua_coords",
        "tp",
        "context_window",
        "weights_gb",
        "peak_memory_gb",
        "track",
        "passed",
        "total_scored",
        "checks_passed",
        "checks_total",
        "clean_completion_rate",
        "infra_errors",
        "pass_rate",
        "ci_low",
        "ci_high",
        "median_ttft_s",
        "median_decode_tok_s",
        "total_case_s",
        "median_case_s",
        "total_prompt_tokens",
        "total_completion_tokens",
        "total_tokens",
        "reasoning_token_ratio",
        "edit_apply_error_rate",
        "tokens_per_solved_task",
    ]
    writer = csv.DictWriter(buf, fieldnames=fieldnames)
    writer.writeheader()
    for entry in entries:
        meta = entry["meta"]
        summary = entry["summary"]
        groups = [("overall", summary["overall"])] + list(summary["tracks"].items())
        for sev in ("safety", "accuracy"):
            if sev in (summary.get("agent_severity") or {}):
                groups.append((f"agent_{sev}", summary["agent_severity"][sev]))
        for track_name, group in groups:
            ci_lo, ci_hi = group["wilson_ci_95"]
            writer.writerow(
                {
                    "run_id": meta.get("run_id", ""),
                    "model": meta.get("model", ""),
                    "suite_version": meta.get("suite_version", ""),
                    "hardware_profile": meta.get("hardware_profile", ""),
                    "engine": meta.get("engine", ""),
                    "engine_version": meta.get("engine_version", ""),
                    "weights": meta.get("weights", ""),
                    "quant": meta.get("quant", ""),
                    "kv_quant": meta.get("kv_quant", ""),
                    "spec_decode": meta.get("spec_decode", ""),
                    "reasoning_effort": meta.get("reasoning_effort", ""),
                    "cua_coords": meta.get("cua_coords", "norm1000"),
                    "tp": meta.get("tp", ""),
                    "context_window": meta.get("context_window", ""),
                    "weights_gb": meta.get("weights_gb", ""),
                    "peak_memory_gb": meta.get("peak_memory_gb", ""),
                    "track": track_name,
                    "passed": group["passed"],
                    "total_scored": group["total_scored"],
                    "checks_passed": group["checks_passed"],
                    "checks_total": group["checks_total"],
                    "clean_completion_rate": round(group["clean_completion_rate"], 6),
                    "infra_errors": group["infra_errors"],
                    "pass_rate": round(group["pass_rate"], 6),
                    "ci_low": round(ci_lo, 6),
                    "ci_high": round(ci_hi, 6),
                    "median_ttft_s": group["median_ttft_s"],
                    "median_decode_tok_s": group["median_decode_tok_s"],
                    "total_case_s": group["total_case_s"],
                    "median_case_s": group["median_case_s"],
                    "total_prompt_tokens": group["total_prompt_tokens"],
                    "total_completion_tokens": group["total_completion_tokens"],
                    "total_tokens": group["total_tokens"],
                    "reasoning_token_ratio": round(group["reasoning_token_ratio"], 6),
                    "edit_apply_error_rate": round(group["edit_apply_error_rate"], 6),
                    "tokens_per_solved_task": group["tokens_per_solved_task"],
                }
            )
    return buf.getvalue()


def _render_charts(
    entries: list[dict[str, Any]],
    *,
    shared_meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    runs_out: list[dict[str, Any]] = []
    for entry in entries:
        meta = entry["meta"]
        summary = entry["summary"]
        shared = entry.get("shared_summary")
        runs_out.append(
            {
                "run_id": meta.get("run_id"),
                "label": _entry_label(entry),
                "model": meta.get("model"),
                "hardware_profile": meta.get("hardware_profile"),
                "engine": meta.get("engine"),
                "quant": meta.get("quant"),
                "kv_quant": meta.get("kv_quant"),
                "weights_gb": meta.get("weights_gb"),
                "peak_memory_gb": meta.get("peak_memory_gb"),
                "cua_coords": meta.get("cua_coords", "norm1000"),
                "suite_version": meta.get("suite_version"),
                "overall": summary["overall"],
                "tracks": summary["tracks"],
                "pillars": summary.get("pillars") or {},
                "composites": summary.get("composites") or {},
                "shared_composites": (shared.get("composites") if shared else None),
                "shared_pillars": (shared.get("pillars") if shared else None),
                "agent_severity": summary.get("agent_severity") or {},
                "perf": entry["perf"],
            }
        )
    return {
        "schema_version": "stackbench-charts/v1",
        "task_depth_weights": dict(TASK_DEPTH_WEIGHTS),
        "shared_cases": shared_meta or {},
        "runs": runs_out,
    }
