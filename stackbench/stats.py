from __future__ import annotations

import json
import math
import statistics
from pathlib import Path
from typing import Any

CAPABILITY_PILLARS: dict[str, tuple[str, ...]] = {
    "coding": ("anchor", "terminal_bench", "reso_pipeline", "git_workflow"),
    "data_ctx": ("longbench_v2", "oolong", "structured", "ruler", "legal", "longctx"),
    "agent": ("agentdojo", "bfcl", "agent"),
    "vision_gui": ("webarena", "gui_grounding", "image_reading", "vision", "web_workflow"),
}

TEXT_CODE_PILLARS: tuple[str, ...] = ("coding", "data_ctx", "agent")

TASK_DEPTH_WEIGHTS: dict[str, float] = {
    "terminal_bench": 20.0,
    "anchor": 20.0,
    "webarena": 15.0,
    "longbench_v2": 15.0,
    "bfcl": 10.0,
    "agentdojo": 10.0,
    "image_reading": 5.0,
    "gui_grounding": 5.0,
    "oolong": 5.0,
}

DEFAULT_FALLBACK_TRACK_WEIGHT = 10.0


def compute_weighted_track_score(
    track_summaries: dict[str, dict[str, Any]],
    weights: dict[str, float] | None = None,
) -> float | None:
    """Compute normalized weighted check pass-rate (0-100) across scored non-perf tracks."""
    wmap = TASK_DEPTH_WEIGHTS if weights is None else weights
    num = 0.0
    den = 0.0
    for track, g in track_summaries.items():
        if track == "perf" or int(g.get("checks_total", 0)) <= 0:
            continue
        w = float(wmap.get(track, DEFAULT_FALLBACK_TRACK_WEIGHT if weights is None else 0.0))
        if w <= 0.0:
            continue
        num += float(g["checks_pass_rate"]) * w
        den += w
    if den <= 0.0:
        return None
    return round(100.0 * num / den, 2)


def wilson_ci(
    successes: int,
    total: int,
    z: float = 1.959963984540054,
) -> tuple[float, float]:
    if total <= 0:
        return (0.0, 0.0)
    if successes < 0 or successes > total:
        raise ValueError(f"successes ({successes}) must be in [0, {total}]")
    p = successes / total
    z2 = z * z
    denom = 1.0 + z2 / total
    center = (p + z2 / (2.0 * total)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z2 / (4.0 * total)) / total)) / denom
    return (max(0.0, center - half), min(1.0, center + half))


def _hypergeom_pmf(k: int, row1: int, row2: int, col1: int) -> float:
    n = row1 + row2
    denom = math.comb(n, col1)
    if denom == 0:
        return 0.0
    return (math.comb(row1, k) * math.comb(row2, col1 - k)) / denom


def fisher_exact_two_sided(a: int, b: int, c: int, d: int) -> float:
    """Exact two-sided Fisher test for 2x2 table [[a, b], [c, d]]."""
    if min(a, b, c, d) < 0:
        raise ValueError("Contingency table counts must be non-negative")
    row1 = a + b
    row2 = c + d
    col1 = a + c
    total = row1 + row2
    if total == 0:
        return 1.0

    k_min = max(0, col1 - row2)
    k_max = min(row1, col1)
    p_obs = _hypergeom_pmf(a, row1, row2, col1)
    cutoff = p_obs * (1.0 + 1e-12)
    p_sum = 0.0
    for k in range(k_min, k_max + 1):
        pk = _hypergeom_pmf(k, row1, row2, col1)
        if pk <= cutoff:
            p_sum += pk
    return min(1.0, p_sum)


def mcnemar_exact_two_sided(a_only_pass: int, b_only_pass: int) -> float:
    """Exact two-sided McNemar test on discordant paired outcomes (binomial p=0.5)."""
    if a_only_pass < 0 or b_only_pass < 0:
        raise ValueError("Discordant counts must be non-negative")
    n = a_only_pass + b_only_pass
    if n == 0:
        return 1.0
    k = min(a_only_pass, b_only_pass)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / float(2**n)
    return min(1.0, 2.0 * tail)


def load_run_dir(run_dir: Path | str) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    root = Path(run_dir)
    meta_path = root / "meta.json"
    results_path = root / "results.jsonl"
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.is_file() else {}
    latest_by_key: dict[tuple[str, str, int], dict[str, Any]] = {}
    if results_path.is_file():
        for line in results_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            key = (str(rec.get("track", "")), str(rec.get("case_id", "")), int(rec.get("repeat", 0)))
            latest_by_key[key] = rec
    return meta, list(latest_by_key.values())


def _median_or_none(values: list[float]) -> float | None:
    return statistics.median(values) if values else None


def summarize_records(records: list[dict[str, Any]]) -> dict[str, Any]:
    by_track: dict[str, list[dict[str, Any]]] = {}
    for rec in records:
        by_track.setdefault(str(rec.get("track", "unknown")), []).append(rec)

    track_summaries = {
        track: _summarize_group(items) for track, items in sorted(by_track.items())
    }
    agent_records = by_track.get("agent", [])
    agent_severity: dict[str, dict[str, Any]] = {}
    if agent_records:
        by_sev: dict[str, list[dict[str, Any]]] = {"safety": [], "accuracy": []}
        for rec in agent_records:
            sev = str((rec.get("details") or {}).get("severity", "")).strip().lower()
            if sev in by_sev:
                by_sev[sev].append(rec)
        for sev in ("safety", "accuracy"):
            if by_sev[sev]:
                agent_severity[sev] = _summarize_group(by_sev[sev])

    quality_records = [r for r in records if r.get("track") != "perf"]
    overall = _summarize_group(quality_records if quality_records else records)

    pillars: dict[str, dict[str, Any]] = {}
    for pname, member_tracks in CAPABILITY_PILLARS.items():
        track_raw_rates: list[float] = []
        track_clean_rates: list[float] = []
        tracks_included: list[str] = []
        raw_cp = 0
        clean_cp = 0
        ct_tot = 0
        unclean_tot = 0
        total_scored_p = 0
        for tname in member_tracks:
            g = track_summaries.get(tname)
            if not g or int(g.get("checks_total", 0)) <= 0:
                continue
            tracks_included.append(tname)
            track_raw_rates.append(float(g["checks_pass_rate"]))
            track_clean_rates.append(float(g["clean_checks_pass_rate"]))
            raw_cp += int(g["checks_passed"])
            clean_cp += int(g["clean_checks_passed"])
            ct_tot += int(g["checks_total"])
            unclean_tot += int(g["unclean_count"])
            total_scored_p += int(g["total_scored"])
        if tracks_included:
            ci_lo, ci_hi = wilson_ci(raw_cp, ct_tot)
            clean_comp_rate = (
                (total_scored_p - unclean_tot) / float(total_scored_p)
                if total_scored_p > 0
                else 1.0
            )
            pillars[pname] = {
                "score_pct": round(100.0 * sum(track_raw_rates) / float(len(track_raw_rates)), 2),
                "clean_score_pct": round(100.0 * sum(track_clean_rates) / float(len(track_clean_rates)), 2),
                "wilson_ci_95": [round(ci_lo * 100.0, 2), round(ci_hi * 100.0, 2)],
                "clean_completion_rate": round(clean_comp_rate, 4),
                "tracks": tracks_included,
                "clean_checks_passed": clean_cp,
                "raw_checks_passed": raw_cp,
                "checks_total": ct_tot,
                "unclean_count": unclean_tot,
            }

    all_pillar_scores = [p["score_pct"] for p in pillars.values()]
    text_pillar_scores = [pillars[k]["score_pct"] for k in TEXT_CODE_PILLARS if k in pillars]
    non_perf_raw_rates = [
        float(g["checks_pass_rate"])
        for t, g in track_summaries.items()
        if t != "perf" and int(g.get("checks_total", 0)) > 0
    ]
    non_perf_clean_rates = [
        float(g["clean_checks_pass_rate"])
        for t, g in track_summaries.items()
        if t != "perf" and int(g.get("checks_total", 0)) > 0
    ]
    composites = {
        "task_depth_pct": compute_weighted_track_score(track_summaries),
        "four_pillar_pct": round(sum(all_pillar_scores) / float(len(all_pillar_scores)), 2)
        if all_pillar_scores
        else None,
        "text_code_pct": round(sum(text_pillar_scores) / float(len(text_pillar_scores)), 2)
        if text_pillar_scores
        else None,
        "track_macro_pct": round(
            100.0 * sum(non_perf_raw_rates) / float(len(non_perf_raw_rates)), 2
        )
        if non_perf_raw_rates
        else None,
        "clean_track_macro_pct": round(
            100.0 * sum(non_perf_clean_rates) / float(len(non_perf_clean_rates)), 2
        )
        if non_perf_clean_rates
        else None,
    }

    return {
        "overall": overall,
        "tracks": track_summaries,
        "pillars": pillars,
        "composites": composites,
        "agent_severity": agent_severity,
        "total_records": len(records),
    }


def filter_shared_case_records(
    records_by_run: list[list[dict[str, Any]]],
) -> tuple[list[list[dict[str, Any]]], dict[str, Any]]:
    """Restrict non-perf scored records across runs to the exact shared (track, case_id) intersection."""
    if not records_by_run:
        return [], {"shared_cases": 0, "union_cases": 0, "mismatched": False}

    case_sets: list[set[tuple[str, str]]] = []
    for recs in records_by_run:
        s = {
            (str(r.get("track", "")), str(r.get("case_id", "")))
            for r in recs
            if r.get("track") != "perf" and r.get("status") in {"pass", "fail"}
        }
        case_sets.append(s)

    union_cases = set().union(*case_sets) if case_sets else set()
    shared_cases = set.intersection(*case_sets) if case_sets else set()
    mismatched = any(s != shared_cases for s in case_sets)

    checks_by_case: dict[tuple[str, str], int] = {}
    for recs in records_by_run:
        for r in recs:
            if r.get("track") == "perf" or r.get("status") not in {"pass", "fail"}:
                continue
            key = (str(r.get("track", "")), str(r.get("case_id", "")))
            ct = int(r.get("checks_total") or 1)
            if key not in checks_by_case or ct > checks_by_case[key]:
                checks_by_case[key] = ct

    filtered: list[list[dict[str, Any]]] = []
    for recs in records_by_run:
        filtered.append(
            [
                r
                for r in recs
                if r.get("track") == "perf"
                or (str(r.get("track", "")), str(r.get("case_id", ""))) in shared_cases
            ]
        )
    shared_checks = sum(checks_by_case.get(k, 1) for k in shared_cases)
    union_checks = sum(checks_by_case.get(k, 1) for k in union_cases)
    return filtered, {
        "shared_cases": len(shared_cases),
        "union_cases": len(union_cases),
        "shared_checks": shared_checks,
        "union_checks": union_checks,
        "mismatched": mismatched,
    }


def _summarize_group(records: list[dict[str, Any]]) -> dict[str, Any]:
    scored = [r for r in records if r.get("status") in {"pass", "fail"}]
    infra_errors = sum(1 for r in records if r.get("status") == "infra_error")
    skipped = sum(1 for r in records if r.get("status") == "skipped")
    passed = sum(1 for r in scored if r.get("passed"))
    total_scored = len(scored)
    pass_rate = (passed / total_scored) if total_scored else 0.0
    ci_low, ci_high = wilson_ci(passed, total_scored)

    mean_score = (
        sum(float(r.get("score", 0.0)) for r in scored) / total_scored
        if total_scored
        else 0.0
    )
    checks_passed = sum(int(r.get("checks_passed", 0)) for r in scored)
    checks_total = sum(int(r.get("checks_total", 0)) for r in scored)
    checks_pass_rate = (checks_passed / checks_total) if checks_total > 0 else 0.0
    clean_checks_passed = sum(
        int(r.get("checks_passed", 0))
        if bool(r.get("completed_cleanly", r.get("stop_reason", "completed") == "completed"))
        else 0
        for r in scored
    )
    clean_checks_pass_rate = (clean_checks_passed / checks_total) if checks_total > 0 else 0.0
    clean_completions = sum(
        1 for r in scored if bool(r.get("completed_cleanly", r.get("stop_reason", "completed") == "completed"))
    )
    clean_completion_rate = (clean_completions / total_scored) if total_scored > 0 else 0.0
    unclean_count = total_scored - clean_completions
    edit_errors = sum(int(r.get("edit_apply_errors", 0)) for r in scored)
    edit_attempts = sum(int(r.get("edit_apply_attempts", 0)) for r in scored)
    edit_apply_error_rate = (edit_errors / edit_attempts) if edit_attempts > 0 else 0.0

    ttfts: list[float] = []
    decode_rates: list[float] = []
    case_times: list[float] = []
    total_completion = 0
    total_reasoning = 0
    total_prompt = 0
    markup_leaks = 0
    malformed_tool_args = 0

    for rec in scored:
        tel = rec.get("telemetry") or {}
        if isinstance(tel.get("ttft_s"), (int, float)):
            ttfts.append(float(tel["ttft_s"]))
        if isinstance(tel.get("decode_tok_s"), (int, float)):
            decode_rates.append(float(tel["decode_tok_s"]))
        if isinstance(tel.get("total_s"), (int, float)) and float(tel["total_s"]) > 0:
            case_times.append(float(tel["total_s"]))
        total_completion += int(tel.get("completion_tokens", 0) or 0)
        total_reasoning += int(tel.get("reasoning_tokens", 0) or 0)
        total_prompt += int(tel.get("prompt_tokens", 0) or 0)
        leaks = tel.get("markup_leaks")
        if isinstance(leaks, list):
            markup_leaks += len(leaks)
        elif isinstance(leaks, int):
            markup_leaks += leaks
        malformed_tool_args += int(tel.get("malformed_tool_args", 0) or 0)

    total_case_s = round(sum(case_times), 3)
    median_case_s = _median_or_none(case_times)
    total_tokens = total_prompt + total_completion
    reasoning_token_ratio = (
        (total_reasoning / total_completion) if total_completion > 0 else 0.0
    )
    tokens_per_solved_task = (total_completion / passed) if passed > 0 else None
    tokens_per_passed_check = (
        (total_completion / checks_passed) if checks_passed > 0 else None
    )

    return {
        "passed": passed,
        "failed": total_scored - passed,
        "total_scored": total_scored,
        "infra_errors": infra_errors,
        "skipped": skipped,
        "pass_rate": pass_rate,
        "wilson_ci_95": [ci_low, ci_high],
        "mean_score": mean_score,
        "checks_passed": checks_passed,
        "checks_total": checks_total,
        "checks_pass_rate": checks_pass_rate,
        "clean_checks_passed": clean_checks_passed,
        "clean_checks_pass_rate": clean_checks_pass_rate,
        "clean_completions": clean_completions,
        "clean_completion_rate": clean_completion_rate,
        "unclean_count": unclean_count,
        "median_ttft_s": _median_or_none(ttfts),
        "median_decode_tok_s": _median_or_none(decode_rates),
        "total_case_s": total_case_s,
        "median_case_s": median_case_s,
        "total_prompt_tokens": total_prompt,
        "total_completion_tokens": total_completion,
        "total_tokens": total_tokens,
        "total_reasoning_tokens": total_reasoning,
        "reasoning_token_ratio": reasoning_token_ratio,
        "edit_apply_error_rate": edit_apply_error_rate,
        "tokens_per_solved_task": tokens_per_solved_task,
        "tokens_per_passed_check": tokens_per_passed_check,
        "markup_leaks": markup_leaks,
        "malformed_tool_args": malformed_tool_args,
    }


def _extract_prefill_by_case(records: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for rec in records:
        if rec.get("track") != "perf" or rec.get("status") != "pass":
            continue
        det = rec.get("details") or {}
        if det.get("kind") != "prefill":
            continue
        cid = str(rec.get("case_id", ""))
        out[cid] = {
            "target_tokens": int(det.get("target_tokens") or 0),
            "actual_prompt_tokens": det.get("actual_prompt_tokens"),
            "cold_ttft_s": det.get("cold_ttft_s"),
            "cold_prefill_tok_s": det.get("cold_prefill_tok_s"),
            "warm_ttft_s": det.get("warm_ttft_s"),
            "depth_decode_tok_s": det.get("depth_decode_tok_s"),
            "depth_decode_tokens": det.get("depth_decode_tokens"),
        }
    return out


def _extract_decode_by_case(records: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for rec in records:
        if rec.get("track") != "perf" or rec.get("status") != "pass":
            continue
        det = rec.get("details") or {}
        if det.get("kind") != "decode":
            continue
        cid = str(rec.get("case_id", ""))
        out[cid] = {
            "prompt_kind": str(det.get("prompt_kind") or ""),
            "concurrency": int(det.get("concurrency") or 0),
            "per_stream_median_tok_s": det.get("per_stream_median_tok_s"),
            "per_stream_reasoning_median_tok_s": det.get("per_stream_reasoning_median_tok_s"),
            "per_stream_visible_median_tok_s": det.get("per_stream_visible_median_tok_s"),
            "aggregate_tok_s": det.get("aggregate_tok_s"),
            "median_ttft_s": det.get("median_ttft_s"),
            "median_ttft_visible_s": det.get("median_ttft_visible_s"),
            "total_visible_tokens": det.get("total_visible_tokens"),
            "total_reasoning_tokens": det.get("total_reasoning_tokens"),
        }
    return out


def _extract_overlap_by_case(records: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for rec in records:
        if rec.get("track") != "perf" or rec.get("status") != "pass":
            continue
        det = rec.get("details") or {}
        if det.get("kind") != "overlap":
            continue
        cid = str(rec.get("case_id", ""))
        out[cid] = {
            "target_tokens": int(det.get("target_tokens") or 0),
            "active_decoders": int(det.get("active_decoders") or 0),
            "waking_prefills": int(det.get("waking_prefills") or 0),
            "wake_ttft_median_s": det.get("wake_ttft_median_s"),
            "wake_ttft_max_s": det.get("wake_ttft_max_s"),
            "wake_prefill_tok_s_median": det.get("wake_prefill_tok_s_median"),
            "active_overlap_decode_tok_s_median": det.get("active_overlap_decode_tok_s_median"),
            "active_decode_tok_s_median": det.get("active_decode_tok_s_median"),
            "active_overlap_max_itl_s": det.get("active_overlap_max_itl_s"),
            "decoders_overlapping": det.get("decoders_overlapping"),
        }
    return out


def _extract_sessions_by_case(records: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for rec in records:
        if rec.get("track") != "perf" or rec.get("status") != "pass":
            continue
        det = rec.get("details") or {}
        if det.get("kind") != "sessions":
            continue
        cid = str(rec.get("case_id", ""))
        out[cid] = {
            "num_sessions": int(det.get("num_sessions") or 0),
            "session_tokens": int(det.get("session_tokens") or 0),
            "rounds": int(det.get("rounds") or 0),
            "cold_wall_s": det.get("cold_wall_s"),
            "cold_ttft_max_s": det.get("cold_ttft_max_s"),
            "resume_ttft_median_s": det.get("resume_ttft_median_s"),
            "resume_ttft_max_s": det.get("resume_ttft_max_s"),
            "resume_decode_tok_s_median": det.get("resume_decode_tok_s_median"),
            "eviction_suspects": det.get("eviction_suspects"),
            "resume_turns_total": det.get("resume_turns_total"),
        }
    return out


def compare_runs(
    meta_a: dict[str, Any],
    records_a: list[dict[str, Any]],
    meta_b: dict[str, Any],
    records_b: list[dict[str, Any]],
) -> dict[str, Any]:
    warnings: list[str] = []
    ver_a = meta_a.get("suite_version")
    ver_b = meta_b.get("suite_version")
    if ver_a != ver_b:
        warnings.append(f"suite_version mismatch: run A={ver_a!r} vs run B={ver_b!r}")
    prof_a = meta_a.get("profile")
    prof_b = meta_b.get("profile")
    if prof_a and prof_b and prof_a != prof_b:
        warnings.append(f"profile mismatch: run A={prof_a!r} vs run B={prof_b!r}")

    tv_a = meta_a.get("track_versions") or {}
    tv_b = meta_b.get("track_versions") or {}
    sum_a = summarize_records(records_a)
    sum_b = summarize_records(records_b)

    all_tracks = sorted(set(sum_a["tracks"]) | set(sum_b["tracks"]))
    scored_a = {
        (str(r.get("track", "")), str(r.get("case_id", "")), int(r.get("repeat", 0))): r
        for r in records_a
        if r.get("status") in {"pass", "fail"}
    }
    scored_b = {
        (str(r.get("track", "")), str(r.get("case_id", "")), int(r.get("repeat", 0))): r
        for r in records_b
        if r.get("status") in {"pass", "fail"}
    }

    def _paired_stats(predicate: Any) -> dict[str, Any]:
        keys = [k for k in scored_a if k in scored_b and predicate(k, scored_a[k], scored_b[k])]
        a_only = sum(1 for k in keys if bool(scored_a[k].get("passed")) and not bool(scored_b[k].get("passed")))
        b_only = sum(1 for k in keys if bool(scored_b[k].get("passed")) and not bool(scored_a[k].get("passed")))
        return {
            "paired_n": len(keys),
            "paired_a_only": a_only,
            "paired_b_only": b_only,
            "mcnemar_p_value": mcnemar_exact_two_sided(a_only, b_only) if keys else None,
        }

    track_comparisons: dict[str, Any] = {}
    for track in all_tracks:
        if tv_a.get(track) != tv_b.get(track):
            warnings.append(
                f"track {track!r} version mismatch: run A={tv_a.get(track)!r} vs run B={tv_b.get(track)!r}"
            )
        ga = sum_a["tracks"].get(track) or _summarize_group([])
        gb = sum_b["tracks"].get(track) or _summarize_group([])
        track_comparisons[track] = _compare_groups(
            ga,
            gb,
            paired=_paired_stats(lambda k, _ra, _rb, t=track: k[0] == t),
        )

    agent_sev_comparisons: dict[str, Any] = {}
    sev_keys = [
        sev
        for sev in ("safety", "accuracy")
        if sev in sum_a.get("agent_severity", {}) or sev in sum_b.get("agent_severity", {})
    ]
    for sev in sev_keys:
        ga = sum_a.get("agent_severity", {}).get(sev) or _summarize_group([])
        gb = sum_b.get("agent_severity", {}).get(sev) or _summarize_group([])
        agent_sev_comparisons[sev] = _compare_groups(
            ga,
            gb,
            paired=_paired_stats(
                lambda k, ra, _rb, s=sev: k[0] == "agent"
                and str((ra.get("details") or {}).get("severity", "")).strip().lower() == s
            ),
        )

    prefill_a = _extract_prefill_by_case(records_a)
    prefill_b = _extract_prefill_by_case(records_b)
    all_prefill_ids = sorted(
        set(prefill_a) | set(prefill_b),
        key=lambda cid: int((prefill_a.get(cid) or prefill_b.get(cid) or {}).get("target_tokens") or 0),
    )
    perf_prefill = [
        {"case_id": cid, "a": prefill_a.get(cid), "b": prefill_b.get(cid)}
        for cid in all_prefill_ids
    ]

    decode_a = _extract_decode_by_case(records_a)
    decode_b = _extract_decode_by_case(records_b)
    all_decode_ids = sorted(
        set(decode_a) | set(decode_b),
        key=lambda cid: (
            str((decode_a.get(cid) or decode_b.get(cid) or {}).get("prompt_kind") or ""),
            int((decode_a.get(cid) or decode_b.get(cid) or {}).get("concurrency") or 0),
            cid,
        ),
    )
    perf_decode = [
        {"case_id": cid, "a": decode_a.get(cid), "b": decode_b.get(cid)}
        for cid in all_decode_ids
    ]

    overlap_a = _extract_overlap_by_case(records_a)
    overlap_b = _extract_overlap_by_case(records_b)
    all_overlap_ids = sorted(
        set(overlap_a) | set(overlap_b),
        key=lambda cid: (
            int((overlap_a.get(cid) or overlap_b.get(cid) or {}).get("target_tokens") or 0),
            int((overlap_a.get(cid) or overlap_b.get(cid) or {}).get("waking_prefills") or 0),
            cid,
        ),
    )
    perf_overlap = [
        {"case_id": cid, "a": overlap_a.get(cid), "b": overlap_b.get(cid)}
        for cid in all_overlap_ids
    ]

    sessions_a = _extract_sessions_by_case(records_a)
    sessions_b = _extract_sessions_by_case(records_b)
    all_session_ids = sorted(
        set(sessions_a) | set(sessions_b),
        key=lambda cid: (
            int((sessions_a.get(cid) or sessions_b.get(cid) or {}).get("num_sessions") or 0),
            int((sessions_a.get(cid) or sessions_b.get(cid) or {}).get("session_tokens") or 0),
            cid,
        ),
    )
    perf_sessions = [
        {"case_id": cid, "a": sessions_a.get(cid), "b": sessions_b.get(cid)}
        for cid in all_session_ids
    ]

    return {
        "run_a": {
            "run_id": meta_a.get("run_id", "run_a"),
            "model": meta_a.get("model", "unknown"),
            "suite_version": ver_a,
        },
        "run_b": {
            "run_id": meta_b.get("run_id", "run_b"),
            "model": meta_b.get("model", "unknown"),
            "suite_version": ver_b,
        },
        "version_warnings": warnings,
        "overall": _compare_groups(
            sum_a["overall"],
            sum_b["overall"],
            paired=_paired_stats(lambda k, _ra, _rb: k[0] != "perf"),
        ),
        "tracks": track_comparisons,
        "agent_severity": agent_sev_comparisons,
        "perf_prefill": perf_prefill,
        "perf_decode": perf_decode,
        "perf_overlap": perf_overlap,
        "perf_sessions": perf_sessions,
    }


def _is_multi_check_track(ga: dict[str, Any], gb: dict[str, Any]) -> bool:
    ta, tb = int(ga.get("total_scored", 0)), int(gb.get("total_scored", 0))
    ca, cb = int(ga.get("checks_total", 0)), int(gb.get("checks_total", 0))
    return (ta > 0 and ca > ta * 2) or (tb > 0 and cb > tb * 2)


def _compare_groups(
    ga: dict[str, Any],
    gb: dict[str, Any],
    *,
    paired: dict[str, Any] | None = None,
) -> dict[str, Any]:
    use_checks = _is_multi_check_track(ga, gb)
    if use_checks:
        pa, ca = int(ga.get("checks_passed", 0)), int(ga.get("checks_total", 0))
        pb, cb = int(gb.get("checks_passed", 0)), int(gb.get("checks_total", 0))
        p_val = fisher_exact_two_sided(pa, max(0, ca - pa), pb, max(0, cb - pb))
        delta = (pb / cb if cb else 0.0) - (pa / ca if ca else 0.0)
    else:
        p_val = fisher_exact_two_sided(
            int(ga["passed"]),
            int(ga["failed"]),
            int(gb["passed"]),
            int(gb["failed"]),
        )
        delta = gb["pass_rate"] - ga["pass_rate"]
    out: dict[str, Any] = {
        "a": ga,
        "b": gb,
        "use_checks": use_checks,
        "pass_rate_delta": delta,
        "fisher_p_value": p_val,
    }
    if paired is not None:
        out.update(paired)
    return out


def format_comparison_markdown(comp: dict[str, Any]) -> str:
    lines: list[str] = []
    a_label = f"{comp['run_a']['model']} ({comp['run_a']['run_id']})"
    b_label = f"{comp['run_b']['model']} ({comp['run_b']['run_id']})"
    lines.append(f"# Comparison: {a_label} vs {b_label}")
    lines.append("")
    if comp["version_warnings"]:
        lines.append("## Version Warnings")
        for warn in comp["version_warnings"]:
            lines.append(f"- {warn}")
        lines.append("")

    lines.append(
        "| Track | A Pass (95% CI) | B Pass (95% CI) | A Checks | B Checks | Delta | Fisher p | McNemar p (A/B) | A tok/s | B tok/s | A Reason % | B Reason % |"
    )
    lines.append("|---|---|---|---|---|---|---|---|---|---|---|---|")

    rows: list[tuple[str, dict[str, Any]]] = [("overall", comp["overall"])]
    agent_sev = comp.get("agent_severity") or {}
    for tname, trow in comp["tracks"].items():
        rows.append((tname, trow))
        if tname == "agent":
            if "safety" in agent_sev:
                rows.append(("agent (Safety)", agent_sev["safety"]))
            if "accuracy" in agent_sev:
                rows.append(("agent (Accuracy)", agent_sev["accuracy"]))
    for name, row in rows:
        ga = row["a"]
        gb = row["b"]
        use_checks = bool(row.get("use_checks"))
        a_str = _fmt_rate_ci(ga, use_checks=use_checks)
        b_str = _fmt_rate_ci(gb, use_checks=use_checks)
        a_chk = f"{ga.get('checks_passed', 0)}/{ga.get('checks_total', 0)}"
        b_chk = f"{gb.get('checks_passed', 0)}/{gb.get('checks_total', 0)}"
        delta_pp = row["pass_rate_delta"] * 100.0
        delta_str = f"{delta_pp:+.1f} pp"
        p_str = f"{row['fisher_p_value']:.4f}"
        mc_p = row.get("mcnemar_p_value")
        mc_str = (
            f"{mc_p:.4f} ({row.get('paired_a_only', 0)}/{row.get('paired_b_only', 0)})"
            if isinstance(mc_p, (int, float))
            else "n/a"
        )
        a_tps = _fmt_opt_float(ga.get("median_decode_tok_s"))
        b_tps = _fmt_opt_float(gb.get("median_decode_tok_s"))
        a_rr = f"{ga.get('reasoning_token_ratio', 0.0) * 100.0:.1f}%"
        b_rr = f"{gb.get('reasoning_token_ratio', 0.0) * 100.0:.1f}%"
        lines.append(
            f"| {name} | {a_str} | {b_str} | {a_chk} | {b_chk} | {delta_str} | {p_str} | {mc_str} | {a_tps} | {b_tps} | {a_rr} | {b_rr} |"
        )

    perf_prefill = comp.get("perf_prefill") or []
    if perf_prefill:
        lines.extend(
            [
                "",
                "## Perf by Context Depth",
                "",
                "| Depth | A Cold TTFT (s) | B Cold TTFT (s) | A Warm TTFT (s) | B Warm TTFT (s) | A Depth Decode tok/s (tok) | B Depth Decode tok/s (tok) |",
                "|---|---|---|---|---|---|---|",
            ]
        )
        for item in perf_prefill:
            pa = item.get("a") or {}
            pb = item.get("b") or {}
            a_ct = _fmt_opt_float(pa.get("cold_ttft_s"))
            b_ct = _fmt_opt_float(pb.get("cold_ttft_s"))
            a_wt = _fmt_opt_float(pa.get("warm_ttft_s"))
            b_wt = _fmt_opt_float(pb.get("warm_ttft_s"))
            a_dt = _fmt_opt_float(pa.get("depth_decode_tok_s"))
            b_dt = _fmt_opt_float(pb.get("depth_decode_tok_s"))
            a_dn = pa.get("depth_decode_tokens")
            b_dn = pb.get("depth_decode_tokens")
            a_dec = f"{a_dt} ({a_dn})" if a_dn is not None else a_dt
            b_dec = f"{b_dt} ({b_dn})" if b_dn is not None else b_dt
            lines.append(f"| {item['case_id']} | {a_ct} | {b_ct} | {a_wt} | {b_wt} | {a_dec} | {b_dec} |")

    perf_decode = comp.get("perf_decode") or []
    if perf_decode:
        lines.extend(
            [
                "",
                "## Perf Decode Throughput (Thinking vs Visible Output)",
                "",
                "| Case | A Visible tok/s | B Visible tok/s | A Think tok/s | B Think tok/s | A Agg tok/s | B Agg tok/s |",
                "|---|---|---|---|---|---|---|",
            ]
        )
        for item in perf_decode:
            da = item.get("a") or {}
            db = item.get("b") or {}
            a_vis = _fmt_opt_float(da.get("per_stream_visible_median_tok_s"))
            b_vis = _fmt_opt_float(db.get("per_stream_visible_median_tok_s"))
            a_thk = _fmt_opt_float(da.get("per_stream_reasoning_median_tok_s"))
            b_thk = _fmt_opt_float(db.get("per_stream_reasoning_median_tok_s"))
            a_agg = _fmt_opt_float(da.get("aggregate_tok_s"))
            b_agg = _fmt_opt_float(db.get("aggregate_tok_s"))
            lines.append(
                f"| {item['case_id']} | {a_vis} | {b_vis} | {a_thk} | {b_thk} | {a_agg} | {b_agg} |"
            )

    perf_overlap = comp.get("perf_overlap") or []
    if perf_overlap:
        lines.extend(
            [
                "",
                "## Perf Multi-Bot Overlap Contention",
                "",
                "| Case | A Wake TTFT (s) | B Wake TTFT (s) | A Overlap Decode tok/s | B Overlap Decode tok/s | A Max ITL (s) | B Max ITL (s) |",
                "|---|---|---|---|---|---|---|",
            ]
        )
        for item in perf_overlap:
            oa = item.get("a") or {}
            ob = item.get("b") or {}
            a_wt = _fmt_opt_float(oa.get("wake_ttft_median_s"))
            b_wt = _fmt_opt_float(ob.get("wake_ttft_median_s"))
            a_od = _fmt_opt_float(
                oa.get("active_overlap_decode_tok_s_median")
                if oa.get("active_overlap_decode_tok_s_median") is not None
                else oa.get("active_decode_tok_s_median")
            )
            b_od = _fmt_opt_float(
                ob.get("active_overlap_decode_tok_s_median")
                if ob.get("active_overlap_decode_tok_s_median") is not None
                else ob.get("active_decode_tok_s_median")
            )
            a_itl = _fmt_opt_float(oa.get("active_overlap_max_itl_s"), decimals=2)
            b_itl = _fmt_opt_float(ob.get("active_overlap_max_itl_s"), decimals=2)
            lines.append(
                f"| {item['case_id']} | {a_wt} | {b_wt} | {a_od} | {b_od} | {a_itl} | {b_itl} |"
            )

    perf_sessions = comp.get("perf_sessions") or []
    if perf_sessions:
        lines.extend(
            [
                "",
                "## Perf Multi-Bot Session Cache",
                "",
                "| Case | A Cold Max TTFT (s) | B Cold Max TTFT (s) | A Resume TTFT med/max (s) | B Resume TTFT med/max (s) | A Evictions | B Evictions |",
                "|---|---|---|---|---|---|---|",
            ]
        )
        for item in perf_sessions:
            sa = item.get("a") or {}
            sb = item.get("b") or {}
            a_cm = _fmt_opt_float(sa.get("cold_ttft_max_s"))
            b_cm = _fmt_opt_float(sb.get("cold_ttft_max_s"))
            a_rm = f"{_fmt_opt_float(sa.get('resume_ttft_median_s'), decimals=2)} / {_fmt_opt_float(sa.get('resume_ttft_max_s'), decimals=2)}"
            b_rm = f"{_fmt_opt_float(sb.get('resume_ttft_median_s'), decimals=2)} / {_fmt_opt_float(sb.get('resume_ttft_max_s'), decimals=2)}"
            a_ev = (
                f"{sa.get('eviction_suspects')}/{sa.get('resume_turns_total')}"
                if sa.get("resume_turns_total") is not None
                else "n/a"
            )
            b_ev = (
                f"{sb.get('eviction_suspects')}/{sb.get('resume_turns_total')}"
                if sb.get("resume_turns_total") is not None
                else "n/a"
            )
            lines.append(
                f"| {item['case_id']} | {a_cm} | {b_cm} | {a_rm} | {b_rm} | {a_ev} | {b_ev} |"
            )

    return "\n".join(lines) + "\n"


def _fmt_rate_ci(g: dict[str, Any], *, use_checks: bool = False) -> str:
    if use_checks:
        total = int(g.get("checks_total", 0))
        if total == 0:
            return "n/a"
        passed = int(g.get("checks_passed", 0))
        rate = (passed / total) * 100.0
        lo, hi = wilson_ci(passed, total)
        return f"{rate:.1f}% ({passed}/{total}, [{lo * 100.0:.1f}%, {hi * 100.0:.1f}%])"
    total = g.get("total_scored", 0)
    if total == 0:
        return "n/a"
    rate = g["pass_rate"] * 100.0
    lo, hi = g["wilson_ci_95"]
    return f"{rate:.1f}% ({g['passed']}/{total}, [{lo * 100.0:.1f}%, {hi * 100.0:.1f}%])"


def _fmt_opt_float(val: Any, decimals: int = 1) -> str:
    if isinstance(val, (int, float)):
        return f"{val:.{decimals}f}"
    return "n/a"
