from __future__ import annotations

import math

from stackbench.stats import (
    compare_runs,
    fisher_exact_two_sided,
    format_comparison_markdown,
    summarize_records,
    wilson_ci,
)


def test_wilson_ci_bounds() -> None:
    assert wilson_ci(0, 0) == (0.0, 0.0)
    lo, hi = wilson_ci(8, 10)
    assert math.isclose(lo, 0.4902, abs_tol=1e-3)
    assert math.isclose(hi, 0.9433, abs_tol=1e-3)

    lo0, hi0 = wilson_ci(0, 20)
    assert lo0 == 0.0 and 0.15 < hi0 < 0.18
    lo1, hi1 = wilson_ci(20, 20)
    assert hi1 == 1.0 and 0.82 < lo1 < 0.85


def test_fisher_exact_two_sided() -> None:
    p = fisher_exact_two_sided(1, 9, 11, 3)
    assert math.isclose(p, 0.0027594561852200836, rel_tol=1e-6)
    assert math.isclose(fisher_exact_two_sided(5, 5, 5, 5), 1.0, rel_tol=1e-9)
    assert fisher_exact_two_sided(0, 0, 0, 0) == 1.0


def test_summarize_separates_infra_errors_and_computes_efficiency() -> None:
    records = [
        {
            "track": "agent",
            "case_id": "c1",
            "repeat": 0,
            "status": "pass",
            "passed": True,
            "score": 1.0,
            "checks_passed": 3,
            "checks_total": 3,
            "edit_apply_errors": 1,
            "edit_apply_attempts": 4,
            "telemetry": {
                "ttft_s": 0.2,
                "total_s": 12.5,
                "decode_tok_s": 50.0,
                "prompt_tokens": 500,
                "completion_tokens": 200,
                "reasoning_tokens": 100,
            },
        },
        {
            "track": "agent",
            "case_id": "c2",
            "repeat": 0,
            "status": "fail",
            "passed": False,
            "score": 0.5,
            "checks_passed": 1,
            "checks_total": 2,
            "edit_apply_errors": 1,
            "edit_apply_attempts": 1,
            "telemetry": {
                "ttft_s": 0.4,
                "total_s": 27.5,
                "decode_tok_s": 40.0,
                "prompt_tokens": 600,
                "completion_tokens": 300,
                "reasoning_tokens": 150,
            },
        },
        {
            "track": "agent",
            "case_id": "c3",
            "repeat": 0,
            "status": "infra_error",
            "passed": False,
            "score": 0.0,
            "telemetry": {},
        },
    ]
    summary = summarize_records(records)
    ov = summary["overall"]
    assert ov["passed"] == 1
    assert ov["total_scored"] == 2
    assert ov["infra_errors"] == 1
    assert math.isclose(ov["pass_rate"], 0.5)
    assert math.isclose(ov["reasoning_token_ratio"], 0.5)
    assert math.isclose(ov["edit_apply_error_rate"], 0.4)
    assert math.isclose(ov["tokens_per_solved_task"], 500.0)
    assert math.isclose(ov["tokens_per_passed_check"], 125.0)
    assert math.isclose(ov["median_ttft_s"], 0.3)
    assert math.isclose(ov["median_decode_tok_s"], 45.0)
    assert math.isclose(ov["total_case_s"], 40.0)
    assert math.isclose(ov["median_case_s"], 20.0)
    assert ov["total_tokens"] == 1600


def test_compare_runs_warns_on_version_mismatch() -> None:
    meta_a = {
        "run_id": "a",
        "model": "m1",
        "suite_version": "0.1.0-dev",
        "track_versions": {"agent": "1.0.0"},
    }
    meta_b = {
        "run_id": "b",
        "model": "m2",
        "suite_version": "1.0.0",
        "track_versions": {"agent": "1.1.0"},
    }
    rec_a = [{"track": "agent", "status": "pass", "passed": True, "score": 1.0, "telemetry": {}}] * 8 + [
        {"track": "agent", "status": "fail", "passed": False, "score": 0.0, "telemetry": {}}
    ] * 2
    rec_b = [{"track": "agent", "status": "pass", "passed": True, "score": 1.0, "telemetry": {}}] * 2 + [
        {"track": "agent", "status": "fail", "passed": False, "score": 0.0, "telemetry": {}}
    ] * 8

    comp = compare_runs(meta_a, rec_a, meta_b, rec_b)
    assert len(comp["version_warnings"]) == 2
    assert comp["overall"]["fisher_p_value"] < 0.05
    md = format_comparison_markdown(comp)
    assert "Version Warnings" in md
    assert "overall" in md


def test_compare_runs_includes_overlap_and_sessions_tables() -> None:
    meta_a = {"run_id": "a", "model": "m1", "suite_version": "0.3.0", "track_versions": {"perf": "2.0.0"}}
    meta_b = {"run_id": "b", "model": "m2", "suite_version": "0.3.0", "track_versions": {"perf": "2.0.0"}}
    rec_a = [
        {
            "track": "perf",
            "case_id": "bot_overlap_32k_2active_1wake",
            "status": "pass",
            "passed": True,
            "score": 1.0,
            "telemetry": {"ttft_s": 55.0, "decode_tok_s": 24.0},
            "details": {
                "kind": "overlap",
                "target_tokens": 32768,
                "active_decoders": 2,
                "waking_prefills": 1,
                "wake_ttft_median_s": 55.0,
                "wake_ttft_max_s": 55.0,
                "active_overlap_decode_tok_s_median": 24.0,
                "active_overlap_max_itl_s": 0.25,
            },
        },
        {
            "track": "perf",
            "case_id": "bot_sessions_4x32k",
            "status": "pass",
            "passed": True,
            "score": 1.0,
            "telemetry": {"ttft_s": 0.3, "decode_tok_s": 35.0},
            "details": {
                "kind": "sessions",
                "num_sessions": 4,
                "session_tokens": 32768,
                "rounds": 3,
                "cold_wall_s": 60.0,
                "cold_ttft_max_s": 58.0,
                "resume_ttft_median_s": 0.30,
                "resume_ttft_max_s": 34.0,
                "eviction_suspects": 2,
                "resume_turns_total": 8,
            },
        },
    ]
    rec_b = [
        {
            "track": "perf",
            "case_id": "bot_overlap_32k_2active_1wake",
            "status": "pass",
            "passed": True,
            "score": 1.0,
            "telemetry": {"ttft_s": 8.2, "decode_tok_s": 41.0},
            "details": {
                "kind": "overlap",
                "target_tokens": 32768,
                "active_decoders": 2,
                "waking_prefills": 1,
                "wake_ttft_median_s": 8.2,
                "wake_ttft_max_s": 8.2,
                "active_overlap_decode_tok_s_median": 41.0,
                "active_overlap_max_itl_s": 0.12,
            },
        },
        {
            "track": "perf",
            "case_id": "bot_sessions_4x32k",
            "status": "pass",
            "passed": True,
            "score": 1.0,
            "telemetry": {"ttft_s": 0.2, "decode_tok_s": 40.0},
            "details": {
                "kind": "sessions",
                "num_sessions": 4,
                "session_tokens": 32768,
                "rounds": 3,
                "cold_wall_s": 30.0,
                "cold_ttft_max_s": 28.0,
                "resume_ttft_median_s": 0.20,
                "resume_ttft_max_s": 0.40,
                "eviction_suspects": 0,
                "resume_turns_total": 8,
            },
        },
    ]
    comp = compare_runs(meta_a, rec_a, meta_b, rec_b)
    assert len(comp["perf_overlap"]) == 1
    assert len(comp["perf_sessions"]) == 1
    md = format_comparison_markdown(comp)
    assert "Perf Multi-Bot Overlap Contention" in md
    assert "bot_overlap_32k_2active_1wake" in md
    assert "Perf Multi-Bot Session Cache" in md
    assert "2/8" in md
    assert "0/8" in md


def test_clean_check_gating_capability_pillars_and_shared_cases() -> None:
    from stackbench.stats import filter_shared_case_records

    rec_a = [
        {
            "track": "reso_pipeline",
            "case_id": "isolated_m6",
            "status": "fail",
            "passed": False,
            "completed_cleanly": False,
            "stop_reason": "step_budget_exceeded",
            "checks_passed": 10,
            "checks_total": 10,
            "telemetry": {},
        },
        {
            "track": "structured",
            "case_id": "audit",
            "status": "pass",
            "passed": True,
            "completed_cleanly": True,
            "checks_passed": 1,
            "checks_total": 1,
            "telemetry": {},
        },
        {
            "track": "vision",
            "case_id": "cua1",
            "status": "pass",
            "passed": True,
            "completed_cleanly": True,
            "checks_passed": 1,
            "checks_total": 1,
            "telemetry": {},
        },
        {
            "track": "anchor",
            "case_id": "extra_only_in_a",
            "status": "pass",
            "passed": True,
            "completed_cleanly": True,
            "checks_passed": 20,
            "checks_total": 20,
            "telemetry": {},
        },
    ]
    rec_b = [
        {
            "track": "reso_pipeline",
            "case_id": "isolated_m6",
            "status": "pass",
            "passed": True,
            "completed_cleanly": True,
            "checks_passed": 10,
            "checks_total": 10,
            "telemetry": {},
        },
        {
            "track": "structured",
            "case_id": "audit",
            "status": "pass",
            "passed": True,
            "completed_cleanly": True,
            "checks_passed": 1,
            "checks_total": 1,
            "telemetry": {},
        },
        {
            "track": "vision",
            "case_id": "cua1",
            "status": "fail",
            "passed": False,
            "completed_cleanly": True,
            "checks_passed": 0,
            "checks_total": 1,
            "telemetry": {},
        },
    ]

    sum_a = summarize_records(rec_a)
    # Non-clean stops retain earned checks in pillar score_pct while strict clean_score_pct tracks clean-only rate.
    assert sum_a["tracks"]["reso_pipeline"]["checks_passed"] == 10
    assert sum_a["tracks"]["reso_pipeline"]["clean_checks_passed"] == 0
    assert sum_a["tracks"]["reso_pipeline"]["unclean_count"] == 1
    assert sum_a["pillars"]["coding"]["score_pct"] == 100.0
    assert sum_a["pillars"]["coding"]["clean_score_pct"] == 50.0
    assert sum_a["pillars"]["coding"]["clean_completion_rate"] == 0.5
    assert len(sum_a["pillars"]["coding"]["wilson_ci_95"]) == 2
    assert sum_a["pillars"]["data_ctx"]["score_pct"] == 100.0
    assert sum_a["pillars"]["vision_gui"]["score_pct"] == 100.0

    filtered, smeta = filter_shared_case_records([rec_a, rec_b])
    assert smeta == {
        "shared_cases": 3,
        "union_cases": 4,
        "shared_checks": 12,
        "union_checks": 32,
        "mismatched": True,
    }
    sum_a_shared = summarize_records(filtered[0])
    sum_b_shared = summarize_records(filtered[1])
    assert sum_a_shared["pillars"]["coding"]["score_pct"] == 100.0
    assert sum_a_shared["pillars"]["coding"]["clean_score_pct"] == 0.0
    assert sum_b_shared["pillars"]["coding"]["score_pct"] == 100.0
    assert sum_b_shared["composites"]["text_code_pct"] == 100.0
    assert sum_a_shared["composites"]["text_code_pct"] == 100.0


def test_paired_mcnemar_exact_in_compare_runs() -> None:
    from stackbench.stats import mcnemar_exact_two_sided

    # 8 discordant wins for A, 0 for B -> exact binomial 2 * (0.5 ** 8) = 0.0078125
    assert math.isclose(mcnemar_exact_two_sided(8, 0), 0.0078125)
    assert math.isclose(mcnemar_exact_two_sided(0, 0), 1.0)

    meta = {"run_id": "r", "model": "m", "suite_version": "0.3.0", "track_versions": {"agent": "3.1.0"}}
    # 10 shared passes, 10 shared fails, 8 A-only passes -> Fisher is ~0.075 (not sig), paired McNemar is 0.0078!
    rec_a = [
        {"track": "agent", "case_id": f"c{i}", "repeat": 0, "status": "pass" if i < 18 else "fail", "passed": i < 18, "score": 1.0 if i < 18 else 0.0, "checks_passed": 1 if i < 18 else 0, "checks_total": 1, "telemetry": {}}
        for i in range(28)
    ]
    rec_b = [
        {"track": "agent", "case_id": f"c{i}", "repeat": 0, "status": "pass" if i < 10 else "fail", "passed": i < 10, "score": 1.0 if i < 10 else 0.0, "checks_passed": 1 if i < 10 else 0, "checks_total": 1, "telemetry": {}}
        for i in range(28)
    ]
    comp = compare_runs(meta, rec_a, meta, rec_b)
    row = comp["tracks"]["agent"]
    assert row["paired_n"] == 28
    assert row["paired_a_only"] == 8
    assert row["paired_b_only"] == 0
    assert row["mcnemar_p_value"] < 0.01
    md = format_comparison_markdown(comp)
    assert "McNemar p (A/B)" in md
    assert "0.0078 (8/0)" in md


def test_task_depth_weighted_composite_and_custom_weights() -> None:
    from stackbench.stats import TASK_DEPTH_WEIGHTS, compute_weighted_track_score

    # Verify canonical 8 default v0.4 tracks sum to 100.
    default_v04 = [
        "terminal_bench",
        "anchor",
        "webarena",
        "longbench_v2",
        "bfcl",
        "agentdojo",
        "image_reading",
        "gui_grounding",
    ]
    assert sum(TASK_DEPTH_WEIGHTS[t] for t in default_v04) == 100.0

    records = [
        {"track": "terminal_bench", "case_id": "t1", "status": "pass", "passed": True, "checks_passed": 10, "checks_total": 10, "telemetry": {}},
        {"track": "anchor", "case_id": "a1", "status": "pass", "passed": True, "checks_passed": 10, "checks_total": 10, "telemetry": {}},
        {"track": "gui_grounding", "case_id": "g1", "status": "fail", "passed": False, "checks_passed": 0, "checks_total": 10, "telemetry": {}},
    ]
    summary = summarize_records(records)
    # Weights: terminal_bench=20 (100%), anchor=20 (100%), gui_grounding=5 (0%) -> 40/45 = 88.89%
    assert math.isclose(summary["composites"]["task_depth_pct"], 88.89, abs_tol=1e-2)
    # Custom weight zeroing out gui_grounding yields 100.0%
    custom = compute_weighted_track_score(
        summary["tracks"],
        weights={"terminal_bench": 1.0, "anchor": 1.0, "gui_grounding": 0.0},
    )
    assert custom == 100.0
