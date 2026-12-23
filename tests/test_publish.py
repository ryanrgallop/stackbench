from __future__ import annotations

import csv
import io
import json
from pathlib import Path

from stackbench.cli import main as cli_main
from stackbench.publish import build_publish_bundle, write_publish_bundle
from stackbench.schema import find_leak_violations, redact_base_url, sanitize_text


def _write_fake_run(run_dir: Path, run_id: str, model: str, passed_count: int) -> None:
    run_dir.mkdir(parents=True, exist_ok=True)
    # Intentionally inject synthetic private values to confirm sanitizer strips them.
    dirty_host = "box." + "ts" + ".net"
    dirty_path = "/" + "Users" + "/alice/weights"
    dirty_ip = "192." + "168.1.42"
    meta = {
        "run_id": run_id,
        "model": model,
        "suite_version": "0.1.0-dev",
        "track_versions": {"agent": "1.0.0", "perf": "1.0.0"},
        "hardware_profile": f"4x GB10 TP=4 ({dirty_host})",
        "engine": "vllm",
        "weights": dirty_path,
        "quant": f"fp8@{dirty_ip}",
    }
    (run_dir / "meta.json").write_text(json.dumps(meta), encoding="utf-8")

    rows = []
    for i in range(4):
        ok = i < passed_count
        rows.append(
            {
                "track": "agent",
                "case_id": f"case_{i}",
                "repeat": 0,
                "status": "pass" if ok else "fail",
                "passed": ok,
                "score": 1.0 if ok else 0.0,
                "checks_passed": 1 if ok else 0,
                "checks_total": 1,
                "telemetry": {
                    "ttft_s": 0.25,
                    "total_s": 10.0 + i * 5.0,
                    "decode_tok_s": 42.0,
                    "prompt_tokens": 400,
                    "completion_tokens": 120,
                    "reasoning_tokens": 30,
                },
            }
        )
    rows.append(
        {
            "track": "perf",
            "case_id": "prefill_8k",
            "repeat": 0,
            "status": "pass",
            "passed": True,
            "score": 1.0,
            "telemetry": {"ttft_s": 0.5, "decode_tok_s": 80.0, "completion_tokens": 8},
            "details": {
                "kind": "prefill",
                "target_tokens": 8192,
                "actual_prompt_tokens": 8192,
                "cold_ttft_s": 0.5,
                "cold_prefill_tok_s": 16384.0,
                "warm_ttft_s": 0.1,
                "cache_speedup": 5.0,
                "depth_decode_tok_s": 74.5,
                "depth_decode_tokens": 256,
                "depth_decode_ttft_s": 0.12,
            },
        }
    )
    rows.append(
        {
            "track": "perf",
            "case_id": "bot_overlap_32k_2active_1wake",
            "repeat": 0,
            "status": "pass",
            "passed": True,
            "score": 1.0,
            "telemetry": {"ttft_s": 12.4, "decode_tok_s": 34.5, "max_itl_s": 0.22},
            "details": {
                "kind": "overlap",
                "target_tokens": 32768,
                "actual_prefill_prompt_tokens": 32700,
                "active_decoders": 2,
                "waking_prefills": 1,
                "wake_ttft_median_s": 12.4,
                "wake_ttft_max_s": 12.4,
                "wake_prefill_tok_s_median": 2637.0,
                "active_decode_tok_s_median": 55.0,
                "active_overlap_decode_tok_s_median": 34.5,
                "active_overlap_max_itl_s": 0.22,
                "decoders_overlapping": 2,
            },
        }
    )
    rows.append(
        {
            "track": "perf",
            "case_id": "bot_sessions_4x32k",
            "repeat": 0,
            "status": "pass",
            "passed": True,
            "score": 1.0,
            "telemetry": {"ttft_s": 0.25, "decode_tok_s": 38.0},
            "details": {
                "kind": "sessions",
                "num_sessions": 4,
                "session_tokens": 32768,
                "rounds": 3,
                "total_active_prompt_tokens": 131072,
                "cold_wall_s": 45.0,
                "cold_ttft_max_s": 42.0,
                "resume_wall_s_median": 4.2,
                "resume_ttft_median_s": 0.25,
                "resume_ttft_max_s": 0.45,
                "resume_decode_tok_s_median": 38.0,
                "eviction_suspects": 0,
                "resume_turns_total": 8,
            },
        }
    )
    (run_dir / "results.jsonl").write_text(
        "\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8"
    )


def test_sanitizer_strips_private_metadata() -> None:
    dirty = (
        "url=http://" + "192." + "168.1.9:8000/v1 "
        "host=node." + "ts" + ".net "
        "path=/" + "Users" + "/demo/model "
        "tok=" + "sk" + "-1234567890abcdef1234"
    )
    cleaned = sanitize_text(dirty)
    assert find_leak_violations(cleaned) == []
    assert redact_base_url("http://localhost:8000/v1") == "localhost"
    assert redact_base_url("http://" + "10." + "0.0.5:8000/v1") == "private-endpoint"


def test_publish_bundle_and_cli(tmp_path: Path, capsys) -> None:
    run_a = tmp_path / "run_a"
    run_b = tmp_path / "run_b"
    _write_fake_run(run_a, "run_a", "model-a", passed_count=4)
    _write_fake_run(run_b, "run_b", "model-b", passed_count=2)

    bundle = build_publish_bundle([run_a, run_b])
    assert find_leak_violations(bundle["markdown"]) == []
    assert find_leak_violations(bundle["csv"]) == []
    assert find_leak_violations(bundle["charts_json"]) == []
    assert find_leak_violations(bundle["report_html"]) == []
    assert "StackBench Report" in bundle["report_html"]
    assert "4-Pillar Avg" in bundle["report_html"]
    assert "Tune Tracks" in bundle["report_html"]
    assert "Overview" in bundle["report_html"]
    assert "Tradeoffs" in bundle["report_html"]
    assert "Model Weights" in bundle["report_html"]
    assert "Case Time" in bundle["report_html"]
    assert "Comp Tokens" in bundle["report_html"]
    assert "Total Tokens" in bundle["report_html"]
    assert bundle["charts"]["runs"][0]["overall"]["total_case_s"] == 70.0
    assert bundle["charts"]["runs"][0]["overall"]["median_case_s"] == 17.5
    assert bundle["charts"]["runs"][0]["overall"]["total_tokens"] == 2080
    assert bundle["report_data"]["runs"][0]["case_times_by_track"]["agent"] == [10.0, 15.0, 20.0, 25.0]
    assert "Task-Depth" in bundle["markdown"]
    assert "task_depth_weights" in bundle["charts"]
    assert "Capability Pillars (Clean Checks)" in bundle["markdown"]
    assert "model-a" in bundle["markdown"]
    assert len(bundle["charts"]["runs"]) == 2
    assert bundle["charts"]["runs"][0]["perf"]["prefill"][0]["cache_speedup"] == 5.0
    assert bundle["charts"]["runs"][0]["perf"]["prefill"][0]["depth_decode_tok_s"] == 74.5
    assert bundle["charts"]["runs"][0]["perf"]["prefill"][0]["depth_decode_tokens"] == 256
    assert "Perf by Context Depth" in bundle["markdown"]
    assert "74.5" in bundle["markdown"]
    assert "Perf Multi-Bot Overlap Contention" in bundle["markdown"]
    assert "bot_overlap_32k_2active_1wake" in bundle["markdown"]
    assert "Perf Multi-Bot Session Cache" in bundle["markdown"]
    assert "bot_sessions_4x32k" in bundle["markdown"]
    assert bundle["charts"]["runs"][0]["perf"]["overlap"][0]["active_overlap_decode_tok_s_median"] == 34.5
    assert bundle["charts"]["runs"][0]["perf"]["sessions"][0]["eviction_suspects"] == 0

    rows = list(csv.DictReader(io.StringIO(bundle["csv"])))
    assert any(r["track"] == "overall" and r["model"] == "model-a" for r in rows)

    pub_dir = tmp_path / "published"
    paths = write_publish_bundle([run_a, run_b], pub_dir)
    assert paths["markdown"].is_file()
    assert paths["csv"].is_file()
    assert paths["charts"].is_file()
    assert paths["report"].is_file()
    assert find_leak_violations(paths["report"].read_text(encoding="utf-8")) == []

    assert cli_main(["list", "--json"]) == 0
    list_out = json.loads(capsys.readouterr().out)
    assert "perf" in list_out["tracks"]

    assert cli_main(["compare", str(run_a), str(run_b), "--format", "json"]) == 0
    cmp_out = json.loads(capsys.readouterr().out)
    assert cmp_out["overall"]["a"]["passed"] == 4
    assert cmp_out["overall"]["b"]["passed"] == 2

    assert cli_main(["anchor", "check"]) == 0
    anc_out = json.loads(capsys.readouterr().out)
    assert "available" in anc_out
