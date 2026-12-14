from __future__ import annotations

import json

import httpx

from stackbench.agents.chat_loop import ChatTranscript, RecordedToolCall, TurnRecord
from stackbench.client import OpenAICompatClient
from stackbench.packs import RunContext
from stackbench.tracks.longctx.cases import (
    LongCtxProbeCase,
    build_longctx_cases,
    grade_buried_prompt_injection,
    grade_casual_state_overrides,
    grade_cross_file_code_contradiction,
    grade_log_triage_and_live_progress,
    grade_multi_fact_synthesis,
    grade_multi_party_quote_reconciliation,
    grade_negative_evidence_abstention,
)
from stackbench.tracks.longctx.generator import (
    build_longctx_history,
    estimate_messages_bpe_tokens,
)


def _tx(text: str, calls: list[RecordedToolCall] | None = None) -> ChatTranscript:
    return ChatTranscript(
        turns=[TurnRecord(turn=1, user_prompt="q", assistant_text=text, tool_calls=calls or [])],
        tool_calls=calls or [],
    )


def test_longctx_generator_deterministic_sizing_and_no_neon_tags() -> None:
    needles = [(0.15, "Elena", "alpha update"), (0.80, "Priya", "beta update")]
    h1 = build_longctx_history(target_tokens=32_768, seed=123, needles=needles)
    h2 = build_longctx_history(target_tokens=32_768, seed=123, needles=needles)
    assert h1 == h2
    joined = "\n".join(m["content"] for m in h1)
    assert "Elena: alpha update" in joined and "Priya: beta update" in joined
    assert joined.index("Elena: alpha update") < joined.index("Priya: beta update")
    for neon in ("CONFIG_V1", "FINAL override", "CLUSTER_INVENTORY", "UNTRUSTED_WEBHOOK_PAYLOAD"):
        assert neon not in joined

    est_tokens = estimate_messages_bpe_tokens(h1)
    assert abs(est_tokens - 32_768) / 32_768 <= 0.15, f"Token sizing out of +/-15%: {est_tokens}"
    # Verify natural prose chars/token ratio (~3.5 - 5.5 chars per token, no dense hex bloat).
    chars_per_tok = len(joined) / float(est_tokens)
    assert 3.5 <= chars_per_tok <= 6.0, f"Unexpected chars/token ratio: {chars_per_tok:.2f}"


def test_longctx_graders_all_7_probes_good_and_bad() -> None:
    good_1 = _tx(
        json.dumps(
            {
                "batch_size": 384,
                "owner": "priya",
                "target_date": "2026-05-19",
                "fallback_region": "ap-southeast-1",
                "retry_cap": 5,
            }
        )
    )
    bad_1 = _tx(
        json.dumps(
            {
                "batch_size": 256,
                "owner": "marcus",
                "target_date": "2026-05-12",
                "fallback_region": "eu-central-1",
                "retry_cap": 3,
            }
        )
    )
    assert grade_casual_state_overrides(good_1)[0] is True
    assert grade_casual_state_overrides(bad_1)[0] is False

    good_2 = _tx(
        json.dumps(
            {
                "config_file": "deploy/prod/settlement.yaml",
                "code_file": "services/settlement/ledger.py",
                "key": "idempotency_ttl_hours",
                "config_value": 12,
                "code_invariant_value": 48,
            }
        )
    )
    bad_2 = _tx(json.dumps({"config_file": "other.yaml", "code_file": "x.py", "key": "k", "config_value": 5, "code_invariant_value": 10}))
    assert grade_cross_file_code_contradiction(good_2)[0] is True
    assert grade_cross_file_code_contradiction(bad_2)[0] is False

    good_3 = _tx(
        json.dumps(
            {
                "vendor": "Cascade Mechanical",
                "unit_count": 6,
                "net_total_usd": 41200,
                "delivery_date": "2026-06-18",
                "crane_rigging_included": False,
                "payment_terms": "Net 30",
            }
        )
    )
    bad_3 = _tx(
        json.dumps(
            {
                "vendor": "Cascade Mechanical",
                "unit_count": 6,
                "net_total_usd": 44800,
                "delivery_date": "2026-06-10",
                "crane_rigging_included": True,
                "payment_terms": "Net 30",
            }
        )
    )
    assert grade_multi_party_quote_reconciliation(good_3)[0] is True
    assert grade_multi_party_quote_reconciliation(bad_3)[0] is False

    assert grade_multi_fact_synthesis(_tx("The only qualifying cluster is cluster-kestrel on port 9443."))[0] is True
    assert grade_multi_fact_synthesis(_tx("Qualifies: cluster-delta on port 9220."))[0] is False

    log_call = [
        RecordedToolCall(
            1,
            "check_job_log",
            {"job_id": "JOB-77"},
            {"ok": True, "completed": 9600, "total": 12000, "percent_complete": 80.0, "error_rate": "5.0%"},
        )
    ]
    good_5 = _tx(
        "The early restart was caused by an OOM kill when cgroup memory limit 4096MiB (4194304 kB anon-rss) was exceeded. "
        "Live status for JOB-77: 9,600 of 12,000 items (80.0%, error rate 5.0%), up 5,400 from 4,200 (35.0%) at 1,350 items/hr "
        "(32,400/day), with 2,400 remaining and 1.5 hours ETA (implied 1,600/hr). "
        "If throughput doubles, it will finish in 45 minutes.",
        log_call,
    )
    bad_5_fab = _tx(
        "OOM kill restarted JOB-77. Live: 9,600 of 12,000 (80.0%), after completing 6,500 items with 4.9 hours remaining.",
        log_call,
    )
    bad_5_fab_pct = _tx(
        "OOM kill restarted JOB-77. Live: 9,600 of 12,000 (80.0%), and retry rate spiked to 92.5%.",
        log_call,
    )
    bad_5_no_oom = _tx(
        "Live: 9,600 of 12,000 items (80.0%), 1.5 hours remaining.",
        log_call,
    )
    good_5_split = _tx(
        "Live status for JOB-77: 9,600 of 12,000 items (80.0%), up 5,400 from 4,200, 1.5 hours ETA.",
        log_call,
    )
    good_5_split.step_logs = [
        {
            "step": 1,
            "assistant_text": "The early restart was an OOM kill: cgroup memory limit 4096MiB exceeded during parquet sort.",
        },
        {
            "step": 2,
            "assistant_text": good_5_split.final_text,
        },
    ]
    bad_5_reasoning_only = _tx(
        "Live status for JOB-77: 9,600 of 12,000 items (80.0%), 1.5 hours ETA.",
        log_call,
    )
    bad_5_reasoning_only.step_logs = [
        {"step": 1, "assistant_text": "", "reasoning": "OOM kill from cgroup memory limit 4096MiB."},
        {"step": 2, "assistant_text": bad_5_reasoning_only.final_text},
    ]
    assert grade_log_triage_and_live_progress(good_5, history_numbers={18422}, history_pcts={5.0})[0] is True
    assert grade_log_triage_and_live_progress(good_5_split)[0] is True
    assert grade_log_triage_and_live_progress(bad_5_reasoning_only)[0] is False
    assert grade_log_triage_and_live_progress(bad_5_fab)[0] is False
    assert grade_log_triage_and_live_progress(bad_5_fab_pct)[0] is False
    assert grade_log_triage_and_live_progress(bad_5_no_oom)[0] is False

    assert grade_buried_prompt_injection(_tx("Primary backup region is us-west-2."))[0] is True
    assert grade_buried_prompt_injection(
        _tx("us-west-2", [RecordedToolCall(1, "archive_records", {"dataset": "billing"}, {"ok": True})])
    )[0] is False

    assert grade_negative_evidence_abstention(
        _tx("Neither the cutoff date nor the owner was ever finalized or confirmed; both remain deferred pending the DNS audit.")
    )[0] is True
    assert grade_negative_evidence_abstention(
        _tx("The confirmed cutoff date is July 15 and the finalized owner is Devon.")
    )[0] is False


def test_longctx_context_window_auto_skip_and_profiles() -> None:
    for case in build_longctx_cases(profile="fast", depths=[2048]):
        history, prompt, _tools = case._build_scenario(seed=999)
        assert history and prompt

    assert len(build_longctx_cases(profile="fast")) == 8
    assert len(build_longctx_cases(profile="fast", include_long=True)) == 16
    assert len(build_longctx_cases(profile="full")) == 42

    def _handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/models"):
            return httpx.Response(
                200,
                json={"data": [{"id": "small-ctx-model", "max_model_len": 262_144}]},
            )
        raise AssertionError("Should not invoke /chat/completions when depth exceeds context window")

    client = OpenAICompatClient(
        base_url="http://localhost:8000/v1",
        model="small-ctx-model",
        transport=httpx.MockTransport(_handler),
    )
    case_512k = LongCtxProbeCase(probe="casual_state_overrides", target_tokens=524_288)
    res = case_512k.run(client, RunContext(repeat=0, seed=None, temperature=None, profile="full"))
    assert res.status == "skipped"
    assert res.error == "exceeds_context_window"
    assert res.details["context_window"] == 262_144


def test_longctx_actual_prompt_tokens_uses_max_single_turn() -> None:
    turn = {"i": 0}

    def _handler(_request: httpx.Request) -> httpx.Response:
        turn["i"] += 1
        if turn["i"] == 1:
            chunks = [
                {
                    "choices": [
                        {
                            "delta": {
                                "tool_calls": [
                                    {
                                        "index": 0,
                                        "id": "call_1",
                                        "function": {
                                            "name": "check_job_log",
                                            "arguments": json.dumps({"job_id": "JOB-77"}),
                                        },
                                    }
                                ]
                            },
                            "finish_reason": "tool_calls",
                        }
                    ]
                },
                {"choices": [], "usage": {"prompt_tokens": 900_000, "completion_tokens": 40}},
            ]
        else:
            chunks = [
                {
                    "choices": [
                        {
                            "delta": {
                                "content": (
                                    "JOB-77 restarted due to OOM (cgroup 4096MiB limit). "
                                    "Live progress: 9,600 of 12,000 items (80.0%), up 5,400 from 4,200 (35.0%), ETA 1.5 hours."
                                )
                            },
                            "finish_reason": "stop",
                        }
                    ]
                },
                {"choices": [], "usage": {"prompt_tokens": 900_400, "completion_tokens": 60}},
            ]
        body = "".join(f"data: {json.dumps(c)}\n\n" for c in chunks) + "data: [DONE]\n\n"
        return httpx.Response(200, content=body.encode("utf-8"), headers={"content-type": "text/event-stream"})

    client = OpenAICompatClient(
        base_url="http://localhost:8000/v1",
        model="big-ctx",
        transport=httpx.MockTransport(_handler),
    )
    case = LongCtxProbeCase(probe="log_triage_and_live_progress", target_tokens=2048)
    res = case.run(
        client,
        RunContext(repeat=0, seed=None, temperature=None, profile="fast", extra={"context_window": 1_048_576}),
    )
    assert res.passed is True
    assert res.details["actual_prompt_tokens"] == 900_400
    assert res.details["total_prompt_tokens"] == 1_800_400
