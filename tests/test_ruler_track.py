from __future__ import annotations

import gzip
import json

import httpx

from stackbench.agents.chat_loop import ChatTranscript, TurnRecord
from stackbench.client import OpenAICompatClient
from stackbench.packs import RunContext
from stackbench.tracks.ruler import (
    ALL_TASKS,
    RulerCase,
    build_ruler_cases,
    generate_ruler_sample,
    grade_ruler_sample,
)


def _tx(text: str) -> ChatTranscript:
    return ChatTranscript(
        turns=[TurnRecord(turn=1, user_prompt="q", assistant_text=text, tool_calls=[])],
        tool_calls=[],
    )


def test_ruler_generators_deterministic_fresh_seeds_and_high_entropy() -> None:
    for task in ALL_TASKS:
        s1 = generate_ruler_sample(task=task, target_tokens=8192, seed=101)
        s2 = generate_ruler_sample(task=task, target_tokens=8192, seed=101)
        s3 = generate_ruler_sample(task=task, target_tokens=8192, seed=202)
        assert s1 == s2
        assert s1.expected != s3.expected
        assert s1.context != s3.context

        raw = s1.context.encode("utf-8")
        gz = gzip.compress(raw, compresslevel=6)
        # Ensure procedural contexts have real entropy rather than repeating boilerplate templates (~0.03).
        assert (len(gz) / float(len(raw))) >= 0.10, f"Unexpectedly low entropy on {task}"


def test_ruler_graders_all_5_tasks_good_and_bad() -> None:
    s_mk = generate_ruler_sample(task="niah_multikey_3", target_tokens=2048, seed=11)
    assert s_mk.expected["key"] in s_mk.context
    assert s_mk.expected["value"] in s_mk.context
    ok, score, cp, ct, _ = grade_ruler_sample(s_mk, _tx(json.dumps({"value": s_mk.expected["value"]})))
    assert ok is True and score == 1.0 and (cp, ct) == (1, 1)
    bad, score_b, _, _, _ = grade_ruler_sample(s_mk, _tx(json.dumps({"value": "00000000-0000-0000-0000-000000000000"})))
    assert bad is False and score_b == 0.0

    s_mv = generate_ruler_sample(task="niah_multivalue", target_tokens=2048, seed=12)
    for v in s_mv.expected["values"]:
        assert v in s_mv.context
    ok, score, cp, ct, _ = grade_ruler_sample(s_mv, _tx(json.dumps({"values": s_mv.expected["values"]})))
    assert ok is True and score == 1.0 and (cp, ct) == (4, 4)
    part, score_p, cp_p, ct_p, _ = grade_ruler_sample(s_mv, _tx(json.dumps({"values": s_mv.expected["values"][:2]})))
    assert part is False and score_p == 0.5 and (cp_p, ct_p) == (2, 4)

    s_mq = generate_ruler_sample(task="niah_multiquery", target_tokens=2048, seed=13)
    ok, score, cp, ct, _ = grade_ruler_sample(s_mq, _tx(json.dumps(s_mq.expected)))
    assert ok is True and score == 1.0 and (cp, ct) == (4, 4)
    wrong_map = dict(s_mq.expected)
    first_k = next(iter(wrong_map))
    wrong_map[first_k] = "9999999"
    bad_mq, score_mq, cp_mq, ct_mq, _ = grade_ruler_sample(s_mq, _tx(json.dumps(wrong_map)))
    assert bad_mq is False and (cp_mq, ct_mq) == (3, 4) and score_mq == 0.75

    s_vt = generate_ruler_sample(task="vt", target_tokens=2048, seed=14)
    for v in s_vt.expected["variables"]:
        assert v in s_vt.context
    ok, score, cp, ct, _ = grade_ruler_sample(s_vt, _tx(json.dumps({"variables": s_vt.expected["variables"]})))
    assert ok is True and score == 1.0 and (cp, ct) == (5, 5)
    # Adding a distractor variable must fail exact set check.
    bad_vt, _, _, _, reasons_vt = grade_ruler_sample(
        s_vt,
        _tx(json.dumps({"variables": [*s_vt.expected["variables"], "ZZZZZ"]})),
    )
    assert bad_vt is False and any("extra_vars" in r for r in reasons_vt)

    s_fwe = generate_ruler_sample(task="fwe", target_tokens=2048, seed=15)
    ok, score, cp, ct, _ = grade_ruler_sample(s_fwe, _tx(json.dumps({"top_words": s_fwe.expected["top_words"]})))
    assert ok is True and score == 1.0 and (cp, ct) == (3, 3)
    bad_fwe, score_fwe, _, _, _ = grade_ruler_sample(
        s_fwe,
        _tx(json.dumps({"top_words": [s_fwe.expected["top_words"][0], "zzzzz", "yyyyy"]})),
    )
    assert bad_fwe is False and cp == 3 and score_fwe < 0.5


def test_ruler_profiles_and_context_window_exceeded_fail() -> None:
    assert len(build_ruler_cases(profile="fast")) == 12
    assert len(build_ruler_cases(profile="fast", include_long=True)) == 16
    assert len(build_ruler_cases(profile="full")) == 30

    def _handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/models"):
            return httpx.Response(200, json={"data": [{"id": "ctx-256k", "max_model_len": 262_144}]})
        raise AssertionError("Should fail cleanly before invoking completions")

    client = OpenAICompatClient(
        base_url="http://localhost:8000/v1",
        model="ctx-256k",
        transport=httpx.MockTransport(_handler),
    )
    case_500k = RulerCase(task="vt", target_tokens=500_000)
    res = case_500k.run(client, RunContext(repeat=0, seed=None, temperature=None, profile="fast"))
    assert res.status == "fail"
    assert res.passed is False
    assert res.score == 0.0
    assert res.checks_passed == 0 and res.checks_total == 5
    assert res.stop_reason == "context_window_exceeded"
    assert res.completed_cleanly is True
    assert res.error == "exceeds_context_window"
    assert res.details["context_window"] == 262_144

    def _overflow_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/models"):
            return httpx.Response(200, json={"data": [{"id": "ctx-256k", "max_model_len": 262_144}]})
        return httpx.Response(
            400,
            json={"error": {"message": "Prompt length 271000 exceeds maximum context length 262144"}},
        )

    overflow_client = OpenAICompatClient(
        base_url="http://localhost:8000/v1",
        model="ctx-256k",
        transport=httpx.MockTransport(_overflow_handler),
    )
    case_small = RulerCase(task="niah_multivalue", target_tokens=2048)
    res_ov = case_small.run(
        overflow_client,
        RunContext(repeat=0, seed=None, temperature=None, profile="fast", extra={"context_window": 262_144}),
    )
    assert res_ov.status == "fail"
    assert res_ov.passed is False
    assert res_ov.checks_passed == 0 and res_ov.checks_total == 4
    assert res_ov.stop_reason == "context_window_exceeded"
    assert res_ov.completed_cleanly is True


def test_ruler_end_to_end_mock_completion() -> None:
    case = RulerCase(task="niah_multikey_3", target_tokens=1024)
    sample = case.build_sample(seed=70_000 + 1024)
    expected_uuid = sample.expected["value"]

    def _handler(_request: httpx.Request) -> httpx.Response:
        chunks = [
            {
                "choices": [
                    {
                        "delta": {"content": json.dumps({"value": expected_uuid})},
                        "finish_reason": "stop",
                    }
                ]
            },
            {"choices": [], "usage": {"prompt_tokens": 1100, "completion_tokens": 20}},
        ]
        body = "".join(f"data: {json.dumps(c)}\n\n" for c in chunks) + "data: [DONE]\n\n"
        return httpx.Response(200, content=body.encode("utf-8"), headers={"content-type": "text/event-stream"})

    client = OpenAICompatClient(
        base_url="http://localhost:8000/v1",
        model="mock-ruler",
        transport=httpx.MockTransport(_handler),
    )
    res = case.run(
        client,
        RunContext(repeat=0, seed=None, temperature=None, profile="fast", extra={"context_window": 131_072}),
    )
    assert res.status == "pass"
    assert res.passed is True
    assert res.checks_passed == 1 and res.checks_total == 1
