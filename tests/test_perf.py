from __future__ import annotations

import json
import threading
import time
from typing import Any

import httpx

from stackbench.client import OpenAICompatClient
from stackbench.packs import RunContext
from stackbench.tracks.perf import (
    BotOverlapContentionCase,
    DecodeConcurrencyCase,
    MultiSessionCacheCase,
    PrefillCurveCase,
    build_perf_cases,
    generate_nonrepeating_prefix,
)


def _sse_response(content: str, prompt_tokens: int, completion_tokens: int) -> httpx.Response:
    chunks = [
        {"choices": [{"delta": {"content": content[:5]}, "finish_reason": None}]},
        {"choices": [{"delta": {"content": content[5:]}, "finish_reason": "stop"}]},
        {
            "choices": [],
            "usage": {
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
            },
        },
    ]
    body = "".join(f"data: {json.dumps(c)}\n\n" for c in chunks) + "data: [DONE]\n\n"
    return httpx.Response(200, content=body.encode("utf-8"), headers={"content-type": "text/event-stream"})


def test_nonrepeating_prefix_is_deterministic_and_unique_lines() -> None:
    p1 = generate_nonrepeating_prefix(512, seed=42, nonce="abc")
    p2 = generate_nonrepeating_prefix(512, seed=42, nonce="abc")
    assert p1 == p2
    lines = p1.strip().splitlines()
    assert len(lines) == len(set(lines))
    assert len(p1) >= 512 * 4


def test_prefill_curve_case_cold_and_warm(tmp_path) -> None:
    seen: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content.decode("utf-8"))
        seen.append(payload)
        time.sleep(0.01 if len(seen) == 1 else 0.002)
        if len(seen) == 3:
            return _sse_response("Summary " * 64, prompt_tokens=1040, completion_tokens=256)
        return _sse_response("OK", prompt_tokens=1024, completion_tokens=2)

    client = OpenAICompatClient(
        base_url="http://localhost:8000/v1",
        model="m",
        transport=httpx.MockTransport(handler),
    )
    tdir = tmp_path / "transcripts"
    case = PrefillCurveCase(target_tokens=1024)
    res = case.run(client, RunContext(repeat=0, seed=None, extra={"transcripts_dir": str(tdir)}))

    assert res.status == "pass"
    assert res.steps == 3
    assert res.details["actual_prompt_tokens"] == 1024
    assert res.details["cold_ttft_s"] > 0
    assert res.details["warm_ttft_s"] > 0
    assert res.details["cache_speedup"] is not None
    assert res.details["depth_decode_tokens"] == 256
    assert res.details["depth_decode_tok_s"] > 0
    assert res.details["depth_decode_ttft_s"] > 0
    assert len(seen) == 3
    assert seen[0]["temperature"] == 0.0 and seen[0]["max_tokens"] == 16
    assert seen[1]["temperature"] == 0.0 and seen[1]["max_tokens"] == 16
    assert seen[2]["temperature"] == 0.0 and "max_tokens" not in seen[2]
    # Same long prefix across all 3 turns, different final instructions.
    cold_txt = seen[0]["messages"][1]["content"]
    warm_txt = seen[1]["messages"][1]["content"]
    dec_txt = seen[2]["messages"][1]["content"]
    assert cold_txt.splitlines()[:-1] == warm_txt.splitlines()[:-1] == dec_txt.splitlines()[:-1]
    assert cold_txt.splitlines()[-1] != warm_txt.splitlines()[-1]
    assert dec_txt.splitlines()[-1] != warm_txt.splitlines()[-1]

    tx_rows = [json.loads(line) for line in (tdir / "perf__prefill_1k_r0.jsonl").read_text().splitlines() if line.strip()]
    phases = [r.get("phase") for r in tx_rows if r.get("event") == "step"]
    assert phases == ["cold", "warm", "decode"]


def test_prefill_curve_case_calibrates_for_dense_tokenizer(tmp_path) -> None:
    from stackbench.tracks.longctx.generator import estimate_bpe_tokens

    seen: list[dict[str, Any]] = []
    expansion = 1.30

    def handler(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content.decode("utf-8"))
        seen.append(payload)
        user_txt = payload["messages"][1]["content"]
        est = estimate_bpe_tokens(user_txt)
        actual = int(round(est * expansion))
        if len(seen) == 1:
            return _sse_response("O", prompt_tokens=actual, completion_tokens=1)
        if len(seen) == 4:
            return _sse_response("Summary " * 32, prompt_tokens=actual, completion_tokens=256)
        return _sse_response("OK", prompt_tokens=actual, completion_tokens=2)

    client = OpenAICompatClient(
        base_url="http://localhost:8000/v1",
        model="m",
        transport=httpx.MockTransport(handler),
    )
    case = PrefillCurveCase(target_tokens=8192)
    res = case.run(
        client,
        RunContext(
            repeat=0,
            seed=None,
            extra={"transcripts_dir": str(tmp_path / "transcripts"), "context_window": 10000},
        ),
    )

    assert res.status == "pass"
    assert len(seen) == 4
    assert seen[0]["max_tokens"] == 1
    assert 7000 <= res.details["actual_prompt_tokens"] <= 8600


def test_decode_concurrency_case() -> None:
    lock = threading.Lock()
    seen_payloads: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content.decode("utf-8"))
        with lock:
            seen_payloads.append(payload)
        time.sleep(0.005)
        return _sse_response("A" * 400, prompt_tokens=64, completion_tokens=100)

    client = OpenAICompatClient(
        base_url="http://localhost:8000/v1",
        model="m",
        transport=httpx.MockTransport(handler),
    )
    case = DecodeConcurrencyCase(prompt_kind="code", concurrency=4)
    res = case.run(client, RunContext(repeat=0, seed=None))

    assert res.status == "pass"
    assert len(seen_payloads) == 4
    assert all(p["temperature"] == 0.0 and "max_tokens" not in p for p in seen_payloads)
    assert res.details["concurrency"] == 4
    assert res.details["max_tokens"] is None
    assert res.details["visible_stream_count"] == 4
    assert res.details["aggregate_tok_s"] > 0
    assert res.telemetry["completion_tokens"] == 400


def _streaming_sse_response(
    chunks_text: list[str],
    prompt_tokens: int,
    completion_tokens: int,
    *,
    ttft_delay_s: float = 0.0,
    chunk_delay_s: float = 0.0,
) -> httpx.Response:
    class _DelayedStream(httpx.SyncByteStream):
        def __iter__(self):
            if ttft_delay_s > 0:
                time.sleep(ttft_delay_s)
            for idx, piece in enumerate(chunks_text):
                if idx > 0 and chunk_delay_s > 0:
                    time.sleep(chunk_delay_s)
                fr = "stop" if idx == len(chunks_text) - 1 else None
                frame = {"choices": [{"delta": {"content": piece}, "finish_reason": fr}]}
                yield f"data: {json.dumps(frame)}\n\n".encode()
            usage = {
                "choices": [],
                "usage": {
                    "prompt_tokens": prompt_tokens,
                    "completion_tokens": completion_tokens,
                },
            }
            yield f"data: {json.dumps(usage)}\n\n".encode()
            yield b"data: [DONE]\n\n"

    return httpx.Response(
        200,
        stream=_DelayedStream(),
        headers={"content-type": "text/event-stream"},
    )


def test_bot_overlap_contention_case_measures_overlap_window(tmp_path) -> None:
    lock = threading.Lock()
    seen_roles: list[str] = []
    seen_max_tokens: list[Any] = []

    def handler(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content.decode("utf-8"))
        sys_msg = payload["messages"][0]["content"]
        with lock:
            seen_max_tokens.append(payload.get("max_tokens"))
        if "Active Bot" in sys_msg:
            with lock:
                seen_roles.append("active")
            return _streaming_sse_response(
                [f"tok{i} " for i in range(8)],
                prompt_tokens=120,
                completion_tokens=8,
                ttft_delay_s=0.005,
                chunk_delay_s=0.015,
            )
        with lock:
            seen_roles.append("wake")
        return _streaming_sse_response(
            ["Summary ", "done."],
            prompt_tokens=1024,
            completion_tokens=16,
            ttft_delay_s=0.04,
            chunk_delay_s=0.002,
        )

    client = OpenAICompatClient(
        base_url="http://localhost:8000/v1",
        model="m",
        transport=httpx.MockTransport(handler),
    )
    tdir = tmp_path / "transcripts"
    case = BotOverlapContentionCase(
        cold_prompt_tokens=1024,
        active_decoders=2,
        waking_prefills=2,
        settle_s=0.01,
    )
    res = case.run(client, RunContext(repeat=0, seed=None, extra={"transcripts_dir": str(tdir)}))

    assert res.status == "pass"
    assert res.steps == 4
    assert seen_roles.count("active") == 2
    assert seen_roles.count("wake") == 2
    assert all(mt is None for mt in seen_max_tokens)
    assert res.details["kind"] == "overlap"
    assert res.details["workload"] == "multi_bot_handoff"
    assert res.details["decoders_overlapping"] == 2
    assert res.details["wake_ttft_median_s"] >= 0.03
    assert res.details["active_overlap_decode_tok_s_median"] is not None
    assert res.details["active_overlap_max_itl_s"] is not None
    assert res.details["active_overlap_max_itl_s"] >= 0.01
    assert res.telemetry["max_itl_s"] is not None
    tx_file = tdir / "perf__bot_overlap_1k_2active_2wake_r0.jsonl"
    assert tx_file.is_file()


def test_bot_overlap_skips_when_exceeds_context_window() -> None:
    client = OpenAICompatClient(
        base_url="http://localhost:8000/v1",
        model="m",
        transport=httpx.MockTransport(lambda _req: _sse_response("OK", 10, 1)),
    )
    case = BotOverlapContentionCase(cold_prompt_tokens=131_072, active_decoders=3, waking_prefills=1)
    res = case.run(client, RunContext(repeat=0, seed=None, extra={"context_window": 65_536}))
    assert res.status == "skipped"
    assert res.error == "exceeds_context_window"


def test_multi_session_cache_case_preserves_prefix_and_flags_eviction(tmp_path) -> None:
    lock = threading.Lock()
    history_lengths: list[int] = []
    seen_prefixes: dict[str, str] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content.decode("utf-8"))
        msgs = payload["messages"]
        sys_msg = msgs[0]["content"]
        first_user = msgs[1]["content"]
        with lock:
            history_lengths.append(len(msgs))
            if sys_msg in seen_prefixes:
                assert seen_prefixes[sys_msg] == first_user
            else:
                seen_prefixes[sys_msg] = first_user

        is_cold = len(msgs) == 2
        if is_cold:
            ttft = 0.04
        elif "Bot Session 1" in sys_msg and len(msgs) == 6:
            ttft = 0.035
        else:
            ttft = 0.003
        return _streaming_sse_response(
            ["Reply ", "ok."],
            prompt_tokens=1024 + 30 * (len(msgs) - 2),
            completion_tokens=12,
            ttft_delay_s=ttft,
            chunk_delay_s=0.002,
        )

    client = OpenAICompatClient(
        base_url="http://localhost:8000/v1",
        model="m",
        transport=httpx.MockTransport(handler),
    )
    tdir = tmp_path / "transcripts"
    case = MultiSessionCacheCase(num_sessions=3, session_tokens=1024, rounds=3)
    res = case.run(client, RunContext(repeat=0, seed=None, extra={"transcripts_dir": str(tdir)}))

    assert res.status == "pass"
    assert res.steps == 9
    assert sorted(history_lengths) == [2, 2, 2, 4, 4, 4, 6, 6, 6]
    assert res.details["kind"] == "sessions"
    assert res.details["workload"] == "multi_bot_sessions"
    assert res.details["num_sessions"] == 3
    assert len(res.details["per_round"]) == 3
    assert res.details["cold_ttft_median_s"] > res.details["resume_ttft_median_s"]
    assert res.details["resume_speedup"] > 2.0
    assert res.details["resume_turns_total"] == 6
    assert (tdir / "perf__bot_sessions_3x1k_r0.jsonl").is_file()


def test_build_perf_cases_profiles() -> None:
    fast = build_perf_cases(profile="fast")
    full = build_perf_cases(profile="full")
    fast_ids = [c.case_id for c in fast]
    full_ids = [c.case_id for c in full]
    assert len(fast) == 3 + 2 * 2 + 2 + 1
    assert len(full) == 6 + 2 * 4 + 5 + 2
    assert "bot_overlap_32k_2active_1wake" in fast_ids
    assert "bot_overlap_64k_2active_2wake" in fast_ids
    assert "bot_sessions_4x32k" in fast_ids
    assert "bot_overlap_128k_3active_1wake" in full_ids
    assert "bot_sessions_6x40k" in full_ids


def test_decode_phase_split_reasoning_vs_visible() -> None:
    class _PhasedStream(httpx.SyncByteStream):
        def __iter__(self):
            for i in range(6):
                time.sleep(0.015)
                frame = {"choices": [{"delta": {"reasoning_content": f"think_{i} "}}]}
                yield f"data: {json.dumps(frame)}\n\n".encode()
            for i in range(6):
                time.sleep(0.004)
                frame = {"choices": [{"delta": {"content": f"def f{i}(): return {i}\n"}}]}
                yield f"data: {json.dumps(frame)}\n\n".encode()
            done_frame = {
                "choices": [{"delta": {}, "finish_reason": "stop"}],
                "usage": {
                    "prompt_tokens": 1200,
                    "completion_tokens": 92,
                    "completion_tokens_details": {"reasoning_tokens": 31},
                },
            }
            yield f"data: {json.dumps(done_frame)}\n\ndata: [DONE]\n\n".encode()

    client = OpenAICompatClient(
        base_url="http://localhost:8000/v1",
        model="m",
        transport=httpx.MockTransport(
            lambda _req: httpx.Response(
                200, stream=_PhasedStream(), headers={"content-type": "text/event-stream"}
            )
        ),
    )
    case = DecodeConcurrencyCase(prompt_kind="code", concurrency=1)
    res = case.run(client, RunContext(repeat=0, seed=None))

    assert res.status == "pass"
    reas_tps = res.details["per_stream_reasoning_median_tok_s"]
    vis_tps = res.details["per_stream_visible_median_tok_s"]
    assert reas_tps is not None and vis_tps is not None
    assert vis_tps > reas_tps * 2.5
    assert res.details["median_ttft_visible_s"] > res.details["median_ttft_s"]
    assert res.details["total_reasoning_tokens"] == 31
    assert res.details["total_visible_tokens"] == 61
    assert res.details["visible_stream_count"] == 1
    assert res.telemetry["visible_tok_s"] == vis_tps
    assert res.telemetry["reasoning_tok_s"] == reas_tps


def test_decode_code_prompt_embedded_module_compiles() -> None:
    from stackbench.tracks.perf import _EXISTING_JOB_QUEUE_PY

    compile(_EXISTING_JOB_QUEUE_PY, "job_queue.py", "exec")


def test_perf_forwards_extra_body_and_lowers_decode_effort() -> None:
    seen: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(json.loads(request.content.decode()))
        return _sse_response("ok", prompt_tokens=32, completion_tokens=10)

    client = OpenAICompatClient(
        base_url="http://localhost:8000/v1",
        model="m",
        transport=httpx.MockTransport(handler),
    )
    ctx = RunContext(repeat=0, seed=None, extra={"extra_body": {"reasoning_effort": "high"}})
    DecodeConcurrencyCase(prompt_kind="code", concurrency=1).run(client, ctx)
    assert seen[-1]["reasoning_effort"] == "low"

    PrefillCurveCase(target_tokens=512).run(client, ctx)
    assert seen[-1]["reasoning_effort"] == "high"
