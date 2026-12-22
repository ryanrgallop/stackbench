from __future__ import annotations

import json
from typing import Any

import httpx
import pytest

from stackbench.client import (
    InfraError,
    OpenAICompatClient,
    classify_response_stop_reason,
    detect_markup_leaks,
)


def _sse_body(chunks: list[dict[str, Any]]) -> bytes:
    lines = [f"data: {json.dumps(c)}\n\n" for c in chunks]
    lines.append("data: [DONE]\n\n")
    return "".join(lines).encode("utf-8")


def test_streaming_reasoning_content_and_usage() -> None:
    seen_payloads: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen_payloads.append(json.loads(request.content.decode("utf-8")))
        body = _sse_body(
            [
                {"choices": [{"delta": {"reasoning_content": "step 1 "}, "finish_reason": None}]},
                {"choices": [{"delta": {"reasoning_content": "step 2"}, "finish_reason": None}]},
                {"choices": [{"delta": {"content": "Final answer."}, "finish_reason": None}]},
                {"choices": [{"delta": {}, "finish_reason": "stop"}]},
                {
                    "choices": [],
                    "usage": {
                        "prompt_tokens": 120,
                        "completion_tokens": 30,
                        "completion_tokens_details": {"reasoning_tokens": 20},
                    },
                },
            ]
        )
        return httpx.Response(200, content=body, headers={"content-type": "text/event-stream"})

    client = OpenAICompatClient(
        base_url="http://localhost:8000/v1",
        model="test-model",
        transport=httpx.MockTransport(handler),
    )
    resp = client.chat([{"role": "user", "content": "hi"}])

    assert resp.content == "Final answer."
    assert resp.reasoning == "step 1 step 2"
    assert resp.telemetry.ttft_s is not None and resp.telemetry.ttft_s >= 0.0
    assert resp.telemetry.prompt_tokens == 120
    assert resp.telemetry.completion_tokens == 30
    assert resp.telemetry.reasoning_tokens == 20
    assert resp.telemetry.visible_tokens == 10
    assert resp.telemetry.usage_estimated is False
    assert resp.telemetry.finish_reason == "stop"
    assert "temperature" not in seen_payloads[0]
    assert "max_tokens" not in seen_payloads[0]
    assert "seed" not in seen_payloads[0]


def test_stream_options_fallback_and_usage_estimation() -> None:
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        payload = json.loads(request.content.decode("utf-8"))
        if "stream_options" in payload:
            return httpx.Response(400, text="Unknown field: stream_options")
        body = _sse_body(
            [
                {"choices": [{"delta": {"reasoning": "think about it"}, "finish_reason": None}]},
                {"choices": [{"delta": {"content": "done"}, "finish_reason": "stop"}]},
            ]
        )
        return httpx.Response(200, content=body, headers={"content-type": "text/event-stream"})

    client = OpenAICompatClient(
        base_url="http://localhost:8000/v1",
        model="test-model",
        transport=httpx.MockTransport(handler),
    )
    resp1 = client.chat([{"role": "user", "content": "hello world"}])
    resp2 = client.chat([{"role": "user", "content": "second call"}])

    assert calls == 3
    assert resp1.telemetry.usage_estimated is True
    assert resp1.telemetry.reasoning_tokens > 0
    assert resp1.telemetry.completion_tokens >= resp1.telemetry.reasoning_tokens
    assert resp2.content == "done"


def test_tool_calls_malformed_undeclared_and_markup_leak() -> None:
    def handler(_request: httpx.Request) -> httpx.Response:
        body = _sse_body(
            [
                {
                    "choices": [
                        {
                            "delta": {
                                "content": "Calling <tool_call>foo</tool_call> now <|im_end|>",
                                "tool_calls": [
                                    {
                                        "index": 0,
                                        "id": "tc_1",
                                        "function": {"name": "read_file", "arguments": '{"path": '},
                                    }
                                ],
                            },
                            "finish_reason": None,
                        }
                    ]
                },
                {
                    "choices": [
                        {
                            "delta": {
                                "tool_calls": [
                                    {"index": 0, "function": {"arguments": '"a.py"}'}},
                                    {
                                        "index": 1,
                                        "id": "tc_2",
                                        "function": {"name": "secret_tool", "arguments": "{bad json"},
                                    },
                                ]
                            },
                            "finish_reason": "tool_calls",
                        }
                    ]
                },
            ]
        )
        return httpx.Response(200, content=body, headers={"content-type": "text/event-stream"})

    tools = [{"type": "function", "function": {"name": "read_file", "parameters": {}}}]
    client = OpenAICompatClient(
        base_url="http://localhost:8000/v1",
        model="test-model",
        transport=httpx.MockTransport(handler),
    )
    resp = client.chat([{"role": "user", "content": "inspect"}], tools=tools)

    assert len(resp.tool_calls) == 2
    assert resp.tool_calls[0].name == "read_file"
    assert resp.tool_calls[0].arguments == {"path": "a.py"}
    assert resp.tool_calls[0].malformed is False
    assert resp.tool_calls[1].name == "secret_tool"
    assert resp.tool_calls[1].malformed is True
    assert resp.telemetry.malformed_tool_args == 1
    assert resp.telemetry.undeclared_tools == ["secret_tool"]
    assert len(resp.telemetry.markup_leaks) >= 2


def test_http_500_raises_infra_error() -> None:
    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(503, text="backend overloaded")

    client = OpenAICompatClient(
        base_url="http://localhost:8000/v1",
        model="test-model",
        transport=httpx.MockTransport(handler),
    )
    with pytest.raises(InfraError) as exc_info:
        client.chat([{"role": "user", "content": "hi"}])
    assert exc_info.value.error_type == "http_error"
    assert exc_info.value.status_code == 503


def test_detect_markup_leaks_clean_vs_leaked() -> None:
    assert detect_markup_leaks("Normal prose with <code>x</code>.") == []
    assert detect_markup_leaks("Leak <function_call>x</function_call>") != []
    assert detect_markup_leaks("Special <|call_start|> token") != []


def test_incomplete_sse_eof_with_reasoning_flags_stream_eof_incomplete() -> None:
    def handler(_request: httpx.Request) -> httpx.Response:
        chunk = {"choices": [{"delta": {"reasoning_content": "still thinking..."}, "finish_reason": None}]}
        return httpx.Response(
            200,
            content=f"data: {json.dumps(chunk)}\n\n".encode(),
            headers={"content-type": "text/event-stream"},
        )

    client = OpenAICompatClient(
        base_url="http://localhost:8000/v1",
        model="test-model",
        transport=httpx.MockTransport(handler),
    )
    resp = client.chat([{"role": "user", "content": "hi"}])
    assert resp.telemetry.finish_reason == "stream_eof_incomplete"
    assert resp.telemetry.error_type == "stream_eof_incomplete"
    stop_reason, clean = classify_response_stop_reason(resp)
    assert stop_reason == "stream_eof_incomplete"
    assert clean is False


def test_empty_sse_eof_without_done_raises_infra_error() -> None:
    client = OpenAICompatClient(
        base_url="http://localhost:8000/v1",
        model="test-model",
        transport=httpx.MockTransport(
            lambda _r: httpx.Response(200, content=b"", headers={"content-type": "text/event-stream"})
        ),
    )
    with pytest.raises(InfraError) as exc_info:
        client.chat([{"role": "user", "content": "hi"}])
    assert exc_info.value.error_type == "stream_error"


def test_client_max_concurrency_bounds_in_flight_requests() -> None:
    import threading
    import time
    from concurrent.futures import ThreadPoolExecutor

    lock = threading.Lock()
    active = 0
    peak = 0

    def handler(_request: httpx.Request) -> httpx.Response:
        nonlocal active, peak
        with lock:
            active += 1
            peak = max(peak, active)
        time.sleep(0.04)
        with lock:
            active -= 1
        chunk = {"choices": [{"delta": {"content": "ok"}, "finish_reason": "stop"}]}
        return httpx.Response(
            200,
            content=f"data: {json.dumps(chunk)}\n\ndata: [DONE]\n\n".encode(),
            headers={"content-type": "text/event-stream"},
        )

    client = OpenAICompatClient(
        base_url="http://localhost:8000/v1",
        model="test-model",
        transport=httpx.MockTransport(handler),
        max_concurrency=2,
    )
    with ThreadPoolExecutor(max_workers=6) as pool:
        results = list(pool.map(lambda _: client.chat([{"role": "user", "content": "hi"}]), range(6)))
    assert len(results) == 6
    assert all(r.content == "ok" for r in results)
    assert peak == 2
