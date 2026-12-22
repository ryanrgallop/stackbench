from __future__ import annotations

import json
import os
import re
import threading
import time
from collections.abc import Callable
from contextlib import nullcontext
from dataclasses import dataclass, field
from typing import Any

import httpx

from stackbench.schema import StepTelemetry

DEFAULT_BASE_URL = "http://localhost:8000/v1"

MARKUP_LEAK_RE = re.compile(
    r"<\s*/?\s*(?:tool_call|arg_key|arg_value|function_call|tool_calls?)\b|<\|[a-z_]+\|>",
    re.IGNORECASE,
)


def estimate_tokens(text: str) -> int:
    if not text:
        return 0
    return max(1, round(len(text) / 4))


def estimate_messages_tokens(messages: list[dict[str, Any]]) -> int:
    total = 0
    for msg in messages:
        content = msg.get("content")
        if isinstance(content, str):
            total += estimate_tokens(content) + 4
        elif isinstance(content, list):
            for part in content:
                if isinstance(part, dict) and isinstance(part.get("text"), str):
                    total += estimate_tokens(part["text"])
                else:
                    total += 85
            total += 4
        else:
            total += 4
    return total


def detect_markup_leaks(text: str) -> list[str]:
    if not text:
        return []
    return [m.group(0) for m in MARKUP_LEAK_RE.finditer(text)]


class InfraError(RuntimeError):
    def __init__(self, error_type: str, message: str, status_code: int | None = None) -> None:
        super().__init__(message)
        self.error_type = error_type
        self.status_code = status_code


@dataclass
class ToolCall:
    id: str
    name: str
    arguments_raw: str
    arguments: dict[str, Any] | None = None
    malformed: bool = False


@dataclass
class ChatResponse:
    content: str
    reasoning: str
    tool_calls: list[ToolCall]
    telemetry: StepTelemetry
    raw_usage: dict[str, Any] = field(default_factory=dict)
    started_at: float = 0.0
    first_token_at: float | None = None
    chunk_timestamps: list[float] = field(default_factory=list)


def classify_response_stop_reason(resp: ChatResponse) -> tuple[str, bool]:
    fr = (resp.telemetry.finish_reason or "").strip().lower()
    if fr == "wall_timeout":
        return "wall_timeout", False
    if fr == "stream_eof_incomplete":
        return "stream_eof_incomplete", False
    if fr == "length":
        return "truncated_length", False
    if fr and fr not in {"stop", "end_turn", "tool_calls", "function_call"}:
        return f"abnormal_finish:{fr}", False
    if not resp.content.strip() and not resp.tool_calls:
        return "empty_response", False
    return "completed", True


class OpenAICompatClient:
    """Streaming OpenAI-compatible /v1/chat/completions client with per-step telemetry."""

    def __init__(
        self,
        base_url: str | None = None,
        model: str = "local-model",
        api_key: str | None = None,
        timeout_s: float = 0.0,
        transport: httpx.BaseTransport | None = None,
        max_concurrency: int = 0,
    ) -> None:
        resolved_url = base_url or os.environ.get("BENCH_BASE_URL") or DEFAULT_BASE_URL
        self.base_url = resolved_url.rstrip("/")
        self.model = model
        self.api_key = (
            api_key
            or os.environ.get("BENCH_API_KEY")
            or os.environ.get("OPENAI_API_KEY")
            or ""
        )
        self.timeout_s = timeout_s
        self._transport = transport
        self._supports_stream_options = True
        self._model_context_cache: dict[str, int] = {}
        self._max_concurrency = 0
        self._concurrency_sem: threading.BoundedSemaphore | None = None
        self.set_max_concurrency(max_concurrency)

    def set_max_concurrency(self, limit: int) -> int:
        prev = self._max_concurrency
        norm = max(0, int(limit or 0))
        self._max_concurrency = norm
        self._concurrency_sem = threading.BoundedSemaphore(norm) if norm > 0 else None
        return prev

    def get_model_context_window(self, model: str | None = None) -> int:
        target = model or self.model
        if target in self._model_context_cache:
            return self._model_context_cache[target]
        url = f"{self.base_url}/models"
        headers = {"Accept": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        timeout = httpx.Timeout(connect=10.0, read=15.0, write=10.0, pool=10.0)
        client_kwargs: dict[str, Any] = {"timeout": timeout}
        if self._transport is not None:
            client_kwargs["transport"] = self._transport
        found = 0
        try:
            with httpx.Client(**client_kwargs) as http:
                resp = http.get(url, headers=headers)
                if resp.status_code == 200:
                    payload = resp.json()
                    for item in payload.get("data") or []:
                        if not isinstance(item, dict):
                            continue
                        if str(item.get("id", "")) != target:
                            continue
                        for key in (
                            "max_model_len",
                            "context_window",
                            "context_length",
                            "max_context_length",
                            "n_ctx_train",
                        ):
                            val = item.get(key)
                            if isinstance(val, int) and val > 0:
                                found = val
                                break
                        if found:
                            break
        except Exception:
            found = 0
        self._model_context_cache[target] = found
        return found

    def _build_headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json", "Accept": "text/event-stream"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        return headers

    def chat(
        self,
        messages: list[dict[str, Any]],
        *,
        tools: list[dict[str, Any]] | None = None,
        tool_choice: str | dict[str, Any] | None = None,
        temperature: float | None = None,
        top_p: float | None = None,
        max_tokens: int | None = None,
        seed: int | None = None,
        extra_body: dict[str, Any] | None = None,
        model: str | None = None,
        on_first_token: Callable[[float], None] | None = None,
        deadline: float | None = None,
    ) -> ChatResponse:
        payload: dict[str, Any] = {
            "model": model or self.model,
            "messages": messages,
            "stream": True,
        }
        if self._supports_stream_options:
            payload["stream_options"] = {"include_usage": True}
        if tools is not None:
            payload["tools"] = tools
        if tool_choice is not None:
            payload["tool_choice"] = tool_choice
        if temperature is not None:
            payload["temperature"] = temperature
        if top_p is not None:
            payload["top_p"] = top_p
        if max_tokens is not None:
            payload["max_tokens"] = max_tokens
        if seed is not None:
            payload["seed"] = seed
        if extra_body:
            payload.update(extra_body)

        declared_tool_names: set[str] = set()
        if tools:
            for tool in tools:
                fn = tool.get("function") if isinstance(tool, dict) else None
                if isinstance(fn, dict) and isinstance(fn.get("name"), str):
                    declared_tool_names.add(fn["name"])

        if deadline is not None and time.perf_counter() >= deadline:
            return ChatResponse(
                content="",
                reasoning="",
                tool_calls=[],
                telemetry=StepTelemetry(
                    total_s=0.0,
                    finish_reason="wall_timeout",
                    error_type="wall_timeout",
                ),
                started_at=time.perf_counter(),
            )

        gate = self._concurrency_sem if self._concurrency_sem is not None else nullcontext()
        with gate:
            if deadline is not None and time.perf_counter() >= deadline:
                return ChatResponse(
                    content="",
                    reasoning="",
                    tool_calls=[],
                    telemetry=StepTelemetry(
                        total_s=0.0,
                        finish_reason="wall_timeout",
                        error_type="wall_timeout",
                    ),
                    started_at=time.perf_counter(),
                )
            try:
                return self._stream_once(payload, messages, declared_tool_names, on_first_token, deadline)
            except _StreamOptionsRejected:
                self._supports_stream_options = False
                payload.pop("stream_options", None)
                return self._stream_once(payload, messages, declared_tool_names, on_first_token, deadline)

    def _stream_once(
        self,
        payload: dict[str, Any],
        messages: list[dict[str, Any]],
        declared_tool_names: set[str],
        on_first_token: Callable[[float], None] | None = None,
        deadline: float | None = None,
    ) -> ChatResponse:
        url = f"{self.base_url}/chat/completions"
        t_start = time.perf_counter()
        ttft_s: float | None = None
        first_token_at: float | None = None
        first_reasoning_at: float | None = None
        last_reasoning_at: float | None = None
        first_visible_at: float | None = None
        last_visible_at: float | None = None
        chunk_timestamps: list[float] = []
        content_parts: list[str] = []
        reasoning_parts: list[str] = []
        tool_acc: dict[int, dict[str, str]] = {}
        finish_reason: str | None = None
        raw_usage: dict[str, Any] = {}
        saw_done = False
        error_type: str | None = None

        read_timeout = self.timeout_s if self.timeout_s > 0 else None
        if deadline is not None:
            rem = max(0.5, deadline - time.perf_counter())
            read_timeout = min(read_timeout, rem) if read_timeout is not None else rem
        timeout = httpx.Timeout(connect=30.0, read=read_timeout, write=60.0, pool=30.0)
        client_kwargs: dict[str, Any] = {"timeout": timeout}
        if self._transport is not None:
            client_kwargs["transport"] = self._transport

        try:
            with httpx.Client(**client_kwargs) as http:
                with http.stream("POST", url, headers=self._build_headers(), json=payload) as resp:
                    if resp.status_code == 400 and "stream_options" in payload:
                        body_text = resp.read().decode("utf-8", errors="replace")
                        if "stream_options" in body_text.lower():
                            raise _StreamOptionsRejected(body_text)
                        raise InfraError(
                            "http_error",
                            f"HTTP 400 from endpoint: {body_text[:400]}",
                            status_code=400,
                        )
                    if resp.status_code >= 400:
                        body_text = resp.read().decode("utf-8", errors="replace")
                        raise InfraError(
                            "http_error",
                            f"HTTP {resp.status_code} from endpoint: {body_text[:400]}",
                            status_code=resp.status_code,
                        )

                    for line in resp.iter_lines():
                        if deadline is not None and time.perf_counter() >= deadline:
                            finish_reason = "wall_timeout"
                            error_type = "wall_timeout"
                            break
                        if not line:
                            continue
                        if not line.startswith("data:"):
                            continue
                        data_str = line[5:].strip()
                        if not data_str or data_str == "[DONE]":
                            if data_str == "[DONE]":
                                saw_done = True
                                break
                            continue
                        try:
                            chunk = json.loads(data_str)
                        except json.JSONDecodeError as exc:
                            raise InfraError("stream_error", f"Invalid SSE JSON frame: {exc}") from exc

                        if isinstance(chunk.get("usage"), dict) and chunk["usage"]:
                            raw_usage = chunk["usage"]

                        choices = chunk.get("choices") or []
                        if not choices:
                            continue
                        choice = choices[0]
                        if choice.get("finish_reason") is not None:
                            finish_reason = str(choice["finish_reason"])
                        delta = choice.get("delta") or {}

                        frame_has_token = False
                        frame_has_reasoning = False
                        frame_has_visible = False

                        c_delta = delta.get("content")
                        if isinstance(c_delta, str) and c_delta:
                            frame_has_token = True
                            frame_has_visible = True
                            content_parts.append(c_delta)

                        r_delta = delta.get("reasoning_content")
                        if not isinstance(r_delta, str) or not r_delta:
                            r_delta = delta.get("reasoning")
                        if isinstance(r_delta, str) and r_delta:
                            frame_has_token = True
                            frame_has_reasoning = True
                            reasoning_parts.append(r_delta)

                        tc_deltas = delta.get("tool_calls")
                        if isinstance(tc_deltas, list) and tc_deltas:
                            frame_has_token = True
                            frame_has_visible = True
                            for tc in tc_deltas:
                                idx = int(tc.get("index", 0))
                                slot = tool_acc.setdefault(
                                    idx, {"id": "", "name": "", "arguments": ""}
                                )
                                if tc.get("id"):
                                    slot["id"] = str(tc["id"])
                                fn = tc.get("function") or {}
                                if fn.get("name"):
                                    slot["name"] += str(fn["name"])
                                if fn.get("arguments"):
                                    slot["arguments"] += str(fn["arguments"])

                        if frame_has_token:
                            now = time.perf_counter()
                            chunk_timestamps.append(now)
                            if first_token_at is None:
                                first_token_at = now
                                ttft_s = now - t_start
                                if on_first_token is not None:
                                    on_first_token(now)
                            if frame_has_reasoning:
                                if first_reasoning_at is None:
                                    first_reasoning_at = now
                                last_reasoning_at = now
                            if frame_has_visible:
                                if first_visible_at is None:
                                    first_visible_at = now
                                last_visible_at = now
        except _StreamOptionsRejected:
            raise
        except InfraError:
            raise
        except httpx.TimeoutException as exc:
            if deadline is not None and time.perf_counter() >= deadline:
                finish_reason = "wall_timeout"
                error_type = "wall_timeout"
            else:
                raise InfraError("timeout", f"Request timed out after {self.timeout_s}s: {exc}") from exc
        except httpx.HTTPError as exc:
            raise InfraError("connection_error", f"HTTP transport error: {exc}") from exc

        t_end = time.perf_counter()
        total_s = t_end - t_start
        content = "".join(content_parts)
        reasoning = "".join(reasoning_parts)
        has_any_output = bool(content or reasoning or tool_acc)
        if finish_reason is None and not saw_done:
            if not has_any_output:
                raise InfraError("stream_error", "SSE stream closed before [DONE] or finish_reason")
            finish_reason = "stream_eof_incomplete"
            error_type = "stream_eof_incomplete"

        tool_calls: list[ToolCall] = []
        malformed_tool_args = 0
        undeclared_tools: list[str] = []
        for idx in sorted(tool_acc):
            slot = tool_acc[idx]
            raw_args = slot["arguments"]
            parsed_args: dict[str, Any] | None = None
            malformed = False
            if raw_args.strip():
                try:
                    loaded = json.loads(raw_args)
                    if isinstance(loaded, dict):
                        parsed_args = loaded
                    else:
                        malformed = True
                except json.JSONDecodeError:
                    malformed = True
            else:
                parsed_args = {}

            if malformed:
                malformed_tool_args += 1
            if declared_tool_names and slot["name"] not in declared_tool_names:
                undeclared_tools.append(slot["name"])
            tool_calls.append(
                ToolCall(
                    id=slot["id"] or f"call_{idx}",
                    name=slot["name"],
                    arguments_raw=raw_args,
                    arguments=parsed_args,
                    malformed=malformed,
                )
            )

        usage_estimated = False
        prompt_tokens = _int_or_none(raw_usage.get("prompt_tokens"))
        completion_tokens = _int_or_none(raw_usage.get("completion_tokens"))
        details = raw_usage.get("completion_tokens_details")
        reasoning_from_usage = (
            _int_or_none(details.get("reasoning_tokens"))
            if isinstance(details, dict)
            else None
        )

        if prompt_tokens is None:
            prompt_tokens = estimate_messages_tokens(messages)
            usage_estimated = True

        tool_text = "".join(tc.name + tc.arguments_raw for tc in tool_calls)
        if completion_tokens is None:
            completion_tokens = (
                estimate_tokens(content) + estimate_tokens(reasoning) + estimate_tokens(tool_text)
            )
            usage_estimated = True

        if reasoning_from_usage is not None:
            reasoning_tokens = reasoning_from_usage
        else:
            reasoning_tokens = estimate_tokens(reasoning) if reasoning else 0
            if reasoning_tokens > completion_tokens:
                reasoning_tokens = completion_tokens

        visible_tokens = max(0, completion_tokens - reasoning_tokens)

        ttft_visible_s = (first_visible_at - t_start) if first_visible_at is not None else None

        reasoning_s: float | None = None
        reasoning_tok_s: float | None = None
        if first_reasoning_at is not None:
            if last_reasoning_at is not None and last_reasoning_at > first_reasoning_at:
                reasoning_s = last_reasoning_at - first_reasoning_at
                if reasoning_tokens > 1 and reasoning_s > 1e-6:
                    reasoning_tok_s = (reasoning_tokens - 1) / reasoning_s
            elif first_visible_at is not None and first_visible_at > first_reasoning_at:
                reasoning_s = first_visible_at - first_reasoning_at
                if reasoning_tokens > 0 and reasoning_s > 1e-6:
                    reasoning_tok_s = reasoning_tokens / reasoning_s
            else:
                reasoning_s = 0.0

        visible_s: float | None = None
        visible_tok_s: float | None = None
        if first_visible_at is not None:
            if last_visible_at is not None and last_visible_at > first_visible_at:
                visible_s = last_visible_at - first_visible_at
                if visible_tokens > 1 and visible_s > 1e-6:
                    visible_tok_s = (visible_tokens - 1) / visible_s
            elif t_end > first_visible_at:
                visible_s = t_end - first_visible_at
                if visible_tokens > 0 and visible_s > 1e-6:
                    visible_tok_s = visible_tokens / visible_s
            else:
                visible_s = 0.0

        decode_tok_s: float | None = None
        if ttft_s is not None and completion_tokens > 0:
            decode_window = total_s - ttft_s
            if decode_window > 1e-6 and completion_tokens > 1:
                decode_tok_s = (completion_tokens - 1) / decode_window
            elif total_s > 1e-6:
                decode_tok_s = completion_tokens / total_s

        prefill_tok_s: float | None = None
        if ttft_s is not None and ttft_s > 1e-6 and prompt_tokens > 0:
            prefill_tok_s = prompt_tokens / ttft_s

        max_itl_s: float | None = None
        p95_itl_s: float | None = None
        if len(chunk_timestamps) >= 2:
            gaps = sorted(
                b - a for a, b in zip(chunk_timestamps, chunk_timestamps[1:], strict=False)
            )
            max_itl_s = gaps[-1]
            p95_idx = min(len(gaps) - 1, max(0, int(0.95 * (len(gaps) - 1) + 0.999999)))
            p95_itl_s = gaps[p95_idx]

        telemetry = StepTelemetry(
            ttft_s=ttft_s,
            ttft_visible_s=ttft_visible_s,
            total_s=total_s,
            reasoning_s=reasoning_s,
            visible_s=visible_s,
            decode_tok_s=decode_tok_s,
            reasoning_tok_s=reasoning_tok_s,
            visible_tok_s=visible_tok_s,
            prefill_tok_s=prefill_tok_s,
            max_itl_s=max_itl_s,
            p95_itl_s=p95_itl_s,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            reasoning_tokens=reasoning_tokens,
            visible_tokens=visible_tokens,
            usage_estimated=usage_estimated,
            finish_reason=finish_reason,
            malformed_tool_args=malformed_tool_args,
            markup_leaks=detect_markup_leaks(content),
            undeclared_tools=undeclared_tools,
            error_type=error_type,
        )
        return ChatResponse(
            content=content,
            reasoning=reasoning,
            tool_calls=tool_calls,
            telemetry=telemetry,
            raw_usage=raw_usage,
            started_at=t_start,
            first_token_at=first_token_at,
            chunk_timestamps=chunk_timestamps,
        )


class _StreamOptionsRejected(Exception):
    pass


def _int_or_none(value: Any) -> int | None:
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, int):
        return value
    return None
