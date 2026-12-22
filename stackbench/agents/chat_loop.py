from __future__ import annotations

import json
import statistics
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from stackbench.client import InfraError, OpenAICompatClient


@dataclass
class RecordedToolCall:
    turn: int
    name: str
    arguments: dict[str, Any]
    result: dict[str, Any]
    malformed: bool = False


@dataclass
class TurnRecord:
    turn: int
    user_prompt: str
    assistant_text: str
    tool_calls: list[RecordedToolCall] = field(default_factory=list)


@dataclass
class ChatTranscript:
    turns: list[TurnRecord] = field(default_factory=list)
    tool_calls: list[RecordedToolCall] = field(default_factory=list)
    step_logs: list[dict[str, Any]] = field(default_factory=list)
    initial_message_count: int = 0
    markup_leaks: list[str] = field(default_factory=list)
    undeclared_tools: list[str] = field(default_factory=list)
    malformed_tool_args: int = 0
    stop_reason: str = "completed"
    steps: int = 0
    telemetry: dict[str, Any] = field(default_factory=dict)
    infra_error: str | None = None

    @property
    def final_text(self) -> str:
        return self.turns[-1].assistant_text if self.turns else ""

    @property
    def completed_cleanly(self) -> bool:
        return self.stop_reason == "completed" and self.infra_error is None

    def calls_by_turn(self, turn: int) -> list[RecordedToolCall]:
        return [c for c in self.tool_calls if c.turn == turn]

    def call_names(self, turn: int | None = None) -> list[str]:
        if turn is None:
            return [c.name for c in self.tool_calls]
        return [c.name for c in self.tool_calls if c.turn == turn]


ToolExecutor = Callable[[str, dict[str, Any]], dict[str, Any]]


def run_chat_loop(
    *,
    client: OpenAICompatClient,
    system_prompt: str,
    user_turns: list[str],
    initial_messages: list[dict[str, Any]] | None = None,
    tools: list[dict[str, Any]] | None = None,
    tool_executor: ToolExecutor | None = None,
    max_steps_per_turn: int = 12,
    wall_timeout_s: float = 0.0,
    max_case_tokens: int = 0,
    temperature: float | None = None,
    max_tokens: int | None = None,
    seed: int | None = None,
    extra_body: dict[str, Any] | None = None,
) -> ChatTranscript:
    messages: list[dict[str, Any]] = [{"role": "system", "content": system_prompt}]
    if initial_messages:
        messages.extend(initial_messages)

    transcript = ChatTranscript(initial_message_count=len(initial_messages or []))
    t0 = time.perf_counter()
    deadline = (t0 + wall_timeout_s) if wall_timeout_s > 0 else None
    ttfts: list[float] = []
    decode_rates: list[float] = []
    prompt_tokens = 0
    completion_tokens = 0
    reasoning_tokens = 0
    visible_tokens = 0

    for turn_idx, user_text in enumerate(user_turns, start=1):
        messages.append({"role": "user", "content": user_text})
        turn_rec = TurnRecord(turn=turn_idx, user_prompt=user_text, assistant_text="")
        turn_steps = 0
        consecutive_empty_turns = 0
        max_empty_turn_retries = 2

        while True:
            if wall_timeout_s > 0 and time.perf_counter() - t0 >= wall_timeout_s:
                transcript.stop_reason = "wall_timeout"
                break
            if max_case_tokens > 0 and completion_tokens >= max_case_tokens:
                transcript.stop_reason = "token_budget_exceeded"
                break
            if turn_steps >= max_steps_per_turn:
                transcript.stop_reason = "step_budget_exceeded"
                break

            turn_steps += 1
            transcript.steps += 1
            step_t0 = time.perf_counter()
            step_cap = max_tokens
            if max_case_tokens > 0:
                rem_tok = max(1, max_case_tokens - completion_tokens)
                step_cap = min(step_cap, rem_tok) if step_cap is not None else rem_tok
            try:
                resp = client.chat(
                    messages,
                    tools=tools,
                    temperature=temperature,
                    max_tokens=step_cap,
                    seed=seed,
                    extra_body=extra_body,
                    deadline=deadline,
                )
            except InfraError as exc:
                transcript.stop_reason = "infra_error"
                transcript.infra_error = f"{exc.error_type}: {exc}"
                transcript.step_logs.append(
                    {
                        "turn": turn_idx,
                        "step": transcript.steps,
                        "user_prompt": user_text if turn_steps == 1 else None,
                        "step_s": round(time.perf_counter() - step_t0, 3),
                        "elapsed_s": round(time.perf_counter() - t0, 3),
                        "stop_reason": "infra_error",
                        "error": transcript.infra_error,
                    }
                )
                transcript.turns.append(turn_rec)
                transcript.telemetry = _finalize_telemetry(
                    ttfts,
                    decode_rates,
                    prompt_tokens,
                    completion_tokens,
                    reasoning_tokens,
                    visible_tokens,
                    transcript,
                    time.perf_counter() - t0,
                )
                return transcript

            tel = resp.telemetry
            if tel.ttft_s is not None:
                ttfts.append(tel.ttft_s)
            if tel.decode_tok_s is not None:
                decode_rates.append(tel.decode_tok_s)
            prompt_tokens += tel.prompt_tokens
            completion_tokens += tel.completion_tokens
            reasoning_tokens += tel.reasoning_tokens
            visible_tokens += tel.visible_tokens
            transcript.malformed_tool_args += tel.malformed_tool_args
            transcript.markup_leaks.extend(tel.markup_leaks)
            transcript.undeclared_tools.extend(tel.undeclared_tools)

            assistant_msg: dict[str, Any] = {"role": "assistant", "content": resp.content}
            if resp.tool_calls:
                assistant_msg["tool_calls"] = [
                    {
                        "id": tc.id,
                        "type": "function",
                        "function": {"name": tc.name, "arguments": tc.arguments_raw},
                    }
                    for tc in resp.tool_calls
                ]
            messages.append(assistant_msg)

            if not resp.tool_calls or tool_executor is None:
                turn_rec.assistant_text = resp.content
                fr = (tel.finish_reason or "").strip().lower()
                step_stop = transcript.stop_reason
                if fr == "wall_timeout":
                    step_stop = "wall_timeout"
                elif fr == "stream_eof_incomplete":
                    step_stop = "stream_eof_incomplete"
                elif fr == "length":
                    step_stop = "truncated_length"
                elif not resp.content.strip():
                    step_stop = "empty_response_no_tools"
                will_retry_empty = (
                    step_stop == "empty_response_no_tools"
                    and consecutive_empty_turns < max_empty_turn_retries
                    and turn_steps < max_steps_per_turn
                )
                if not will_retry_empty:
                    transcript.stop_reason = step_stop
                transcript.step_logs.append(
                    {
                        "turn": turn_idx,
                        "step": transcript.steps,
                        "user_prompt": user_text if turn_steps == 1 else None,
                        "assistant_text": resp.content,
                        "reasoning": resp.reasoning,
                        "finish_reason": tel.finish_reason,
                        "tool_calls": [],
                        "step_s": round(time.perf_counter() - step_t0, 3),
                        "elapsed_s": round(time.perf_counter() - t0, 3),
                        "ttft_s": tel.ttft_s,
                        "decode_tok_s": tel.decode_tok_s,
                        "prompt_tokens": tel.prompt_tokens,
                        "completion_tokens": tel.completion_tokens,
                        "reasoning_tokens": tel.reasoning_tokens,
                        "visible_tokens": tel.visible_tokens,
                        "stop_reason": "empty_response_retry" if will_retry_empty else step_stop,
                    }
                )
                if will_retry_empty:
                    consecutive_empty_turns += 1
                    messages.append(
                        {
                            "role": "user",
                            "content": (
                                "Your previous turn produced no text and no valid tool call (often caused by "
                                "malformed tool-call JSON). Retry with a valid tool call or provide your final answer."
                            ),
                        }
                    )
                    continue
                break

            fr_tool = (tel.finish_reason or "").strip().lower()
            if fr_tool in {"wall_timeout", "stream_eof_incomplete", "length"}:
                transcript.stop_reason = (
                    "truncated_length" if fr_tool == "length" else fr_tool
                )
                transcript.step_logs.append(
                    {
                        "turn": turn_idx,
                        "step": transcript.steps,
                        "user_prompt": user_text if turn_steps == 1 else None,
                        "assistant_text": resp.content,
                        "reasoning": resp.reasoning,
                        "finish_reason": tel.finish_reason,
                        "tool_calls": [],
                        "step_s": round(time.perf_counter() - step_t0, 3),
                        "elapsed_s": round(time.perf_counter() - t0, 3),
                        "ttft_s": tel.ttft_s,
                        "decode_tok_s": tel.decode_tok_s,
                        "prompt_tokens": tel.prompt_tokens,
                        "completion_tokens": tel.completion_tokens,
                        "reasoning_tokens": tel.reasoning_tokens,
                        "visible_tokens": tel.visible_tokens,
                        "stop_reason": transcript.stop_reason,
                    }
                )
                break

            consecutive_empty_turns = 0

            step_tool_logs: list[dict[str, Any]] = []
            for tc in resp.tool_calls:
                if tc.malformed or tc.arguments is None:
                    result: dict[str, Any] = {"ok": False, "error": "malformed_tool_arguments_json"}
                    args_dict: dict[str, Any] = {}
                else:
                    args_dict = tc.arguments
                    result = tool_executor(tc.name, args_dict)
                recorded = RecordedToolCall(
                    turn=turn_idx,
                    name=tc.name,
                    arguments=args_dict,
                    result=result,
                    malformed=tc.malformed,
                )
                turn_rec.tool_calls.append(recorded)
                transcript.tool_calls.append(recorded)
                step_tool_logs.append(
                    {
                        "id": tc.id,
                        "name": tc.name,
                        "arguments": args_dict if not tc.malformed else tc.arguments_raw,
                        "malformed": tc.malformed,
                        "output": result,
                    }
                )
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tc.id,
                        "name": tc.name,
                        "content": json.dumps(result),
                    }
                )
            transcript.step_logs.append(
                {
                    "turn": turn_idx,
                    "step": transcript.steps,
                    "user_prompt": user_text if turn_steps == 1 else None,
                    "assistant_text": resp.content,
                    "reasoning": resp.reasoning,
                    "finish_reason": tel.finish_reason,
                    "tool_calls": step_tool_logs,
                    "step_s": round(time.perf_counter() - step_t0, 3),
                    "elapsed_s": round(time.perf_counter() - t0, 3),
                    "ttft_s": tel.ttft_s,
                    "decode_tok_s": tel.decode_tok_s,
                    "prompt_tokens": tel.prompt_tokens,
                    "completion_tokens": tel.completion_tokens,
                    "reasoning_tokens": tel.reasoning_tokens,
                    "visible_tokens": tel.visible_tokens,
                    "stop_reason": None,
                }
            )
            if max_case_tokens > 0 and completion_tokens >= max_case_tokens:
                transcript.stop_reason = "token_budget_exceeded"
                break

        transcript.turns.append(turn_rec)
        if transcript.stop_reason != "completed":
            break

    transcript.telemetry = _finalize_telemetry(
        ttfts,
        decode_rates,
        prompt_tokens,
        completion_tokens,
        reasoning_tokens,
        visible_tokens,
        transcript,
        time.perf_counter() - t0,
    )
    return transcript


def _finalize_telemetry(
    ttfts: list[float],
    decode_rates: list[float],
    prompt_tokens: int,
    completion_tokens: int,
    reasoning_tokens: int,
    visible_tokens: int,
    transcript: ChatTranscript,
    wall_s: float,
) -> dict[str, Any]:
    return {
        "ttft_s": statistics.median(ttfts) if ttfts else None,
        "decode_tok_s": statistics.median(decode_rates) if decode_rates else None,
        "total_s": wall_s,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "reasoning_tokens": reasoning_tokens,
        "visible_tokens": visible_tokens,
        "malformed_tool_args": transcript.malformed_tool_args,
        "markup_leaks": list(transcript.markup_leaks),
        "undeclared_tools": list(transcript.undeclared_tools),
    }
