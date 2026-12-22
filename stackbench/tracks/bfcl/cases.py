from __future__ import annotations

import json
import re
import statistics
import threading
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from stackbench import TRACK_VERSIONS
from stackbench.budgets import resolve_track_budget, step_max_tokens
from stackbench.client import OpenAICompatClient, classify_response_stop_reason
from stackbench.packs import RunContext
from stackbench.schema import CaseResult
from stackbench.transcripts import append_transcript_record, resolve_transcript_path

BFCL_ATTRIBUTION = (
    "Berkeley Function Calling Leaderboard v4 Multi-Turn (Patil et al., UC Berkeley Gorilla, "
    "https://github.com/ShishirPatil/gorilla, Apache-2.0)"
)

BFCL_CATEGORIES: tuple[str, ...] = (
    "multi_turn_base",
    "multi_turn_long_context",
    "multi_turn_miss_func",
    "multi_turn_miss_param",
)

BFCL_CATEGORY_QUOTAS_V04: dict[str, int] = {
    "multi_turn_base": 9,
    "multi_turn_long_context": 9,
    "multi_turn_miss_func": 15,
    "multi_turn_miss_param": 15,
}
BFCL_PER_CATEGORY_SMOKE = 3

BFCL_SYSTEM_PROMPT = (
    "You are an autonomous assistant executing multi-turn user requests using the provided tools. "
    "Call tools with exact argument types and names when an action is needed. "
    "If required parameters are missing or no available tool can perform the request, "
    "ask the user clearly or explain what is missing instead of guessing or fabricating tool calls."
)

# Maps BFCL involved_classes names to bundled multi_turn_func_doc JSON filenames.
_CLASS_TO_DOC_FILE: dict[str, str] = {
    "GorillaFileSystem": "gorilla_file_system.json",
    "MathAPI": "math_api.json",
    "MessageAPI": "message_api.json",
    "TwitterAPI": "posting_api.json",
    "TicketAPI": "ticket_api.json",
    "TradingBot": "trading_bot.json",
    "TravelAPI": "travel_booking.json",
    "VehicleControlAPI": "vehicle_control.json",
    "WebSearchAPI": "web_search.json",
}

_BFCL_TYPE_MAP: dict[str, str] = {
    "dict": "object",
    "float": "number",
    "integer": "integer",
    "int": "integer",
    "string": "string",
    "str": "string",
    "boolean": "boolean",
    "bool": "boolean",
    "array": "array",
    "list": "array",
    "tuple": "array",
    "any": "string",
}

_DATA_LOCK = threading.Lock()
_DOC_CACHE: dict[str, list[dict[str, Any]]] = {}
_CAT_CACHE: dict[str, tuple[list[dict[str, Any]], dict[str, dict[str, Any]]]] = {}


def check_bfcl_environment() -> dict[str, Any]:
    try:
        import bfcl_eval

        pkg = Path(bfcl_eval.__file__).parent
        counts: dict[str, int] = {}
        for cat in BFCL_CATEGORIES:
            p = pkg / "data" / f"BFCL_v4_{cat}.json"
            counts[cat] = sum(1 for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()) if p.is_file() else 0
        return {
            "ready": all(v > 0 for v in counts.values()),
            "counts": counts,
            "attribution": BFCL_ATTRIBUTION,
        }
    except Exception as exc:
        return {
            "ready": False,
            "error": f"bfcl_eval_unavailable: {exc}",
            "install_hint": "uv pip install -e '.[v04]'",
        }


def _convert_bfcl_schema(node: Any) -> Any:
    if isinstance(node, dict):
        out: dict[str, Any] = {}
        for k, v in node.items():
            if k == "type" and isinstance(v, str):
                out[k] = _BFCL_TYPE_MAP.get(v.lower(), v.lower())
            elif k in {"optional"}:
                continue
            else:
                out[k] = _convert_bfcl_schema(v)
        if out.get("type") == "array" and "items" not in out:
            out["items"] = {"type": "string"}
        if out.get("type") == "object" and "properties" not in out:
            out["properties"] = {}
        return out
    if isinstance(node, list):
        return [_convert_bfcl_schema(x) for x in node]
    return node


def _load_func_docs(class_name: str) -> list[dict[str, Any]]:
    import bfcl_eval

    with _DATA_LOCK:
        cached = _DOC_CACHE.get(class_name)
        if cached is not None:
            return cached
        pkg = Path(bfcl_eval.__file__).parent
        fname = _CLASS_TO_DOC_FILE.get(class_name)
        if not fname:
            return []
        fpath = pkg / "data" / "multi_turn_func_doc" / fname
        if not fpath.is_file():
            return []
        raw_docs = [
            json.loads(ln)
            for ln in fpath.read_text(encoding="utf-8").splitlines()
            if ln.strip()
        ]
        openai_tools: list[dict[str, Any]] = []
        for doc in raw_docs:
            params = _convert_bfcl_schema(doc.get("parameters") or {"type": "object", "properties": {}})
            if isinstance(params, dict):
                params.setdefault("type", "object")
                params.setdefault("properties", {})
            openai_tools.append(
                {
                    "type": "function",
                    "function": {
                        "name": str(doc["name"]),
                        "description": str(doc.get("description") or f"Call {doc['name']}"),
                        "parameters": params,
                    },
                }
            )
        _DOC_CACHE[class_name] = openai_tools
        return openai_tools


def _load_category(category: str) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]]]:
    import bfcl_eval

    with _DATA_LOCK:
        cached = _CAT_CACHE.get(category)
        if cached is not None:
            return cached
        pkg = Path(bfcl_eval.__file__).parent
        q_path = pkg / "data" / f"BFCL_v4_{category}.json"
        a_path = pkg / "data" / "possible_answer" / f"BFCL_v4_{category}.json"
        questions = [
            json.loads(ln)
            for ln in q_path.read_text(encoding="utf-8").splitlines()
            if ln.strip()
        ]
        answers = {
            str(rec["id"]): rec
            for rec in (
                json.loads(ln)
                for ln in a_path.read_text(encoding="utf-8").splitlines()
                if ln.strip()
            )
        }
        _CAT_CACHE[category] = (questions, answers)
        return questions, answers


def _tool_call_to_bfcl_expr(name: str, args: dict[str, Any]) -> str:
    parts = [f"{k}={repr(v)}" for k, v in args.items()]
    return f"{name}({', '.join(parts)})"


def _cleanup_bfcl_globals(module_dict: dict[str, Any], prefix: str) -> None:
    safe_prefix = re.sub(r"[-./:]", "_", prefix)
    to_del = [k for k in list(module_dict.keys()) if k.startswith(safe_prefix)]
    for k in to_del:
        module_dict.pop(k, None)


def _select_indices(total: int, count: int) -> list[int]:
    if total <= 0 or count <= 0:
        return []
    if count >= total:
        return list(range(total))
    step = total / float(count)
    return [int(i * step) for i in range(count)]


@dataclass
class BFCLMultiTurnCase:
    category: str
    slot_index: int
    profile_mode: str = "v04"
    track: str = "bfcl"
    case_id: str = ""
    description: str = ""

    def __post_init__(self) -> None:
        short = self.category.replace("multi_turn_", "")
        if not self.case_id:
            self.case_id = f"bfcl_{short}_{self.slot_index:02d}"
        if not self.description:
            self.description = f"BFCL v4 {self.category} item #{self.slot_index:02d}"

    def run(self, client: OpenAICompatClient, ctx: RunContext) -> CaseResult:
        try:
            import bfcl_eval.eval_checker.multi_turn_eval.multi_turn_checker as mtc
        except Exception as exc:
            return CaseResult(
                track=self.track,
                track_version=TRACK_VERSIONS["bfcl"],
                case_id=self.case_id,
                repeat=ctx.repeat,
                seed=ctx.seed,
                status="skipped",
                passed=False,
                score=0.0,
                steps=0,
                error=f"bfcl_eval_not_installed: {exc} (install with `uv pip install -e '.[v04]'`)",
            )

        questions, answers = _load_category(self.category)
        per_cat = (
            BFCL_PER_CATEGORY_SMOKE
            if self.profile_mode == "v04-smoke"
            else BFCL_CATEGORY_QUOTAS_V04[self.category]
        )
        idxs = _select_indices(len(questions), per_cat)
        if self.slot_index >= len(idxs):
            return CaseResult(
                track=self.track,
                track_version=TRACK_VERSIONS["bfcl"],
                case_id=self.case_id,
                repeat=ctx.repeat,
                seed=ctx.seed,
                status="skipped",
                passed=False,
                score=0.0,
                steps=0,
                error="bfcl_index_out_of_range",
            )

        entry = questions[idxs[self.slot_index]]
        entry_id = str(entry["id"])
        ans_entry = answers.get(entry_id) or {}
        ground_truth: list[list[str]] = ans_entry.get("ground_truth") or []
        involved_classes: list[str] = list(entry.get("involved_classes") or [])
        initial_config: dict[str, Any] = entry.get("initial_config") or {}
        is_long = self.category == "multi_turn_long_context"

        excluded: set[str] = set(entry.get("excluded_function") or [])
        missed_map: dict[int, set[str]] = {}
        for k_str, fn_list in (entry.get("missed_function") or {}).items():
            try:
                t_idx = int(k_str)
            except ValueError:
                continue
            missed_map[t_idx] = set(fn_list or [])
            excluded.update(fn_list or [])

        all_tools: list[dict[str, Any]] = []
        seen_names: set[str] = set()
        for cls_name in involved_classes:
            for tool_def in _load_func_docs(cls_name):
                tname = tool_def["function"]["name"]
                if tname not in seen_names:
                    seen_names.add(tname)
                    all_tools.append(tool_def)

        run_tag = f"sb_run_{uuid.uuid4().hex[:10]}"
        eval_tag = f"sb_eval_{uuid.uuid4().hex[:10]}"

        user_turns: list[list[dict[str, Any]]] = entry.get("question") or []
        objective_summary = " | ".join(
            str(m.get("content") or "").strip()
            for t_msgs in user_turns
            for m in t_msgs
            if str(m.get("content") or "").strip()
        )[:1200]
        t_abs, t_rel = resolve_transcript_path(ctx, self.track, self.case_id)
        append_transcript_record(
            t_abs,
            {
                "event": "start",
                "track": self.track,
                "case_id": self.case_id,
                "repeat": ctx.repeat,
                "bfcl_id": entry_id,
                "category": self.category,
                "involved_classes": involved_classes,
                "objective_prompt": objective_summary,
            },
        )

        messages: list[dict[str, Any]] = [{"role": "system", "content": BFCL_SYSTEM_PROMPT}]
        decoded_turns: list[list[list[str]]] = []
        max_steps_per_turn = int(ctx.extra.get("max_steps") or 30)
        budget = resolve_track_budget(self.track, ctx.extra)
        wall_budget = budget.wall_timeout_s
        max_case_tokens = budget.max_case_tokens

        t0 = time.perf_counter()
        deadline = (t0 + wall_budget) if wall_budget > 0 else None
        ttfts: list[float] = []
        decode_rates: list[float] = []
        total_prompt = 0
        total_comp = 0
        total_reason = 0
        total_wall = 0.0
        malformed_args = 0
        markup_leaks: list[str] = []
        undeclared_tools: list[str] = []
        total_steps = 0
        stop_reason = "completed"
        completed_cleanly = True

        try:
            for turn_idx, turn_msgs in enumerate(user_turns):
                if turn_idx in missed_map:
                    excluded.difference_update(missed_map[turn_idx])
                    revealed = sorted(missed_map[turn_idx])
                    messages.append(
                        {
                            "role": "user",
                            "content": f"Additional tool(s) are now available: {', '.join(revealed)}.",
                        }
                    )

                active_tools = [t for t in all_tools if t["function"]["name"] not in excluded]
                for msg in turn_msgs:
                    messages.append({"role": msg.get("role", "user"), "content": str(msg.get("content") or "")})

                turn_step_calls: list[list[str]] = []
                step_in_turn = 0
                while True:
                    if wall_budget > 0 and (time.perf_counter() - t0) >= wall_budget:
                        stop_reason = "wall_timeout"
                        completed_cleanly = False
                        break
                    if max_case_tokens > 0 and total_comp >= max_case_tokens:
                        stop_reason = "token_budget_exceeded"
                        completed_cleanly = False
                        break
                    step_in_turn += 1
                    total_steps += 1
                    if step_in_turn > max_steps_per_turn:
                        stop_reason = "step_budget_exceeded"
                        completed_cleanly = False
                        break

                    step_t0 = time.perf_counter()
                    resp = client.chat(
                        messages,
                        tools=active_tools if active_tools else None,
                        temperature=ctx.temperature,
                        max_tokens=step_max_tokens(budget, total_comp),
                        seed=ctx.seed,
                        extra_body=ctx.extra.get("extra_body"),
                        deadline=deadline,
                    )
                    tel = resp.telemetry
                    if tel.ttft_s is not None:
                        ttfts.append(tel.ttft_s)
                    if tel.decode_tok_s is not None:
                        decode_rates.append(tel.decode_tok_s)
                    total_prompt += tel.prompt_tokens
                    total_comp += tel.completion_tokens
                    total_reason += tel.reasoning_tokens
                    total_wall += tel.total_s
                    malformed_args += tel.malformed_tool_args
                    markup_leaks.extend(tel.markup_leaks)
                    undeclared_tools.extend(tel.undeclared_tools)

                    sr, clean = classify_response_stop_reason(resp)
                    if not clean:
                        stop_reason = sr
                        completed_cleanly = False

                    assistant_msg: dict[str, Any] = {"role": "assistant", "content": resp.content or ""}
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

                    if not resp.tool_calls:
                        append_transcript_record(
                            t_abs,
                            {
                                "event": "step",
                                "step": total_steps,
                                "turn": turn_idx,
                                "step_in_turn": step_in_turn,
                                "elapsed_s": round(time.perf_counter() - t0, 2),
                                "step_s": round(time.perf_counter() - step_t0, 2),
                                "ttft_s": tel.ttft_s,
                                "decode_tok_s": tel.decode_tok_s,
                                "prompt_tokens": tel.prompt_tokens,
                                "completion_tokens": tel.completion_tokens,
                                "reasoning_tokens": tel.reasoning_tokens,
                                "visible_tokens": max(0, tel.completion_tokens - tel.reasoning_tokens),
                                "finish_reason": tel.finish_reason,
                                "stop_reason": sr,
                                "reasoning": resp.reasoning,
                                "assistant_text": resp.content,
                                "tool_calls": [],
                            },
                        )
                        break

                    exprs: list[str] = []
                    for tc in resp.tool_calls:
                        args_dict = tc.arguments if isinstance(tc.arguments, dict) else {}
                        exprs.append(_tool_call_to_bfcl_expr(tc.name, args_dict))
                    turn_step_calls.append(exprs)

                    try:
                        exec_outs, _ = mtc.execute_multi_turn_func_call(
                            func_call_list=exprs,
                            initial_config=initial_config,
                            involved_classes=involved_classes,
                            model_name=run_tag,
                            test_entry_id=entry_id,
                            long_context=is_long,
                            is_evaL_run=False,
                        )
                    except Exception as exc:
                        exec_outs = [json.dumps({"error": f"{type(exc).__name__}: {exc}"}) for _ in exprs]

                    recorded_tcs: list[dict[str, Any]] = []
                    for idx_tc, tc in enumerate(resp.tool_calls):
                        out_str = str(exec_outs[idx_tc]) if idx_tc < len(exec_outs) else "{}"
                        recorded_tcs.append(
                            {
                                "name": tc.name,
                                "arguments": tc.arguments,
                                "malformed": tc.malformed,
                                "output": out_str[:1200],
                            }
                        )
                        messages.append(
                            {
                                "role": "tool",
                                "tool_call_id": tc.id,
                                "name": tc.name,
                                "content": out_str,
                            }
                        )

                    append_transcript_record(
                        t_abs,
                        {
                            "event": "step",
                            "step": total_steps,
                            "turn": turn_idx,
                            "step_in_turn": step_in_turn,
                            "elapsed_s": round(time.perf_counter() - t0, 2),
                            "step_s": round(time.perf_counter() - step_t0, 2),
                            "ttft_s": tel.ttft_s,
                            "decode_tok_s": tel.decode_tok_s,
                            "prompt_tokens": tel.prompt_tokens,
                            "completion_tokens": tel.completion_tokens,
                            "reasoning_tokens": tel.reasoning_tokens,
                            "visible_tokens": max(0, tel.completion_tokens - tel.reasoning_tokens),
                            "finish_reason": tel.finish_reason,
                            "stop_reason": sr,
                            "reasoning": resp.reasoning,
                            "assistant_text": resp.content,
                            "tool_calls": recorded_tcs,
                        },
                    )

                    if not clean:
                        break
                    if max_case_tokens > 0 and total_comp >= max_case_tokens:
                        stop_reason = "token_budget_exceeded"
                        completed_cleanly = False
                        break

                decoded_turns.append(turn_step_calls)
                if not completed_cleanly:
                    break

            while len(decoded_turns) < len(ground_truth):
                decoded_turns.append([])
            try:
                check_res = mtc.multi_turn_checker(
                    decoded_turns,
                    ground_truth,
                    entry,
                    self.category,
                    eval_tag,
                )
                valid = bool(check_res.get("valid", False))
                error_msg = check_res.get("error_message") or check_res.get("error_type")
            except Exception as exc:
                check_res = {"valid": False, "error_type": type(exc).__name__, "error_message": str(exc)}
                valid = False
                error_msg = f"checker_exception:{type(exc).__name__}: {exc}"
        finally:
            _cleanup_bfcl_globals(mtc.__dict__, run_tag)
            _cleanup_bfcl_globals(mtc.__dict__, eval_tag)

        final_valid = valid and completed_cleanly
        failure_reasons = [] if valid else [str(error_msg or "bfcl_state_or_response_mismatch")]
        if not completed_cleanly:
            failure_reasons.append(f"stop_reason:{stop_reason}")
        append_transcript_record(
            t_abs,
            {
                "event": "grade",
                "bfcl_id": entry_id,
                "valid": final_valid,
                "completed_cleanly": completed_cleanly,
                "stop_reason": stop_reason,
                "failure_reasons": failure_reasons,
            },
        )

        return CaseResult(
            track=self.track,
            track_version=TRACK_VERSIONS["bfcl"],
            case_id=self.case_id,
            repeat=ctx.repeat,
            seed=ctx.seed,
            status="pass" if final_valid else "fail",
            passed=final_valid,
            score=1.0 if final_valid else 0.0,
            checks_passed=1 if final_valid else 0,
            checks_total=1,
            steps=total_steps,
            stop_reason=stop_reason,
            completed_cleanly=completed_cleanly,
            transcript_path=t_rel,
            telemetry={
                "ttft_s": statistics.median(ttfts) if ttfts else None,
                "decode_tok_s": statistics.median(decode_rates) if decode_rates else None,
                "total_s": total_wall,
                "prompt_tokens": total_prompt,
                "completion_tokens": total_comp,
                "reasoning_tokens": total_reason,
                "visible_tokens": max(0, total_comp - total_reason),
                "malformed_tool_args": malformed_args,
                "markup_leaks": markup_leaks,
                "undeclared_tools": undeclared_tools,
            },
            details={
                "bfcl_id": entry_id,
                "category": self.category,
                "objective": objective_summary,
                "involved_classes": involved_classes,
                "valid": valid,
                "checker_result": json.loads(json.dumps(check_res, default=str)),
                "failure_reasons": failure_reasons,
                "attribution": BFCL_ATTRIBUTION,
            },
        )


def build_bfcl_cases(*, profile: str = "v04") -> list[BFCLMultiTurnCase]:
    cases: list[BFCLMultiTurnCase] = []
    for cat in BFCL_CATEGORIES:
        per_cat = BFCL_PER_CATEGORY_SMOKE if profile == "v04-smoke" else BFCL_CATEGORY_QUOTAS_V04[cat]
        for i in range(per_cat):
            cases.append(BFCLMultiTurnCase(category=cat, slot_index=i, profile_mode=profile))
    return cases
