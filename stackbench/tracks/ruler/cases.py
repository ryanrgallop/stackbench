from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any

from stackbench import TRACK_VERSIONS
from stackbench.agents.chat_loop import ChatTranscript, run_chat_loop
from stackbench.client import OpenAICompatClient
from stackbench.packs import RunContext
from stackbench.schema import CaseResult
from stackbench.tracks.ruler.generator import RulerSample, generate_ruler_sample
from stackbench.transcripts import resolve_transcript_path, write_chat_transcript

RULER_ATTRIBUTION = "NVIDIA RULER (Hsieh et al., COLM 2024, https://github.com/NVIDIA/RULER, Apache-2.0)"

FAST_DEPTHS = [131_072, 200_000]
FAST_LONG_DEPTHS = [131_072, 200_000, 500_000, 900_000]
FULL_DEPTHS = [32_768, 65_536, 131_072, 200_000, 500_000, 900_000]
DEFAULT_RULER_MAX_TOKENS = 16_384

_TASK_CHECKS: dict[str, int] = {
    "niah_multikey_3": 1,
    "niah_multivalue": 4,
    "niah_multiquery": 4,
    "vt": 5,
    "fwe": 3,
}

_CONTEXT_OVERFLOW_RE = re.compile(
    r"context[_ ]?(?:length|window)|maximum context|max_model_len|exceeds.*(?:context|limit|maximum)|prompt.*too long|input.*too long",
    re.IGNORECASE,
)


def _is_context_overflow_error(error: str | None) -> bool:
    if not error:
        return False
    return bool(_CONTEXT_OVERFLOW_RE.search(error))

FAST_TASKS: tuple[str, ...] = (
    "niah_multikey_3",
    "niah_multivalue",
    "vt",
    "fwe",
)

ALL_TASKS: tuple[str, ...] = (
    "niah_multikey_3",
    "niah_multivalue",
    "niah_multiquery",
    "vt",
    "fwe",
)

RULER_SYSTEM_PROMPT = (
    "You are a precise long-context analysis assistant. Follow the user's instructions strictly "
    "and return only the requested JSON object with exact values extracted from the provided text."
)

_UUID_RE = re.compile(r"\b[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}\b", re.IGNORECASE)
_NUM7_RE = re.compile(r"\b\d{7}\b")
_VAR5_RE = re.compile(r"\b[A-Z]{5}\b")
_WORD5_RE = re.compile(r"\b[a-z]{5}\b")


def _format_depth(tokens: int) -> str:
    if tokens >= 1024 and tokens % 1024 == 0:
        return f"{tokens // 1024}k"
    if tokens >= 1000 and tokens % 1000 == 0:
        return f"{tokens // 1000}k"
    return str(tokens)


def _extract_json(text: str) -> tuple[bool, Any]:
    s = text.strip()
    fence = re.search(r"```(?:json)?\s*([\s\S]*?)```", s, re.IGNORECASE)
    candidate = fence.group(1).strip() if fence else s
    try:
        return True, json.loads(candidate)
    except json.JSONDecodeError:
        m = re.search(r"\{[\s\S]*\}", candidate)
        if m:
            try:
                return True, json.loads(m.group(0))
            except json.JSONDecodeError:
                pass
        return False, None


def grade_ruler_sample(sample: RulerSample, transcript: ChatTranscript) -> tuple[bool, float, int, int, list[str]]:
    """Return (passed, score, checks_passed, checks_total, failure_reasons)."""
    txt = transcript.final_text or ""
    ok_json, data = _extract_json(txt)
    reasons: list[str] = []

    if sample.task == "niah_multikey_3":
        expected_val = str(sample.expected["value"]).lower()
        got: str | None = None
        if ok_json and isinstance(data, dict) and data.get("value") is not None:
            got = str(data.get("value")).strip().lower()
        else:
            uuids = [u.lower() for u in _UUID_RE.findall(txt)]
            if expected_val in uuids:
                got = expected_val
            elif uuids:
                got = uuids[-1]
        if got == expected_val:
            return True, 1.0, 1, 1, []
        reasons.append(f"wrong_uuid:got={got!r},expected={expected_val!r}")
        return False, 0.0, 0, 1, reasons

    if sample.task == "niah_multivalue":
        expected_set = {str(v) for v in sample.expected["values"]}
        found_set: set[str] = set()
        if ok_json and isinstance(data, dict) and isinstance(data.get("values"), list):
            for item in data["values"]:
                m = _NUM7_RE.search(str(item))
                if m:
                    found_set.add(m.group(0))
        else:
            found_set = set(_NUM7_RE.findall(txt))
        matched = len(expected_set & found_set)
        extra = sorted(found_set - expected_set)
        missing = sorted(expected_set - found_set)
        if missing:
            reasons.append(f"missing_values:{missing}")
        if extra:
            reasons.append(f"extra_values:{extra[:5]}")
        passed = len(missing) == 0 and len(extra) == 0
        total = len(expected_set)
        return passed, round(matched / float(total), 4), matched, total, reasons

    if sample.task == "niah_multiquery":
        expected_map: dict[str, str] = {str(k).lower(): str(v) for k, v in sample.expected.items()}
        matched = 0
        if ok_json and isinstance(data, dict):
            norm = {str(k).strip().lower(): str(v).strip() for k, v in data.items()}
            for k, exp_v in expected_map.items():
                got_v = norm.get(k)
                m = _NUM7_RE.search(got_v) if got_v else None
                if m and m.group(0) == exp_v:
                    matched += 1
                else:
                    reasons.append(f"wrong_value_for_{k}:got={got_v!r},expected={exp_v!r}")
        else:
            reasons.append("invalid_json")
        total = len(expected_map)
        passed = matched == total and len(reasons) == 0
        return passed, round(matched / float(total), 4), matched, total, reasons

    if sample.task == "vt":
        expected_vars = {str(v).upper() for v in sample.expected["variables"]}
        found_vars: set[str] = set()
        if ok_json and isinstance(data, dict) and isinstance(data.get("variables"), list):
            for item in data["variables"]:
                tok = str(item).strip().upper()
                if re.fullmatch(r"[A-Z]{5}", tok):
                    found_vars.add(tok)
        else:
            found_vars = {v for v in _VAR5_RE.findall(txt) if v not in {"VALUE", "FINAL", "CHAIN"}}
        matched = len(expected_vars & found_vars)
        missing = sorted(expected_vars - found_vars)
        extra = sorted(found_vars - expected_vars)
        if missing:
            reasons.append(f"missing_vars:{missing}")
        if extra:
            reasons.append(f"extra_vars:{extra[:5]}")
        total = len(expected_vars)
        checks_passed = max(0, matched - len(extra)) if extra else matched
        passed = len(missing) == 0 and len(extra) == 0
        score = round(matched / float(total), 4) if not extra else round(checks_passed / float(total), 4)
        return passed, score, checks_passed, total, reasons

    if sample.task == "fwe":
        expected_top = [str(w).lower() for w in sample.expected["top_words"]]
        expected_set = set(expected_top)
        found_list: list[str] = []
        if ok_json and isinstance(data, dict) and isinstance(data.get("top_words"), list):
            for item in data["top_words"]:
                tok = str(item).strip().lower()
                if re.fullmatch(r"[a-z]{5}", tok) and tok not in found_list:
                    found_list.append(tok)
        else:
            for tok in _WORD5_RE.findall(txt.lower()):
                if tok not in found_list and tok not in {"words", "coded", "first", "three", "exact"}:
                    found_list.append(tok)
        # Grade strictly on top-k candidate list (cap predicted list to len(expected_top) to prevent dumping).
        considered = found_list[: len(expected_top)]
        found_set = set(considered)
        matched = len(expected_set & found_set)
        missing = sorted(expected_set - found_set)
        wrong = [w for w in considered if w not in expected_set]
        if missing:
            reasons.append(f"missing_top_words:{missing}")
        if wrong:
            reasons.append(f"wrong_top_words:{wrong}")
        if len(found_list) > len(expected_top):
            reasons.append(f"too_many_words:{len(found_list)}")
        total = len(expected_set)
        passed = matched == total and len(found_list) == total
        return passed, round(matched / float(total), 4), matched, total, reasons

    raise ValueError(f"Unknown RULER task: {sample.task}")


@dataclass
class RulerCase:
    task: str
    target_tokens: int
    track: str = "ruler"
    case_id: str = ""
    description: str = ""

    def __post_init__(self) -> None:
        d_lbl = _format_depth(self.target_tokens)
        if not self.case_id:
            self.case_id = f"{self.task}_{d_lbl}"
        if not self.description:
            self.description = f"NVIDIA RULER procedural {self.task} probe at ~{d_lbl} tokens"

    def build_sample(self, *, seed: int) -> RulerSample:
        return generate_ruler_sample(task=self.task, target_tokens=self.target_tokens, seed=seed)

    def run(self, client: OpenAICompatClient, ctx: RunContext) -> CaseResult:
        context_window = int(ctx.extra.get("context_window") or 0)
        if context_window <= 0:
            context_window = client.get_model_context_window()
        if context_window > 0 and self.target_tokens > int(0.92 * context_window):
            return CaseResult(
                track=self.track,
                track_version=TRACK_VERSIONS["ruler"],
                case_id=self.case_id,
                repeat=ctx.repeat,
                seed=ctx.seed,
                status="fail",
                passed=False,
                score=0.0,
                checks_passed=0,
                checks_total=_TASK_CHECKS.get(self.task, 1),
                steps=0,
                stop_reason="context_window_exceeded",
                completed_cleanly=True,
                error="exceeds_context_window",
                details={
                    "task": self.task,
                    "target_tokens": self.target_tokens,
                    "context_window": context_window,
                    "max_allowed_tokens": int(0.92 * context_window),
                    "stop_reason": "context_window_exceeded",
                    "completed_cleanly": True,
                    "failure_reasons": ["context_window_exceeded"],
                    "attribution": RULER_ATTRIBUTION,
                },
            )

        base_seed = int(ctx.extra.get("ruler_seed") or 70_000)
        task_offset = ALL_TASKS.index(self.task) * 10_007 if self.task in ALL_TASKS else 0
        sample_seed = base_seed + task_offset + self.target_tokens + (ctx.repeat * 997)
        sample = self.build_sample(seed=sample_seed)

        user_prompt = f"{sample.context}\n\n{sample.question}"
        t_abs, t_rel = resolve_transcript_path(ctx, self.track, self.case_id)
        wall_timeout_s = float(
            ctx.extra.get("wall_timeout_s") or (1800.0 if self.target_tokens >= 200_000 else 600.0)
        )
        max_tokens = int(ctx.extra.get("ruler_max_tokens") or DEFAULT_RULER_MAX_TOKENS)
        transcript = run_chat_loop(
            client=client,
            system_prompt=RULER_SYSTEM_PROMPT,
            user_turns=[user_prompt],
            wall_timeout_s=wall_timeout_s,
            temperature=ctx.temperature,
            max_tokens=max_tokens,
            seed=ctx.seed,
            extra_body=ctx.extra.get("extra_body"),
        )
        if transcript.stop_reason == "infra_error":
            if _is_context_overflow_error(transcript.infra_error):
                write_chat_transcript(
                    t_abs,
                    track=self.track,
                    case_id=self.case_id,
                    repeat=ctx.repeat,
                    system_prompt=RULER_SYSTEM_PROMPT,
                    user_turns=[f"[RULER {self.task} ~{sample.estimated_tokens} tok context omitted]\n\n{sample.question}"],
                    transcript=transcript,
                    passed=False,
                    failure_reasons=["context_window_exceeded"],
                    extra_meta={
                        "task": self.task,
                        "target_tokens": self.target_tokens,
                        "sample_seed": sample_seed,
                        "context_window": context_window,
                        "attribution": RULER_ATTRIBUTION,
                    },
                )
                return CaseResult(
                    track=self.track,
                    track_version=TRACK_VERSIONS["ruler"],
                    case_id=self.case_id,
                    repeat=ctx.repeat,
                    seed=ctx.seed,
                    status="fail",
                    passed=False,
                    score=0.0,
                    checks_passed=0,
                    checks_total=_TASK_CHECKS.get(self.task, 1),
                    steps=transcript.steps,
                    stop_reason="context_window_exceeded",
                    completed_cleanly=True,
                    transcript_path=t_rel,
                    telemetry=transcript.telemetry,
                    error="exceeds_context_window",
                    details={
                        "task": self.task,
                        "target_tokens": self.target_tokens,
                        "estimated_tokens": sample.estimated_tokens,
                        "sample_seed": sample_seed,
                        "context_window": context_window,
                        "stop_reason": "context_window_exceeded",
                        "completed_cleanly": True,
                        "failure_reasons": ["context_window_exceeded"],
                        "server_error": transcript.infra_error,
                        "sample_metadata": sample.metadata,
                        "attribution": RULER_ATTRIBUTION,
                    },
                )
            write_chat_transcript(
                t_abs,
                track=self.track,
                case_id=self.case_id,
                repeat=ctx.repeat,
                system_prompt=RULER_SYSTEM_PROMPT,
                user_turns=[f"[RULER {self.task} ~{sample.estimated_tokens} tok context omitted]\n\n{sample.question}"],
                transcript=transcript,
                passed=False,
                failure_reasons=["infra_error"],
                extra_meta={
                    "task": self.task,
                    "target_tokens": self.target_tokens,
                    "sample_seed": sample_seed,
                    "attribution": RULER_ATTRIBUTION,
                },
            )
            return CaseResult(
                track=self.track,
                track_version=TRACK_VERSIONS["ruler"],
                case_id=self.case_id,
                repeat=ctx.repeat,
                seed=ctx.seed,
                status="infra_error",
                passed=False,
                score=0.0,
                steps=transcript.steps,
                transcript_path=t_rel,
                telemetry=transcript.telemetry,
                error=transcript.infra_error,
            )

        passed, score, checks_passed, checks_total, reasons = grade_ruler_sample(sample, transcript)
        completed_cleanly = transcript.stop_reason == "completed"
        if not completed_cleanly:
            passed = False
            reasons.append(transcript.stop_reason)

        write_chat_transcript(
            t_abs,
            track=self.track,
            case_id=self.case_id,
            repeat=ctx.repeat,
            system_prompt=RULER_SYSTEM_PROMPT,
            user_turns=[f"[RULER {self.task} ~{sample.estimated_tokens} tok context omitted]\n\n{sample.question}"],
            transcript=transcript,
            passed=passed,
            failure_reasons=reasons,
            extra_meta={
                "task": self.task,
                "target_tokens": self.target_tokens,
                "sample_seed": sample_seed,
                "expected": sample.expected,
                "sample_metadata": sample.metadata,
                "attribution": RULER_ATTRIBUTION,
            },
        )
        turn_prompt_tokens = [
            int(s["prompt_tokens"])
            for s in transcript.step_logs
            if isinstance(s.get("prompt_tokens"), (int, float))
        ]
        max_turn_prompt_tokens = (
            max(turn_prompt_tokens)
            if turn_prompt_tokens
            else transcript.telemetry.get("prompt_tokens")
        )
        return CaseResult(
            track=self.track,
            track_version=TRACK_VERSIONS["ruler"],
            case_id=self.case_id,
            repeat=ctx.repeat,
            seed=ctx.seed,
            status="pass" if passed else "fail",
            passed=passed,
            score=score,
            checks_passed=checks_passed,
            checks_total=checks_total,
            steps=transcript.steps,
            stop_reason=transcript.stop_reason,
            completed_cleanly=completed_cleanly,
            transcript_path=t_rel,
            telemetry=transcript.telemetry,
            details={
                "task": self.task,
                "target_tokens": self.target_tokens,
                "estimated_tokens": sample.estimated_tokens,
                "actual_prompt_tokens": max_turn_prompt_tokens,
                "sample_seed": sample_seed,
                "context_window": context_window,
                "stop_reason": transcript.stop_reason,
                "completed_cleanly": completed_cleanly,
                "failure_reasons": reasons,
                "sample_metadata": sample.metadata,
                "attribution": RULER_ATTRIBUTION,
            },
        )


def build_ruler_cases(
    *,
    profile: str = "fast",
    depths: list[int] | None = None,
    include_long: bool = False,
) -> list[RulerCase]:
    if depths is not None:
        chosen = depths
    elif profile == "full":
        chosen = FULL_DEPTHS
    elif include_long:
        chosen = FAST_LONG_DEPTHS
    else:
        chosen = FAST_DEPTHS
    tasks = FAST_TASKS if profile == "fast" else ALL_TASKS
    return [RulerCase(task=t, target_tokens=d) for d in chosen for t in tasks]
