from __future__ import annotations

import ast
import json
import os
import re
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from stackbench import TRACK_VERSIONS
from stackbench.agents.chat_loop import run_chat_loop
from stackbench.budgets import resolve_track_budget
from stackbench.client import InfraError, OpenAICompatClient
from stackbench.packs import RunContext
from stackbench.schema import CaseResult
from stackbench.transcripts import resolve_transcript_path, write_chat_transcript

OOLONG_REPO = "oolongbench/oolong-synth"
OOLONG_ATTRIBUTION = (
    "OOLONG-synth (Bertsch et al., 2025, "
    "https://huggingface.co/datasets/oolongbench/oolong-synth, MIT)"
)

# Pull only a small subset of validation parquet shards (~150-300 MB total) instead of the full 11.4 GB repo.
OOLONG_SHARD_CANDIDATES: tuple[str, ...] = (
    "data/validation-00000-of-00009.parquet",
    "data/validation-00001-of-00009.parquet",
    "data/validation-00002-of-00009.parquet",
)

OOLONG_V04_COUNT = 40
OOLONG_SMOKE_COUNT = 8
DEFAULT_MAX_TOKENS: int | None = 24_576

OOLONG_SYSTEM_PROMPT = (
    "You are a precise data-aggregation analyst. Carefully inspect every entry in the provided "
    "dataset and answer the question exactly. Return strict JSON only: "
    '{"answer": "<your exact final answer>"}.'
)

_CONTEXT_OVERFLOW_RE = re.compile(
    r"context[_ ]?(?:length|window)|maximum context|max_model_len|exceeds.*(?:context|limit|maximum)|prompt.*too long|input.*too long",
    re.IGNORECASE,
)

_CACHE_LOCK = threading.Lock()
_ROW_CACHE: dict[Path, list[dict[str, Any]]] = {}


def default_oolong_dir() -> Path:
    env = os.environ.get("STACKBENCH_OOLONG_DIR")
    if env:
        return Path(env).expanduser()
    return Path.home() / ".cache" / "stackbench" / "v04" / "oolong"


def _manifest_path(cache_dir: Path | str | None = None) -> Path:
    base = Path(cache_dir).expanduser() if cache_dir else default_oolong_dir()
    return base / "slice_v04.jsonl"


def _parse_gold_answer(raw: Any) -> str:
    if isinstance(raw, list) and raw:
        return str(raw[0]).strip()
    s = str(raw or "").strip()
    if s.startswith("[") and s.endswith("]"):
        try:
            parsed = ast.literal_eval(s)
            if isinstance(parsed, list) and parsed:
                return str(parsed[0]).strip()
        except Exception:
            pass
    return s


def _select_oolong_rows(rows: list[dict[str, Any]], target_count: int = OOLONG_V04_COUNT) -> list[dict[str, Any]]:
    # Filter to meaningful long-context aggregation lengths (8k..131k) with clean answers.
    candidates: list[dict[str, Any]] = []
    for r in rows:
        clen = int(r.get("context_len") or 0)
        if clen < 8_192 or clen > 131_072:
            continue
        ans = _parse_gold_answer(r.get("answer"))
        if not ans:
            continue
        candidates.append(r)

    if not candidates:
        candidates = [r for r in rows if _parse_gold_answer(r.get("answer"))]

    # Stratify across (context_len, task) deterministically by id.
    buckets: dict[tuple[int, str], list[dict[str, Any]]] = {}
    for r in sorted(candidates, key=lambda x: str(x.get("id") or "")):
        key = (int(r.get("context_len") or 0), str(r.get("task") or "other"))
        buckets.setdefault(key, []).append(r)

    keys = sorted(buckets.keys(), key=lambda k: (-k[0], k[1]))
    picked: list[dict[str, Any]] = []
    idx = 0
    while len(picked) < target_count and keys:
        added = False
        for k in keys:
            b = buckets[k]
            if idx < len(b) and len(picked) < target_count:
                r = b[idx]
                picked.append(
                    {
                        "id": str(r.get("id") or ""),
                        "context_len": int(r.get("context_len") or 0),
                        "dataset": str(r.get("dataset") or ""),
                        "task_group": str(r.get("task_group") or ""),
                        "task": str(r.get("task") or ""),
                        "answer_type": str(r.get("answer_type") or ""),
                        "answer": _parse_gold_answer(r.get("answer")),
                        "question": str(r.get("question") or ""),
                        "context_window_text": str(r.get("context_window_text") or ""),
                    }
                )
                added = True
        if not added:
            break
        idx += 1
    return picked


def setup_oolong_dataset(dest: Path | None = None) -> dict[str, Any]:
    target_dir = (dest or default_oolong_dir()).expanduser().resolve()
    target_dir.mkdir(parents=True, exist_ok=True)
    mpath = _manifest_path(target_dir)
    if mpath.is_file() and mpath.stat().st_size > 10_000:
        return {"ok": True, "cached": True, **check_oolong_environment(cache_dir=target_dir)}

    try:
        import pyarrow.parquet as pq
        from huggingface_hub import HfApi, hf_hub_download
    except Exception as exc:
        return {
            "ok": False,
            "error": f"deps_unavailable: {exc}",
            "install_hint": "uv pip install -e '.[v04]'",
        }

    try:
        api = HfApi()
        repo_files = api.list_repo_files(repo_id=OOLONG_REPO, repo_type="dataset")
        val_shards = sorted(f for f in repo_files if f.startswith("data/validation-") and f.endswith(".parquet"))
        shards_to_pull = val_shards[-3:] if len(val_shards) >= 3 else val_shards
        if not shards_to_pull:
            shards_to_pull = list(OOLONG_SHARD_CANDIDATES)

        rows: list[dict[str, Any]] = []
        for shard in shards_to_pull:
            local_p = hf_hub_download(
                repo_id=OOLONG_REPO,
                filename=shard,
                repo_type="dataset",
                local_dir=str(target_dir / "raw"),
            )
            table = pq.read_table(local_p)
            rows.extend(table.to_pylist())

        selected = _select_oolong_rows(rows, OOLONG_V04_COUNT)
        with mpath.open("w", encoding="utf-8") as fh:
            for row in selected:
                fh.write(json.dumps(row, ensure_ascii=True) + "\n")
        with _CACHE_LOCK:
            _ROW_CACHE.pop(mpath.resolve(), None)
        return {"ok": True, "cached": False, "selected_rows": len(selected), **check_oolong_environment(cache_dir=target_dir)}
    except Exception as exc:
        return {"ok": False, "error": f"oolong_setup_failed: {exc}"}


def _load_slice_rows(cache_dir: Path | str | None = None) -> list[dict[str, Any]]:
    mpath = _manifest_path(cache_dir).resolve()
    if not mpath.is_file():
        return []
    with _CACHE_LOCK:
        cached = _ROW_CACHE.get(mpath)
        if cached is not None:
            return cached
        rows = [
            json.loads(line)
            for line in mpath.read_text(encoding="utf-8").split("\n")
            if line.strip()
        ]
        _ROW_CACHE[mpath] = rows
        return rows


def check_oolong_environment(*, cache_dir: Path | str | None = None) -> dict[str, Any]:
    rows = _load_slice_rows(cache_dir)
    return {
        "ready": len(rows) > 0,
        "path": str(_manifest_path(cache_dir)),
        "rows_available": len(rows),
        "attribution": OOLONG_ATTRIBUTION,
    }


def _extract_answer_str(text: str) -> str:
    s = (text or "").strip()
    if not s:
        return ""
    fence = re.search(r"```(?:json)?\s*([\s\S]*?)```", s, re.IGNORECASE)
    candidate = fence.group(1).strip() if fence else s
    try:
        obj = json.loads(candidate)
        if isinstance(obj, dict) and obj.get("answer") is not None:
            return str(obj["answer"]).strip()
    except json.JSONDecodeError:
        m = re.search(r'"answer"\s*:\s*"([^"]+)"', candidate)
        if m:
            return m.group(1).strip()
        m_num = re.search(r'"answer"\s*:\s*(-?\d+(?:\.\d+)?)', candidate)
        if m_num:
            return m_num.group(1).strip()
    # Fallback: last non-empty line, stripping common OOLONG prefixes like "Label: X" / "Answer: X"
    last_line = [ln.strip() for ln in s.splitlines() if ln.strip()][-1]
    if ":" in last_line and len(last_line.split(":", 1)[0]) <= 30:
        last_line = last_line.split(":", 1)[1].strip()
    return last_line.strip(" .\"'`*")


def _norm_token(s: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9.\- ]+", " ", s.lower())).strip()


def grade_oolong_answer(raw_response: str, expected: str, answer_type: str) -> tuple[bool, float, str]:
    got = _extract_answer_str(raw_response)
    exp_clean = expected.strip()
    atype = answer_type.upper()

    if "NUMERIC" in atype or re.fullmatch(r"-?\d+(?:\.\d+)?", exp_clean):
        try:
            exp_val = float(exp_clean)
            m = re.search(r"-?\d+(?:\.\d+)?", got.replace(",", ""))
            if not m:
                return False, 0.0, got
            got_val = float(m.group(0))
            if abs(got_val - exp_val) <= 1e-6:
                return True, 1.0, got
            # Official OOLONG numeric decay score: 0.75 ** |y - y_hat| for partial credit, exact for binary pass.
            decay = 0.75 ** abs(exp_val - got_val)
            return False, round(decay, 4), got
        except ValueError:
            pass

    got_n = _norm_token(got)
    exp_n = _norm_token(exp_clean)
    if got_n == exp_n or (exp_n and re.search(rf"\b{re.escape(exp_n)}\b", got_n)):
        return True, 1.0, got
    return False, 0.0, got


@dataclass
class OolongCase:
    index: int
    profile_mode: str = "v04"
    track: str = "oolong"
    case_id: str = ""
    description: str = ""

    def __post_init__(self) -> None:
        if not self.case_id:
            self.case_id = f"oolong_{self.index:02d}"
        if not self.description:
            self.description = f"OOLONG-synth long-context aggregation item #{self.index:02d}"

    def _resolve_row(self, cache_dir: Path | str | None) -> dict[str, Any] | None:
        rows = _load_slice_rows(cache_dir)
        if not rows:
            return None
        if self.profile_mode == "v04-smoke":
            step = max(1, len(rows) // OOLONG_SMOKE_COUNT)
            smoke = rows[::step][:OOLONG_SMOKE_COUNT]
            return smoke[self.index] if self.index < len(smoke) else None
        return rows[self.index] if self.index < len(rows) else None

    def run(self, client: OpenAICompatClient, ctx: RunContext) -> CaseResult:
        cache_dir = ctx.extra.get("oolong_dir")
        row = self._resolve_row(cache_dir)
        if row is None:
            return CaseResult(
                track=self.track,
                track_version=TRACK_VERSIONS["oolong"],
                case_id=self.case_id,
                repeat=ctx.repeat,
                seed=ctx.seed,
                status="skipped",
                passed=False,
                score=0.0,
                steps=0,
                error="oolong_not_cached (run `stackbench v04 setup`)",
            )

        clen = int(row.get("context_len") or 0)
        ctx_win = int(ctx.extra.get("context_window") or 0)
        if ctx_win > 0 and clen > int(ctx_win * 0.92):
            return CaseResult(
                track=self.track,
                track_version=TRACK_VERSIONS["oolong"],
                case_id=self.case_id,
                repeat=ctx.repeat,
                seed=ctx.seed,
                status="fail",
                passed=False,
                score=0.0,
                checks_passed=0,
                checks_total=1,
                steps=0,
                stop_reason="context_window_exceeded",
                completed_cleanly=True,
                error="exceeds_context_window",
                details={"item_id": row.get("id"), "context_len": clen, "task": row.get("task")},
            )

        prompt = (
            f"{row['context_window_text']}\n\n"
            f"Question: {row['question']}\n\n"
            'Return strict JSON only: {"answer": "<exact answer>"}.'
        )
        budget = resolve_track_budget(self.track, ctx.extra)
        try:
            transcript = run_chat_loop(
                client=client,
                system_prompt=OOLONG_SYSTEM_PROMPT,
                user_turns=[prompt],
                temperature=ctx.temperature,
                seed=ctx.seed,
                max_tokens=budget.max_turn_tokens or None,
                wall_timeout_s=budget.wall_timeout_s,
                max_case_tokens=budget.max_case_tokens,
                extra_body=ctx.extra.get("extra_body"),
                max_steps_per_turn=1,
            )
        except InfraError as exc:
            if _CONTEXT_OVERFLOW_RE.search(str(exc)):
                return CaseResult(
                    track=self.track,
                    track_version=TRACK_VERSIONS["oolong"],
                    case_id=self.case_id,
                    repeat=ctx.repeat,
                    seed=ctx.seed,
                    status="fail",
                    passed=False,
                    score=0.0,
                    checks_passed=0,
                    checks_total=1,
                    steps=0,
                    stop_reason="context_window_exceeded",
                    completed_cleanly=True,
                    error="exceeds_context_window",
                    details={"item_id": row.get("id"), "context_len": clen, "task": row.get("task")},
                )
            raise

        if transcript.infra_error:
            if _CONTEXT_OVERFLOW_RE.search(transcript.infra_error):
                return CaseResult(
                    track=self.track,
                    track_version=TRACK_VERSIONS["oolong"],
                    case_id=self.case_id,
                    repeat=ctx.repeat,
                    seed=ctx.seed,
                    status="fail",
                    passed=False,
                    score=0.0,
                    checks_passed=0,
                    checks_total=1,
                    steps=0,
                    stop_reason="context_window_exceeded",
                    completed_cleanly=True,
                    error="exceeds_context_window",
                    details={"item_id": row.get("id"), "context_len": clen, "task": row.get("task")},
                )
            return CaseResult(
                track=self.track,
                track_version=TRACK_VERSIONS["oolong"],
                case_id=self.case_id,
                repeat=ctx.repeat,
                seed=ctx.seed,
                status="infra_error",
                passed=False,
                score=0.0,
                steps=transcript.steps,
                stop_reason="infra_error",
                completed_cleanly=False,
                error=transcript.infra_error,
            )

        expected = str(row.get("answer") or "")
        ok, partial_score, got = grade_oolong_answer(
            transcript.final_text, expected, str(row.get("answer_type") or "")
        )
        final_ok = ok and transcript.completed_cleanly
        final_score = partial_score if transcript.completed_cleanly else 0.0
        failure_reasons = [] if ok else [f"wrong_answer:got={got!r},expected={expected!r}"]
        if not transcript.completed_cleanly:
            failure_reasons.append(f"stop_reason:{transcript.stop_reason}")

        t_abs, t_rel = resolve_transcript_path(ctx, self.track, self.case_id)
        write_chat_transcript(
            t_abs,
            track=self.track,
            case_id=self.case_id,
            repeat=ctx.repeat,
            system_prompt=OOLONG_SYSTEM_PROMPT,
            user_turns=[f"[OOLONG item {row.get('id')}] {row['question']}"],
            transcript=transcript,
            passed=final_ok,
            failure_reasons=failure_reasons,
            extra_meta={
                "item_id": row.get("id"),
                "context_len": clen,
                "dataset": row.get("dataset"),
                "task": row.get("task"),
                "expected": expected,
                "got": got,
                "oolong_score": final_score,
                "attribution": OOLONG_ATTRIBUTION,
            },
        )

        return CaseResult(
            track=self.track,
            track_version=TRACK_VERSIONS["oolong"],
            case_id=self.case_id,
            repeat=ctx.repeat,
            seed=ctx.seed,
            status="pass" if final_ok else "fail",
            passed=final_ok,
            score=final_score,
            checks_passed=1 if final_ok else 0,
            checks_total=1,
            steps=transcript.steps,
            stop_reason=transcript.stop_reason,
            completed_cleanly=transcript.completed_cleanly,
            transcript_path=t_rel,
            telemetry=transcript.telemetry,
            details={
                "item_id": row.get("id"),
                "context_len": clen,
                "dataset": row.get("dataset"),
                "task": row.get("task"),
                "expected": expected,
                "got": got,
                "oolong_score": partial_score,
                "failure_reasons": failure_reasons,
                "attribution": OOLONG_ATTRIBUTION,
            },
        )


def build_oolong_cases(*, profile: str = "v04") -> list[OolongCase]:
    n = OOLONG_SMOKE_COUNT if profile == "v04-smoke" else OOLONG_V04_COUNT
    return [OolongCase(index=i, profile_mode=profile) for i in range(n)]
