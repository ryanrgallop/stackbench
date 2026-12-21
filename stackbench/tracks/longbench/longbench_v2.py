from __future__ import annotations

import json
import os
import re
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from stackbench import TRACK_VERSIONS
from stackbench.agents.chat_loop import run_chat_loop
from stackbench.client import InfraError, OpenAICompatClient
from stackbench.packs import RunContext
from stackbench.schema import CaseResult
from stackbench.tracks.longctx.generator import estimate_bpe_tokens
from stackbench.transcripts import resolve_transcript_path, write_chat_transcript

LONGBENCH_V2_REPO = "zai-org/LongBench-v2"
LONGBENCH_V2_ATTRIBUTION = (
    "LongBench v2 (Bai et al., THUDM / ZhipuAI, 2024, "
    "https://huggingface.co/datasets/zai-org/LongBench-v2, Apache-2.0)"
)

MAX_ESTIMATED_TOKENS = 180_000
DEFAULT_MAX_TOKENS: int | None = 32_768

LONGBENCH_V2_SYSTEM_PROMPT = (
    "You are an expert document and code analyst. Read the provided context carefully and "
    "answer the multiple-choice question. Respond with strict JSON only: "
    '{"answer": "A"} (one of "A", "B", "C", or "D").'
)

# Priority domains matching real-world long-document, legal/commercial, multi-doc, structured, and code work.
DOMAIN_QUOTAS_V04: dict[str, int] = {
    "Single-Document QA": 16,
    "Multi-Document QA": 14,
    "Long Structured Data Understanding": 12,
    "Code Repository Understanding": 10,
    "Long Dialogue History Understanding": 8,
}

DOMAIN_QUOTAS_SMOKE: dict[str, int] = {
    "Single-Document QA": 3,
    "Multi-Document QA": 3,
    "Long Structured Data Understanding": 2,
    "Code Repository Understanding": 2,
    "Long Dialogue History Understanding": 2,
}

_CONTEXT_OVERFLOW_RE = re.compile(
    r"context[_ ]?(?:length|window)|maximum context|max_model_len|exceeds.*(?:context|limit|maximum)|prompt.*too long|input.*too long",
    re.IGNORECASE,
)

_CACHE_LOCK = threading.Lock()
_ROW_CACHE: dict[Path, list[dict[str, Any]]] = {}


def default_longbench_dir() -> Path:
    env = os.environ.get("STACKBENCH_LONGBENCH_V2_DIR")
    if env:
        return Path(env).expanduser()
    return Path.home() / ".cache" / "stackbench" / "v04" / "longbench_v2"


def _manifest_path(cache_dir: Path | str | None = None) -> Path:
    base = Path(cache_dir).expanduser() if cache_dir else default_longbench_dir()
    return base / "slice_v04.jsonl"


def _raw_data_path(cache_dir: Path | str | None = None) -> Path:
    base = Path(cache_dir).expanduser() if cache_dir else default_longbench_dir()
    return base / "data.json"


def _select_stratified_rows(
    rows: list[dict[str, Any]],
    quotas: dict[str, int],
    *,
    max_tokens: int = MAX_ESTIMATED_TOKENS,
) -> list[dict[str, Any]]:
    by_domain: dict[str, list[tuple[int, str, dict[str, Any]]]] = {}
    for row in rows:
        domain = str(row.get("domain") or "")
        if domain not in quotas:
            continue
        ctx_text = str(row.get("context") or "")
        est_tok = estimate_bpe_tokens(ctx_text)
        if est_tok > max_tokens or est_tok < 4_000:
            continue
        # Prefer medium/long hard rows first while keeping deterministic ordering by _id.
        diff_rank = 0 if str(row.get("difficulty") or "").lower() == "hard" else 1
        by_domain.setdefault(domain, []).append((diff_rank, str(row.get("_id") or ""), row))

    selected: list[dict[str, Any]] = []
    for domain, quota in quotas.items():
        pool = sorted(by_domain.get(domain, []), key=lambda t: (t[0], t[1]))
        # Interleave across sub_domains for broad coverage (e.g., Legal, Financial, Academic, Technical).
        sub_buckets: dict[str, list[dict[str, Any]]] = {}
        for _, _, r in pool:
            sd = str(r.get("sub_domain") or "other")
            sub_buckets.setdefault(sd, []).append(r)
        picked: list[dict[str, Any]] = []
        sub_keys = sorted(sub_buckets.keys())
        idx = 0
        while len(picked) < quota and sub_keys:
            added = False
            for sk in sub_keys:
                b = sub_buckets[sk]
                if idx < len(b) and len(picked) < quota:
                    picked.append(b[idx])
                    added = True
            if not added:
                break
            idx += 1
        for r in picked:
            rec = dict(r)
            rec["estimated_tokens"] = estimate_bpe_tokens(str(r.get("context") or ""))
            selected.append(rec)

    # Backfill if any domain had fewer rows within [4k, max_tokens] so the slice always meets target total.
    target_total = sum(quotas.values())
    if len(selected) < target_total:
        seen_ids = {str(r.get("_id") or "") for r in selected}
        leftovers: list[tuple[int, str, dict[str, Any]]] = []
        for row in rows:
            rid = str(row.get("_id") or "")
            if rid in seen_ids:
                continue
            est_tok = estimate_bpe_tokens(str(row.get("context") or ""))
            if est_tok > max_tokens or est_tok < 4_000:
                continue
            diff_rank = 0 if str(row.get("difficulty") or "").lower() == "hard" else 1
            leftovers.append((diff_rank, rid, row))
        for _, _, r in sorted(leftovers, key=lambda t: (t[0], t[1])):
            if len(selected) >= target_total:
                break
            rec = dict(r)
            rec["estimated_tokens"] = estimate_bpe_tokens(str(r.get("context") or ""))
            selected.append(rec)
    return selected


def setup_longbench_v2_dataset(dest: Path | None = None) -> dict[str, Any]:
    target_dir = (dest or default_longbench_dir()).expanduser().resolve()
    target_dir.mkdir(parents=True, exist_ok=True)
    mpath = _manifest_path(target_dir)
    if mpath.is_file() and mpath.stat().st_size > 10_000:
        return {"ok": True, "cached": True, **check_longbench_v2_environment(cache_dir=target_dir)}

    try:
        from huggingface_hub import hf_hub_download
    except Exception as exc:
        return {
            "ok": False,
            "error": f"huggingface_hub_unavailable: {exc}",
            "install_hint": "uv pip install -e '.[v04]'",
        }

    try:
        dl_path = hf_hub_download(
            repo_id=LONGBENCH_V2_REPO,
            filename="data.json",
            repo_type="dataset",
            local_dir=str(target_dir),
        )
        raw_rows = json.loads(Path(dl_path).read_text(encoding="utf-8"))
        selected = _select_stratified_rows(raw_rows, DOMAIN_QUOTAS_V04)
        with mpath.open("w", encoding="utf-8") as fh:
            for row in selected:
                fh.write(json.dumps(row, ensure_ascii=True) + "\n")
        with _CACHE_LOCK:
            _ROW_CACHE.pop(mpath.resolve(), None)
        return {"ok": True, "cached": False, "selected_rows": len(selected), **check_longbench_v2_environment(cache_dir=target_dir)}
    except Exception as exc:
        return {"ok": False, "error": f"download_or_slice_failed: {exc}"}


def _load_slice_rows(cache_dir: Path | str | None = None) -> list[dict[str, Any]]:
    mpath = _manifest_path(cache_dir).resolve()
    if not mpath.is_file():
        raw_p = _raw_data_path(cache_dir)
        if raw_p.is_file():
            raw_rows = json.loads(raw_p.read_text(encoding="utf-8"))
            selected = _select_stratified_rows(raw_rows, DOMAIN_QUOTAS_V04)
            mpath.parent.mkdir(parents=True, exist_ok=True)
            with mpath.open("w", encoding="utf-8") as fh:
                for row in selected:
                    fh.write(json.dumps(row, ensure_ascii=True) + "\n")
        else:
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


def check_longbench_v2_environment(*, cache_dir: Path | str | None = None) -> dict[str, Any]:
    rows = _load_slice_rows(cache_dir)
    return {
        "ready": len(rows) > 0,
        "path": str(_manifest_path(cache_dir)),
        "rows_available": len(rows),
        "attribution": LONGBENCH_V2_ATTRIBUTION,
    }


def extract_choice_letter(text: str) -> str | None:
    s = (text or "").strip()
    if not s:
        return None
    fence = re.search(r"```(?:json)?\s*([\s\S]*?)```", s, re.IGNORECASE)
    candidate = fence.group(1).strip() if fence else s
    try:
        obj = json.loads(candidate)
        if isinstance(obj, dict):
            ans = str(obj.get("answer") or "").strip().upper()
            if ans in {"A", "B", "C", "D"}:
                return ans
    except json.JSONDecodeError:
        m_json = re.search(r'\{\s*"answer"\s*:\s*"([ABCD])"\s*\}', candidate, re.IGNORECASE)
        if m_json:
            return m_json.group(1).upper()
    m_ans = re.search(r"(?:final\s+answer|the\s+correct\s+answer\s+is|answer)\s*[:\-]?\s*\(?([ABCD])\)?\b", s, re.IGNORECASE)
    if m_ans:
        return m_ans.group(1).upper()
    if re.fullmatch(r"\(?([ABCD])\)?\.?", s, re.IGNORECASE):
        return re.sub(r"[^ABCD]", "", s.upper())
    return None


@dataclass
class LongBenchV2Case:
    index: int
    profile_mode: str = "v04"
    track: str = "longbench_v2"
    case_id: str = ""
    description: str = ""

    def __post_init__(self) -> None:
        if not self.case_id:
            self.case_id = f"lb2_{self.index:02d}"
        if not self.description:
            self.description = f"LongBench v2 stratified document/reasoning item #{self.index:02d}"

    def _resolve_row(self, cache_dir: Path | str | None) -> dict[str, Any] | None:
        rows = _load_slice_rows(cache_dir)
        if not rows:
            return None
        if self.profile_mode == "v04-smoke":
            smoke_rows = _select_stratified_rows(rows, DOMAIN_QUOTAS_SMOKE)
            return smoke_rows[self.index] if self.index < len(smoke_rows) else None
        return rows[self.index] if self.index < len(rows) else None

    def run(self, client: OpenAICompatClient, ctx: RunContext) -> CaseResult:
        cache_dir = ctx.extra.get("longbench_v2_dir")
        row = self._resolve_row(cache_dir)
        if row is None:
            return CaseResult(
                track=self.track,
                track_version=TRACK_VERSIONS["longbench_v2"],
                case_id=self.case_id,
                repeat=ctx.repeat,
                seed=ctx.seed,
                status="skipped",
                passed=False,
                score=0.0,
                steps=0,
                error="longbench_v2_not_cached (run `stackbench v04 setup`)",
            )

        est_tokens = int(row.get("estimated_tokens") or estimate_bpe_tokens(str(row.get("context") or "")))
        ctx_win = int(ctx.extra.get("context_window") or 0)
        if ctx_win > 0 and est_tokens > int(ctx_win * 0.92):
            return CaseResult(
                track=self.track,
                track_version=TRACK_VERSIONS["longbench_v2"],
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
                details={
                    "item_id": row.get("_id"),
                    "domain": row.get("domain"),
                    "sub_domain": row.get("sub_domain"),
                    "estimated_tokens": est_tokens,
                    "context_window": ctx_win,
                },
            )

        prompt = (
            f"Read the following document/context and answer the question below.\n\n"
            f"<CONTEXT>\n{row['context']}\n</CONTEXT>\n\n"
            f"Question: {row['question']}\n\n"
            f"A. {row['choice_A']}\n"
            f"B. {row['choice_B']}\n"
            f"C. {row['choice_C']}\n"
            f"D. {row['choice_D']}\n\n"
            'Return strict JSON only: {"answer": "A" | "B" | "C" | "D"}.'
        )

        try:
            transcript = run_chat_loop(
                client=client,
                system_prompt=LONGBENCH_V2_SYSTEM_PROMPT,
                user_turns=[prompt],
                temperature=ctx.temperature,
                seed=ctx.seed,
                max_tokens=DEFAULT_MAX_TOKENS,
                extra_body=ctx.extra.get("extra_body"),
                max_steps_per_turn=1,
            )
        except InfraError as exc:
            if _CONTEXT_OVERFLOW_RE.search(str(exc)):
                return CaseResult(
                    track=self.track,
                    track_version=TRACK_VERSIONS["longbench_v2"],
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
                    details={"item_id": row.get("_id"), "domain": row.get("domain"), "estimated_tokens": est_tokens},
                )
            raise

        if transcript.infra_error:
            if _CONTEXT_OVERFLOW_RE.search(transcript.infra_error):
                return CaseResult(
                    track=self.track,
                    track_version=TRACK_VERSIONS["longbench_v2"],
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
                    details={"item_id": row.get("_id"), "domain": row.get("domain"), "estimated_tokens": est_tokens},
                )
            return CaseResult(
                track=self.track,
                track_version=TRACK_VERSIONS["longbench_v2"],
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

        expected = str(row.get("answer") or "").strip().upper()
        got = extract_choice_letter(transcript.final_text)
        ok = got == expected
        failure_reasons = [] if ok else [f"wrong_choice:got={got!r},expected={expected!r}"]

        t_abs, t_rel = resolve_transcript_path(ctx, self.track, self.case_id)
        write_chat_transcript(
            t_abs,
            track=self.track,
            case_id=self.case_id,
            repeat=ctx.repeat,
            system_prompt=LONGBENCH_V2_SYSTEM_PROMPT,
            user_turns=[f"[LongBench-v2 item {row.get('_id')}] {row['question']}"],
            transcript=transcript,
            passed=ok and transcript.completed_cleanly,
            failure_reasons=failure_reasons,
            extra_meta={
                "item_id": row.get("_id"),
                "domain": row.get("domain"),
                "sub_domain": row.get("sub_domain"),
                "difficulty": row.get("difficulty"),
                "estimated_tokens": est_tokens,
                "expected": expected,
                "got": got,
                "attribution": LONGBENCH_V2_ATTRIBUTION,
            },
        )

        return CaseResult(
            track=self.track,
            track_version=TRACK_VERSIONS["longbench_v2"],
            case_id=self.case_id,
            repeat=ctx.repeat,
            seed=ctx.seed,
            status="pass" if ok else "fail",
            passed=ok and transcript.completed_cleanly,
            score=1.0 if ok else 0.0,
            checks_passed=1 if ok else 0,
            checks_total=1,
            steps=transcript.steps,
            stop_reason=transcript.stop_reason,
            completed_cleanly=transcript.completed_cleanly,
            transcript_path=t_rel,
            telemetry=transcript.telemetry,
            details={
                "item_id": row.get("_id"),
                "domain": row.get("domain"),
                "sub_domain": row.get("sub_domain"),
                "difficulty": row.get("difficulty"),
                "estimated_tokens": est_tokens,
                "expected": expected,
                "got": got,
                "failure_reasons": failure_reasons,
                "attribution": LONGBENCH_V2_ATTRIBUTION,
            },
        )


def build_longbench_v2_cases(*, profile: str = "v04") -> list[LongBenchV2Case]:
    n = sum(DOMAIN_QUOTAS_SMOKE.values()) if profile == "v04-smoke" else sum(DOMAIN_QUOTAS_V04.values())
    return [LongBenchV2Case(index=i, profile_mode=profile) for i in range(n)]
