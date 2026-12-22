from __future__ import annotations

import base64
import json
import os
import re
import shutil
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from stackbench import TRACK_VERSIONS
from stackbench.budgets import resolve_track_budget
from stackbench.client import OpenAICompatClient, classify_response_stop_reason
from stackbench.packs import RunContext
from stackbench.schema import CaseResult
from stackbench.transcripts import append_transcript_record, resolve_transcript_path

CHARTQAPRO_REPO = "ahmed-masry/ChartQAPro"
CHARTQAPRO_ATTRIBUTION = (
    "ChartQAPro (Masry et al., 2025, "
    "https://huggingface.co/datasets/ahmed-masry/ChartQAPro, MIT)"
)

CHARTQAPRO_V04_COUNT = 30
CHARTQAPRO_SMOKE_COUNT = 8

_CACHE_LOCK = threading.Lock()
_MANIFEST_CACHE: dict[Path, list[dict[str, Any]]] = {}


def default_image_reading_dir() -> Path:
    env = os.environ.get("STACKBENCH_IMAGE_READING_DIR")
    if env:
        return Path(env).expanduser()
    return Path.home() / ".cache" / "stackbench" / "v04" / "chartqapro"


def _manifest_path(cache_dir: Path | str | None = None) -> Path:
    base = Path(cache_dir).expanduser() if cache_dir else default_image_reading_dir()
    return base / "slice_v04.jsonl"


def setup_image_reading_dataset(dest: Path | None = None) -> dict[str, Any]:
    target_dir = (dest or default_image_reading_dir()).expanduser().resolve()
    img_dir = target_dir / "images"
    img_dir.mkdir(parents=True, exist_ok=True)
    mpath = _manifest_path(target_dir)
    if mpath.is_file() and mpath.stat().st_size > 1_000:
        return {"ok": True, "cached": True, **check_image_reading_environment(cache_dir=target_dir)}

    try:
        import pyarrow.parquet as pq
        from huggingface_hub import hf_hub_download
    except Exception as exc:
        return {
            "ok": False,
            "error": f"deps_unavailable: {exc}",
            "install_hint": "uv pip install -e '.[v04]'",
        }

    try:
        pq_path = hf_hub_download(
            repo_id=CHARTQAPRO_REPO,
            filename="data/test-00000-of-00001.parquet",
            repo_type="dataset",
            local_dir=str(target_dir / "raw"),
        )
        rows = pq.read_table(pq_path).to_pylist()

        # Select clean single-turn questions stratified across Question Type (Factoid, Multi Choice, Unanswerable, etc.).
        by_qtype: dict[str, list[dict[str, Any]]] = {}
        for idx, r in enumerate(rows):
            q_list = r.get("Question")
            a_list = r.get("Answer")
            img_raw = r.get("image")
            if not isinstance(q_list, list) or len(q_list) != 1:
                continue
            if not isinstance(a_list, list) or len(a_list) != 1:
                continue
            if not img_raw:
                continue
            qtype = str(r.get("Question Type") or "Factoid").strip()
            if qtype.lower() == "conversational":
                continue
            rec = {
                "raw_idx": idx,
                "question": str(q_list[0]).strip(),
                "answer": str(a_list[0]).strip(),
                "question_type": qtype,
                "paragraph": str(r.get("Paragraph") or "").strip(),
                "image_bytes": img_raw.get("bytes") if isinstance(img_raw, dict) else bytes(img_raw),
            }
            by_qtype.setdefault(qtype, []).append(rec)

        picked: list[dict[str, Any]] = []
        qtypes = sorted(by_qtype.keys())
        pos = 0
        while len(picked) < CHARTQAPRO_V04_COUNT and qtypes:
            added = False
            for qt in qtypes:
                bucket = by_qtype[qt]
                if pos < len(bucket) and len(picked) < CHARTQAPRO_V04_COUNT:
                    item = bucket[pos]
                    rel_img = f"images/chart_{len(picked):02d}.jpg"
                    (target_dir / rel_img).write_bytes(item["image_bytes"])
                    picked.append(
                        {
                            "item_id": f"chartqapro_{item['raw_idx']}",
                            "question": item["question"],
                            "answer": item["answer"],
                            "question_type": item["question_type"],
                            "paragraph": item["paragraph"],
                            "image_rel": rel_img,
                        }
                    )
                    added = True
            if not added:
                break
            pos += 1

        with mpath.open("w", encoding="utf-8") as fh:
            for rec in picked:
                fh.write(json.dumps(rec, ensure_ascii=True) + "\n")
        with _CACHE_LOCK:
            _MANIFEST_CACHE.pop(mpath.resolve(), None)

        return {
            "ok": True,
            "cached": False,
            "selected_rows": len(picked),
            **check_image_reading_environment(cache_dir=target_dir),
        }
    except Exception as exc:
        return {"ok": False, "error": f"chartqapro_setup_failed: {exc}"}


def _load_manifest(cache_dir: Path | str | None = None) -> list[dict[str, Any]]:
    mpath = _manifest_path(cache_dir).resolve()
    if not mpath.is_file():
        return []
    with _CACHE_LOCK:
        cached = _MANIFEST_CACHE.get(mpath)
        if cached is not None:
            return cached
        rows = [
            json.loads(line)
            for line in mpath.read_text(encoding="utf-8").split("\n")
            if line.strip()
        ]
        _MANIFEST_CACHE[mpath] = rows
        return rows


def check_image_reading_environment(*, cache_dir: Path | str | None = None) -> dict[str, Any]:
    rows = _load_manifest(cache_dir)
    return {
        "ready": len(rows) > 0,
        "path": str(_manifest_path(cache_dir)),
        "rows_available": len(rows),
        "attribution": CHARTQAPRO_ATTRIBUTION,
    }


def _extract_answer(text: str) -> str:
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
    lines = [ln.strip() for ln in s.splitlines() if ln.strip()]
    return lines[-1].strip(" .\"'`*") if lines else ""


def _parse_num(s: str) -> float | None:
    cleaned = s.strip().replace(",", "").replace("$", "").replace("%", "").strip()
    if re.fullmatch(r"-?\d+(?:\.\d+)?", cleaned):
        try:
            return float(cleaned)
        except ValueError:
            return None
    return None


def _extract_mc_options(question: str) -> dict[str, str]:
    options: dict[str, str] = {}
    for line in (question or "").splitlines():
        m = re.match(r"^\s*\(?([a-fA-F])[\)\.:]\s+(.+?)\s*$", line)
        if m:
            options[m.group(1).upper()] = m.group(2).strip()
    return options


def _match_text_or_num(got: str, exp: str, *, rel_tol: float = 0.05) -> bool:
    exp_num = _parse_num(exp)
    if exp_num is not None:
        got_num = _parse_num(got)
        if got_num is None:
            m = re.search(r"-?\d+(?:\.\d+)?", got.replace(",", ""))
            got_num = float(m.group(0)) if m else None
        if got_num is not None:
            tol = max(abs(exp_num) * rel_tol, 1e-6)
            if abs(got_num - exp_num) <= tol:
                return True
            if "%" in exp and abs(got_num * 100.0 - exp_num) <= tol:
                return True

    norm_got = re.sub(r"\s+", " ", re.sub(r"[^a-z0-9.\-% ]+", " ", got.lower())).strip()
    norm_exp = re.sub(r"\s+", " ", re.sub(r"[^a-z0-9.\-% ]+", " ", exp.lower())).strip()
    if norm_got == norm_exp:
        return True
    if rel_tol > 0 and norm_exp and len(norm_exp) >= 3 and re.search(rf"\b{re.escape(norm_exp)}\b", norm_got):
        return True
    return False


def grade_chartqapro_answer(
    raw_response: str,
    expected: str,
    question_type: str,
    question: str = "",
) -> tuple[bool, str]:
    got = _extract_answer(raw_response)
    exp = expected.strip()
    if not got:
        return False, got

    # Unanswerable abstention check
    if "unanswerable" in question_type.lower() or exp.lower() == "unanswerable":
        low = got.lower()
        ok = any(tok in low for tok in ("unanswerable", "cannot be determined", "not shown", "not provided", "insufficient"))
        return ok, got

    # Multiple-choice questions: accept bare letter ("C"), prefixed letter ("c) foo"), or exact matching option text ("foo").
    if "multi choice" in question_type.lower() or re.fullmatch(r"[A-Fa-f]", exp):
        exp_letter = exp.upper()
        if got.strip().upper() == exp_letter:
            return True, got
        m_lead = re.match(r"^\s*\(?([a-fA-F])[\)\.:]\s*", got)
        if m_lead:
            return m_lead.group(1).upper() == exp_letter, got
        options = _extract_mc_options(question)
        opt_text = options.get(exp_letter)
        if opt_text and _match_text_or_num(got.strip(), opt_text, rel_tol=0.0):
            return True, got
        return False, got

    return _match_text_or_num(got, exp), got


@dataclass
class ChartQAProCase:
    index: int
    profile_mode: str = "v04"
    track: str = "image_reading"
    case_id: str = ""
    description: str = ""

    def __post_init__(self) -> None:
        if not self.case_id:
            self.case_id = f"chart_{self.index:02d}"
        if not self.description:
            self.description = f"ChartQAPro dense chart/table reading item #{self.index:02d}"

    def _resolve_row(self, cache_dir: Path | str | None) -> tuple[dict[str, Any] | None, Path]:
        base = Path(cache_dir).expanduser() if cache_dir else default_image_reading_dir()
        rows = _load_manifest(base)
        if not rows:
            return None, base
        if self.profile_mode == "v04-smoke":
            step = max(1, len(rows) // CHARTQAPRO_SMOKE_COUNT)
            smoke = rows[::step][:CHARTQAPRO_SMOKE_COUNT]
            return (smoke[self.index] if self.index < len(smoke) else None), base
        return (rows[self.index] if self.index < len(rows) else None), base

    def run(self, client: OpenAICompatClient, ctx: RunContext) -> CaseResult:
        row, base = self._resolve_row(ctx.extra.get("image_reading_dir"))
        if row is None:
            return CaseResult(
                track=self.track,
                track_version=TRACK_VERSIONS["image_reading"],
                case_id=self.case_id,
                repeat=ctx.repeat,
                seed=ctx.seed,
                status="skipped",
                passed=False,
                score=0.0,
                steps=0,
                error="chartqapro_not_cached (run `stackbench v04 setup`)",
            )

        img_path = base / str(row["image_rel"])
        if not img_path.is_file():
            return CaseResult(
                track=self.track,
                track_version=TRACK_VERSIONS["image_reading"],
                case_id=self.case_id,
                repeat=ctx.repeat,
                seed=ctx.seed,
                status="skipped",
                passed=False,
                score=0.0,
                steps=0,
                error=f"missing_image:{img_path.name}",
            )

        b64 = base64.b64encode(img_path.read_bytes()).decode("ascii")
        extra_para = f"\nContext paragraph: {row['paragraph']}\n" if row.get("paragraph") else ""
        mc_hint = (
            ' For multiple-choice questions, return only the option letter (e.g. {"answer": "C"}).'
            if "multi choice" in str(row.get("question_type", "")).lower()
            else ""
        )
        prompt = (
            f"Inspect the chart/image carefully and answer the question.{extra_para}\n"
            f"Question: {row['question']}\n\n"
            'If the question cannot be answered from the image, return {"answer": "unanswerable"}. '
            f'Otherwise return strict JSON only with the exact concise answer: {{"answer": "<value>"}}.{mc_hint}'
        )
        messages = [
            {
                "role": "system",
                "content": "You are a precise visual data analyst. Read charts, tables, and infographics accurately and respond with strict JSON only.",
            },
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
                ],
            },
        ]

        budget = resolve_track_budget(self.track, ctx.extra)
        deadline = (time.perf_counter() + budget.wall_timeout_s) if budget.wall_timeout_s > 0 else None
        resp = client.chat(
            messages,
            temperature=ctx.temperature,
            seed=ctx.seed,
            max_tokens=budget.max_turn_tokens or None,
            extra_body=ctx.extra.get("extra_body"),
            deadline=deadline,
        )
        stop_reason, clean = classify_response_stop_reason(resp)
        ok, got = grade_chartqapro_answer(
            resp.content,
            str(row["answer"]),
            str(row["question_type"]),
            str(row["question"]),
        )
        final_ok = ok and clean
        failure_reasons = [] if ok else [f"wrong_answer:got={got!r},expected={row['answer']!r}"]
        if not clean:
            failure_reasons.append(f"stop_reason:{stop_reason}")

        t_abs, t_rel = resolve_transcript_path(ctx, self.track, self.case_id)
        run_dir = Path(str(ctx.extra.get("run_dir") or t_abs.parent.parent))
        frame_rel = f"frames/{self.case_id}_r{ctx.repeat}/chart_00{img_path.suffix.lower() or '.jpg'}"
        frame_abs = run_dir / frame_rel
        frame_abs.parent.mkdir(parents=True, exist_ok=True)
        if not frame_abs.exists():
            shutil.copy2(img_path, frame_abs)

        tel = resp.telemetry
        append_transcript_record(
            t_abs,
            {
                "event": "start",
                "track": self.track,
                "case_id": self.case_id,
                "repeat": ctx.repeat,
                "item_id": row["item_id"],
                "question_type": row["question_type"],
                "objective_prompt": row["question"],
                "image_paths": [frame_rel],
            },
        )
        append_transcript_record(
            t_abs,
            {
                "event": "step",
                "step": 1,
                "item_id": row["item_id"],
                "question_type": row["question_type"],
                "question": row["question"],
                "expected": row["answer"],
                "got": got,
                "passed": ok,
                "elapsed_s": round(float(tel.total_s or 0.0), 2),
                "step_s": round(float(tel.total_s or 0.0), 2),
                "ttft_s": tel.ttft_s,
                "decode_tok_s": tel.decode_tok_s,
                "prompt_tokens": tel.prompt_tokens,
                "completion_tokens": tel.completion_tokens,
                "reasoning_tokens": tel.reasoning_tokens,
                "visible_tokens": max(0, tel.completion_tokens - tel.reasoning_tokens),
                "finish_reason": tel.finish_reason,
                "stop_reason": stop_reason,
                "reasoning": resp.reasoning,
                "assistant_text": resp.content,
                "action_summary": f"answer={got!r} (expected {row['answer']!r})",
                "image_paths": [frame_rel],
            },
        )

        return CaseResult(
            track=self.track,
            track_version=TRACK_VERSIONS["image_reading"],
            case_id=self.case_id,
            repeat=ctx.repeat,
            seed=ctx.seed,
            status="pass" if final_ok else "fail",
            passed=final_ok,
            score=1.0 if final_ok else 0.0,
            checks_passed=1 if final_ok else 0,
            checks_total=1,
            steps=1,
            stop_reason=stop_reason,
            completed_cleanly=clean,
            transcript_path=t_rel,
            telemetry=resp.telemetry.to_dict(),
            details={
                "item_id": row["item_id"],
                "question_type": row["question_type"],
                "objective": row["question"],
                "expected": row["answer"],
                "got": got,
                "image_path": frame_rel,
                "failure_reasons": failure_reasons,
                "attribution": CHARTQAPRO_ATTRIBUTION,
            },
        )


def build_image_reading_cases(*, profile: str = "v04") -> list[ChartQAProCase]:
    n = CHARTQAPRO_SMOKE_COUNT if profile == "v04-smoke" else CHARTQAPRO_V04_COUNT
    return [ChartQAProCase(index=i, profile_mode=profile) for i in range(n)]
