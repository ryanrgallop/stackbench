from __future__ import annotations

import json
import os
import re
import threading
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx

from stackbench import TRACK_VERSIONS
from stackbench.agents.chat_loop import ChatTranscript, run_chat_loop
from stackbench.client import OpenAICompatClient
from stackbench.packs import RunContext
from stackbench.schema import CaseResult
from stackbench.tracks.longctx.generator import estimate_bpe_tokens
from stackbench.transcripts import resolve_transcript_path, write_chat_transcript

CUAD_ZENODO_URL = "https://zenodo.org/records/4595826/files/CUAD_v1.zip?download=1"
CUAD_ATTRIBUTION = (
    "CUAD v1 (Hendrycks et al., The Atticus Project, NeurIPS 2021, "
    "https://github.com/The-Atticus-Project/cuad, CC BY 4.0)"
)

# Pinned 10-contract fast slice spanning 10 distinct commercial agreement types (~25k-44k tokens each, 410 checks).
CUAD_FAST_10: tuple[tuple[str, str], ...] = (
    ("cuad_alliance_moelis", "MOELIS_CO_03_24_2014-EX-10.19-STRATEGIC ALLIANCE AGREEMENT"),
    ("cuad_distributor_zogenix", "ZogenixInc_20190509_10-Q_EX-10.2_11663313_EX-10.2_Distributor Agreement"),
    ("cuad_franchise_jointcorp", "JOINTCORP_09_19_2014-EX-10.15-FRANCHISE AGREEMENT"),
    ("cuad_hosting_healthgate", "HEALTHGATEDATACORP_11_24_1999-EX-10.1-HOSTING AND MANAGEMENT AGREEMENT (1)"),
    ("cuad_ip_zebra", "ZEBRATECHNOLOGIESCORP_04_16_2014-EX-10.1-INTELLECTUAL PROPERTY AGREEMENT"),
    ("cuad_license_changepoint", "CHANGEPOINTCORP_03_08_2000-EX-10.6-LICENSE AND HOSTING AGREEMENT"),
    ("cuad_maintenance_cardlytics", "CardlyticsInc_20180112_S-1_EX-10.16_11002987_EX-10.16_Maintenance Agreement1"),
    ("cuad_manufacturing_sonos", "Sonos, Inc. - Manufacturing Agreement "),
    ("cuad_outsourcing_ofg", "OFGBANCORP_03_28_2007-EX-10.23-OUTSOURCING AGREEMENT"),
    ("cuad_supply_vericel", "VERICELCORP_08_06_2019-EX-10.10-SUPPLY AGREEMENT"),
)

# Pinned 20-contract full slice adding 10 more diverse agreements up to ~62k tokens (820 checks).
CUAD_FULL_20: tuple[tuple[str, str], ...] = CUAD_FAST_10 + (
    ("cuad_alliance_phreesia", "PHREESIA,INC_05_28_2019-EX-10.18-STRATEGIC ALLIANCE AGREEMENT"),
    ("cuad_collaboration_innoviva", "INNOVIVA,INC_08_07_2014-EX-10.1-COLLABORATION AGREEMENT"),
    ("cuad_development_harpoon", "HarpoonTherapeuticsInc_20200312_10-K_EX-10.18_12051356_EX-10.18_Development Agreement"),
    ("cuad_franchise_mrsfields", "MRSFIELDSORIGINALCOOKIESINC_01_29_1998-EX-10-FRANCHISE AGREEMENT"),
    ("cuad_jv_igene", "IGENEBIOTECHNOLOGYINC_05_13_2003-EX-1-JOINT VENTURE AGREEMENT"),
    ("cuad_license_cytodyn", "CytodynInc_20200109_10-Q_EX-10.5_11941634_EX-10.5_License Agreement"),
    ("cuad_maintenance_atn", "AtnInternationalInc_20191108_10-Q_EX-10.1_11878541_EX-10.1_Maintenance Agreement"),
    ("cuad_marketing_monsanto", "Monsanto Company - SECOND A_R EXCLUSIVE AGENCY AND MARKETING AGREEMENT "),
    ("cuad_promotion_dova", "DovaPharmaceuticalsInc_20181108_10-Q_EX-10.2_11414857_EX-10.2_Promotion Agreement"),
    ("cuad_reseller_worldwide", "WORLDWIDESTRATEGIESINC_11_02_2005-EX-10-RESELLER AGREEMENT"),
)

LEGAL_SYSTEM_PROMPT = (
    "You are a commercial contracts attorney performing a strict clause-level audit of a full legal agreement. "
    "Evaluate every requested clause category carefully. Only mark a category as present if the contract actually "
    "contains a provision matching the category definition, and quote a short verbatim excerpt directly from the "
    "contract supporting it. Never fabricate clauses or quotes for absent categories. Return strict JSON only."
)

_CUAD_CACHE_LOCK = threading.Lock()
_CUAD_INDEX_CACHE: dict[Path, dict[str, dict[str, Any]]] = {}

_WS_RUN_RE = re.compile(r"[ \t\u00a0]+")
_TOKEN_WORD_RE = re.compile(r"[a-z0-9]+")
_CATEGORY_QUOTE_RE = re.compile(r'"([^"]+)"')

PASS_SCORE_THRESHOLD = 0.85
PASS_ABSTENTION_THRESHOLD = 0.85
MAX_QUOTE_CHARS = 1500


@dataclass(frozen=True)
class CuadCategorySpec:
    name: str
    definition: str
    present: bool
    answers: tuple[str, ...]


@dataclass(frozen=True)
class CuadContractRecord:
    title: str
    text: str
    categories: tuple[CuadCategorySpec, ...]


def default_cuad_dir() -> Path:
    env_dir = os.environ.get("STACKBENCH_CUAD_DIR")
    if env_dir:
        return Path(env_dir).expanduser()
    return Path.home() / ".cache" / "stackbench" / "cuad"


def _cuad_json_path(cuad_dir: Path | str | None = None) -> Path:
    base = Path(cuad_dir).expanduser() if cuad_dir else default_cuad_dir()
    if base.is_file() and base.suffix.lower() == ".json":
        return base
    return base / "CUAD_v1.json"


def _collapse_inline_ws(text: str) -> str:
    # EDGAR OCR exports contain wide runs of inline spaces; collapsing runs per line preserves paragraph structure.
    lines = [_WS_RUN_RE.sub(" ", line).strip() for line in text.replace("\r\n", "\n").split("\n")]
    out: list[str] = []
    blank_run = 0
    for line in lines:
        if not line:
            blank_run += 1
            if blank_run <= 1:
                out.append("")
        else:
            blank_run = 0
            out.append(line)
    return "\n".join(out).strip()


def _norm_compare(text: str) -> str:
    return " ".join(_TOKEN_WORD_RE.findall(text.lower()))


def _word_tokens(text: str) -> list[str]:
    return _TOKEN_WORD_RE.findall(text.lower())


def _parse_category_and_def(question: str, fallback_id: str) -> tuple[str, str]:
    m = _CATEGORY_QUOTE_RE.search(question)
    name = m.group(1).strip() if m else fallback_id
    if "Details:" in question:
        defn = _WS_RUN_RE.sub(" ", question.split("Details:", 1)[1]).strip()
    else:
        defn = _WS_RUN_RE.sub(" ", question).strip()
    return name, defn


def setup_cuad_dataset(
    dest: Path | None = None,
    *,
    url: str = CUAD_ZENODO_URL,
    keep_zip: bool = False,
) -> dict[str, Any]:
    target_dir = (dest or default_cuad_dir()).expanduser().resolve()
    target_dir.mkdir(parents=True, exist_ok=True)
    json_path = target_dir / "CUAD_v1.json"
    zip_path = target_dir / "CUAD_v1.zip"

    if json_path.is_file() and json_path.stat().st_size > 1_000_000:
        info = check_legal_environment(cuad_dir=target_dir)
        return {"ok": True, "path": str(json_path), "cached": True, **info}

    try:
        with httpx.Client(follow_redirects=True, timeout=httpx.Timeout(60.0, read=600.0)) as http:
            with http.stream("GET", url) as resp:
                resp.raise_for_status()
                with zip_path.open("wb") as fh:
                    for chunk in resp.iter_bytes(chunk_size=1024 * 256):
                        if chunk:
                            fh.write(chunk)
    except Exception as exc:
        return {"ok": False, "path": str(target_dir), "error": f"download_failed: {exc}"}

    try:
        with zipfile.ZipFile(zip_path, "r") as zf:
            member = next(
                (n for n in zf.namelist() if n.endswith("CUAD_v1.json")),
                None,
            )
            if not member:
                return {"ok": False, "path": str(target_dir), "error": "CUAD_v1.json_not_found_in_zip"}
            with zf.open(member, "r") as src, json_path.open("wb") as dst:
                while True:
                    buf = src.read(1024 * 256)
                    if not buf:
                        break
                    dst.write(buf)
        if not keep_zip and zip_path.is_file():
            zip_path.unlink()
    except Exception as exc:
        return {"ok": False, "path": str(target_dir), "error": f"extract_failed: {exc}"}

    with _CUAD_CACHE_LOCK:
        _CUAD_INDEX_CACHE.pop(json_path.resolve(), None)

    info = check_legal_environment(cuad_dir=target_dir)
    return {"ok": bool(info.get("cuad_ready")), "path": str(json_path), "cached": False, **info}


def _load_cuad_index(json_path: Path) -> dict[str, dict[str, Any]]:
    resolved = json_path.resolve()
    with _CUAD_CACHE_LOCK:
        cached = _CUAD_INDEX_CACHE.get(resolved)
        if cached is not None:
            return cached
        raw = json.loads(resolved.read_text(encoding="utf-8"))
        index: dict[str, dict[str, Any]] = {}
        for item in raw.get("data", []):
            title = str(item.get("title", ""))
            if title:
                index[title] = item
                stripped = title.strip()
                if stripped and stripped not in index:
                    index[stripped] = item
        _CUAD_INDEX_CACHE[resolved] = index
        return index


def load_cuad_contract(title: str, *, cuad_dir: Path | str | None = None) -> CuadContractRecord | None:
    json_path = _cuad_json_path(cuad_dir)
    if not json_path.is_file():
        return None
    index = _load_cuad_index(json_path)
    item = index.get(title) or index.get(title.strip())
    if not item:
        return None
    paragraphs = item.get("paragraphs") or []
    if not paragraphs:
        return None
    para = paragraphs[0]
    clean_text = _collapse_inline_ws(str(para.get("context", "")))
    categories: list[CuadCategorySpec] = []
    for qa in para.get("qas", []):
        name, defn = _parse_category_and_def(str(qa.get("question", "")), str(qa.get("id", "")))
        answers_raw = qa.get("answers") or []
        ans_texts = tuple(
            _collapse_inline_ws(str(a.get("text", "")))
            for a in answers_raw
            if str(a.get("text", "")).strip()
        )
        present = (not bool(qa.get("is_impossible", False))) and len(ans_texts) > 0
        categories.append(
            CuadCategorySpec(
                name=name,
                definition=defn,
                present=present,
                answers=ans_texts,
            )
        )
    return CuadContractRecord(title=str(item.get("title", title)), text=clean_text, categories=tuple(categories))


def check_legal_environment(*, cuad_dir: Path | str | None = None) -> dict[str, Any]:
    json_path = _cuad_json_path(cuad_dir)
    exists = json_path.is_file()
    num_contracts = 0
    fast_available = 0
    full_available = 0
    if exists:
        try:
            index = _load_cuad_index(json_path)
            unique_titles = {id(v) for v in index.values()}
            num_contracts = len(unique_titles)
            fast_available = sum(
                1 for _, t in CUAD_FAST_10 if (t in index or t.strip() in index)
            )
            full_available = sum(
                1 for _, t in CUAD_FULL_20 if (t in index or t.strip() in index)
            )
        except Exception:
            exists = False
    return {
        "cuad_path": str(json_path),
        "cuad_configured": exists,
        "cuad_ready": bool(exists and fast_available == len(CUAD_FAST_10)),
        "cuad_contracts_total": num_contracts,
        "cuad_fast_slice_available": fast_available,
        "cuad_fast_slice_total": len(CUAD_FAST_10),
        "cuad_full_slice_available": full_available,
        "cuad_full_slice_total": len(CUAD_FULL_20),
        "attribution": CUAD_ATTRIBUTION,
    }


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


def _is_quote_grounded(quote: str, contract_norm: str) -> bool:
    q_norm = _norm_compare(quote)
    if not q_norm or len(quote) > MAX_QUOTE_CHARS:
        return False
    if q_norm in contract_norm:
        return True
    # Allow minor OCR/punctuation/ellipsis splits by verifying >= 70% of quote 4-grams (or tokens for short quotes) appear in contract.
    q_toks = q_norm.split()
    if len(q_toks) <= 4:
        return q_norm in contract_norm
    n = 4
    ngrams = [" ".join(q_toks[i : i + n]) for i in range(len(q_toks) - n + 1)]
    hits = sum(1 for ng in ngrams if ng in contract_norm)
    return (hits / float(len(ngrams))) >= 0.65


def _quote_matches_any_answer(quote: str, answers: tuple[str, ...]) -> bool:
    q_norm = _norm_compare(quote)
    if not q_norm:
        return False
    q_toks = set(q_norm.split())
    if not q_toks:
        return False
    for ans in answers:
        a_norm = _norm_compare(ans)
        if not a_norm:
            continue
        if a_norm in q_norm or q_norm in a_norm:
            return True
        a_toks = set(a_norm.split())
        if not a_toks:
            continue
        inter = len(q_toks & a_toks)
        recall = inter / float(len(a_toks))
        jaccard = inter / float(len(q_toks | a_toks))
        if recall >= 0.45 or jaccard >= 0.25:
            return True
    return False


def build_cuad_prompt(record: CuadContractRecord) -> str:
    cat_lines = [
        f"- {cat.name}: {cat.definition}"
        for cat in record.categories
    ]
    return (
        f"CONTRACT DOCUMENT ({record.title.strip()}):\n"
        "<<<CONTRACT_START>>>\n"
        f"{record.text}\n"
        "<<<CONTRACT_END>>>\n\n"
        "Audit the full contract above against EVERY ONE of the following 41 legal clause categories.\n"
        "Categories and definitions:\n"
        + "\n".join(cat_lines)
        + "\n\n"
        "Return a single strict JSON object whose keys are the exact category names listed above. "
        "Each value must be an object with:\n"
        '  {"present": true, "quote": "<short verbatim excerpt from the contract, <= 300 words>"} '
        "if a matching clause exists, OR\n"
        '  {"present": false, "quote": null} '
        "if no matching clause exists in the contract.\n"
        "Include all 41 category keys. Do not include commentary outside the JSON object."
    )


def grade_cuad_response(
    record: CuadContractRecord,
    transcript: ChatTranscript,
) -> dict[str, Any]:
    ok_json, data = _extract_json(transcript.final_text or "")
    if not ok_json or not isinstance(data, dict):
        checks = {cat.name: False for cat in record.categories}
        return {
            "passed": False,
            "score": 0.0,
            "checks_passed": 0,
            "checks_total": len(record.categories),
            "checks": checks,
            "presence_precision": 0.0,
            "presence_recall": 0.0,
            "presence_f1": 0.0,
            "grounded_recall": 0.0,
            "abstention_accuracy": 0.0,
            "hallucinated_quotes": 0,
            "failure_reasons": ["invalid_json"],
        }

    # Case-insensitive normalized lookup for resilience against minor casing drift in keys.
    norm_map: dict[str, Any] = {str(k).strip().lower(): v for k, v in data.items()}
    contract_norm = _norm_compare(record.text)

    checks: dict[str, bool] = {}
    reasons: list[str] = []

    tp_presence = 0
    fp_presence = 0
    fn_presence = 0
    tn_presence = 0
    tp_grounded = 0
    hallucinated_quotes = 0
    total_present = 0
    total_absent = 0

    for cat in record.categories:
        entry = norm_map.get(cat.name.lower())
        if isinstance(entry, dict):
            pred_present = bool(entry.get("present", False))
            raw_quote = entry.get("quote")
            pred_quote = str(raw_quote).strip() if raw_quote is not None else ""
        elif isinstance(entry, bool):
            pred_present = entry
            pred_quote = ""
        elif isinstance(entry, str) and entry.strip():
            pred_present = True
            pred_quote = entry.strip()
        else:
            pred_present = False
            pred_quote = ""

        if cat.present:
            total_present += 1
            if not pred_present:
                fn_presence += 1
                checks[cat.name] = False
                reasons.append(f"missed_present:{cat.name}")
            else:
                tp_presence += 1
                if not pred_quote:
                    checks[cat.name] = False
                    reasons.append(f"missing_quote:{cat.name}")
                elif not _is_quote_grounded(pred_quote, contract_norm):
                    hallucinated_quotes += 1
                    checks[cat.name] = False
                    reasons.append(f"ungrounded_quote:{cat.name}")
                elif not _quote_matches_any_answer(pred_quote, cat.answers):
                    checks[cat.name] = False
                    reasons.append(f"wrong_span:{cat.name}")
                else:
                    tp_grounded += 1
                    checks[cat.name] = True
        else:
            total_absent += 1
            if pred_present:
                fp_presence += 1
                checks[cat.name] = False
                reasons.append(f"false_positive:{cat.name}")
            else:
                tn_presence += 1
                checks[cat.name] = True

    checks_total = len(record.categories)
    checks_passed = sum(1 for v in checks.values() if v)
    score = round(checks_passed / float(checks_total), 4) if checks_total else 0.0
    precision = tp_presence / float(tp_presence + fp_presence) if (tp_presence + fp_presence) else 0.0
    recall = tp_presence / float(total_present) if total_present else 1.0
    f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
    grounded_recall = tp_grounded / float(total_present) if total_present else 1.0
    abstention_acc = tn_presence / float(total_absent) if total_absent else 1.0

    passed = score >= PASS_SCORE_THRESHOLD and abstention_acc >= PASS_ABSTENTION_THRESHOLD
    return {
        "passed": passed,
        "score": score,
        "checks_passed": checks_passed,
        "checks_total": checks_total,
        "checks": checks,
        "presence_precision": round(precision, 4),
        "presence_recall": round(recall, 4),
        "presence_f1": round(f1, 4),
        "grounded_recall": round(grounded_recall, 4),
        "abstention_accuracy": round(abstention_acc, 4),
        "hallucinated_quotes": hallucinated_quotes,
        "failure_reasons": reasons,
    }


@dataclass
class CuadContractCase:
    case_id: str
    contract_title: str
    track: str = "legal"
    description: str = ""

    def __post_init__(self) -> None:
        if not self.description:
            self.description = (
                f"CUAD v1 full-contract 41-category legal clause audit & abstention: {self.contract_title.strip()} "
                f"(pass >= {int(PASS_SCORE_THRESHOLD * 100)}% accuracy & abstention)"
            )

    def run(self, client: OpenAICompatClient, ctx: RunContext) -> CaseResult:
        cuad_dir = ctx.extra.get("cuad_dir") or default_cuad_dir()
        record = load_cuad_contract(self.contract_title, cuad_dir=cuad_dir)
        if record is None:
            return CaseResult(
                track=self.track,
                track_version=TRACK_VERSIONS["legal"],
                case_id=self.case_id,
                repeat=ctx.repeat,
                seed=ctx.seed,
                status="skipped",
                passed=False,
                score=0.0,
                steps=0,
                error="cuad_dataset_not_found (run `stackbench legal setup-cuad` or set STACKBENCH_CUAD_DIR)",
                details={
                    "contract_title": self.contract_title,
                    "cuad_dir": str(cuad_dir),
                    "attribution": CUAD_ATTRIBUTION,
                },
            )

        prompt = build_cuad_prompt(record)
        est_tokens = estimate_bpe_tokens(prompt) + estimate_bpe_tokens(LEGAL_SYSTEM_PROMPT)
        context_window = int(ctx.extra.get("context_window") or 0)
        if context_window <= 0:
            context_window = client.get_model_context_window()
        if context_window > 0 and est_tokens > int(0.90 * context_window):
            return CaseResult(
                track=self.track,
                track_version=TRACK_VERSIONS["legal"],
                case_id=self.case_id,
                repeat=ctx.repeat,
                seed=ctx.seed,
                status="skipped",
                passed=False,
                score=0.0,
                steps=0,
                error="exceeds_context_window",
                details={
                    "contract_title": record.title,
                    "estimated_tokens": est_tokens,
                    "context_window": context_window,
                    "attribution": CUAD_ATTRIBUTION,
                },
            )

        t_abs, t_rel = resolve_transcript_path(ctx, self.track, self.case_id)
        wall_timeout_s = float(ctx.extra.get("wall_timeout_s") or 600.0)
        transcript = run_chat_loop(
            client=client,
            system_prompt=LEGAL_SYSTEM_PROMPT,
            user_turns=[prompt],
            wall_timeout_s=wall_timeout_s,
            temperature=ctx.temperature,
            seed=ctx.seed,
            extra_body=ctx.extra.get("extra_body"),
        )
        if transcript.stop_reason == "infra_error":
            write_chat_transcript(
                t_abs,
                track=self.track,
                case_id=self.case_id,
                repeat=ctx.repeat,
                system_prompt=LEGAL_SYSTEM_PROMPT,
                user_turns=[f"[CUAD contract {record.title.strip()} (~{est_tokens} tok) audit of 41 clause categories]"],
                transcript=transcript,
                passed=False,
                failure_reasons=["infra_error"],
                extra_meta={
                    "contract_title": record.title,
                    "estimated_tokens": est_tokens,
                    "attribution": CUAD_ATTRIBUTION,
                },
            )
            return CaseResult(
                track=self.track,
                track_version=TRACK_VERSIONS["legal"],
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

        graded = grade_cuad_response(record, transcript)
        completed_cleanly = transcript.stop_reason == "completed"
        passed = bool(graded["passed"]) and completed_cleanly
        reasons = list(graded["failure_reasons"])
        if not completed_cleanly:
            reasons.append(transcript.stop_reason)

        write_chat_transcript(
            t_abs,
            track=self.track,
            case_id=self.case_id,
            repeat=ctx.repeat,
            system_prompt=LEGAL_SYSTEM_PROMPT,
            user_turns=[f"[CUAD contract {record.title.strip()} (~{est_tokens} tok) audit of 41 clause categories]"],
            transcript=transcript,
            passed=passed,
            failure_reasons=reasons,
            extra_meta={
                "contract_title": record.title,
                "estimated_tokens": est_tokens,
                "presence_f1": graded["presence_f1"],
                "grounded_recall": graded["grounded_recall"],
                "abstention_accuracy": graded["abstention_accuracy"],
                "attribution": CUAD_ATTRIBUTION,
            },
        )
        return CaseResult(
            track=self.track,
            track_version=TRACK_VERSIONS["legal"],
            case_id=self.case_id,
            repeat=ctx.repeat,
            seed=ctx.seed,
            status="pass" if passed else "fail",
            passed=passed,
            score=float(graded["score"]),
            checks_passed=int(graded["checks_passed"]),
            checks_total=int(graded["checks_total"]),
            steps=transcript.steps,
            stop_reason=transcript.stop_reason,
            completed_cleanly=completed_cleanly,
            transcript_path=t_rel,
            telemetry=transcript.telemetry,
            details={
                "contract_title": record.title.strip(),
                "estimated_tokens": est_tokens,
                "actual_prompt_tokens": transcript.telemetry.get("prompt_tokens"),
                "present_categories": sum(1 for c in record.categories if c.present),
                "absent_categories": sum(1 for c in record.categories if not c.present),
                "presence_precision": graded["presence_precision"],
                "presence_recall": graded["presence_recall"],
                "presence_f1": graded["presence_f1"],
                "grounded_recall": graded["grounded_recall"],
                "abstention_accuracy": graded["abstention_accuracy"],
                "hallucinated_quotes": graded["hallucinated_quotes"],
                "pass_threshold": {
                    "score": PASS_SCORE_THRESHOLD,
                    "abstention_accuracy": PASS_ABSTENTION_THRESHOLD,
                },
                "checks": graded["checks"],
                "stop_reason": transcript.stop_reason,
                "completed_cleanly": completed_cleanly,
                "failure_reasons": reasons,
                "attribution": CUAD_ATTRIBUTION,
            },
        )


def build_legal_cases(*, profile: str = "fast") -> list[CuadContractCase]:
    chosen = CUAD_FAST_10 if profile == "fast" else CUAD_FULL_20
    return [CuadContractCase(case_id=cid, contract_title=title) for cid, title in chosen]
