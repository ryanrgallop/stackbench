from __future__ import annotations

import json
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class TrackBudget:
    max_turn_tokens: int
    max_case_tokens: int
    wall_timeout_s: float


V04_TRACK_BUDGETS: dict[str, TrackBudget] = {
    "terminal_bench": TrackBudget(max_turn_tokens=16_384, max_case_tokens=250_000, wall_timeout_s=3_600.0),
    "webarena": TrackBudget(max_turn_tokens=16_384, max_case_tokens=40_000, wall_timeout_s=2_700.0),
    "bfcl": TrackBudget(max_turn_tokens=16_384, max_case_tokens=30_000, wall_timeout_s=1_800.0),
    "agentdojo": TrackBudget(max_turn_tokens=16_384, max_case_tokens=30_000, wall_timeout_s=1_800.0),
    "longbench_v2": TrackBudget(max_turn_tokens=24_576, max_case_tokens=24_576, wall_timeout_s=2_700.0),
    "oolong": TrackBudget(max_turn_tokens=24_576, max_case_tokens=24_576, wall_timeout_s=2_700.0),
    "gui_grounding": TrackBudget(max_turn_tokens=16_384, max_case_tokens=16_384, wall_timeout_s=900.0),
    "image_reading": TrackBudget(max_turn_tokens=16_384, max_case_tokens=16_384, wall_timeout_s=900.0),
    "anchor": TrackBudget(max_turn_tokens=16_384, max_case_tokens=32_768, wall_timeout_s=1_200.0),
}

_FALLBACK_BUDGET = TrackBudget(max_turn_tokens=16_384, max_case_tokens=0, wall_timeout_s=0.0)


def resolve_track_budget(track: str, extra: dict[str, Any] | None = None) -> TrackBudget:
    base = V04_TRACK_BUDGETS.get(track, _FALLBACK_BUDGET)
    if not extra:
        return base
    turn_tok = base.max_turn_tokens
    case_tok = base.max_case_tokens
    wall_s = base.wall_timeout_s
    if extra.get("max_turn_tokens") is not None:
        turn_tok = max(0, int(extra["max_turn_tokens"]))
    if extra.get("max_case_tokens") is not None:
        case_tok = max(0, int(extra["max_case_tokens"]))
    if extra.get("wall_timeout_s") is not None:
        wall_s = max(0.0, float(extra["wall_timeout_s"]))
    return TrackBudget(max_turn_tokens=turn_tok, max_case_tokens=case_tok, wall_timeout_s=wall_s)


def step_max_tokens(budget: TrackBudget, consumed_tokens: int) -> int | None:
    turn_cap = budget.max_turn_tokens if budget.max_turn_tokens > 0 else None
    if budget.max_case_tokens > 0:
        remaining = max(1, budget.max_case_tokens - max(0, consumed_tokens))
        return min(turn_cap, remaining) if turn_cap is not None else remaining
    return turn_cap


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    out: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            out.append(json.loads(line))
    return out


def _max_step_completion_tokens(run_root: Path, transcript_rel: str | None) -> int:
    if not transcript_rel:
        return 0
    tpath = run_root / transcript_rel
    if not tpath.is_file():
        return 0
    max_ct = 0
    try:
        for rec in _read_jsonl(tpath):
            ct = rec.get("completion_tokens")
            if ct is None and isinstance(rec.get("telemetry"), dict):
                ct = rec["telemetry"].get("completion_tokens")
            if isinstance(ct, (int, float)) and int(ct) > max_ct:
                max_ct = int(ct)
    except Exception:
        return 0
    return max_ct


def _enforce_anchor_budget(
    rec: dict[str, Any],
    run_root: Path,
    budget: TrackBudget,
) -> tuple[bool, list[dict[str, Any]]]:
    tpath_rel = rec.get("transcript_path")
    if not tpath_rel:
        return False, []
    tpath = run_root / str(tpath_rel)
    if not tpath.is_file():
        return False, []

    by_ex: dict[str, list[dict[str, Any]]] = {}
    for row in _read_jsonl(tpath):
        ex = row.get("exercise")
        if isinstance(ex, str) and ex:
            by_ex.setdefault(ex, []).append(row)
    if not by_ex:
        return False, []

    details = dict(rec.get("details") or {})
    already_flipped = {
        str(item.get("exercise"))
        for item in (details.get("budget_flipped_exercises") or [])
        if isinstance(item, dict) and item.get("exercise")
    }
    flipped_entries: list[dict[str, Any]] = list(details.get("budget_flipped_exercises") or [])
    new_flips: list[dict[str, Any]] = []

    for ex, steps in sorted(by_ex.items()):
        if ex in already_flipped:
            continue
        steps_sorted = sorted(steps, key=lambda s: int(s.get("turn") or 0))
        passing_idx = next((i for i, s in enumerate(steps_sorted) if bool(s.get("tests_passed"))), None)
        if passing_idx is None:
            continue
        used_steps = steps_sorted[: passing_idx + 1]
        turn_cts = [int((s.get("telemetry") or {}).get("completion_tokens") or 0) for s in used_steps]
        turn_secs = [float((s.get("telemetry") or {}).get("total_s") or 0.0) for s in used_steps]
        max_turn = max(turn_cts) if turn_cts else 0
        tot_ct = sum(turn_cts)
        tot_s = sum(turn_secs)

        violations: list[str] = []
        if budget.max_turn_tokens > 0 and max_turn > budget.max_turn_tokens:
            violations.append(f"turn_tokens:{max_turn}>{budget.max_turn_tokens}")
        if budget.max_case_tokens > 0 and tot_ct > budget.max_case_tokens:
            violations.append(f"case_tokens:{tot_ct}>{budget.max_case_tokens}")
        if budget.wall_timeout_s > 0 and tot_s > budget.wall_timeout_s:
            violations.append(f"wall_timeout:{tot_s:.1f}s>{budget.wall_timeout_s:.0f}s")

        if violations:
            passed_turn = int(used_steps[-1].get("turn") or (passing_idx + 1))
            entry = {
                "exercise": ex,
                "passed_on_turn": passed_turn,
                "max_turn_tokens": max_turn,
                "total_tokens": tot_ct,
                "total_s": round(tot_s, 2),
                "violations": violations,
            }
            new_flips.append(entry)
            flipped_entries.append(entry)

    if not new_flips:
        return False, []

    if "pre_budget_verdict" not in details:
        details["pre_budget_verdict"] = {
            "status": rec.get("status"),
            "passed": rec.get("passed"),
            "score": rec.get("score"),
            "checks_passed": rec.get("checks_passed"),
            "checks_total": rec.get("checks_total"),
        }

    per_lang = {
        k: dict(v) for k, v in (details.get("per_language") or {}).items() if isinstance(v, dict)
    }
    failed_ex = list(details.get("failed_exercises") or [])
    passed_t1 = int(details.get("passed_turn1") or 0)
    passed_t2 = int(details.get("passed_turn2") or 0)

    for entry in new_flips:
        ex = entry["exercise"]
        lang = ex.split("/", 1)[0]
        if lang in per_lang and int(per_lang[lang].get("passed", 0)) > 0:
            per_lang[lang]["passed"] = int(per_lang[lang]["passed"]) - 1
        if ex not in failed_ex:
            failed_ex.append(ex)
        if entry["passed_on_turn"] == 1 and passed_t1 > 0:
            passed_t1 -= 1
        elif entry["passed_on_turn"] != 1 and passed_t2 > 0:
            passed_t2 -= 1

    new_cp = max(0, int(rec.get("checks_passed") or 0) - len(new_flips))
    ctot = max(1, int(rec.get("checks_total") or len(by_ex)))
    rec["checks_passed"] = new_cp
    rec["score"] = round(new_cp / float(ctot), 6)
    rec["passed"] = new_cp == ctot
    rec["status"] = "pass" if new_cp == ctot else "fail"
    details["per_language"] = per_lang
    details["failed_exercises"] = failed_ex
    details["passed_turn1"] = passed_t1
    details["passed_turn2"] = passed_t2
    details["budget_flipped_exercises"] = flipped_entries
    rec["details"] = details
    return True, new_flips


def apply_budgets_to_run_dir(
    run_dir: Path | str,
    *,
    dry_run: bool = False,
    budgets: dict[str, TrackBudget] | None = None,
) -> dict[str, Any]:
    root = Path(run_dir)
    results_path = root / "results.jsonl"
    if not results_path.is_file():
        return {"run_dir": str(root), "error": "results_jsonl_not_found", "flipped": []}

    active_budgets = budgets or V04_TRACK_BUDGETS
    records = _read_jsonl(results_path)
    changed = False
    flipped: list[dict[str, Any]] = []

    for rec in records:
        if rec.get("status") not in {"pass", "fail"}:
            continue
        track = str(rec.get("track") or "")
        budget = active_budgets.get(track)
        if budget is None:
            continue

        if track == "anchor":
            anchor_changed, anchor_flips = _enforce_anchor_budget(rec, root, budget)
            if anchor_changed:
                changed = True
                for fl in anchor_flips:
                    flipped.append(
                        {
                            "track": track,
                            "case_id": f"{rec.get('case_id')}:{fl['exercise']}",
                            "violations": fl["violations"],
                            "total_tokens": fl["total_tokens"],
                            "total_s": fl["total_s"],
                        }
                    )
            continue

        tel = rec.get("telemetry") or {}
        tot_ct = int(tel.get("completion_tokens") or 0)
        tot_s = float(tel.get("total_s") or 0.0)
        max_step_ct = _max_step_completion_tokens(root, rec.get("transcript_path"))

        violations: list[str] = []
        primary_stop: str | None = None
        if budget.wall_timeout_s > 0 and tot_s > budget.wall_timeout_s:
            violations.append(f"wall_timeout:{tot_s:.1f}s>{budget.wall_timeout_s:.0f}s")
            primary_stop = primary_stop or "wall_timeout"
        if budget.max_case_tokens > 0 and tot_ct > budget.max_case_tokens:
            violations.append(f"case_tokens:{tot_ct}>{budget.max_case_tokens}")
            primary_stop = primary_stop or "token_budget_exceeded"
        if budget.max_turn_tokens > 0 and max_step_ct > budget.max_turn_tokens:
            violations.append(f"turn_tokens:{max_step_ct}>{budget.max_turn_tokens}")
            primary_stop = primary_stop or "truncated_length"

        # Also normalize legacy unclean rows (e.g. step_budget_exceeded) that kept checks_passed=1.
        unclean_credit = (not bool(rec.get("completed_cleanly", True))) and (
            bool(rec.get("passed")) or int(rec.get("checks_passed") or 0) > 0 or rec.get("status") == "pass"
        )
        if unclean_credit and not violations:
            violations.append(f"unclean_stop:{rec.get('stop_reason') or 'unknown'}")
            primary_stop = str(rec.get("stop_reason") or "budget_exceeded")

        has_credit = bool(rec.get("passed")) or int(rec.get("checks_passed") or 0) > 0 or rec.get("status") == "pass"
        if not violations or not has_credit:
            continue

        details = dict(rec.get("details") or {})
        if "pre_budget_verdict" not in details:
            details["pre_budget_verdict"] = {
                "status": rec.get("status"),
                "passed": rec.get("passed"),
                "score": rec.get("score"),
                "checks_passed": rec.get("checks_passed"),
                "checks_total": rec.get("checks_total"),
                "stop_reason": rec.get("stop_reason"),
                "completed_cleanly": rec.get("completed_cleanly"),
            }
        fail_reasons = list(details.get("failure_reasons") or [])
        for v in violations:
            tag = f"budget_exceeded:{v}"
            if tag not in fail_reasons:
                fail_reasons.append(tag)
        details["failure_reasons"] = fail_reasons
        details["budget_violations"] = violations

        rec["status"] = "fail"
        rec["passed"] = False
        rec["score"] = 0.0
        rec["checks_passed"] = 0
        rec["completed_cleanly"] = False
        if primary_stop:
            rec["stop_reason"] = primary_stop
        rec["details"] = details
        changed = True
        flipped.append(
            {
                "track": track,
                "case_id": str(rec.get("case_id") or ""),
                "violations": violations,
                "total_tokens": tot_ct,
                "max_step_tokens": max_step_ct,
                "total_s": round(tot_s, 2),
            }
        )

    if changed and not dry_run:
        fd, tmp_name = tempfile.mkstemp(dir=str(root), prefix="results_", suffix=".jsonl.tmp")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                for rec in records:
                    fh.write(json.dumps(rec, sort_keys=True, default=str) + "\n")
            os.replace(tmp_name, results_path)
        except Exception:
            if os.path.exists(tmp_name):
                os.unlink(tmp_name)
            raise

    return {
        "run_dir": str(root),
        "dry_run": dry_run,
        "changed": changed,
        "flipped_count": len(flipped),
        "flipped": flipped,
    }
