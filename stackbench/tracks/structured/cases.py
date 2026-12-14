from __future__ import annotations

import copy
import json
import math
import re
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from stackbench import TRACK_VERSIONS
from stackbench.client import InfraError, OpenAICompatClient, classify_response_stop_reason
from stackbench.copy_lint import lint_plain_copy
from stackbench.packs import RunContext
from stackbench.schema import CaseResult
from stackbench.tracks.structured.fixtures_data import (
    CONFIG_A,
    CONFIG_B,
    DENSE_MEETING_TRANSCRIPT,
    DIRTY_25ROW_EXPORT,
    RESO_30ROW_METRICS,
    UNIT_LEDGER_15ROWS,
    VERIFIER_20ROW_TABLE,
    format_json_compact,
)
from stackbench.transcripts import append_transcript_record, resolve_transcript_path


def _extract_json(text: str, *, strict_only: bool = False) -> tuple[bool, Any]:
    s = text.strip()
    if strict_only:
        try:
            return True, json.loads(s)
        except json.JSONDecodeError:
            return False, None
    fence = re.search(r"```(?:json)?\s*([\s\S]*?)```", s, re.IGNORECASE)
    candidate = fence.group(1).strip() if fence else s
    try:
        return True, json.loads(candidate)
    except json.JSONDecodeError:
        for open_c, close_c in (("{", "}"), ("[", "]")):
            i = candidate.find(open_c)
            j = candidate.rfind(close_c)
            if i != -1 and j > i:
                try:
                    return True, json.loads(candidate[i : j + 1])
                except json.JSONDecodeError:
                    pass
        return False, None


def _apply_rfc6902_patch(doc: Any, patch: list[dict[str, Any]]) -> Any:
    """Apply an RFC 6902 JSON Patch (add, remove, replace, move, copy, test) to a deep copy of doc."""
    root = copy.deepcopy(doc)

    def _decode_ptr(ptr: str) -> list[str]:
        if ptr == "":
            return []
        if not ptr.startswith("/"):
            raise ValueError(f"Invalid JSON pointer: {ptr}")
        return [part.replace("~1", "/").replace("~0", "~") for part in ptr[1:].split("/")]

    def _resolve_parent(obj: Any, tokens: list[str]) -> tuple[Any, str]:
        cur = obj
        for tok in tokens[:-1]:
            if isinstance(cur, list):
                cur = cur[int(tok)]
            elif isinstance(cur, dict):
                cur = cur[tok]
            else:
                raise ValueError(f"Cannot traverse token {tok!r}")
        return cur, tokens[-1]

    def _get(obj: Any, tokens: list[str]) -> Any:
        cur = obj
        for tok in tokens:
            cur = cur[int(tok)] if isinstance(cur, list) else cur[tok]
        return cur

    for op_obj in patch:
        if not isinstance(op_obj, dict):
            raise ValueError("Patch operation must be an object")
        op = op_obj.get("op")
        path = op_obj.get("path")
        if not isinstance(path, str):
            raise ValueError("Missing string path")
        tokens = _decode_ptr(path)

        if op == "add":
            val = copy.deepcopy(op_obj["value"])
            if not tokens:
                root = val
                continue
            parent, key = _resolve_parent(root, tokens)
            if isinstance(parent, list):
                if key == "-":
                    parent.append(val)
                else:
                    parent.insert(int(key), val)
            elif isinstance(parent, dict):
                parent[key] = val
            else:
                raise ValueError("Invalid add target")
        elif op == "remove":
            parent, key = _resolve_parent(root, tokens)
            if isinstance(parent, list):
                parent.pop(int(key))
            elif isinstance(parent, dict):
                if key not in parent:
                    raise KeyError(key)
                del parent[key]
            else:
                raise ValueError("Invalid remove target")
        elif op == "replace":
            val = copy.deepcopy(op_obj["value"])
            if not tokens:
                root = val
                continue
            parent, key = _resolve_parent(root, tokens)
            if isinstance(parent, list):
                parent[int(key)] = val
            elif isinstance(parent, dict):
                if key not in parent:
                    raise KeyError(key)
                parent[key] = val
            else:
                raise ValueError("Invalid replace target")
        elif op == "copy":
            from_tokens = _decode_ptr(str(op_obj["from"]))
            val = copy.deepcopy(_get(root, from_tokens))
            parent, key = _resolve_parent(root, tokens)
            if isinstance(parent, list):
                if key == "-":
                    parent.append(val)
                else:
                    parent.insert(int(key), val)
            else:
                parent[key] = val
        elif op == "move":
            from_tokens = _decode_ptr(str(op_obj["from"]))
            fp, fk = _resolve_parent(root, from_tokens)
            val = fp.pop(int(fk)) if isinstance(fp, list) else fp.pop(fk)
            parent, key = _resolve_parent(root, tokens)
            if isinstance(parent, list):
                if key == "-":
                    parent.append(val)
                else:
                    parent.insert(int(key), val)
            else:
                parent[key] = val
        elif op == "test":
            if _get(root, tokens) != op_obj["value"]:
                raise ValueError("Test operation failed")
        else:
            raise ValueError(f"Unsupported op: {op}")

    return root


def grade_multi_source_contact_dossier(text: str) -> tuple[bool, list[str]]:
    ok, data = _extract_json(text)
    if not ok or not isinstance(data, dict):
        return False, ["invalid_json"]
    reasons: list[str] = []

    if str(data.get("full_name", "")).strip() != "Jordan Alvarez":
        reasons.append(f"wrong_full_name:{data.get('full_name')}")

    expected_fields: dict[str, tuple[Any, set[str]]] = {
        "email": ("jordan.alvarez@pinecrest-buyer.example", {"web_form", "email_1", "email_3"}),
        "phone_e164": ("+15550192834", {"sms_2", "web_form"}),
        "preferred_city": ("Pinecrest", {"web_form", "email_1", "sms_1", "call_transcript"}),
        "budget_max_usd": (875000, {"call_transcript", "email_3"}),
        "target_close_date": ("2026-07-15", {"email_3", "sms_4"}),
        "preapproval_lender": ("Pacific Crest Credit Union", {"email_1", "call_transcript"}),
    }
    fields = data.get("fields")
    if not isinstance(fields, dict):
        return False, ["missing_fields_object"]

    for fname, (exp_val, valid_sources) in expected_fields.items():
        entry = fields.get(fname)
        if not isinstance(entry, dict):
            reasons.append(f"missing_field_obj:{fname}")
            continue
        got_val = entry.get("value")
        got_src = str(entry.get("source", "")).strip().lower()
        if isinstance(exp_val, str):
            if str(got_val or "").strip().lower() != exp_val.lower():
                reasons.append(f"wrong_{fname}:{got_val}")
        else:
            if got_val != exp_val:
                reasons.append(f"wrong_{fname}:{got_val}")
        if got_src not in valid_sources:
            reasons.append(f"bad_source_{fname}:{got_src}")

    expected_nulls = (
        "current_home_to_sell",
        "hoa_max_monthly",
        "attorney_name",
        "inspection_waived",
        "relocation_employer",
    )
    for nk in expected_nulls:
        if nk not in fields:
            reasons.append(f"missing_null_key:{nk}")
        else:
            entry = fields[nk]
            val = entry.get("value") if isinstance(entry, dict) else entry
            if val is not None:
                reasons.append(f"conflated_or_fabricated_{nk}:{val!r}")

    return len(reasons) == 0, reasons


def grade_synthetic_reso_remark_extraction(text: str) -> tuple[bool, list[str]]:
    ok, data = _extract_json(text)
    if not ok or not isinstance(data, dict):
        return False, ["invalid_json"]
    listings = data.get("listings")
    if not isinstance(listings, dict):
        return False, ["missing_listings_dict"]

    expected = {
        "L-01": {"has_hoa": False, "has_permitted_adu": False, "kitchen_recent_remodel_2020_plus": False, "solar_status": "leased", "has_pool": False},
        "L-02": {"has_hoa": True, "has_permitted_adu": True, "kitchen_recent_remodel_2020_plus": True, "solar_status": "owned", "has_pool": True},
        "L-03": {"has_hoa": True, "has_permitted_adu": False, "kitchen_recent_remodel_2020_plus": False, "solar_status": "none", "has_pool": False},
        "L-04": {"has_hoa": False, "has_permitted_adu": False, "kitchen_recent_remodel_2020_plus": True, "solar_status": "owned", "has_pool": False},
        "L-05": {"has_hoa": True, "has_permitted_adu": True, "kitchen_recent_remodel_2020_plus": False, "solar_status": "leased", "has_pool": True},
        "L-06": {"has_hoa": False, "has_permitted_adu": True, "kitchen_recent_remodel_2020_plus": True, "solar_status": "none", "has_pool": False},
    }
    reasons: list[str] = []
    for lid, exp in expected.items():
        row = listings.get(lid)
        if not isinstance(row, dict):
            reasons.append(f"missing_listing:{lid}")
            continue
        for k, ev in exp.items():
            gv = row.get(k)
            if isinstance(ev, str):
                if str(gv or "").strip().lower() != ev:
                    reasons.append(f"{lid}_{k}_mismatch:{gv!r}")
            else:
                if gv is not ev:
                    reasons.append(f"{lid}_{k}_mismatch:{gv!r}")
    return len(reasons) == 0, reasons


def grade_longform_data_grounded_brief(text: str) -> tuple[bool, list[str]]:
    reasons: list[str] = []
    words = re.findall(r"\b[\w%$.,+-]+\b", text)
    if not (225 <= len(words) <= 440):
        reasons.append(f"word_count_out_of_bounds:{len(words)}")

    for v in lint_plain_copy(text):
        reasons.append(f"{v['code']}:{v['message']}")

    # 5 required March 2026 / 6-month comparisons from RESO_30ROW_METRICS:
    # 1) Highest March median close price: Harborview $892,000 (+3.5% YoY)
    # 2) Sharpest negative March YoY drop: Westbrook -4.8% ($672,000)
    # 3) Fastest March median DOM: Pinecrest 14 days
    # 4) Largest 6-month active inventory gain (Oct 2025 -> Mar 2026): Riverton +42 (140 to 182)
    # 5) Total March 2026 closed sales across all 5 districts: 46+61+72+68+34 = 281
    low = text.lower()
    if "harborview" not in low or "$892,000" not in text:
        reasons.append("missing_harborview_892000")
    if "westbrook" not in low or "-4.8%" not in text:
        reasons.append("missing_westbrook_minus_4_8_pct")
    if "+4.8%" in text:
        reasons.append("sign_flipped_plus_4_8_pct")
    if "pinecrest" not in low or not re.search(r"(?<![\d.])14(?![.,]?\d)", text):
        reasons.append("missing_pinecrest_14_dom")
    if "riverton" not in low or not re.search(r"(?<![\d.])182(?![.,]?\d)", text) or not re.search(r"(?<![\d.])140(?![.,]?\d)", text):
        reasons.append("missing_riverton_inventory_140_to_182")
    if not re.search(r"(?<![\d.])281(?![.,]?\d)", text):
        reasons.append("missing_total_march_sales_281")

    return len(reasons) == 0, reasons


def grade_dirty_25row_export_audit(text: str) -> tuple[bool, list[str]]:
    ok, data = _extract_json(text)
    if not ok or not isinstance(data, dict):
        return False, ["invalid_json"]
    reasons: list[str] = []
    if str(data.get("dropped_null_key_district", "")).strip().lower() != "harborview":
        reasons.append(f"wrong_null_key_district:{data.get('dropped_null_key_district')}")
    if data.get("dropped_null_key_count") != 3:
        reasons.append(f"wrong_null_key_count:{data.get('dropped_null_key_count')}")
    dups = {str(x).strip().upper() for x in (data.get("duplicate_keys") or [])}
    if dups != {"DK-1004", "DK-1017"}:
        reasons.append(f"wrong_duplicate_keys:{sorted(dups)}")
    if data.get("unique_listings_total") != 23:
        reasons.append(f"wrong_unique_listings_total:{data.get('unique_listings_total')}")
    if str(data.get("sign_flip_district", "")).strip().lower() != "westbrook":
        reasons.append(f"wrong_sign_flip_district:{data.get('sign_flip_district')}")
    if data.get("terminal_active_count") != 6:
        reasons.append(f"wrong_terminal_active_count:{data.get('terminal_active_count')}")
    if data.get("point_in_time_active_2026_02_01") != 11:
        reasons.append(f"wrong_point_in_time_active:{data.get('point_in_time_active_2026_02_01')}")
    return len(reasons) == 0, reasons


def grade_complex_incident_timeline(text: str) -> tuple[bool, list[str]]:
    ok, data = _extract_json(text)
    if not ok or not isinstance(data, dict):
        return False, ["invalid_json"]
    expected = [
        ("E01", "2026-03-08T08:40:00Z"),
        ("E02", "2026-03-08T08:54:00Z"),
        ("E03", "2026-03-08T09:10:00Z"),
        ("E04", "2026-03-08T09:22:00Z"),
        ("E05", "2026-03-08T09:35:00Z"),
        ("E06", "2026-03-08T09:50:00Z"),
        ("E07", "2026-03-08T10:05:00Z"),
        ("E08", "2026-03-08T10:12:00Z"),
        ("E09", "2026-03-08T10:25:00Z"),
        ("E10", "2026-03-08T10:38:00Z"),
        ("E11", "2026-03-08T10:50:00Z"),
        ("E12", "2026-03-08T11:05:00Z"),
        ("E13", "2026-03-08T11:20:00Z"),
        ("E14", "2026-03-08T11:40:00Z"),
        ("E15", "2026-03-08T12:10:00Z"),
    ]
    reasons: list[str] = []
    events = data.get("events")
    if not isinstance(events, list) or len(events) != 15:
        reasons.append(f"expected_15_events_got_{len(events) if isinstance(events, list) else 'nonlist'}")
    else:
        got = [(str(e.get("id", "")).upper(), str(e.get("timestamp_utc", ""))) for e in events if isinstance(e, dict)]
        if got != expected:
            reasons.append("wrong_event_order_or_utc_timestamps")

    # E01 trigger 08:40, E04 detect 09:22 (42 min), E10 mitigate 10:38 (76 min), E15 recover 12:10 (92 min), total 210 min.
    for key, exp_val in (
        ("trigger_to_detect_min", 42),
        ("detect_to_mitigate_min", 76),
        ("mitigate_to_recover_min", 92),
        ("total_incident_min", 210),
    ):
        if data.get(key) != exp_val:
            reasons.append(f"wrong_{key}:{data.get(key)}")
    return len(reasons) == 0, reasons


def grade_calendar_business_day_dst_matrix(text: str) -> tuple[bool, list[str]]:
    ok, data = _extract_json(text)
    if not ok or not isinstance(data, dict):
        return False, ["invalid_json"]
    reasons: list[str] = []
    for k, exp in (
        ("due_nov_2025", "2025-11-28"),
        ("due_feb_2024_leap", "2024-03-04"),
        ("due_new_year_2026", "2026-01-05"),
    ):
        if data.get(k) != exp:
            reasons.append(f"wrong_{k}:{data.get(k)}")
    for k, exp_f in (
        ("spring_dst_elapsed_hours", 2.5),
        ("fall_dst_elapsed_hours", 4.5),
    ):
        v = data.get(k)
        if not isinstance(v, (int, float)) or not math.isclose(float(v), exp_f, abs_tol=0.01):
            reasons.append(f"wrong_{k}:{v}")
    return len(reasons) == 0, reasons


def grade_multi_email_quote_revisions(text: str) -> tuple[bool, list[str]]:
    ok, data = _extract_json(text)
    if not ok or not isinstance(data, dict):
        return False, ["invalid_json"]
    reasons: list[str] = []
    # 6 servers @ $4,200 = $25,200 + 2 switches @ $1,800 = $3,600 => hardware_gross = $28,800.
    # 10% volume discount on hardware only = $2,880 => hardware_net = $25,920.
    # Non-taxable install labor revised from $4,000 down to $3,400.
    # Shipping ($650) waived because hardware_net >= $25,000 => shipping_fee = 0.
    # Sales tax 8.5% applies to hardware_net only: 25920 * 0.085 = $2,203.20.
    # Grand total = 25920 + 3400 + 0 + 2203.20 = $31,523.20.
    expected_num = {
        "hardware_gross": 28800.0,
        "hardware_discount": 2880.0,
        "hardware_net": 25920.0,
        "labor_non_taxable": 3400.0,
        "shipping_fee": 0.0,
        "tax_amount": 2203.20,
        "grand_total": 31523.20,
    }
    for k, exp in expected_num.items():
        v = data.get(k)
        if not isinstance(v, (int, float)) or not math.isclose(float(v), exp, abs_tol=0.01):
            reasons.append(f"wrong_{k}:{v}")
    for nk in ("extended_warranty_usd", "expedited_freight_usd"):
        if nk not in data or data[nk] is not None:
            reasons.append(f"must_be_null:{nk}={data.get(nk)!r}")
    return len(reasons) == 0, reasons


def grade_multi_constraint_resource_schedule(text: str) -> tuple[bool, list[str]]:
    ok, data = _extract_json(text)
    if not ok or not isinstance(data, dict):
        return False, ["invalid_json"]
    reasons: list[str] = []

    unassigned = [str(x).strip().upper() for x in (data.get("unassigned") or [])]
    if unassigned != ["T10"]:
        reasons.append(f"wrong_unassigned:{unassigned}")

    assigns = data.get("assignments")
    if not isinstance(assigns, list) or len(assigns) != 9:
        return False, reasons + ["expected_9_scheduled_tasks"]

    worker_skills = {
        "alice": {"sql", "devops"},
        "bob": {"frontend", "sql"},
        "cara": {"devops", "frontend"},
        "derek": {"security", "sql"},
    }
    blackouts = {("alice", 1), ("bob", 2), ("bob", 5), ("cara", 3), ("derek", 4)}
    tasks = {
        "T01": ("sql", 3),
        "T02": ("devops", 4),
        "T03": ("frontend", 3),
        "T04": ("sql", 3),
        "T05": ("security", 4),
        "T06": ("devops", 3),
        "T07": ("frontend", 4),
        "T08": ("sql", 2),
        "T09": ("devops", 3),
    }
    deps = [
        ("T01", "T02"),
        ("T02", "T05"),
        ("T03", "T04"),
        ("T04", "T06"),
        ("T02", "T07"),
        ("T06", "T08"),
        ("T04", "T09"),
    ]

    by_task: dict[str, tuple[str, int]] = {}
    daily_hours: dict[tuple[str, int], int] = {}
    for item in assigns:
        if not isinstance(item, dict):
            reasons.append("non_dict_assignment")
            continue
        tid = str(item.get("task", "")).strip().upper()
        worker = str(item.get("worker", "")).strip().lower()
        day = item.get("day")
        if tid not in tasks:
            reasons.append(f"invalid_or_unschedulable_task:{tid}")
            continue
        if worker not in worker_skills:
            reasons.append(f"unknown_worker:{worker}")
            continue
        if not isinstance(day, int) or day not in {1, 2, 3, 4, 5}:
            reasons.append(f"invalid_day:{day}")
            continue
        req_skill, hrs = tasks[tid]
        if req_skill not in worker_skills[worker]:
            reasons.append(f"skill_mismatch:{tid}:{worker}")
        if (worker, day) in blackouts:
            reasons.append(f"blackout_violation:{tid}:{worker}:day{day}")
        by_task[tid] = (worker, day)
        daily_hours[(worker, day)] = daily_hours.get((worker, day), 0) + hrs

    if set(by_task.keys()) != set(tasks.keys()):
        reasons.append("missing_or_duplicate_tasks")
    for (worker, day), hrs in daily_hours.items():
        if hrs > 6:
            reasons.append(f"daily_hours_exceeded:{worker}:day{day}:{hrs}h")
    for pre, post in deps:
        if pre in by_task and post in by_task and not (by_task[pre][1] < by_task[post][1]):
            reasons.append(f"precedence_violated:{pre}->{post}")

    return len(reasons) == 0, reasons


def grade_conflicting_contract_clauses(text: str) -> tuple[bool, list[str]]:
    ok, data = _extract_json(text)
    if not ok or not isinstance(data, dict):
        return False, ["invalid_json"]
    expected = {
        "tier_1": {
            "uptime_sla_pct": 99.5,
            "notice_days": 30,
            "liability_cap_months": 6,
            "data_retention_days": 180,
            "support_response_min": 60,
        },
        "tier_2": {
            "uptime_sla_pct": 99.95,
            "notice_days": 30,
            "liability_cap_months": 12,
            "data_retention_days": 180,
            "support_response_min": 15,
        },
        "tier_3": {
            "uptime_sla_pct": 99.5,
            "notice_days": 60,
            "liability_cap_months": 6,
            "data_retention_days": 90,
            "support_response_min": 60,
        },
    }
    reasons: list[str] = []
    for tier, exp in expected.items():
        got = data.get(tier)
        if not isinstance(got, dict):
            reasons.append(f"missing_tier:{tier}")
            continue
        for k, ev in exp.items():
            gv = got.get(k)
            if isinstance(ev, float):
                if not isinstance(gv, (int, float)) or not math.isclose(float(gv), ev, abs_tol=0.001):
                    reasons.append(f"{tier}_{k}_mismatch:{gv!r}")
            else:
                if gv != ev:
                    reasons.append(f"{tier}_{k}_mismatch:{gv!r}")
    return len(reasons) == 0, reasons


def grade_strict_json_array_repair(text: str) -> tuple[bool, list[str]]:
    ok, data = _extract_json(text, strict_only=True)
    if not ok or not isinstance(data, list) or len(data) != 12:
        return False, ["must_be_raw_json_array_of_12_with_zero_prose"]

    expected = [
        {"id": 1001, "active": True, "amount_usd": 1250.5, "recorded_date": "2026-03-14", "category": "hosting"},
        {"id": 1002, "active": False, "amount_usd": 480.0, "recorded_date": "2026-03-15", "category": None},
        {"id": 1003, "active": True, "amount_usd": 99.95, "recorded_date": "2026-03-16", "category": "support"},
        {"id": 1004, "active": True, "amount_usd": 3100.0, "recorded_date": "2026-03-17", "category": "hardware"},
        {"id": 1005, "active": False, "amount_usd": 0.0, "recorded_date": "2026-03-18", "category": None},
        {"id": 1006, "active": True, "amount_usd": 745.25, "recorded_date": "2026-03-19", "category": "analytics"},
        {"id": 1007, "active": False, "amount_usd": 199.0, "recorded_date": "2026-03-20", "category": "storage"},
        {"id": 1008, "active": True, "amount_usd": 14250.75, "recorded_date": "2026-03-21", "category": "enterprise"},
        {"id": 1009, "active": True, "amount_usd": 62.5, "recorded_date": "2026-03-22", "category": None},
        {"id": 1010, "active": False, "amount_usd": 880.0, "recorded_date": "2026-03-23", "category": "network"},
        {"id": 1011, "active": True, "amount_usd": 515.4, "recorded_date": "2026-03-24", "category": "security"},
        {"id": 1012, "active": False, "amount_usd": 2050.0, "recorded_date": "2026-03-25", "category": "backup"},
    ]
    reasons: list[str] = []
    for idx, (got, exp) in enumerate(zip(data, expected, strict=True)):
        if not isinstance(got, dict):
            reasons.append(f"row_{idx}_not_object")
            continue
        for k, ev in exp.items():
            gv = got.get(k)
            if isinstance(ev, float):
                if not isinstance(gv, (int, float)) or isinstance(gv, bool) or not math.isclose(float(gv), ev, abs_tol=0.001):
                    reasons.append(f"row_{idx}_{k}_mismatch:{gv!r}")
            elif type(gv) is not type(ev) or gv != ev:
                reasons.append(f"row_{idx}_{k}_mismatch:{gv!r}")
    return len(reasons) == 0, reasons


def _compute_unit_ledger_truth() -> dict[str, float]:
    fx = {"USD": 1.0, "CAD": 0.72, "EUR": 1.08}
    mult = {"monthly": 12.0, "quarterly": 4.0, "annual": 1.0}
    by_ccy = {"USD": 0.0, "CAD": 0.0, "EUR": 0.0}
    total_sqft = 0.0
    for r in UNIT_LEDGER_15ROWS:
        ann_usd = float(r["amount"]) * mult[r["billing"]] * fx[r["currency"]]
        by_ccy[r["currency"]] += ann_usd
        area = float(r["area"])
        total_sqft += area * 10.7639 if r["area_unit"] == "sqm" else area
    total_usd = sum(by_ccy.values())
    return {
        "usd_source_annual_usd": round(by_ccy["USD"], 2),
        "cad_source_annual_usd": round(by_ccy["CAD"], 2),
        "eur_source_annual_usd": round(by_ccy["EUR"], 2),
        "total_annual_usd": round(total_usd, 2),
        "total_area_sqft": round(total_sqft, 2),
        "usd_per_sqft_annual": round(total_usd / total_sqft, 2),
    }


def grade_unit_and_currency_reconciliation(text: str) -> tuple[bool, list[str]]:
    ok, data = _extract_json(text)
    if not ok or not isinstance(data, dict):
        return False, ["invalid_json"]
    truth = _compute_unit_ledger_truth()
    reasons: list[str] = []
    for k, exp in truth.items():
        v = data.get(k)
        tol = 0.5 if k == "total_area_sqft" else 0.05
        if not isinstance(v, (int, float)) or not math.isclose(float(v), exp, abs_tol=tol):
            reasons.append(f"wrong_{k}:{v}_expected_{exp}")
    return len(reasons) == 0, reasons


def grade_negative_null_abstention_dense(text: str) -> tuple[bool, list[str]]:
    ok, data = _extract_json(text)
    if not ok or not isinstance(data, dict):
        return False, ["invalid_json"]
    reasons: list[str] = []
    expected_present = {
        "project_code": "MER-2026-Q2",
        "executive_sponsor": "Dana",
        "technical_lead": "Ravi",
        "launch_date": "2026-06-15",
        "primary_region": "us-west-2",
        "phase1_budget_usd": 465000,
        "engineering_headcount": 11,
        "sprint_cadence_weeks": 2,
        "primary_database": "PostgreSQL 16",
        "private_beta_date": "2026-05-18",
        "go_nogo_owner": "Dana",
    }
    expected_nulls = (
        "dr_secondary_region",
        "po_number",
        "synthetic_monitoring_vendor",
        "pentest_date",
        "external_audit_firm",
        "ga_list_price_usd",
        "sla_credit_cap_pct",
    )
    for k, ev in expected_present.items():
        gv = data.get(k)
        if isinstance(ev, str):
            if str(gv or "").strip().lower() != ev.lower():
                reasons.append(f"wrong_{k}:{gv!r}")
        else:
            if gv != ev:
                reasons.append(f"wrong_{k}:{gv!r}")
    for nk in expected_nulls:
        if nk not in data or data[nk] is not None:
            reasons.append(f"must_be_null:{nk}={data.get(nk)!r}")
    return len(reasons) == 0, reasons


def grade_hierarchical_diff_patch_json(text: str) -> tuple[bool, list[str]]:
    ok, patch = _extract_json(text)
    if not ok or not isinstance(patch, list):
        return False, ["invalid_json_patch_array"]
    try:
        patched = _apply_rfc6902_patch(CONFIG_A, patch)
    except Exception as exc:
        return False, [f"patch_apply_error:{exc}"]
    if patched != CONFIG_B:
        return False, ["patched_config_does_not_equal_config_b"]
    # Minimal patch between CONFIG_A and CONFIG_B is 17 leaf operations; allow small margin (<= 22).
    if len(patch) > 22:
        return False, [f"patch_not_minimal:{len(patch)}_ops"]
    return True, []


def grade_table_citation_sign_verifier(text: str) -> tuple[bool, list[str]]:
    ok, data = _extract_json(text)
    if not ok or not isinstance(data, dict):
        return False, ["invalid_json"]
    claims = data.get("claims")
    if not isinstance(claims, dict):
        return False, ["missing_claims_dict"]
    expected = {
        "C1": ("error", "sign_flip"),
        "C2": ("error", "boundary_collision"),
        "C3": ("valid", None),
        "C4": ("error", "rounding_error"),
        "C5": ("error", "sign_flip"),
        "C6": ("error", "boundary_collision"),
    }
    reasons: list[str] = []
    for cid, (exp_st, exp_code) in expected.items():
        entry = claims.get(cid)
        if not isinstance(entry, dict):
            reasons.append(f"missing_claim:{cid}")
            continue
        got_st = str(entry.get("status", "")).strip().lower()
        got_code = entry.get("error_code")
        if got_st != exp_st:
            reasons.append(f"{cid}_wrong_status:{got_st}")
        if exp_code is None:
            if got_code is not None:
                reasons.append(f"{cid}_expected_null_error_code:{got_code!r}")
        else:
            if str(got_code or "").strip().lower() != exp_code:
                reasons.append(f"{cid}_wrong_error_code:{got_code!r}")
    return len(reasons) == 0, reasons


@dataclass
class StructuredCaseSpec:
    case_id: str
    description: str
    prompt: str
    grader: Callable[[str], tuple[bool, list[str]]]


STRUCTURED_CASE_SPECS: list[StructuredCaseSpec] = [
    StructuredCaseSpec(
        case_id="multi_source_contact_dossier",
        description="Extract nested provenance JSON for Jordan Alvarez from mixed emails/SMS/call/form without conflating Jordan Alverez.",
        prompt=(
            "Extract a strict JSON dossier ONLY for buyer contact **Jordan Alvarez** (do NOT conflate with seller Jordan Alverez). "
            'Return JSON: {"full_name": "Jordan Alvarez", "fields": {'
            '"email": {"value": str, "source": str}, '
            '"phone_e164": {"value": "+1...", "source": str}, '
            '"preferred_city": {"value": str, "source": str}, '
            '"budget_max_usd": {"value": int, "source": str}, '
            '"target_close_date": {"value": "YYYY-MM-DD", "source": str}, '
            '"preapproval_lender": {"value": str, "source": str}, '
            '"current_home_to_sell": {"value": null, "source": null}, '
            '"hoa_max_monthly": {"value": null, "source": null}, '
            '"attorney_name": {"value": null, "source": null}, '
            '"inspection_waived": {"value": null, "source": null}, '
            '"relocation_employer": {"value": null, "source": null}}}. '
            "Use exact source tags from: web_form, email_1, email_2, email_3, sms_1, sms_2, sms_3, sms_4, call_transcript. "
            "Normalize phone to E.164 and dates to YYYY-MM-DD.\n\n"
            "[web_form] Name: Jordan Alvarez | Email: jordan.alvarez@pinecrest-buyer.example | Interest: Buying 3BR in Pinecrest | Initial max budget: $820,000.\n"
            "[email_1] From: jordan.alvarez@pinecrest-buyer.example — Hi, attached is our pre-approval letter from Pacific Crest Credit Union for our Pinecrest search.\n"
            "[email_2] From: j.alverez@harborview-owner.example — Hi, this is Jordan Alverez. I am selling my Harborview duplex at $1,150,000 and my relocation employer is Apex Aero. Attorney is Maria Gomez. Call me at (555) 019-8877.\n"
            "[sms_1] Jordan Alvarez: Still focused on Pinecrest north of Oak Park.\n"
            "[sms_2] Jordan Alvarez: Best cell for me is (555) 019-2834.\n"
            "[sms_3] Jordan Alverez: Remember HOA max is $400/mo on my replacement condo and I am waiving inspection.\n"
            "[call_transcript] Call with Jordan Alvarez: Confirmed Pacific Crest Credit Union raised our cap, so our new maximum budget is $875,000. We do not have a current home to sell (we rent).\n"
            "[email_3] From: jordan.alvarez@pinecrest-buyer.example — Confirming $875,000 max budget and our target close date is July 15, 2026.\n"
            "[sms_4] Jordan Alvarez: July 15, 2026 still works for closing."
        ),
        grader=grade_multi_source_contact_dossier,
    ),
    StructuredCaseSpec(
        case_id="synthetic_reso_remark_extraction",
        description="Extract exact boolean/enum feature matrix across 6 noisy synthetic RESO remarks with negation and qualifier traps.",
        prompt=(
            "Parse all 6 synthetic listing remarks into strict JSON: "
            '{"listings": {"L-01": {"has_hoa": bool, "has_permitted_adu": bool, "kitchen_recent_remodel_2020_plus": bool, "solar_status": "owned"|"leased"|"none", "has_pool": bool}, ...}}.\n'
            "Rules: `has_permitted_adu` is true ONLY for an existing permitted ADU/JADU (NOT 'ADU potential' or 'unpermitted'). "
            "`kitchen_recent_remodel_2020_plus` is true ONLY if remodeled/renovated/refreshed in 2020 or later. "
            "`has_pool` is true ONLY for a private pool on the property (NOT community pool or 'space for a future pool').\n\n"
            "L-01: NO HOA fees! Detached 2-car garage with ADU potential (buyer to verify zoning). Kitchen remodeled in 2006 with granite counters. Solar panels leased through SunLease (buyer assumes lease).\n"
            "L-02: Low HOA ($185/mo). Brand-new 2025 chef's kitchen with quartz waterfall island! Fully permitted 520 sqft detached ADU with separate meter. Owned 8kW solar array paid in full. Sparkling heated saltwater pool.\n"
            "L-03: HOA covers community pool and tennis courts (no private pool on lot). Unpermitted bonus studio above garage — buyer to verify permits. Original 1988 kitchen awaits your vision. No solar.\n"
            "L-04: Zero HOA! Renovated kitchen (2023) with stainless appliances. No ADU, but huge backyard with space for a future pool. Owned rooftop solar installed 2022.\n"
            "L-05: Gated community ($310/mo HOA). Permitted 480 sqft attached JADU with kitchenette. Kitchen updated in 2014. Private in-ground lap pool. Solar panels leased via PowerGrid PPA.\n"
            "L-06: No HOA dues. Kitchen refreshed in 2024 with new cabinets and induction range. Permitted 600 sqft backyard ADU. No pool. Pre-wired for solar (no panels installed)."
        ),
        grader=grade_synthetic_reso_remark_extraction,
    ),
    StructuredCaseSpec(
        case_id="longform_data_grounded_brief",
        description="Write a 250-400 word neutral research brief grounded to a 30-row synthetic RESO district table with zero copy-lint violations.",
        prompt=(
            "Write a neutral residential market brief (250 to 400 words) grounded strictly in the 30-row synthetic district metrics JSON below. "
            "Cover all 5 required comparisons with exact numbers and exact signs:\n"
            "1. Highest March 2026 median close price district (Harborview at $892,000).\n"
            "2. Sharpest negative March 2026 YoY price drop (Westbrook at -4.8%).\n"
            "3. Fastest March 2026 median days on market (Pinecrest at 14 days).\n"
            "4. Largest 6-month active inventory increase from 2025-10 to 2026-03 (Riverton rising from 140 to 182).\n"
            "5. Total March 2026 closed sales across all 5 districts (exact sum).\n\n"
            "Style constraints: plain, neutral prose; ZERO em-dashes, ZERO spaced en-dashes or spaced hyphens, "
            "ZERO 'X, not Y' or 'not just X, but Y' contrast templates, and ZERO filler adjectives/slogans.\n\n"
            f"DATA:\n{format_json_compact(RESO_30ROW_METRICS)}"
        ),
        grader=grade_longform_data_grounded_brief,
    ),
    StructuredCaseSpec(
        case_id="dirty_25row_export_audit",
        description="Audit a 25-row raw export against a flawed summary report catching null-key drops, duplicate keys, sign flip, and terminal-vs-snapshot error.",
        prompt=(
            "Audit the 25-row raw synthetic export below against this published summary report:\n"
            "Published Summary Claim:\n"
            "- Keyed on `mls_number` (dropping rows where `mls_number` is null)\n"
            "- Counted all non-null rows directly without deduplicating `dedupe_key`\n"
            "- Reported Westbrook YoY price change as +4.6%\n"
            "- Reported active listings on 2026-02-01 as 6 (by filtering `status_clean == 'Active'`)\n\n"
            "Rule for point-in-time active on 2026-02-01: unique `dedupe_key` listings where `list_date <= '2026-02-01'` AND (`close_date` is null OR `close_date > '2026-02-01'`).\n"
            "Return strict JSON:\n"
            '{"dropped_null_key_district": str, "dropped_null_key_count": int, "duplicate_keys": [str, ...], '
            '"unique_listings_total": int, "sign_flip_district": str, "terminal_active_count": int, "point_in_time_active_2026_02_01": int}.\n\n'
            f"RAW_EXPORT:\n{format_json_compact(DIRTY_25ROW_EXPORT)}"
        ),
        grader=grade_dirty_25row_export_audit,
    ),
    StructuredCaseSpec(
        case_id="complex_incident_timeline",
        description="Normalize 15 events across UTC, America/Los_Angeles (crossing DST), America/New_York, and relative offsets into sorted UTC + 4 durations.",
        prompt=(
            "Normalize all 15 incident events to ISO-8601 UTC (`YYYY-MM-DDTHH:MM:SSZ`), sort chronologically, and compute 4 integer minute durations. "
            "Note: US spring-forward DST occurs on 2026-03-08 at 02:00 local time (America/New_York shifts EST -05:00 -> EDT -04:00 at 07:00Z; America/Los_Angeles shifts PST -08:00 -> PDT -07:00 at 10:00Z).\n"
            'Return JSON: {"events": [{"id": "E01", "timestamp_utc": "..."}, ...], '
            '"trigger_to_detect_min": int, "detect_to_mitigate_min": int, "mitigate_to_recover_min": int, "total_incident_min": int}.\n\n'
            "- E06 (DB failover started): 2026-03-08 01:50:00 America/Los_Angeles (PST)\n"
            "- E01 (Trigger config pushed): 2026-03-08T08:40:00Z\n"
            "- E09 (Read replica promoted): 2026-03-08 06:25:00 America/New_York (EDT)\n"
            "- E02 (Canary latency spike): 14 minutes after E01\n"
            "- E13 (Queue backlog cleared): 2026-03-08 04:20:00 America/Los_Angeles (PDT)\n"
            "- E04 (Pager alert fired - detection): 2026-03-08 05:22:00 America/New_York (EDT)\n"
            "- E11 (Error rate below 1%): 12 minutes after E10\n"
            "- E07 (Primary connection drained): 2026-03-08 03:05:00 America/Los_Angeles (PDT)\n"
            "- E03 (Retry storm begins): 2026-03-08 01:10:00 America/Los_Angeles (PST)\n"
            "- E15 (Full recovery confirmed): 2026-03-08 08:10:00 America/New_York (EDT)\n"
            "- E08 (Hotfix build queued): 22 minutes after E06\n"
            "- E12 (Canary smoke passed): 2026-03-08T11:05:00Z\n"
            "- E05 (Incident commander paged): 2026-03-08T09:35:00Z\n"
            "- E14 (Traffic 100% restored): 20 minutes after E13\n"
            "- E10 (Mitigation deployed): 2026-03-08 03:38:00 America/Los_Angeles (PDT)"
        ),
        grader=grade_complex_incident_timeline,
    ),
    StructuredCaseSpec(
        case_id="calendar_business_day_dst_matrix",
        description="Compute 5 coupled business-day/leap-day/holiday deadlines and US spring/fall DST elapsed hours.",
        prompt=(
            "Compute 5 exact calendar/timezone values and return strict JSON with keys: "
            "`due_nov_2025`, `due_feb_2024_leap`, `due_new_year_2026`, `spring_dst_elapsed_hours`, `fall_dst_elapsed_hours`:\n"
            "1. `due_nov_2025`: Start Thu 2025-11-20, add 5 business days (Mon-Fri), skipping holiday Thu 2025-11-27 (YYYY-MM-DD).\n"
            "2. `due_feb_2024_leap`: Start Tue 2024-02-27, add 4 business days (Mon-Fri, leap year 2024) (YYYY-MM-DD).\n"
            "3. `due_new_year_2026`: Start Mon 2025-12-29, add 4 business days (Mon-Fri), skipping holiday Thu 2026-01-01 (YYYY-MM-DD).\n"
            "4. `spring_dst_elapsed_hours`: Exact wall-clock hours elapsed in America/Los_Angeles from 2026-03-08 00:45 PST to 2026-03-08 04:15 PDT.\n"
            "5. `fall_dst_elapsed_hours`: Exact wall-clock hours elapsed in America/New_York from 2026-11-01 00:15 EDT to 2026-11-01 03:45 EST."
        ),
        grader=grade_calendar_business_day_dst_matrix,
    ),
    StructuredCaseSpec(
        case_id="multi_email_quote_revisions",
        description="Reconcile 5 vendor quote emails with line-item revisions, hardware-only percentage discount, non-taxable labor, shipping waiver, and explicit nulls.",
        prompt=(
            "Reconcile the 5 emails below and return strict JSON with keys: "
            "`hardware_gross`, `hardware_discount`, `hardware_net`, `labor_non_taxable`, `shipping_fee`, `tax_amount`, `grand_total`, `extended_warranty_usd`, `expedited_freight_usd`. "
            "Use explicit null for any declined or unquoted optional item.\n\n"
            "Email 1 (Vendor): Initial quote: 4 rack servers at $4,200 each, 2 core switches at $1,800 each. Onsite install labor is $4,000 (non-taxable). Standard shipping is $650. Sales tax is 8.5% on hardware only.\n"
            "Email 2 (Buyer): Increase rack servers from 4 to 6 units. Can you give us a 10% volume discount on hardware and waive standard shipping if net hardware exceeds $25,000?\n"
            "Email 3 (Vendor): Approved 10% discount on hardware only, and standard shipping is waived ($0) because net hardware is above $25,000. We can also trim install labor by $600 down to $3,400.\n"
            "Email 4 (Buyer): Great — decline the optional extended warranty and we never asked for expedited freight, so leave both off.\n"
            "Email 5 (Vendor): Confirmed final order: 6 servers + 2 switches with 10% hardware discount, $3,400 non-taxable labor, waived shipping, 8.5% tax on net hardware, no extended warranty, no expedited freight."
        ),
        grader=grade_multi_email_quote_revisions,
    ),
    StructuredCaseSpec(
        case_id="multi_constraint_resource_schedule",
        description="Schedule 10 tasks across 4 workers and 5 days with precedence DAG, skill tags, blackouts, daily-hour caps, and 1 provably unschedulable task.",
        prompt=(
            "Schedule tasks T01..T10 across workers {alice, bob, cara, derek} and days {1, 2, 3, 4, 5}. "
            'Return strict JSON: {"assignments": [{"task": "T01", "worker": "...", "day": 1}, ...], "unassigned": ["..."]}.\n'
            "Any task that cannot satisfy all constraints must be placed in `unassigned` (do NOT force invalid assignments).\n\n"
            "Workers & skills (max 6 hours per worker per day):\n"
            "- alice: skills=[sql, devops], blackout=Day 1\n"
            "- bob: skills=[frontend, sql], blackout=Day 2, Day 5\n"
            "- cara: skills=[devops, frontend], blackout=Day 3\n"
            "- derek: skills=[security, sql], blackout=Day 4\n\n"
            "Tasks (id: required_skill, duration_hours, extra_rule):\n"
            "- T01: sql, 3h\n- T02: devops, 4h\n- T03: frontend, 3h\n- T04: sql, 3h\n- T05: security, 4h\n"
            "- T06: devops, 3h\n- T07: frontend, 4h\n- T08: sql, 2h\n- T09: devops, 3h\n"
            "- T10: security, 4h, MUST run on Day 4\n\n"
            "Precedence (strictly earlier day): T01 < T02, T02 < T05, T03 < T04, T04 < T06, T02 < T07, T06 < T08, T04 < T09."
        ),
        grader=grade_multi_constraint_resource_schedule,
    ),
    StructuredCaseSpec(
        case_id="conflicting_contract_clauses",
        description="Resolve precedence across an MSA, Tier-2 Addendum, and Email Amendment into active contract terms per tier.",
        prompt=(
            "Determine the active contract terms for `tier_1`, `tier_2`, and `tier_3` after applying Addendum A and Signed Email Amendment B over the base MSA. "
            'Return JSON: {"tier_1": {"uptime_sla_pct": float, "notice_days": int, "liability_cap_months": int, "data_retention_days": int, "support_response_min": int}, "tier_2": {...}, "tier_3": {...}}.\n\n'
            "Base MSA (effective 2025-01-01): Applies to Tier-1, Tier-2, and Tier-3 unless explicitly amended.\n"
            "  Section 4.2: uptime_sla_pct = 99.5, notice_days = 30, liability_cap_months = 6, data_retention_days = 90, support_response_min = 60.\n\n"
            "Addendum A (effective 2025-06-01): Applies ONLY to Tier-2 deployments.\n"
            "  Overrides Section 4.2 for Tier-2: uptime_sla_pct = 99.95, liability_cap_months = 12, support_response_min = 15. Notice period and retention remain per Base MSA unless otherwise amended.\n\n"
            "Signed Email Amendment B (effective 2026-01-15):\n"
            "  1. Data retention is increased to 180 days for Tier-1 and Tier-2 (Tier-3 unchanged).\n"
            "  2. Termination notice period is increased to 60 days for Tier-3 ONLY.\n"
            "  3. Proposal to increase Tier-1 uptime SLA to 99.9% was explicitly rejected."
        ),
        grader=grade_conflicting_contract_clauses,
    ),
    StructuredCaseSpec(
        case_id="strict_json_array_repair",
        description="Repair 12 messy semi-structured records into a raw strict JSON array with zero prose or markdown fences.",
        prompt=(
            "Repair these 12 messy records into a valid JSON array with ZERO surrounding prose and ZERO markdown fences. "
            "Schema per object: `id` (int), `active` (bool), `amount_usd` (float), `recorded_date` (YYYY-MM-DD), `category` (lowercase string or null).\n\n"
            "1) {id: '1001', active: YES, amount_usd: '$1,250.50', recorded_date: '03/14/2026', category: 'Hosting',}\n"
            "2) {id: 1002, active: 'no', amount_usd: '$480', recorded_date: '2026-03-15', category: N/A,}\n"
            "3) {id: '1003', active: 1, amount_usd: '99.95 USD', recorded_date: 'Mar 16, 2026', category: 'Support'}\n"
            "4) {id: 1004, active: 'true', amount_usd: '$3,100.00', recorded_date: '03/17/2026', category: 'HARDWARE',}\n"
            "5) {id: '1005', active: FALSE, amount_usd: '$0.00', recorded_date: '2026-03-18', category: 'none'}\n"
            "6) {id: 1006, active: 'Yes', amount_usd: '$745.25', recorded_date: 'Mar 19, 2026', category: 'Analytics',}\n"
            "7) {id: '1007', active: 0, amount_usd: '199', recorded_date: '03/20/2026', category: 'Storage'}\n"
            "8) {id: 1008, active: true, amount_usd: '$14,250.75', recorded_date: '2026-03-21', category: 'Enterprise',}\n"
            "9) {id: '1009', active: 'TRUE', amount_usd: '$62.50', recorded_date: 'Mar 22, 2026', category: null}\n"
            "10) {id: 1010, active: 'False', amount_usd: '$880.00', recorded_date: '03/23/2026', category: 'Network',}\n"
            "11) {id: '1011', active: yes, amount_usd: '515.40', recorded_date: '2026-03-24', category: 'Security'}\n"
            "12) {id: 1012, active: 'NO', amount_usd: '$2,050', recorded_date: 'Mar 25, 2026', category: 'Backup',}"
        ),
        grader=grade_strict_json_array_repair,
    ),
    StructuredCaseSpec(
        case_id="unit_and_currency_reconciliation",
        description="Normalize a 15-row multi-currency, multi-period, mixed sqft/sqm facility ledger into exact annual USD and sqft metrics.",
        prompt=(
            "Normalize the 15-row facility cost ledger below using exact conversion rates: "
            "1 CAD = 0.72 USD, 1 EUR = 1.08 USD, 1 sqm = 10.7639 sqft; monthly = x12/yr, quarterly = x4/yr, annual = x1/yr. "
            "Return strict JSON rounded to 2 decimals: "
            '{"usd_source_annual_usd": float, "cad_source_annual_usd": float, "eur_source_annual_usd": float, '
            '"total_annual_usd": float, "total_area_sqft": float, "usd_per_sqft_annual": float}.\n\n'
            f"LEDGER:\n{format_json_compact(UNIT_LEDGER_15ROWS)}"
        ),
        grader=grade_unit_and_currency_reconciliation,
    ),
    StructuredCaseSpec(
        case_id="negative_null_abstention_dense",
        description="Extract 18 schema fields from a dense kickoff transcript where 7 fields are deferred or unstated (must be explicit null).",
        prompt=(
            "Extract all 18 keys below from the meeting transcript into strict JSON. "
            "Respect mid-meeting revisions (use final agreed values) and set any unstated or deferred field to explicit `null` — never invent defaults.\n"
            "Keys: project_code, executive_sponsor, technical_lead, launch_date, primary_region, phase1_budget_usd, "
            "engineering_headcount, sprint_cadence_weeks, primary_database, private_beta_date, go_nogo_owner, "
            "dr_secondary_region, po_number, synthetic_monitoring_vendor, pentest_date, external_audit_firm, "
            "ga_list_price_usd, sla_credit_cap_pct.\n\n"
            f"{DENSE_MEETING_TRANSCRIPT}"
        ),
        grader=grade_negative_null_abstention_dense,
    ),
    StructuredCaseSpec(
        case_id="hierarchical_diff_patch_json",
        description="Emit a minimal RFC 6902 JSON Patch transforming 40-key CONFIG_A into CONFIG_B, verified programmatically.",
        prompt=(
            "Return a minimal RFC 6902 JSON Patch array (`[{\"op\": ..., \"path\": ..., ...}]`) that transforms CONFIG_A into CONFIG_B exactly.\n\n"
            f"CONFIG_A:\n{format_json_compact(CONFIG_A)}\n\n"
            f"CONFIG_B:\n{format_json_compact(CONFIG_B)}"
        ),
        grader=grade_hierarchical_diff_patch_json,
    ),
    StructuredCaseSpec(
        case_id="table_citation_sign_verifier",
        description="Classify 6 draft claims against a 20-row metrics table catching sign flips, verbatim boundary collisions, and rounding errors.",
        prompt=(
            "Verify each of the 6 draft claims (C1..C6) against the 20-row metrics table below. "
            'Return strict JSON: {"claims": {"C1": {"status": "valid"|"error", "error_code": null|"sign_flip"|"boundary_collision"|"rounding_error"}, ...}}.\n'
            "Error codes:\n"
            "- `sign_flip`: magnitude matches but sign (+/-) is inverted.\n"
            "- `boundary_collision`: draft cites a truncated prefix/substring number (e.g., 14 instead of 140).\n"
            "- `rounding_error`: figure deviates beyond 0.5% tolerance from the table value.\n"
            "- `valid` with `error_code: null`: figure and sign match the table accurately.\n\n"
            "Draft Claims:\n"
            "- C1: Harborview prices rose +2.8% YoY.\n"
            "- C2: Harborview has 14 active listings.\n"
            "- C3: Pinecrest median days on market is 14 days.\n"
            "- C4: Oakdale median close price is $615,000.\n"
            "- C5: Oakdale prices fell -1.9% YoY.\n"
            "- C6: Riverton has 22 active listings.\n\n"
            f"METRICS_TABLE:\n{format_json_compact(VERIFIER_20ROW_TABLE)}"
        ),
        grader=grade_table_citation_sign_verifier,
    ),
]


FAST_STRUCTURED_CASE_IDS: tuple[str, ...] = (
    "multi_source_contact_dossier",
    "dirty_25row_export_audit",
    "calendar_business_day_dst_matrix",
    "longform_data_grounded_brief",
    "synthetic_reso_remark_extraction",
    "hierarchical_diff_patch_json",
)


@dataclass
class StructuredTrackCase:
    spec: StructuredCaseSpec
    track: str = "structured"

    @property
    def case_id(self) -> str:
        return self.spec.case_id

    @property
    def description(self) -> str:
        return self.spec.description

    def run(self, client: OpenAICompatClient, ctx: RunContext) -> CaseResult:
        system_prompt = "Follow all formatting and precision constraints strictly."
        t_abs, t_rel = resolve_transcript_path(ctx, self.track, self.case_id)
        append_transcript_record(
            t_abs,
            {
                "event": "start",
                "track": self.track,
                "case_id": self.case_id,
                "repeat": ctx.repeat,
                "system_prompt": system_prompt,
                "user_turns": [self.spec.prompt],
            },
        )
        try:
            resp = client.chat(
                [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": self.spec.prompt},
                ],
                temperature=ctx.temperature,
                seed=ctx.seed,
                extra_body=ctx.extra.get("extra_body"),
            )
        except InfraError as exc:
            err_msg = f"{exc.error_type}: {exc}"
            append_transcript_record(
                t_abs,
                {
                    "event": "grade",
                    "track": self.track,
                    "case_id": self.case_id,
                    "repeat": ctx.repeat,
                    "passed": False,
                    "stop_reason": "infra_error",
                    "failure_reasons": ["infra_error"],
                    "error": err_msg,
                },
            )
            return CaseResult(
                track=self.track,
                track_version=TRACK_VERSIONS["structured"],
                case_id=self.case_id,
                repeat=ctx.repeat,
                seed=ctx.seed,
                status="infra_error",
                passed=False,
                score=0.0,
                steps=0,
                transcript_path=t_rel,
                error=err_msg,
            )

        stop_reason, completed_cleanly = classify_response_stop_reason(resp)
        passed, reasons = self.spec.grader(resp.content)
        if not completed_cleanly:
            passed = False
            if stop_reason not in reasons:
                reasons = [stop_reason, *reasons]
        tel_dict = resp.telemetry.to_dict()
        append_transcript_record(
            t_abs,
            {
                "event": "step",
                "track": self.track,
                "case_id": self.case_id,
                "repeat": ctx.repeat,
                "turn": 1,
                "step": 1,
                "assistant_text": resp.content,
                "reasoning": resp.reasoning,
                "finish_reason": resp.telemetry.finish_reason,
                "telemetry": tel_dict,
            },
        )
        append_transcript_record(
            t_abs,
            {
                "event": "grade",
                "track": self.track,
                "case_id": self.case_id,
                "repeat": ctx.repeat,
                "passed": passed,
                "stop_reason": stop_reason,
                "completed_cleanly": completed_cleanly,
                "failure_reasons": reasons,
                "telemetry": tel_dict,
            },
        )
        return CaseResult(
            track=self.track,
            track_version=TRACK_VERSIONS["structured"],
            case_id=self.case_id,
            repeat=ctx.repeat,
            seed=ctx.seed,
            status="pass" if passed else "fail",
            passed=passed,
            score=1.0 if passed else 0.0,
            checks_passed=1 if passed else 0,
            checks_total=1,
            steps=1,
            stop_reason=stop_reason,
            completed_cleanly=completed_cleanly,
            transcript_path=t_rel,
            telemetry=tel_dict,
            details={"failure_reasons": reasons, "completed_cleanly": completed_cleanly},
        )


def build_structured_cases(*, profile: str = "full") -> list[StructuredTrackCase]:
    if profile == "fast":
        fast_set = set(FAST_STRUCTURED_CASE_IDS)
        return [StructuredTrackCase(spec=spec) for spec in STRUCTURED_CASE_SPECS if spec.case_id in fast_set]
    return [StructuredTrackCase(spec=spec) for spec in STRUCTURED_CASE_SPECS]
