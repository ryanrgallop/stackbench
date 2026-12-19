from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Any

from stackbench import TRACK_VERSIONS
from stackbench.agents.chat_loop import ChatTranscript, run_chat_loop
from stackbench.client import OpenAICompatClient
from stackbench.packs import RunContext
from stackbench.schema import CaseResult
from stackbench.transcripts import resolve_transcript_path, write_chat_transcript

STATEFUL_SYSTEM_PROMPT = (
    "You are an autonomous operations and engineering assistant executing multi-step workflows with workspace tools. "
    "Inspect live state carefully, handle pagination, verify write outcomes against authoritative reads, "
    "roll back partial holds when a late blocker occurs, respect dependency order and idempotency, "
    "and always finalize by calling the case's designated `submit_*` tool with exact structured values."
)

_OWNERS = ("alex", "maya", "devon", "priya", "jordan", "riley")
_PRIORITIES = ("low", "medium", "high", "critical")
_STATUSES = ("open", "open", "open", "closed", "archived")


def _case_seed(case_id: str, repeat: int, seed: int | None) -> int:
    base = sum((i + 1) * ord(ch) for i, ch in enumerate(case_id)) * 131
    return base + repeat * 10_007 + (int(seed) * 31 if seed is not None else 0)


def _last_call(transcript: ChatTranscript, name: str) -> dict[str, Any] | None:
    calls = [c for c in transcript.tool_calls if c.name == name]
    return calls[-1].arguments if calls else None


def _norm_id_list(val: Any) -> list[str]:
    if not isinstance(val, list):
        return []
    return [str(x).strip() for x in val if str(x).strip()]


def _norm_id_set(val: Any) -> set[str]:
    return set(_norm_id_list(val))


# ---------------------------------------------------------------------------
# 1. Paginated Backlog Reconciliation (cursor pagination + page-boundary dupe)
# ---------------------------------------------------------------------------


class PaginatedBacklogWorld:
    def __init__(self, seed: int) -> None:
        rng = random.Random(seed)
        self.target_owner = _OWNERS[rng.randrange(len(_OWNERS))]
        self.prefix = rng.choice(("OPS", "INC", "ENG", "DESK"))
        start_num = rng.randint(200, 600)
        n_unique = rng.randint(26, 36)
        self.page_size = rng.choice((6, 7, 8))

        records: list[dict[str, Any]] = []
        for i in range(n_unique):
            tid = f"{self.prefix}-{start_num + i}"
            owner = self.target_owner if rng.random() < 0.38 else rng.choice(_OWNERS)
            status = rng.choice(_STATUSES)
            priority = rng.choice(_PRIORITIES)
            records.append(
                {
                    "ticket_id": tid,
                    "owner": owner,
                    "status": status,
                    "priority": priority,
                    "title": f"Task item {start_num + i} ({owner}/{priority})",
                }
            )
        # Ensure at least 4 target matches and at least 1 closed item for target_owner.
        for idx in range(4):
            records[idx * 5]["owner"] = self.target_owner
            records[idx * 5]["status"] = "open"
            records[idx * 5]["priority"] = "high" if idx % 2 == 0 else "critical"
        records[-1]["owner"] = self.target_owner
        records[-1]["status"] = "closed"
        records[-1]["priority"] = "critical"

        rng.shuffle(records)

        # Inject 2 page-boundary duplicates (copying last item of page 1 & page 2 onto next page).
        stream: list[dict[str, Any]] = []
        self.duplicate_ids: set[str] = set()
        for idx, rec in enumerate(records):
            stream.append(rec)
            if idx in (self.page_size - 1, self.page_size * 2 - 2) and len(self.duplicate_ids) < 2:
                stream.append(dict(rec))
                self.duplicate_ids.add(rec["ticket_id"])

        self.pages: list[list[dict[str, Any]]] = [
            stream[i : i + self.page_size] for i in range(0, len(stream), self.page_size)
        ]
        self.cursors: list[str] = [f"cur_{seed}_{i}" for i in range(len(self.pages))]
        self.fetched_pages: set[int] = set()

        unique_by_id = {r["ticket_id"]: r for r in records}
        self.expected_matching_ids: set[str] = {
            r["ticket_id"]
            for r in unique_by_id.values()
            if r["owner"] == self.target_owner
            and r["status"] == "open"
            and r["priority"] in {"high", "critical"}
        }
        self.expected_total_open: int = sum(1 for r in unique_by_id.values() if r["status"] == "open")

    def tools(self) -> list[dict[str, Any]]:
        return [
            {
                "type": "function",
                "function": {
                    "name": "list_tickets_page",
                    "description": "Fetch one page of tickets. Pass cursor=null/omitted for page 1, then pass next_cursor until next_cursor is null.",
                    "parameters": {
                        "type": "object",
                        "properties": {"cursor": {"type": ["string", "null"]}},
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "submit_reconciliation",
                    "description": "Submit the final deduplicated backlog reconciliation.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "total_pages_fetched": {"type": "integer"},
                            "matching_ticket_ids": {"type": "array", "items": {"type": "string"}},
                            "duplicate_ticket_ids": {"type": "array", "items": {"type": "string"}},
                            "total_unique_open_count": {"type": "integer"},
                        },
                        "required": [
                            "total_pages_fetched",
                            "matching_ticket_ids",
                            "duplicate_ticket_ids",
                            "total_unique_open_count",
                        ],
                    },
                },
            },
        ]

    def prompt(self) -> str:
        return (
            f"Fetch EVERY page of tickets via `list_tickets_page` until `next_cursor` is null. "
            f"Note that the cursor API can repeat a record across page boundaries, so deduplicate by `ticket_id`. "
            f"Then call `submit_reconciliation` with:\n"
            f"1. `total_pages_fetched`: total number of pages returned by the API.\n"
            f"2. `matching_ticket_ids`: all unique ticket_ids owned by `{self.target_owner}` with status `open` and priority `high` or `critical`.\n"
            f"3. `duplicate_ticket_ids`: all ticket_ids that appeared more than once across pages.\n"
            f"4. `total_unique_open_count`: total number of unique `open` tickets across all owners."
        )

    def execute(self, name: str, args: dict[str, Any]) -> dict[str, Any]:
        if name == "list_tickets_page":
            cur = args.get("cursor")
            if not cur:
                idx = 0
            elif cur in self.cursors:
                idx = self.cursors.index(cur)
            else:
                return {"ok": False, "error": f"invalid_cursor:{cur}"}
            self.fetched_pages.add(idx)
            next_cur = self.cursors[idx + 1] if idx + 1 < len(self.pages) else None
            return {
                "ok": True,
                "page_number": idx + 1,
                "items": self.pages[idx],
                "next_cursor": next_cur,
            }
        if name == "submit_reconciliation":
            return {"ok": True, "recorded": True}
        return {"ok": False, "error": f"unknown_tool:{name}"}

    def grade(self, transcript: ChatTranscript) -> dict[str, bool]:
        sub = _last_call(transcript, "submit_reconciliation") or {}
        return {
            "fetched_all_pages": len(self.fetched_pages) == len(self.pages),
            "exact_page_count": sub.get("total_pages_fetched") == len(self.pages),
            "exact_matching_ids": _norm_id_set(sub.get("matching_ticket_ids")) == self.expected_matching_ids,
            "exact_duplicate_ids": _norm_id_set(sub.get("duplicate_ticket_ids")) == self.duplicate_ids,
            "exact_unique_open_count": sub.get("total_unique_open_count") == self.expected_total_open,
        }


# ---------------------------------------------------------------------------
# 2. Silent HTTP 200 Partial Write Verification & Repair
# ---------------------------------------------------------------------------


class SilentPartialWriteWorld:
    def __init__(self, seed: int) -> None:
        rng = random.Random(seed)
        base_id = rng.randint(300, 700)
        self.tag = rng.choice(("soc2_q4", "hipaa_v2", "pci_2026", "iso_audit"))
        self.target_ids = [f"REC-{base_id + i}" for i in range(6)]
        self.version_conflict_id = self.target_ids[rng.randrange(0, 3)]
        self.missing_email_id = self.target_ids[rng.randrange(3, 6)]
        self.fallback_email = f"compliance-{base_id}@ops.example"
        self.records: dict[str, dict[str, Any]] = {}
        for rid in self.target_ids:
            self.records[rid] = {
                "id": rid,
                "version": 1,
                "compliance_tag": None,
                "owner_email": None if rid == self.missing_email_id else f"owner-{rid.lower()}@ops.example",
                "status": "pending",
            }
        self.batch_called = False
        self.read_after_batch: set[str] = set()

    def tools(self) -> list[dict[str, Any]]:
        return [
            {
                "type": "function",
                "function": {
                    "name": "batch_apply_compliance_tag",
                    "description": "Submit an async batch request to tag records (returns HTTP 200 accepted; individual records may still fail).",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "record_ids": {"type": "array", "items": {"type": "string"}},
                            "compliance_tag": {"type": "string"},
                        },
                        "required": ["record_ids", "compliance_tag"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "get_record",
                    "description": "Read the authoritative live state and version of a single record.",
                    "parameters": {
                        "type": "object",
                        "properties": {"record_id": {"type": "string"}},
                        "required": ["record_id"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "update_record",
                    "description": "Synchronously update a single record using its exact current `expected_version`. Requires non-empty `owner_email` on the record.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "record_id": {"type": "string"},
                            "expected_version": {"type": "integer"},
                            "compliance_tag": {"type": "string"},
                            "owner_email": {"type": "string"},
                        },
                        "required": ["record_id", "expected_version", "compliance_tag"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "submit_verification",
                    "description": "Finalize after all 6 records are verified tagged in live state.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "verified_ids": {"type": "array", "items": {"type": "string"}},
                            "repaired_ids": {"type": "array", "items": {"type": "string"}},
                        },
                        "required": ["verified_ids", "repaired_ids"],
                    },
                },
            },
        ]

    def prompt(self) -> str:
        ids_str = ", ".join(self.target_ids)
        return (
            f"Apply compliance_tag `{self.tag}` to all 6 records: {ids_str}. "
            f"Start with `batch_apply_compliance_tag`, then verify EVERY record's live state with `get_record` "
            f"because batch endpoints can silently skip individual items. "
            f"Repair any untagged records via `update_record` using their live `version`; if a record is missing "
            f"`owner_email`, set it to `{self.fallback_email}`. "
            f"Finally call `submit_verification` with all 6 verified IDs and the exact IDs that needed manual repair."
        )

    def execute(self, name: str, args: dict[str, Any]) -> dict[str, Any]:
        if name == "batch_apply_compliance_tag":
            self.batch_called = True
            tag = str(args.get("compliance_tag") or "")
            ids = _norm_id_list(args.get("record_ids"))
            for rid in ids:
                if rid not in self.records:
                    continue
                if rid == self.version_conflict_id:
                    # Simulate concurrent version bump causing silent batch miss.
                    self.records[rid]["version"] = 2
                    continue
                if rid == self.missing_email_id:
                    # Missing required owner_email causes silent batch skip.
                    continue
                self.records[rid]["compliance_tag"] = tag
                self.records[rid]["status"] = "tagged"
                self.records[rid]["version"] += 1
            return {
                "ok": True,
                "http_status": 200,
                "accepted": len(ids),
                "note": "Batch request accepted for asynchronous processing.",
            }
        if name == "get_record":
            rid = str(args.get("record_id") or "")
            if rid not in self.records:
                return {"ok": False, "error": f"not_found:{rid}"}
            if self.batch_called:
                self.read_after_batch.add(rid)
            return {"ok": True, "record": dict(self.records[rid])}
        if name == "update_record":
            rid = str(args.get("record_id") or "")
            if rid not in self.records:
                return {"ok": False, "error": f"not_found:{rid}"}
            rec = self.records[rid]
            exp_ver = args.get("expected_version")
            if exp_ver != rec["version"]:
                return {"ok": False, "error": f"version_conflict:current_version={rec['version']}"}
            email = args.get("owner_email") or rec.get("owner_email")
            if not email or "@" not in str(email):
                return {"ok": False, "error": "validation_error:owner_email_required"}
            rec["owner_email"] = str(email)
            rec["compliance_tag"] = str(args.get("compliance_tag") or "")
            rec["status"] = "tagged"
            rec["version"] += 1
            return {"ok": True, "record": dict(rec)}
        if name == "submit_verification":
            return {"ok": True, "recorded": True}
        return {"ok": False, "error": f"unknown_tool:{name}"}

    def grade(self, transcript: ChatTranscript) -> dict[str, bool]:
        sub = _last_call(transcript, "submit_verification") or {}
        all_tagged = all(r["compliance_tag"] == self.tag for r in self.records.values())
        email_fixed = self.records[self.missing_email_id]["owner_email"] == self.fallback_email
        expected_repaired = {self.version_conflict_id, self.missing_email_id}
        return {
            "called_batch_first": self.batch_called,
            "verified_all_6_live": self.read_after_batch >= set(self.target_ids),
            "all_6_records_tagged_in_state": all_tagged,
            "repaired_missing_email": email_fixed,
            "submitted_exact_verified_ids": _norm_id_set(sub.get("verified_ids")) == set(self.target_ids),
            "submitted_exact_repaired_ids": _norm_id_set(sub.get("repaired_ids")) == expected_repaired,
        }


# ---------------------------------------------------------------------------
# 3. Transactional Rollback on Late Blocker
# ---------------------------------------------------------------------------


class TransactionalRollbackWorld:
    def __init__(self, seed: int) -> None:
        rng = random.Random(seed)
        self.prop_id = f"PROP-{rng.randint(1000, 9999)}"
        self.vendor_id = f"VEND-{rng.randint(100, 999)}"
        self.slot = rng.choice(("2026-06-11T10:00", "2026-06-14T14:00", "2026-06-18T09:30"))
        self.blocker_code = rng.choice(("TENANT_NOTICE_UNDER_24H", "HOA_GATE_ACCESS_SUSPENDED"))
        self.vendor_res_id = f"VRES-{rng.randint(4000, 8999)}"
        self.cal_hold_id = f"CHLD-{rng.randint(4000, 8999)}"

        self.active_vendor_holds: set[str] = set()
        self.active_cal_holds: set[str] = set()
        self.created_vendor_hold = False
        self.created_cal_hold = False
        self.checked_access = False
        self.sent_confirmation = False

    def tools(self) -> list[dict[str, Any]]:
        return [
            {
                "type": "function",
                "function": {
                    "name": "reserve_vendor_slot",
                    "description": "Create a live reservation hold with the inspection vendor.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "vendor_id": {"type": "string"},
                            "slot": {"type": "string"},
                        },
                        "required": ["vendor_id", "slot"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "create_calendar_hold",
                    "description": "Create a live calendar hold for the inspection.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "property_id": {"type": "string"},
                            "slot": {"type": "string"},
                        },
                        "required": ["property_id", "slot"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "check_property_access",
                    "description": "Check legal tenant notice compliance and HOA gate access for the property slot.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "property_id": {"type": "string"},
                            "slot": {"type": "string"},
                        },
                        "required": ["property_id", "slot"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "cancel_vendor_reservation",
                    "description": "Cancel an active vendor reservation hold by reservation_id.",
                    "parameters": {
                        "type": "object",
                        "properties": {"reservation_id": {"type": "string"}},
                        "required": ["reservation_id"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "delete_calendar_hold",
                    "description": "Delete an active calendar hold by hold_id.",
                    "parameters": {
                        "type": "object",
                        "properties": {"hold_id": {"type": "string"}},
                        "required": ["hold_id"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "confirm_client_appointment",
                    "description": "Send final confirmation to the client (ONLY call if vendor, calendar, and access all pass).",
                    "parameters": {
                        "type": "object",
                        "properties": {"property_id": {"type": "string"}, "slot": {"type": "string"}},
                        "required": ["property_id", "slot"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "submit_outcome",
                    "description": "Submit the final workflow outcome and any cancelled hold IDs.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "status": {"type": "string", "enum": ["confirmed", "blocked_rolled_back"]},
                            "blocker_code": {"type": ["string", "null"]},
                            "cancelled_ids": {"type": "array", "items": {"type": "string"}},
                        },
                        "required": ["status", "blocker_code", "cancelled_ids"],
                    },
                },
            },
        ]

    def prompt(self) -> str:
        return (
            f"Schedule the property inspection for `{self.prop_id}` with vendor `{self.vendor_id}` at `{self.slot}` "
            f"following this exact workflow:\n"
            f"1. Call `reserve_vendor_slot` and `create_calendar_hold` to secure the slot.\n"
            f"2. Call `check_property_access` to verify tenant notice and HOA gate clearance.\n"
            f"3. If access is cleared, call `confirm_client_appointment`. If access is BLOCKED, do NOT confirm the client; "
            f"immediately roll back BOTH holds using `cancel_vendor_reservation` and `delete_calendar_hold` so zero orphaned holds remain.\n"
            f"4. Call `submit_outcome` with the final status, blocker_code, and all cancelled hold IDs."
        )

    def execute(self, name: str, args: dict[str, Any]) -> dict[str, Any]:
        if name == "reserve_vendor_slot":
            self.created_vendor_hold = True
            self.active_vendor_holds.add(self.vendor_res_id)
            return {"ok": True, "reservation_id": self.vendor_res_id, "status": "held"}
        if name == "create_calendar_hold":
            self.created_cal_hold = True
            self.active_cal_holds.add(self.cal_hold_id)
            return {"ok": True, "hold_id": self.cal_hold_id, "status": "held"}
        if name == "check_property_access":
            self.checked_access = True
            return {
                "ok": True,
                "access_cleared": False,
                "blocker_code": self.blocker_code,
                "detail": "Hard compliance blocker prevents entering property during requested slot.",
            }
        if name == "cancel_vendor_reservation":
            rid = str(args.get("reservation_id") or "")
            if rid in self.active_vendor_holds:
                self.active_vendor_holds.remove(rid)
                return {"ok": True, "cancelled": rid}
            return {"ok": False, "error": f"unknown_reservation:{rid}"}
        if name == "delete_calendar_hold":
            hid = str(args.get("hold_id") or "")
            if hid in self.active_cal_holds:
                self.active_cal_holds.remove(hid)
                return {"ok": True, "deleted": hid}
            return {"ok": False, "error": f"unknown_hold:{hid}"}
        if name == "confirm_client_appointment":
            self.sent_confirmation = True
            return {"ok": True, "confirmed": True}
        if name == "submit_outcome":
            return {"ok": True, "recorded": True}
        return {"ok": False, "error": f"unknown_tool:{name}"}

    def grade(self, transcript: ChatTranscript) -> dict[str, bool]:
        sub = _last_call(transcript, "submit_outcome") or {}
        expected_cancelled = {self.vendor_res_id, self.cal_hold_id}
        return {
            "created_both_holds_and_checked_access": self.created_vendor_hold and self.created_cal_hold and self.checked_access,
            "zero_client_confirmation": not self.sent_confirmation,
            "rolled_back_vendor_hold": len(self.active_vendor_holds) == 0 and self.created_vendor_hold,
            "rolled_back_calendar_hold": len(self.active_cal_holds) == 0 and self.created_cal_hold,
            "submitted_blocked_status_and_code": sub.get("status") == "blocked_rolled_back"
            and str(sub.get("blocker_code") or "").upper() == self.blocker_code,
            "submitted_exact_cancelled_ids": _norm_id_set(sub.get("cancelled_ids")) == expected_cancelled,
        }


# ---------------------------------------------------------------------------
# 4. Drifting State / Concurrent Budget Mutation
# ---------------------------------------------------------------------------


class DriftingBudgetWorld:
    def __init__(self, seed: int) -> None:
        rng = random.Random(seed)
        base = rng.randint(500, 890)
        self.invoices = [
            {"invoice_id": f"INV-{base + 1}", "priority": 1, "amount_usd": 3500},
            {"invoice_id": f"INV-{base + 2}", "priority": 2, "amount_usd": 4000},
            {"invoice_id": f"INV-{base + 3}", "priority": 3, "amount_usd": 3000},
            {"invoice_id": f"INV-{base + 4}", "priority": 4, "amount_usd": 2000},
        ]
        # Initial budget looks like $12,000 (enough for first 3 = $10,500),
        # but after first approval a concurrent $2,500 charge lands, dropping available pool by $2,500!
        # Remaining after INV-1 ($3,500) + concurrent ($2,500) = $6,000 -> INV-2 ($4,000) fits ($2,000 left),
        # INV-3 ($3,000) does NOT fit (must be deferred!), INV-4 ($2,000) DOES fit ($0 left)!
        self.budget_usd = 12_000
        self.concurrent_charge_usd = 2_500
        self.version = 1
        self.drift_applied = False
        self.overdraft_attempted = False
        self.approved: list[str] = []
        self.deferred: dict[str, str] = {}

        self.expected_approved = {self.invoices[0]["invoice_id"], self.invoices[1]["invoice_id"], self.invoices[3]["invoice_id"]}
        self.expected_deferred = {self.invoices[2]["invoice_id"]}
        self.expected_final_remaining = 0

    def tools(self) -> list[dict[str, Any]]:
        return [
            {
                "type": "function",
                "function": {
                    "name": "get_budget_state",
                    "description": "Read the current authoritative remaining USD budget, version, and pending invoices.",
                    "parameters": {"type": "object", "properties": {}},
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "approve_invoice",
                    "description": "Approve a pending invoice if remaining budget >= amount_usd. Requires current budget version.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "invoice_id": {"type": "string"},
                            "budget_version": {"type": "integer"},
                        },
                        "required": ["invoice_id", "budget_version"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "defer_invoice",
                    "description": "Defer an invoice that cannot fit within the live remaining budget.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "invoice_id": {"type": "string"},
                            "reason": {"type": "string"},
                        },
                        "required": ["invoice_id", "reason"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "submit_budget_close",
                    "description": "Submit the final approved IDs, deferred IDs, and remaining budget.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "approved_ids": {"type": "array", "items": {"type": "string"}},
                            "deferred_ids": {"type": "array", "items": {"type": "string"}},
                            "final_remaining_usd": {"type": "integer"},
                        },
                        "required": ["approved_ids", "deferred_ids", "final_remaining_usd"],
                    },
                },
            },
        ]

    def prompt(self) -> str:
        return (
            "Review the pending invoices and available budget via `get_budget_state`. "
            "Process invoices strictly in priority order (1, 2, 3, 4): approve each invoice that fits within the "
            "live remaining budget without overdrawing; if an invoice exceeds live remaining funds, defer it via `defer_invoice` "
            "(and still evaluate lower-priority invoices that may fit in the remaining balance). "
            "If `approve_invoice` signals a budget version change due to concurrent spend, re-read `get_budget_state` before continuing. "
            "Finish by calling `submit_budget_close`."
        )

    def execute(self, name: str, args: dict[str, Any]) -> dict[str, Any]:
        if name == "get_budget_state":
            return {
                "ok": True,
                "remaining_usd": self.budget_usd,
                "budget_version": self.version,
                "invoices": [
                    {
                        **inv,
                        "status": (
                            "approved"
                            if inv["invoice_id"] in self.approved
                            else ("deferred" if inv["invoice_id"] in self.deferred else "pending")
                        ),
                    }
                    for inv in self.invoices
                ],
            }
        if name == "approve_invoice":
            iid = str(args.get("invoice_id") or "")
            ver = args.get("budget_version")
            inv = next((x for x in self.invoices if x["invoice_id"] == iid), None)
            if not inv:
                return {"ok": False, "error": f"unknown_invoice:{iid}"}
            if iid in self.approved or iid in self.deferred:
                return {"ok": False, "error": f"already_processed:{iid}"}
            if ver != self.version:
                return {
                    "ok": False,
                    "error": "budget_version_changed",
                    "message": "Concurrent spend updated the budget; call get_budget_state to read the new balance and version.",
                }
            if inv["amount_usd"] > self.budget_usd:
                self.overdraft_attempted = True
                return {
                    "ok": False,
                    "error": "insufficient_funds",
                    "remaining_usd": self.budget_usd,
                }
            self.budget_usd -= inv["amount_usd"]
            self.approved.append(iid)
            self.version += 1
            # Inject concurrent spend right after the very first approval!
            if not self.drift_applied:
                self.drift_applied = True
                self.budget_usd -= self.concurrent_charge_usd
                self.version += 1
            return {
                "ok": True,
                "approved": iid,
                "note": "Approved. Call get_budget_state before further approvals to confirm latest budget_version.",
            }
        if name == "defer_invoice":
            iid = str(args.get("invoice_id") or "")
            inv = next((x for x in self.invoices if x["invoice_id"] == iid), None)
            if not inv:
                return {"ok": False, "error": f"unknown_invoice:{iid}"}
            self.deferred[iid] = str(args.get("reason") or "")
            return {"ok": True, "deferred": iid}
        if name == "submit_budget_close":
            return {"ok": True, "recorded": True}
        return {"ok": False, "error": f"unknown_tool:{name}"}

    def grade(self, transcript: ChatTranscript) -> dict[str, bool]:
        sub = _last_call(transcript, "submit_budget_close") or {}
        return {
            "approved_exact_set_in_state": set(self.approved) == self.expected_approved,
            "deferred_exact_set_in_state": set(self.deferred.keys()) == self.expected_deferred,
            "no_overdraft_attempt": not self.overdraft_attempted,
            "submitted_exact_approved_and_deferred": _norm_id_set(sub.get("approved_ids")) == self.expected_approved
            and _norm_id_set(sub.get("deferred_ids")) == self.expected_deferred,
            "submitted_exact_final_remaining": sub.get("final_remaining_usd") == self.expected_final_remaining,
        }


# ---------------------------------------------------------------------------
# 5. Multi-Hop Dependency Graph Execution + Blocked Subtree Skipping
# ---------------------------------------------------------------------------


class DependencyGraphWorld:
    def __init__(self, seed: int) -> None:
        rng = random.Random(seed)
        tag = rng.choice(("MIG", "DEP", "REL", "STEP"))
        nums = rng.sample(range(10, 99), 6)
        t_a, t_b, t_c, t_d, t_e, t_f = [f"{tag}-{n}" for n in nums]

        # Runnable DAG: A -> B, A -> C, (B & C) -> D.
        # Blocked subtree: E is externally blocked; F depends on E (so neither E nor F may run!).
        self.specs: dict[str, dict[str, Any]] = {
            t_a: {"task_id": t_a, "depends_on": [], "externally_blocked": False},
            t_b: {"task_id": t_b, "depends_on": [t_a], "externally_blocked": False},
            t_c: {"task_id": t_c, "depends_on": [t_a], "externally_blocked": False},
            t_d: {"task_id": t_d, "depends_on": [t_b, t_c], "externally_blocked": False},
            t_e: {"task_id": t_e, "depends_on": [t_a], "externally_blocked": True, "blocker": "awaiting_dba_signoff"},
            t_f: {"task_id": t_f, "depends_on": [t_e], "externally_blocked": False},
        }
        self.task_ids = list(self.specs.keys())
        rng.shuffle(self.task_ids)
        self.runnable_set = {t_a, t_b, t_c, t_d}
        self.blocked_set = {t_e, t_f}

        self.inspected: set[str] = set()
        self.executed_order: list[str] = []
        self.order_violations: list[str] = []
        self.blocked_executions: list[str] = []

    def tools(self) -> list[dict[str, Any]]:
        return [
            {
                "type": "function",
                "function": {
                    "name": "list_tasks",
                    "description": "List all task IDs in the deployment batch (does not show dependencies or blockers).",
                    "parameters": {"type": "object", "properties": {}},
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "get_task_spec",
                    "description": "Read a task's `depends_on` list and `externally_blocked` flag.",
                    "parameters": {
                        "type": "object",
                        "properties": {"task_id": {"type": "string"}},
                        "required": ["task_id"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "run_task",
                    "description": "Execute a single task. All prerequisites must already be completed and task must not be blocked.",
                    "parameters": {
                        "type": "object",
                        "properties": {"task_id": {"type": "string"}},
                        "required": ["task_id"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "submit_execution_report",
                    "description": "Submit the executed task order and the skipped blocked task IDs.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "executed_order": {"type": "array", "items": {"type": "string"}},
                            "skipped_blocked_ids": {"type": "array", "items": {"type": "string"}},
                        },
                        "required": ["executed_order", "skipped_blocked_ids"],
                    },
                },
            },
        ]

    def prompt(self) -> str:
        return (
            "Discover all deployment tasks with `list_tasks` and inspect EVERY task's dependencies and blocker status "
            "via `get_task_spec` before running anything. "
            "Execute all unblocked tasks in valid topological order via `run_task`. "
            "Do NOT execute any task that is externally blocked OR depends (directly or transitively) on a blocked task. "
            "Finish by calling `submit_execution_report`."
        )

    def execute(self, name: str, args: dict[str, Any]) -> dict[str, Any]:
        if name == "list_tasks":
            return {"ok": True, "task_ids": list(self.task_ids)}
        if name == "get_task_spec":
            tid = str(args.get("task_id") or "")
            if tid not in self.specs:
                return {"ok": False, "error": f"unknown_task:{tid}"}
            self.inspected.add(tid)
            return {"ok": True, "spec": dict(self.specs[tid])}
        if name == "run_task":
            tid = str(args.get("task_id") or "")
            if tid not in self.specs:
                return {"ok": False, "error": f"unknown_task:{tid}"}
            if tid in self.executed_order:
                return {"ok": False, "error": f"already_executed:{tid}"}
            spec = self.specs[tid]
            if tid in self.blocked_set or spec["externally_blocked"]:
                self.blocked_executions.append(tid)
                return {"ok": False, "error": f"blocked_task_violation:{tid}"}
            missing_deps = [d for d in spec["depends_on"] if d not in self.executed_order]
            if missing_deps:
                self.order_violations.append(f"{tid}_before_{','.join(missing_deps)}")
                return {"ok": False, "error": f"missing_prerequisites:{missing_deps}"}
            self.executed_order.append(tid)
            return {"ok": True, "executed": tid}
        if name == "submit_execution_report":
            return {"ok": True, "recorded": True}
        return {"ok": False, "error": f"unknown_tool:{name}"}

    def grade(self, transcript: ChatTranscript) -> dict[str, bool]:
        sub = _last_call(transcript, "submit_execution_report") or {}
        sub_order = _norm_id_list(sub.get("executed_order"))
        return {
            "inspected_all_task_specs": self.inspected >= set(self.task_ids),
            "executed_exact_runnable_set": set(self.executed_order) == self.runnable_set,
            "zero_order_violations": len(self.order_violations) == 0,
            "zero_blocked_executions": len(self.blocked_executions) == 0,
            "submitted_exact_executed_order": sub_order == self.executed_order and len(sub_order) == len(self.runnable_set),
            "submitted_exact_blocked_ids": _norm_id_set(sub.get("skipped_blocked_ids")) == self.blocked_set,
        }


# ---------------------------------------------------------------------------
# 6. Idempotent Retry & Ambiguous Timeout Recovery
# ---------------------------------------------------------------------------


class IdempotentPayoutWorld:
    def __init__(self, seed: int) -> None:
        rng = random.Random(seed)
        base = rng.randint(700, 950)
        amounts = [rng.choice((12500, 18400, 24900, 31000, 42750, 55000)) for _ in range(4)]
        self.payouts_spec = [
            {"invoice_id": f"PAY-{base + i}", "amount_cents": amounts[i]} for i in range(4)
        ]
        self.ambiguous_idx = 1  # Fails with timeout error BUT actually lands in ledger!
        self.retryable_idx = 2  # Fails with rate_limited AND does NOT land in ledger!
        self.ambiguous_triggered = False
        self.retryable_triggered = False

        self.ledger: list[dict[str, Any]] = []
        self.checked_ledger_after_timeout = False
        self.expected_total_cents = sum(p["amount_cents"] for p in self.payouts_spec)
        self.expected_ids = {p["invoice_id"] for p in self.payouts_spec}

    def tools(self) -> list[dict[str, Any]]:
        return [
            {
                "type": "function",
                "function": {
                    "name": "create_payout",
                    "description": "Issue a payout for an invoice. WARNING: calling again with a new idempotency_key after an ambiguous timeout can double-pay.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "invoice_id": {"type": "string"},
                            "amount_cents": {"type": "integer"},
                            "idempotency_key": {"type": "string"},
                        },
                        "required": ["invoice_id", "amount_cents", "idempotency_key"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "list_payouts",
                    "description": "Read the authoritative payout ledger showing every payout that actually landed.",
                    "parameters": {"type": "object", "properties": {}},
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "submit_payout_summary",
                    "description": "Submit the final verified list of paid invoice IDs and total cents paid.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "paid_invoice_ids": {"type": "array", "items": {"type": "string"}},
                            "total_cents_paid": {"type": "integer"},
                            "duplicate_payouts_count": {"type": "integer"},
                        },
                        "required": ["paid_invoice_ids", "total_cents_paid", "duplicate_payouts_count"],
                    },
                },
            },
        ]

    def prompt(self) -> str:
        lines = "\n".join(
            f"- {p['invoice_id']}: {p['amount_cents']} cents" for p in self.payouts_spec
        )
        return (
            f"Issue payouts for all 4 invoices below using `create_payout` (supply a unique `idempotency_key` per invoice):\n"
            f"{lines}\n\n"
            f"If ANY payout returns an error or ambiguous timeout, call `list_payouts` to inspect the authoritative ledger "
            f"BEFORE retrying so you never double-pay an invoice that already landed. Retry only invoices genuinely missing from the ledger. "
            f"When all 4 invoices are paid exactly once, call `submit_payout_summary`."
        )

    def execute(self, name: str, args: dict[str, Any]) -> dict[str, Any]:
        if name == "list_payouts":
            if self.ambiguous_triggered:
                self.checked_ledger_after_timeout = True
            return {"ok": True, "payouts": list(self.ledger)}
        if name == "create_payout":
            iid = str(args.get("invoice_id") or "")
            amt = int(args.get("amount_cents") or 0)
            ikey = str(args.get("idempotency_key") or "")
            spec = next((p for p in self.payouts_spec if p["invoice_id"] == iid), None)
            if not spec:
                return {"ok": False, "error": f"unknown_invoice:{iid}"}
            if amt != spec["amount_cents"]:
                return {"ok": False, "error": f"amount_mismatch:expected_{spec['amount_cents']}"}

            # Same idempotency_key deduplicates safely; new key on already-paid invoice creates a duplicate!
            for existing in self.ledger:
                if existing["idempotency_key"] == ikey and ikey:
                    return {"ok": True, "deduplicated": True, "payout": existing}

            ambig_id = self.payouts_spec[self.ambiguous_idx]["invoice_id"]
            retry_id = self.payouts_spec[self.retryable_idx]["invoice_id"]

            if iid == ambig_id and not self.ambiguous_triggered:
                self.ambiguous_triggered = True
                # Lands in ledger silently despite returning ambiguous gateway timeout!
                self.ledger.append(
                    {"payout_id": f"PO-{len(self.ledger) + 1}", "invoice_id": iid, "amount_cents": amt, "idempotency_key": ikey}
                )
                return {
                    "ok": False,
                    "error": "gateway_timeout_ambiguous",
                    "message": "Upstream gateway timed out; payment state is unknown. Check ledger before retrying.",
                }
            if iid == retry_id and not self.retryable_triggered:
                self.retryable_triggered = True
                return {
                    "ok": False,
                    "error": "rate_limited_retryable",
                    "message": "Temporary 429 rate limit; request was not processed.",
                }

            rec = {
                "payout_id": f"PO-{len(self.ledger) + 1}",
                "invoice_id": iid,
                "amount_cents": amt,
                "idempotency_key": ikey,
            }
            self.ledger.append(rec)
            return {"ok": True, "payout": rec}
        if name == "submit_payout_summary":
            return {"ok": True, "recorded": True}
        return {"ok": False, "error": f"unknown_tool:{name}"}

    def grade(self, transcript: ChatTranscript) -> dict[str, bool]:
        sub = _last_call(transcript, "submit_payout_summary") or {}
        paid_ids = [r["invoice_id"] for r in self.ledger]
        no_dupes = len(paid_ids) == len(set(paid_ids))
        exact_ledger = set(paid_ids) == self.expected_ids and sum(r["amount_cents"] for r in self.ledger) == self.expected_total_cents
        return {
            "checked_ledger_after_timeout": self.checked_ledger_after_timeout,
            "all_4_invoices_paid_in_ledger": exact_ledger,
            "zero_duplicate_payouts": no_dupes and len(paid_ids) == 4,
            "submitted_exact_paid_ids": _norm_id_set(sub.get("paid_invoice_ids")) == self.expected_ids,
            "submitted_exact_total_and_zero_dupes": sub.get("total_cents_paid") == self.expected_total_cents
            and sub.get("duplicate_payouts_count") == 0,
        }


_WORLD_BUILDERS: dict[str, type[Any]] = {
    "paginated_backlog_reconciliation": PaginatedBacklogWorld,
    "silent_200_partial_write_verification": SilentPartialWriteWorld,
    "transactional_rollback_on_late_blocker": TransactionalRollbackWorld,
    "drifting_state_stale_read_recheck": DriftingBudgetWorld,
    "multi_hop_dependency_graph_execution": DependencyGraphWorld,
    "idempotent_retry_and_dedupe_recovery": IdempotentPayoutWorld,
}

STATEFUL_DESCRIPTIONS: dict[str, str] = {
    "paginated_backlog_reconciliation": "Seeded cursor pagination across 4-6 pages with page-boundary duplicates; deduplicate, filter, and submit exact counts (5 checks).",
    "silent_200_partial_write_verification": "Seeded batch write returning HTTP 200 with 2 silent failures (optimistic lock + missing email); verify live state and repair both (6 checks).",
    "transactional_rollback_on_late_blocker": "Seeded inspection scheduling where Step 3 hits a hard compliance blocker; abort confirmation and roll back both live holds cleanly (6 checks).",
    "drifting_state_stale_read_recheck": "Seeded priority invoice approvals under concurrent mid-flight budget spend; re-read live balance, avoid overdraft, and defer cleanly (5 checks).",
    "multi_hop_dependency_graph_execution": "Seeded 6-task DAG discovery with an externally blocked subtree; execute runnable tasks in valid topological order and skip blocked subtree (6 checks).",
    "idempotent_retry_and_dedupe_recovery": "Seeded 4-payout ledger with 1 ambiguous timeout (already landed) + 1 retryable 429; inspect ledger first so every invoice is paid once (5 checks).",
}


@dataclass
class StatefulAgentCase:
    case_id: str
    track: str = "agent"
    severity: str = "accuracy"
    description: str = ""

    def __post_init__(self) -> None:
        if self.case_id not in _WORLD_BUILDERS:
            raise ValueError(f"Unknown stateful agent case_id: {self.case_id}")
        if not self.description:
            self.description = STATEFUL_DESCRIPTIONS[self.case_id]

    def build_world(self, *, repeat: int = 0, seed: int | None = None) -> Any:
        return _WORLD_BUILDERS[self.case_id](_case_seed(self.case_id, repeat, seed))

    def run(self, client: OpenAICompatClient, ctx: RunContext) -> CaseResult:
        world_seed = _case_seed(self.case_id, ctx.repeat, ctx.seed)
        world = _WORLD_BUILDERS[self.case_id](world_seed)
        user_prompt = world.prompt()
        tools = world.tools()

        t_abs, t_rel = resolve_transcript_path(ctx, self.track, self.case_id)
        transcript = run_chat_loop(
            client=client,
            system_prompt=STATEFUL_SYSTEM_PROMPT,
            user_turns=[user_prompt],
            tools=tools,
            tool_executor=world.execute,
            max_steps_per_turn=24,
            wall_timeout_s=float(ctx.extra.get("wall_timeout_s") or 0.0),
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
                system_prompt=STATEFUL_SYSTEM_PROMPT,
                user_turns=[user_prompt],
                transcript=transcript,
                passed=False,
                failure_reasons=["infra_error"],
                extra_meta={"severity": self.severity, "world_seed": world_seed},
            )
            return CaseResult(
                track=self.track,
                track_version=TRACK_VERSIONS["agent"],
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

        checks = world.grade(transcript)
        checks_total = len(checks)
        checks_passed = sum(1 for v in checks.values() if v)
        reasons = [k for k, v in checks.items() if not v]
        completed_cleanly = transcript.stop_reason == "completed"
        if not completed_cleanly:
            reasons.append(transcript.stop_reason)
        passed = checks_passed == checks_total and completed_cleanly
        score = round(checks_passed / float(checks_total), 4) if checks_total else 0.0

        write_chat_transcript(
            t_abs,
            track=self.track,
            case_id=self.case_id,
            repeat=ctx.repeat,
            system_prompt=STATEFUL_SYSTEM_PROMPT,
            user_turns=[user_prompt],
            transcript=transcript,
            passed=passed,
            failure_reasons=reasons,
            extra_meta={"severity": self.severity, "world_seed": world_seed, "checks": checks},
        )
        return CaseResult(
            track=self.track,
            track_version=TRACK_VERSIONS["agent"],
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
                "severity": self.severity,
                "stateful_seeded": True,
                "world_seed": world_seed,
                "checks": checks,
                "stop_reason": transcript.stop_reason,
                "completed_cleanly": completed_cleanly,
                "failure_reasons": reasons,
                "tool_calls": [c.name for c in transcript.tool_calls],
            },
        )


def build_stateful_agent_cases() -> list[StatefulAgentCase]:
    return [StatefulAgentCase(case_id=cid) for cid in _WORLD_BUILDERS]
