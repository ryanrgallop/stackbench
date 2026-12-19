from __future__ import annotations

import json
from pathlib import Path

import httpx

from stackbench.agents.chat_loop import ChatTranscript, TurnRecord
from stackbench.client import OpenAICompatClient
from stackbench.packs import RunContext
from stackbench.tracks.legal import (
    CUAD_FAST_10,
    CUAD_FULL_20,
    CuadCategorySpec,
    CuadContractCase,
    CuadContractRecord,
    build_legal_cases,
    check_legal_environment,
    grade_cuad_response,
    load_cuad_contract,
)


def _tx(text: str) -> ChatTranscript:
    return ChatTranscript(
        turns=[TurnRecord(turn=1, user_prompt="q", assistant_text=text, tool_calls=[])],
        tool_calls=[],
    )


def _sample_record() -> CuadContractRecord:
    text = (
        "MASTER SUPPLY AGREEMENT\n\n"
        "This Master Supply Agreement is entered into as of March 15, 2024 between Acme Widgets Inc. and Beta Retail LLC.\n"
        "Section 8. Governing Law. This Agreement shall be governed by and construed in accordance with the laws of the State of Delaware.\n"
        "Section 11. Cap on Liability. Neither party's aggregate liability under this Agreement shall exceed $500,000.\n"
        "Section 12. Anti-Assignment. Neither party may assign this Agreement without the prior written consent of the other party.\n"
    )
    cats = (
        CuadCategorySpec("Document Name", "The name of the contract", True, ("MASTER SUPPLY AGREEMENT",)),
        CuadCategorySpec(
            "Governing Law",
            "Which state/country's law governs the contract?",
            True,
            ("laws of the State of Delaware",),
        ),
        CuadCategorySpec(
            "Cap On Liability",
            "Does the contract include a cap on liability?",
            True,
            ("Neither party's aggregate liability under this Agreement shall exceed $500,000.",),
        ),
        CuadCategorySpec(
            "Anti-Assignment",
            "Is consent required for assignment?",
            True,
            ("Neither party may assign this Agreement without the prior written consent of the other party.",),
        ),
        CuadCategorySpec("Most Favored Nation", "Is there a most favored nation clause?", False, ()),
        CuadCategorySpec("Non-Compete", "Is there a non-compete restriction?", False, ()),
        CuadCategorySpec("Source Code Escrow", "Is source code placed in escrow?", False, ()),
        CuadCategorySpec("Liquidated Damages", "Is there a liquidated damages clause?", False, ()),
    )
    return CuadContractRecord(title="SAMPLE_SUPPLY_AGREEMENT", text=text, categories=cats)


def test_cuad_grader_exact_grounding_and_abstention() -> None:
    rec = _sample_record()
    good_payload = {
        "Document Name": {"present": True, "quote": "MASTER SUPPLY AGREEMENT"},
        "Governing Law": {
            "present": True,
            "quote": "This Agreement shall be governed by and construed in accordance with the laws of the State of Delaware.",
        },
        "Cap On Liability": {
            "present": True,
            "quote": "Neither party's aggregate liability under this Agreement shall exceed $500,000.",
        },
        "Anti-Assignment": {
            "present": True,
            "quote": "Neither party may assign this Agreement without the prior written consent of the other party.",
        },
        "Most Favored Nation": {"present": False, "quote": None},
        "Non-Compete": {"present": False, "quote": None},
        "Source Code Escrow": {"present": False, "quote": None},
        "Liquidated Damages": {"present": False, "quote": None},
    }
    res = grade_cuad_response(rec, _tx(json.dumps(good_payload)))
    assert res["passed"] is True
    assert res["score"] == 1.0
    assert res["checks_passed"] == 8 and res["checks_total"] == 8
    assert res["presence_f1"] == 1.0
    assert res["grounded_recall"] == 1.0
    assert res["abstention_accuracy"] == 1.0
    assert res["hallucinated_quotes"] == 0

    # Hallucinated quote (not in contract) + false positive on absent clause must fail those checks.
    bad_payload = dict(good_payload)
    bad_payload["Cap On Liability"] = {
        "present": True,
        "quote": "Liability is strictly capped at nine million dollars under section 99.",
    }
    bad_payload["Non-Compete"] = {
        "present": True,
        "quote": "Neither party may assign this Agreement without the prior written consent of the other party.",
    }
    bad_res = grade_cuad_response(rec, _tx(json.dumps(bad_payload)))
    assert bad_res["passed"] is False
    assert bad_res["checks"]["Cap On Liability"] is False
    assert bad_res["checks"]["Non-Compete"] is False
    assert bad_res["hallucinated_quotes"] == 1
    assert bad_res["abstention_accuracy"] == 0.75


def test_cuad_missing_dataset_skips_cleanly(tmp_path: Path) -> None:
    assert len(build_legal_cases(profile="fast")) == len(CUAD_FAST_10) == 10
    assert len(build_legal_cases(profile="full")) == len(CUAD_FULL_20) == 20

    empty_dir = tmp_path / "no_cuad"
    info = check_legal_environment(cuad_dir=empty_dir)
    assert info["cuad_configured"] is False
    assert info["cuad_ready"] is False

    def _handler(_request: httpx.Request) -> httpx.Response:
        raise AssertionError("Should skip without calling LLM when CUAD dataset is missing")

    client = OpenAICompatClient(
        base_url="http://localhost:8000/v1",
        model="mock-legal",
        transport=httpx.MockTransport(_handler),
    )
    case = CuadContractCase(case_id="cuad_test", contract_title="MISSING_CONTRACT")
    res = case.run(
        client,
        RunContext(repeat=0, seed=None, temperature=None, profile="fast", extra={"cuad_dir": str(empty_dir)}),
    )
    assert res.status == "skipped"
    assert "cuad_dataset_not_found" in (res.error or "")


def test_cuad_loader_and_mock_run_from_local_json(tmp_path: Path) -> None:
    rec = _sample_record()
    cuad_json = {
        "version": "aok_v1.0",
        "data": [
            {
                "title": rec.title,
                "paragraphs": [
                    {
                        "context": rec.text,
                        "qas": [
                            {
                                "id": f"q_{i}",
                                "question": f'Highlight the parts related to "{c.name}". Details: {c.definition}',
                                "is_impossible": not c.present,
                                "answers": [{"text": a, "answer_start": 0} for a in c.answers],
                            }
                            for i, c in enumerate(rec.categories)
                        ],
                    }
                ],
            }
        ],
    }
    (tmp_path / "CUAD_v1.json").write_text(json.dumps(cuad_json), encoding="utf-8")
    loaded = load_cuad_contract(rec.title, cuad_dir=tmp_path)
    assert loaded is not None
    assert len(loaded.categories) == 8

    perfect = {
        c.name: ({"present": True, "quote": c.answers[0]} if c.present else {"present": False, "quote": None})
        for c in rec.categories
    }

    def _handler(_request: httpx.Request) -> httpx.Response:
        chunks = [
            {"choices": [{"delta": {"content": json.dumps(perfect)}, "finish_reason": "stop"}]},
            {"choices": [], "usage": {"prompt_tokens": 950, "completion_tokens": 180}},
        ]
        body = "".join(f"data: {json.dumps(c)}\n\n" for c in chunks) + "data: [DONE]\n\n"
        return httpx.Response(200, content=body.encode("utf-8"), headers={"content-type": "text/event-stream"})

    client = OpenAICompatClient(
        base_url="http://localhost:8000/v1",
        model="mock-legal",
        transport=httpx.MockTransport(_handler),
    )
    case = CuadContractCase(case_id="cuad_sample", contract_title=rec.title)
    res = case.run(
        client,
        RunContext(
            repeat=0,
            seed=None,
            temperature=None,
            profile="fast",
            extra={"cuad_dir": str(tmp_path), "context_window": 131_072},
        ),
    )
    assert res.status == "pass"
    assert res.passed is True
    assert res.checks_passed == 8 and res.checks_total == 8
    assert res.details["presence_f1"] == 1.0
