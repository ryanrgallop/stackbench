from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import httpx

from stackbench.agents.code_loop import CodingSandbox, run_code_loop
from stackbench.client import OpenAICompatClient


def test_sandbox_containment_edit_errors_and_timeout(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    sb = CodingSandbox(ws)

    w = sb.write_file("hello.py", "x = 1\nx = 1\n")
    assert w["ok"] is True

    r = sb.read_file("hello.py", start_line=1, end_line=10)
    assert r["ok"] is True and "1: x = 1" in r["content"]

    s = sb.search_files("x = 1")
    assert s["ok"] is True and s["match_count"] == 2

    # Ambiguous edit logged.
    e_amb = sb.edit_file("hello.py", "x = 1", "x = 2")
    assert e_amb["ok"] is False and "ambiguous_match" in e_amb["error"]

    # Missing target logged.
    e_miss = sb.edit_file("hello.py", "y = 9", "y = 10")
    assert e_miss["ok"] is False and e_miss["error"] == "not_found"
    assert sb.edit_apply_errors == 2

    # Path traversal blocked.
    escape = sb.dispatch("read_file", {"path": "../outside.txt"})
    assert escape["ok"] is False and "SandboxContainmentError" in escape["error"]

    # Offline proxy env and timeout kill work.
    res = sb.run_command("python3 -c \"import os; print(os.environ['HTTP_PROXY'], os.environ['NO_PROXY'])\"")
    assert res["exit_code"] == 0
    assert "http://127.0.0.1:0" in res["stdout"]
    assert "127.0.0.1,localhost" in res["stdout"]

    to = sb.run_command("python3 -c \"import time; time.sleep(5)\"", timeout_s=1)
    assert to["timed_out"] is True


def test_code_loop_executes_tools_and_finishes(tmp_path: Path) -> None:
    ws = tmp_path / "ws_loop"
    ws.mkdir()
    sb = CodingSandbox(ws)

    turn = 0

    def handler(_request: httpx.Request) -> httpx.Response:
        nonlocal turn
        turn += 1
        if turn == 1:
            chunks: list[dict[str, Any]] = [
                {
                    "choices": [
                        {
                            "delta": {
                                "tool_calls": [
                                    {
                                        "index": 0,
                                        "id": "call_1",
                                        "function": {
                                            "name": "write_file",
                                            "arguments": json.dumps(
                                                {"path": "ans.txt", "content": "ok\n"}
                                            ),
                                        },
                                    }
                                ]
                            },
                            "finish_reason": "tool_calls",
                        }
                    ]
                }
            ]
        else:
            chunks = [{"choices": [{"delta": {"content": "Done."}, "finish_reason": "stop"}]}]
        body = "".join(f"data: {json.dumps(c)}\n\n" for c in chunks) + "data: [DONE]\n\n"
        return httpx.Response(
            200, content=body.encode("utf-8"), headers={"content-type": "text/event-stream"}
        )

    client = OpenAICompatClient(
        base_url="http://localhost:8000/v1",
        model="m",
        transport=httpx.MockTransport(handler),
    )
    transcript_file = tmp_path / "transcript.jsonl"
    res = run_code_loop(
        client=client,
        sandbox=sb,
        system_prompt="sys",
        user_prompt="create ans.txt",
        max_steps=5,
        transcript_path=transcript_file,
    )
    assert res.stop_reason == "completed"
    assert res.steps == 2
    assert (ws / "ans.txt").read_text(encoding="utf-8") == "ok\n"
    assert transcript_file.is_file()
    tx_rows = [json.loads(line) for line in transcript_file.read_text(encoding="utf-8").splitlines()]
    step_rows = [r for r in tx_rows if r.get("event") != "start"]
    assert tx_rows[0]["event"] == "start"
    assert len(step_rows) == 2
    assert step_rows[0]["tool_calls"][0]["name"] == "write_file"
    assert step_rows[1]["stop_reason"] == "completed"


def test_code_loop_detects_four_identical_tool_calls(tmp_path: Path) -> None:
    ws = tmp_path / "ws_loop_det"
    ws.mkdir()
    sb = CodingSandbox(ws)

    def handler(_request: httpx.Request) -> httpx.Response:
        chunks = [
            {
                "choices": [
                    {
                        "delta": {
                            "tool_calls": [
                                {
                                    "index": 0,
                                    "id": "call_rep",
                                    "function": {
                                        "name": "read_file",
                                        "arguments": json.dumps({"path": "missing.py"}),
                                    },
                                }
                            ]
                        },
                        "finish_reason": "tool_calls",
                    }
                ]
            }
        ]
        body = "".join(f"data: {json.dumps(c)}\n\n" for c in chunks) + "data: [DONE]\n\n"
        return httpx.Response(
            200, content=body.encode("utf-8"), headers={"content-type": "text/event-stream"}
        )

    client = OpenAICompatClient(
        base_url="http://localhost:8000/v1",
        model="m",
        transport=httpx.MockTransport(handler),
    )
    tx_path = tmp_path / "loop_tx.jsonl"
    res = run_code_loop(
        client=client,
        sandbox=sb,
        system_prompt="sys",
        user_prompt="loop",
        max_steps=20,
        transcript_path=tx_path,
    )
    assert res.stop_reason == "loop_detected"
    assert res.steps == 4
    tx_rows = [json.loads(line) for line in tx_path.read_text(encoding="utf-8").splitlines()]
    assert tx_rows[-1]["stop_reason"] == "loop_detected"


def test_code_loop_announces_budget_and_injects_wrap_up_notices(tmp_path: Path) -> None:
    ws = tmp_path / "ws_budget"
    ws.mkdir()
    sb = CodingSandbox(ws)

    seen_payloads: list[dict[str, Any]] = []
    turn = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal turn
        turn += 1
        seen_payloads.append(json.loads(request.content.decode("utf-8")))
        if turn < 10:
            chunks: list[dict[str, Any]] = [
                {
                    "choices": [
                        {
                            "delta": {
                                "tool_calls": [
                                    {
                                        "index": 0,
                                        "id": f"call_{turn}",
                                        "function": {
                                            "name": "write_file",
                                            "arguments": json.dumps(
                                                {"path": f"f{turn}.txt", "content": f"{turn}\n"}
                                            ),
                                        },
                                    }
                                ]
                            },
                            "finish_reason": "tool_calls",
                        }
                    ]
                }
            ]
        else:
            chunks = [{"choices": [{"delta": {"content": "Wrapped up cleanly."}, "finish_reason": "stop"}]}]
        body = "".join(f"data: {json.dumps(c)}\n\n" for c in chunks) + "data: [DONE]\n\n"
        return httpx.Response(
            200, content=body.encode("utf-8"), headers={"content-type": "text/event-stream"}
        )

    client = OpenAICompatClient(
        base_url="http://localhost:8000/v1",
        model="m",
        transport=httpx.MockTransport(handler),
    )
    tx_path = tmp_path / "budget_tx.jsonl"
    res = run_code_loop(
        client=client,
        sandbox=sb,
        system_prompt="base sys",
        user_prompt="do work",
        max_steps=10,
        transcript_path=tx_path,
    )
    assert res.stop_reason == "completed"
    assert res.steps == 10

    first_sys = seen_payloads[0]["messages"][0]["content"]
    assert "base sys" in first_sys
    assert "maximum of 10 assistant turns" in first_sys

    # After step 5 (5 remaining) and step 9 (1 remaining), wrap-up user notices are appended.
    step6_last = seen_payloads[5]["messages"][-1]
    assert step6_last["role"] == "user"
    assert "5 turns remaining" in step6_last["content"]

    step10_last = seen_payloads[9]["messages"][-1]
    assert step10_last["role"] == "user"
    assert "1 turn remaining" in step10_last["content"]
    assert "Do not call any more tools" in step10_last["content"]

    tx_rows = [json.loads(line) for line in tx_path.read_text(encoding="utf-8").splitlines()]
    assert tx_rows[0]["max_steps"] == 10
    assert "maximum of 10 assistant turns" in tx_rows[0]["system_prompt"]
    notices = [r["wrap_up_notice"] for r in tx_rows if "wrap_up_notice" in r]
    assert len(notices) == 2
    assert "5 turns remaining" in notices[0]
    assert "1 turn remaining" in notices[1]
