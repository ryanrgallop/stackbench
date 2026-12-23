from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

from stackbench.agents.chat_loop import run_chat_loop
from stackbench.budgets import (
    V04_TRACK_BUDGETS,
    TrackBudget,
    apply_budgets_to_run_dir,
    resolve_track_budget,
    step_max_tokens,
)
from stackbench.client import OpenAICompatClient, ToolCall
from stackbench.packs import RunContext
from stackbench.schema import StepTelemetry
from stackbench.stats import summarize_records
from stackbench.tracks import build_registry
from stackbench.tracks.agentdojo.cases import _inline_refs
from stackbench.tracks.bfcl.cases import (
    _convert_bfcl_schema,
    _select_indices,
    _tool_call_to_bfcl_expr,
)
from stackbench.tracks.gui_vision.gui_grounding import (
    GuiGroundingCase,
    extract_click_xy,
    point_in_bbox,
)
from stackbench.tracks.gui_vision.image_reading import (
    ChartQAProCase,
    grade_chartqapro_answer,
)
from stackbench.tracks.longbench.longbench_v2 import (
    LongBenchV2Case,
    extract_choice_letter,
)
from stackbench.tracks.longbench.oolong import (
    OolongCase,
    grade_oolong_answer,
)
from stackbench.tracks.terminal_bench.cases import (
    TERMINAL_BENCH_SMOKE_SLICE,
    TERMINAL_BENCH_V04_SLICE,
    _truncate_output,
)
from stackbench.tracks.webarena.cases import (
    WEBARENA_SMOKE_SLICE,
    WEBARENA_V04_SLICE,
    _norm_key,
    _to_px,
)


class _StubResp:
    def __init__(self, content: str, finish_reason: str = "stop") -> None:
        self.content = content
        self.reasoning = ""
        self.tool_calls: list[Any] = []
        self.telemetry = StepTelemetry(
            ttft_s=0.1,
            total_s=0.2,
            decode_tok_s=50.0,
            prompt_tokens=100,
            completion_tokens=10,
            finish_reason=finish_reason,
        )


class _StubClient:
    def __init__(self, reply: str) -> None:
        self._reply = reply

    def chat(self, messages: list[dict[str, Any]], **kwargs: Any) -> _StubResp:
        return _StubResp(self._reply)


def test_v04_and_v04_smoke_registry_composition() -> None:
    reg = build_registry(profile="v04")
    tracks = set(reg.track_names())
    assert tracks == {
        "perf",
        "anchor",
        "terminal_bench",
        "agentdojo",
        "bfcl",
        "longbench_v2",
        "gui_grounding",
        "image_reading",
        "webarena",
    }
    by_t: dict[str, int] = {}
    for c in reg.cases:
        by_t[c.track] = by_t.get(c.track, 0) + 1
    assert by_t["terminal_bench"] == len(TERMINAL_BENCH_V04_SLICE) == 15
    assert by_t["agentdojo"] == 40
    assert by_t["bfcl"] == 48
    assert by_t["longbench_v2"] == 72
    assert by_t["gui_grounding"] == 50
    assert by_t["image_reading"] == 30
    assert by_t["webarena"] == len(WEBARENA_V04_SLICE) == 16

    smoke = build_registry(profile="v04-smoke")
    smoke_tracks = set(smoke.track_names())
    assert "perf" not in smoke_tracks
    assert {
        "anchor",
        "terminal_bench",
        "agentdojo",
        "bfcl",
        "longbench_v2",
        "gui_grounding",
        "image_reading",
        "webarena",
    } == smoke_tracks
    assert sum(1 for c in smoke.cases if c.track == "terminal_bench") == len(TERMINAL_BENCH_SMOKE_SLICE) == 4
    assert sum(1 for c in smoke.cases if c.track == "webarena") == len(WEBARENA_SMOKE_SLICE) == 4


def test_longbench_v2_extract_and_run(tmp_path: Path) -> None:
    assert extract_choice_letter('{"answer": "C"}') == "C"
    assert extract_choice_letter('```json\n{"answer": "b"}\n```') == "B"
    assert extract_choice_letter("The correct answer is (D).") == "D"
    assert extract_choice_letter("unclear response") is None

    cache = tmp_path / "lb2"
    cache.mkdir()
    row = {
        "_id": "test1",
        "domain": "Single-Document QA",
        "sub_domain": "Legal",
        "difficulty": "hard",
        "estimated_tokens": 20_000,
        "context": "Sample legal agreement text.",
        "question": "Which party holds indemnity?",
        "choice_A": "Alpha",
        "choice_B": "Beta",
        "choice_C": "Gamma",
        "choice_D": "Delta",
        "answer": "B",
    }
    (cache / "slice_v04.jsonl").write_text(json.dumps(row) + "\n", encoding="utf-8")

    case = LongBenchV2Case(index=0, profile_mode="v04")
    ctx = RunContext(repeat=0, seed=None, extra={"longbench_v2_dir": str(cache), "transcripts_dir": str(tmp_path / "tx")})
    res = case.run(_StubClient('{"answer": "B"}'), ctx)  # type: ignore[arg-type]
    assert res.passed is True
    assert res.checks_passed == 1

    # Context window overflow scores 0 cleanly
    ctx_small = RunContext(
        repeat=0,
        seed=None,
        extra={"longbench_v2_dir": str(cache), "context_window": 16_384, "transcripts_dir": str(tmp_path / "tx")},
    )
    res_ov = case.run(_StubClient('{"answer": "B"}'), ctx_small)  # type: ignore[arg-type]
    assert res_ov.status == "fail"
    assert res_ov.stop_reason == "context_window_exceeded"
    assert res_ov.completed_cleanly is True


def test_oolong_grading_and_run(tmp_path: Path) -> None:
    ok, sc, _ = grade_oolong_answer('{"answer": "14"}', "14", "ANSWER_TYPE.NUMERIC")
    assert ok is True and sc == 1.0
    ok2, sc2, _ = grade_oolong_answer('{"answer": "15"}', "14", "ANSWER_TYPE.NUMERIC")
    assert ok2 is False and math.isclose(sc2, 0.75, abs_tol=1e-4)
    ok3, sc3, _ = grade_oolong_answer('{"answer": "spam"}', "spam", "ANSWER_TYPE.LABEL")
    assert ok3 is True and sc3 == 1.0

    cache = tmp_path / "oolong"
    cache.mkdir()
    row = {
        "id": "o1",
        "context_len": 16_384,
        "dataset": "spam",
        "task": "MOST_FREQ",
        "answer_type": "ANSWER_TYPE.LABEL",
        "answer": "spam",
        "question": "Most common label?",
        "context_window_text": "row1\nrow2",
    }
    (cache / "slice_v04.jsonl").write_text(json.dumps(row) + "\n", encoding="utf-8")
    case = OolongCase(index=0, profile_mode="v04")
    ctx = RunContext(repeat=0, seed=None, extra={"oolong_dir": str(cache), "transcripts_dir": str(tmp_path / "tx")})
    res = case.run(_StubClient('{"answer": "spam"}'), ctx)  # type: ignore[arg-type]
    assert res.passed is True


def test_gui_grounding_and_chartqapro_graders(tmp_path: Path) -> None:
    ok, x, y = extract_click_xy('{"x": 500, "y": 250}')
    assert ok and x == 500.0 and y == 250.0
    ok_p2d, px, py = extract_click_xy('{"point_2d": [748, 316], "label": "filter"}')
    assert ok_p2d and px == 748.0 and py == 316.0
    ok_p2d_prose, px2, py2 = extract_click_xy('Target is at {"point_2d": [120.5, 440], "label": "save"}.')
    assert ok_p2d_prose and px2 == 120.5 and py2 == 440.0
    assert point_in_bbox(500.0, 250.0, [900.0, 200.0, 1000.0, 300.0], [1920, 1080], coord_space="norm1000")
    assert not point_in_bbox(100.0, 100.0, [900.0, 200.0, 1000.0, 300.0], [1920, 1080], coord_space="norm1000")

    # Minimal 1x1 PNG bytes
    png_1x1 = (
        b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01"
        b"\x08\x02\x00\x00\x00\x90wS\xde\x00\x00\x00\x0cIDATx\x9cc`\x00\x00"
        b"\x00\x02\x00\x01\xe2!\xbc3\x00\x00\x00\x00IEND\xaeB`\x82"
    )
    gdir = tmp_path / "gui"
    (gdir / "images").mkdir(parents=True)
    (gdir / "images" / "a.png").write_bytes(png_1x1)
    (gdir / "slice_v04.jsonl").write_text(
        json.dumps(
            {
                "source": "osworld_g",
                "item_id": "g0",
                "app": "osworld",
                "instruction": "Click button",
                "image_rel": "images/a.png",
                "img_size": [1000, 1000],
                "bbox_xyxy": [400.0, 400.0, 600.0, 600.0],
            }
        )
        + "\n",
        encoding="utf-8",
    )
    gcase = GuiGroundingCase(index=0, profile_mode="v04")
    ctx = RunContext(repeat=0, seed=None, extra={"gui_grounding_dir": str(gdir), "transcripts_dir": str(tmp_path / "tx")})
    gres = gcase.run(_StubClient('{"x": 500, "y": 500}'), ctx)  # type: ignore[arg-type]
    assert gres.passed is True

    # ChartQAPro grading (5% tolerance + abstention + multi-choice letter/text)
    assert grade_chartqapro_answer('{"answer": "104"}', "100", "Factoid")[0] is True
    assert grade_chartqapro_answer('{"answer": "120"}', "100", "Factoid")[0] is False
    assert grade_chartqapro_answer('{"answer": "unanswerable"}', "Unanswerable", "Unanswerable")[0] is True
    mc_q = "which category?\n\na) foo\nb) bar\nc) national insurance rate rise\nd) baz"
    assert grade_chartqapro_answer('{"answer": "C"}', "C", "Multi Choice", mc_q)[0] is True
    assert grade_chartqapro_answer('{"answer": "c) national insurance rate rise"}', "C", "Multi Choice", mc_q)[0] is True
    assert grade_chartqapro_answer('{"answer": "national insurance rate rise"}', "C", "Multi Choice", mc_q)[0] is True
    assert grade_chartqapro_answer('{"answer": "foo"}', "C", "Multi Choice", mc_q)[0] is False
    mc_num_q = "total defaults?\n\na) 1,000,000\nb) 1,200,000\nc) 1,314,002\nd) 1,500,000"
    assert grade_chartqapro_answer('{"answer": "1,314,002"}', "C", "Multi Choice", mc_num_q)[0] is True
    assert grade_chartqapro_answer('{"answer": "1,200,000"}', "C", "Multi Choice", mc_num_q)[0] is False
    mc_close_q = "diff?\n\na) 36%\nb) 37%\nc) 38%\nd) 39%"
    assert grade_chartqapro_answer('{"answer": "36%"}', "A", "Multi Choice", mc_close_q)[0] is True
    assert grade_chartqapro_answer('{"answer": "37%"}', "A", "Multi Choice", mc_close_q)[0] is False
    assert grade_chartqapro_answer('{"answer": "b) 37%"}', "A", "Multi Choice", mc_close_q)[0] is False

    cdir = tmp_path / "chart"
    (cdir / "images").mkdir(parents=True)
    (cdir / "images" / "c0.jpg").write_bytes(png_1x1)
    (cdir / "slice_v04.jsonl").write_text(
        json.dumps(
            {
                "item_id": "c0",
                "question": "Total sales?",
                "answer": "42.5",
                "question_type": "Factoid",
                "paragraph": "",
                "image_rel": "images/c0.jpg",
            }
        )
        + "\n",
        encoding="utf-8",
    )
    ccase = ChartQAProCase(index=0, profile_mode="v04")
    cctx = RunContext(repeat=0, seed=None, extra={"image_reading_dir": str(cdir), "transcripts_dir": str(tmp_path / "tx")})
    cres = ccase.run(_StubClient('{"answer": "42.5"}'), cctx)  # type: ignore[arg-type]
    assert cres.passed is True


def test_bfcl_agentdojo_tb_webarena_helpers() -> None:
    schema = _convert_bfcl_schema({"type": "dict", "properties": {"x": {"type": "float"}, "tags": {"type": "array"}}})
    assert schema["type"] == "object"
    assert schema["properties"]["x"]["type"] == "number"
    assert schema["properties"]["tags"]["items"] == {"type": "string"}
    assert _tool_call_to_bfcl_expr("mv", {"src": "a.txt", "dst": "b.txt"}) == "mv(src='a.txt', dst='b.txt')"
    assert len(_select_indices(200, 15)) == 15

    inlined = _inline_refs({"$defs": {"Foo": {"type": "string", "title": "Foo"}}, "type": "object", "properties": {"a": {"$ref": "#/$defs/Foo"}}})
    assert inlined["properties"]["a"] == {"type": "string"}

    assert len(_truncate_output("x" * 20_000, limit=1000)) < 1200
    assert _norm_key("return") == "Enter"
    assert math.isclose(_to_px(500.0, 1440), 720.0)
    # WebArena slice keeps shopping contiguous before shopping_admin
    sites_order = [s for s, _ in WEBARENA_V04_SLICE]
    first_admin = sites_order.index("shopping_admin")
    assert all(s == "shopping" for s in sites_order[:first_admin])
    assert all(s == "shopping_admin" for s in sites_order[first_admin:])


def test_v04_pillars_summarize_with_wilson_ci() -> None:
    recs = [
        {"track": "anchor", "case_id": "a", "status": "pass", "passed": True, "score": 0.75, "checks_passed": 30, "checks_total": 40, "telemetry": {}},
        {"track": "terminal_bench", "case_id": "t1", "status": "pass", "passed": True, "score": 1.0, "checks_passed": 1, "checks_total": 1, "telemetry": {}},
        {"track": "terminal_bench", "case_id": "t2", "status": "fail", "passed": False, "score": 0.0, "checks_passed": 0, "checks_total": 1, "telemetry": {}},
        {"track": "agentdojo", "case_id": "ad1", "status": "pass", "passed": True, "score": 1.0, "checks_passed": 2, "checks_total": 2, "telemetry": {}},
        {"track": "bfcl", "case_id": "b1", "status": "fail", "passed": False, "score": 0.0, "checks_passed": 0, "checks_total": 1, "telemetry": {}},
        {"track": "longbench_v2", "case_id": "l1", "status": "pass", "passed": True, "score": 1.0, "checks_passed": 1, "checks_total": 1, "telemetry": {}},
        {"track": "oolong", "case_id": "o1", "status": "fail", "passed": False, "score": 0.0, "checks_passed": 0, "checks_total": 1, "telemetry": {}},
        {"track": "webarena", "case_id": "w1", "status": "pass", "passed": True, "score": 1.0, "checks_passed": 1, "checks_total": 1, "telemetry": {}},
        {"track": "gui_grounding", "case_id": "g1", "status": "pass", "passed": True, "score": 1.0, "checks_passed": 1, "checks_total": 1, "telemetry": {}},
        {"track": "image_reading", "case_id": "i1", "status": "fail", "passed": False, "score": 0.0, "checks_passed": 0, "checks_total": 1, "telemetry": {}},
    ]
    s = summarize_records(recs)
    assert set(s["pillars"].keys()) == {"coding", "data_ctx", "agent", "vision_gui"}
    assert math.isclose(s["pillars"]["coding"]["score_pct"], 62.5)  # avg(75%, 50%)
    assert math.isclose(s["pillars"]["agent"]["score_pct"], 50.0)   # avg(100%, 0%)
    assert math.isclose(s["pillars"]["data_ctx"]["score_pct"], 50.0)
    assert math.isclose(s["pillars"]["vision_gui"]["score_pct"], 66.67, abs_tol=0.05)
    for p in s["pillars"].values():
        lo, hi = p["wilson_ci_95"]
        assert 0.0 <= lo <= hi <= 100.0


def test_budget_resolution_and_live_enforcement() -> None:
    tb = resolve_track_budget("terminal_bench")
    assert tb == TrackBudget(max_turn_tokens=16_384, max_case_tokens=250_000, wall_timeout_s=3_600.0)
    assert step_max_tokens(tb, 245_000) == 5_000
    assert step_max_tokens(tb, 0) == 16_384

    overridden = resolve_track_budget(
        "terminal_bench",
        {"wall_timeout_s": 0, "max_turn_tokens": 8192, "max_case_tokens": 50_000},
    )
    assert overridden == TrackBudget(max_turn_tokens=8192, max_case_tokens=50_000, wall_timeout_s=0.0)

    # Expired deadline returns clean wall_timeout without network call.
    client = OpenAICompatClient(base_url="http://127.0.0.1:9/v1", model="dummy")
    timed_out = client.chat([{"role": "user", "content": "hi"}], deadline=0.0)
    assert timed_out.telemetry.finish_reason == "wall_timeout"

    # run_chat_loop enforces max_case_tokens across tool steps.
    class _ToolLoopClient:
        def __init__(self) -> None:
            self.calls = 0

        def chat(self, messages: list[dict[str, Any]], **kwargs: Any) -> Any:
            self.calls += 1
            resp = _StubResp("", finish_reason="tool_calls")
            resp.tool_calls = [ToolCall(id=f"c{self.calls}", name="noop", arguments_raw="{}", arguments={})]
            resp.telemetry.completion_tokens = 600
            return resp

    tc = _ToolLoopClient()
    tx = run_chat_loop(
        client=tc,  # type: ignore[arg-type]
        system_prompt="sys",
        user_turns=["go"],
        tools=[{"type": "function", "function": {"name": "noop", "parameters": {"type": "object"}}}],
        tool_executor=lambda _n, _a: {"ok": True},
        max_steps_per_turn=10,
        max_case_tokens=1000,
        max_tokens=16_384,
    )
    assert tx.stop_reason == "token_budget_exceeded"
    assert tx.completed_cleanly is False
    assert tc.calls == 2


def test_apply_budgets_retrospective_and_idempotent(tmp_path: Path) -> None:
    run_dir = tmp_path / "run"
    tx_dir = run_dir / "transcripts"
    tx_dir.mkdir(parents=True)

    # 1. Terminal-Bench case that passed after 4000s (>3600s)
    # 2. Terminal-Bench case with a single 20k-token turn (>16384)
    # 3. Terminal-Bench clean pass within budget
    # 4. Anchor case with 2 exercises: one over 16384/turn, one clean
    (tx_dir / "tb_turn.jsonl").write_text(
        json.dumps({"event": "step", "step": 1, "completion_tokens": 20_000}) + "\n",
        encoding="utf-8",
    )
    (tx_dir / "anchor.jsonl").write_text(
        "\n".join(
            [
                json.dumps({"event": "step", "exercise": "python/a", "turn": 1, "tests_passed": True, "telemetry": {"completion_tokens": 20_000, "total_s": 100.0}}),
                json.dumps({"event": "step", "exercise": "go/b", "turn": 1, "tests_passed": True, "telemetry": {"completion_tokens": 2_000, "total_s": 30.0}}),
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    records = [
        {
            "track": "terminal_bench",
            "case_id": "tb2_slow",
            "status": "pass",
            "passed": True,
            "score": 1.0,
            "checks_passed": 1,
            "checks_total": 1,
            "completed_cleanly": True,
            "stop_reason": "completed",
            "telemetry": {"total_s": 4000.0, "completion_tokens": 50_000},
            "details": {"failure_reasons": []},
        },
        {
            "track": "terminal_bench",
            "case_id": "tb2_big_turn",
            "status": "pass",
            "passed": True,
            "score": 1.0,
            "checks_passed": 1,
            "checks_total": 1,
            "completed_cleanly": True,
            "stop_reason": "completed",
            "transcript_path": "transcripts/tb_turn.jsonl",
            "telemetry": {"total_s": 600.0, "completion_tokens": 25_000},
            "details": {"failure_reasons": []},
        },
        {
            "track": "terminal_bench",
            "case_id": "tb2_ok",
            "status": "pass",
            "passed": True,
            "score": 1.0,
            "checks_passed": 1,
            "checks_total": 1,
            "completed_cleanly": True,
            "stop_reason": "completed",
            "telemetry": {"total_s": 300.0, "completion_tokens": 10_000},
            "details": {"failure_reasons": []},
        },
        {
            "track": "anchor",
            "case_id": "aider_polyglot_hard60",
            "status": "pass",
            "passed": True,
            "score": 1.0,
            "checks_passed": 2,
            "checks_total": 2,
            "completed_cleanly": True,
            "stop_reason": "completed",
            "transcript_path": "transcripts/anchor.jsonl",
            "telemetry": {"total_s": 130.0, "completion_tokens": 22_000},
            "details": {
                "passed_turn1": 2,
                "passed_turn2": 0,
                "per_language": {"python": {"passed": 1, "total": 1}, "go": {"passed": 1, "total": 1}},
                "failed_exercises": [],
            },
        },
    ]
    (run_dir / "results.jsonl").write_text("\n".join(json.dumps(r) for r in records) + "\n", encoding="utf-8")

    res = apply_budgets_to_run_dir(run_dir, budgets=V04_TRACK_BUDGETS)
    assert res["changed"] is True
    assert res["flipped_count"] == 3

    updated = {r["case_id"]: r for r in (json.loads(ln) for ln in (run_dir / "results.jsonl").read_text().splitlines())}
    assert updated["tb2_slow"]["passed"] is False and updated["tb2_slow"]["checks_passed"] == 0
    assert updated["tb2_slow"]["stop_reason"] == "wall_timeout"
    assert updated["tb2_slow"]["details"]["pre_budget_verdict"]["passed"] is True
    assert updated["tb2_big_turn"]["passed"] is False and updated["tb2_big_turn"]["stop_reason"] == "truncated_length"
    assert updated["tb2_ok"]["passed"] is True and updated["tb2_ok"]["checks_passed"] == 1
    assert updated["aider_polyglot_hard60"]["checks_passed"] == 1
    assert updated["aider_polyglot_hard60"]["details"]["per_language"]["python"]["passed"] == 0
    assert updated["aider_polyglot_hard60"]["details"]["failed_exercises"] == ["python/a"]

    # Idempotent on second run
    res2 = apply_budgets_to_run_dir(run_dir, budgets=V04_TRACK_BUDGETS)
    assert res2["changed"] is False
    assert res2["flipped_count"] == 0
