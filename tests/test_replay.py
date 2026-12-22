from __future__ import annotations

import json
from pathlib import Path

from fastapi.testclient import TestClient

from stackbench.cli import main as cli_main
from stackbench.replay import create_replay_app, export_static_replay_html
from stackbench.schema import find_leak_violations

_TINY_PNG = (
    b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01"
    b"\x08\x02\x00\x00\x00\x90wS\xde\x00\x00\x00\x0cIDATx\x9cc\xf8\x0f\x00"
    b"\x00\x01\x01\x00\x05\x18\xd8N\x00\x00\x00\x00IEND\xaeB`\x82"
)


def _seed_run_dir(root: Path, run_id: str, weights: str, *, passed: bool, reasoning: str) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    (root / "meta.json").write_text(
        json.dumps(
            {
                "run_id": run_id,
                "model": "test-model",
                "weights": weights,
                "hardware_profile": "Test Rig",
                "engine": "vllm",
                "suite_version": "0.3.0",
            }
        ),
        encoding="utf-8",
    )
    frames_dir = root / "frames" / "web_workflow__paragon_mls_export_r0"
    frames_dir.mkdir(parents=True, exist_ok=True)
    (frames_dir / "step_000.png").write_bytes(_TINY_PNG)
    (frames_dir / "step_001.png").write_bytes(_TINY_PNG)

    t_dir = root / "transcripts"
    t_dir.mkdir(parents=True, exist_ok=True)
    (t_dir / "web_workflow__paragon_mls_export_r0.jsonl").write_text(
        "\n".join(
            [
                json.dumps(
                    {
                        "event": "start",
                        "track": "web_workflow",
                        "case_id": "paragon_mls_export",
                        "repeat": 0,
                        "objective_prompt": "Export Paragon CSV",
                        "image_paths": ["frames/web_workflow__paragon_mls_export_r0/step_000.png"],
                    }
                ),
                json.dumps(
                    {
                        "event": "step",
                        "track": "web_workflow",
                        "case_id": "paragon_mls_export",
                        "repeat": 0,
                        "step": 1,
                        "elapsed_s": 2.4,
                        "step_s": 2.4,
                        "decode_tok_s": 88.5,
                        "reasoning_tokens": 42,
                        "visible_tokens": 18,
                        "reasoning": reasoning,
                        "assistant_text": "",
                        "action_summary": "click(166, 29)",
                        "click_x": 166.0,
                        "click_y": 29.0,
                        "hit_interactive": True,
                        "misclick": False,
                        "misclicks_total": 0,
                        "clicked_element": {"tag": "button", "text": "Search"},
                        "image_paths": ["frames/web_workflow__paragon_mls_export_r0/step_001.png"],
                        "tool_calls": [{"name": "click", "arguments": {"x": 166, "y": 29}, "output": {"ok": True}}],
                    }
                ),
                json.dumps(
                    {
                        "event": "grade",
                        "track": "web_workflow",
                        "case_id": "paragon_mls_export",
                        "repeat": 0,
                        "passed": passed,
                        "failure_reasons": [] if passed else ["wrong_sort_order"],
                    }
                ),
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    records = [
        {
            "track": "web_workflow",
            "case_id": "paragon_mls_export",
            "repeat": 0,
            "status": "pass" if passed else "fail",
            "passed": passed,
            "score": 1.0 if passed else 0.75,
            "checks_passed": 8 if passed else 6,
            "checks_total": 8,
            "steps": 1,
            "transcript_path": "transcripts/web_workflow__paragon_mls_export_r0.jsonl",
            "telemetry": {"total_s": 2.4, "decode_tok_s": 88.5},
            "details": {
                "checks": {"csv_downloaded": True, "sorted_by_dom_asc": passed},
                "failure_reasons": [] if passed else ["wrong_sort_order"],
                "objective": "Export Paragon CSV",
            },
        },
        {
            "track": "perf",
            "case_id": "prefill_8k",
            "repeat": 0,
            "status": "pass",
            "passed": True,
            "score": 1.0,
            "checks_passed": 1,
            "checks_total": 1,
            "steps": 1,
            "details": {
                "kind": "prefill",
                "target_tokens": 8192,
                "cold_ttft_s": 1.2,
                "depth_decode_tok_s": 74.0,
                "cache_speedup": 2.4,
            },
        },
    ]
    (root / "results.jsonl").write_text(
        "\n".join(json.dumps(r) for r in records) + "\n",
        encoding="utf-8",
    )
    return root


def test_replay_server_and_asset_confinement(tmp_path: Path) -> None:
    run_a = _seed_run_dir(tmp_path / "run_a", "run_a", "Model-Alpha", passed=True, reasoning="Concise click on Search.")
    run_b = _seed_run_dir(tmp_path / "run_b", "run_b", "Model-Beta", passed=False, reasoning="Long winding reasoning trace.")

    app = create_replay_app(run_a, run_b)
    client = TestClient(app)

    r_home = client.get("/")
    assert r_home.status_code == 200
    assert "StackBench Replay" in r_home.text

    r_idx = client.get("/api/index")
    assert r_idx.status_code == 200
    idx = r_idx.json()
    assert idx["run_a"]["label"] == "Model-Alpha"
    assert idx["run_b"]["label"] == "Model-Beta"
    tracks = [c["track"] for c in idx["cases"]]
    assert "web_workflow" in tracks
    assert "perf" in tracks

    r_case = client.get("/api/case", params={"track": "web_workflow", "case_id": "paragon_mls_export", "repeat": 0})
    assert r_case.status_code == 200
    payload = r_case.json()
    assert payload["a"]["label"] == "Model-Alpha"
    assert payload["b"]["label"] == "Model-Beta"
    assert len(payload["a"]["steps"]) == 2  # step 0 landing + step 1 action
    assert payload["a"]["steps"][1]["reasoning"] == "Concise click on Search."
    assert payload["a"]["steps"][1]["swim_kind"] == "edit"

    r_img = client.get("/api/asset/a/frames/web_workflow__paragon_mls_export_r0/step_001.png")
    assert r_img.status_code == 200
    assert r_img.content.startswith(b"\x89PNG")

    # Path traversal must be rejected
    r_esc = client.get("/api/asset/a/../../etc/passwd")
    assert r_esc.status_code == 404


def test_replay_static_html_export_and_cli(tmp_path: Path, capsys) -> None:
    run_a = _seed_run_dir(tmp_path / "run_a", "run_a", "Model-Alpha", passed=True, reasoning="Checking Paragon filters.")
    out_html = tmp_path / "exported_replay.html"

    rc = cli_main(["replay", str(run_a), "--export-html", str(out_html)])
    assert rc == 0
    cli_out = json.loads(capsys.readouterr().out)
    assert Path(cli_out["html"]) == out_html
    assert out_html.is_file()

    html = out_html.read_text(encoding="utf-8")
    assert find_leak_violations(html) == []
    assert "Model-Alpha" in html
    assert "data:image/png;base64," in html

    # Also test direct helper with case filter
    out2 = export_static_replay_html(run_a, tmp_path / "filtered.html", case_ids=["paragon_mls_export"])
    assert out2.is_file()


def test_replay_v04_webarena_gui_chart_and_terminal_bench(tmp_path: Path) -> None:
    run_a = tmp_path / "v04_a"
    run_a.mkdir()
    (run_a / "meta.json").write_text(
        json.dumps({"run_id": "v04_a", "model": "m1", "weights": "Model-A", "suite_version": "0.4.0"}),
        encoding="utf-8",
    )
    (run_a / "transcripts").mkdir()
    for sub in ("wa_shopping_21_r0", "gui_00_r0", "chart_00_r0"):
        (run_a / "frames" / sub).mkdir(parents=True)
    (run_a / "frames" / "wa_shopping_21_r0" / "step_00.png").write_bytes(_TINY_PNG)
    (run_a / "frames" / "wa_shopping_21_r0" / "step_01.png").write_bytes(_TINY_PNG)
    (run_a / "frames" / "gui_00_r0" / "screen_00.png").write_bytes(_TINY_PNG)
    (run_a / "frames" / "chart_00_r0" / "chart_00.png").write_bytes(_TINY_PNG)

    (run_a / "transcripts" / "webarena__wa_shopping_21_r0.jsonl").write_text(
        "\n".join(
            [
                json.dumps(
                    {
                        "event": "start",
                        "objective_prompt": "Find reviewer names",
                        "image_paths": ["frames/wa_shopping_21_r0/step_00.png"],
                    }
                ),
                json.dumps(
                    {
                        "event": "step",
                        "step": 1,
                        "elapsed_s": 1.8,
                        "step_s": 1.8,
                        "decode_tok_s": 62.0,
                        "reasoning_tokens": 55,
                        "visible_tokens": 12,
                        "reasoning": "Click Reviews tab",
                        "action_summary": "click (420, 610)",
                        "click_x": 420.0,
                        "click_y": 610.0,
                        "image_paths": ["frames/wa_shopping_21_r0/step_01.png"],
                        "tool_calls": [{"name": "click", "arguments": {"x": 420, "y": 610}, "output": {"ok": True}}],
                    }
                ),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    (run_a / "transcripts" / "gui_grounding__gui_00_r0.jsonl").write_text(
        "\n".join(
            [
                json.dumps({"event": "start", "objective_prompt": "Click Save icon", "image_paths": ["frames/gui_00_r0/screen_00.png"]}),
                json.dumps(
                    {
                        "event": "step",
                        "step": 1,
                        "reasoning": "Save icon is top-left",
                        "assistant_text": '{"x": 500, "y": 500}',
                        "click_x": 500.0,
                        "click_y": 500.0,
                        "action_summary": "click (500, 500) HIT",
                        "image_paths": ["frames/gui_00_r0/screen_00.png"],
                    }
                ),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    (run_a / "transcripts" / "image_reading__chart_00_r0.jsonl").write_text(
        "\n".join(
            [
                json.dumps({"event": "start", "objective_prompt": "Read 2024 sales", "image_paths": ["frames/chart_00_r0/chart_00.png"]}),
                json.dumps(
                    {
                        "event": "step",
                        "step": 1,
                        "reasoning": "Bar shows 42",
                        "assistant_text": '{"answer": "42"}',
                        "action_summary": "answer='42' (expected '42')",
                        "image_paths": ["frames/chart_00_r0/chart_00.png"],
                    }
                ),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    (run_a / "transcripts" / "terminal_bench__tb2_git-multibranch_r0.jsonl").write_text(
        "\n".join(
            [
                json.dumps({"event": "start", "objective_prompt": "Configure nginx multibranch"}),
                json.dumps(
                    {
                        "event": "step",
                        "step": 1,
                        "elapsed_s": 3.1,
                        "step_s": 3.1,
                        "reasoning": "Check git status first",
                        "reasoning_tokens": 30,
                        "visible_tokens": 10,
                        "tool_calls": [
                            {
                                "name": "run_bash",
                                "arguments": {"command": "git status"},
                                "output": {"returncode": 0, "stdout": "On branch main\n", "stderr": ""},
                            }
                        ],
                    }
                ),
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    records = [
        {
            "track": "webarena",
            "case_id": "wa_shopping_21",
            "repeat": 0,
            "status": "pass",
            "passed": True,
            "checks_passed": 1,
            "checks_total": 1,
            "steps": 1,
            "transcript_path": "transcripts/webarena__wa_shopping_21_r0.jsonl",
            "telemetry": {"total_s": 1.8},
            "details": {"objective": "Find reviewer names"},
        },
        {
            "track": "gui_grounding",
            "case_id": "gui_00",
            "repeat": 0,
            "status": "pass",
            "passed": True,
            "checks_passed": 1,
            "checks_total": 1,
            "steps": 1,
            "transcript_path": "transcripts/gui_grounding__gui_00_r0.jsonl",
            "telemetry": {"total_s": 0.9},
            "details": {
                "objective": "Click Save icon",
                "image_path": "frames/gui_00_r0/screen_00.png",
                "bbox_xyxy": [400.0, 400.0, 600.0, 600.0],
                "img_size": [1000, 1000],
                "trajectory": [{"x": 500.0, "y": 500.0, "hit": True}],
            },
        },
        {
            "track": "image_reading",
            "case_id": "chart_00",
            "repeat": 0,
            "status": "pass",
            "passed": True,
            "checks_passed": 1,
            "checks_total": 1,
            "steps": 1,
            "transcript_path": "transcripts/image_reading__chart_00_r0.jsonl",
            "telemetry": {"total_s": 0.6},
            "details": {"objective": "Read 2024 sales", "image_path": "frames/chart_00_r0/chart_00.png"},
        },
        {
            "track": "terminal_bench",
            "case_id": "tb2_git-multibranch",
            "repeat": 0,
            "status": "pass",
            "passed": True,
            "checks_passed": 1,
            "checks_total": 1,
            "steps": 1,
            "transcript_path": "transcripts/terminal_bench__tb2_git-multibranch_r0.jsonl",
            "telemetry": {"total_s": 3.1},
            "details": {"objective": "Configure nginx multibranch"},
        },
    ]
    (run_a / "results.jsonl").write_text("\n".join(json.dumps(r) for r in records) + "\n", encoding="utf-8")

    client = TestClient(create_replay_app(run_a))
    idx = client.get("/api/index").json()
    assert [c["track"] for c in idx["cases"]] == ["webarena", "gui_grounding", "image_reading", "terminal_bench"]

    wa = client.get("/api/case", params={"track": "webarena", "case_id": "wa_shopping_21", "repeat": 0}).json()
    assert len(wa["a"]["steps"]) == 2  # landing frame + step 1
    assert wa["a"]["steps"][1]["click_x"] == 420.0
    assert wa["a"]["steps"][1]["image_url"] == "/api/asset/a/frames/wa_shopping_21_r0/step_01.png"

    gui = client.get("/api/case", params={"track": "gui_grounding", "case_id": "gui_00", "repeat": 0}).json()
    assert gui["vision_meta"]["screens"][0]["boxes"] == [[400.0, 400.0, 600.0, 600.0]]
    assert gui["a"]["trajectory"] == [{"x": 500.0, "y": 500.0, "hit": True}]

    tb = client.get("/api/case", params={"track": "terminal_bench", "case_id": "tb2_git-multibranch", "repeat": 0}).json()
    assert tb["a"]["steps"][0]["tool_calls"][0]["summary"] == "$ git status"
    assert "[exit 0]" in tb["a"]["steps"][0]["tool_calls"][0]["detail"]

    html_out = export_static_replay_html(run_a, tmp_path / "v04_replay.html")
    html_txt = html_out.read_text(encoding="utf-8")
    assert "data:image/png;base64," in html_txt
    assert find_leak_violations(html_txt) == []
