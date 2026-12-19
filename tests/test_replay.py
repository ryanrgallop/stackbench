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
