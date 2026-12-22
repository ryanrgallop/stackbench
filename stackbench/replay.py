from __future__ import annotations

import base64
import json
import mimetypes
import webbrowser
from pathlib import Path
from typing import Any

import uvicorn
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse, HTMLResponse

from stackbench.publish import _extract_perf_series
from stackbench.replay_ui import render_replay_html
from stackbench.report_ui import _step_kind
from stackbench.schema import find_leak_violations, sanitize_obj
from stackbench.stats import load_run_dir

_REPO_ROOT = Path(__file__).resolve().parent.parent
_FIXTURES_VISION_DIR = _REPO_ROOT / "fixtures" / "vision"

_TRACK_PRIORITY: dict[str, int] = {
    "webarena": 0,
    "web_workflow": 1,
    "gui_grounding": 2,
    "image_reading": 3,
    "terminal_bench": 4,
    "reso_pipeline": 5,
    "git_workflow": 6,
    "anchor": 7,
    "bfcl": 8,
    "agentdojo": 9,
    "vision": 10,
    "agent": 11,
    "longbench_v2": 12,
    "oolong": 13,
    "structured": 14,
    "legal": 15,
    "ruler": 16,
    "longctx": 17,
    "perf": 18,
}


def _model_label(meta: dict[str, Any]) -> str:
    weights = str(meta.get("weights") or "").strip()
    if weights and weights != "unspecified" and "[REDACTED" not in weights:
        return weights
    return str(meta.get("model") or "unknown")


def _hardware_label(meta: dict[str, Any]) -> str:
    hw = str(meta.get("hardware_profile") or "unspecified")
    eng = str(meta.get("engine") or "unspecified")
    return f"{hw} · {eng}"


def _trim(val: Any, limit: int = 1200) -> str:
    s = str(val or "")
    if len(s) <= limit:
        return s
    return s[:limit] + f"\n... [+{len(s) - limit} chars]"


def _classify_phase(step: dict[str, Any]) -> str:
    if step.get("action_summary"):
        return str(step["action_summary"])
    tcs = step.get("tool_calls") or []
    if not tcs:
        return "Final Summary"
    names = [str(tc.get("name", "")) for tc in tcs]
    cmds = [
        str((tc.get("arguments") or {}).get("cmd") or (tc.get("arguments") or {}).get("command") or "")
        for tc in tcs
        if isinstance(tc.get("arguments"), dict) and tc.get("name") in ("run_command", "run_bash")
    ]
    joined = " ".join(cmds).lower()
    if any(n in ("edit_file", "write_file") for n in names):
        for tc in tcs:
            if (
                tc.get("name") == "edit_file"
                and isinstance(tc.get("output"), dict)
                and not tc["output"].get("ok", True)
            ):
                return "Edit Retry"
        return "Editing Code"
    if "pytest" in joined or "python" in joined:
        return "Running Tests"
    if any(k in joined for k in ("find ", "ls ", "tree", "git status", "git log")):
        return "Mapping Workspace"
    if any(n in ("read_file", "search_files") for n in names):
        return "Reading Code"
    return names[0] if names else "Step"


def _compact_tool_call(tc: dict[str, Any]) -> dict[str, Any]:
    name = str(tc.get("name", ""))
    args = tc.get("arguments")
    out = tc.get("output") if "output" in tc else tc.get("result")
    ok = True
    if isinstance(out, dict) and "ok" in out:
        ok = bool(out.get("ok"))
    elif isinstance(out, dict) and "exit_code" in out:
        ok = out.get("exit_code") == 0
    elif isinstance(out, dict) and "returncode" in out:
        ok = out.get("returncode") == 0

    summary = name
    detail = ""
    diff = None
    if name == "read_file" and isinstance(args, dict):
        summary = f"read_file {args.get('path', '')}"
        if isinstance(out, dict):
            detail = _trim(out.get("content") or out.get("error") or "", 900)
    elif name == "edit_file" and isinstance(args, dict):
        summary = f"edit_file {args.get('path', '')}"
        diff = {
            "target": _trim(args.get("target", ""), 600),
            "replacement": _trim(args.get("replacement", ""), 600),
        }
        if isinstance(out, dict) and not ok:
            detail = f"ERROR: {out.get('error', 'edit_apply_error')}"
    elif name == "write_file" and isinstance(args, dict):
        content = str(args.get("content", ""))
        summary = f"write_file {args.get('path', '')} ({len(content.splitlines())} lines)"
        detail = _trim(content, 900)
    elif name in ("run_command", "run_bash") and isinstance(args, dict):
        cmd_txt = args.get("cmd") if name == "run_command" else args.get("command")
        summary = f"$ {_trim(cmd_txt or '', 120)}"
        if isinstance(out, dict):
            rc = out.get("exit_code") if "exit_code" in out else out.get("returncode")
            stdout = str(out.get("stdout") or "")
            stderr = str(out.get("stderr") or "")
            combined = (stdout + ("\n" + stderr if stderr else "")).strip()
            prefix = f"[exit {rc}]\n" if rc is not None else ""
            detail = f"{prefix}{_trim(combined, 900)}"
    else:
        detail = _trim(json.dumps({"args": args, "out": out}, indent=2, default=str), 900)

    return {"name": name, "ok": ok, "summary": summary, "detail": detail, "diff": diff}


def _resolve_transcript_file(run_dir: Path, rec: dict[str, Any]) -> Path | None:
    rel = rec.get("transcript_path")
    if isinstance(rel, str) and rel.strip():
        cand = run_dir / rel
        if cand.is_file():
            return cand
    track = str(rec.get("track", ""))
    case_id = str(rec.get("case_id", ""))
    repeat = int(rec.get("repeat", 0))
    for name in (f"{track}__{case_id}_r{repeat}.jsonl", f"{case_id}_r{repeat}.jsonl"):
        cand = run_dir / "transcripts" / name
        if cand.is_file():
            return cand
    return None


def _asset_url_or_data_uri(
    rel_path: str,
    *,
    run_dir: Path,
    slot: str,
    embed_assets: bool,
) -> str | None:
    if not rel_path:
        return None
    clean = rel_path.lstrip("/")
    if embed_assets:
        disk_path = _resolve_asset_disk_path(run_dir, clean)
        if disk_path is None or not disk_path.is_file():
            return None
        mime, _ = mimetypes.guess_type(str(disk_path))
        b64 = base64.b64encode(disk_path.read_bytes()).decode("ascii")
        return f"data:{mime or 'image/png'};base64,{b64}"
    return f"/api/asset/{slot}/{clean}"


def _resolve_asset_disk_path(run_dir: Path, rel_path: str) -> Path | None:
    clean = Path(rel_path)
    if clean.is_absolute() or ".." in clean.parts:
        return None
    if rel_path.startswith("fixtures/vision/"):
        sub = rel_path[len("fixtures/vision/") :]
        cand = (_FIXTURES_VISION_DIR / sub).resolve()
        if cand.is_relative_to(_FIXTURES_VISION_DIR.resolve()) and cand.is_file():
            return cand
        return None
    cand = (run_dir / clean).resolve()
    if cand.is_relative_to(run_dir.resolve()) and cand.is_file():
        return cand
    return None


def _load_vision_meta(
    case_id: str,
    *,
    run_dir: Path,
    slot: str,
    embed_assets: bool,
) -> dict[str, Any] | None:
    web_dir = _FIXTURES_VISION_DIR / "web"
    if case_id == "cua_multistep_browser_flow":
        p = web_dir / "flow_boxes.json"
        if not p.is_file():
            return None
        meta = json.loads(p.read_text(encoding="utf-8"))
        vp = meta.get("viewport") or [1440, 900]
        box_sets = [
            meta.get("screen1_valid_boxes") or [],
            [meta["screen2_target_box"]] if meta.get("screen2_target_box") else [],
            [meta["screen3_target_box"]] if meta.get("screen3_target_box") else [],
            [],
        ]
        screens = []
        for idx, fname in enumerate(meta.get("screens") or []):
            screens.append(
                {
                    "url": _asset_url_or_data_uri(
                        f"fixtures/vision/web/{fname}",
                        run_dir=run_dir,
                        slot=slot,
                        embed_assets=embed_assets,
                    ),
                    "viewport": vp,
                    "boxes": box_sets[idx] if idx < len(box_sets) else [],
                }
            )
        return {"screens": screens}
    if case_id in ("cua_modal_dismiss_and_filter", "cua_dense_table_row_action"):
        fname = "modal_dismiss.json" if case_id == "cua_modal_dismiss_and_filter" else "dense_table_row_action.json"
        p = web_dir / fname
        if not p.is_file():
            return None
        meta = json.loads(p.read_text(encoding="utf-8"))
        vp = meta.get("viewport") or [1440, 900]
        boxes = meta.get("valid_boxes") or ([meta["target_box"]] if meta.get("target_box") else [])
        img = meta.get("image")
        return {
            "screens": [
                {
                    "url": _asset_url_or_data_uri(
                        f"fixtures/vision/web/{img}",
                        run_dir=run_dir,
                        slot=slot,
                        embed_assets=embed_assets,
                    )
                    if img
                    else None,
                    "viewport": vp,
                    "boxes": boxes,
                }
            ]
        }
    return None


def _build_run_case_payload(
    *,
    run_dir: Path,
    meta: dict[str, Any],
    rec: dict[str, Any],
    slot: str,
    embed_assets: bool,
) -> tuple[dict[str, Any], str]:
    track = str(rec.get("track", ""))
    details = rec.get("details") or {}
    t_path = _resolve_transcript_file(run_dir, rec)
    raw_lines: list[dict[str, Any]] = []
    if t_path is not None:
        for line in t_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line:
                raw_lines.append(json.loads(line))

    objective = str(details.get("objective") or "")
    initial_image_url = None
    steps: list[dict[str, Any]] = []
    markers: list[dict[str, Any]] = []
    cum_r = 0
    cum_v = 0
    first_edit_idx: int | None = None
    first_test_idx: int | None = None
    max_reason_idx: int | None = None
    max_reason_val = -1

    for row in raw_lines:
        ev = row.get("event")
        if ev == "start":
            if not objective:
                objective = str(row.get("objective_prompt") or row.get("user_prompt") or "")
            imgs = row.get("image_paths") or []
            if imgs:
                initial_image_url = _asset_url_or_data_uri(
                    str(imgs[0]), run_dir=run_dir, slot=slot, embed_assets=embed_assets
                )
            if track in ("web_workflow", "webarena"):
                steps.append(
                    {
                        "step": 0,
                        "elapsed_s": 0.0,
                        "step_s": 0.0,
                        "decode_tok_s": 0.0,
                        "reasoning_tokens": 0,
                        "visible_tokens": 0,
                        "cum_reasoning": 0,
                        "cum_visible": 0,
                        "phase": "Landing Screen",
                        "action_summary": "Initial browser viewport",
                        "reasoning": "",
                        "assistant_text": "",
                        "tool_calls": [],
                        "misclick": False,
                        "misclicks_total": 0,
                        "click_x": None,
                        "click_y": None,
                        "clicked_element": None,
                        "image_url": initial_image_url,
                    }
                )
            continue
        if ev == "grade":
            continue

        r_tok = int(row.get("reasoning_tokens") or 0)
        v_tok = int(row.get("visible_tokens") or 0)
        cum_r += r_tok
        cum_v += v_tok
        phase = _classify_phase(row)
        tcs = [_compact_tool_call(tc) for tc in (row.get("tool_calls") or [])]
        imgs = row.get("image_paths") or []
        img_url = (
            _asset_url_or_data_uri(str(imgs[0]), run_dir=run_dir, slot=slot, embed_assets=embed_assets)
            if imgs
            else None
        )
        idx = len(steps)

        if first_edit_idx is None and phase in ("Editing Code", "Edit Retry"):
            first_edit_idx = idx
        if first_test_idx is None and phase == "Running Tests":
            first_test_idx = idx
        if r_tok > max_reason_val:
            max_reason_val = r_tok
            max_reason_idx = idx
        if row.get("misclick"):
            markers.append({"idx": idx, "label": "Misclick", "kind": "err"})
        if any(tc["name"] == "edit_file" and not tc["ok"] for tc in tcs):
            markers.append({"idx": idx, "label": "Edit Error", "kind": "err"})

        steps.append(
            {
                "step": int(row.get("step") or (idx + 1)),
                "elapsed_s": round(float(row.get("elapsed_s") or 0.0), 1),
                "step_s": round(float(row.get("step_s") or 0.0), 1),
                "decode_tok_s": round(float(row.get("decode_tok_s") or 0.0), 1),
                "reasoning_tokens": r_tok,
                "visible_tokens": v_tok,
                "cum_reasoning": cum_r,
                "cum_visible": cum_v,
                "phase": phase,
                "swim_kind": _step_kind(
                    track,
                    {
                        "phase": phase,
                        "action_summary": row.get("action_summary"),
                        "tool_calls": tcs,
                        "misclick": bool(row.get("misclick")),
                    },
                ),
                "action_summary": row.get("action_summary"),
                "reasoning": str(row.get("reasoning") or ""),
                "assistant_text": _trim(row.get("assistant_text") or "", 1400),
                "tool_calls": tcs,
                "stop_reason": row.get("stop_reason"),
                "click_x": row.get("click_x"),
                "click_y": row.get("click_y"),
                "hit_interactive": row.get("hit_interactive"),
                "misclick": bool(row.get("misclick")),
                "misclicks_total": int(row.get("misclicks_total") or 0),
                "clicked_element": row.get("clicked_element"),
                "image_url": img_url,
            }
        )

    if first_edit_idx is not None:
        markers.append({"idx": first_edit_idx, "label": "First Edit", "kind": "info"})
    if first_test_idx is not None:
        markers.append({"idx": first_test_idx, "label": "First Test", "kind": "info"})
    if max_reason_idx is not None and max_reason_val > 0:
        markers.append({"idx": max_reason_idx, "label": f"Peak Thinking ({max_reason_val} tok)", "kind": "warn"})
    if steps:
        markers.append({"idx": len(steps) - 1, "label": "Final", "kind": "grade"})

    checks = details.get("checks") if isinstance(details.get("checks"), dict) else {}
    checks_passed = sum(1 for v in checks.values() if v) if checks else int(rec.get("checks_passed") or 0)
    checks_total = len(checks) if checks else int(rec.get("checks_total") or 0)
    tel = rec.get("telemetry") or {}

    ruler_meta: dict[str, Any] | None = None
    if track == "ruler":
        smeta = details.get("sample_metadata") or {}
        positions: list[float] = []
        if isinstance(smeta.get("target_depths"), list):
            positions = [float(p) for p in smeta["target_depths"]]
        elif isinstance(smeta.get("needle_depths"), list):
            positions = [float(p) for p in smeta["needle_depths"]]
        elif isinstance(smeta.get("needle_depths"), dict):
            positions = sorted(float(p) for p in smeta["needle_depths"].values())
        elif isinstance(smeta.get("needle_depth_frac"), (int, float)):
            positions = [float(smeta["needle_depth_frac"])]
        ruler_meta = {
            "task": details.get("task"),
            "target_tokens": details.get("target_tokens"),
            "actual_prompt_tokens": details.get("actual_prompt_tokens"),
            "positions": positions,
        }

    legal_meta: dict[str, Any] | None = None
    if track == "legal":
        legal_meta = {
            "contract_title": details.get("contract_title"),
            "estimated_tokens": details.get("estimated_tokens"),
            "presence_f1": details.get("presence_f1"),
            "grounded_recall": details.get("grounded_recall"),
            "abstention_accuracy": details.get("abstention_accuracy"),
            "hallucinated_quotes": details.get("hallucinated_quotes", 0),
        }

    trajectory = details.get("trajectory") or []
    if not trajectory and track == "gui_grounding":
        dx = details.get("x")
        dy = details.get("y")
        if dx is not None and dy is not None:
            trajectory = [{"x": dx, "y": dy, "hit": bool(details.get("hit"))}]

    payload = sanitize_obj(
        {
            "run_id": meta.get("run_id"),
            "label": _model_label(meta),
            "hardware": _hardware_label(meta),
            "status": rec.get("status"),
            "stop_reason": rec.get("stop_reason"),
            "checks_passed": checks_passed,
            "checks_total": checks_total,
            "checks": checks,
            "failure_reasons": details.get("failure_reasons") or [],
            "trajectory": trajectory,
            "total_s": round(float(tel.get("total_s") or 0.0), 1),
            "ttft_s": round(float(tel.get("ttft_s") or 0.0), 2),
            "initial_image_url": initial_image_url,
            "markers": markers,
            "steps": steps,
            "ruler_meta": ruler_meta,
            "legal_meta": legal_meta,
        }
    )
    return payload, sanitize_obj(objective)


class ReplaySession:
    def __init__(self, run_a: Path | str, run_b: Path | str | None = None) -> None:
        self.run_a_dir = Path(run_a).resolve()
        self.meta_a, self.rec_a = load_run_dir(self.run_a_dir)
        self.run_b_dir = Path(run_b).resolve() if run_b else None
        if self.run_b_dir is not None:
            self.meta_b, self.rec_b = load_run_dir(self.run_b_dir)
        else:
            self.meta_b, self.rec_b = None, []

        self.map_a = {(str(r["track"]), str(r["case_id"]), int(r.get("repeat", 0))): r for r in self.rec_a}
        self.map_b = {(str(r["track"]), str(r["case_id"]), int(r.get("repeat", 0))): r for r in self.rec_b}

    def build_index(self) -> dict[str, Any]:
        keys = set(self.map_a.keys()) | set(self.map_b.keys())
        has_perf = any(k[0] == "perf" for k in keys)
        non_perf = [k for k in keys if k[0] != "perf"]
        non_perf.sort(key=lambda k: (_TRACK_PRIORITY.get(k[0], 99), k[0], k[1], k[2]))

        cases_out: list[dict[str, Any]] = []
        for track, case_id, repeat in non_perf:
            ra = self.map_a.get((track, case_id, repeat))
            rb = self.map_b.get((track, case_id, repeat))

            def _brief(r: dict[str, Any] | None) -> dict[str, Any] | None:
                if not r:
                    return None
                det = r.get("details") or {}
                chk = det.get("checks") if isinstance(det.get("checks"), dict) else {}
                cp = sum(1 for v in chk.values() if v) if chk else int(r.get("checks_passed") or 0)
                ct = len(chk) if chk else int(r.get("checks_total") or 0)
                return {
                    "status": r.get("status"),
                    "checks_passed": cp,
                    "checks_total": ct,
                    "steps": int(r.get("steps") or 0),
                }

            cases_out.append(
                {
                    "track": track,
                    "case_id": case_id,
                    "repeat": repeat,
                    "a": _brief(ra),
                    "b": _brief(rb),
                }
            )

        if has_perf:
            cases_out.append(
                {
                    "track": "perf",
                    "case_id": "throughput_curves",
                    "repeat": 0,
                    "a": {"status": "pass", "checks_passed": 1, "checks_total": 1, "steps": 1},
                    "b": {"status": "pass", "checks_passed": 1, "checks_total": 1, "steps": 1}
                    if self.meta_b
                    else None,
                }
            )

        return sanitize_obj(
            {
                "run_a": {"label": _model_label(self.meta_a), "hardware": _hardware_label(self.meta_a)},
                "run_b": (
                    {"label": _model_label(self.meta_b), "hardware": _hardware_label(self.meta_b)}
                    if self.meta_b
                    else None
                ),
                "cases": cases_out,
                "perf": {
                    "a": _extract_perf_series(self.rec_a),
                    "b": _extract_perf_series(self.rec_b) if self.meta_b else None,
                },
            }
        )

    def build_case(
        self,
        *,
        track: str,
        case_id: str,
        repeat: int = 0,
        embed_assets: bool = False,
    ) -> dict[str, Any]:
        key = (track, case_id, repeat)
        ra = self.map_a.get(key)
        rb = self.map_b.get(key)
        if ra is None and rb is None:
            raise KeyError(f"Case not found: {key}")

        pay_a = None
        pay_b = None
        obj_a = ""
        obj_b = ""
        if ra is not None:
            pay_a, obj_a = _build_run_case_payload(
                run_dir=self.run_a_dir,
                meta=self.meta_a,
                rec=ra,
                slot="a",
                embed_assets=embed_assets,
            )
        if rb is not None and self.run_b_dir is not None and self.meta_b is not None:
            pay_b, obj_b = _build_run_case_payload(
                run_dir=self.run_b_dir,
                meta=self.meta_b,
                rec=rb,
                slot="b",
                embed_assets=embed_assets,
            )

        vision_meta = None
        if track == "vision":
            vision_meta = _load_vision_meta(
                case_id,
                run_dir=self.run_a_dir,
                slot="a",
                embed_assets=embed_assets,
            )
        elif track in ("gui_grounding", "image_reading"):
            ref_rec = ra or rb
            ref_dir = self.run_a_dir if ra is not None else self.run_b_dir
            ref_slot = "a" if ra is not None else "b"
            if ref_rec is not None and ref_dir is not None:
                ref_det = ref_rec.get("details") or {}
                img_rel = str(ref_det.get("image_path") or "")
                img_url = (
                    _asset_url_or_data_uri(img_rel, run_dir=ref_dir, slot=ref_slot, embed_assets=embed_assets)
                    if img_rel
                    else None
                )
                bbox = ref_det.get("bbox_xyxy")
                img_sz = ref_det.get("img_size")
                vision_meta = {
                    "screens": [
                        {
                            "url": img_url,
                            "viewport": img_sz if isinstance(img_sz, list) and len(img_sz) == 2 else None,
                            "boxes": [bbox] if isinstance(bbox, list) and len(bbox) == 4 else [],
                        }
                    ]
                }

        return sanitize_obj(
            {
                "track": track,
                "case_id": case_id,
                "repeat": repeat,
                "objective": obj_a or obj_b,
                "vision_meta": vision_meta,
                "a": pay_a,
                "b": pay_b,
            }
        )


def create_replay_app(run_a: Path | str, run_b: Path | str | None = None) -> FastAPI:
    session = ReplaySession(run_a, run_b)
    app = FastAPI(title="StackBench Replay")
    html = render_replay_html(embedded_bundle=None)

    @app.get("/", response_class=HTMLResponse)
    def index_page() -> HTMLResponse:
        return HTMLResponse(content=html)

    @app.get("/api/index")
    def api_index() -> dict[str, Any]:
        return session.build_index()

    @app.get("/api/case")
    def api_case(
        track: str = Query(...),
        case_id: str = Query(...),
        repeat: int = Query(0),
    ) -> dict[str, Any]:
        try:
            return session.build_case(track=track, case_id=case_id, repeat=repeat, embed_assets=False)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.get("/api/asset/{slot}/{rel_path:path}")
    def api_asset(slot: str, rel_path: str) -> FileResponse:
        base = session.run_a_dir if slot == "a" else session.run_b_dir
        if base is None:
            raise HTTPException(status_code=404, detail="run_slot_unavailable")
        disk_path = _resolve_asset_disk_path(base, rel_path)
        if disk_path is None:
            raise HTTPException(status_code=404, detail="asset_not_found")
        return FileResponse(disk_path)

    return app


def export_static_replay_html(
    run_a: Path | str,
    out_path: Path | str,
    *,
    run_b: Path | str | None = None,
    case_ids: list[str] | None = None,
) -> Path:
    session = ReplaySession(run_a, run_b)
    idx = session.build_index()
    selected = idx["cases"]
    if case_ids:
        want = set(case_ids)
        selected = [c for c in selected if c["case_id"] in want]
        idx["cases"] = selected

    cases_map: dict[str, Any] = {}
    for entry in selected:
        if entry["track"] == "perf":
            continue
        key = f"{entry['track']}::{entry['case_id']}::{entry['repeat']}"
        cases_map[key] = session.build_case(
            track=entry["track"],
            case_id=entry["case_id"],
            repeat=int(entry["repeat"]),
            embed_assets=True,
        )

    html = render_replay_html(embedded_bundle={"index": idx, "cases": cases_map})
    violations = find_leak_violations(html)
    if violations:
        raise ValueError(f"Sanitization guard blocked static replay export: {violations}")
    target = Path(out_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(html, encoding="utf-8")
    return target


def serve_replay(
    run_a: Path | str,
    run_b: Path | str | None = None,
    *,
    host: str = "127.0.0.1",
    port: int = 8765,
    open_browser: bool = True,
) -> None:
    app = create_replay_app(run_a, run_b)
    url = f"http://{host}:{port}/"
    print(f"StackBench Replay running at {url} (Press Ctrl+C to stop)")
    if open_browser:
        webbrowser.open(url)
    uvicorn.run(app, host=host, port=port, log_level="warning")
