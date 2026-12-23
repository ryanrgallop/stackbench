from __future__ import annotations

import base64
import json
import os
import re
import shutil
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from stackbench import TRACK_VERSIONS
from stackbench.budgets import resolve_track_budget
from stackbench.client import OpenAICompatClient, classify_response_stop_reason
from stackbench.packs import RunContext
from stackbench.schema import CaseResult
from stackbench.transcripts import append_transcript_record, resolve_transcript_path

OSWORLD_G_REPO = "MMInstruction/OSWorld-G"
SCREENSPOT_PRO_REPO = "likaixin/ScreenSpot-Pro"

GUI_GROUNDING_ATTRIBUTION = (
    "OSWorld-G (Xie et al., https://huggingface.co/datasets/MMInstruction/OSWorld-G) + "
    "ScreenSpot-Pro (Li et al., https://huggingface.co/datasets/likaixin/ScreenSpot-Pro, MIT)"
)

OSWORLD_G_COUNT = 25
SCREENSPOT_PRO_COUNT = 25
SMOKE_PER_SOURCE = 6

# Diverse professional applications from ScreenSpot-Pro (Dev, Office, OS, Creative).
SCREENSPOT_PRO_APP_FILES: tuple[str, ...] = (
    "annotations/vscode_macos.json",
    "annotations/pycharm_macos.json",
    "annotations/excel_macos.json",
    "annotations/word_macos.json",
    "annotations/powerpoint_windows.json",
    "annotations/macos_common_macos.json",
    "annotations/photoshop_windows.json",
    "annotations/blender_windows.json",
    "annotations/autocad_windows.json",
    "annotations/android_studio_macos.json",
)

_CACHE_LOCK = threading.Lock()
_MANIFEST_CACHE: dict[Path, list[dict[str, Any]]] = {}


def default_gui_grounding_dir() -> Path:
    env = os.environ.get("STACKBENCH_GUI_GROUNDING_DIR")
    if env:
        return Path(env).expanduser()
    return Path.home() / ".cache" / "stackbench" / "v04" / "gui_grounding"


def _manifest_path(cache_dir: Path | str | None = None) -> Path:
    base = Path(cache_dir).expanduser() if cache_dir else default_gui_grounding_dir()
    return base / "slice_v04.jsonl"


def _image_to_data_url(img_path: Path) -> str:
    raw = img_path.read_bytes()
    ext = img_path.suffix.lower().lstrip(".")
    mime = "image/jpeg" if ext in {"jpg", "jpeg"} else "image/png"
    b64 = base64.b64encode(raw).decode("ascii")
    return f"data:{mime};base64,{b64}"


def setup_gui_grounding_dataset(dest: Path | None = None) -> dict[str, Any]:
    target_dir = (dest or default_gui_grounding_dir()).expanduser().resolve()
    img_dir = target_dir / "images"
    img_dir.mkdir(parents=True, exist_ok=True)
    mpath = _manifest_path(target_dir)
    if mpath.is_file() and mpath.stat().st_size > 2_000:
        return {"ok": True, "cached": True, **check_gui_grounding_environment(cache_dir=target_dir)}

    try:
        import pyarrow.parquet as pq
        from huggingface_hub import hf_hub_download
    except Exception as exc:
        return {
            "ok": False,
            "error": f"deps_unavailable: {exc}",
            "install_hint": "uv pip install -e '.[v04]'",
        }

    records: list[dict[str, Any]] = []
    errors: list[str] = []

    # 1. OSWorld-G (single 121 MB parquet with embedded image bytes + mimo_bbox [x1, y1, x2, y2])
    try:
        osw_pq = hf_hub_download(
            repo_id=OSWORLD_G_REPO,
            filename="data/test-00000-of-00001.parquet",
            repo_type="dataset",
            local_dir=str(target_dir / "raw_osworld_g"),
        )
        rows = pq.read_table(osw_pq).to_pylist()
        valid_osw = [
            r
            for r in rows
            if r.get("box_type") == "bbox"
            and isinstance(r.get("mimo_bbox"), list)
            and len(r["mimo_bbox"]) == 4
            and isinstance(r.get("image_size"), list)
            and len(r["image_size"]) == 2
            and r.get("image")
        ]
        step = max(1, len(valid_osw) // OSWORLD_G_COUNT)
        picked_osw = valid_osw[::step][:OSWORLD_G_COUNT]
        for idx, r in enumerate(picked_osw):
            img_obj = r["image"]
            img_bytes = img_obj.get("bytes") if isinstance(img_obj, dict) else bytes(img_obj)
            rel_img = f"images/osw_{idx:02d}.png"
            (target_dir / rel_img).write_bytes(img_bytes)
            records.append(
                {
                    "source": "osworld_g",
                    "item_id": str(r.get("id") or f"osw_{idx:02d}"),
                    "app": "osworld",
                    "instruction": str(r.get("instruction") or ""),
                    "image_rel": rel_img,
                    "img_size": [int(r["image_size"][0]), int(r["image_size"][1])],
                    "bbox_xyxy": [float(v) for v in r["mimo_bbox"]],
                }
            )
    except Exception as exc:
        errors.append(f"osworld_g:{exc}")

    # 2. ScreenSpot-Pro (download only the 30 pinned images across 10 professional apps)
    try:
        per_app = max(1, SCREENSPOT_PRO_COUNT // len(SCREENSPOT_PRO_APP_FILES))
        ssp_idx = 0
        for ann_file in SCREENSPOT_PRO_APP_FILES:
            if ssp_idx >= SCREENSPOT_PRO_COUNT:
                break
            try:
                ann_p = hf_hub_download(
                    repo_id=SCREENSPOT_PRO_REPO,
                    filename=ann_file,
                    repo_type="dataset",
                    local_dir=str(target_dir / "raw_ssp"),
                )
                items = json.loads(Path(ann_p).read_text(encoding="utf-8"))
            except Exception:
                continue
            valid_items = [
                it
                for it in items
                if isinstance(it.get("bbox"), list)
                and len(it["bbox"]) == 4
                and isinstance(it.get("img_size"), list)
                and len(it["img_size"]) == 2
                and it.get("img_filename")
            ]
            step = max(1, len(valid_items) // per_app)
            for it in valid_items[::step][:per_app]:
                if ssp_idx >= SCREENSPOT_PRO_COUNT:
                    break
                img_repo_path = f"images/{it['img_filename']}"
                local_img = hf_hub_download(
                    repo_id=SCREENSPOT_PRO_REPO,
                    filename=img_repo_path,
                    repo_type="dataset",
                    local_dir=str(target_dir / "raw_ssp"),
                )
                rel_img = f"images/ssp_{ssp_idx:02d}{Path(local_img).suffix or '.png'}"
                (target_dir / rel_img).write_bytes(Path(local_img).read_bytes())
                records.append(
                    {
                        "source": "screenspot_pro",
                        "item_id": str(it.get("id") or f"ssp_{ssp_idx:02d}"),
                        "app": str(it.get("application") or "app"),
                        "instruction": str(it.get("instruction") or ""),
                        "image_rel": rel_img,
                        "img_size": [int(it["img_size"][0]), int(it["img_size"][1])],
                        "bbox_xyxy": [float(v) for v in it["bbox"]],
                    }
                )
                ssp_idx += 1
    except Exception as exc:
        errors.append(f"screenspot_pro:{exc}")

    if not records:
        return {"ok": False, "error": "; ".join(errors) or "no_gui_grounding_records"}

    with mpath.open("w", encoding="utf-8") as fh:
        for rec in records:
            fh.write(json.dumps(rec, ensure_ascii=True) + "\n")
    with _CACHE_LOCK:
        _MANIFEST_CACHE.pop(mpath.resolve(), None)

    return {
        "ok": True,
        "cached": False,
        "selected_rows": len(records),
        "warnings": errors,
        **check_gui_grounding_environment(cache_dir=target_dir),
    }


def _load_manifest(cache_dir: Path | str | None = None) -> list[dict[str, Any]]:
    mpath = _manifest_path(cache_dir).resolve()
    if not mpath.is_file():
        return []
    with _CACHE_LOCK:
        cached = _MANIFEST_CACHE.get(mpath)
        if cached is not None:
            return cached
        rows = [
            json.loads(line)
            for line in mpath.read_text(encoding="utf-8").split("\n")
            if line.strip()
        ]
        _MANIFEST_CACHE[mpath] = rows
        return rows


def check_gui_grounding_environment(*, cache_dir: Path | str | None = None) -> dict[str, Any]:
    rows = _load_manifest(cache_dir)
    by_src: dict[str, int] = {}
    for r in rows:
        src = str(r.get("source") or "unknown")
        by_src[src] = by_src.get(src, 0) + 1
    return {
        "ready": len(rows) > 0,
        "path": str(_manifest_path(cache_dir)),
        "rows_available": len(rows),
        "by_source": by_src,
        "attribution": GUI_GROUNDING_ATTRIBUTION,
    }


def extract_click_xy(text: str) -> tuple[bool, float, float]:
    s = (text or "").strip()
    fence = re.search(r"```(?:json)?\s*([\s\S]*?)```", s, re.IGNORECASE)
    candidate = fence.group(1).strip() if fence else s
    for blob in (candidate, s):
        try:
            obj = json.loads(blob)
            if isinstance(obj, dict):
                x, y = obj.get("x"), obj.get("y")
                if isinstance(x, (int, float)) and isinstance(y, (int, float)) and not isinstance(x, bool) and not isinstance(y, bool):
                    return True, float(x), float(y)
                pt = obj.get("point_2d") if "point_2d" in obj else obj.get("point")
                if (
                    isinstance(pt, list)
                    and len(pt) == 2
                    and isinstance(pt[0], (int, float))
                    and isinstance(pt[1], (int, float))
                    and not isinstance(pt[0], bool)
                    and not isinstance(pt[1], bool)
                ):
                    return True, float(pt[0]), float(pt[1])
        except json.JSONDecodeError:
            pass
    m_obj = re.search(r'"x"\s*:\s*(-?\d+(?:\.\d+)?)\s*,\s*"y"\s*:\s*(-?\d+(?:\.\d+)?)', s)
    if m_obj:
        return True, float(m_obj.group(1)), float(m_obj.group(2))
    m_pt = re.search(
        r'"(?:point_2d|point)"\s*:\s*\[\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*\]',
        s,
    )
    if m_pt:
        return True, float(m_pt.group(1)), float(m_pt.group(2))
    m_call = re.search(r"(?:click|point)\s*\(\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*\)", s, re.IGNORECASE)
    if m_call:
        return True, float(m_call.group(1)), float(m_call.group(2))
    return False, 0.0, 0.0


def point_in_bbox(
    x: float,
    y: float,
    bbox_xyxy: list[float],
    img_size: list[int],
    *,
    coord_space: str = "norm1000",
) -> bool:
    w, h = float(img_size[0]), float(img_size[1])
    if coord_space == "norm1000":
        px = x * w / 1000.0
        py = y * h / 1000.0
    else:
        px, py = x, y
    x1, y1, x2, y2 = bbox_xyxy
    return x1 <= px <= x2 and y1 <= py <= y2


@dataclass
class GuiGroundingCase:
    index: int
    profile_mode: str = "v04"
    track: str = "gui_grounding"
    case_id: str = ""
    description: str = ""

    def __post_init__(self) -> None:
        if not self.case_id:
            self.case_id = f"gui_{self.index:02d}"
        if not self.description:
            self.description = f"GUI grounding target #{self.index:02d} (OSWorld-G / ScreenSpot-Pro)"

    def _resolve_row(self, cache_dir: Path | str | None) -> tuple[dict[str, Any] | None, Path]:
        base = Path(cache_dir).expanduser() if cache_dir else default_gui_grounding_dir()
        rows = _load_manifest(base)
        if not rows:
            return None, base
        osw = [r for r in rows if r.get("source") == "osworld_g"]
        ssp = [r for r in rows if r.get("source") == "screenspot_pro"]
        if self.profile_mode == "v04-smoke":
            selected = osw[:SMOKE_PER_SOURCE] + ssp[:SMOKE_PER_SOURCE]
        else:
            selected = (osw[:OSWORLD_G_COUNT] + ssp[:SCREENSPOT_PRO_COUNT]) if (osw and ssp) else rows
        return (selected[self.index] if self.index < len(selected) else None), base

    def run(self, client: OpenAICompatClient, ctx: RunContext) -> CaseResult:
        row, base = self._resolve_row(ctx.extra.get("gui_grounding_dir"))
        if row is None:
            return CaseResult(
                track=self.track,
                track_version=TRACK_VERSIONS["gui_grounding"],
                case_id=self.case_id,
                repeat=ctx.repeat,
                seed=ctx.seed,
                status="skipped",
                passed=False,
                score=0.0,
                steps=0,
                error="gui_grounding_not_cached (run `stackbench v04 setup`)",
            )

        img_path = base / str(row["image_rel"])
        if not img_path.is_file():
            return CaseResult(
                track=self.track,
                track_version=TRACK_VERSIONS["gui_grounding"],
                case_id=self.case_id,
                repeat=ctx.repeat,
                seed=ctx.seed,
                status="skipped",
                passed=False,
                score=0.0,
                steps=0,
                error=f"missing_image:{img_path.name}",
            )

        coord_space = str(ctx.extra.get("cua_coords") or "norm1000").strip().lower()
        w, h = int(row["img_size"][0]), int(row["img_size"][1])
        if coord_space == "pixels":
            coord_clause = f"raw pixel coordinates for this {w}x{h} screenshot where (0, 0) is top-left and ({w}, {h}) is bottom-right"
        else:
            coord_clause = "normalized 0 to 1000 coordinates where (0, 0) is top-left and (1000, 1000) is bottom-right"

        prompt = (
            f"Locate the exact UI element described by this instruction:\n"
            f"\"{row['instruction']}\"\n\n"
            f"Return strict JSON only with the center point to click using {coord_clause}: "
            '{"x": <number>, "y": <number>}.'
        )
        messages = [
            {
                "role": "system",
                "content": "You are a precise GUI grounding model. Output strict JSON with click coordinates only.",
            },
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {"type": "image_url", "image_url": {"url": _image_to_data_url(img_path)}},
                ],
            },
        ]

        budget = resolve_track_budget(self.track, ctx.extra)
        deadline = (time.perf_counter() + budget.wall_timeout_s) if budget.wall_timeout_s > 0 else None
        resp = client.chat(
            messages,
            temperature=ctx.temperature,
            seed=ctx.seed,
            max_tokens=budget.max_turn_tokens or None,
            extra_body=ctx.extra.get("extra_body"),
            deadline=deadline,
        )
        stop_reason, clean = classify_response_stop_reason(resp)
        ok_xy, x, y = extract_click_xy(resp.content)
        hit = ok_xy and point_in_bbox(x, y, row["bbox_xyxy"], row["img_size"], coord_space=coord_space)
        final_hit = hit and clean
        failure_reasons = []
        if not ok_xy:
            failure_reasons.append("missing_click_coordinates")
        elif not hit:
            failure_reasons.append(f"click_missed_bbox:({x:.1f},{y:.1f})")
        if not clean:
            failure_reasons.append(f"stop_reason:{stop_reason}")

        t_abs, t_rel = resolve_transcript_path(ctx, self.track, self.case_id)
        run_dir = Path(str(ctx.extra.get("run_dir") or t_abs.parent.parent))
        frame_rel = f"frames/{self.case_id}_r{ctx.repeat}/screen_00{img_path.suffix.lower() or '.png'}"
        frame_abs = run_dir / frame_rel
        frame_abs.parent.mkdir(parents=True, exist_ok=True)
        if not frame_abs.exists():
            shutil.copy2(img_path, frame_abs)

        x_norm = (x if coord_space == "norm1000" else (x * 1000.0 / max(1.0, float(w)))) if ok_xy else None
        y_norm = (y if coord_space == "norm1000" else (y * 1000.0 / max(1.0, float(h)))) if ok_xy else None
        tel = resp.telemetry
        append_transcript_record(
            t_abs,
            {
                "event": "start",
                "track": self.track,
                "case_id": self.case_id,
                "repeat": ctx.repeat,
                "source": row["source"],
                "item_id": row["item_id"],
                "app": row["app"],
                "objective_prompt": row["instruction"],
                "image_paths": [frame_rel],
            },
        )
        append_transcript_record(
            t_abs,
            {
                "event": "step",
                "step": 1,
                "source": row["source"],
                "item_id": row["item_id"],
                "app": row["app"],
                "instruction": row["instruction"],
                "coord_space": coord_space,
                "elapsed_s": round(float(tel.total_s or 0.0), 2),
                "step_s": round(float(tel.total_s or 0.0), 2),
                "ttft_s": tel.ttft_s,
                "decode_tok_s": tel.decode_tok_s,
                "prompt_tokens": tel.prompt_tokens,
                "completion_tokens": tel.completion_tokens,
                "reasoning_tokens": tel.reasoning_tokens,
                "visible_tokens": max(0, tel.completion_tokens - tel.reasoning_tokens),
                "finish_reason": tel.finish_reason,
                "stop_reason": stop_reason,
                "reasoning": resp.reasoning,
                "assistant_text": resp.content,
                "click_x": x_norm,
                "click_y": y_norm,
                "x": x if ok_xy else None,
                "y": y if ok_xy else None,
                "bbox_xyxy": row["bbox_xyxy"],
                "img_size": row["img_size"],
                "hit": hit,
                "action_summary": f"click ({x_norm:.0f}, {y_norm:.0f}) {'HIT' if hit else 'MISS'}" if x_norm is not None and y_norm is not None else "no coordinates",
                "image_paths": [frame_rel],
            },
        )

        return CaseResult(
            track=self.track,
            track_version=TRACK_VERSIONS["gui_grounding"],
            case_id=self.case_id,
            repeat=ctx.repeat,
            seed=ctx.seed,
            status="pass" if final_hit else "fail",
            passed=final_hit,
            score=1.0 if final_hit else 0.0,
            checks_passed=1 if final_hit else 0,
            checks_total=1,
            steps=1,
            stop_reason=stop_reason,
            completed_cleanly=clean,
            transcript_path=t_rel,
            telemetry=resp.telemetry.to_dict(),
            details={
                "source": row["source"],
                "item_id": row["item_id"],
                "app": row["app"],
                "objective": row["instruction"],
                "coord_space": coord_space,
                "x": x if ok_xy else None,
                "y": y if ok_xy else None,
                "hit": hit,
                "bbox_xyxy": row["bbox_xyxy"],
                "img_size": row["img_size"],
                "image_path": frame_rel,
                "trajectory": [{"x": x_norm, "y": y_norm, "hit": hit}] if x_norm is not None and y_norm is not None else [],
                "failure_reasons": failure_reasons,
                "attribution": GUI_GROUNDING_ATTRIBUTION,
            },
        )


def build_gui_grounding_cases(*, profile: str = "v04") -> list[GuiGroundingCase]:
    n = (SMOKE_PER_SOURCE * 2) if profile == "v04-smoke" else (OSWORLD_G_COUNT + SCREENSPOT_PRO_COUNT)
    return [GuiGroundingCase(index=i, profile_mode=profile) for i in range(n)]
