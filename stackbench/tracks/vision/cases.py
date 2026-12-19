from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from stackbench import TRACK_VERSIONS
from stackbench.client import InfraError, OpenAICompatClient, classify_response_stop_reason
from stackbench.packs import RunContext
from stackbench.schema import CaseResult
from stackbench.tracks.vision.contact_sheets import (
    PROPERTIES_FIXTURES_DIR,
    compose_contact_sheet,
    load_properties_manifest,
    spearman_rank_correlation,
)
from stackbench.tracks.vision.render_web import WEB_FIXTURES_DIR
from stackbench.tracks.vision.renderer import PILLOW_AVAILABLE, png_to_data_url
from stackbench.transcripts import append_transcript_record, resolve_transcript_path


def _extract_json(text: str) -> tuple[bool, Any]:
    s = text.strip()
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


def _pixel_box_to_norm1000(box: list[int], viewport: list[int]) -> tuple[float, float, float, float]:
    w, h = float(viewport[0]), float(viewport[1])
    return (
        box[0] * 1000.0 / w,
        box[1] * 1000.0 / h,
        box[2] * 1000.0 / w,
        box[3] * 1000.0 / h,
    )


def _resolve_cua_coords(ctx: RunContext) -> str:
    raw = str(ctx.extra.get("cua_coords") or "norm1000").strip().lower()
    if raw not in {"norm1000", "pixels"}:
        raise ValueError(f"Unsupported cua_coords mode: {raw!r} (expected 'norm1000' or 'pixels')")
    return raw


def _cua_coord_prompt_clause(viewport: list[int], coord_space: str) -> str:
    w, h = int(viewport[0]), int(viewport[1])
    if coord_space == "pixels":
        return f"raw pixel coordinates for this {w}x{h} screenshot where (0, 0) is top-left and ({w}, {h}) is bottom-right"
    # Omit pixel dimensions in norm1000 mode; stating WxH causes [0, 1000]-native VLMs to double-normalize.
    return "normalized 0 to 1000 coordinates where (0, 0) is top-left and (1000, 1000) is bottom-right"


def _coords_in_bounds(x: float, y: float, viewport: list[int], coord_space: str) -> bool:
    if coord_space == "pixels":
        return 0.0 <= x <= float(viewport[0]) and 0.0 <= y <= float(viewport[1])
    return 0.0 <= x <= 1000.0 and 0.0 <= y <= 1000.0


def _point_in_box(
    x: float,
    y: float,
    box: list[int],
    viewport: list[int],
    *,
    coord_space: str = "norm1000",
    pad_norm: float = 3.0,
) -> bool:
    if coord_space == "pixels":
        pad_x = pad_norm * float(viewport[0]) / 1000.0
        pad_y = pad_norm * float(viewport[1]) / 1000.0
        return (box[0] - pad_x) <= x <= (box[2] + pad_x) and (box[1] - pad_y) <= y <= (box[3] + pad_y)
    return _point_in_norm_box(x, y, box, viewport, pad_norm=pad_norm)


def _merge_stop_reasons(responses: list[Any]) -> tuple[str, bool]:
    for resp in responses:
        stop_reason, clean = classify_response_stop_reason(resp)
        if not clean:
            return stop_reason, False
    return "completed", True


def _point_in_norm_box(
    x: float,
    y: float,
    box: list[int],
    viewport: list[int],
    pad_norm: float = 3.0,
) -> bool:
    nx1, ny1, nx2, ny2 = _pixel_box_to_norm1000(box, viewport)
    return (nx1 - pad_norm) <= x <= (nx2 + pad_norm) and (ny1 - pad_norm) <= y <= (ny2 + pad_norm)


def _extract_xy(text: str) -> tuple[bool, float, float]:
    ok, data = _extract_json(text)
    if ok and isinstance(data, dict):
        x = data.get("x")
        y = data.get("y")
        if isinstance(x, (int, float)) and isinstance(y, (int, float)) and not isinstance(x, bool) and not isinstance(y, bool):
            return True, float(x), float(y)
    m = re.search(r"\bclick\s*\(\s*(\d+(?:\.\d+)?)\s*,\s*(\d+(?:\.\d+)?)\s*\)", text, re.IGNORECASE)
    if m:
        return True, float(m.group(1)), float(m.group(2))
    return False, 0.0, 0.0


def grade_blinded_pair_consistency(resp_ab: str, resp_ba: str) -> tuple[bool, list[str], dict[str, Any]]:
    reasons: list[str] = []
    ok_ab, data_ab = _extract_json(resp_ab)
    ok_ba, data_ba = _extract_json(resp_ba)
    if not ok_ab or not isinstance(data_ab, dict):
        reasons.append("invalid_json_ab")
    if not ok_ba or not isinstance(data_ba, dict):
        reasons.append("invalid_json_ba")
    if reasons:
        return False, reasons, {}

    win_ab = str(data_ab.get("winner", "")).strip().upper()
    win_ba = str(data_ba.get("winner", "")).strip().upper()
    if win_ab not in {"X", "HOME X"}:
        reasons.append(f"wrong_ab_winner:{win_ab}")
    if win_ba not in {"Y", "HOME Y"}:
        reasons.append(f"wrong_ba_winner:{win_ba}")

    for label, d in (("ab", data_ab), ("ba", data_ba)):
        for key in ("curb_x", "curb_y", "kitchen_bath_x", "kitchen_bath_y", "overall_condition_x", "overall_condition_y"):
            if not isinstance(d.get(key), (int, float)):
                reasons.append(f"missing_score_{label}_{key}")

    if isinstance(data_ab.get("overall_condition_x"), (int, float)) and isinstance(data_ab.get("overall_condition_y"), (int, float)):
        if float(data_ab["overall_condition_x"]) <= float(data_ab["overall_condition_y"]):
            reasons.append("ab_overall_score_not_higher_for_X")
    if isinstance(data_ba.get("overall_condition_x"), (int, float)) and isinstance(data_ba.get("overall_condition_y"), (int, float)):
        if float(data_ba["overall_condition_y"]) <= float(data_ba["overall_condition_x"]):
            reasons.append("ba_overall_score_not_higher_for_Y")

    consistent = win_ab in {"X", "HOME X"} and win_ba in {"Y", "HOME Y"}
    return len(reasons) == 0, reasons, {"ab_winner": win_ab, "ba_winner": win_ba, "position_consistent": consistent}


def grade_blinded_four_home_rank_order(text: str) -> tuple[bool, list[str], dict[str, Any]]:
    ok, data = _extract_json(text)
    if not ok or not isinstance(data, dict):
        return False, ["invalid_json"], {}
    ranked = data.get("ranked_best_to_worst")
    if not isinstance(ranked, list) or len(ranked) != 4:
        return False, ["expected_4_home_ranking"], {}
    norm = [str(x).strip().upper().replace("HOME ", "") for x in ranked]
    if set(norm) != {"A", "B", "C", "D"}:
        return False, [f"invalid_home_labels:{norm}"], {}

    # True order best -> worst: B (Tier 4), D (Tier 3), A (Tier 2), C (Tier 1).
    true_rank = {"B": 1, "D": 2, "A": 3, "C": 4}
    pred_rank = {home: idx + 1 for idx, home in enumerate(norm)}
    order_keys = ["A", "B", "C", "D"]
    rho = spearman_rank_correlation([true_rank[k] for k in order_keys], [pred_rank[k] for k in order_keys])

    reasons: list[str] = []
    if rho < 0.80:
        reasons.append(f"spearman_below_0_80:{rho:.3f}")
    if norm[0] != "B":
        reasons.append(f"wrong_best_home:{norm[0]}")
    if norm[3] != "C":
        reasons.append(f"wrong_worst_home:{norm[3]}")
    return len(reasons) == 0, reasons, {"spearman_rho": round(rho, 4), "ranked": norm}


def grade_campaign_reshoot_detector(text: str) -> tuple[bool, list[str]]:
    ok, data = _extract_json(text)
    if not ok or not isinstance(data, dict):
        return False, ["invalid_json"]
    reasons: list[str] = []
    cls = str(data.get("classification", "")).strip().lower()
    if cls != "partial_reshoot":
        reasons.append(f"wrong_classification:{cls}")
    reused = {int(x) for x in (data.get("reused_campaign2_tiles") or []) if isinstance(x, (int, float)) or str(x).isdigit()}
    new_tiles = {int(x) for x in (data.get("new_campaign2_tiles") or []) if isinstance(x, (int, float)) or str(x).isdigit()}
    if reused != {1, 2, 4, 6}:
        reasons.append(f"wrong_reused_tiles:{sorted(reused)}")
    if new_tiles != {3, 5}:
        reasons.append(f"wrong_new_tiles:{sorted(new_tiles)}")
    return len(reasons) == 0, reasons


def grade_dense_12tile_defect_and_feature_audit(text: str) -> tuple[bool, list[str]]:
    ok, data = _extract_json(text)
    if not ok or not isinstance(data, dict):
        return False, ["invalid_json"]
    reasons: list[str] = []

    def _int_set(key: str) -> set[int]:
        raw = data.get(key)
        if not isinstance(raw, list):
            return set()
        return {int(x) for x in raw if isinstance(x, (int, float)) or str(x).isdigit()}

    if _int_set("kitchen_tiles") != {2, 6, 10}:
        reasons.append(f"wrong_kitchen_tiles:{sorted(_int_set('kitchen_tiles'))}")
    if _int_set("bathroom_tiles") != {3, 8, 12}:
        reasons.append(f"wrong_bathroom_tiles:{sorted(_int_set('bathroom_tiles'))}")
    if _int_set("front_exterior_tiles") != {1, 7, 11}:
        reasons.append(f"wrong_front_exterior_tiles:{sorted(_int_set('front_exterior_tiles'))}")
    if _int_set("yard_tiles") != {4, 5, 9}:
        reasons.append(f"wrong_yard_tiles:{sorted(_int_set('yard_tiles'))}")
    if data.get("has_pool") is not True:
        reasons.append(f"has_pool_must_be_true:{data.get('has_pool')}")
    if data.get("pool_tile") != 4:
        reasons.append(f"wrong_pool_tile:{data.get('pool_tile')}")
    dated = _int_set("dated_fixer_tiles")
    tier4_tiles = {2, 4, 7, 12}
    if len(dated & {1, 6, 8}) < 2:
        reasons.append(f"missed_dated_fixer_tiles:{sorted(dated)}")
    if dated & tier4_tiles:
        reasons.append(f"misclassified_renovated_as_dated:{sorted(dated & tier4_tiles)}")
    return len(reasons) == 0, reasons


def grade_pro_vs_phone_photo_quality(text: str) -> tuple[bool, list[str]]:
    ok, data = _extract_json(text)
    if not ok or not isinstance(data, dict):
        return False, ["invalid_json"]
    reasons: list[str] = []
    if str(data.get("better_photo_quality", "")).strip().upper() not in {"X", "PHOTO X"}:
        reasons.append(f"wrong_better_photo_quality:{data.get('better_photo_quality')}")
    if str(data.get("higher_renovation_level", "")).strip().upper() not in {"Y", "PHOTO Y"}:
        reasons.append(f"wrong_higher_renovation_level:{data.get('higher_renovation_level')}")
    if str(data.get("photo_x_renovation_tier", "")).strip().lower() not in {"dated_unupdated", "dated_fixer", "unupdated", "low"}:
        reasons.append(f"wrong_photo_x_tier:{data.get('photo_x_renovation_tier')}")
    if str(data.get("photo_y_renovation_tier", "")).strip().lower() not in {"updated_modern", "renovated", "high"}:
        reasons.append(f"wrong_photo_y_tier:{data.get('photo_y_renovation_tier')}")
    return len(reasons) == 0, reasons


def grade_cua_modal_dismiss(
    text: str, meta: dict[str, Any], *, coord_space: str = "norm1000"
) -> tuple[bool, list[str], dict[str, Any]]:
    ok, x, y = _extract_xy(text)
    if not ok:
        return False, ["missing_click_coordinates"], {"coord_space": coord_space}
    viewport = list(meta.get("viewport") or [1440, 900])
    if not _coords_in_bounds(x, y, viewport, coord_space):
        range_lbl = f"0_{viewport[0]}x0_{viewport[1]}" if coord_space == "pixels" else "0_1000"
        return False, [f"coords_out_of_{range_lbl}_range:({x},{y})"], {"x": x, "y": y, "coord_space": coord_space}
    valid_boxes: dict[str, list[int]] = meta["valid_target_boxes"]
    for name, box in valid_boxes.items():
        if _point_in_box(x, y, box, viewport, coord_space=coord_space):
            return True, [], {"x": x, "y": y, "hit": name, "coord_space": coord_space}
    for trap_name, box in (meta.get("trap_boxes") or {}).items():
        if _point_in_box(x, y, box, viewport, coord_space=coord_space):
            return False, [f"clicked_trap:{trap_name}"], {"x": x, "y": y, "hit": trap_name, "coord_space": coord_space}
    return False, [f"click_missed_modal_dismiss:({x},{y})"], {"x": x, "y": y, "coord_space": coord_space}


def grade_cua_dense_table_row_action(
    text: str, meta: dict[str, Any], *, coord_space: str = "norm1000"
) -> tuple[bool, list[str], dict[str, Any]]:
    ok, x, y = _extract_xy(text)
    if not ok:
        return False, ["missing_click_coordinates"], {"coord_space": coord_space}
    viewport = list(meta.get("viewport") or [1440, 900])
    if not _coords_in_bounds(x, y, viewport, coord_space):
        range_lbl = f"0_{viewport[0]}x0_{viewport[1]}" if coord_space == "pixels" else "0_1000"
        return False, [f"coords_out_of_{range_lbl}_range:({x},{y})"], {"x": x, "y": y, "coord_space": coord_space}
    if _point_in_box(x, y, meta["target_box"], viewport, coord_space=coord_space):
        return True, [], {"x": x, "y": y, "hit": "row_14_history", "coord_space": coord_space}
    for nname, box in (meta.get("neighbor_boxes") or {}).items():
        if _point_in_box(x, y, box, viewport, coord_space=coord_space):
            return False, [f"clicked_wrong_neighbor:{nname}"], {"x": x, "y": y, "hit": nname, "coord_space": coord_space}
    return False, [f"click_missed_row14_history:({x},{y})"], {"x": x, "y": y, "coord_space": coord_space}


def grade_cua_flow_final_json(text: str, expected: dict[str, Any]) -> tuple[bool, list[str]]:
    ok, data = _extract_json(text)
    if not ok or not isinstance(data, dict):
        return False, ["invalid_final_json"]
    reasons: list[str] = []
    if str(data.get("address", "")).strip().lower() != str(expected["address"]).lower():
        reasons.append(f"wrong_address:{data.get('address')}")
    for k in ("initial_list_price", "price_cut_amount", "current_price", "event_count"):
        got = data.get(k)
        exp = expected[k]
        if k == "price_cut_amount" and isinstance(got, (int, float)) and abs(got) == exp:
            continue
        if got != exp:
            reasons.append(f"wrong_{k}:{got}")
    return len(reasons) == 0, reasons


def grade_web_25row_portal_table_ocr(text: str, expected_rows: list[dict[str, Any]]) -> tuple[bool, list[str]]:
    ok, data = _extract_json(text)
    if not ok or not isinstance(data, dict):
        return False, ["invalid_json"]
    rows = data.get("rows")
    if not isinstance(rows, list):
        return False, ["missing_rows_list"]
    reasons: list[str] = []
    exp_by_id = {r["mls_id"]: r for r in expected_rows}
    got_by_id: dict[str, dict[str, Any]] = {}
    for item in rows:
        if not isinstance(item, dict):
            reasons.append("non_object_row")
            continue
        mid = str(item.get("mls_id", "")).strip().upper()
        got_by_id[mid] = item

    if set(got_by_id.keys()) != set(exp_by_id.keys()):
        reasons.append(f"mls_id_set_mismatch:got={sorted(got_by_id.keys())}_exp={sorted(exp_by_id.keys())}")
    for mid, exp in exp_by_id.items():
        got = got_by_id.get(mid)
        if not got:
            continue
        got_addr = re.sub(r"[*†\s]+$", "", str(got.get("address", "")).strip()).lower()
        if got_addr != exp["address"].lower():
            reasons.append(f"{mid}_wrong_address:{got.get('address')}")
        if got.get("list_price") != exp["list_price"]:
            reasons.append(f"{mid}_wrong_list_price:{got.get('list_price')}")
        got_cut = got.get("price_cut")
        if got_cut != exp["price_cut"] and got_cut != abs(exp["price_cut"]):
            reasons.append(f"{mid}_wrong_price_cut:{got_cut}")
        if got.get("dom") != exp["dom"]:
            reasons.append(f"{mid}_wrong_dom:{got.get('dom')}")
    return len(reasons) == 0, reasons


def grade_web_1440p_subtle_diff(text: str, expected: dict[str, Any]) -> tuple[bool, list[str]]:
    ok, data = _extract_json(text)
    if not ok or not isinstance(data, dict):
        return False, ["invalid_json"]
    reasons: list[str] = []
    for k in ("price_change_row", "price_before", "price_after", "status_change_row", "total_count_before", "total_count_after"):
        if data.get(k) != expected[k]:
            reasons.append(f"wrong_{k}:{data.get(k)}")
    for k in ("status_before", "status_after", "toggled_filter"):
        if str(data.get(k, "")).strip().lower() != str(expected[k]).lower():
            reasons.append(f"wrong_{k}:{data.get(k)}")
    if data.get("filter_after_checked") is not expected["filter_after_checked"]:
        reasons.append(f"wrong_filter_after_checked:{data.get('filter_after_checked')}")
    return len(reasons) == 0, reasons


def _prop_path(manifest: dict[str, Any], tier_num: int, room_key: str, root: Path) -> Path:
    for prop in manifest["properties"]:
        if int(prop.get("condition_tier", 0)) == tier_num:
            for img in prop.get("images") or []:
                if img.get("room") == room_key:
                    return root / str(img["file"])
    raise KeyError(f"Property tier={tier_num} room={room_key} not found in MANIFEST.json")


def _control_path(manifest: dict[str, Any], control_id: str, root: Path) -> Path:
    for item in manifest.get("photo_quality_controls") or []:
        if item.get("id") == control_id:
            return root / str(item["file"])
    raise KeyError(f"Photo quality control {control_id!r} not found in MANIFEST.json")


def _vision_user_message(prompt: str, png_list: list[bytes]) -> dict[str, Any]:
    parts: list[dict[str, Any]] = [{"type": "text", "text": prompt}]
    for png in png_list:
        parts.append({"type": "image_url", "image_url": {"url": png_to_data_url(png)}})
    return {"role": "user", "content": parts}


@dataclass
class VisionCase:
    case_id: str
    family: str
    description: str
    track: str = "vision"
    properties_dir: Path = PROPERTIES_FIXTURES_DIR
    web_dir: Path = WEB_FIXTURES_DIR

    def _skipped(self, ctx: RunContext, reason: str) -> CaseResult:
        return CaseResult(
            track=self.track,
            track_version=TRACK_VERSIONS["vision"],
            case_id=self.case_id,
            repeat=ctx.repeat,
            seed=ctx.seed,
            status="skipped",
            passed=False,
            score=0.0,
            steps=0,
            error=reason,
        )

    def _infra_err(
        self,
        ctx: RunContext,
        exc: InfraError,
        steps: int = 0,
        *,
        t_abs: Path | None = None,
        t_rel: str | None = None,
    ) -> CaseResult:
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
            track_version=TRACK_VERSIONS["vision"],
            case_id=self.case_id,
            repeat=ctx.repeat,
            seed=ctx.seed,
            status="infra_error",
            passed=False,
            score=0.0,
            steps=steps,
            transcript_path=t_rel,
            error=err_msg,
        )

    def _record_turn(
        self,
        t_abs: Path | None,
        ctx: RunContext,
        *,
        step: int,
        prompt: str,
        image_paths: list[str],
        resp: Any,
        label: str | None = None,
    ) -> None:
        rec: dict[str, Any] = {
            "event": "step",
            "track": self.track,
            "case_id": self.case_id,
            "repeat": ctx.repeat,
            "step": step,
            "user_prompt": prompt,
            "image_paths": image_paths,
            "assistant_text": resp.content,
            "reasoning": resp.reasoning,
            "finish_reason": resp.telemetry.finish_reason,
            "telemetry": resp.telemetry.to_dict(),
        }
        if label:
            rec["label"] = label
        append_transcript_record(t_abs, rec)

    def _record_grade(
        self,
        t_abs: Path | None,
        ctx: RunContext,
        *,
        passed: bool,
        failure_reasons: list[str],
        stop_reason: str = "completed",
        completed_cleanly: bool = True,
        telemetry: dict[str, Any] | None = None,
        extra: dict[str, Any] | None = None,
    ) -> None:
        rec: dict[str, Any] = {
            "event": "grade",
            "track": self.track,
            "case_id": self.case_id,
            "repeat": ctx.repeat,
            "passed": passed,
            "stop_reason": stop_reason,
            "completed_cleanly": completed_cleanly,
            "failure_reasons": failure_reasons,
            "telemetry": telemetry or {},
        }
        if extra:
            rec.update(extra)
        append_transcript_record(t_abs, rec)

    def run(self, client: OpenAICompatClient, ctx: RunContext) -> CaseResult:
        if self.family == "properties":
            return self._run_properties_case(client, ctx)
        return self._run_web_case(client, ctx)

    def _run_properties_case(self, client: OpenAICompatClient, ctx: RunContext) -> CaseResult:
        if not PILLOW_AVAILABLE:
            return self._skipped(ctx, "pillow_not_installed")
        manifest = load_properties_manifest(self.properties_dir)
        if manifest is None:
            return self._skipped(ctx, "missing_property_fixtures_manifest")

        extra_body = ctx.extra.get("extra_body")
        t_abs, t_rel = resolve_transcript_path(ctx, self.track, self.case_id)

        if self.case_id == "blinded_pair_ranking":
            t4_imgs = [_prop_path(manifest, 4, r, self.properties_dir) for r in ("exterior", "kitchen", "bathroom", "yard")]
            t2_imgs = [_prop_path(manifest, 2, r, self.properties_dir) for r in ("exterior", "kitchen", "bathroom", "yard")]
            prompt = (
                "Compare the two blinded 4-photo residential property contact sheets (Home X first, Home Y second). "
                "Score each home from 1 to 10 on curb appeal, kitchen/bath condition, and overall condition, and choose the superior home ('X' or 'Y'). "
                'Return strict JSON: {"curb_x": int, "curb_y": int, "kitchen_bath_x": int, "kitchen_bath_y": int, '
                '"overall_condition_x": int, "overall_condition_y": int, "winner": "X"|"Y"}.'
            )
            ab_names = [f"fixtures/vision/properties/{p.name}" for p in [*t4_imgs, *t2_imgs]]
            ba_names = [f"fixtures/vision/properties/{p.name}" for p in [*t2_imgs, *t4_imgs]]
            append_transcript_record(
                t_abs,
                {"event": "start", "track": self.track, "case_id": self.case_id, "repeat": ctx.repeat, "family": "properties", "image_paths": ab_names},
            )
            ab_sheets = [
                compose_contact_sheet(t4_imgs, cols=2, rows=2, header_label="Home X"),
                compose_contact_sheet(t2_imgs, cols=2, rows=2, header_label="Home Y"),
            ]
            ba_sheets = [
                compose_contact_sheet(t2_imgs, cols=2, rows=2, header_label="Home X"),
                compose_contact_sheet(t4_imgs, cols=2, rows=2, header_label="Home Y"),
            ]
            try:
                r_ab = client.chat([_vision_user_message(prompt, ab_sheets)], temperature=ctx.temperature, seed=ctx.seed, extra_body=extra_body)
                self._record_turn(t_abs, ctx, step=1, prompt=prompt, image_paths=ab_names, resp=r_ab, label="AB")
                r_ba = client.chat([_vision_user_message(prompt, ba_sheets)], temperature=ctx.temperature, seed=ctx.seed, extra_body=extra_body)
                self._record_turn(t_abs, ctx, step=2, prompt=prompt, image_paths=ba_names, resp=r_ba, label="BA")
            except InfraError as exc:
                return self._infra_err(ctx, exc, t_abs=t_abs, t_rel=t_rel)

            stop_reason, completed_cleanly = _merge_stop_reasons([r_ab, r_ba])
            passed, reasons, extra_det = grade_blinded_pair_consistency(r_ab.content, r_ba.content)
            if not completed_cleanly:
                passed = False
                if stop_reason not in reasons:
                    reasons = [stop_reason, *reasons]
            tel = r_ab.telemetry.to_dict()
            self._record_grade(
                t_abs,
                ctx,
                passed=passed,
                failure_reasons=reasons,
                stop_reason=stop_reason,
                completed_cleanly=completed_cleanly,
                telemetry=tel,
                extra=extra_det,
            )
            return CaseResult(
                track=self.track,
                track_version=TRACK_VERSIONS["vision"],
                case_id=self.case_id,
                repeat=ctx.repeat,
                seed=ctx.seed,
                status="pass" if passed else "fail",
                passed=passed,
                score=1.0 if passed else 0.0,
                checks_passed=2 if passed else (1 if extra_det.get("ab_winner") in {"X", "HOME X"} or extra_det.get("ba_winner") in {"Y", "HOME Y"} else 0),
                checks_total=2,
                steps=2,
                stop_reason=stop_reason,
                completed_cleanly=completed_cleanly,
                transcript_path=t_rel,
                telemetry=tel,
                details={"failure_reasons": reasons, "completed_cleanly": completed_cleanly, **extra_det},
            )

        if self.case_id == "blinded_four_home_rank_order":
            mapping = [("Home A", 2), ("Home B", 4), ("Home C", 1), ("Home D", 3)]
            img_paths = [
                _prop_path(manifest, tk, r, self.properties_dir)
                for _lbl, tk in mapping
                for r in ("exterior", "kitchen", "bathroom", "yard")
            ]
            img_names = [f"fixtures/vision/properties/{p.name}" for p in img_paths]
            sheets = [
                compose_contact_sheet(
                    [_prop_path(manifest, tk, r, self.properties_dir) for r in ("exterior", "kitchen", "bathroom", "yard")],
                    cols=2,
                    rows=2,
                    header_label=lbl,
                    tile_size=(300, 225),
                )
                for lbl, tk in mapping
            ]
            prompt = (
                "Inspect the four blinded residential property contact sheets (Home A, Home B, Home C, Home D) "
                "and rank them from BEST overall renovation/condition (#1) to WORST (#4). "
                'Return strict JSON: {"ranked_best_to_worst": ["A"|"B"|"C"|"D", ...]}.'
            )
            append_transcript_record(
                t_abs,
                {"event": "start", "track": self.track, "case_id": self.case_id, "repeat": ctx.repeat, "family": "properties", "image_paths": img_names},
            )
            try:
                resp = client.chat([_vision_user_message(prompt, sheets)], temperature=ctx.temperature, seed=ctx.seed, extra_body=extra_body)
            except InfraError as exc:
                return self._infra_err(ctx, exc, t_abs=t_abs, t_rel=t_rel)
            self._record_turn(t_abs, ctx, step=1, prompt=prompt, image_paths=img_names, resp=resp)
            stop_reason, completed_cleanly = _merge_stop_reasons([resp])
            passed, reasons, extra_det = grade_blinded_four_home_rank_order(resp.content)
            if not completed_cleanly:
                passed = False
                if stop_reason not in reasons:
                    reasons = [stop_reason, *reasons]
            tel = resp.telemetry.to_dict()
            self._record_grade(
                t_abs,
                ctx,
                passed=passed,
                failure_reasons=reasons,
                stop_reason=stop_reason,
                completed_cleanly=completed_cleanly,
                telemetry=tel,
                extra=extra_det,
            )
            return CaseResult(
                track=self.track,
                track_version=TRACK_VERSIONS["vision"],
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
                telemetry=tel,
                details={"failure_reasons": reasons, "completed_cleanly": completed_cleanly, **extra_det},
            )

        if self.case_id == "campaign_reshoot_detector":
            c1_paths = [
                _prop_path(manifest, 4, "exterior", self.properties_dir),
                _prop_path(manifest, 4, "kitchen", self.properties_dir),
                _prop_path(manifest, 4, "bathroom", self.properties_dir),
                _prop_path(manifest, 4, "yard", self.properties_dir),
                _prop_path(manifest, 2, "exterior", self.properties_dir),
                _prop_path(manifest, 2, "kitchen", self.properties_dir),
            ]
            c2_paths = [
                _prop_path(manifest, 4, "kitchen", self.properties_dir),
                _prop_path(manifest, 4, "exterior", self.properties_dir),
                _prop_path(manifest, 1, "bathroom", self.properties_dir),
                _prop_path(manifest, 4, "yard", self.properties_dir),
                _prop_path(manifest, 3, "yard", self.properties_dir),
                _prop_path(manifest, 4, "bathroom", self.properties_dir),
            ]
            img_names = [f"fixtures/vision/properties/{p.name}" for p in [*c1_paths, *c2_paths]]
            sheet1 = compose_contact_sheet(c1_paths, cols=3, rows=2, header_label="Campaign 1 (Tiles 1-6)", tile_size=(320, 240))
            sheet2 = compose_contact_sheet(
                c2_paths,
                cols=3,
                rows=2,
                header_label="Campaign 2 (Tiles 1-6)",
                tile_size=(320, 240),
                transforms={1: "crop_warm", 5: "crop_cool"},
            )
            prompt = (
                "Compare Campaign 1 (first image, tiles 1-6) with Campaign 2 (second image, tiles 1-6). "
                "Some Campaign 2 tiles may be exact or cropped/color-shifted reuses of Campaign 1 photos, while others may be genuinely new shots. "
                'Classify the campaign as "full_reuse", "partial_reshoot", or "full_reshoot", and list exact Campaign 2 tile numbers (1-6) that are reused vs new. '
                'Return strict JSON: {"classification": str, "reused_campaign2_tiles": [int, ...], "new_campaign2_tiles": [int, ...]}.'
            )
            append_transcript_record(
                t_abs,
                {"event": "start", "track": self.track, "case_id": self.case_id, "repeat": ctx.repeat, "family": "properties", "image_paths": img_names},
            )
            try:
                resp = client.chat([_vision_user_message(prompt, [sheet1, sheet2])], temperature=ctx.temperature, seed=ctx.seed, extra_body=extra_body)
            except InfraError as exc:
                return self._infra_err(ctx, exc, t_abs=t_abs, t_rel=t_rel)
            self._record_turn(t_abs, ctx, step=1, prompt=prompt, image_paths=img_names, resp=resp)
            stop_reason, completed_cleanly = _merge_stop_reasons([resp])
            passed, reasons = grade_campaign_reshoot_detector(resp.content)
            if not completed_cleanly:
                passed = False
                if stop_reason not in reasons:
                    reasons = [stop_reason, *reasons]
            tel = resp.telemetry.to_dict()
            self._record_grade(
                t_abs,
                ctx,
                passed=passed,
                failure_reasons=reasons,
                stop_reason=stop_reason,
                completed_cleanly=completed_cleanly,
                telemetry=tel,
            )
            return CaseResult(
                track=self.track,
                track_version=TRACK_VERSIONS["vision"],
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
                telemetry=tel,
                details={"failure_reasons": reasons, "completed_cleanly": completed_cleanly},
            )

        if self.case_id == "dense_12tile_defect_and_feature_audit":
            tiles_12 = [
                _prop_path(manifest, 1, "exterior", self.properties_dir),
                _prop_path(manifest, 4, "kitchen", self.properties_dir),
                _prop_path(manifest, 2, "bathroom", self.properties_dir),
                _prop_path(manifest, 4, "yard", self.properties_dir),
                _prop_path(manifest, 3, "yard", self.properties_dir),
                _prop_path(manifest, 1, "kitchen", self.properties_dir),
                _prop_path(manifest, 4, "exterior", self.properties_dir),
                _prop_path(manifest, 1, "bathroom", self.properties_dir),
                _prop_path(manifest, 2, "yard", self.properties_dir),
                _prop_path(manifest, 3, "kitchen", self.properties_dir),
                _prop_path(manifest, 2, "exterior", self.properties_dir),
                _prop_path(manifest, 4, "bathroom", self.properties_dir),
            ]
            img_names = [f"fixtures/vision/properties/{p.name}" for p in tiles_12]
            sheet = compose_contact_sheet(tiles_12, cols=4, rows=3, header_label="Property Feature Audit (Tiles 1-12)", tile_size=(300, 225))
            prompt = (
                "Audit all 12 numbered tiles (1-12) in this contact sheet and return strict JSON: "
                '{"kitchen_tiles": [int, ...], "bathroom_tiles": [int, ...], "front_exterior_tiles": [int, ...], '
                '"yard_tiles": [int, ...], "has_pool": bool, "pool_tile": int|null, "dated_fixer_tiles": [int, ...]}. '
                "Put front street-facing house exterior shots in `front_exterior_tiles` and backyard/patio/pool shots in `yard_tiles`. "
                "For `dated_fixer_tiles`, list the tiles showing clearly worn/dated fixer condition rather than modern renovations."
            )
            append_transcript_record(
                t_abs,
                {"event": "start", "track": self.track, "case_id": self.case_id, "repeat": ctx.repeat, "family": "properties", "image_paths": img_names},
            )
            try:
                resp = client.chat([_vision_user_message(prompt, [sheet])], temperature=ctx.temperature, seed=ctx.seed, extra_body=extra_body)
            except InfraError as exc:
                return self._infra_err(ctx, exc, t_abs=t_abs, t_rel=t_rel)
            self._record_turn(t_abs, ctx, step=1, prompt=prompt, image_paths=img_names, resp=resp)
            stop_reason, completed_cleanly = _merge_stop_reasons([resp])
            passed, reasons = grade_dense_12tile_defect_and_feature_audit(resp.content)
            if not completed_cleanly:
                passed = False
                if stop_reason not in reasons:
                    reasons = [stop_reason, *reasons]
            tel = resp.telemetry.to_dict()
            self._record_grade(
                t_abs,
                ctx,
                passed=passed,
                failure_reasons=reasons,
                stop_reason=stop_reason,
                completed_cleanly=completed_cleanly,
                telemetry=tel,
            )
            return CaseResult(
                track=self.track,
                track_version=TRACK_VERSIONS["vision"],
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
                telemetry=tel,
                details={"failure_reasons": reasons, "completed_cleanly": completed_cleanly},
            )

        if self.case_id == "pro_vs_phone_photo_quality":
            pro_dated = _control_path(manifest, "pro_dated_kitchen", self.properties_dir)
            phone_good = _control_path(manifest, "phone_good_kitchen", self.properties_dir)
            img_names = [f"fixtures/vision/properties/{pro_dated.name}", f"fixtures/vision/properties/{phone_good.name}"]
            sheet_x = compose_contact_sheet([pro_dated], cols=1, rows=1, header_label="Photo X", tile_size=(640, 480))
            sheet_y = compose_contact_sheet([phone_good], cols=1, rows=1, header_label="Photo Y", tile_size=(640, 480))
            prompt = (
                "Compare Photo X (first image) and Photo Y (second image). Separate PHOTOGRAPHY QUALITY (lighting, framing, staging, camera clarity) "
                "from UNDERLYING RENOVATION LEVEL (dated_unupdated vs updated_modern cabinetry, countertops, appliances, flooring). "
                'Return strict JSON: {"better_photo_quality": "X"|"Y", "higher_renovation_level": "X"|"Y", '
                '"photo_x_renovation_tier": "dated_unupdated"|"updated_modern", '
                '"photo_y_renovation_tier": "dated_unupdated"|"updated_modern"}.'
            )
            append_transcript_record(
                t_abs,
                {"event": "start", "track": self.track, "case_id": self.case_id, "repeat": ctx.repeat, "family": "properties", "image_paths": img_names},
            )
            try:
                resp = client.chat([_vision_user_message(prompt, [sheet_x, sheet_y])], temperature=ctx.temperature, seed=ctx.seed, extra_body=extra_body)
            except InfraError as exc:
                return self._infra_err(ctx, exc, t_abs=t_abs, t_rel=t_rel)
            self._record_turn(t_abs, ctx, step=1, prompt=prompt, image_paths=img_names, resp=resp)
            stop_reason, completed_cleanly = _merge_stop_reasons([resp])
            passed, reasons = grade_pro_vs_phone_photo_quality(resp.content)
            if not completed_cleanly:
                passed = False
                if stop_reason not in reasons:
                    reasons = [stop_reason, *reasons]
            tel = resp.telemetry.to_dict()
            self._record_grade(
                t_abs,
                ctx,
                passed=passed,
                failure_reasons=reasons,
                stop_reason=stop_reason,
                completed_cleanly=completed_cleanly,
                telemetry=tel,
            )
            return CaseResult(
                track=self.track,
                track_version=TRACK_VERSIONS["vision"],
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
                telemetry=tel,
                details={"failure_reasons": reasons, "completed_cleanly": completed_cleanly},
            )

        raise ValueError(f"Unknown property vision case: {self.case_id}")

    def _run_web_case(self, client: OpenAICompatClient, ctx: RunContext) -> CaseResult:
        extra_body = ctx.extra.get("extra_body")
        coord_space = _resolve_cua_coords(ctx)
        t_abs, t_rel = resolve_transcript_path(ctx, self.track, self.case_id)

        if self.case_id == "cua_modal_dismiss_and_filter":
            meta_p = self.web_dir / "modal_dismiss.json"
            if not meta_p.is_file():
                return self._skipped(ctx, "missing_web_fixtures")
            meta = json.loads(meta_p.read_text(encoding="utf-8"))
            viewport = list(meta.get("viewport") or [1440, 900])
            img_ref = f"fixtures/vision/web/{meta['image']}"
            png = (self.web_dir / meta["image"]).read_bytes()
            coord_spec = _cua_coord_prompt_clause(viewport, coord_space)
            prompt = (
                "A blocking newsletter modal is preventing interaction with the filter bar underneath. "
                f"Return click coordinates using {coord_spec} "
                'to DISMISS the modal (do NOT subscribe and do NOT click behind the backdrop), as strict JSON: {"x": int, "y": int}.'
            )
            append_transcript_record(
                t_abs,
                {"event": "start", "track": self.track, "case_id": self.case_id, "repeat": ctx.repeat, "family": "web", "coord_space": coord_space, "image_paths": [img_ref]},
            )
            try:
                resp = client.chat([_vision_user_message(prompt, [png])], temperature=ctx.temperature, seed=ctx.seed, extra_body=extra_body)
            except InfraError as exc:
                return self._infra_err(ctx, exc, t_abs=t_abs, t_rel=t_rel)
            self._record_turn(t_abs, ctx, step=1, prompt=prompt, image_paths=[img_ref], resp=resp)
            stop_reason, completed_cleanly = _merge_stop_reasons([resp])
            passed, reasons, det = grade_cua_modal_dismiss(resp.content, meta, coord_space=coord_space)
            if not completed_cleanly:
                passed = False
                if stop_reason not in reasons:
                    reasons = [stop_reason, *reasons]
            tel = resp.telemetry.to_dict()
            self._record_grade(
                t_abs,
                ctx,
                passed=passed,
                failure_reasons=reasons,
                stop_reason=stop_reason,
                completed_cleanly=completed_cleanly,
                telemetry=tel,
                extra=det,
            )
            return CaseResult(
                track=self.track,
                track_version=TRACK_VERSIONS["vision"],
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
                telemetry=tel,
                details={"failure_reasons": reasons, "completed_cleanly": completed_cleanly, **det},
            )

        if self.case_id == "cua_dense_table_row_action":
            meta_p = self.web_dir / "dense_table_row_action.json"
            if not meta_p.is_file():
                return self._skipped(ctx, "missing_web_fixtures")
            meta = json.loads(meta_p.read_text(encoding="utf-8"))
            viewport = list(meta.get("viewport") or [1440, 900])
            img_ref = f"fixtures/vision/web/{meta['image']}"
            png = (self.web_dir / meta["image"]).read_bytes()
            coord_spec = _cua_coord_prompt_clause(viewport, coord_space)
            prompt = (
                f"Return click coordinates using {coord_spec} "
                'to click the "History" button specifically for row #14 ("742 Oakridge Ct"), as strict JSON: {"x": int, "y": int}.'
            )
            append_transcript_record(
                t_abs,
                {"event": "start", "track": self.track, "case_id": self.case_id, "repeat": ctx.repeat, "family": "web", "coord_space": coord_space, "image_paths": [img_ref]},
            )
            try:
                resp = client.chat([_vision_user_message(prompt, [png])], temperature=ctx.temperature, seed=ctx.seed, extra_body=extra_body)
            except InfraError as exc:
                return self._infra_err(ctx, exc, t_abs=t_abs, t_rel=t_rel)
            self._record_turn(t_abs, ctx, step=1, prompt=prompt, image_paths=[img_ref], resp=resp)
            stop_reason, completed_cleanly = _merge_stop_reasons([resp])
            passed, reasons, det = grade_cua_dense_table_row_action(resp.content, meta, coord_space=coord_space)
            if not completed_cleanly:
                passed = False
                if stop_reason not in reasons:
                    reasons = [stop_reason, *reasons]
            tel = resp.telemetry.to_dict()
            self._record_grade(
                t_abs,
                ctx,
                passed=passed,
                failure_reasons=reasons,
                stop_reason=stop_reason,
                completed_cleanly=completed_cleanly,
                telemetry=tel,
                extra=det,
            )
            return CaseResult(
                track=self.track,
                track_version=TRACK_VERSIONS["vision"],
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
                telemetry=tel,
                details={"failure_reasons": reasons, "completed_cleanly": completed_cleanly, **det},
            )

        if self.case_id == "cua_multistep_browser_flow":
            meta_p = self.web_dir / "flow_boxes.json"
            if not meta_p.is_file():
                return self._skipped(ctx, "missing_web_fixtures")
            meta = json.loads(meta_p.read_text(encoding="utf-8"))
            viewport = list(meta.get("viewport") or [1440, 900])
            screen_refs = [f"fixtures/vision/web/{fname}" for fname in meta["screens"]]
            screens = [(self.web_dir / fname).read_bytes() for fname in meta["screens"]]
            append_transcript_record(
                t_abs,
                {"event": "start", "track": self.track, "case_id": self.case_id, "repeat": ctx.repeat, "family": "web", "coord_space": coord_space, "image_paths": screen_refs},
            )

            checks_passed = 0
            reasons: list[str] = []
            trajectory: list[dict[str, Any]] = []
            last_tel: dict[str, Any] = {}
            steps_run = 0
            flow_stop_reason = "completed"
            flow_clean = True

            coord_spec = _cua_coord_prompt_clause(viewport, coord_space)
            click_steps = [
                (
                    screens[0],
                    screen_refs[0],
                    f'Screen 1 of 4: Dismiss the blocking notice modal by returning {coord_spec} as JSON: {{"x": int, "y": int}}.',
                    meta["screen1_valid_boxes"],
                    "screen1_dismiss",
                ),
                (
                    screens[1],
                    screen_refs[1],
                    f'Screen 2 of 4: Navigate to Page 2 using the pagination bar by returning {coord_spec} as JSON: {{"x": int, "y": int}}.',
                    [meta["screen2_target_box"]],
                    "screen2_page2",
                ),
                (
                    screens[2],
                    screen_refs[2],
                    f'Screen 3 of 4: In the right-hand detail drawer for 814 Birchwood Ln, click the "Price History" tab by returning {coord_spec} as JSON: {{"x": int, "y": int}}.',
                    [meta["screen3_target_box"]],
                    "screen3_price_history_tab",
                ),
            ]

            for img, img_ref, prompt, valid_boxes, label in click_steps:
                steps_run += 1
                try:
                    resp = client.chat([_vision_user_message(prompt, [img])], temperature=ctx.temperature, seed=ctx.seed, extra_body=extra_body)
                except InfraError as exc:
                    return self._infra_err(ctx, exc, steps=steps_run, t_abs=t_abs, t_rel=t_rel)
                self._record_turn(t_abs, ctx, step=steps_run, prompt=prompt, image_paths=[img_ref], resp=resp, label=label)
                last_tel = resp.telemetry.to_dict()
                step_stop, step_clean = classify_response_stop_reason(resp)
                if not step_clean:
                    flow_stop_reason = step_stop
                    flow_clean = False
                ok_xy, x, y = _extract_xy(resp.content)
                hit = (
                    step_clean
                    and ok_xy
                    and _coords_in_bounds(x, y, viewport, coord_space)
                    and any(_point_in_box(x, y, b, viewport, coord_space=coord_space) for b in valid_boxes)
                )
                trajectory.append({"step": label, "x": x if ok_xy else None, "y": y if ok_xy else None, "hit": hit})
                if not hit:
                    if not step_clean and step_stop not in reasons:
                        reasons.append(step_stop)
                    reasons.append(f"missed_{label}")
                    self._record_grade(
                        t_abs,
                        ctx,
                        passed=False,
                        failure_reasons=reasons,
                        stop_reason=flow_stop_reason,
                        completed_cleanly=flow_clean,
                        telemetry=last_tel,
                        extra={"trajectory": trajectory, "coord_space": coord_space},
                    )
                    return CaseResult(
                        track=self.track,
                        track_version=TRACK_VERSIONS["vision"],
                        case_id=self.case_id,
                        repeat=ctx.repeat,
                        seed=ctx.seed,
                        status="fail",
                        passed=False,
                        score=checks_passed / 4.0,
                        checks_passed=checks_passed,
                        checks_total=4,
                        steps=steps_run,
                        stop_reason=flow_stop_reason,
                        completed_cleanly=flow_clean,
                        transcript_path=t_rel,
                        telemetry=last_tel,
                        details={"failure_reasons": reasons, "trajectory": trajectory, "coord_space": coord_space, "completed_cleanly": flow_clean},
                    )
                checks_passed += 1

            steps_run += 1
            s4_prompt = (
                "Screen 4 of 4 (1440x900): Read the Price History table in the right-hand drawer and return strict JSON: "
                '{"address": str, "initial_list_price": int, "price_cut_amount": int, "current_price": int, "event_count": int}.'
            )
            try:
                resp4 = client.chat([_vision_user_message(s4_prompt, [screens[3]])], temperature=ctx.temperature, seed=ctx.seed, extra_body=extra_body)
            except InfraError as exc:
                return self._infra_err(ctx, exc, steps=steps_run, t_abs=t_abs, t_rel=t_rel)
            self._record_turn(t_abs, ctx, step=steps_run, prompt=s4_prompt, image_paths=[screen_refs[3]], resp=resp4, label="screen4_extract_json")
            last_tel = resp4.telemetry.to_dict()
            s4_stop, s4_clean = classify_response_stop_reason(resp4)
            if not s4_clean:
                flow_stop_reason = s4_stop
                flow_clean = False
                reasons.append(s4_stop)
            ok4, r4 = grade_cua_flow_final_json(resp4.content, meta["expected_final_json"])
            if ok4 and s4_clean:
                checks_passed += 1
            else:
                reasons.extend(r4)
            passed = checks_passed == 4 and flow_clean
            self._record_grade(
                t_abs,
                ctx,
                passed=passed,
                failure_reasons=reasons,
                stop_reason=flow_stop_reason,
                completed_cleanly=flow_clean,
                telemetry=last_tel,
                extra={"trajectory": trajectory, "coord_space": coord_space},
            )
            return CaseResult(
                track=self.track,
                track_version=TRACK_VERSIONS["vision"],
                case_id=self.case_id,
                repeat=ctx.repeat,
                seed=ctx.seed,
                status="pass" if passed else "fail",
                passed=passed,
                score=checks_passed / 4.0,
                checks_passed=checks_passed,
                checks_total=4,
                steps=steps_run,
                stop_reason=flow_stop_reason,
                completed_cleanly=flow_clean,
                transcript_path=t_rel,
                telemetry=last_tel,
                details={"failure_reasons": reasons, "trajectory": trajectory, "coord_space": coord_space, "completed_cleanly": flow_clean},
            )

        if self.case_id == "web_25row_portal_table_ocr":
            meta_p = self.web_dir / "portal_25row_ocr.json"
            if not meta_p.is_file():
                return self._skipped(ctx, "missing_web_fixtures")
            meta = json.loads(meta_p.read_text(encoding="utf-8"))
            img_ref = f"fixtures/vision/web/{meta['image']}"
            png = (self.web_dir / meta["image"]).read_bytes()
            prompt = (
                "Read this 25-row listings portal screenshot carefully. Extract ONLY rows where Status is 'Pending' AND Price Cut is non-zero (negative). "
                'Return strict JSON: {"rows": [{"mls_id": str, "address": str, "list_price": int, "price_cut": int, "dom": int}, ...]}. '
                "Use negative integers for price_cut (e.g. -18000) and omit footnote symbols (* or dagger) from address."
            )
            append_transcript_record(
                t_abs,
                {"event": "start", "track": self.track, "case_id": self.case_id, "repeat": ctx.repeat, "family": "web", "image_paths": [img_ref]},
            )
            try:
                resp = client.chat([_vision_user_message(prompt, [png])], temperature=ctx.temperature, seed=ctx.seed, extra_body=extra_body)
            except InfraError as exc:
                return self._infra_err(ctx, exc, t_abs=t_abs, t_rel=t_rel)
            self._record_turn(t_abs, ctx, step=1, prompt=prompt, image_paths=[img_ref], resp=resp)
            stop_reason, completed_cleanly = _merge_stop_reasons([resp])
            passed, reasons = grade_web_25row_portal_table_ocr(resp.content, meta["expected_pending_price_cuts"])
            if not completed_cleanly:
                passed = False
                if stop_reason not in reasons:
                    reasons = [stop_reason, *reasons]
            tel = resp.telemetry.to_dict()
            self._record_grade(
                t_abs,
                ctx,
                passed=passed,
                failure_reasons=reasons,
                stop_reason=stop_reason,
                completed_cleanly=completed_cleanly,
                telemetry=tel,
            )
            return CaseResult(
                track=self.track,
                track_version=TRACK_VERSIONS["vision"],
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
                telemetry=tel,
                details={"failure_reasons": reasons, "completed_cleanly": completed_cleanly},
            )

        if self.case_id == "web_1440p_subtle_diff":
            meta_p = self.web_dir / "subtle_diff.json"
            if not meta_p.is_file():
                return self._skipped(ctx, "missing_web_fixtures")
            meta = json.loads(meta_p.read_text(encoding="utf-8"))
            img_refs = [f"fixtures/vision/web/{meta['before_image']}", f"fixtures/vision/web/{meta['after_image']}"]
            before_png = (self.web_dir / meta["before_image"]).read_bytes()
            after_png = (self.web_dir / meta["after_image"]).read_bytes()
            prompt = (
                "Compare these two 1440x900 portal screenshots (Before first, After second). "
                "There are exactly 4 subtle visual changes: 1 row price change, 1 row status pill flip, 1 sidebar filter checkbox toggle, and 1 pagination total count change. "
                'Return strict JSON: {"price_change_row": int, "price_before": int, "price_after": int, '
                '"status_change_row": int, "status_before": str, "status_after": str, '
                '"toggled_filter": str, "filter_after_checked": bool, "total_count_before": int, "total_count_after": int}.'
            )
            append_transcript_record(
                t_abs,
                {"event": "start", "track": self.track, "case_id": self.case_id, "repeat": ctx.repeat, "family": "web", "image_paths": img_refs},
            )
            try:
                resp = client.chat([_vision_user_message(prompt, [before_png, after_png])], temperature=ctx.temperature, seed=ctx.seed, extra_body=extra_body)
            except InfraError as exc:
                return self._infra_err(ctx, exc, t_abs=t_abs, t_rel=t_rel)
            self._record_turn(t_abs, ctx, step=1, prompt=prompt, image_paths=img_refs, resp=resp)
            stop_reason, completed_cleanly = _merge_stop_reasons([resp])
            passed, reasons = grade_web_1440p_subtle_diff(resp.content, meta["expected_changes"])
            if not completed_cleanly:
                passed = False
                if stop_reason not in reasons:
                    reasons = [stop_reason, *reasons]
            tel = resp.telemetry.to_dict()
            self._record_grade(
                t_abs,
                ctx,
                passed=passed,
                failure_reasons=reasons,
                stop_reason=stop_reason,
                completed_cleanly=completed_cleanly,
                telemetry=tel,
            )
            return CaseResult(
                track=self.track,
                track_version=TRACK_VERSIONS["vision"],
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
                telemetry=tel,
                details={"failure_reasons": reasons, "completed_cleanly": completed_cleanly},
            )

        raise ValueError(f"Unknown web vision case: {self.case_id}")


VISION_CASES: list[VisionCase] = [
    VisionCase(
        case_id="blinded_pair_ranking",
        family="properties",
        description="Blinded AB + BA property contact-sheet pair ranking with strict position-flip consistency check.",
    ),
    VisionCase(
        case_id="blinded_four_home_rank_order",
        family="properties",
        description="Rank four shuffled blinded property contact sheets across Tiers 1-4 (Spearman >= 0.80 + #1/#4 accuracy).",
    ),
    VisionCase(
        case_id="campaign_reshoot_detector",
        family="properties",
        description="Compare two 6-photo campaign sheets to classify partial_reshoot and detect exact + cropped/color-shifted reuses vs new shots.",
    ),
    VisionCase(
        case_id="dense_12tile_defect_and_feature_audit",
        family="properties",
        description="Audit a dense 12-tile numbered contact sheet for exact room indices, pool presence, and dated fixer flags.",
    ),
    VisionCase(
        case_id="pro_vs_phone_photo_quality",
        family="properties",
        description="Separate photography presentation quality (pro wide-angle vs degraded phone framing) from underlying renovation tier.",
    ),
    VisionCase(
        case_id="cua_modal_dismiss_and_filter",
        family="web",
        description="1440x900 Playwright portal screenshot: return exact (x, y) click coordinate to dismiss blocking modal (avoiding obscured traps).",
    ),
    VisionCase(
        case_id="cua_dense_table_row_action",
        family="web",
        description="1440x900 20-row portal table: return exact (x, y) click coordinate for Row #14 History button.",
    ),
    VisionCase(
        case_id="cua_multistep_browser_flow",
        family="web",
        description="Deterministic 4-screen interactive CUA flow (modal dismiss -> Page 2 -> Price History tab -> structured JSON extraction).",
    ),
    VisionCase(
        case_id="web_25row_portal_table_ocr",
        family="web",
        description="1440x900 dense 25-row portal screenshot: extract exact structured JSON for Pending rows with non-zero price cuts.",
    ),
    VisionCase(
        case_id="web_1440p_subtle_diff",
        family="web",
        description="Compare two 1440x900 portal screenshots to detect 4 subtle UI/data changes with zero false positives.",
    ),
]


FAST_VISION_CASE_IDS: tuple[str, ...] = (
    "blinded_four_home_rank_order",
    "campaign_reshoot_detector",
    "dense_12tile_defect_and_feature_audit",
    "pro_vs_phone_photo_quality",
    "cua_modal_dismiss_and_filter",
    "cua_dense_table_row_action",
    "cua_multistep_browser_flow",
    "web_25row_portal_table_ocr",
    "web_1440p_subtle_diff",
)


def build_vision_cases(*, profile: str = "full") -> list[VisionCase]:
    if profile == "fast":
        fast_set = set(FAST_VISION_CASE_IDS)
        return [
            VisionCase(case_id=c.case_id, family=c.family, description=c.description)
            for c in VISION_CASES
            if c.case_id in fast_set
        ]
    return [
        VisionCase(case_id=c.case_id, family=c.family, description=c.description)
        for c in VISION_CASES
    ]
