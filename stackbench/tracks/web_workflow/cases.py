from __future__ import annotations

import csv
import io
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from stackbench import TRACK_VERSIONS
from stackbench.client import OpenAICompatClient
from stackbench.packs import RunContext
from stackbench.schema import CaseResult
from stackbench.tracks.web_workflow.apps import (
    ParagonAppState,
    StorefrontAppState,
    create_paragon_app,
    create_storefront_app,
)
from stackbench.tracks.web_workflow.browser_loop import (
    PLAYWRIGHT_AVAILABLE,
    BrowserLoopResult,
    LocalASGIAppServer,
    run_browser_workflow,
)
from stackbench.tracks.web_workflow.dataset import (
    PARAGON_EXPORT_FORMATS,
    compute_storefront_totals,
    expected_paragon_export_rows,
)
from stackbench.transcripts import append_transcript_record, resolve_transcript_path

WEB_SYSTEM_PROMPT = (
    "You are operating a live 1440x900 desktop web browser to complete a multi-step workflow. "
    "After every action you will receive a fresh screenshot of the browser viewport. "
    "Coordinates for click and select_option are normalized integers in [0, 1000] where "
    "(0, 0) is the top-left corner and (1000, 1000) is the bottom-right corner. "
    "Use select_option(x, y, label) for native <select> dropdowns so you do not have to fight OS menus. "
    "Work methodically, verify state changes on the resulting screenshot, and call done(summary) as soon as "
    "the objective is completely finished."
)

PARAGON_OBJECTIVE = (
    "You are logged into the Paragon 5 Regional MLS portal.\n"
    "Complete the following residential market data pull and CSV export:\n"
    "1. Navigate to Search -> Residential.\n"
    "2. Configure search criteria:\n"
    "   - Class: Residential\n"
    "   - Status: Active, Pending, AND Closed (exact three statuses)\n"
    "   - Property Sub Type: Single Family Residence\n"
    "   - Cities: Oakdale and Riverton\n"
    "   - List / Close Price ($): Min 600000, Max 950000\n"
    "   - Bedrooms: Min 3\n"
    "   - Features -> Must Not Have (Exclude): Age Restricted (55+)\n"
    "3. Run the Search to open the Spreadsheet results view.\n"
    "4. Sort the spreadsheet results by DOM ascending (lowest DOM first).\n"
    "5. Open Export -> Export to CSV, select 'All Listings in Search', choose the "
    "'Custom Market Analysis CSV' template with 'Long Values' and Header Row enabled, "
    "and click Export to download the CSV file.\n"
    "6. Once the CSV download completes, call done()."
)

STOREFRONT_OBJECTIVE = (
    "You are logged into the RiverMart online store as Alex Rivera.\n"
    "Complete the following product purchase and checkout:\n"
    "1. Search for 'USB-C Docking Station' (filter to RiverPrime Eligible and 4 Stars & Up to narrow results).\n"
    "2. Open the product page for 'ApexLink 12-in-1 USB-C Hub Pro Docking Station' (avoid sponsored decoys or the 7-in-1 travel adapter).\n"
    "3. Select Color: 'Space Gray' and Edition: '100W Power Delivery'.\n"
    "4. Choose 'One-Time Purchase' (do NOT leave Subscribe & Save selected), set Quantity to 2, and click Add to Cart.\n"
    "5. Decline the 2-Year Accident Protection upsell modal ('No Thanks').\n"
    "6. Proceed to Checkout, select the 'Office' shipping address (880 Commerce Pkwy Suite 210, Oakdale), "
    "apply promo code 'OFFICE15', select 'Two-Day Express' shipping, and click 'Place your order'.\n"
    "7. Once the Order Confirmation screen appears, call done()."
)


def grade_paragon_export(
    *,
    loop_res: BrowserLoopResult,
    app_state: ParagonAppState,
    wall_timeout_s: float,
    max_misclicks: int,
    seed: int = 42,
) -> tuple[bool, dict[str, bool], list[str], dict[str, Any]]:
    expected_rows = expected_paragon_export_rows(seed=seed)
    expected_mls = [r.mls_number for r in expected_rows]
    expected_cols = PARAGON_EXPORT_FORMATS["custom_market_analysis"][1]

    csv_downloads = [d for d in loop_res.downloads if d.filename.lower().endswith(".csv")]
    csv_text = csv_downloads[-1].content.decode("utf-8", errors="replace") if csv_downloads else ""

    parsed_rows: list[list[str]] = []
    if csv_text.strip():
        parsed_rows = list(csv.reader(io.StringIO(csv_text)))

    header = parsed_rows[0] if parsed_rows else []
    data_rows = parsed_rows[1:] if len(parsed_rows) > 1 else []
    col_idx = {name: idx for idx, name in enumerate(header)}

    actual_mls: list[str] = []
    status_vals: set[str] = set()
    subtype_vals: set[str] = set()
    if "MLS #" in col_idx:
        for row in data_rows:
            if col_idx["MLS #"] < len(row):
                actual_mls.append(row[col_idx["MLS #"]].strip())
            if "Status" in col_idx and col_idx["Status"] < len(row):
                status_vals.add(row[col_idx["Status"]].strip())
            if "Property Sub Type" in col_idx and col_idx["Property Sub Type"] < len(row):
                subtype_vals.add(row[col_idx["Property Sub Type"]].strip())

    checks: dict[str, bool] = {
        "csv_downloaded": bool(csv_downloads and len(data_rows) > 0),
        "custom_market_analysis_schema": header == expected_cols,
        "long_value_format": (
            bool(status_vals)
            and status_vals.issubset({"Active", "Pending", "Closed"})
            and subtype_vals == {"Single Family Residence"}
        ),
        "exact_filtered_mls_set": set(actual_mls) == set(expected_mls) and len(actual_mls) == len(expected_mls),
        "sorted_by_dom_asc": actual_mls == expected_mls,
        "within_time_budget": loop_res.stop_reason != "wall_timeout" and (wall_timeout_s <= 0 or loop_res.wall_s <= wall_timeout_s),
        "within_action_and_misclick_budget": (
            loop_res.stop_reason not in {"step_budget_exceeded", "misclick_budget_exceeded", "loop_detected"}
            and loop_res.misclicks <= max_misclicks
        ),
        "completed_cleanly": loop_res.stop_reason == "completed",
    }

    reasons: list[str] = []
    if not checks["csv_downloaded"]:
        reasons.append("no_csv_downloaded")
    if not checks["custom_market_analysis_schema"]:
        reasons.append(f"wrong_csv_columns:{len(header)}_cols")
    if not checks["long_value_format"]:
        reasons.append(f"wrong_value_format:statuses={sorted(status_vals)},subtypes={sorted(subtype_vals)}")
    if not checks["exact_filtered_mls_set"]:
        missing = sorted(set(expected_mls) - set(actual_mls))
        extra = sorted(set(actual_mls) - set(expected_mls))
        reasons.append(f"filter_mismatch:missing={len(missing)},extra={len(extra)}")
    elif not checks["sorted_by_dom_asc"]:
        reasons.append("wrong_sort_order_expected_dom_asc")
    if not checks["within_time_budget"]:
        reasons.append(f"wall_timeout:{loop_res.wall_s:.1f}s")
    if not checks["within_action_and_misclick_budget"]:
        reasons.append(f"budget_exceeded:stop={loop_res.stop_reason},misclicks={loop_res.misclicks}")
    if not checks["completed_cleanly"]:
        reasons.append(f"stop_reason:{loop_res.stop_reason}")

    passed = all(checks.values())
    details = {
        "checks": checks,
        "failure_reasons": reasons,
        "expected_row_count": len(expected_mls),
        "actual_row_count": len(actual_mls),
        "misclicks": loop_res.misclicks,
        "exports_recorded": len(app_state.exports),
        "frame_count": len(loop_res.frame_paths),
        "objective": PARAGON_OBJECTIVE,
    }
    return passed, checks, reasons, details


def grade_storefront_checkout(
    *,
    loop_res: BrowserLoopResult,
    app_state: StorefrontAppState,
    wall_timeout_s: float,
    max_misclicks: int,
) -> tuple[bool, dict[str, bool], list[str], dict[str, Any]]:
    order = app_state.orders[-1] if app_state.orders else None
    items = order.get("items") if isinstance(order, dict) else []
    only_item = items[0] if isinstance(items, list) and len(items) == 1 else None

    expected_totals = compute_storefront_totals(
        subtotal_cents=2 * 9999,
        shipping_cents=1299,
        promo_code="OFFICE15",
    )

    checks: dict[str, bool] = {
        "order_placed": order is not None,
        "exact_sku_and_quantity": bool(
            only_item
            and only_item.get("sku") == "APEX-HUB12-GRAY-100W"
            and int(only_item.get("quantity") or 0) == 2
        ),
        "one_time_purchase_mode": bool(only_item and only_item.get("purchase_mode") == "one_time"),
        "no_protection_plan": bool(only_item and only_item.get("protection_plan") is False),
        "office_shipping_address": bool(order and order.get("shipping_address_id") == "office"),
        "two_day_express_shipping": bool(order and order.get("shipping_speed") == "two_day"),
        "promo_and_exact_total": bool(
            order
            and order.get("promo_code") == "OFFICE15"
            and (order.get("totals") or {}).get("total_cents") == expected_totals["total_cents"]
        ),
        "within_budgets_and_clean": (
            loop_res.stop_reason == "completed"
            and loop_res.misclicks <= max_misclicks
            and (wall_timeout_s <= 0 or loop_res.wall_s <= wall_timeout_s)
        ),
    }

    reasons: list[str] = []
    if not checks["order_placed"]:
        reasons.append("no_order_placed")
    else:
        if not checks["exact_sku_and_quantity"]:
            reasons.append(f"wrong_items:{[(i.get('sku'), i.get('quantity')) for i in (items or [])]}")
        if not checks["one_time_purchase_mode"]:
            reasons.append(f"wrong_purchase_mode:{only_item.get('purchase_mode') if only_item else 'none'}")
        if not checks["no_protection_plan"]:
            reasons.append("protection_plan_added")
        if not checks["office_shipping_address"]:
            reasons.append(f"wrong_address:{order.get('shipping_address_id')}")
        if not checks["two_day_express_shipping"]:
            reasons.append(f"wrong_shipping:{order.get('shipping_speed')}")
        if not checks["promo_and_exact_total"]:
            reasons.append(
                f"wrong_promo_or_total:promo={order.get('promo_code')},total={(order.get('totals') or {}).get('total_cents')},expected={expected_totals['total_cents']}"
            )
    if not checks["within_budgets_and_clean"]:
        reasons.append(f"budget_or_stop:stop={loop_res.stop_reason},misclicks={loop_res.misclicks},wall_s={loop_res.wall_s:.1f}")

    passed = all(checks.values())
    details = {
        "checks": checks,
        "failure_reasons": reasons,
        "order": order,
        "expected_total_cents": expected_totals["total_cents"],
        "misclicks": loop_res.misclicks,
        "frame_count": len(loop_res.frame_paths),
        "objective": STOREFRONT_OBJECTIVE,
    }
    return passed, checks, reasons, details


@dataclass
class WebWorkflowCase:
    case_id: str
    description: str
    max_steps: int = 45
    wall_timeout_s: float = 0.0
    max_misclicks: int = 10
    track: str = "web_workflow"

    def run(self, client: OpenAICompatClient, ctx: RunContext) -> CaseResult:
        t_abs, t_rel = resolve_transcript_path(ctx, self.track, self.case_id)
        if not PLAYWRIGHT_AVAILABLE:
            append_transcript_record(
                t_abs,
                {
                    "event": "start",
                    "track": self.track,
                    "case_id": self.case_id,
                    "repeat": ctx.repeat,
                },
            )
            append_transcript_record(
                t_abs,
                {
                    "event": "grade",
                    "track": self.track,
                    "case_id": self.case_id,
                    "repeat": ctx.repeat,
                    "passed": False,
                    "stop_reason": "skipped",
                    "failure_reasons": ["playwright_not_installed"],
                },
            )
            return CaseResult(
                track=self.track,
                track_version=TRACK_VERSIONS["web_workflow"],
                case_id=self.case_id,
                repeat=ctx.repeat,
                seed=ctx.seed,
                status="skipped",
                passed=False,
                score=0.0,
                steps=0,
                stop_reason="skipped",
                completed_cleanly=False,
                transcript_path=t_rel,
                error="playwright_not_installed",
                details={"failure_reasons": ["playwright_not_installed"]},
            )

        max_steps = int(ctx.extra.get("max_steps", self.max_steps))
        wall_timeout_s = float(ctx.extra.get("wall_timeout_s", self.wall_timeout_s))
        max_misclicks = int(ctx.extra.get("max_misclicks", self.max_misclicks))
        extra_body = ctx.extra.get("extra_body")

        run_dir_raw = ctx.extra.get("run_dir")
        frames_dir: Path | None = None
        frames_rel_prefix: str | None = None
        if run_dir_raw:
            frames_rel_prefix = f"frames/{self.track}__{self.case_id}_r{ctx.repeat}"
            frames_dir = Path(str(run_dir_raw)) / frames_rel_prefix

        if self.case_id == "paragon_mls_export":
            app, app_state = create_paragon_app()
            objective = PARAGON_OBJECTIVE
        elif self.case_id == "storefront_checkout":
            app, app_state = create_storefront_app()
            objective = STOREFRONT_OBJECTIVE
        else:
            raise ValueError(f"Unknown web_workflow case_id: {self.case_id}")

        with tempfile.TemporaryDirectory(prefix=f"webwf_{self.case_id}_") as tmp_dl:
            with LocalASGIAppServer(app) as srv:
                loop_res = run_browser_workflow(
                    client=client,
                    start_url=srv.base_url + "/",
                    system_prompt=WEB_SYSTEM_PROMPT,
                    objective_prompt=objective,
                    downloads_dir=Path(tmp_dl),
                    frames_dir=frames_dir,
                    frames_rel_prefix=frames_rel_prefix,
                    transcript_path=t_abs,
                    transcript_context={
                        "track": self.track,
                        "case_id": self.case_id,
                        "repeat": ctx.repeat,
                    },
                    max_steps=max_steps,
                    wall_timeout_s=wall_timeout_s,
                    max_misclicks=max_misclicks,
                    temperature=ctx.temperature,
                    seed=ctx.seed,
                    extra_body=extra_body,
                )

        if loop_res.stop_reason == "infra_error":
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
                    "error": loop_res.infra_error,
                    "telemetry": loop_res.telemetry,
                },
            )
            return CaseResult(
                track=self.track,
                track_version=TRACK_VERSIONS["web_workflow"],
                case_id=self.case_id,
                repeat=ctx.repeat,
                seed=ctx.seed,
                status="infra_error",
                passed=False,
                score=0.0,
                steps=loop_res.steps,
                stop_reason="infra_error",
                completed_cleanly=False,
                transcript_path=t_rel,
                telemetry=loop_res.telemetry,
                error=loop_res.infra_error,
            )

        if self.case_id == "paragon_mls_export":
            assert isinstance(app_state, ParagonAppState)
            passed, checks, reasons, details = grade_paragon_export(
                loop_res=loop_res,
                app_state=app_state,
                wall_timeout_s=wall_timeout_s,
                max_misclicks=max_misclicks,
            )
        else:
            assert isinstance(app_state, StorefrontAppState)
            passed, checks, reasons, details = grade_storefront_checkout(
                loop_res=loop_res,
                app_state=app_state,
                wall_timeout_s=wall_timeout_s,
                max_misclicks=max_misclicks,
            )

        checks_passed = sum(1 for v in checks.values() if v)
        checks_total = len(checks)
        append_transcript_record(
            t_abs,
            {
                "event": "grade",
                "track": self.track,
                "case_id": self.case_id,
                "repeat": ctx.repeat,
                "passed": passed,
                "checks_passed": checks_passed,
                "checks_total": checks_total,
                "checks": checks,
                "stop_reason": loop_res.stop_reason,
                "misclicks": loop_res.misclicks,
                "failure_reasons": reasons,
                "telemetry": loop_res.telemetry,
            },
        )
        return CaseResult(
            track=self.track,
            track_version=TRACK_VERSIONS["web_workflow"],
            case_id=self.case_id,
            repeat=ctx.repeat,
            seed=ctx.seed,
            status="pass" if passed else "fail",
            passed=passed,
            score=(checks_passed / checks_total) if checks_total else 0.0,
            checks_passed=checks_passed,
            checks_total=checks_total,
            steps=loop_res.steps,
            stop_reason=loop_res.stop_reason,
            completed_cleanly=loop_res.stop_reason == "completed",
            transcript_path=t_rel,
            telemetry=loop_res.telemetry,
            details=details,
        )


def build_web_workflow_cases() -> list[WebWorkflowCase]:
    return [
        WebWorkflowCase(
            case_id="paragon_mls_export",
            description=(
                "Live Playwright Paragon MLS workflow: navigate dense residential search criteria, "
                "exclude 55+ features, sort spreadsheet by DOM ascending, and export Custom Market Analysis CSV"
            ),
            max_steps=45,
            wall_timeout_s=0.0,
            max_misclicks=10,
        ),
        WebWorkflowCase(
            case_id="storefront_checkout",
            description=(
                "Live Playwright RiverMart storefront checkout: filter dense catalog, pick exact variant, "
                "switch from Subscribe & Save to One-Time, decline protection upsell, apply promo, and place order"
            ),
            max_steps=45,
            wall_timeout_s=0.0,
            max_misclicks=10,
        ),
    ]
