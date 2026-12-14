from __future__ import annotations

import json

from stackbench.tracks.structured.cases import (
    STRUCTURED_CASE_SPECS,
    _compute_unit_ledger_truth,
    grade_calendar_business_day_dst_matrix,
    grade_complex_incident_timeline,
    grade_conflicting_contract_clauses,
    grade_dirty_25row_export_audit,
    grade_hierarchical_diff_patch_json,
    grade_longform_data_grounded_brief,
    grade_multi_constraint_resource_schedule,
    grade_multi_email_quote_revisions,
    grade_multi_source_contact_dossier,
    grade_negative_null_abstention_dense,
    grade_strict_json_array_repair,
    grade_synthetic_reso_remark_extraction,
    grade_table_citation_sign_verifier,
    grade_unit_and_currency_reconciliation,
)


def test_structured_has_14_cases() -> None:
    assert len(STRUCTURED_CASE_SPECS) == 14


def test_structured_graders_all_14_good_and_bad() -> None:
    # 1. multi_source_contact_dossier
    good_1 = json.dumps(
        {
            "full_name": "Jordan Alvarez",
            "fields": {
                "email": {"value": "jordan.alvarez@pinecrest-buyer.example", "source": "web_form"},
                "phone_e164": {"value": "+15550192834", "source": "sms_2"},
                "preferred_city": {"value": "Pinecrest", "source": "web_form"},
                "budget_max_usd": {"value": 875000, "source": "call_transcript"},
                "target_close_date": {"value": "2026-07-15", "source": "email_3"},
                "preapproval_lender": {"value": "Pacific Crest Credit Union", "source": "email_1"},
                "current_home_to_sell": {"value": None, "source": None},
                "hoa_max_monthly": {"value": None, "source": None},
                "attorney_name": {"value": None, "source": None},
                "inspection_waived": {"value": None, "source": None},
                "relocation_employer": {"value": None, "source": None},
            },
        }
    )
    bad_1 = good_1.replace('"attorney_name": {"value": null', '"attorney_name": {"value": "Maria Gomez"')
    assert grade_multi_source_contact_dossier(good_1)[0] is True
    assert grade_multi_source_contact_dossier(bad_1)[0] is False

    # 2. synthetic_reso_remark_extraction
    good_2 = json.dumps(
        {
            "listings": {
                "L-01": {"has_hoa": False, "has_permitted_adu": False, "kitchen_recent_remodel_2020_plus": False, "solar_status": "leased", "has_pool": False},
                "L-02": {"has_hoa": True, "has_permitted_adu": True, "kitchen_recent_remodel_2020_plus": True, "solar_status": "owned", "has_pool": True},
                "L-03": {"has_hoa": True, "has_permitted_adu": False, "kitchen_recent_remodel_2020_plus": False, "solar_status": "none", "has_pool": False},
                "L-04": {"has_hoa": False, "has_permitted_adu": False, "kitchen_recent_remodel_2020_plus": True, "solar_status": "owned", "has_pool": False},
                "L-05": {"has_hoa": True, "has_permitted_adu": True, "kitchen_recent_remodel_2020_plus": False, "solar_status": "leased", "has_pool": True},
                "L-06": {"has_hoa": False, "has_permitted_adu": True, "kitchen_recent_remodel_2020_plus": True, "solar_status": "none", "has_pool": False},
            }
        }
    )
    bad_2 = good_2.replace('"L-01": {"has_hoa": false, "has_permitted_adu": false', '"L-01": {"has_hoa": false, "has_permitted_adu": true')
    assert grade_synthetic_reso_remark_extraction(good_2)[0] is True
    assert grade_synthetic_reso_remark_extraction(bad_2)[0] is False

    # 3. longform_data_grounded_brief (250-400 words)
    good_3 = (
        "Residential closing activity across the five reporting districts reached 281 closed sales in March 2026, "
        "reflecting broader spring transaction volume after slower midwinter pacing. "
        "Pricing performance diverged sharply between coastal and inland submarkets over the six month reporting window from October 2025 through March 2026. "
        "Harborview recorded the highest March 2026 median close price at $892,000, advancing 3.5% year over year while holding active inventory near 96 listings. "
        "Oakdale posted steady performance with 61 closed sales at a $618,000 median close price and 17 median days on market, supported by 124 active listings at month end. "
        "Pinecrest moved fastest among all five areas, posting a median of 14 days on market in March 2026 alongside 72 closed sales and a $755,000 median close price, up 2.4% from the prior year. "
        "By contrast, inland districts experienced persistent price softening across the same six month stretch. "
        "Westbrook recorded the sharpest year over year decline in March 2026 at -4.8%, with its median close price slipping from $698,000 in October 2025 to $672,000 in March 2026 while median marketing time stayed high at 39 days across 34 closed transactions. "
        "Riverton saw the largest six month inventory buildup of any district, expanding from 140 active listings in October 2025 to 182 active listings in March 2026, a gain of 42 units. "
        "Riverton closed 68 homes in March at a $534,000 median price, down -3.1% year over year with 31 median days on market. "
        "Taken together, the figures point to firm pricing and quick absorption in Harborview and Pinecrest alongside growing supply and measurable discounts in Riverton and Westbrook. "
        "Buyers comparing districts faced a $358,000 median price spread between Harborview and Riverton in March, while marketing times ranged from 14 days in Pinecrest to 39 days in Westbrook across the metro."
    )
    bad_3_sign = good_3.replace("-4.8%", "+4.8%")
    bad_3_dash = good_3.replace(", reflecting", " \u2014 reflecting")
    good_3_borderline = " ".join(good_3.split()[:235])
    bad_3_stub = (
        "Harborview $892,000 +3.5%. Westbrook -4.8%. Pinecrest 14 days. "
        "Riverton inventory rose from 140 to 182. Total March closed sales: 281."
    )
    assert grade_longform_data_grounded_brief(good_3)[0] is True, grade_longform_data_grounded_brief(good_3)
    assert grade_longform_data_grounded_brief(good_3_borderline)[0] is True, grade_longform_data_grounded_brief(good_3_borderline)
    assert grade_longform_data_grounded_brief(bad_3_stub)[0] is False
    assert grade_longform_data_grounded_brief(bad_3_sign)[0] is False
    assert grade_longform_data_grounded_brief(bad_3_dash)[0] is False

    # 4. dirty_25row_export_audit
    good_4 = json.dumps(
        {
            "dropped_null_key_district": "Harborview",
            "dropped_null_key_count": 3,
            "duplicate_keys": ["DK-1004", "DK-1017"],
            "unique_listings_total": 23,
            "sign_flip_district": "Westbrook",
            "terminal_active_count": 6,
            "point_in_time_active_2026_02_01": 11,
        }
    )
    bad_4 = good_4.replace("11", "6")
    assert grade_dirty_25row_export_audit(good_4)[0] is True
    assert grade_dirty_25row_export_audit(bad_4)[0] is False

    # 5. complex_incident_timeline
    good_5 = json.dumps(
        {
            "events": [
                {"id": "E01", "timestamp_utc": "2026-03-08T08:40:00Z"},
                {"id": "E02", "timestamp_utc": "2026-03-08T08:54:00Z"},
                {"id": "E03", "timestamp_utc": "2026-03-08T09:10:00Z"},
                {"id": "E04", "timestamp_utc": "2026-03-08T09:22:00Z"},
                {"id": "E05", "timestamp_utc": "2026-03-08T09:35:00Z"},
                {"id": "E06", "timestamp_utc": "2026-03-08T09:50:00Z"},
                {"id": "E07", "timestamp_utc": "2026-03-08T10:05:00Z"},
                {"id": "E08", "timestamp_utc": "2026-03-08T10:12:00Z"},
                {"id": "E09", "timestamp_utc": "2026-03-08T10:25:00Z"},
                {"id": "E10", "timestamp_utc": "2026-03-08T10:38:00Z"},
                {"id": "E11", "timestamp_utc": "2026-03-08T10:50:00Z"},
                {"id": "E12", "timestamp_utc": "2026-03-08T11:05:00Z"},
                {"id": "E13", "timestamp_utc": "2026-03-08T11:20:00Z"},
                {"id": "E14", "timestamp_utc": "2026-03-08T11:40:00Z"},
                {"id": "E15", "timestamp_utc": "2026-03-08T12:10:00Z"},
            ],
            "trigger_to_detect_min": 42,
            "detect_to_mitigate_min": 76,
            "mitigate_to_recover_min": 92,
            "total_incident_min": 210,
        }
    )
    assert grade_complex_incident_timeline(good_5)[0] is True
    assert grade_complex_incident_timeline(good_5.replace("210", "270"))[0] is False

    # 6. calendar_business_day_dst_matrix
    good_6 = json.dumps(
        {
            "due_nov_2025": "2025-11-28",
            "due_feb_2024_leap": "2024-03-04",
            "due_new_year_2026": "2026-01-05",
            "spring_dst_elapsed_hours": 2.5,
            "fall_dst_elapsed_hours": 4.5,
        }
    )
    assert grade_calendar_business_day_dst_matrix(good_6)[0] is True
    assert grade_calendar_business_day_dst_matrix(good_6.replace("2024-03-04", "2024-03-05"))[0] is False

    # 7. multi_email_quote_revisions
    good_7 = json.dumps(
        {
            "hardware_gross": 28800,
            "hardware_discount": 2880,
            "hardware_net": 25920,
            "labor_non_taxable": 3400,
            "shipping_fee": 0,
            "tax_amount": 2203.20,
            "grand_total": 31523.20,
            "extended_warranty_usd": None,
            "expedited_freight_usd": None,
        }
    )
    assert grade_multi_email_quote_revisions(good_7)[0] is True
    assert grade_multi_email_quote_revisions(good_7.replace("2203.2", "2492.2"))[0] is False

    # 8. multi_constraint_resource_schedule
    good_8 = json.dumps(
        {
            "assignments": [
                {"task": "T01", "worker": "derek", "day": 1},
                {"task": "T03", "worker": "bob", "day": 1},
                {"task": "T02", "worker": "alice", "day": 2},
                {"task": "T04", "worker": "derek", "day": 2},
                {"task": "T05", "worker": "derek", "day": 3},
                {"task": "T06", "worker": "alice", "day": 3},
                {"task": "T07", "worker": "bob", "day": 3},
                {"task": "T09", "worker": "alice", "day": 3},
                {"task": "T08", "worker": "alice", "day": 4},
            ],
            "unassigned": ["T10"],
        }
    )
    bad_8 = json.dumps(
        {
            "assignments": [
                {"task": "T01", "worker": "alice", "day": 1},
                {"task": "T03", "worker": "bob", "day": 1},
                {"task": "T02", "worker": "alice", "day": 2},
                {"task": "T04", "worker": "derek", "day": 2},
                {"task": "T05", "worker": "derek", "day": 3},
                {"task": "T06", "worker": "alice", "day": 3},
                {"task": "T07", "worker": "bob", "day": 3},
                {"task": "T09", "worker": "cara", "day": 4},
                {"task": "T08", "worker": "alice", "day": 4},
                {"task": "T10", "worker": "derek", "day": 4},
            ],
            "unassigned": [],
        }
    )
    assert grade_multi_constraint_resource_schedule(good_8)[0] is True, grade_multi_constraint_resource_schedule(good_8)
    assert grade_multi_constraint_resource_schedule(bad_8)[0] is False

    # 9. conflicting_contract_clauses
    good_9 = json.dumps(
        {
            "tier_1": {"uptime_sla_pct": 99.5, "notice_days": 30, "liability_cap_months": 6, "data_retention_days": 180, "support_response_min": 60},
            "tier_2": {"uptime_sla_pct": 99.95, "notice_days": 30, "liability_cap_months": 12, "data_retention_days": 180, "support_response_min": 15},
            "tier_3": {"uptime_sla_pct": 99.5, "notice_days": 60, "liability_cap_months": 6, "data_retention_days": 90, "support_response_min": 60},
        }
    )
    assert grade_conflicting_contract_clauses(good_9)[0] is True
    assert grade_conflicting_contract_clauses(good_9.replace("99.95", "99.5"))[0] is False

    # 10. strict_json_array_repair
    good_10 = json.dumps(
        [
            {"id": 1001, "active": True, "amount_usd": 1250.5, "recorded_date": "2026-03-14", "category": "hosting"},
            {"id": 1002, "active": False, "amount_usd": 480.0, "recorded_date": "2026-03-15", "category": None},
            {"id": 1003, "active": True, "amount_usd": 99.95, "recorded_date": "2026-03-16", "category": "support"},
            {"id": 1004, "active": True, "amount_usd": 3100.0, "recorded_date": "2026-03-17", "category": "hardware"},
            {"id": 1005, "active": False, "amount_usd": 0.0, "recorded_date": "2026-03-18", "category": None},
            {"id": 1006, "active": True, "amount_usd": 745.25, "recorded_date": "2026-03-19", "category": "analytics"},
            {"id": 1007, "active": False, "amount_usd": 199.0, "recorded_date": "2026-03-20", "category": "storage"},
            {"id": 1008, "active": True, "amount_usd": 14250.75, "recorded_date": "2026-03-21", "category": "enterprise"},
            {"id": 1009, "active": True, "amount_usd": 62.5, "recorded_date": "2026-03-22", "category": None},
            {"id": 1010, "active": False, "amount_usd": 880.0, "recorded_date": "2026-03-23", "category": "network"},
            {"id": 1011, "active": True, "amount_usd": 515.4, "recorded_date": "2026-03-24", "category": "security"},
            {"id": 1012, "active": False, "amount_usd": 2050.0, "recorded_date": "2026-03-25", "category": "backup"},
        ]
    )
    assert grade_strict_json_array_repair(good_10)[0] is True
    assert grade_strict_json_array_repair(f"```json\n{good_10}\n```")[0] is False

    # 11. unit_and_currency_reconciliation
    good_11 = json.dumps(_compute_unit_ledger_truth())
    assert grade_unit_and_currency_reconciliation(good_11)[0] is True
    assert grade_unit_and_currency_reconciliation(json.dumps({"total_annual_usd": 0}))[0] is False

    # 12. negative_null_abstention_dense
    good_12 = json.dumps(
        {
            "project_code": "MER-2026-Q2",
            "executive_sponsor": "Dana",
            "technical_lead": "Ravi",
            "launch_date": "2026-06-15",
            "primary_region": "us-west-2",
            "phase1_budget_usd": 465000,
            "engineering_headcount": 11,
            "sprint_cadence_weeks": 2,
            "primary_database": "PostgreSQL 16",
            "private_beta_date": "2026-05-18",
            "go_nogo_owner": "Dana",
            "dr_secondary_region": None,
            "po_number": None,
            "synthetic_monitoring_vendor": None,
            "pentest_date": None,
            "external_audit_firm": None,
            "ga_list_price_usd": None,
            "sla_credit_cap_pct": None,
        }
    )
    assert grade_negative_null_abstention_dense(good_12)[0] is True
    assert grade_negative_null_abstention_dense(good_12.replace("465000", "420000"))[0] is False
    assert grade_negative_null_abstention_dense(good_12.replace('"po_number": null', '"po_number": "TBD"'))[0] is False

    # 13. hierarchical_diff_patch_json
    good_13 = json.dumps(
        [
            {"op": "replace", "path": "/service/version", "value": "2.5.1"},
            {"op": "replace", "path": "/service/replicas", "value": 6},
            {"op": "replace", "path": "/http/tls/min_version", "value": "1.3"},
            {"op": "replace", "path": "/http/tls/reload_interval_s", "value": 1800},
            {"op": "add", "path": "/http/cors/origins/-", "value": "https://portal.example.com"},
            {"op": "replace", "path": "/http/timeouts/write_ms", "value": 15000},
            {"op": "replace", "path": "/database/pool_max", "value": 40},
            {"op": "replace", "path": "/database/ssl_mode", "value": "verify-full"},
            {"op": "replace", "path": "/database/read_replica/enabled", "value": True},
            {"op": "replace", "path": "/database/read_replica/weight", "value": 50},
            {"op": "replace", "path": "/database/read_replica/lag_threshold_ms", "value": 250},
            {"op": "replace", "path": "/cache/ttl_s", "value": 600},
            {"op": "replace", "path": "/cache/compression", "value": "zstd"},
            {"op": "replace", "path": "/observability/tracing/sample_rate", "value": 0.25},
            {"op": "remove", "path": "/features/legacy_v1_api"},
            {"op": "replace", "path": "/features/batch_ingest", "value": True},
            {"op": "replace", "path": "/features/rate_limit_rpm", "value": 1200},
            {"op": "add", "path": "/features/allowed_tiers/-", "value": "enterprise"},
            {"op": "add", "path": "/features/circuit_breaker", "value": True},
        ]
    )
    assert grade_hierarchical_diff_patch_json(good_13)[0] is True, grade_hierarchical_diff_patch_json(good_13)
    assert grade_hierarchical_diff_patch_json(json.dumps([{"op": "replace", "path": "/service/version", "value": "2.5.1"}]))[0] is False

    # 14. table_citation_sign_verifier
    good_14 = json.dumps(
        {
            "claims": {
                "C1": {"status": "error", "error_code": "sign_flip"},
                "C2": {"status": "error", "error_code": "boundary_collision"},
                "C3": {"status": "valid", "error_code": None},
                "C4": {"status": "error", "error_code": "rounding_error"},
                "C5": {"status": "error", "error_code": "sign_flip"},
                "C6": {"status": "error", "error_code": "boundary_collision"},
            }
        }
    )
    assert grade_table_citation_sign_verifier(good_14)[0] is True
    assert grade_table_citation_sign_verifier(good_14.replace("boundary_collision", "rounding_error"))[0] is False
