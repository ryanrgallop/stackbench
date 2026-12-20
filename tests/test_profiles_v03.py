from __future__ import annotations

import json

from stackbench import SUITE_VERSION, TRACK_VERSIONS
from stackbench.cli import main as cli_main
from stackbench.tracks import build_registry


def test_v03_version_and_profile_composition(capsys) -> None:
    assert SUITE_VERSION == "0.3.0"
    assert set(TRACK_VERSIONS) >= {
        "perf",
        "reso_pipeline",
        "git_workflow",
        "agent",
        "longctx",
        "ruler",
        "legal",
        "structured",
        "vision",
        "anchor",
    }

    fast_reg = build_registry(profile="fast")
    fast_by_track: dict[str, list[str]] = {}
    for c in fast_reg.cases:
        fast_by_track.setdefault(c.track, []).append(c.case_id)

    assert fast_by_track["reso_pipeline"] == ["isolated_m6"]
    assert fast_by_track["git_workflow"] == ["fork_merge_conflict"]
    assert len(fast_by_track["agent"]) == 17
    assert "longctx" not in fast_by_track
    assert len(fast_by_track["ruler"]) == 12
    assert len(fast_by_track["legal"]) == 10
    assert len(fast_by_track["structured"]) == 3
    assert len(fast_by_track["vision"]) == 9
    assert fast_by_track["anchor"] == ["aider_polyglot_fast20"]

    fast_long = build_registry(profile="fast", include_long=True)
    assert sum(1 for c in fast_long.cases if c.track == "longctx") == 0
    assert sum(1 for c in fast_long.cases if c.track == "ruler") == 16

    explicit_longctx = build_registry(profile="fast", include_longctx=True)
    assert sum(1 for c in explicit_longctx.cases if c.track == "longctx") == 8

    full_reg = build_registry(profile="full", include_swebench=True)
    full_by_track: dict[str, list[str]] = {}
    for c in full_reg.cases:
        full_by_track.setdefault(c.track, []).append(c.case_id)

    assert full_by_track["reso_pipeline"] == [
        "isolated_m1",
        "isolated_m2",
        "isolated_m3",
        "isolated_m4",
        "isolated_m5",
        "isolated_m6",
        "continuous_m1_to_m6",
    ]
    assert full_by_track["git_workflow"] == ["fork_merge_conflict"]
    assert len(full_by_track["agent"]) == 22
    assert len(full_by_track["longctx"]) == 42
    assert len(full_by_track["ruler"]) == 30
    assert len(full_by_track["legal"]) == 20
    assert len(full_by_track["structured"]) == 14
    assert len(full_by_track["vision"]) == 10
    assert full_by_track["anchor"] == ["aider_polyglot_full225", "swebench_verified_slice50"]

    assert cli_main(["list", "--profile", "fast", "--json"]) == 0
    fast_cli = json.loads(capsys.readouterr().out)
    assert fast_cli["suite_version"] == "0.3.0"

    assert cli_main(["list", "--profile", "full", "--json"]) == 0
    full_cli = json.loads(capsys.readouterr().out)
    assert full_cli["suite_version"] == "0.3.0"
