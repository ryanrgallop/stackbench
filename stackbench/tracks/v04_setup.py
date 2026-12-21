from __future__ import annotations

from typing import Any

from stackbench.tracks.agentdojo import check_agentdojo_environment
from stackbench.tracks.anchor import check_anchor_environment, setup_polyglot_repo
from stackbench.tracks.bfcl import check_bfcl_environment
from stackbench.tracks.gui_vision import (
    check_gui_grounding_environment,
    check_image_reading_environment,
    setup_gui_grounding_dataset,
    setup_image_reading_dataset,
)
from stackbench.tracks.longbench import (
    check_longbench_v2_environment,
    check_oolong_environment,
    setup_longbench_v2_dataset,
    setup_oolong_dataset,
)
from stackbench.tracks.terminal_bench import (
    check_terminal_bench_environment,
    setup_terminal_bench_repo,
)
from stackbench.tracks.webarena import check_webarena_environment


def check_v04_environment() -> dict[str, Any]:
    components = {
        "anchor_polyglot": check_anchor_environment(),
        "terminal_bench": check_terminal_bench_environment(),
        "agentdojo": check_agentdojo_environment(),
        "bfcl": check_bfcl_environment(),
        "longbench_v2": check_longbench_v2_environment(),
        "oolong": check_oolong_environment(),
        "gui_grounding": check_gui_grounding_environment(),
        "image_reading": check_image_reading_environment(),
        "webarena": check_webarena_environment(),
    }
    all_ready = all(
        bool(v.get("ready") or v.get("polyglot_ready") or v.get("polyglot_partial_ready"))
        for v in components.values()
    )
    return {"all_ready": all_ready, "components": components}


def setup_v04_benchmarks(*, include_polyglot: bool = True, include_terminal_bench: bool = True) -> dict[str, Any]:
    results: dict[str, Any] = {}
    if include_polyglot:
        results["anchor_polyglot"] = setup_polyglot_repo()
    if include_terminal_bench:
        results["terminal_bench"] = setup_terminal_bench_repo()
    results["longbench_v2"] = setup_longbench_v2_dataset()
    results["oolong"] = setup_oolong_dataset()
    results["gui_grounding"] = setup_gui_grounding_dataset()
    results["image_reading"] = setup_image_reading_dataset()
    results["agentdojo"] = check_agentdojo_environment()
    results["bfcl"] = check_bfcl_environment()
    results["webarena"] = check_webarena_environment()
    return results
