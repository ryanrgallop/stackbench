from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from stackbench import TRACK_VERSIONS
from stackbench.packs import Case, MilestoneSuite, TaskPack, load_pack_dir
from stackbench.tracks.agent import build_agent_cases
from stackbench.tracks.agentdojo import build_agentdojo_cases
from stackbench.tracks.anchor import build_anchor_cases
from stackbench.tracks.bfcl import build_bfcl_cases
from stackbench.tracks.git_workflow import build_git_workflow_cases
from stackbench.tracks.gui_vision import build_gui_grounding_cases, build_image_reading_cases
from stackbench.tracks.legal import build_legal_cases
from stackbench.tracks.longbench import build_longbench_v2_cases, build_oolong_cases
from stackbench.tracks.longctx import build_longctx_cases
from stackbench.tracks.perf import build_perf_cases
from stackbench.tracks.reso_pipeline.orchestrator import build_reso_cases
from stackbench.tracks.ruler import build_ruler_cases
from stackbench.tracks.structured import build_structured_cases
from stackbench.tracks.terminal_bench import build_terminal_bench_cases
from stackbench.tracks.vision import build_vision_cases
from stackbench.tracks.web_workflow import build_web_workflow_cases
from stackbench.tracks.webarena import build_webarena_cases

V04_TRACKS: frozenset[str] = frozenset(
    {
        "agentdojo",
        "bfcl",
        "terminal_bench",
        "longbench_v2",
        "oolong",
        "gui_grounding",
        "image_reading",
        "webarena",
    }
)


@dataclass
class Registry:
    cases: list[Case] = field(default_factory=list)
    suites: list[MilestoneSuite] = field(default_factory=list)
    track_versions: dict[str, str] = field(default_factory=lambda: dict(TRACK_VERSIONS))
    packs: list[TaskPack] = field(default_factory=list)

    def cases_for(
        self,
        tracks: list[str] | None = None,
        case_ids: list[str] | None = None,
    ) -> list[Case]:
        track_set = set(tracks) if tracks else None
        id_set = set(case_ids) if case_ids else None
        selected: list[Case] = []
        for case in self.cases:
            if track_set is not None and case.track not in track_set:
                continue
            if id_set is not None and case.case_id not in id_set:
                continue
            selected.append(case)
        return selected

    def track_names(self) -> list[str]:
        names = {c.track for c in self.cases} | {s.track for s in self.suites}
        return sorted(names)


def build_registry(
    *,
    profile: str = "fast",
    pack_dirs: list[Path | str] | None = None,
    perf_contexts: list[int] | None = None,
    perf_concurrencies: list[int] | None = None,
    longctx_depths: list[int] | None = None,
    ruler_depths: list[int] | None = None,
    include_longctx: bool | None = None,
    include_long: bool = False,
    reso_mode: str | None = None,
    include_vision: bool = True,
    include_web_workflow: bool = True,
    include_legal: bool = True,
    with_anchor: bool = False,
    include_swebench: bool = False,
    anchor_languages: list[str] | None = None,
    explicit_tracks: list[str] | None = None,
) -> Registry:
    reg = Registry()
    req_tracks = set(explicit_tracks or [])

    if profile in {"v04", "v04-smoke"}:
        if profile == "v04" or "perf" in req_tracks:
            reg.cases.extend(
                build_perf_cases(
                    profile="fast",
                    contexts=perf_contexts,
                    concurrencies=perf_concurrencies,
                )
            )
        reg.cases.extend(
            build_anchor_cases(
                profile=profile,
                include_polyglot=True,
                include_swebench=include_swebench,
                languages=anchor_languages,
            )
        )
        reg.cases.extend(build_terminal_bench_cases(profile=profile))
        reg.cases.extend(build_agentdojo_cases(profile=profile))
        reg.cases.extend(build_bfcl_cases(profile=profile))
        reg.cases.extend(build_longbench_v2_cases(profile=profile))
        if "oolong" in req_tracks:
            reg.cases.extend(build_oolong_cases(profile=profile))
        if include_vision:
            reg.cases.extend(build_gui_grounding_cases(profile=profile))
            reg.cases.extend(build_image_reading_cases(profile=profile))
        if include_web_workflow:
            reg.cases.extend(build_webarena_cases(profile=profile))
    else:
        reg.cases.extend(
            build_perf_cases(
                profile=profile,
                contexts=perf_contexts,
                concurrencies=perf_concurrencies,
            )
        )
        reg.cases.extend(build_reso_cases(profile=profile, mode=reso_mode))
        reg.cases.extend(build_git_workflow_cases())
        reg.cases.extend(build_agent_cases(profile=profile))
        want_longctx = (profile != "fast") if include_longctx is None else include_longctx
        if want_longctx:
            reg.cases.extend(
                build_longctx_cases(profile=profile, depths=longctx_depths, include_long=include_long)
            )
        reg.cases.extend(
            build_ruler_cases(
                profile=profile,
                depths=ruler_depths if ruler_depths is not None else longctx_depths,
                include_long=include_long,
            )
        )
        if include_legal:
            reg.cases.extend(build_legal_cases(profile=profile))
        reg.cases.extend(build_structured_cases(profile=profile))
        if include_vision:
            reg.cases.extend(build_vision_cases(profile=profile))
        if include_web_workflow:
            reg.cases.extend(build_web_workflow_cases())
        reg.cases.extend(
            build_anchor_cases(
                profile=profile,
                include_polyglot=with_anchor,
                include_swebench=include_swebench,
                languages=anchor_languages,
            )
        )
        # Allow explicitly invoking any v0.4 track even under legacy profiles.
        if "terminal_bench" in req_tracks:
            reg.cases.extend(build_terminal_bench_cases(profile="v04"))
        if "agentdojo" in req_tracks:
            reg.cases.extend(build_agentdojo_cases(profile="v04"))
        if "bfcl" in req_tracks:
            reg.cases.extend(build_bfcl_cases(profile="v04"))
        if "longbench_v2" in req_tracks:
            reg.cases.extend(build_longbench_v2_cases(profile="v04"))
        if "oolong" in req_tracks:
            reg.cases.extend(build_oolong_cases(profile="v04"))
        if "gui_grounding" in req_tracks:
            reg.cases.extend(build_gui_grounding_cases(profile="v04"))
        if "image_reading" in req_tracks:
            reg.cases.extend(build_image_reading_cases(profile="v04"))
        if "webarena" in req_tracks:
            reg.cases.extend(build_webarena_cases(profile="v04"))

    if pack_dirs:
        for pdir in pack_dirs:
            pack = load_pack_dir(pdir)
            reg.packs.append(pack)
            reg.cases.extend(pack.cases)
            reg.suites.extend(pack.suites)
            for case in pack.cases:
                reg.track_versions.setdefault(case.track, pack.version)
            for suite in pack.suites:
                reg.track_versions[suite.track] = suite.version

    return reg
