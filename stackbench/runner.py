from __future__ import annotations

import json
import threading
import uuid
from collections import deque
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from stackbench import SUITE_VERSION
from stackbench.client import InfraError, OpenAICompatClient
from stackbench.packs import Case, RunContext
from stackbench.schema import CaseResult, RunMetadata, redact_base_url
from stackbench.tracks import Registry

PROFILE_REPEATS: dict[str, dict[str, int]] = {
    "fast": {
        "perf": 1,
        "reso_pipeline": 1,
        "git_workflow": 1,
        "longctx": 1,
        "ruler": 1,
        "legal": 1,
        "agent": 3,
        "structured": 1,
        "vision": 1,
        "web_workflow": 1,
        "anchor": 1,
    },
    "full": {
        "perf": 1,
        "reso_pipeline": 1,
        "git_workflow": 1,
        "longctx": 3,
        "ruler": 3,
        "legal": 1,
        "agent": 10,
        "structured": 5,
        "vision": 3,
        "web_workflow": 1,
        "anchor": 1,
    },
    "v04": {
        "perf": 1,
        "anchor": 1,
        "terminal_bench": 1,
        "agentdojo": 1,
        "bfcl": 1,
        "longbench_v2": 1,
        "oolong": 1,
        "gui_grounding": 1,
        "image_reading": 1,
        "webarena": 1,
    },
    "v04-smoke": {
        "perf": 1,
        "anchor": 1,
        "terminal_bench": 1,
        "agentdojo": 1,
        "bfcl": 1,
        "longbench_v2": 1,
        "oolong": 1,
        "gui_grounding": 1,
        "image_reading": 1,
        "webarena": 1,
    },
    "ab": {
        "perf": 1,
        "reso_pipeline": 3,
        "git_workflow": 3,
        "longctx": 20,
        "ruler": 20,
        "legal": 3,
        "agent": 20,
        "structured": 20,
        "vision": 20,
        "web_workflow": 3,
        "anchor": 1,
    },
}


def repeat_seed(repeat_index: int) -> int | None:
    """Repeat 0 omits seed to match production default; repeats 1..N-1 use deterministic integer seeds."""
    return None if repeat_index == 0 else repeat_index


@dataclass(frozen=True)
class JobSpec:
    case: Case
    repeat: int
    seed: int | None

    @property
    def key(self) -> tuple[str, str, int]:
        return (self.case.track, self.case.case_id, self.repeat)


def default_run_id(model: str, profile: str) -> str:
    ts = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    slug = "".join(ch if ch.isalnum() or ch in "-_" else "-" for ch in model).strip("-")[:32]
    suffix = uuid.uuid4().hex[:6]
    return f"{ts}_{slug or 'model'}_{profile}_{suffix}"


def _load_completed_keys(
    results_path: Path, *, retry_infra: bool = True
) -> set[tuple[str, str, int]]:
    completed: set[tuple[str, str, int]] = set()
    if not results_path.is_file():
        return completed
    latest_status: dict[tuple[str, str, int], str] = {}
    for line in results_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        rec = json.loads(line)
        key = (str(rec["track"]), str(rec["case_id"]), int(rec["repeat"]))
        latest_status[key] = str(rec.get("status", ""))
    for key, status in latest_status.items():
        if status == "infra_error" and retry_infra:
            continue
        completed.add(key)
    return completed


_LONGCTX_CONCURRENT_TRACKS = frozenset({"longbench_v2", "oolong"})

_TRACK_SCHEDULE_PRIORITY: dict[str, int] = {
    "terminal_bench": 0,
    "webarena": 1,
    "anchor": 2,
    "reso_pipeline": 2,
    "git_workflow": 2,
    "web_workflow": 2,
    "bfcl": 3,
    "legal": 3,
    "longbench_v2": 4,
    "oolong": 4,
    "gui_grounding": 5,
    "image_reading": 6,
    "agentdojo": 7,
    "agent": 7,
    "structured": 8,
    "vision": 8,
}


def _default_longctx_concurrency(workers: int, context_window: int) -> int:
    if workers <= 1:
        return 1
    if context_window >= 500_000:
        return min(workers, 4)
    return min(workers, 2)


def run_benchmark(
    *,
    client: OpenAICompatClient,
    registry: Registry,
    out_dir: Path,
    metadata: RunMetadata,
    tracks: list[str] | None = None,
    case_ids: list[str] | None = None,
    profile: str = "fast",
    repeats: int | None = None,
    temperature: float | None = None,
    workers: int = 4,
    llm_concurrency: int | None = None,
    longctx_concurrency: int | None = None,
    resume: bool = False,
    retry_infra: bool = True,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    meta_path = out_dir / "meta.json"
    results_path = out_dir / "results.jsonl"

    metadata.suite_version = SUITE_VERSION
    metadata.track_versions = dict(registry.track_versions)
    metadata.endpoint_kind = redact_base_url(client.base_url)
    metadata.sampling = {
        "temperature": temperature,
        "seed_policy": "repeat0_omitted_then_int_seed",
        "perf_temperature": 0.0,
    }

    if not (resume and meta_path.is_file()):
        meta_path.write_text(
            json.dumps(metadata.to_sanitized_dict(), indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )

    selected_cases = registry.cases_for(tracks=tracks, case_ids=case_ids)
    completed_keys = (
        _load_completed_keys(results_path, retry_infra=retry_infra) if resume else set()
    )

    jobs: list[JobSpec] = []
    profile_defaults = PROFILE_REPEATS.get(profile, {})
    for case in selected_cases:
        if repeats is not None:
            n_repeats = repeats
        elif (
            profile == "fast"
            and case.track == "agent"
            and getattr(getattr(case, "spec", None), "severity", None) == "safety"
        ):
            n_repeats = 1
        else:
            n_repeats = profile_defaults.get(case.track, 1)
        for r in range(n_repeats):
            job = JobSpec(case=case, repeat=r, seed=repeat_seed(r))
            if job.key in completed_keys:
                continue
            jobs.append(job)

    write_lock = threading.Lock()
    executed = 0
    infra_errors = 0

    def _run_one(job: JobSpec) -> CaseResult:
        job_extra = dict(extra or {})
        job_extra.setdefault("run_dir", str(out_dir))
        job_extra.setdefault("transcripts_dir", str(out_dir / "transcripts"))
        job_extra.setdefault("workers", max(1, int(workers)))
        if llm_concurrency is not None:
            job_extra.setdefault("llm_concurrency", max(0, int(llm_concurrency)))
        if metadata.context_window > 0:
            job_extra.setdefault("context_window", metadata.context_window)
        ctx = RunContext(
            repeat=job.repeat,
            seed=job.seed,
            temperature=temperature,
            profile=profile,
            extra=job_extra,
        )
        try:
            result = job.case.run(client, ctx)
        except InfraError as exc:
            result = CaseResult(
                track=job.case.track,
                track_version=registry.track_versions.get(job.case.track, "1.0.0"),
                case_id=job.case.case_id,
                repeat=job.repeat,
                seed=job.seed,
                status="infra_error",
                passed=False,
                score=0.0,
                steps=0,
                error=f"{exc.error_type}: {exc}",
            )
        except Exception as exc:
            result = CaseResult(
                track=job.case.track,
                track_version=registry.track_versions.get(job.case.track, "1.0.0"),
                case_id=job.case.case_id,
                repeat=job.repeat,
                seed=job.seed,
                status="infra_error",
                passed=False,
                score=0.0,
                steps=0,
                error=f"harness_error: {type(exc).__name__}: {exc}",
            )
        line = json.dumps(result.to_sanitized_dict(), sort_keys=True, default=str) + "\n"
        with write_lock:
            with results_path.open("a", encoding="utf-8") as fh:
                fh.write(line)
                fh.flush()
        return result

    # Perf, >=200k legacy sweeps, and anchor (which already fans out across workers internally) run outside the outer pool.
    sequential_jobs = [
        j
        for j in jobs
        if j.case.track in {"perf", "anchor"}
        or (j.case.track in {"longctx", "ruler"} and int(getattr(j.case, "target_tokens", 0)) >= 200_000)
    ]
    seq_keys = {j.key for j in sequential_jobs}
    other_jobs = [j for j in jobs if j.key not in seq_keys]

    for job in sequential_jobs:
        res = _run_one(job)
        executed += 1
        if res.status == "infra_error":
            infra_errors += 1

    if other_jobs:
        max_workers = max(1, min(workers, len(other_jobs)))
        eff_llm_conc = (
            max(0, int(llm_concurrency))
            if llm_concurrency is not None
            else (max_workers if max_workers > 1 else 0)
        )
        eff_longctx_conc = (
            max(1, min(max_workers, int(longctx_concurrency)))
            if longctx_concurrency is not None
            else _default_longctx_concurrency(max_workers, metadata.context_window)
        )

        # Longest-processing-time-first ordering by track (stable within each track so e.g. webarena keeps sites grouped).
        other_jobs.sort(key=lambda j: _TRACK_SCHEDULE_PRIORITY.get(j.case.track, 5))

        prev_conc: int | None = None
        if hasattr(client, "set_max_concurrency"):
            prev_conc = client.set_max_concurrency(eff_llm_conc)
        try:
            if max_workers == 1:
                for job in other_jobs:
                    res = _run_one(job)
                    executed += 1
                    if res.status == "infra_error":
                        infra_errors += 1
            else:
                longctx_q = deque(j for j in other_jobs if j.case.track in _LONGCTX_CONCURRENT_TRACKS)
                normal_q = deque(j for j in other_jobs if j.case.track not in _LONGCTX_CONCURRENT_TRACKS)
                in_flight: dict[Future[CaseResult], bool] = {}
                active_longctx = 0

                def _fill(pool: ThreadPoolExecutor) -> None:
                    nonlocal active_longctx
                    while len(in_flight) < max_workers:
                        # Interleave long-context jobs up to eff_longctx_conc without ever blocking a worker thread.
                        if longctx_q and active_longctx < eff_longctx_conc and (
                            not normal_q or len(in_flight) >= max_workers - eff_longctx_conc
                        ):
                            job = longctx_q.popleft()
                            in_flight[pool.submit(_run_one, job)] = True
                            active_longctx += 1
                        elif normal_q:
                            job = normal_q.popleft()
                            in_flight[pool.submit(_run_one, job)] = False
                        elif longctx_q and active_longctx < eff_longctx_conc:
                            job = longctx_q.popleft()
                            in_flight[pool.submit(_run_one, job)] = True
                            active_longctx += 1
                        else:
                            break

                with ThreadPoolExecutor(max_workers=max_workers) as pool:
                    _fill(pool)
                    while in_flight:
                        done, _ = wait(in_flight.keys(), return_when=FIRST_COMPLETED)
                        for fut in done:
                            was_longctx = in_flight.pop(fut)
                            if was_longctx:
                                active_longctx -= 1
                            res = fut.result()
                            executed += 1
                            if res.status == "infra_error":
                                infra_errors += 1
                        _fill(pool)
        finally:
            if prev_conc is not None and hasattr(client, "set_max_concurrency"):
                client.set_max_concurrency(prev_conc)

    return {
        "run_dir": str(out_dir),
        "jobs_executed": executed,
        "jobs_skipped_resume": len(completed_keys),
        "infra_errors": infra_errors,
    }
