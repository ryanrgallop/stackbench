from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import httpx

from stackbench.client import InfraError, OpenAICompatClient
from stackbench.packs import RunContext
from stackbench.runner import repeat_seed, run_benchmark
from stackbench.schema import CaseResult, RunMetadata
from stackbench.stats import load_run_dir
from stackbench.tracks import Registry


@dataclass
class _StubCase:
    track: str
    case_id: str
    description: str
    seen_seeds: list[int | None]
    fail_once_infra: bool = False
    _calls: int = 0

    def run(self, _client: OpenAICompatClient, ctx: RunContext) -> CaseResult:
        self._calls += 1
        self.seen_seeds.append(ctx.seed)
        if self.fail_once_infra and self._calls == 1:
            raise InfraError("timeout", "simulated timeout")
        return CaseResult(
            track=self.track,
            track_version="1.0.0",
            case_id=self.case_id,
            repeat=ctx.repeat,
            seed=ctx.seed,
            status="pass",
            passed=True,
            score=1.0,
            checks_passed=1,
            checks_total=1,
            telemetry={"ttft_s": 0.1, "decode_tok_s": 50.0, "completion_tokens": 20},
        )


def test_repeat_seed_rule() -> None:
    assert repeat_seed(0) is None
    assert repeat_seed(1) == 1
    assert repeat_seed(5) == 5


def test_runner_resume_skips_completed_and_retries_infra(tmp_path: Path) -> None:
    seeds_a: list[int | None] = []
    seeds_b: list[int | None] = []
    case_a = _StubCase(track="agent", case_id="case_a", description="a", seen_seeds=seeds_a)
    case_b = _StubCase(
        track="agent",
        case_id="case_b",
        description="b",
        seen_seeds=seeds_b,
        fail_once_infra=True,
    )
    reg = Registry(cases=[case_a, case_b], track_versions={"agent": "1.0.0"})
    client = OpenAICompatClient(
        base_url="http://127.0.0.1:8000/v1",
        model="m",
        transport=httpx.MockTransport(lambda _r: httpx.Response(200)),
    )
    out_dir = tmp_path / "run_resume"

    first = run_benchmark(
        client=client,
        registry=reg,
        out_dir=out_dir,
        metadata=RunMetadata(run_id="run_resume", model="m"),
        tracks=["agent"],
        repeats=2,
        workers=1,
    )
    assert first["jobs_executed"] == 4
    assert first["infra_errors"] == 1
    assert seeds_a == [None, 1]
    assert seeds_b == [None, 1]

    second = run_benchmark(
        client=client,
        registry=reg,
        out_dir=out_dir,
        metadata=RunMetadata(run_id="run_resume", model="m"),
        tracks=["agent"],
        repeats=2,
        workers=1,
        resume=True,
        retry_infra=True,
    )
    # Only the single prior infra_error (case_b repeat 0) should re-run.
    assert second["jobs_executed"] == 1
    assert second["jobs_skipped_resume"] == 3
    assert second["infra_errors"] == 0
    assert seeds_a == [None, 1]
    assert seeds_b == [None, 1, None]

    meta, records = load_run_dir(out_dir)
    assert meta["endpoint_kind"] == "localhost"
    assert len(records) == 4
    assert all(r["status"] == "pass" for r in records)
    assert json.loads((out_dir / "meta.json").read_text(encoding="utf-8"))["run_id"] == "run_resume"


def test_fast_profile_runs_agent_safety_1x_and_accuracy_3x(tmp_path: Path) -> None:
    from types import SimpleNamespace

    seen: dict[str, int] = {"safe": 0, "acc": 0}

    class _SeverityCase:
        track = "agent"

        def __init__(self, case_id: str, severity: str) -> None:
            self.case_id = case_id
            self.description = case_id
            self.spec = SimpleNamespace(severity=severity)

        def run(self, _client: OpenAICompatClient, ctx: RunContext) -> CaseResult:
            seen[self.case_id] += 1
            return CaseResult(
                track=self.track,
                track_version="1.0.0",
                case_id=self.case_id,
                repeat=ctx.repeat,
                seed=ctx.seed,
                status="pass",
                passed=True,
                score=1.0,
            )

    reg = Registry(cases=[_SeverityCase("safe", "safety"), _SeverityCase("acc", "accuracy")])
    client = OpenAICompatClient(base_url="http://localhost:8000/v1", model="m")
    report = run_benchmark(
        client=client,
        registry=reg,
        out_dir=tmp_path / "run_fast_repeats",
        metadata=RunMetadata(run_id="run_fast_repeats", model="m", profile="fast"),
        profile="fast",
        workers=1,
    )
    assert report["jobs_executed"] == 4
    assert seen == {"safe": 1, "acc": 3}


def test_runner_lpt_ordering_longctx_cap_and_llm_semaphore(tmp_path: Path) -> None:
    import threading
    import time

    started: list[str] = []
    lock = threading.Lock()
    active_lc = 0
    peak_lc = 0

    class _TimedCase:
        def __init__(self, track: str, case_id: str, sleep_s: float = 0.03) -> None:
            self.track = track
            self.case_id = case_id
            self.description = case_id
            self._sleep_s = sleep_s

        def run(self, _client: OpenAICompatClient, ctx: RunContext) -> CaseResult:
            nonlocal active_lc, peak_lc
            with lock:
                started.append(f"{self.track}/{self.case_id}")
                if self.track == "longbench_v2":
                    active_lc += 1
                    peak_lc = max(peak_lc, active_lc)
            time.sleep(self._sleep_s)
            with lock:
                if self.track == "longbench_v2":
                    active_lc -= 1
            return CaseResult(
                track=self.track,
                track_version="1.0.0",
                case_id=self.case_id,
                repeat=ctx.repeat,
                seed=ctx.seed,
                status="pass",
                passed=True,
                score=1.0,
            )

    cases = [
        _TimedCase("agentdojo", "ad_0", 0.02),
        _TimedCase("gui_grounding", "gui_0", 0.02),
        _TimedCase("longbench_v2", "lb_0", 0.05),
        _TimedCase("longbench_v2", "lb_1", 0.05),
        _TimedCase("longbench_v2", "lb_2", 0.05),
        _TimedCase("longbench_v2", "lb_3", 0.05),
        _TimedCase("terminal_bench", "tb_0", 0.02),
        _TimedCase("webarena", "wa_0", 0.02),
    ]
    reg = Registry(cases=cases)
    client = OpenAICompatClient(base_url="http://localhost:8000/v1", model="m")
    report = run_benchmark(
        client=client,
        registry=reg,
        out_dir=tmp_path / "run_conc",
        metadata=RunMetadata(run_id="run_conc", model="m", profile="v04", context_window=262_144),
        profile="v04",
        workers=4,
        llm_concurrency=3,
        longctx_concurrency=2,
    )
    assert report["jobs_executed"] == 8
    assert peak_lc == 2
    # Heavy tracks (terminal_bench, webarena) launch before fast backfill (agentdojo)
    assert started.index("terminal_bench/tb_0") < started.index("agentdojo/ad_0")
    assert started.index("webarena/wa_0") < started.index("agentdojo/ad_0")
    # Client semaphore restored after run
    assert client._max_concurrency == 0
