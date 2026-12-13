from __future__ import annotations

import random
import statistics
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any

from stackbench import TRACK_VERSIONS
from stackbench.client import ChatResponse, InfraError, OpenAICompatClient
from stackbench.packs import RunContext
from stackbench.schema import CaseResult
from stackbench.tracks.longctx.generator import estimate_bpe_tokens
from stackbench.transcripts import append_transcript_record, resolve_transcript_path

FAST_CONTEXTS = [8_192, 32_768, 65_536]
FULL_CONTEXTS = [8_192, 16_384, 32_768, 65_536, 131_072, 262_144]

FAST_CONCURRENCIES = [1, 4]
FULL_CONCURRENCIES = [1, 2, 4, 8]

# (cold_prompt_tokens, active_decoders, waking_prefills)
FAST_OVERLAP_SPECS: list[tuple[int, int, int]] = [
    (32_768, 2, 1),
    (65_536, 2, 2),
]
FULL_OVERLAP_SPECS: list[tuple[int, int, int]] = [
    (16_384, 2, 1),
    (32_768, 2, 1),
    (65_536, 2, 1),
    (65_536, 2, 2),
    (131_072, 3, 1),
]

# (num_sessions, session_tokens, rounds)
FAST_SESSION_SPECS: list[tuple[int, int, int]] = [
    (4, 32_768, 3),
]
FULL_SESSION_SPECS: list[tuple[int, int, int]] = [
    (4, 32_768, 3),
    (6, 40_960, 3),
]

_COMPONENTS = (
    "ingress",
    "scheduler",
    "kv-router",
    "planner",
    "storage",
    "indexer",
    "verifier",
    "ledger",
    "telemetry",
    "gateway",
)
_REGIONS = ("us-west", "us-east", "eu-central", "ap-south", "ca-central")
_EVENTS = (
    "checkpoint_flushed",
    "queue_rebalanced",
    "shard_compacted",
    "batch_committed",
    "lease_renewed",
    "snapshot_verified",
    "cache_evicted",
    "metrics_sampled",
)

_EXISTING_JOB_QUEUE_PY = '''from __future__ import annotations

import heapq
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Callable


@dataclass(order=True)
class _HeapEntry:
    priority: int
    available_at: float
    seq: int
    job_id: str = field(compare=False)


@dataclass
class Job:
    job_id: str
    payload: dict[str, Any]
    priority: int = 10
    max_attempts: int = 3
    attempts: int = 0
    status: str = "queued"
    worker_id: str | None = None
    created_at: float = 0.0
    updated_at: float = 0.0
    available_at: float = 0.0
    last_error: str | None = None


class JobQueue:
    def __init__(self, clock: Callable[[], float] | None = None) -> None:
        self._clock = clock or time.monotonic
        self._lock = threading.Lock()
        self._seq = 0
        self._jobs: dict[str, Job] = {}
        self._heap: list[_HeapEntry] = []

    def submit(
        self,
        job_id: str,
        payload: dict[str, Any],
        *,
        priority: int = 10,
        max_attempts: int = 3,
        delay_s: float = 0.0,
    ) -> Job:
        with self._lock:
            if job_id in self._jobs:
                raise ValueError(f"duplicate job_id: {job_id}")
            now = self._clock()
            avail = now + max(0.0, delay_s)
            job = Job(
                job_id=job_id,
                payload=dict(payload),
                priority=priority,
                max_attempts=max(1, max_attempts),
                created_at=now,
                updated_at=now,
                available_at=avail,
            )
            self._jobs[job_id] = job
            self._seq += 1
            heapq.heappush(self._heap, _HeapEntry(priority, avail, self._seq, job_id))
            return job

    def claim(self, worker_id: str) -> Job | None:
        with self._lock:
            now = self._clock()
            deferred: list[_HeapEntry] = []
            claimed: Job | None = None
            while self._heap:
                entry = heapq.heappop(self._heap)
                job = self._jobs.get(entry.job_id)
                if job is None or job.status != "queued":
                    continue
                if entry.available_at > now:
                    deferred.append(entry)
                    continue
                job.status = "running"
                job.worker_id = worker_id
                job.attempts += 1
                job.updated_at = now
                claimed = job
                break
            for entry in deferred:
                heapq.heappush(self._heap, entry)
            return claimed

    def ack(self, job_id: str, worker_id: str) -> Job:
        with self._lock:
            job = self._require_running(job_id, worker_id)
            job.status = "completed"
            job.updated_at = self._clock()
            return job

    def fail(self, job_id: str, worker_id: str, error: str, *, retry_delay_s: float = 0.0) -> Job:
        with self._lock:
            job = self._require_running(job_id, worker_id)
            now = self._clock()
            job.last_error = error
            job.updated_at = now
            if job.attempts < job.max_attempts:
                job.status = "queued"
                job.worker_id = None
                job.available_at = now + max(0.0, retry_delay_s)
                self._seq += 1
                heapq.heappush(
                    self._heap,
                    _HeapEntry(job.priority, job.available_at, self._seq, job.job_id),
                )
            else:
                job.status = "failed"
            return job

    def get(self, job_id: str) -> Job | None:
        with self._lock:
            return self._jobs.get(job_id)

    def _require_running(self, job_id: str, worker_id: str) -> Job:
        job = self._jobs.get(job_id)
        if job is None:
            raise KeyError(job_id)
        if job.status != "running" or job.worker_id != worker_id:
            raise RuntimeError(f"job {job_id} is not owned by {worker_id}")
        return job
'''

DECODE_PROMPTS: dict[str, str] = {
    "prose": (
        "Write a concise, direct technical explanation (~500-700 words across four short sections) "
        "of how paged attention and continuous batching work together in an LLM serving engine. "
        "Cover: (1) physical KV block allocation, (2) preemption or recomputation under memory pressure, "
        "(3) chunked prefill trade-offs between TTFT and inter-token latency, and (4) prefix caching. "
        "Keep it focused and practical without exhaustive derivations or tangents."
    ),
    "code": (
        "Update the Python 3.11 module below to add three concrete features while keeping the existing "
        "API and behavior intact:\n"
        "1. Optional `ttl_s: float | None = None` on `submit()` storing `expires_at` on `Job`; "
        "queued jobs past `expires_at` transition to status `\"expired\"` during lazy checks in `claim()` "
        "and via a new `purge_expired() -> int` method.\n"
        "2. A frozen `QueueStats` dataclass (`submitted`, `claimed`, `completed`, `failed`, `retried`, "
        "`expired`, `queued`, `running`) returned by a new `stats() -> QueueStats` method.\n"
        "3. A concise `if __name__ == \"__main__\":` block with 5 assertions covering priority ordering, "
        "retry delay and failure exhaustion, TTL expiration + `purge_expired()`, and `stats()` counts "
        "using a deterministic fake clock.\n\n"
        "Return the complete updated module in a single Python code block. Keep the implementation "
        "straightforward and standard-library only without adding unrelated abstractions.\n\n"
        "```python\n"
        f"{_EXISTING_JOB_QUEUE_PY}"
        "```"
    ),
}

ACTIVE_BOT_REPLY_PROMPT = (
    "You are an active coordination bot replying to a user after delegating background work to peer bots. "
    "Write a focused, ~700-word operational handoff note covering four short sections: "
    "(1) scheduler and queue behavior under concurrent bursts, (2) KV-cache residency and eviction risks, "
    "(3) chunked prefill versus inter-token latency trade-offs, and (4) the three highest-signal metrics to monitor. "
    "Keep it concrete and well-structured without turning it into a full manual."
)

SESSION_FOLLOWUP_PROMPTS: tuple[str, ...] = (
    "Peer bot follow-up: without counting or aggregating rows from the log above, write a ~350-word design note "
    "on how you would structure an ingestion pipeline and retention policy for records in that format.",
    "Peer bot follow-up: without scanning every row, write a ~350-word triage playbook covering the three failure modes "
    "most likely to degrade a multi-region service emitting records like the ones above, including concrete rollback checks.",
    "Peer bot follow-up: without computing per-row statistics, write a ~350-word handoff summary proposing alert thresholds, "
    "dashboard panels, and ownership boundaries for the team operating those services.",
)


def generate_nonrepeating_prefix(
    target_tokens: int,
    seed: int,
    nonce: str,
    *,
    start_seq: int = 1,
) -> str:
    """Build deterministic non-repeating prose log text calibrated to ~target_tokens."""
    rng = random.Random(seed)
    budget = max(64, int(target_tokens) - 32)
    chunks: list[str] = [f"Session nonce {nonce} targeting {target_tokens} tokens.\n"]
    total_tokens = estimate_bpe_tokens(chunks[0])
    seq = max(1, int(start_seq))
    while total_tokens < budget:
        comp = _COMPONENTS[rng.randrange(len(_COMPONENTS))]
        reg = _REGIONS[rng.randrange(len(_REGIONS))]
        ev = _EVENTS[rng.randrange(len(_EVENTS))]
        lat_ms = rng.randint(12, 950)
        q_depth = rng.randint(1, 512)
        line = (
            f"Record {seq} from {reg} service {comp} reported {ev.replace('_', ' ')} "
            f"with median latency {lat_ms} ms and queue depth {q_depth} during routine verification.\n"
        )
        chunks.append(line)
        total_tokens += estimate_bpe_tokens(line)
        seq += 1
    return "".join(chunks)


def _format_k(tokens: int) -> str:
    if tokens >= 1024 and tokens % 1024 == 0:
        return f"{tokens // 1024}k"
    return str(tokens)


def _perf_extra_body(ctx: RunContext, *, low_reasoning: bool = False) -> dict[str, Any] | None:
    raw = ctx.extra.get("perf_extra_body")
    explicit_perf = raw is not None
    if raw is None:
        raw = ctx.extra.get("extra_body")
    if not isinstance(raw, dict) or not raw:
        return None
    body = dict(raw)
    if low_reasoning and not explicit_perf and "reasoning_effort" in body:
        val = str(body["reasoning_effort"]).strip().lower()
        if val not in {"none", "minimal", "low"}:
            body["reasoning_effort"] = "low"
    return body


def _calibrate_target_tokens(
    client: OpenAICompatClient,
    *,
    target_tokens: int,
    context_window: int,
    seed: int | None,
    nonce: str,
    repeat: int,
    extra_body: dict[str, Any] | None,
) -> int:
    if target_tokens < 4096:
        return target_tokens
    cal_prefix = generate_nonrepeating_prefix(
        2048,
        seed=900_000 + target_tokens + repeat,
        nonce=f"cal-{nonce}",
        start_seq=max(1, (target_tokens // 30) // 2),
    )
    cal_messages = [
        {"role": "system", "content": "Follow the final instruction briefly."},
        {
            "role": "user",
            "content": f"{cal_prefix}\nFinal instruction: reply with the single word OK.",
        },
    ]
    cal_resp = client.chat(
        cal_messages,
        temperature=0.0,
        max_tokens=1,
        seed=seed,
        extra_body=extra_body,
    )
    cal_actual = cal_resp.telemetry.prompt_tokens
    cal_est = estimate_bpe_tokens(cal_prefix)
    if (
        cal_actual is not None
        and cal_actual > 0
        and cal_est > 0
        and not cal_resp.telemetry.usage_estimated
    ):
        ratio = max(0.5, min(3.0, cal_actual / cal_est))
        desired_tokens = target_tokens
        if context_window > 0:
            desired_tokens = min(desired_tokens, max(64, context_window - 2048))
        return max(64, int(desired_tokens / ratio))
    return target_tokens


def _overlap_window_metrics(
    resp: ChatResponse,
    window_start: float,
    window_end: float,
) -> dict[str, Any]:
    ts = resp.chunk_timestamps
    if window_end <= window_start or len(ts) < 2:
        return {
            "overlapped": False,
            "overlap_s": 0.0,
            "overlap_decode_tok_s": None,
            "overlap_max_itl_s": None,
            "overlap_p95_itl_s": None,
        }
    dec_start = ts[0]
    dec_end = ts[-1]
    ov_start = max(dec_start, window_start)
    ov_end = min(dec_end, window_end)
    overlap_s = max(0.0, ov_end - ov_start)
    if overlap_s <= 1e-6:
        return {
            "overlapped": False,
            "overlap_s": 0.0,
            "overlap_decode_tok_s": None,
            "overlap_max_itl_s": None,
            "overlap_p95_itl_s": None,
        }

    gaps = sorted(
        b - a
        for a, b in zip(ts, ts[1:], strict=False)
        if b > ov_start and a < ov_end
    )
    overlap_max_itl = gaps[-1] if gaps else None
    overlap_p95_itl = (
        gaps[min(len(gaps) - 1, max(0, int(0.95 * (len(gaps) - 1) + 0.999999)))]
        if gaps
        else None
    )

    chunks_in_window = sum(1 for t in ts[1:] if ov_start < t <= ov_end)
    completion_tokens = max(0, int(resp.telemetry.completion_tokens))
    tok_per_chunk = (
        (completion_tokens - 1) / (len(ts) - 1)
        if completion_tokens > 1
        else 1.0
    )
    overlap_decode_tok_s = (chunks_in_window * tok_per_chunk) / overlap_s
    return {
        "overlapped": True,
        "overlap_s": overlap_s,
        "overlap_decode_tok_s": overlap_decode_tok_s,
        "overlap_max_itl_s": overlap_max_itl,
        "overlap_p95_itl_s": overlap_p95_itl,
    }


@dataclass
class PrefillCurveCase:
    target_tokens: int
    track: str = "perf"
    case_id: str = ""
    description: str = ""

    def __post_init__(self) -> None:
        label = _format_k(self.target_tokens)
        if not self.case_id:
            self.case_id = f"prefill_{label}"
        if not self.description:
            self.description = (
                f"Cold and warm-prefix prefill TTFT/tok/s probe at ~{label} tokens"
            )

    def run(self, client: OpenAICompatClient, ctx: RunContext) -> CaseResult:
        context_window = int(ctx.extra.get("context_window") or 0)
        if context_window <= 0:
            context_window = client.get_model_context_window()
        if context_window > 0 and self.target_tokens > int(0.92 * context_window):
            return CaseResult(
                track=self.track,
                track_version=TRACK_VERSIONS["perf"],
                case_id=self.case_id,
                repeat=ctx.repeat,
                seed=ctx.seed,
                status="skipped",
                passed=False,
                score=0.0,
                steps=0,
                error="exceeds_context_window",
                details={
                    "kind": "prefill",
                    "target_tokens": self.target_tokens,
                    "context_window": context_window,
                },
            )

        nonce = uuid.uuid4().hex[:12]
        extra_body = _perf_extra_body(ctx)
        t_abs, t_rel = resolve_transcript_path(ctx, self.track, self.case_id)

        try:
            scaled_target = _calibrate_target_tokens(
                client,
                target_tokens=self.target_tokens,
                context_window=context_window,
                seed=ctx.seed,
                nonce=nonce,
                repeat=ctx.repeat,
                extra_body=extra_body,
            )
        except InfraError as exc:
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
                track_version=TRACK_VERSIONS["perf"],
                case_id=self.case_id,
                repeat=ctx.repeat,
                seed=ctx.seed,
                status="infra_error",
                passed=False,
                score=0.0,
                steps=0,
                transcript_path=t_rel,
                error=err_msg,
            )

        prefix = generate_nonrepeating_prefix(
            scaled_target,
            seed=10_000 + self.target_tokens + ctx.repeat,
            nonce=nonce,
        )

        cold_messages = [
            {"role": "system", "content": "Follow the final instruction briefly."},
            {
                "role": "user",
                "content": f"{prefix}\nFinal instruction: reply with the single word OK.",
            },
        ]
        warm_messages = [
            {"role": "system", "content": "Follow the final instruction briefly."},
            {
                "role": "user",
                "content": f"{prefix}\nFinal instruction: reply with the single word READY.",
            },
        ]
        decode_instruction = (
            "Final instruction: write a brief ~250-word qualitative engineering summary of the log excerpt above "
            "(architecture, components, regions, and event flow). "
            "Do not scan or compute aggregate statistics across all rows."
        )
        decode_messages = [
            {"role": "system", "content": "Follow the final instruction briefly."},
            {
                "role": "user",
                "content": f"{prefix}\n{decode_instruction}",
            },
        ]

        append_transcript_record(
            t_abs,
            {
                "event": "start",
                "track": self.track,
                "case_id": self.case_id,
                "repeat": ctx.repeat,
                "kind": "prefill",
                "target_tokens": self.target_tokens,
                "system_prompt": "Follow the final instruction briefly.",
                "user_turns": [
                    f"[prefill prefix ~{self.target_tokens} tok, chars={len(prefix)}] Final instruction: reply with the single word OK.",
                    f"[prefill prefix ~{self.target_tokens} tok, chars={len(prefix)}] Final instruction: reply with the single word READY.",
                    f"[prefill prefix ~{self.target_tokens} tok, chars={len(prefix)}] {decode_instruction}",
                ],
            },
        )
        try:
            cold_resp = client.chat(
                cold_messages,
                temperature=0.0,
                max_tokens=16,
                seed=ctx.seed,
                extra_body=extra_body,
            )
            warm_resp = client.chat(
                warm_messages,
                temperature=0.0,
                max_tokens=16,
                seed=ctx.seed,
                extra_body=extra_body,
            )
            decode_resp = client.chat(
                decode_messages,
                temperature=0.0,
                max_tokens=None,
                seed=ctx.seed,
                extra_body=extra_body,
            )
        except InfraError as exc:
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
                track_version=TRACK_VERSIONS["perf"],
                case_id=self.case_id,
                repeat=ctx.repeat,
                seed=ctx.seed,
                status="infra_error",
                passed=False,
                score=0.0,
                steps=0,
                transcript_path=t_rel,
                error=err_msg,
            )

        cold_ttft = cold_resp.telemetry.ttft_s
        warm_ttft = warm_resp.telemetry.ttft_s
        cache_speedup = (
            (cold_ttft / warm_ttft)
            if (cold_ttft is not None and warm_ttft is not None and warm_ttft > 1e-6)
            else None
        )

        for idx, (phase, resp) in enumerate(
            (("cold", cold_resp), ("warm", warm_resp), ("decode", decode_resp)),
            start=1,
        ):
            append_transcript_record(
                t_abs,
                {
                    "event": "step",
                    "track": self.track,
                    "case_id": self.case_id,
                    "repeat": ctx.repeat,
                    "step": idx,
                    "phase": phase,
                    "assistant_text": resp.content,
                    "reasoning": resp.reasoning,
                    "finish_reason": resp.telemetry.finish_reason,
                    "telemetry": resp.telemetry.to_dict(),
                },
            )
        details = {
            "kind": "prefill",
            "target_tokens": self.target_tokens,
            "actual_prompt_tokens": cold_resp.telemetry.prompt_tokens,
            "cold_ttft_s": cold_ttft,
            "cold_prefill_tok_s": cold_resp.telemetry.prefill_tok_s,
            "warm_ttft_s": warm_ttft,
            "warm_prefill_tok_s": warm_resp.telemetry.prefill_tok_s,
            "cache_speedup": cache_speedup,
            "depth_decode_tok_s": decode_resp.telemetry.decode_tok_s,
            "depth_reasoning_tok_s": decode_resp.telemetry.reasoning_tok_s,
            "depth_visible_tok_s": decode_resp.telemetry.visible_tok_s,
            "depth_decode_tokens": decode_resp.telemetry.completion_tokens,
            "depth_reasoning_tokens": decode_resp.telemetry.reasoning_tokens,
            "depth_visible_tokens": decode_resp.telemetry.visible_tokens,
            "depth_decode_ttft_s": decode_resp.telemetry.ttft_s,
            "depth_ttft_visible_s": decode_resp.telemetry.ttft_visible_s,
            "usage_estimated": cold_resp.telemetry.usage_estimated,
        }
        append_transcript_record(
            t_abs,
            {
                "event": "grade",
                "track": self.track,
                "case_id": self.case_id,
                "repeat": ctx.repeat,
                "passed": True,
                "stop_reason": "completed",
                "failure_reasons": [],
                "details": details,
            },
        )

        tel = cold_resp.telemetry.to_dict()
        if decode_resp.telemetry.decode_tok_s is not None:
            tel["decode_tok_s"] = decode_resp.telemetry.decode_tok_s
        return CaseResult(
            track=self.track,
            track_version=TRACK_VERSIONS["perf"],
            case_id=self.case_id,
            repeat=ctx.repeat,
            seed=ctx.seed,
            status="pass",
            passed=True,
            score=1.0,
            checks_passed=1,
            checks_total=1,
            steps=3,
            transcript_path=t_rel,
            telemetry=tel,
            details=details,
        )


@dataclass
class DecodeConcurrencyCase:
    prompt_kind: str
    concurrency: int
    max_tokens: int | None = None
    track: str = "perf"
    case_id: str = ""
    description: str = ""

    def __post_init__(self) -> None:
        if not self.case_id:
            self.case_id = f"decode_{self.prompt_kind}_c{self.concurrency}"
        if not self.description:
            cap = f", max_tokens={self.max_tokens}" if self.max_tokens is not None else ""
            self.description = (
                f"Decode throughput sweep ({self.prompt_kind}, concurrency={self.concurrency}{cap})"
            )

    def run(self, client: OpenAICompatClient, ctx: RunContext) -> CaseResult:
        prompt = DECODE_PROMPTS[self.prompt_kind]
        extra_body = _perf_extra_body(ctx, low_reasoning=True)
        t_abs, t_rel = resolve_transcript_path(ctx, self.track, self.case_id)
        append_transcript_record(
            t_abs,
            {
                "event": "start",
                "track": self.track,
                "case_id": self.case_id,
                "repeat": ctx.repeat,
                "kind": "decode",
                "prompt_kind": self.prompt_kind,
                "concurrency": self.concurrency,
                "max_tokens": self.max_tokens,
                "user_turns": [prompt],
            },
        )
        barrier = threading.Barrier(self.concurrency)
        errors: list[str] = []

        def _worker(idx: int) -> dict[str, Any] | None:
            messages = [
                {
                    "role": "user",
                    "content": f"[stream={idx} run={ctx.repeat}] {prompt}",
                }
            ]
            barrier.wait(timeout=30.0)
            try:
                resp = client.chat(
                    messages,
                    temperature=0.0,
                    max_tokens=self.max_tokens,
                    seed=ctx.seed,
                    extra_body=extra_body,
                )
            except InfraError as exc:
                errors.append(f"{exc.error_type}: {exc}")
                return None
            return {
                "stream": idx,
                "assistant_text": resp.content,
                "reasoning": resp.reasoning,
                "finish_reason": resp.telemetry.finish_reason,
                "telemetry": resp.telemetry.to_dict(),
            }

        t0 = time.perf_counter()
        with ThreadPoolExecutor(max_workers=self.concurrency) as pool:
            futs = [pool.submit(_worker, i) for i in range(self.concurrency)]
            stream_recs = [f.result() for f in futs]
        wall_s = time.perf_counter() - t0

        valid_recs = [r for r in stream_recs if r is not None]
        for rec in valid_recs:
            append_transcript_record(
                t_abs,
                {
                    "event": "step",
                    "track": self.track,
                    "case_id": self.case_id,
                    "repeat": ctx.repeat,
                    "step": rec["stream"] + 1,
                    **rec,
                },
            )
        valid = [r["telemetry"] for r in valid_recs]
        if not valid or errors:
            err_msg = "; ".join(errors) or "no completed streams"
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
                track_version=TRACK_VERSIONS["perf"],
                case_id=self.case_id,
                repeat=ctx.repeat,
                seed=ctx.seed,
                status="infra_error",
                passed=False,
                score=0.0,
                steps=len(valid),
                transcript_path=t_rel,
                error=err_msg,
            )

        decode_rates = [
            float(t["decode_tok_s"]) for t in valid if isinstance(t.get("decode_tok_s"), (int, float))
        ]
        reasoning_rates = [
            float(t["reasoning_tok_s"])
            for t in valid
            if isinstance(t.get("reasoning_tok_s"), (int, float))
        ]
        visible_rates = [
            float(t["visible_tok_s"])
            for t in valid
            if isinstance(t.get("visible_tok_s"), (int, float))
        ]
        ttfts = [float(t["ttft_s"]) for t in valid if isinstance(t.get("ttft_s"), (int, float))]
        visible_ttfts = [
            float(t["ttft_visible_s"])
            for t in valid
            if isinstance(t.get("ttft_visible_s"), (int, float))
        ]
        total_completion = sum(int(t.get("completion_tokens", 0)) for t in valid)
        total_prompt = sum(int(t.get("prompt_tokens", 0)) for t in valid)
        total_reasoning = sum(int(t.get("reasoning_tokens", 0)) for t in valid)
        total_visible = sum(int(t.get("visible_tokens", 0)) for t in valid)
        aggregate_tok_s = (total_completion / wall_s) if wall_s > 1e-6 else None

        median_decode = statistics.median(decode_rates) if decode_rates else None
        median_reasoning = statistics.median(reasoning_rates) if reasoning_rates else None
        median_visible = statistics.median(visible_rates) if visible_rates else None
        median_ttft = statistics.median(ttfts) if ttfts else None
        median_ttft_visible = statistics.median(visible_ttfts) if visible_ttfts else None

        finish_reasons = [r.get("finish_reason") for r in valid_recs]
        visible_stream_count = sum(1 for r in valid_recs if (r.get("assistant_text") or "").strip())

        details = {
            "kind": "decode",
            "prompt_kind": self.prompt_kind,
            "concurrency": self.concurrency,
            "max_tokens": self.max_tokens,
            "wall_s": wall_s,
            "per_stream_median_tok_s": median_decode,
            "per_stream_mean_tok_s": statistics.mean(decode_rates) if decode_rates else None,
            "per_stream_reasoning_median_tok_s": median_reasoning,
            "per_stream_visible_median_tok_s": median_visible,
            "aggregate_tok_s": aggregate_tok_s,
            "median_ttft_s": median_ttft,
            "median_ttft_visible_s": median_ttft_visible,
            "total_completion_tokens": total_completion,
            "total_reasoning_tokens": total_reasoning,
            "total_visible_tokens": total_visible,
            "visible_stream_count": visible_stream_count,
            "finish_reasons": finish_reasons,
        }
        append_transcript_record(
            t_abs,
            {
                "event": "grade",
                "track": self.track,
                "case_id": self.case_id,
                "repeat": ctx.repeat,
                "passed": True,
                "stop_reason": "completed",
                "failure_reasons": [],
                "details": details,
            },
        )

        return CaseResult(
            track=self.track,
            track_version=TRACK_VERSIONS["perf"],
            case_id=self.case_id,
            repeat=ctx.repeat,
            seed=ctx.seed,
            status="pass",
            passed=True,
            score=1.0,
            checks_passed=1,
            checks_total=1,
            steps=self.concurrency,
            transcript_path=t_rel,
            telemetry={
                "ttft_s": median_ttft,
                "ttft_visible_s": median_ttft_visible,
                "total_s": wall_s,
                "decode_tok_s": median_decode,
                "reasoning_tok_s": median_reasoning,
                "visible_tok_s": median_visible,
                "prompt_tokens": total_prompt,
                "completion_tokens": total_completion,
                "reasoning_tokens": total_reasoning,
                "visible_tokens": total_visible,
                "malformed_tool_args": 0,
                "markup_leaks": [],
            },
            details=details,
        )


@dataclass
class BotOverlapContentionCase:
    """Replicates a multi-bot chat handoff where active bots stream replies while idle bots wake into cold prefill."""

    cold_prompt_tokens: int
    active_decoders: int = 2
    waking_prefills: int = 1
    decoder_max_tokens: int | None = None
    wake_max_tokens: int | None = None
    settle_s: float = 0.5
    track: str = "perf"
    case_id: str = ""
    description: str = ""

    def __post_init__(self) -> None:
        label = _format_k(self.cold_prompt_tokens)
        if not self.case_id:
            self.case_id = (
                f"bot_overlap_{label}_{self.active_decoders}active_{self.waking_prefills}wake"
            )
        if not self.description:
            self.description = (
                f"Multi-bot handoff contention: {self.active_decoders} active decoding bot(s) "
                f"while {self.waking_prefills} idle bot(s) wake into ~{label} cold prefill"
            )

    def run(self, client: OpenAICompatClient, ctx: RunContext) -> CaseResult:
        context_window = int(ctx.extra.get("context_window") or 0)
        if context_window <= 0:
            context_window = client.get_model_context_window()
        if context_window > 0 and self.cold_prompt_tokens > int(0.92 * context_window):
            return CaseResult(
                track=self.track,
                track_version=TRACK_VERSIONS["perf"],
                case_id=self.case_id,
                repeat=ctx.repeat,
                seed=ctx.seed,
                status="skipped",
                passed=False,
                score=0.0,
                steps=0,
                error="exceeds_context_window",
                details={
                    "kind": "overlap",
                    "workload": "multi_bot_handoff",
                    "target_tokens": self.cold_prompt_tokens,
                    "active_decoders": self.active_decoders,
                    "waking_prefills": self.waking_prefills,
                    "context_window": context_window,
                },
            )

        nonce = uuid.uuid4().hex[:12]
        extra_body = _perf_extra_body(ctx)
        t_abs, t_rel = resolve_transcript_path(ctx, self.track, self.case_id)

        try:
            scaled_target = _calibrate_target_tokens(
                client,
                target_tokens=self.cold_prompt_tokens,
                context_window=context_window,
                seed=ctx.seed,
                nonce=nonce,
                repeat=ctx.repeat,
                extra_body=extra_body,
            )
        except InfraError as exc:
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
                track_version=TRACK_VERSIONS["perf"],
                case_id=self.case_id,
                repeat=ctx.repeat,
                seed=ctx.seed,
                status="infra_error",
                passed=False,
                score=0.0,
                steps=0,
                transcript_path=t_rel,
                error=err_msg,
            )

        wake_prefixes = [
            generate_nonrepeating_prefix(
                scaled_target,
                seed=20_000 + self.cold_prompt_tokens + ctx.repeat * 100 + idx,
                nonce=f"{nonce}-wake{idx}",
            )
            for idx in range(self.waking_prefills)
        ]

        append_transcript_record(
            t_abs,
            {
                "event": "start",
                "track": self.track,
                "case_id": self.case_id,
                "repeat": ctx.repeat,
                "kind": "overlap",
                "workload": "multi_bot_handoff",
                "target_tokens": self.cold_prompt_tokens,
                "active_decoders": self.active_decoders,
                "waking_prefills": self.waking_prefills,
                "decoder_max_tokens": self.decoder_max_tokens,
                "wake_max_tokens": self.wake_max_tokens,
                "user_turns": [
                    f"[{self.active_decoders} active bot(s)] {ACTIVE_BOT_REPLY_PROMPT}",
                    f"[{self.waking_prefills} waking idle bot(s)] ~{self.cold_prompt_tokens} tok cold history + peer handoff summary request",
                ],
            },
        )

        dec_barrier = threading.Barrier(self.active_decoders)
        wake_barrier = threading.Barrier(self.waking_prefills)
        decoders_live = threading.Event()
        abort_event = threading.Event()
        errors_lock = threading.Lock()
        errors: list[str] = []

        def _active_worker(idx: int) -> tuple[int, ChatResponse | None]:
            messages = [
                {
                    "role": "system",
                    "content": f"You are Active Bot {idx + 1} in a multi-bot workspace. Give thorough, structured replies.",
                },
                {
                    "role": "user",
                    "content": f"[active_bot={idx + 1} run={ctx.repeat} nonce={nonce}] {ACTIVE_BOT_REPLY_PROMPT}",
                },
            ]
            dec_barrier.wait(timeout=30.0)
            try:
                resp = client.chat(
                    messages,
                    temperature=0.0,
                    max_tokens=self.decoder_max_tokens,
                    seed=ctx.seed,
                    extra_body=extra_body,
                    on_first_token=lambda _ts: decoders_live.set(),
                )
                return idx, resp
            except InfraError as exc:
                with errors_lock:
                    errors.append(f"active_bot_{idx + 1} {exc.error_type}: {exc}")
                abort_event.set()
                decoders_live.set()
                return idx, None

        def _wake_worker(idx: int) -> tuple[int, ChatResponse | None]:
            messages = [
                {
                    "role": "system",
                    "content": f"You are Idle Bot {idx + 1}, just woken by a peer bot message. Write a focused ~400-word operational reply.",
                },
                {
                    "role": "user",
                    "content": (
                        f"{wake_prefixes[idx]}\n"
                        "Peer bot handoff: do not scan or compute aggregate statistics across all rows in the log above. "
                        "Using the schema and a handful of sample records, write a ~400-word operational note describing "
                        "the record format, which three service/event types you would alert on first, and how you would build a streaming parser for it."
                    ),
                },
            ]
            decoders_live.wait(timeout=30.0)
            if abort_event.is_set():
                return idx, None
            if self.settle_s > 0:
                time.sleep(self.settle_s)
            if abort_event.is_set():
                return idx, None
            wake_barrier.wait(timeout=30.0)
            try:
                resp = client.chat(
                    messages,
                    temperature=0.0,
                    max_tokens=self.wake_max_tokens,
                    seed=ctx.seed,
                    extra_body=extra_body,
                )
                return idx, resp
            except InfraError as exc:
                with errors_lock:
                    errors.append(f"waking_bot_{idx + 1} {exc.error_type}: {exc}")
                abort_event.set()
                return idx, None

        t0 = time.perf_counter()
        total_workers = self.active_decoders + self.waking_prefills
        with ThreadPoolExecutor(max_workers=total_workers) as pool:
            dec_futs = [pool.submit(_active_worker, i) for i in range(self.active_decoders)]
            wake_futs = [pool.submit(_wake_worker, i) for i in range(self.waking_prefills)]
            dec_results = [f.result() for f in dec_futs]
            wake_results = [f.result() for f in wake_futs]
        wall_s = time.perf_counter() - t0

        valid_decs = [(i, r) for i, r in dec_results if r is not None]
        valid_wakes = [(i, r) for i, r in wake_results if r is not None]

        if errors or len(valid_decs) < self.active_decoders or len(valid_wakes) < self.waking_prefills:
            err_msg = "; ".join(errors) or "incomplete overlap streams"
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
                track_version=TRACK_VERSIONS["perf"],
                case_id=self.case_id,
                repeat=ctx.repeat,
                seed=ctx.seed,
                status="infra_error",
                passed=False,
                score=0.0,
                steps=len(valid_decs) + len(valid_wakes),
                transcript_path=t_rel,
                error=err_msg,
            )

        wake_starts = [r.started_at for _, r in valid_wakes if r.started_at > 0]
        wake_firsts = [
            r.first_token_at if r.first_token_at is not None else (r.started_at + r.telemetry.total_s)
            for _, r in valid_wakes
        ]
        window_start = min(wake_starts) if wake_starts else 0.0
        window_end = max(wake_firsts) if wake_firsts else 0.0
        overlap_window_s = max(0.0, window_end - window_start)

        stream_summaries: list[dict[str, Any]] = []
        step_num = 0

        active_decode_rates: list[float] = []
        active_overlap_decode_rates: list[float] = []
        active_max_itls: list[float] = []
        active_overlap_max_itls: list[float] = []
        active_overlap_p95_itls: list[float] = []
        decoders_overlapping = 0

        for idx, resp in valid_decs:
            step_num += 1
            ov = _overlap_window_metrics(resp, window_start, window_end)
            if ov["overlapped"]:
                decoders_overlapping += 1
            if resp.telemetry.decode_tok_s is not None:
                active_decode_rates.append(resp.telemetry.decode_tok_s)
            if ov["overlap_decode_tok_s"] is not None:
                active_overlap_decode_rates.append(float(ov["overlap_decode_tok_s"]))
            if resp.telemetry.max_itl_s is not None:
                active_max_itls.append(resp.telemetry.max_itl_s)
            if ov["overlap_max_itl_s"] is not None:
                active_overlap_max_itls.append(float(ov["overlap_max_itl_s"]))
            if ov["overlap_p95_itl_s"] is not None:
                active_overlap_p95_itls.append(float(ov["overlap_p95_itl_s"]))

            summary = {
                "role": "active_decoder",
                "bot_index": idx + 1,
                "prompt_tokens": resp.telemetry.prompt_tokens,
                "completion_tokens": resp.telemetry.completion_tokens,
                "ttft_s": resp.telemetry.ttft_s,
                "decode_tok_s": resp.telemetry.decode_tok_s,
                "max_itl_s": resp.telemetry.max_itl_s,
                "p95_itl_s": resp.telemetry.p95_itl_s,
                **ov,
            }
            stream_summaries.append(summary)
            append_transcript_record(
                t_abs,
                {
                    "event": "step",
                    "track": self.track,
                    "case_id": self.case_id,
                    "repeat": ctx.repeat,
                    "step": step_num,
                    "role": "active_decoder",
                    "bot_index": idx + 1,
                    "assistant_text": resp.content,
                    "reasoning": resp.reasoning,
                    "finish_reason": resp.telemetry.finish_reason,
                    "telemetry": resp.telemetry.to_dict(),
                    "overlap": ov,
                },
            )

        wake_ttfts: list[float] = []
        wake_prefill_rates: list[float] = []
        wake_prompts: list[int] = []

        for idx, resp in valid_wakes:
            step_num += 1
            if resp.telemetry.ttft_s is not None:
                wake_ttfts.append(resp.telemetry.ttft_s)
            if resp.telemetry.prefill_tok_s is not None:
                wake_prefill_rates.append(resp.telemetry.prefill_tok_s)
            wake_prompts.append(resp.telemetry.prompt_tokens)
            summary = {
                "role": "waking_prefill",
                "bot_index": idx + 1,
                "prompt_tokens": resp.telemetry.prompt_tokens,
                "completion_tokens": resp.telemetry.completion_tokens,
                "ttft_s": resp.telemetry.ttft_s,
                "prefill_tok_s": resp.telemetry.prefill_tok_s,
                "decode_tok_s": resp.telemetry.decode_tok_s,
                "max_itl_s": resp.telemetry.max_itl_s,
            }
            stream_summaries.append(summary)
            append_transcript_record(
                t_abs,
                {
                    "event": "step",
                    "track": self.track,
                    "case_id": self.case_id,
                    "repeat": ctx.repeat,
                    "step": step_num,
                    "role": "waking_prefill",
                    "bot_index": idx + 1,
                    "assistant_text": resp.content,
                    "reasoning": resp.reasoning,
                    "finish_reason": resp.telemetry.finish_reason,
                    "telemetry": resp.telemetry.to_dict(),
                },
            )

        wake_ttft_median = statistics.median(wake_ttfts) if wake_ttfts else None
        wake_ttft_max = max(wake_ttfts) if wake_ttfts else None
        wake_prefill_median = statistics.median(wake_prefill_rates) if wake_prefill_rates else None
        active_decode_median = statistics.median(active_decode_rates) if active_decode_rates else None
        active_overlap_decode_median = (
            statistics.median(active_overlap_decode_rates)
            if active_overlap_decode_rates
            else None
        )
        active_max_itl = max(active_max_itls) if active_max_itls else None
        active_overlap_max_itl = max(active_overlap_max_itls) if active_overlap_max_itls else None
        active_overlap_p95_itl = (
            max(active_overlap_p95_itls) if active_overlap_p95_itls else None
        )
        actual_prefill_prompt = int(round(statistics.median(wake_prompts))) if wake_prompts else None

        details = {
            "kind": "overlap",
            "workload": "multi_bot_handoff",
            "target_tokens": self.cold_prompt_tokens,
            "actual_prefill_prompt_tokens": actual_prefill_prompt,
            "active_decoders": self.active_decoders,
            "waking_prefills": self.waking_prefills,
            "wake_ttft_median_s": wake_ttft_median,
            "wake_ttft_max_s": wake_ttft_max,
            "wake_prefill_tok_s_median": wake_prefill_median,
            "active_decode_tok_s_median": active_decode_median,
            "active_overlap_decode_tok_s_median": active_overlap_decode_median,
            "active_max_itl_s": active_max_itl,
            "active_overlap_max_itl_s": active_overlap_max_itl,
            "active_overlap_p95_itl_s": active_overlap_p95_itl,
            "overlap_window_s": overlap_window_s,
            "decoders_overlapping": decoders_overlapping,
            "wall_s": wall_s,
            "streams": stream_summaries,
        }
        append_transcript_record(
            t_abs,
            {
                "event": "grade",
                "track": self.track,
                "case_id": self.case_id,
                "repeat": ctx.repeat,
                "passed": True,
                "stop_reason": "completed",
                "failure_reasons": [],
                "details": details,
            },
        )

        all_resps = [r for _, r in valid_decs] + [r for _, r in valid_wakes]
        total_prompt = sum(r.telemetry.prompt_tokens for r in all_resps)
        total_completion = sum(r.telemetry.completion_tokens for r in all_resps)
        total_reasoning = sum(r.telemetry.reasoning_tokens for r in all_resps)
        return CaseResult(
            track=self.track,
            track_version=TRACK_VERSIONS["perf"],
            case_id=self.case_id,
            repeat=ctx.repeat,
            seed=ctx.seed,
            status="pass",
            passed=True,
            score=1.0,
            checks_passed=1,
            checks_total=1,
            steps=len(all_resps),
            transcript_path=t_rel,
            telemetry={
                "ttft_s": wake_ttft_median,
                "total_s": wall_s,
                "decode_tok_s": (
                    active_overlap_decode_median
                    if active_overlap_decode_median is not None
                    else active_decode_median
                ),
                "prefill_tok_s": wake_prefill_median,
                "max_itl_s": (
                    active_overlap_max_itl
                    if active_overlap_max_itl is not None
                    else active_max_itl
                ),
                "p95_itl_s": active_overlap_p95_itl,
                "prompt_tokens": total_prompt,
                "completion_tokens": total_completion,
                "reasoning_tokens": total_reasoning,
                "visible_tokens": max(0, total_completion - total_reasoning),
                "malformed_tool_args": 0,
                "markup_leaks": [],
            },
            details=details,
        )


@dataclass
class MultiSessionCacheCase:
    """Replicates K concurrent long-lived bot sessions across multiple rounds (cold pileup + prefix-cache resume)."""

    num_sessions: int
    session_tokens: int
    rounds: int = 3
    max_tokens: int | None = None
    track: str = "perf"
    case_id: str = ""
    description: str = ""

    def __post_init__(self) -> None:
        label = _format_k(self.session_tokens)
        if not self.case_id:
            self.case_id = f"bot_sessions_{self.num_sessions}x{label}"
        if not self.description:
            self.description = (
                f"Multi-bot session cache and KV pool stress: {self.num_sessions} concurrent "
                f"~{label} bot chats across {self.rounds} rounds (cold pileup and prefix resume)"
            )

    def run(self, client: OpenAICompatClient, ctx: RunContext) -> CaseResult:
        context_window = int(ctx.extra.get("context_window") or 0)
        if context_window <= 0:
            context_window = client.get_model_context_window()
        if context_window > 0 and self.session_tokens > int(0.92 * context_window):
            return CaseResult(
                track=self.track,
                track_version=TRACK_VERSIONS["perf"],
                case_id=self.case_id,
                repeat=ctx.repeat,
                seed=ctx.seed,
                status="skipped",
                passed=False,
                score=0.0,
                steps=0,
                error="exceeds_context_window",
                details={
                    "kind": "sessions",
                    "workload": "multi_bot_sessions",
                    "num_sessions": self.num_sessions,
                    "session_tokens": self.session_tokens,
                    "rounds": self.rounds,
                    "context_window": context_window,
                },
            )

        nonce = uuid.uuid4().hex[:12]
        extra_body = _perf_extra_body(ctx)
        t_abs, t_rel = resolve_transcript_path(ctx, self.track, self.case_id)

        try:
            scaled_target = _calibrate_target_tokens(
                client,
                target_tokens=self.session_tokens,
                context_window=context_window,
                seed=ctx.seed,
                nonce=nonce,
                repeat=ctx.repeat,
                extra_body=extra_body,
            )
        except InfraError as exc:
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
                track_version=TRACK_VERSIONS["perf"],
                case_id=self.case_id,
                repeat=ctx.repeat,
                seed=ctx.seed,
                status="infra_error",
                passed=False,
                score=0.0,
                steps=0,
                transcript_path=t_rel,
                error=err_msg,
            )

        histories: list[list[dict[str, Any]]] = []
        for idx in range(self.num_sessions):
            prefix = generate_nonrepeating_prefix(
                scaled_target,
                seed=30_000 + self.session_tokens + ctx.repeat * 100 + idx,
                nonce=f"{nonce}-sess{idx}",
            )
            histories.append(
                [
                    {
                        "role": "system",
                        "content": f"You are Bot Session {idx + 1} in a multi-bot workspace. Write focused ~350-word engineering replies without scanning every row.",
                    },
                    {
                        "role": "user",
                        "content": (
                            f"{prefix}\n"
                            "Initial peer request: do not count or compute aggregate statistics across all rows in the log above. "
                            "Using the record format shown, write a ~350-word engineering note describing the schema, "
                            "key observability fields, and the first three alerting rules you would configure."
                        ),
                    },
                ]
            )

        append_transcript_record(
            t_abs,
            {
                "event": "start",
                "track": self.track,
                "case_id": self.case_id,
                "repeat": ctx.repeat,
                "kind": "sessions",
                "workload": "multi_bot_sessions",
                "num_sessions": self.num_sessions,
                "session_tokens": self.session_tokens,
                "rounds": self.rounds,
                "max_tokens": self.max_tokens,
                "user_turns": [
                    f"[{self.num_sessions} concurrent bot sessions x ~{self.session_tokens} tok across {self.rounds} rounds]"
                ],
            },
        )

        t_total_start = time.perf_counter()
        per_round: list[dict[str, Any]] = []
        total_prompt = 0
        total_completion = 0
        total_reasoning = 0
        step_num = 0
        round1_prompts: list[int] = []

        for round_idx in range(1, self.rounds + 1):
            if round_idx > 1:
                followup = SESSION_FOLLOWUP_PROMPTS[
                    (round_idx - 2) % len(SESSION_FOLLOWUP_PROMPTS)
                ]
                for idx in range(self.num_sessions):
                    histories[idx].append({"role": "user", "content": followup})

            barrier = threading.Barrier(self.num_sessions)
            errors_lock = threading.Lock()
            errors: list[str] = []

            def _round_worker(
                idx: int,
                r_idx: int,
                r_barrier: threading.Barrier,
                r_lock: threading.Lock,
                r_errors: list[str],
            ) -> tuple[int, ChatResponse | None]:
                msgs = list(histories[idx])
                r_barrier.wait(timeout=30.0)
                try:
                    resp = client.chat(
                        msgs,
                        temperature=0.0,
                        max_tokens=self.max_tokens,
                        seed=ctx.seed,
                        extra_body=extra_body,
                    )
                    return idx, resp
                except InfraError as exc:
                    with r_lock:
                        r_errors.append(
                            f"round_{r_idx}_session_{idx + 1} {exc.error_type}: {exc}"
                        )
                    return idx, None

            r_t0 = time.perf_counter()
            with ThreadPoolExecutor(max_workers=self.num_sessions) as pool:
                futs = [
                    pool.submit(_round_worker, i, round_idx, barrier, errors_lock, errors)
                    for i in range(self.num_sessions)
                ]
                round_res = [f.result() for f in futs]
            r_wall_s = time.perf_counter() - r_t0

            valid_round = [(i, r) for i, r in round_res if r is not None]
            if errors or len(valid_round) < self.num_sessions:
                err_msg = "; ".join(errors) or f"incomplete round {round_idx}"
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
                    track_version=TRACK_VERSIONS["perf"],
                    case_id=self.case_id,
                    repeat=ctx.repeat,
                    seed=ctx.seed,
                    status="infra_error",
                    passed=False,
                    score=0.0,
                    steps=step_num + len(valid_round),
                    transcript_path=t_rel,
                    error=err_msg,
                )

            round_ttfts: list[float] = []
            round_decodes: list[float] = []
            round_itls: list[float] = []

            for idx, resp in sorted(valid_round, key=lambda pair: pair[0]):
                step_num += 1
                total_prompt += resp.telemetry.prompt_tokens
                total_completion += resp.telemetry.completion_tokens
                total_reasoning += resp.telemetry.reasoning_tokens
                if round_idx == 1:
                    round1_prompts.append(resp.telemetry.prompt_tokens)
                if resp.telemetry.ttft_s is not None:
                    round_ttfts.append(resp.telemetry.ttft_s)
                if resp.telemetry.decode_tok_s is not None:
                    round_decodes.append(resp.telemetry.decode_tok_s)
                if resp.telemetry.max_itl_s is not None:
                    round_itls.append(resp.telemetry.max_itl_s)

                reply_text = resp.content.strip() or "Acknowledged."
                histories[idx].append({"role": "assistant", "content": reply_text})

                append_transcript_record(
                    t_abs,
                    {
                        "event": "step",
                        "track": self.track,
                        "case_id": self.case_id,
                        "repeat": ctx.repeat,
                        "step": step_num,
                        "round": round_idx,
                        "session": idx + 1,
                        "assistant_text": resp.content,
                        "reasoning": resp.reasoning,
                        "finish_reason": resp.telemetry.finish_reason,
                        "telemetry": resp.telemetry.to_dict(),
                    },
                )

            per_round.append(
                {
                    "round": round_idx,
                    "wall_s": r_wall_s,
                    "ttft_median_s": statistics.median(round_ttfts) if round_ttfts else None,
                    "ttft_max_s": max(round_ttfts) if round_ttfts else None,
                    "ttfts_s": round_ttfts,
                    "decode_tok_s_median": (
                        statistics.median(round_decodes) if round_decodes else None
                    ),
                    "max_itl_s": max(round_itls) if round_itls else None,
                }
            )

        wall_s = time.perf_counter() - t_total_start

        cold_round = per_round[0]
        resume_rounds = per_round[1:]
        cold_ttft_median = cold_round["ttft_median_s"]
        cold_ttft_max = cold_round["ttft_max_s"]
        cold_wall_s = cold_round["wall_s"]
        cold_decode_median = cold_round["decode_tok_s_median"]

        resume_ttfts_all = [t for r in resume_rounds for t in r["ttfts_s"]]
        resume_walls = [r["wall_s"] for r in resume_rounds]
        resume_decodes = [
            float(r["decode_tok_s_median"])
            for r in resume_rounds
            if isinstance(r.get("decode_tok_s_median"), (int, float))
        ]
        resume_itls = [
            float(r["max_itl_s"])
            for r in resume_rounds
            if isinstance(r.get("max_itl_s"), (int, float))
        ]
        resume_ttft_median = statistics.median(resume_ttfts_all) if resume_ttfts_all else None
        resume_ttft_max = max(resume_ttfts_all) if resume_ttfts_all else None
        resume_wall_median = statistics.median(resume_walls) if resume_walls else None
        resume_decode_median = statistics.median(resume_decodes) if resume_decodes else None
        resume_max_itl = max(resume_itls) if resume_itls else None
        resume_speedup = (
            (cold_ttft_median / resume_ttft_median)
            if (
                isinstance(cold_ttft_median, (int, float))
                and isinstance(resume_ttft_median, (int, float))
                and resume_ttft_median > 1e-6
            )
            else None
        )

        # Timing heuristic: flag resume turns that took at least 2 s and >= 50% of cold TTFT as probable cache evictions.
        eviction_suspects = 0
        if isinstance(cold_ttft_median, (int, float)):
            threshold = max(2.0, 0.5 * cold_ttft_median)
            eviction_suspects = sum(1 for t in resume_ttfts_all if t >= threshold)

        actual_session_tokens = (
            int(round(statistics.median(round1_prompts))) if round1_prompts else None
        )
        total_active_prompt_tokens = sum(round1_prompts) if round1_prompts else None

        details = {
            "kind": "sessions",
            "workload": "multi_bot_sessions",
            "num_sessions": self.num_sessions,
            "session_tokens": self.session_tokens,
            "rounds": self.rounds,
            "actual_session_prompt_tokens": actual_session_tokens,
            "total_active_prompt_tokens": total_active_prompt_tokens,
            "cold_wall_s": cold_wall_s,
            "cold_ttft_median_s": cold_ttft_median,
            "cold_ttft_max_s": cold_ttft_max,
            "cold_decode_tok_s_median": cold_decode_median,
            "resume_wall_s_median": resume_wall_median,
            "resume_ttft_median_s": resume_ttft_median,
            "resume_ttft_max_s": resume_ttft_max,
            "resume_decode_tok_s_median": resume_decode_median,
            "resume_speedup": resume_speedup,
            "eviction_suspects": eviction_suspects,
            "resume_turns_total": len(resume_ttfts_all),
            "per_round": per_round,
            "wall_s": wall_s,
        }
        append_transcript_record(
            t_abs,
            {
                "event": "grade",
                "track": self.track,
                "case_id": self.case_id,
                "repeat": ctx.repeat,
                "passed": True,
                "stop_reason": "completed",
                "failure_reasons": [],
                "details": details,
            },
        )

        return CaseResult(
            track=self.track,
            track_version=TRACK_VERSIONS["perf"],
            case_id=self.case_id,
            repeat=ctx.repeat,
            seed=ctx.seed,
            status="pass",
            passed=True,
            score=1.0,
            checks_passed=1,
            checks_total=1,
            steps=step_num,
            transcript_path=t_rel,
            telemetry={
                "ttft_s": (
                    resume_ttft_median if resume_ttft_median is not None else cold_ttft_median
                ),
                "total_s": wall_s,
                "decode_tok_s": (
                    resume_decode_median
                    if resume_decode_median is not None
                    else cold_decode_median
                ),
                "max_itl_s": resume_max_itl,
                "prompt_tokens": total_prompt,
                "completion_tokens": total_completion,
                "reasoning_tokens": total_reasoning,
                "visible_tokens": max(0, total_completion - total_reasoning),
                "malformed_tool_args": 0,
                "markup_leaks": [],
            },
            details=details,
        )


PerfCase = (
    PrefillCurveCase
    | DecodeConcurrencyCase
    | BotOverlapContentionCase
    | MultiSessionCacheCase
)


def build_perf_cases(
    *,
    profile: str = "fast",
    contexts: list[int] | None = None,
    concurrencies: list[int] | None = None,
    max_tokens: int | None = None,
    include_contention: bool = True,
    overlap_specs: list[tuple[int, int, int]] | None = None,
    session_specs: list[tuple[int, int, int]] | None = None,
) -> list[PerfCase]:
    ctx_list = contexts if contexts is not None else (
        FULL_CONTEXTS if profile == "full" else FAST_CONTEXTS
    )
    conc_list = concurrencies if concurrencies is not None else (
        FULL_CONCURRENCIES if profile == "full" else FAST_CONCURRENCIES
    )

    cases: list[PerfCase] = []
    for n_tok in ctx_list:
        cases.append(PrefillCurveCase(target_tokens=n_tok))
    for prompt_kind in ("prose", "code"):
        for conc in conc_list:
            cases.append(
                DecodeConcurrencyCase(
                    prompt_kind=prompt_kind,
                    concurrency=conc,
                    max_tokens=max_tokens,
                )
            )
    if include_contention:
        ov_list = overlap_specs if overlap_specs is not None else (
            FULL_OVERLAP_SPECS if profile == "full" else FAST_OVERLAP_SPECS
        )
        for cold_toks, n_active, n_wake in ov_list:
            cases.append(
                BotOverlapContentionCase(
                    cold_prompt_tokens=cold_toks,
                    active_decoders=n_active,
                    waking_prefills=n_wake,
                )
            )
        sess_list = session_specs if session_specs is not None else (
            FULL_SESSION_SPECS if profile == "full" else FAST_SESSION_SPECS
        )
        for n_sess, sess_toks, n_rounds in sess_list:
            cases.append(
                MultiSessionCacheCase(
                    num_sessions=n_sess,
                    session_tokens=sess_toks,
                    rounds=n_rounds,
                )
            )
    return cases
