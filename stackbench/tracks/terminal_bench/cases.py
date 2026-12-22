from __future__ import annotations

import json
import os
import statistics
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from stackbench import TRACK_VERSIONS
from stackbench.budgets import resolve_track_budget, step_max_tokens
from stackbench.client import InfraError, OpenAICompatClient, classify_response_stop_reason
from stackbench.packs import RunContext
from stackbench.sandbox import docker_cp_dir_to_container, docker_daemon_reachable
from stackbench.schema import CaseResult
from stackbench.transcripts import append_transcript_record, resolve_transcript_path

TERMINAL_BENCH_REPO_URL = "https://github.com/laude-institute/terminal-bench-2.git"
TERMINAL_BENCH_ATTRIBUTION = (
    "Terminal-Bench 2.0 (Laude Institute / Stanford, "
    "https://github.com/laude-institute/terminal-bench-2, Apache-2.0)"
)

# Pinned 15-task v0.4 slice spanning git/repo ops, SQL/DB recovery & optimization, ETL,
# financial document extraction, logs, security, text editing, and systems engineering.
TERMINAL_BENCH_V04_SLICE: tuple[str, ...] = (
    "git-leak-recovery",
    "git-multibranch",
    "sanitize-git-repo",
    "db-wal-recovery",
    "sqlite-db-truncate",
    "query-optimize",
    "multi-source-data-merger",
    "financial-document-processor",
    "log-summary-date-ranges",
    "regex-log",
    "fix-code-vulnerability",
    "nginx-request-logging",
    "kv-store-grpc",
    "large-scale-text-editing",
    "write-compressor",
)

TERMINAL_BENCH_SMOKE_SLICE: tuple[str, ...] = (
    "git-multibranch",
    "sqlite-db-truncate",
    "log-summary-date-ranges",
    "multi-source-data-merger",
)

TB_SYSTEM_PROMPT = (
    "You are a senior software and systems engineer working inside a Linux Docker container. "
    "Use `run_bash` to inspect the workspace, edit files, compile/test, and verify every requirement "
    "in the task instructions. When all requirements are verified, stop calling tools and provide a concise final summary."
)

TB_TOOLS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "run_bash",
            "description": "Execute a bash command inside the task container and return stdout, stderr, and exit code.",
            "parameters": {
                "type": "object",
                "properties": {
                    "command": {
                        "type": "string",
                        "description": "Shell command executed via `bash -lc <command>` inside the container.",
                    },
                    "timeout_s": {
                        "type": "integer",
                        "description": "Optional command timeout in seconds (default 90, max 240).",
                    },
                },
                "required": ["command"],
            },
        },
    }
]

DEFAULT_MAX_STEPS = 80
DEFAULT_WALL_TIMEOUT_S = 3_600.0
MAX_CMD_OUTPUT_CHARS = 48_000


def default_terminal_bench_dir() -> Path:
    env = os.environ.get("STACKBENCH_TERMINAL_BENCH_DIR")
    if env:
        return Path(env).expanduser()
    return Path.home() / ".cache" / "stackbench" / "v04" / "terminal-bench-2"


def setup_terminal_bench_repo(dest: Path | None = None, *, ref: str | None = None) -> dict[str, Any]:
    target = (dest or default_terminal_bench_dir()).expanduser().resolve()
    target.parent.mkdir(parents=True, exist_ok=True)
    if (target / ".git").is_dir():
        proc = subprocess.run(
            ["git", "-C", str(target), "fetch", "--depth", "1", "origin"],
            capture_output=True,
            text=True,
            check=False,
        )
        if ref:
            subprocess.run(["git", "-C", str(target), "checkout", ref], capture_output=True, text=True, check=False)
        info = check_terminal_bench_environment(repo_dir=target)
        return {"ok": info["ready"], "cached": True, "stderr": proc.stderr[-300:], **info}

    cmd = ["git", "clone", "--depth", "1", TERMINAL_BENCH_REPO_URL, str(target)]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        return {"ok": False, "error": f"git_clone_failed: {proc.stderr[-500:]}"}
    if ref:
        subprocess.run(["git", "-C", str(target), "checkout", ref], capture_output=True, text=True, check=False)
    info = check_terminal_bench_environment(repo_dir=target)
    return {"ok": info["ready"], "cached": False, **info}


def check_terminal_bench_environment(*, repo_dir: Path | str | None = None) -> dict[str, Any]:
    root = Path(repo_dir).expanduser() if repo_dir else default_terminal_bench_dir()
    available = [slug for slug in TERMINAL_BENCH_V04_SLICE if (root / slug / "environment" / "Dockerfile").is_file()]
    return {
        "ready": len(available) == len(TERMINAL_BENCH_V04_SLICE) and docker_daemon_reachable(),
        "docker_available": docker_daemon_reachable(),
        "repo_dir": str(root),
        "slice_available": len(available),
        "slice_total": len(TERMINAL_BENCH_V04_SLICE),
        "missing": [s for s in TERMINAL_BENCH_V04_SLICE if s not in available],
        "attribution": TERMINAL_BENCH_ATTRIBUTION,
    }


def _truncate_output(text: str, limit: int = MAX_CMD_OUTPUT_CHARS) -> str:
    if len(text) <= limit:
        return text
    half = limit // 2
    return text[:half] + f"\n... [truncated {len(text) - limit} chars] ...\n" + text[-half:]


def _build_task_image(task_dir: Path, slug: str, timeout_s: int = 420) -> tuple[bool, str, str]:
    image_tag = f"stackbench-tb2-{slug}:latest"
    inspect = subprocess.run(["docker", "image", "inspect", image_tag], capture_output=True, check=False)
    if inspect.returncode == 0:
        return True, image_tag, ""
    env_dir = task_dir / "environment"
    proc = subprocess.run(
        ["docker", "build", "-t", image_tag, str(env_dir)],
        capture_output=True,
        text=True,
        timeout=timeout_s,
        check=False,
    )
    if proc.returncode != 0:
        return False, image_tag, (proc.stderr or proc.stdout)[-800:]
    return True, image_tag, ""


def _parse_reward(cid: str, test_rc: int) -> tuple[bool, float, dict[str, Any]]:
    details: dict[str, Any] = {"test_returncode": test_rc}
    # Terminal-Bench 2.0 verifiers write 1/0 to /logs/verifier/reward.txt and/or CTRF JSON.
    r_proc = subprocess.run(
        ["docker", "exec", cid, "sh", "-c", "cat /logs/verifier/reward.txt 2>/dev/null || true"],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    raw_reward = (r_proc.stdout or "").strip()
    if raw_reward:
        try:
            val = float(raw_reward.splitlines()[-1].strip())
            details["reward_txt"] = val
            return val >= 0.999, max(0.0, min(1.0, val)), details
        except ValueError:
            details["reward_txt_raw"] = raw_reward[:100]

    ctrf_proc = subprocess.run(
        ["docker", "exec", cid, "sh", "-c", "cat /logs/verifier/ctrf.json 2>/dev/null || true"],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    ctrf_raw = (ctrf_proc.stdout or "").strip()
    if ctrf_raw:
        try:
            ctrf = json.loads(ctrf_raw)
            summary = ((ctrf.get("results") or {}).get("summary") or {})
            tests_tot = int(summary.get("tests") or 0)
            tests_pass = int(summary.get("passed") or 0)
            details["ctrf_summary"] = summary
            if tests_tot > 0:
                return tests_pass == tests_tot, round(tests_pass / float(tests_tot), 4), details
        except Exception:
            pass

    return test_rc == 0, (1.0 if test_rc == 0 else 0.0), details


@dataclass
class TerminalBenchCase:
    slug: str
    track: str = "terminal_bench"
    case_id: str = ""
    description: str = ""

    def __post_init__(self) -> None:
        if not self.case_id:
            self.case_id = f"tb2_{self.slug}"
        if not self.description:
            self.description = f"Terminal-Bench 2.0 Docker task: {self.slug}"

    def run(self, client: OpenAICompatClient, ctx: RunContext) -> CaseResult:
        if not docker_daemon_reachable():
            return CaseResult(
                track=self.track,
                track_version=TRACK_VERSIONS["terminal_bench"],
                case_id=self.case_id,
                repeat=ctx.repeat,
                seed=ctx.seed,
                status="skipped",
                passed=False,
                score=0.0,
                steps=0,
                error="docker_unavailable",
            )

        repo_dir = Path(str(ctx.extra.get("terminal_bench_dir") or default_terminal_bench_dir())).expanduser()
        task_dir = repo_dir / self.slug
        instr_path = task_dir / "instruction.md"
        tests_dir = task_dir / "tests"
        if not instr_path.is_file() or not (task_dir / "environment" / "Dockerfile").is_file():
            return CaseResult(
                track=self.track,
                track_version=TRACK_VERSIONS["terminal_bench"],
                case_id=self.case_id,
                repeat=ctx.repeat,
                seed=ctx.seed,
                status="skipped",
                passed=False,
                score=0.0,
                steps=0,
                error=f"terminal_bench_task_missing:{self.slug} (run `stackbench v04 setup`)",
            )

        ok_build, image_tag, build_err = _build_task_image(task_dir, self.slug)
        if not ok_build:
            return CaseResult(
                track=self.track,
                track_version=TRACK_VERSIONS["terminal_bench"],
                case_id=self.case_id,
                repeat=ctx.repeat,
                seed=ctx.seed,
                status="infra_error",
                passed=False,
                score=0.0,
                steps=0,
                error=f"docker_build_failed:{build_err}",
            )

        instruction = instr_path.read_text(encoding="utf-8")
        max_steps = int(ctx.extra.get("max_steps") or DEFAULT_MAX_STEPS)
        budget = resolve_track_budget(self.track, ctx.extra)
        wall_budget = budget.wall_timeout_s
        max_case_tokens = budget.max_case_tokens

        t_abs, t_rel = resolve_transcript_path(ctx, self.track, self.case_id)
        append_transcript_record(
            t_abs,
            {
                "event": "start",
                "track": self.track,
                "case_id": self.case_id,
                "repeat": ctx.repeat,
                "slug": self.slug,
                "image": image_tag,
                "max_steps": max_steps,
                "objective_prompt": instruction[:2000],
            },
        )

        # Start container sleeping cleanly; keep memory capped to protect host inference stacks.
        start_proc = subprocess.run(
            [
                "docker",
                "run",
                "-d",
                "--memory=4g",
                "--cpus=4",
                "--pids-limit=512",
                image_tag,
                "sh",
                "-c",
                "mkdir -p /logs/verifier && sleep infinity",
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        if start_proc.returncode != 0 or not start_proc.stdout.strip():
            return CaseResult(
                track=self.track,
                track_version=TRACK_VERSIONS["terminal_bench"],
                case_id=self.case_id,
                repeat=ctx.repeat,
                seed=ctx.seed,
                status="infra_error",
                passed=False,
                score=0.0,
                steps=0,
                error=f"docker_start_failed:{start_proc.stderr[-400:]}",
            )
        cid = start_proc.stdout.strip()

        messages: list[dict[str, Any]] = [
            {"role": "system", "content": TB_SYSTEM_PROMPT},
            {
                "role": "user",
                "content": (
                    f"{instruction}\n\n"
                    f"(Budget: up to {max_steps} tool steps. Verify your solution before finishing.)"
                ),
            },
        ]

        t0 = time.perf_counter()
        deadline = (t0 + wall_budget) if wall_budget > 0 else None
        ttfts: list[float] = []
        decode_rates: list[float] = []
        total_prompt = 0
        total_comp = 0
        total_reason = 0
        malformed_args = 0
        markup_leaks: list[str] = []
        undeclared_tools: list[str] = []
        steps = 0
        stop_reason = "completed"
        completed_cleanly = True
        passed = False
        score = 0.0
        verify_details: dict[str, Any] = {}

        try:
            while True:
                if wall_budget > 0 and (time.perf_counter() - t0) >= wall_budget:
                    stop_reason = "wall_timeout"
                    completed_cleanly = False
                    break
                if max_case_tokens > 0 and total_comp >= max_case_tokens:
                    stop_reason = "token_budget_exceeded"
                    completed_cleanly = False
                    break
                steps += 1
                if steps > max_steps:
                    stop_reason = "step_budget_exceeded"
                    completed_cleanly = False
                    break

                if max_steps - steps == 3:
                    messages.append(
                        {
                            "role": "user",
                            "content": "Notice: 3 tool steps remaining. Finish verifying and wrap up cleanly.",
                        }
                    )

                step_t0 = time.perf_counter()
                resp = client.chat(
                    messages,
                    tools=TB_TOOLS,
                    temperature=ctx.temperature,
                    max_tokens=step_max_tokens(budget, total_comp),
                    seed=ctx.seed,
                    extra_body=ctx.extra.get("extra_body"),
                    deadline=deadline,
                )
                tel = resp.telemetry
                if tel.ttft_s is not None:
                    ttfts.append(tel.ttft_s)
                if tel.decode_tok_s is not None:
                    decode_rates.append(tel.decode_tok_s)
                total_prompt += tel.prompt_tokens
                total_comp += tel.completion_tokens
                total_reason += tel.reasoning_tokens
                malformed_args += tel.malformed_tool_args
                markup_leaks.extend(tel.markup_leaks)
                undeclared_tools.extend(tel.undeclared_tools)

                sr, clean = classify_response_stop_reason(resp)
                if not clean:
                    stop_reason = sr
                    completed_cleanly = False

                assistant_msg: dict[str, Any] = {"role": "assistant", "content": resp.content or ""}
                if resp.tool_calls:
                    assistant_msg["tool_calls"] = [
                        {
                            "id": tc.id,
                            "type": "function",
                            "function": {"name": tc.name, "arguments": tc.arguments_raw},
                        }
                        for tc in resp.tool_calls
                    ]
                messages.append(assistant_msg)

                step_tool_calls: list[dict[str, Any]] = []
                if not resp.tool_calls:
                    append_transcript_record(
                        t_abs,
                        {
                            "event": "step",
                            "step": steps,
                            "elapsed_s": round(time.perf_counter() - t0, 2),
                            "step_s": round(time.perf_counter() - step_t0, 2),
                            "ttft_s": tel.ttft_s,
                            "decode_tok_s": tel.decode_tok_s,
                            "prompt_tokens": tel.prompt_tokens,
                            "completion_tokens": tel.completion_tokens,
                            "reasoning_tokens": tel.reasoning_tokens,
                            "visible_tokens": max(0, tel.completion_tokens - tel.reasoning_tokens),
                            "finish_reason": tel.finish_reason,
                            "stop_reason": sr,
                            "reasoning": resp.reasoning,
                            "assistant_text": resp.content,
                            "tool_calls": [],
                        },
                    )
                    break

                for tc in resp.tool_calls:
                    if tc.name != "run_bash":
                        tool_out = json.dumps({"error": f"Unknown tool: {tc.name}"})
                        step_tool_calls.append(
                            {
                                "name": tc.name,
                                "arguments": tc.arguments if isinstance(tc.arguments, dict) else {},
                                "output": {"ok": False, "error": "unknown_tool"},
                            }
                        )
                    else:
                        args = tc.arguments if isinstance(tc.arguments, dict) else {}
                        cmd_str = str(args.get("command") or "")
                        cmd_timeout = max(10, min(240, int(args.get("timeout_s") or 90)))
                        try:
                            ep = subprocess.run(
                                ["docker", "exec", cid, "bash", "-lc", cmd_str],
                                capture_output=True,
                                text=True,
                                encoding="utf-8",
                                errors="replace",
                                timeout=cmd_timeout,
                                check=False,
                            )
                            if ep.returncode != 0 and "is not running" in (ep.stderr or ""):
                                raise InfraError("container_not_running", (ep.stderr or "").strip())
                            payload = {
                                "returncode": ep.returncode,
                                "stdout": _truncate_output(ep.stdout or ""),
                                "stderr": _truncate_output(ep.stderr or ""),
                            }
                        except subprocess.TimeoutExpired as exc:
                            payload = {
                                "returncode": 124,
                                "stdout": _truncate_output((exc.stdout or b"").decode("utf-8", errors="replace") if isinstance(exc.stdout, bytes) else str(exc.stdout or "")),
                                "stderr": f"command_timed_out_after_{cmd_timeout}s",
                            }
                        tool_out = json.dumps(payload)
                        step_tool_calls.append(
                            {
                                "name": "run_bash",
                                "arguments": {"command": cmd_str},
                                "output": {
                                    "returncode": payload["returncode"],
                                    "stdout": payload["stdout"][:2000],
                                    "stderr": payload["stderr"][:1000],
                                },
                            }
                        )

                    messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": tc.id,
                            "name": tc.name,
                            "content": tool_out,
                        }
                    )

                append_transcript_record(
                    t_abs,
                    {
                        "event": "step",
                        "step": steps,
                        "elapsed_s": round(time.perf_counter() - t0, 2),
                        "step_s": round(time.perf_counter() - step_t0, 2),
                        "ttft_s": tel.ttft_s,
                        "decode_tok_s": tel.decode_tok_s,
                        "prompt_tokens": tel.prompt_tokens,
                        "completion_tokens": tel.completion_tokens,
                        "reasoning_tokens": tel.reasoning_tokens,
                        "visible_tokens": max(0, tel.completion_tokens - tel.reasoning_tokens),
                        "finish_reason": tel.finish_reason,
                        "stop_reason": sr,
                        "reasoning": resp.reasoning,
                        "assistant_text": resp.content,
                        "tool_calls": step_tool_calls,
                    },
                )
                if not clean:
                    break
                if max_case_tokens > 0 and total_comp >= max_case_tokens:
                    stop_reason = "token_budget_exceeded"
                    completed_cleanly = False
                    break

            # Copy hidden tests into /tests inside the container and execute test.sh.
            if completed_cleanly and tests_dir.is_dir():
                docker_cp_dir_to_container(tests_dir, cid, "/tests")
                try:
                    vproc = subprocess.run(
                        ["docker", "exec", cid, "bash", "-lc", "chmod +x /tests/test.sh && bash /tests/test.sh"],
                        capture_output=True,
                        text=True,
                        encoding="utf-8",
                        errors="replace",
                        timeout=300,
                        check=False,
                    )
                    if vproc.returncode != 0 and "is not running" in (vproc.stderr or ""):
                        raise InfraError("container_not_running", (vproc.stderr or "").strip())
                    passed, score, verify_details = _parse_reward(cid, vproc.returncode)
                    verify_details["verify_stdout_tail"] = (vproc.stdout or "")[-1200:]
                    verify_details["verify_stderr_tail"] = (vproc.stderr or "")[-800:]
                except subprocess.TimeoutExpired as exc:
                    passed = False
                    score = 0.0
                    verify_details = {
                        "verifier_timed_out": True,
                        "test_returncode": 124,
                        "verify_stdout_tail": (
                            exc.stdout.decode("utf-8", errors="replace")
                            if isinstance(exc.stdout, bytes)
                            else str(exc.stdout or "")
                        )[-1200:],
                        "verify_stderr_tail": (
                            exc.stderr.decode("utf-8", errors="replace")
                            if isinstance(exc.stderr, bytes)
                            else str(exc.stderr or "")
                        )[-800:],
                    }
        except InfraError:
            raise
        finally:
            subprocess.run(["docker", "rm", "-f", cid], capture_output=True, check=False)

        total_wall = time.perf_counter() - t0
        final_passed = passed and completed_cleanly
        final_score = score if final_passed else 0.0
        failure_reasons = [] if passed else [f"verifier_failed:rc={verify_details.get('test_returncode')}"]
        if not completed_cleanly:
            failure_reasons.append(f"stop_reason:{stop_reason}")

        append_transcript_record(
            t_abs,
            {
                "event": "grade",
                "slug": self.slug,
                "passed": final_passed,
                "score": final_score,
                "completed_cleanly": completed_cleanly,
                "stop_reason": stop_reason,
                "failure_reasons": failure_reasons,
            },
        )

        return CaseResult(
            track=self.track,
            track_version=TRACK_VERSIONS["terminal_bench"],
            case_id=self.case_id,
            repeat=ctx.repeat,
            seed=ctx.seed,
            status="pass" if final_passed else "fail",
            passed=final_passed,
            score=final_score,
            checks_passed=1 if final_passed else 0,
            checks_total=1,
            steps=steps,
            stop_reason=stop_reason,
            completed_cleanly=completed_cleanly,
            transcript_path=t_rel,
            telemetry={
                "ttft_s": statistics.median(ttfts) if ttfts else None,
                "decode_tok_s": statistics.median(decode_rates) if decode_rates else None,
                "total_s": total_wall,
                "prompt_tokens": total_prompt,
                "completion_tokens": total_comp,
                "reasoning_tokens": total_reason,
                "visible_tokens": max(0, total_comp - total_reason),
                "malformed_tool_args": malformed_args,
                "markup_leaks": markup_leaks,
                "undeclared_tools": undeclared_tools,
            },
            details={
                "slug": self.slug,
                "image": image_tag,
                "objective": instruction[:800],
                "verify": verify_details,
                "failure_reasons": failure_reasons,
                "attribution": TERMINAL_BENCH_ATTRIBUTION,
            },
        )


def build_terminal_bench_cases(*, profile: str = "v04") -> list[TerminalBenchCase]:
    slugs = TERMINAL_BENCH_SMOKE_SLICE if profile == "v04-smoke" else TERMINAL_BENCH_V04_SLICE
    return [TerminalBenchCase(slug=s) for s in slugs]
