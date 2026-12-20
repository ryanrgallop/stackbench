from __future__ import annotations

import json
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from stackbench.client import InfraError, OpenAICompatClient
from stackbench.sandbox import (
    DEFAULT_SANDBOX_IMAGE,
    docker_cp_dir_to_container,
    docker_sync_container_dir_to_host,
    resolve_sandbox_mode,
)
from stackbench.schema import sanitize_obj

_STACKBENCH_REPO_ROOT = Path(__file__).resolve().parent.parent.parent

CODE_TOOLS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read a workspace file with 1-based line numbers.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "start_line": {"type": "integer", "default": 1},
                    "end_line": {"type": "integer", "default": 250},
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_files",
            "description": "Search workspace files by regex or substring pattern.",
            "parameters": {
                "type": "object",
                "properties": {
                    "pattern": {"type": "string"},
                    "glob": {"type": "string", "default": "*"},
                },
                "required": ["pattern"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "edit_file",
            "description": "Replace one exact occurrence of target text in a workspace file.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "target": {"type": "string"},
                    "replacement": {"type": "string"},
                },
                "required": ["path", "target", "replacement"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "write_file",
            "description": "Create or overwrite a file inside the workspace.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "content": {"type": "string"},
                },
                "required": ["path", "content"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_command",
            "description": "Run a shell command confined to the workspace with offline network isolation.",
            "parameters": {
                "type": "object",
                "properties": {
                    "cmd": {"type": "string"},
                    "timeout_s": {"type": "integer", "default": 60},
                },
                "required": ["cmd"],
            },
        },
    },
]


class SandboxContainmentError(ValueError):
    pass


def _ancestors(path: Path) -> set[Path]:
    out: set[Path] = set()
    cur = path
    while cur != cur.parent:
        out.add(cur)
        cur = cur.parent
    return out


def _sb_escape(path: Path) -> str:
    return str(path).replace("\\", "\\\\").replace('"', '\\"')


def _build_macos_seatbelt_profile(
    *,
    workspace_root: Path,
    sandbox_tmp: Path,
    python_executable: str | None,
) -> str:
    home_dir = Path.home().resolve()
    repo_root = _STACKBENCH_REPO_ROOT.resolve()
    py_path = Path(python_executable or sys.executable)
    venv_root = py_path.parent.parent.resolve()
    py_real = Path(os.path.realpath(py_path))
    py_runtime_root = py_real.parent.parent.parent.resolve()

    allow_read_roots: list[Path] = [venv_root, py_runtime_root]
    meta_dirs: set[Path] = _ancestors(workspace_root) | _ancestors(sandbox_tmp)
    for root in allow_read_roots:
        meta_dirs |= _ancestors(root)

    lines: list[str] = [
        "(version 1)",
        "(allow default)",
        "(deny network-outbound (remote ip))",
        '(allow network-outbound (remote ip "localhost:*"))',
        f'(deny file-read* file-write* (subpath "{_sb_escape(home_dir)}"))',
        '(deny file-read* file-write* (subpath "/private/tmp"))',
        '(deny file-read* file-write* (subpath "/private/var/folders"))',
    ]
    for d in sorted(meta_dirs):
        lines.append(f'(allow file-read-metadata (literal "{_sb_escape(d)}"))')
    for root in allow_read_roots:
        lines.append(f'(allow file-read* (subpath "{_sb_escape(root)}"))')
    for blocked_sub in ("stackbench", "tests", "results", "fixtures"):
        sub = repo_root / blocked_sub
        if sub.exists():
            lines.append(f'(deny file-read* file-write* (subpath "{_sb_escape(sub)}"))')
    lines.append(f'(allow file-read* file-write* (subpath "{_sb_escape(workspace_root)}"))')
    lines.append(f'(allow file-read* file-write* (subpath "{_sb_escape(sandbox_tmp)}"))')
    return "\n".join(lines) + "\n"


class CodingSandbox:
    """Workspace-confined tool executor with Docker container or OS-level shell isolation."""

    def __init__(
        self,
        workspace_root: Path,
        python_executable: str | None = None,
        *,
        sandbox_mode: str = "auto",
        docker_image: str = DEFAULT_SANDBOX_IMAGE,
    ) -> None:
        self.workspace_root = workspace_root.resolve()
        self.python_executable = python_executable or sys.executable
        self.docker_image = docker_image
        self.sandbox_mode = resolve_sandbox_mode(sandbox_mode, image=docker_image)
        self.edit_apply_attempts = 0
        self.edit_apply_errors = 0
        self.edit_error_log: list[dict[str, str]] = []
        self._sandbox_tmp = Path(tempfile.mkdtemp(prefix="sb_tmp_")).resolve()
        self._seatbelt_path: Path | None = None
        self._container_id: str | None = None

        if self.sandbox_mode == "seatbelt" and sys.platform == "darwin" and Path("/usr/bin/sandbox-exec").is_file():
            sb_profile = _build_macos_seatbelt_profile(
                workspace_root=self.workspace_root,
                sandbox_tmp=self._sandbox_tmp,
                python_executable=self.python_executable,
            )
            sb_file = self._sandbox_tmp / ".sandbox.sb"
            sb_file.write_text(sb_profile, encoding="utf-8")
            self._seatbelt_path = sb_file

    def _ensure_docker_container(self) -> str:
        if self._container_id is not None:
            return self._container_id
        proc = subprocess.run(
            [
                "docker",
                "run",
                "-d",
                "--rm",
                "--network=none",
                "--pids-limit=256",
                "--memory=2g",
                "--cpus=2",
                "-w",
                "/workspace",
                "-e",
                "HTTP_PROXY=http://127.0.0.1:0",
                "-e",
                "HTTPS_PROXY=http://127.0.0.1:0",
                "-e",
                "ALL_PROXY=http://127.0.0.1:0",
                "-e",
                "NO_PROXY=127.0.0.1,localhost",
                "-e",
                "HOME=/tmp",
                "-e",
                "TMPDIR=/tmp",
                "-e",
                "PYTHONPATH=/workspace",
                "-e",
                "PYTHONDONTWRITEBYTECODE=1",
                "-e",
                "GIT_CONFIG_GLOBAL=/dev/null",
                self.docker_image,
                "sleep",
                "7200",
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode != 0 or not proc.stdout.strip():
            raise RuntimeError(f"Failed to start sandbox container: {proc.stderr.strip()}")
        self._container_id = proc.stdout.strip()
        return self._container_id

    def close(self) -> None:
        if self._container_id is not None:
            cid = self._container_id
            self._container_id = None
            subprocess.run(["docker", "rm", "-f", cid], capture_output=True, check=False)
        shutil.rmtree(self._sandbox_tmp, ignore_errors=True)

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

    def resolve_path(self, rel_path: str) -> Path:
        raw = Path(rel_path)
        candidate = (raw if raw.is_absolute() else (self.workspace_root / raw)).resolve()
        if not candidate.is_relative_to(self.workspace_root):
            raise SandboxContainmentError(f"Path escapes workspace root: {rel_path}")
        return candidate

    def read_file(self, path: str, start_line: int = 1, end_line: int = 250) -> dict[str, Any]:
        target = self.resolve_path(path)
        if not target.is_file():
            return {"ok": False, "error": f"file_not_found: {path}"}
        lines = target.read_text(encoding="utf-8", errors="replace").splitlines()
        start = max(1, int(start_line))
        end = max(start, int(end_line))
        slice_lines = lines[start - 1 : end]
        numbered = [f"{idx}: {line}" for idx, line in enumerate(slice_lines, start=start)]
        return {
            "ok": True,
            "path": str(target.relative_to(self.workspace_root)),
            "total_lines": len(lines),
            "start_line": start,
            "end_line": min(end, len(lines)),
            "content": "\n".join(numbered),
        }

    def search_files(self, pattern: str, glob: str = "*", max_matches: int = 100) -> dict[str, Any]:
        try:
            regex = re.compile(pattern)
        except re.error:
            regex = re.compile(re.escape(pattern))

        matches: list[str] = []
        total_matches = 0
        for file_path in sorted(self.workspace_root.rglob(glob)):
            if not file_path.is_file():
                continue
            resolved = file_path.resolve()
            if not resolved.is_relative_to(self.workspace_root):
                continue
            if any(part in {".git", "__pycache__", ".pytest_cache"} for part in file_path.parts):
                continue
            rel = str(file_path.relative_to(self.workspace_root))
            try:
                text = file_path.read_text(encoding="utf-8", errors="ignore")
            except OSError:
                continue
            for lineno, line in enumerate(text.splitlines(), start=1):
                if regex.search(line):
                    total_matches += 1
                    if len(matches) < max_matches:
                        matches.append(f"{rel}:{lineno}:{line}")
        return {
            "ok": True,
            "match_count": total_matches,
            "truncated": total_matches > max_matches,
            "matches": matches,
        }

    def edit_file(self, path: str, target: str, replacement: str) -> dict[str, Any]:
        self.edit_apply_attempts += 1
        try:
            file_path = self.resolve_path(path)
        except SandboxContainmentError as exc:
            self.edit_apply_errors += 1
            self.edit_error_log.append({"path": path, "reason": "containment_error"})
            return {"ok": False, "error": str(exc)}

        if not file_path.is_file():
            self.edit_apply_errors += 1
            self.edit_error_log.append({"path": path, "reason": "file_not_found"})
            return {"ok": False, "error": f"file_not_found: {path}"}

        content = file_path.read_text(encoding="utf-8")
        occurrences = content.count(target)
        if occurrences == 0:
            self.edit_apply_errors += 1
            self.edit_error_log.append({"path": path, "reason": "not_found"})
            return {"ok": False, "error": "not_found"}
        if occurrences > 1:
            self.edit_apply_errors += 1
            self.edit_error_log.append({"path": path, "reason": "ambiguous_match"})
            return {"ok": False, "error": f"ambiguous_match ({occurrences} occurrences)"}

        updated = content.replace(target, replacement, 1)
        file_path.write_text(updated, encoding="utf-8")
        return {"ok": True, "path": str(file_path.relative_to(self.workspace_root))}

    def write_file(self, path: str, content: str) -> dict[str, Any]:
        file_path = self.resolve_path(path)
        file_path.parent.mkdir(parents=True, exist_ok=True)
        file_path.write_text(content, encoding="utf-8")
        return {"ok": True, "path": str(file_path.relative_to(self.workspace_root)), "bytes": len(content.encode("utf-8"))}

    def _build_command_env(self) -> dict[str, str]:
        env = dict(os.environ)
        env["HTTP_PROXY"] = "http://127.0.0.1:0"
        env["HTTPS_PROXY"] = "http://127.0.0.1:0"
        env["ALL_PROXY"] = "http://127.0.0.1:0"
        env["NO_PROXY"] = "127.0.0.1,localhost"
        env["PYTHONPATH"] = str(self.workspace_root)
        env["HOME"] = str(self._sandbox_tmp)
        env["TMPDIR"] = str(self._sandbox_tmp)
        env["GIT_CONFIG_GLOBAL"] = "/dev/null"
        env["GIT_CONFIG_NOSYSTEM"] = "1"

        path_parts: list[str] = []
        if self.python_executable:
            path_parts.append(str(Path(self.python_executable).parent))
        # Prefer direct CommandLineTools/Homebrew git over Apple's xcrun shim to avoid xcrun_db writes.
        for bin_dir in ("/Library/Developer/CommandLineTools/usr/bin", "/opt/homebrew/bin"):
            if Path(bin_dir).is_dir():
                path_parts.append(bin_dir)
        path_parts.append(env.get("PATH", "/usr/bin:/bin"))
        env["PATH"] = os.pathsep.join(path_parts)
        return env

    def run_command(self, cmd: str, timeout_s: int = 60) -> dict[str, Any]:
        if self.sandbox_mode == "docker":
            cid = self._ensure_docker_container()
            subprocess.run(
                ["docker", "exec", cid, "/bin/sh", "-c", "find /workspace -mindepth 1 -maxdepth 1 -exec rm -rf {} +"],
                capture_output=True,
                check=False,
            )
            docker_cp_dir_to_container(
                self.workspace_root,
                cid,
                "/workspace",
                exclude_names={"__pycache__", ".pytest_cache"},
            )
            try:
                proc = subprocess.run(
                    ["docker", "exec", "-w", "/workspace", cid, "/bin/sh", "-c", cmd],
                    capture_output=True,
                    text=True,
                    timeout=max(1, int(timeout_s)),
                    check=False,
                )
                docker_sync_container_dir_to_host(cid, "/workspace", self.workspace_root)
                return {
                    "exit_code": proc.returncode,
                    "stdout": proc.stdout,
                    "stderr": proc.stderr,
                    "timed_out": False,
                }
            except subprocess.TimeoutExpired as exc:
                self._container_id = None
                subprocess.run(["docker", "rm", "-f", cid], capture_output=True, check=False)
                return {
                    "exit_code": -9,
                    "stdout": (exc.stdout or "") if isinstance(exc.stdout, str) else "",
                    "stderr": ((exc.stderr or "") if isinstance(exc.stderr, str) else "") + "\ntimed_out",
                    "timed_out": True,
                }

        env = self._build_command_env()
        if self._seatbelt_path is not None and self._seatbelt_path.is_file():
            argv: list[str] | str = ["/usr/bin/sandbox-exec", "-f", str(self._seatbelt_path), "/bin/sh", "-c", cmd]
            use_shell = False
        elif sys.platform.startswith("linux") and shutil.which("bwrap"):
            home_dir = str(Path.home().resolve())
            repo_root = str(_STACKBENCH_REPO_ROOT.resolve())
            argv = [
                "bwrap",
                "--ro-bind", "/", "/",
                "--dev", "/dev",
                "--proc", "/proc",
                "--tmpfs", "/tmp",
                "--tmpfs", home_dir,
                "--tmpfs", repo_root,
                "--bind", str(self.workspace_root), str(self.workspace_root),
                "--bind", str(self._sandbox_tmp), str(self._sandbox_tmp),
                "--chdir", str(self.workspace_root),
                "/bin/sh", "-c", cmd,
            ]
            use_shell = False
        else:
            argv = cmd
            use_shell = True

        proc = subprocess.Popen(
            argv,
            shell=use_shell,
            cwd=str(self.workspace_root),
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            start_new_session=True,
        )
        timed_out = False
        try:
            stdout, stderr = proc.communicate(timeout=max(1, int(timeout_s)))
            exit_code = proc.returncode
        except subprocess.TimeoutExpired:
            timed_out = True
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            stdout, stderr = proc.communicate()
            exit_code = -9

        return {
            "exit_code": exit_code,
            "stdout": stdout,
            "stderr": stderr,
            "timed_out": timed_out,
        }

    def dispatch(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        try:
            if name == "read_file":
                return self.read_file(
                    path=str(arguments["path"]),
                    start_line=int(arguments.get("start_line", 1)),
                    end_line=int(arguments.get("end_line", 250)),
                )
            if name == "search_files":
                return self.search_files(
                    pattern=str(arguments["pattern"]),
                    glob=str(arguments.get("glob", "*")),
                )
            if name == "edit_file":
                return self.edit_file(
                    path=str(arguments["path"]),
                    target=str(arguments["target"]),
                    replacement=str(arguments["replacement"]),
                )
            if name == "write_file":
                return self.write_file(
                    path=str(arguments["path"]),
                    content=str(arguments["content"]),
                )
            if name == "run_command":
                return self.run_command(
                    cmd=str(arguments["cmd"]),
                    timeout_s=int(arguments.get("timeout_s", 60)),
                )
            return {"ok": False, "error": f"unknown_tool: {name}"}
        except (SandboxContainmentError, KeyError, TypeError, ValueError) as exc:
            return {"ok": False, "error": f"{type(exc).__name__}: {exc}"}


@dataclass
class CodeLoopResult:
    stop_reason: str
    final_message: str
    steps: int
    wall_s: float
    edit_apply_attempts: int
    edit_apply_errors: int
    edit_error_log: list[dict[str, str]]
    telemetry: dict[str, Any] = field(default_factory=dict)
    infra_error: str | None = None
    transcript_path: str | None = None


def _canonical_json(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), default=str)


def _append_transcript_step(transcript_path: Path | None, record: dict[str, Any]) -> None:
    if transcript_path is None:
        return
    transcript_path.parent.mkdir(parents=True, exist_ok=True)
    with transcript_path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(sanitize_obj(record), sort_keys=True) + "\n")
        fh.flush()


def _classify_no_tool_stop(finish_reason: str | None, content: str) -> str:
    fr = (finish_reason or "").strip().lower()
    if fr == "wall_timeout":
        return "wall_timeout"
    if fr == "stream_eof_incomplete":
        return "stream_eof_incomplete"
    if fr == "length":
        return "truncated_length"
    if fr and fr not in {"stop", "end_turn"}:
        return f"abnormal_finish:{fr}"
    if not content.strip():
        return "empty_response_no_tools"
    return "completed"


def _format_system_prompt_with_budget(system_prompt: str, max_steps: int) -> str:
    if max_steps <= 0:
        return system_prompt
    budget_note = (
        f"Turn budget: You have a maximum of {max_steps} assistant turns "
        "(including your final summary without tool calls) to complete this task. "
        "Pace your edits and verification so the workspace is left in a clean, passing state, "
        "and stop with a concise final summary once done."
    )
    if not system_prompt.strip():
        return budget_note
    return f"{system_prompt}\n\n{budget_note}"


def _default_wrap_up_thresholds(max_steps: int) -> tuple[int, ...]:
    thresholds: list[int] = []
    if max_steps >= 30:
        thresholds.append(15)
    if max_steps >= 10:
        thresholds.append(5)
    if max_steps >= 2:
        thresholds.append(1)
    return tuple(thresholds)


def _wrap_up_notice(steps: int, max_steps: int, remaining: int) -> str:
    if remaining == 1:
        return (
            f"Final turn notice ({steps}/{max_steps} turns used, 1 turn remaining): "
            "Do not call any more tools. Respond now with your concise final summary "
            "so the run completes cleanly."
        )
    if remaining <= 5:
        return (
            f"Turn budget notice ({steps}/{max_steps} turns used, {remaining} turns remaining): "
            "Finish any quick verification, leave the workspace passing, and prepare to stop "
            "with your final summary."
        )
    return (
        f"Turn budget notice ({steps}/{max_steps} turns used, {remaining} turns remaining): "
        "Start wrapping up—avoid starting new refactors, finish your remaining fixes and checks, "
        "and stop once tests pass."
    )


def run_code_loop(
    *,
    client: OpenAICompatClient,
    sandbox: CodingSandbox,
    system_prompt: str,
    user_prompt: str,
    max_steps: int = 120,
    wall_timeout_s: float = 0.0,
    loop_repeat_threshold: int = 4,
    wrap_up_thresholds: tuple[int, ...] | None = None,
    temperature: float | None = None,
    seed: int | None = None,
    extra_body: dict[str, Any] | None = None,
    transcript_path: Path | None = None,
    transcript_context: dict[str, Any] | None = None,
) -> CodeLoopResult:
    effective_system_prompt = _format_system_prompt_with_budget(system_prompt, max_steps)
    active_thresholds = set(
        _default_wrap_up_thresholds(max_steps) if wrap_up_thresholds is None else wrap_up_thresholds
    )
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": effective_system_prompt},
        {"role": "user", "content": user_prompt},
    ]

    t0 = time.perf_counter()
    steps = 0
    ttfts: list[float] = []
    decode_rates: list[float] = []
    prompt_tokens = 0
    completion_tokens = 0
    reasoning_tokens = 0
    visible_tokens = 0
    malformed_tool_args = 0
    markup_leaks: list[str] = []
    undeclared_tools: list[str] = []
    final_message = ""
    stop_reason = "completed"
    last_call_sig: tuple[str, str, str] | None = None
    repeat_streak = 0
    consecutive_empty_turns = 0
    max_empty_turn_retries = 2
    ctx_fields = dict(transcript_context or {})
    _append_transcript_step(
        transcript_path,
        {
            "event": "start",
            **ctx_fields,
            "max_steps": max_steps,
            "system_prompt": effective_system_prompt,
            "user_prompt": user_prompt,
        },
    )

    while True:
        if wall_timeout_s > 0 and time.perf_counter() - t0 >= wall_timeout_s:
            stop_reason = "wall_timeout"
            _append_transcript_step(
                transcript_path,
                {**ctx_fields, "step": steps, "elapsed_s": round(time.perf_counter() - t0, 3), "stop_reason": stop_reason},
            )
            break
        if steps >= max_steps:
            stop_reason = "step_budget_exceeded"
            _append_transcript_step(
                transcript_path,
                {**ctx_fields, "step": steps, "elapsed_s": round(time.perf_counter() - t0, 3), "stop_reason": stop_reason},
            )
            break

        steps += 1
        step_t0 = time.perf_counter()
        try:
            resp = client.chat(
                messages,
                tools=CODE_TOOLS,
                temperature=temperature,
                seed=seed,
                extra_body=extra_body,
            )
        except InfraError as exc:
            err_msg = f"{exc.error_type}: {exc}"
            _append_transcript_step(
                transcript_path,
                {
                    **ctx_fields,
                    "step": steps,
                    "elapsed_s": round(time.perf_counter() - t0, 3),
                    "step_s": round(time.perf_counter() - step_t0, 3),
                    "stop_reason": "infra_error",
                    "error": err_msg,
                },
            )
            return CodeLoopResult(
                stop_reason="infra_error",
                final_message="",
                steps=steps,
                wall_s=time.perf_counter() - t0,
                edit_apply_attempts=sandbox.edit_apply_attempts,
                edit_apply_errors=sandbox.edit_apply_errors,
                edit_error_log=list(sandbox.edit_error_log),
                telemetry=_agg_telemetry(
                    ttfts,
                    decode_rates,
                    prompt_tokens,
                    completion_tokens,
                    reasoning_tokens,
                    visible_tokens,
                    malformed_tool_args,
                    markup_leaks,
                    undeclared_tools,
                    time.perf_counter() - t0,
                ),
                infra_error=err_msg,
                transcript_path=str(transcript_path) if transcript_path else None,
            )

        tel = resp.telemetry
        if tel.ttft_s is not None:
            ttfts.append(tel.ttft_s)
        if tel.decode_tok_s is not None:
            decode_rates.append(tel.decode_tok_s)
        prompt_tokens += tel.prompt_tokens
        completion_tokens += tel.completion_tokens
        reasoning_tokens += tel.reasoning_tokens
        visible_tokens += tel.visible_tokens
        malformed_tool_args += tel.malformed_tool_args
        markup_leaks.extend(tel.markup_leaks)
        undeclared_tools.extend(tel.undeclared_tools)

        assistant_msg: dict[str, Any] = {"role": "assistant", "content": resp.content}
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

        if not resp.tool_calls:
            final_message = resp.content
            stop_reason = _classify_no_tool_stop(tel.finish_reason, resp.content)
            will_retry_empty = (
                stop_reason == "empty_response_no_tools"
                and consecutive_empty_turns < max_empty_turn_retries
                and steps < max_steps
            )
            _append_transcript_step(
                transcript_path,
                {
                    **ctx_fields,
                    "step": steps,
                    "elapsed_s": round(time.perf_counter() - t0, 3),
                    "step_s": round(time.perf_counter() - step_t0, 3),
                    "ttft_s": tel.ttft_s,
                    "decode_tok_s": tel.decode_tok_s,
                    "prompt_tokens": tel.prompt_tokens,
                    "completion_tokens": tel.completion_tokens,
                    "reasoning_tokens": tel.reasoning_tokens,
                    "reasoning_chars": len(resp.reasoning),
                    "reasoning": resp.reasoning,
                    "visible_tokens": tel.visible_tokens,
                    "finish_reason": tel.finish_reason,
                    "assistant_text": resp.content,
                    "tool_calls": [],
                    "stop_reason": "empty_response_retry" if will_retry_empty else stop_reason,
                },
            )
            if will_retry_empty:
                consecutive_empty_turns += 1
                messages.append(
                    {
                        "role": "user",
                        "content": (
                            "Your previous turn produced no text and no valid tool call (often caused by "
                            "malformed tool-call JSON). Continue with a valid tool call or provide your final answer."
                        ),
                    }
                )
                continue
            break

        consecutive_empty_turns = 0

        step_tool_records: list[dict[str, Any]] = []
        loop_tripped = False
        for tc in resp.tool_calls:
            if tc.malformed or tc.arguments is None:
                tool_out: dict[str, Any] = {"ok": False, "error": "malformed_tool_arguments_json"}
                norm_args = tc.arguments_raw.strip()
            else:
                tool_out = sandbox.dispatch(tc.name, tc.arguments)
                norm_args = _canonical_json(tc.arguments)

            sig = (tc.name, norm_args, _canonical_json(tool_out))
            if sig == last_call_sig:
                repeat_streak += 1
            else:
                last_call_sig = sig
                repeat_streak = 1

            step_tool_records.append(
                {
                    "id": tc.id,
                    "name": tc.name,
                    "arguments": tc.arguments if not tc.malformed else tc.arguments_raw,
                    "malformed": tc.malformed,
                    "output": tool_out,
                }
            )
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": tc.id,
                    "name": tc.name,
                    "content": json.dumps(tool_out),
                }
            )
            if repeat_streak >= loop_repeat_threshold:
                loop_tripped = True

        remaining = max_steps - steps
        wrap_up_notice: str | None = None
        if not loop_tripped and remaining > 0 and remaining in active_thresholds:
            wrap_up_notice = _wrap_up_notice(steps, max_steps, remaining)
            messages.append({"role": "user", "content": wrap_up_notice})

        step_stop = "loop_detected" if loop_tripped else None
        step_record: dict[str, Any] = {
            **ctx_fields,
            "step": steps,
            "elapsed_s": round(time.perf_counter() - t0, 3),
            "step_s": round(time.perf_counter() - step_t0, 3),
            "ttft_s": tel.ttft_s,
            "decode_tok_s": tel.decode_tok_s,
            "prompt_tokens": tel.prompt_tokens,
            "completion_tokens": tel.completion_tokens,
            "reasoning_tokens": tel.reasoning_tokens,
            "reasoning_chars": len(resp.reasoning),
            "reasoning": resp.reasoning,
            "visible_tokens": tel.visible_tokens,
            "finish_reason": tel.finish_reason,
            "assistant_text": resp.content,
            "tool_calls": step_tool_records,
            "stop_reason": step_stop,
        }
        if wrap_up_notice is not None:
            step_record["wrap_up_notice"] = wrap_up_notice
        _append_transcript_step(transcript_path, step_record)
        if loop_tripped:
            stop_reason = "loop_detected"
            break

    wall_s = time.perf_counter() - t0
    return CodeLoopResult(
        stop_reason=stop_reason,
        final_message=final_message,
        steps=steps,
        wall_s=wall_s,
        edit_apply_attempts=sandbox.edit_apply_attempts,
        edit_apply_errors=sandbox.edit_apply_errors,
        edit_error_log=list(sandbox.edit_error_log),
        telemetry=_agg_telemetry(
            ttfts,
            decode_rates,
            prompt_tokens,
            completion_tokens,
            reasoning_tokens,
            visible_tokens,
            malformed_tool_args,
            markup_leaks,
            undeclared_tools,
            wall_s,
        ),
        transcript_path=str(transcript_path) if transcript_path else None,
    )


def _agg_telemetry(
    ttfts: list[float],
    decode_rates: list[float],
    prompt_tokens: int,
    completion_tokens: int,
    reasoning_tokens: int,
    visible_tokens: int,
    malformed_tool_args: int,
    markup_leaks: list[str],
    undeclared_tools: list[str],
    wall_s: float,
) -> dict[str, Any]:
    import statistics

    return {
        "ttft_s": statistics.median(ttfts) if ttfts else None,
        "decode_tok_s": statistics.median(decode_rates) if decode_rates else None,
        "total_s": wall_s,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "reasoning_tokens": reasoning_tokens,
        "visible_tokens": visible_tokens,
        "malformed_tool_args": malformed_tool_args,
        "markup_leaks": markup_leaks,
        "undeclared_tools": undeclared_tools,
    }
