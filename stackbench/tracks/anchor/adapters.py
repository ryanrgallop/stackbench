from __future__ import annotations

import importlib.util
import json
import os
import re
import shutil
import statistics
import subprocess
import sys
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from stackbench import TRACK_VERSIONS
from stackbench.agents.code_loop import run_code_loop
from stackbench.budgets import TrackBudget, resolve_track_budget, step_max_tokens
from stackbench.client import InfraError, OpenAICompatClient, classify_response_stop_reason
from stackbench.packs import RunContext
from stackbench.sandbox import (
    DEFAULT_SANDBOX_IMAGE,
    docker_cp_dir_to_container,
    resolve_sandbox_mode,
)
from stackbench.schema import CaseResult
from stackbench.transcripts import append_transcript_record, resolve_transcript_path

POLYGLOT_REPO_URL = "https://github.com/Aider-AI/polyglot-benchmark.git"

# Frozen 20-problem fast hard slice across 4 core languages (5 per language).
POLYGLOT_FAST_20: tuple[tuple[str, str], ...] = (
    ("python", "bowling"),
    ("python", "dominoes"),
    ("python", "forth"),
    ("python", "react"),
    ("python", "zebra-puzzle"),
    ("javascript", "book-store"),
    ("javascript", "poker"),
    ("javascript", "forth"),
    ("javascript", "react"),
    ("javascript", "zebra-puzzle"),
    ("go", "poker"),
    ("go", "bowling"),
    ("go", "dominoes"),
    ("go", "forth"),
    ("go", "react"),
    ("cpp", "bank-account"),
    ("cpp", "circular-buffer"),
    ("cpp", "clock"),
    ("cpp", "knapsack"),
    ("cpp", "zebra-puzzle"),
)

# Frozen 60-problem hard-weighted Aider Polyglot slice across 6 languages (10 per language).
POLYGLOT_HARD_60: tuple[tuple[str, str], ...] = (
    ("python", "bowling"),
    ("python", "dominoes"),
    ("python", "forth"),
    ("python", "go-counting"),
    ("python", "pov"),
    ("python", "react"),
    ("python", "rest-api"),
    ("python", "zipper"),
    ("python", "zebra-puzzle"),
    ("python", "sgf-parsing"),
    ("javascript", "book-store"),
    ("javascript", "connect"),
    ("javascript", "poker"),
    ("javascript", "forth"),
    ("javascript", "zipper"),
    ("javascript", "react"),
    ("javascript", "rest-api"),
    ("javascript", "zebra-puzzle"),
    ("javascript", "alphametics"),
    ("javascript", "bowling"),
    ("rust", "bowling"),
    ("rust", "poker"),
    ("rust", "forth"),
    ("rust", "luhn-from"),
    ("rust", "macros"),
    ("rust", "parallel-letter-frequency"),
    ("rust", "react"),
    ("rust", "xorcism"),
    ("rust", "doubly-linked-list"),
    ("rust", "fizzy"),
    ("go", "poker"),
    ("go", "bowling"),
    ("go", "dominoes"),
    ("go", "forth"),
    ("go", "paasio"),
    ("go", "pov"),
    ("go", "react"),
    ("go", "zebra-puzzle"),
    ("go", "connect"),
    ("go", "alphametics"),
    ("java", "affine-cipher"),
    ("java", "bowling"),
    ("java", "dominoes"),
    ("java", "forth"),
    ("java", "pov"),
    ("java", "react"),
    ("java", "zebra-puzzle"),
    ("java", "rest-api"),
    ("java", "sgf-parsing"),
    ("java", "zipper"),
    ("cpp", "bank-account"),
    ("cpp", "circular-buffer"),
    ("cpp", "clock"),
    ("cpp", "dnd-character"),
    ("cpp", "binary-search-tree"),
    ("cpp", "knapsack"),
    ("cpp", "zebra-puzzle"),
    ("cpp", "queen-attack"),
    ("cpp", "linked-list"),
    ("cpp", "parallel-letter-frequency"),
)

# Frozen 50-problem stratified SWE-bench Verified slice across 11 repositories.
SWEBENCH_VERIFIED_SLICE_50: tuple[str, ...] = (
    "astropy__astropy-12907",
    "astropy__astropy-14182",
    "astropy__astropy-14365",
    "astropy__astropy-14995",
    "django__django-11099",
    "django__django-11179",
    "django__django-11848",
    "django__django-12286",
    "django__django-12708",
    "django__django-13401",
    "django__django-13757",
    "django__django-14155",
    "django__django-14580",
    "django__django-15252",
    "django__django-15695",
    "django__django-15814",
    "django__django-16255",
    "django__django-16527",
    "django__django-16873",
    "matplotlib__matplotlib-22835",
    "matplotlib__matplotlib-23476",
    "matplotlib__matplotlib-24149",
    "matplotlib__matplotlib-25332",
    "matplotlib__matplotlib-26020",
    "mwaskom__seaborn-3069",
    "mwaskom__seaborn-3187",
    "pallets__flask-5014",
    "psf__requests-1921",
    "psf__requests-2317",
    "psf__requests-2931",
    "pydata__xarray-4075",
    "pydata__xarray-4629",
    "pydata__xarray-5131",
    "pydata__xarray-6938",
    "pytest-dev__pytest-5262",
    "pytest-dev__pytest-5631",
    "pytest-dev__pytest-7490",
    "pytest-dev__pytest-10356",
    "scikit-learn__scikit-learn-10297",
    "scikit-learn__scikit-learn-13142",
    "scikit-learn__scikit-learn-13496",
    "scikit-learn__scikit-learn-14894",
    "scikit-learn__scikit-learn-25570",
    "sphinx-doc__sphinx-8595",
    "sphinx-doc__sphinx-9230",
    "sphinx-doc__sphinx-10449",
    "sympy__sympy-13480",
    "sympy__sympy-16792",
    "sympy__sympy-18199",
    "sympy__sympy-21847",
)

ALL_POLYGLOT_LANGUAGES: tuple[str, ...] = ("python", "javascript", "rust", "go", "java", "cpp")

_LANG_TOOLCHAIN: dict[str, tuple[str, ...]] = {
    "python": ("python3",),
    "javascript": ("node",),
    "rust": ("cargo",),
    "go": ("go",),
    "java": ("javac",),
    "cpp": ("g++",),
}

_SEARCH_REPLACE_RE = re.compile(
    r"(?:^|\n)(?:```[^\n]*\n)?[ \t]*(?:#[ \t]*)?`?([^\n`<>]+?)`?[ \t]*\n"
    r"<<<<<<< SEARCH[ \t]*\n(.*?)\n?=======[ \t]*\n(.*?)\n?>>>>>>> REPLACE",
    re.DOTALL,
)


@dataclass(frozen=True)
class SearchReplaceBlock:
    path: str
    search: str
    replace: str


def default_polyglot_dir() -> Path:
    env_dir = os.environ.get("STACKBENCH_POLYGLOT_DIR")
    if env_dir:
        return Path(env_dir).expanduser()
    return Path.home() / ".cache" / "stackbench" / "polyglot-benchmark"


def setup_polyglot_repo(dest: Path | None = None, *, ref: str | None = None) -> dict[str, Any]:
    target = (dest or default_polyglot_dir()).expanduser().resolve()
    target.parent.mkdir(parents=True, exist_ok=True)
    if (target / ".git").is_dir():
        proc = subprocess.run(["git", "fetch", "--all", "--tags"], cwd=str(target), capture_output=True, text=True, check=False)
        if proc.returncode != 0:
            return {"ok": False, "path": str(target), "error": proc.stderr.strip() or "git_fetch_failed"}
        if ref:
            chk = subprocess.run(["git", "checkout", ref], cwd=str(target), capture_output=True, text=True, check=False)
            if chk.returncode != 0:
                return {"ok": False, "path": str(target), "error": chk.stderr.strip() or "git_checkout_failed"}
    else:
        cmd = ["git", "clone", "--depth", "1", POLYGLOT_REPO_URL, str(target)]
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if proc.returncode != 0:
            return {"ok": False, "path": str(target), "error": proc.stderr.strip() or "git_clone_failed"}
        if ref:
            subprocess.run(["git", "fetch", "--unshallow"], cwd=str(target), capture_output=True, check=False)
            chk = subprocess.run(["git", "checkout", ref], cwd=str(target), capture_output=True, text=True, check=False)
            if chk.returncode != 0:
                return {"ok": False, "path": str(target), "error": chk.stderr.strip() or "git_checkout_failed"}

    sha = subprocess.run(["git", "rev-parse", "HEAD"], cwd=str(target), capture_output=True, text=True, check=False).stdout.strip()

    # Install shared JS devDependencies (jest/babel) once so JS exercises run offline without per-case npm install.
    js_shared = target / "javascript" / ".npm-shared"
    sample_pkg = target / "javascript" / "exercises" / "practice" / "book-store" / "package.json"
    if shutil.which("npm") and sample_pkg.is_file() and not (js_shared / "node_modules" / ".bin" / "jest").exists():
        js_shared.mkdir(parents=True, exist_ok=True)
        shutil.copy2(sample_pkg, js_shared / "package.json")
        subprocess.run(
            ["npm", "install", "--no-audit", "--no-fund"],
            cwd=str(js_shared),
            capture_output=True,
            text=True,
            check=False,
        )

    return {"ok": True, "path": str(target), "commit": sha}


def check_anchor_environment(*, polyglot_dir: Path | str | None = None) -> dict[str, Any]:
    tools = {
        "python3": shutil.which("python3"),
        "node": shutil.which("node"),
        "go": shutil.which("go"),
        "cargo": shutil.which("cargo"),
        "javac": shutil.which("javac"),
        "g++": shutil.which("g++") or shutil.which("clang++"),
        "cmake": shutil.which("cmake"),
        "docker": shutil.which("docker"),
    }
    # macOS ships a /usr/bin/javac stub that exits non-zero when no JDK is installed.
    if tools["javac"]:
        try:
            proc = subprocess.run([tools["javac"], "-version"], capture_output=True, text=True, timeout=5, check=False)
            if proc.returncode != 0:
                tools["javac"] = None
        except (OSError, subprocess.TimeoutExpired):
            tools["javac"] = None
    docker_daemon_ok = False
    if tools["docker"]:
        try:
            proc = subprocess.run(["docker", "info"], capture_output=True, text=True, timeout=5, check=False)
            docker_daemon_ok = proc.returncode == 0
        except (OSError, subprocess.TimeoutExpired):
            docker_daemon_ok = False

    swebench_installed = importlib.util.find_spec("swebench") is not None
    pdir = Path(polyglot_dir).expanduser() if polyglot_dir else default_polyglot_dir()
    polyglot_configured = pdir.is_dir()

    disk = shutil.disk_usage(Path.home())
    free_disk_gb = round(disk.free / (1024 ** 3), 2)
    available_languages = [
        lang for lang, req in _LANG_TOOLCHAIN.items() if all(tools.get(bin_name) is not None for bin_name in req)
    ]

    return {
        "available": {k: bool(v) for k, v in tools.items()},
        "available_languages": available_languages,
        "polyglot_ready": len(available_languages) == len(ALL_POLYGLOT_LANGUAGES),
        "polyglot_partial_ready": len(available_languages) > 0,
        "polyglot_dir_configured": polyglot_configured,
        "docker_daemon_ok": docker_daemon_ok,
        "swebench_package_installed": swebench_installed,
        "free_disk_gb": free_disk_gb,
        "disk_headroom_ok": free_disk_gb >= 30.0,
        "swebench_ready": bool(tools["docker"] and docker_daemon_ok and swebench_installed and free_disk_gb >= 30.0),
        "polyglot_slice_count": len(POLYGLOT_HARD_60),
        "swebench_slice_count": len(SWEBENCH_VERIFIED_SLICE_50),
    }


def parse_search_replace_blocks(text: str) -> list[SearchReplaceBlock]:
    blocks: list[SearchReplaceBlock] = []
    for m in _SEARCH_REPLACE_RE.finditer(text):
        raw_path = m.group(1).strip().strip("`'\"")
        while raw_path.startswith("./"):
            raw_path = raw_path[2:]
        if not raw_path or (" " in raw_path and "/" not in raw_path and "." not in raw_path):
            continue
        blocks.append(SearchReplaceBlock(path=raw_path, search=m.group(2), replace=m.group(3)))
    return blocks


def apply_search_replace_blocks(
    workspace: Path, blocks: list[SearchReplaceBlock]
) -> tuple[int, int, list[str]]:
    root = workspace.resolve()
    attempts = 0
    errors = 0
    err_msgs: list[str] = []

    for blk in blocks:
        attempts += 1
        target = (root / blk.path).resolve()
        if not target.is_relative_to(root):
            errors += 1
            err_msgs.append(f"containment_error:{blk.path}")
            continue

        if not target.is_file():
            if blk.search.strip() == "":
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_text(blk.replace, encoding="utf-8")
                continue
            errors += 1
            err_msgs.append(f"file_not_found:{blk.path}")
            continue

        content = target.read_text(encoding="utf-8")
        if blk.search == "":
            target.write_text(blk.replace, encoding="utf-8")
            continue
        count = content.count(blk.search)
        if count == 0:
            errors += 1
            err_msgs.append(f"search_not_found:{blk.path}")
            continue
        if count > 1:
            errors += 1
            err_msgs.append(f"search_ambiguous:{blk.path}:{count}")
            continue
        target.write_text(content.replace(blk.search, blk.replace, 1), encoding="utf-8")

    return attempts, errors, err_msgs


def _find_exercise_dir(polyglot_dir: Path, language: str, slug: str) -> Path | None:
    candidates = [
        polyglot_dir / language / "exercises" / "practice" / slug,
        polyglot_dir / language / slug,
    ]
    for c in candidates:
        if c.is_dir():
            return c
    return None


def _discover_starter_files(exercise_dir: Path, language: str) -> list[Path]:
    exts = {
        "python": (".py",),
        "javascript": (".js", ".mjs"),
        "rust": (".rs",),
        "go": (".go",),
        "java": (".java",),
        "cpp": (".cpp", ".h", ".hpp"),
    }.get(language, (".py",))

    found: list[Path] = []
    for p in sorted(exercise_dir.rglob("*")):
        if not p.is_file():
            continue
        if any(part.startswith(".") or part in {"node_modules", "target", "build", "__pycache__"} for part in p.relative_to(exercise_dir).parts):
            continue
        low = p.name.lower()
        if any(tok in low for tok in ("_test.", ".spec.", "test_", "tests.", "test.java", "_test.cpp")):
            continue
        if "test" in [part.lower() for part in p.relative_to(exercise_dir).parts[:-1]]:
            continue
        if p.suffix.lower() in exts:
            found.append(p)
    return found


def _read_exercise_instructions(exercise_dir: Path) -> str:
    parts: list[str] = []
    for rel in (".docs/instructions.md", ".docs/instructions.append.md", "README.md", "INSTRUCTIONS.md"):
        p = exercise_dir / rel
        if p.is_file():
            parts.append(p.read_text(encoding="utf-8", errors="replace").strip())
    return "\n\n".join(parts) if parts else f"Complete the {exercise_dir.name} exercise so all unit tests pass."


def run_language_tests(
    workspace: Path,
    language: str,
    *,
    timeout_s: int = 120,
    sandbox_mode: str = "auto",
    docker_image: str = DEFAULT_SANDBOX_IMAGE,
) -> tuple[bool, str]:
    if language == "python" and resolve_sandbox_mode(sandbox_mode, image=docker_image) == "docker":
        create_proc = subprocess.run(
            [
                "docker",
                "create",
                "--network=none",
                "--pids-limit=256",
                "--memory=2g",
                "--cpus=2",
                "-w",
                "/workspace",
                "-e",
                "PYTHONDONTWRITEBYTECODE=1",
                "-e",
                "HOME=/tmp",
                docker_image,
                "python",
                "-m",
                "pytest",
                "-o",
                "markers=task",
                "-p",
                "no:cacheprovider",
                "-q",
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        if create_proc.returncode != 0 or not create_proc.stdout.strip():
            return False, f"docker_create_failed:{create_proc.stderr.strip()}"
        cid = create_proc.stdout.strip()
        try:
            docker_cp_dir_to_container(workspace, cid, "/workspace", exclude_names={"__pycache__", ".pytest_cache"})
            proc = subprocess.run(
                ["docker", "start", "-a", cid],
                capture_output=True,
                text=True,
                timeout=timeout_s,
                check=False,
            )
        except subprocess.TimeoutExpired:
            return False, f"test_timeout_after_{timeout_s}s"
        except (OSError, RuntimeError) as exc:
            return False, f"test_exec_error:{exc}"
        finally:
            subprocess.run(["docker", "rm", "-f", cid], capture_output=True, check=False)
        combined = (proc.stdout + "\n" + proc.stderr).strip()
        return proc.returncode == 0, combined[-4000:]

    env = dict(os.environ)
    env["HTTP_PROXY"] = "http://127.0.0.1:0"
    env["HTTPS_PROXY"] = "http://127.0.0.1:0"
    env["ALL_PROXY"] = "http://127.0.0.1:0"
    env["NO_PROXY"] = "127.0.0.1,localhost"

    if language == "python":
        cmd: list[str] | str = [sys.executable, "-m", "pytest", "-o", "markers=task", "-q"]
        use_shell = False
    elif language == "javascript":
        cmd = "npm test" if (workspace / "package.json").is_file() else "node --test"
        use_shell = True
        nm_bin = workspace / "node_modules" / ".bin"
        if nm_bin.is_dir():
            env["PATH"] = f"{nm_bin}{os.pathsep}{env.get('PATH', '')}"
    elif language == "go":
        cmd = ["go", "test", "./..."]
        use_shell = False
    elif language == "rust":
        cmd = ["cargo", "test", "--", "--include-ignored"]
        use_shell = False
    elif language == "java":
        cmd = "./gradlew test" if (workspace / "gradlew").is_file() else "gradle test"
        use_shell = True
    elif language == "cpp":
        if (workspace / "CMakeLists.txt").is_file():
            cmd = "cmake -B build -DEXERCISM_RUN_ALL_TESTS=1 && cmake --build build"
        else:
            cmd = "g++ -std=c++17 *.cpp -o test_bin && ./test_bin"
        use_shell = True
    else:
        return False, f"unsupported_language:{language}"

    try:
        proc = subprocess.run(
            cmd,
            shell=use_shell,
            cwd=str(workspace),
            env=env,
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return False, f"test_timeout_after_{timeout_s}s"
    except OSError as exc:
        return False, f"test_exec_error:{exc}"

    combined = (proc.stdout + "\n" + proc.stderr).strip()
    return proc.returncode == 0, combined[-4000:]


@dataclass
class PolyglotExerciseOutcome:
    language: str
    slug: str
    passed: bool
    passed_on_turn: int | None
    edit_attempts: int
    edit_errors: int
    prompt_tokens: int
    completion_tokens: int
    reasoning_tokens: int
    ttfts: list[float] = field(default_factory=list)
    decode_rates: list[float] = field(default_factory=list)
    error: str | None = None


def run_polyglot_exercise(
    *,
    client: OpenAICompatClient,
    exercise_dir: Path,
    language: str,
    slug: str,
    temperature: float | None = None,
    seed: int | None = None,
    extra_body: dict[str, Any] | None = None,
    test_timeout_s: int = 120,
    sandbox_mode: str = "auto",
    transcript_path: Path | None = None,
    transcript_lock: threading.Lock | None = None,
    repeat: int = 0,
    case_id: str = "aider_polyglot",
    budget: TrackBudget | None = None,
) -> PolyglotExerciseOutcome:
    with tempfile.TemporaryDirectory(prefix=f"polyglot_{language}_{slug}_") as tmp_root:
        ws = Path(tmp_root) / slug
        shutil.copytree(exercise_dir, ws)

        if language == "javascript":
            for spec_file in ws.glob("*.spec.js"):
                spec_txt = spec_file.read_text(encoding="utf-8", errors="replace")
                spec_txt = re.sub(r"\bxtest\s*\(", "test(", spec_txt)
                spec_txt = re.sub(r"\bxdescribe\s*\(", "describe(", spec_txt)
                spec_file.write_text(spec_txt, encoding="utf-8")
            shared_nm = exercise_dir.parent.parent.parent / ".npm-shared" / "node_modules"
            if shared_nm.is_dir() and not (ws / "node_modules").exists():
                os.symlink(shared_nm, ws / "node_modules")

        instructions = _read_exercise_instructions(ws)
        starters = _discover_starter_files(ws, language)
        files_blob = "\n\n".join(
            f"FILE: {p.relative_to(ws)}\n```\n{p.read_text(encoding='utf-8', errors='replace')}\n```"
            for p in starters
        )

        system_prompt = (
            "You are a software engineer solving a coding exercise. "
            "Emit edits strictly using SEARCH/REPLACE blocks in this exact format:\n"
            "relative/path/to/file\n"
            "<<<<<<< SEARCH\n"
            "exact existing lines\n"
            "=======\n"
            "replacement lines\n"
            ">>>>>>> REPLACE"
        )
        turn1_prompt = (
            f"Language: {language}\nExercise: {slug}\n\n"
            f"Instructions:\n{instructions}\n\n"
            f"Starter files:\n{files_blob}\n\n"
            "Implement the complete solution using SEARCH/REPLACE blocks."
        )
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": turn1_prompt},
        ]

        edit_attempts = 0
        edit_errors = 0
        prompt_tok = 0
        comp_tok = 0
        reason_tok = 0
        ttfts: list[float] = []
        decode_rates: list[float] = []

        ex_budget = budget or resolve_track_budget("anchor")
        ex_t0 = time.perf_counter()
        ex_deadline = (ex_t0 + ex_budget.wall_timeout_s) if ex_budget.wall_timeout_s > 0 else None

        for turn in (1, 2):
            if ex_deadline is not None and time.perf_counter() >= ex_deadline:
                break
            if ex_budget.max_case_tokens > 0 and comp_tok >= ex_budget.max_case_tokens:
                break
            resp = client.chat(
                messages,
                temperature=temperature,
                max_tokens=step_max_tokens(ex_budget, comp_tok),
                seed=seed,
                extra_body=extra_body,
                deadline=ex_deadline,
            )
            tel = resp.telemetry
            prompt_tok += tel.prompt_tokens
            comp_tok += tel.completion_tokens
            reason_tok += tel.reasoning_tokens
            if tel.ttft_s is not None:
                ttfts.append(tel.ttft_s)
            if tel.decode_tok_s is not None:
                decode_rates.append(tel.decode_tok_s)

            sr, clean = classify_response_stop_reason(resp)
            messages.append({"role": "assistant", "content": resp.content or "(no output)"})
            blocks = parse_search_replace_blocks(resp.content)
            att, errs, err_msgs = apply_search_replace_blocks(ws, blocks)
            edit_attempts += att
            edit_errors += errs

            passed, test_out = (
                run_language_tests(ws, language, timeout_s=test_timeout_s, sandbox_mode=sandbox_mode)
                if clean
                else (False, f"aborted:{sr}")
            )
            step_rec = {
                "event": "step",
                "track": "anchor",
                "case_id": case_id,
                "repeat": repeat,
                "exercise": f"{language}/{slug}",
                "turn": turn,
                "user_prompt": messages[-2]["content"],
                "assistant_text": resp.content,
                "reasoning": resp.reasoning,
                "finish_reason": tel.finish_reason,
                "stop_reason": sr,
                "edit_attempts": att,
                "edit_errors": errs,
                "edit_error_msgs": err_msgs,
                "tests_passed": passed,
                "test_output": test_out,
                "telemetry": tel.to_dict(),
            }
            if transcript_lock is not None:
                with transcript_lock:
                    append_transcript_record(transcript_path, step_rec)
            else:
                append_transcript_record(transcript_path, step_rec)
            if passed and clean:
                return PolyglotExerciseOutcome(
                    language=language,
                    slug=slug,
                    passed=True,
                    passed_on_turn=turn,
                    edit_attempts=edit_attempts,
                    edit_errors=edit_errors,
                    prompt_tokens=prompt_tok,
                    completion_tokens=comp_tok,
                    reasoning_tokens=reason_tok,
                    ttfts=ttfts,
                    decode_rates=decode_rates,
                )
            if not clean:
                break

            if turn == 1:
                err_note = f"\nEdit apply errors: {err_msgs}\n" if err_msgs else ""
                messages.append(
                    {
                        "role": "user",
                        "content": (
                            f"Tests failed on attempt 1.{err_note}\nTest output:\n{test_out}\n\n"
                            "Fix the solution using SEARCH/REPLACE blocks so all tests pass."
                        ),
                    }
                )

        return PolyglotExerciseOutcome(
            language=language,
            slug=slug,
            passed=False,
            passed_on_turn=None,
            edit_attempts=edit_attempts,
            edit_errors=edit_errors,
            prompt_tokens=prompt_tok,
            completion_tokens=comp_tok,
            reasoning_tokens=reason_tok,
            ttfts=ttfts,
            decode_rates=decode_rates,
        )


@dataclass
class AiderPolyglotAnchorCase:
    slice_name: str = "hard60"
    languages: list[str] | None = None
    track: str = "anchor"
    case_id: str = ""
    description: str = ""

    def __post_init__(self) -> None:
        if not self.case_id:
            self.case_id = f"aider_polyglot_{self.slice_name}"
        if not self.description:
            if self.slice_name == "fast20":
                n = len(POLYGLOT_FAST_20)
                self.description = f"Aider Polyglot fast coding anchor ({n} hard problems across installed languages, native 2-turn edit loop)"
            elif self.slice_name == "hard60":
                n = len(POLYGLOT_HARD_60)
                self.description = f"Aider Polyglot coding anchor ({n} problems across 6 languages, native 2-turn edit loop)"
            else:
                self.description = "Aider Polyglot coding anchor (225 problems across 6 languages, native 2-turn edit loop)"

    def _select_exercises(self, poly_dir: Path, langs: list[str]) -> list[tuple[str, str, Path]]:
        selected: list[tuple[str, str, Path]] = []
        if self.slice_name == "full225":
            for lang in langs:
                p_root = poly_dir / lang / "exercises" / "practice"
                base = p_root if p_root.is_dir() else (poly_dir / lang)
                if not base.is_dir():
                    continue
                for ex in sorted(base.iterdir()):
                    if ex.is_dir() and not ex.name.startswith("."):
                        selected.append((lang, ex.name, ex))
            return selected

        lang_set = set(langs)
        if self.slice_name == "fast20":
            seen: set[tuple[str, str]] = set()
            by_lang: dict[str, list[tuple[str, str, Path]]] = {lang: [] for lang in langs}
            for lang, slug in [*POLYGLOT_FAST_20, *POLYGLOT_HARD_60]:
                if lang not in lang_set or (lang, slug) in seen:
                    continue
                ex_dir = _find_exercise_dir(poly_dir, lang, slug)
                if ex_dir is not None:
                    seen.add((lang, slug))
                    by_lang[lang].append((lang, slug, ex_dir))
            # Round-robin across available languages up to 20 exercises.
            target = len(POLYGLOT_FAST_20)
            idx = 0
            while len(selected) < target:
                added = False
                for lang in langs:
                    bucket = by_lang.get(lang) or []
                    if idx < len(bucket) and len(selected) < target:
                        selected.append(bucket[idx])
                        added = True
                if not added:
                    break
                idx += 1
            return selected

        for lang, slug in POLYGLOT_HARD_60:
            if lang not in lang_set:
                continue
            ex_dir = _find_exercise_dir(poly_dir, lang, slug)
            if ex_dir is not None:
                selected.append((lang, slug, ex_dir))
        return selected

    def run(self, client: OpenAICompatClient, ctx: RunContext) -> CaseResult:
        poly_dir_raw = ctx.extra.get("polyglot_dir") or default_polyglot_dir()
        poly_dir = Path(str(poly_dir_raw)).expanduser()
        env_info = check_anchor_environment(polyglot_dir=poly_dir)

        req_langs_raw = ctx.extra.get("languages") or self.languages
        default_langs = ("python", "javascript", "go", "cpp") if self.slice_name == "fast20" else ALL_POLYGLOT_LANGUAGES
        req_langs = [str(x).strip().lower() for x in (req_langs_raw or default_langs)]
        avail_set = set(env_info["available_languages"])
        exec_langs = [lang for lang in req_langs if lang in avail_set]
        if self.slice_name == "fast20" and not req_langs_raw and len(exec_langs) < len(default_langs):
            for fallback_lang in ALL_POLYGLOT_LANGUAGES:
                if fallback_lang in avail_set and fallback_lang not in exec_langs:
                    exec_langs.append(fallback_lang)
        skipped_langs = [lang for lang in req_langs if lang not in avail_set]

        if not poly_dir.is_dir():
            return CaseResult(
                track=self.track,
                track_version=TRACK_VERSIONS["anchor"],
                case_id=self.case_id,
                repeat=ctx.repeat,
                seed=ctx.seed,
                status="skipped",
                passed=False,
                score=0.0,
                steps=0,
                error="polyglot_dir_not_found (run `stackbench anchor setup-polyglot` or set STACKBENCH_POLYGLOT_DIR)",
                details={"env": env_info, "languages_requested": req_langs},
            )

        if not exec_langs:
            return CaseResult(
                track=self.track,
                track_version=TRACK_VERSIONS["anchor"],
                case_id=self.case_id,
                repeat=ctx.repeat,
                seed=ctx.seed,
                status="skipped",
                passed=False,
                score=0.0,
                steps=0,
                error=f"missing_toolchains_for_requested_languages: {', '.join(skipped_langs)}",
                details={"env": env_info, "languages_requested": req_langs, "languages_skipped": skipped_langs},
            )

        exercises = self._select_exercises(poly_dir, exec_langs)
        if not exercises:
            return CaseResult(
                track=self.track,
                track_version=TRACK_VERSIONS["anchor"],
                case_id=self.case_id,
                repeat=ctx.repeat,
                seed=ctx.seed,
                status="skipped",
                passed=False,
                score=0.0,
                steps=0,
                error="no_matching_polyglot_exercises_found",
                details={"languages_executed": exec_langs},
            )

        t_abs, t_rel = resolve_transcript_path(ctx, self.track, self.case_id)
        append_transcript_record(
            t_abs,
            {
                "event": "start",
                "track": self.track,
                "case_id": self.case_id,
                "repeat": ctx.repeat,
                "slice_name": self.slice_name,
                "languages_executed": exec_langs,
                "exercises": [f"{lang}/{slug}" for lang, slug, _ in exercises],
            },
        )

        t0 = time.perf_counter()
        outcomes: list[PolyglotExerciseOutcome] = []
        per_lang: dict[str, dict[str, int]] = {}
        ttfts: list[float] = []
        decode_rates: list[float] = []
        total_prompt = 0
        total_comp = 0
        total_reason = 0
        total_attempts = 0
        total_errors = 0
        passed_t1 = 0
        passed_t2 = 0

        tx_lock = threading.Lock()
        req_workers = max(1, int(ctx.extra.get("workers") or 1))
        llm_cap = int(ctx.extra.get("llm_concurrency") or 0)
        if llm_cap > 0:
            req_workers = min(req_workers, llm_cap)
        max_workers = max(1, min(req_workers, len(exercises)))
        sandbox_mode = str(ctx.extra.get("sandbox", "auto"))
        ex_budget = resolve_track_budget(self.track, ctx.extra)

        def _run_ex(item: tuple[str, str, Path]) -> PolyglotExerciseOutcome:
            lang, slug, ex_dir = item
            return run_polyglot_exercise(
                client=client,
                exercise_dir=ex_dir,
                language=lang,
                slug=slug,
                temperature=ctx.temperature,
                seed=ctx.seed,
                extra_body=ctx.extra.get("extra_body"),
                sandbox_mode=sandbox_mode,
                transcript_path=t_abs,
                transcript_lock=tx_lock,
                repeat=ctx.repeat,
                case_id=self.case_id,
                budget=ex_budget,
            )

        try:
            if max_workers == 1:
                outcomes = [_run_ex(item) for item in exercises]
            else:
                ordered: dict[int, PolyglotExerciseOutcome] = {}
                with ThreadPoolExecutor(max_workers=max_workers) as pool:
                    fut_map = {pool.submit(_run_ex, item): idx for idx, item in enumerate(exercises)}
                    for fut in as_completed(fut_map):
                        ordered[fut_map[fut]] = fut.result()
                outcomes = [ordered[i] for i in range(len(exercises))]
        except InfraError as exc:
            err_msg = f"{exc.error_type}: {exc}"
            with tx_lock:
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
                track_version=TRACK_VERSIONS["anchor"],
                case_id=self.case_id,
                repeat=ctx.repeat,
                seed=ctx.seed,
                status="infra_error",
                passed=False,
                score=0.0,
                steps=len(outcomes),
                transcript_path=t_rel,
                error=err_msg,
            )

        for out in outcomes:
            bucket = per_lang.setdefault(out.language, {"passed": 0, "total": 0})
            bucket["total"] += 1
            if out.passed:
                bucket["passed"] += 1
                if out.passed_on_turn == 1:
                    passed_t1 += 1
                else:
                    passed_t2 += 1
            total_prompt += out.prompt_tokens
            total_comp += out.completion_tokens
            total_reason += out.reasoning_tokens
            total_attempts += out.edit_attempts
            total_errors += out.edit_errors
            ttfts.extend(out.ttfts)
            decode_rates.extend(out.decode_rates)

        n_passed = sum(1 for o in outcomes if o.passed)
        n_total = len(outcomes)
        failed_ex = [f"{o.language}/{o.slug}" for o in outcomes if not o.passed]
        append_transcript_record(
            t_abs,
            {
                "event": "grade",
                "track": self.track,
                "case_id": self.case_id,
                "repeat": ctx.repeat,
                "passed": n_passed == n_total,
                "checks_passed": n_passed,
                "checks_total": n_total,
                "stop_reason": "completed",
                "failure_reasons": failed_ex,
                "per_language": per_lang,
            },
        )
        return CaseResult(
            track=self.track,
            track_version=TRACK_VERSIONS["anchor"],
            case_id=self.case_id,
            repeat=ctx.repeat,
            seed=ctx.seed,
            status="pass" if n_passed == n_total else "fail",
            passed=n_passed == n_total,
            score=n_passed / float(n_total),
            checks_passed=n_passed,
            checks_total=n_total,
            edit_apply_attempts=total_attempts,
            edit_apply_errors=total_errors,
            steps=n_total,
            transcript_path=t_rel,
            telemetry={
                "ttft_s": statistics.median(ttfts) if ttfts else None,
                "decode_tok_s": statistics.median(decode_rates) if decode_rates else None,
                "total_s": round(time.perf_counter() - t0, 3),
                "prompt_tokens": total_prompt,
                "completion_tokens": total_comp,
                "reasoning_tokens": total_reason,
                "visible_tokens": max(0, total_comp - total_reason),
            },
            details={
                "slice_name": self.slice_name,
                "languages_requested": req_langs,
                "languages_executed": exec_langs,
                "languages_skipped_missing_toolchain": skipped_langs,
                "passed_turn1": passed_t1,
                "passed_turn2": passed_t2,
                "per_language": per_lang,
                "failed_exercises": failed_ex,
            },
        )


class DockerCodingSandbox:
    """CodingSandbox-compatible executor operating inside an offline SWE-bench Docker container."""

    def __init__(self, container_id: str, workdir: str = "/testbed") -> None:
        self.container_id = container_id
        self.workdir = workdir
        self.edit_apply_attempts = 0
        self.edit_apply_errors = 0
        self.edit_error_log: list[dict[str, str]] = []

    def _exec(self, cmd: list[str], *, input_text: str | None = None, timeout_s: int = 60) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            ["docker", "exec", "-i", "-w", self.workdir, self.container_id, *cmd],
            input=input_text,
            capture_output=True,
            text=True,
            timeout=max(1, int(timeout_s)),
            check=False,
        )

    def _safe_rel(self, path: str) -> str | None:
        raw = path.strip()
        if not raw or raw.startswith("/") or ".." in Path(raw).parts:
            return None
        return raw

    def dispatch(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        if name == "read_file":
            rel = self._safe_rel(str(arguments.get("path", "")))
            if not rel:
                return {"ok": False, "error": "invalid_path"}
            start = max(1, int(arguments.get("start_line", 1)))
            end = max(start, int(arguments.get("end_line", 250)))
            py = (
                "import pathlib, json, sys; p = pathlib.Path(sys.argv[1]); "
                "lines = p.read_text(encoding='utf-8', errors='replace').splitlines(); "
                "s, e = int(sys.argv[2]), int(sys.argv[3]); "
                "out = '\\n'.join(f'{i}: {l}' for i, l in enumerate(lines[s-1:e], start=s)); "
                "print(json.dumps({'ok': True, 'total_lines': len(lines), 'content': out}))"
            )
            proc = self._exec(["python3", "-c", py, rel, str(start), str(end)])
            if proc.returncode != 0:
                return {"ok": False, "error": proc.stderr.strip() or "read_failed"}
            return json.loads(proc.stdout)

        if name == "search_files":
            pattern = str(arguments.get("pattern", ""))
            glob = str(arguments.get("glob", "*"))
            proc = self._exec(["grep", "-rn", f"--include={glob}", "--exclude-dir=.git", pattern, "."])
            lines = [ln for ln in proc.stdout.splitlines() if ln][:100]
            return {"ok": True, "match_count": len(lines), "matches": lines}

        if name == "edit_file":
            self.edit_apply_attempts += 1
            rel = self._safe_rel(str(arguments.get("path", "")))
            if not rel:
                self.edit_apply_errors += 1
                self.edit_error_log.append({"path": str(arguments.get("path", "")), "reason": "containment_error"})
                return {"ok": False, "error": "invalid_path"}
            payload = json.dumps({"path": rel, "target": str(arguments["target"]), "replacement": str(arguments["replacement"])})
            py = (
                "import json, pathlib, sys; d = json.loads(sys.stdin.read()); p = pathlib.Path(d['path']); "
                "txt = p.read_text(encoding='utf-8'); c = txt.count(d['target']); "
                "print(json.dumps({'ok': False, 'error': 'not_found'})) if c == 0 else "
                "(print(json.dumps({'ok': False, 'error': f'ambiguous_match ({c})'})) if c > 1 else "
                "(p.write_text(txt.replace(d['target'], d['replacement'], 1), encoding='utf-8'), print(json.dumps({'ok': True}))))"
            )
            proc = self._exec(["python3", "-c", py], input_text=payload)
            if proc.returncode != 0:
                self.edit_apply_errors += 1
                self.edit_error_log.append({"path": rel, "reason": "exec_error"})
                return {"ok": False, "error": proc.stderr.strip() or "edit_failed"}
            res = json.loads(proc.stdout)
            if not res.get("ok"):
                self.edit_apply_errors += 1
                self.edit_error_log.append({"path": rel, "reason": str(res.get("error", "edit_failed"))})
            return res

        if name == "write_file":
            rel = self._safe_rel(str(arguments.get("path", "")))
            if not rel:
                return {"ok": False, "error": "invalid_path"}
            py = (
                "import pathlib, sys; p = pathlib.Path(sys.argv[1]); "
                "p.parent.mkdir(parents=True, exist_ok=True); p.write_text(sys.stdin.read(), encoding='utf-8')"
            )
            proc = self._exec(["python3", "-c", py, rel], input_text=str(arguments.get("content", "")))
            if proc.returncode != 0:
                return {"ok": False, "error": proc.stderr.strip() or "write_failed"}
            return {"ok": True, "path": rel}

        if name == "run_command":
            cmd = str(arguments.get("cmd", ""))
            timeout_s = int(arguments.get("timeout_s", 60))
            try:
                proc = self._exec(["bash", "-lc", cmd], timeout_s=timeout_s)
                return {"exit_code": proc.returncode, "stdout": proc.stdout[-8000:], "stderr": proc.stderr[-4000:], "timed_out": False}
            except subprocess.TimeoutExpired:
                return {"exit_code": -9, "stdout": "", "stderr": "timed_out", "timed_out": True}

        return {"ok": False, "error": f"unknown_tool: {name}"}

    def extract_git_diff(self) -> str:
        proc = self._exec(["git", "diff"])
        return proc.stdout


def _load_swebench_instances(instance_ids: tuple[str, ...]) -> dict[str, dict[str, Any]]:
    dataset_path = os.environ.get("STACKBENCH_SWEBENCH_DATASET")
    wanted = set(instance_ids)
    records: dict[str, dict[str, Any]] = {}
    if dataset_path and Path(dataset_path).is_file():
        for line in Path(dataset_path).read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            iid = str(rec.get("instance_id", ""))
            if iid in wanted:
                records[iid] = rec
        return records

    from datasets import load_dataset  # type: ignore[import-not-found]

    ds = load_dataset("princeton-nlp/SWE-bench_Verified", split="test")
    for rec in ds:
        iid = str(rec.get("instance_id", ""))
        if iid in wanted:
            records[iid] = dict(rec)
    return records


@dataclass
class SweBenchVerifiedAnchorCase:
    max_steps: int = 80
    wall_timeout_s: float = 1800.0
    track: str = "anchor"
    case_id: str = "swebench_verified_slice50"
    description: str = "SWE-bench Verified 50-problem stratified Docker anchor driving code_loop + official swebench grader"

    def run(self, client: OpenAICompatClient, ctx: RunContext) -> CaseResult:
        env_info = check_anchor_environment()
        if not env_info["available"]["docker"]:
            return CaseResult(
                track=self.track,
                track_version=TRACK_VERSIONS["anchor"],
                case_id=self.case_id,
                repeat=ctx.repeat,
                seed=ctx.seed,
                status="skipped",
                passed=False,
                score=0.0,
                steps=0,
                error="docker_not_available",
                details={"env": env_info, "instance_count": len(SWEBENCH_VERIFIED_SLICE_50)},
            )
        if not env_info["docker_daemon_ok"]:
            return CaseResult(
                track=self.track,
                track_version=TRACK_VERSIONS["anchor"],
                case_id=self.case_id,
                repeat=ctx.repeat,
                seed=ctx.seed,
                status="skipped",
                passed=False,
                score=0.0,
                steps=0,
                error="docker_daemon_not_running",
                details={"env": env_info, "instance_count": len(SWEBENCH_VERIFIED_SLICE_50)},
            )
        if not env_info["swebench_package_installed"]:
            return CaseResult(
                track=self.track,
                track_version=TRACK_VERSIONS["anchor"],
                case_id=self.case_id,
                repeat=ctx.repeat,
                seed=ctx.seed,
                status="skipped",
                passed=False,
                score=0.0,
                steps=0,
                error="swebench_harness_package_not_installed (pip install swebench)",
                details={"env": env_info, "instance_count": len(SWEBENCH_VERIFIED_SLICE_50)},
            )
        if not env_info["disk_headroom_ok"]:
            return CaseResult(
                track=self.track,
                track_version=TRACK_VERSIONS["anchor"],
                case_id=self.case_id,
                repeat=ctx.repeat,
                seed=ctx.seed,
                status="skipped",
                passed=False,
                score=0.0,
                steps=0,
                error=f"insufficient_disk_headroom:{env_info['free_disk_gb']}GB",
                details={"env": env_info},
            )

        try:
            instances = _load_swebench_instances(SWEBENCH_VERIFIED_SLICE_50)
        except Exception as exc:
            return CaseResult(
                track=self.track,
                track_version=TRACK_VERSIONS["anchor"],
                case_id=self.case_id,
                repeat=ctx.repeat,
                seed=ctx.seed,
                status="skipped",
                passed=False,
                score=0.0,
                steps=0,
                error=f"swebench_dataset_unavailable: {exc}",
                details={"env": env_info},
            )

        t_abs, t_rel = resolve_transcript_path(ctx, self.track, self.case_id)
        t0 = time.perf_counter()
        with tempfile.TemporaryDirectory(prefix="swebench_run_") as tmp_root:
            tmp = Path(tmp_root)
            preds_path = tmp / "predictions.jsonl"
            total_prompt = 0
            total_comp = 0
            total_reason = 0
            total_attempts = 0
            total_errors = 0
            ttfts: list[float] = []
            decode_rates: list[float] = []
            predictions: list[dict[str, str]] = []

            for iid in SWEBENCH_VERIFIED_SLICE_50:
                rec = instances.get(iid)
                if not rec:
                    continue
                image = f"swebench/sweb.eval.x86_64.{iid.replace('__', '_1776_')}:latest"
                cid_proc = subprocess.run(
                    ["docker", "run", "-d", "--rm", "--network=none", image, "sleep", "infinity"],
                    capture_output=True,
                    text=True,
                    check=False,
                )
                if cid_proc.returncode != 0:
                    predictions.append({"instance_id": iid, "model_name_or_path": client.model, "model_patch": ""})
                    continue
                cid = cid_proc.stdout.strip()
                try:
                    sandbox = DockerCodingSandbox(container_id=cid, workdir="/testbed")
                    loop_res = run_code_loop(
                        client=client,
                        sandbox=sandbox,  # type: ignore[arg-type]
                        system_prompt=(
                            "You are fixing a real bug in the repository at /testbed. "
                            "Inspect files, make minimal clean edits, verify with pytest/tests, and stop when done."
                        ),
                        user_prompt=f"Issue ({iid}):\n\n{rec.get('problem_statement', '')}",
                        max_steps=int(ctx.extra.get("max_steps", self.max_steps)),
                        wall_timeout_s=float(ctx.extra.get("wall_timeout_s", self.wall_timeout_s)),
                        temperature=ctx.temperature,
                        seed=ctx.seed,
                        extra_body=ctx.extra.get("extra_body"),
                        transcript_path=t_abs,
                        transcript_context={"track": self.track, "case_id": self.case_id, "instance_id": iid},
                    )
                    diff_text = sandbox.extract_git_diff()
                    predictions.append(
                        {"instance_id": iid, "model_name_or_path": client.model, "model_patch": diff_text}
                    )
                    total_prompt += int(loop_res.telemetry.get("prompt_tokens", 0))
                    total_comp += int(loop_res.telemetry.get("completion_tokens", 0))
                    total_reason += int(loop_res.telemetry.get("reasoning_tokens", 0))
                    total_attempts += loop_res.edit_apply_attempts
                    total_errors += loop_res.edit_apply_errors
                    if isinstance(loop_res.telemetry.get("ttft_s"), (int, float)):
                        ttfts.append(float(loop_res.telemetry["ttft_s"]))
                    if isinstance(loop_res.telemetry.get("decode_tok_s"), (int, float)):
                        decode_rates.append(float(loop_res.telemetry["decode_tok_s"]))
                finally:
                    subprocess.run(["docker", "rm", "-f", cid], capture_output=True, check=False)

            preds_path.write_text(
                "\n".join(json.dumps(p) for p in predictions) + "\n",
                encoding="utf-8",
            )
            run_id = f"stackbench_swe_{ctx.repeat}"
            eval_proc = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "swebench.harness.run_evaluation",
                    "--dataset_name",
                    "princeton-nlp/SWE-bench_Verified",
                    "--predictions_path",
                    str(preds_path),
                    "--max_workers",
                    "4",
                    "--run_id",
                    run_id,
                ],
                cwd=str(tmp),
                capture_output=True,
                text=True,
                check=False,
            )
            resolved_ids: list[str] = []
            for rep_file in tmp.glob(f"*{run_id}*.json"):
                try:
                    rep = json.loads(rep_file.read_text(encoding="utf-8"))
                    if isinstance(rep.get("resolved_ids"), list):
                        resolved_ids = [str(x) for x in rep["resolved_ids"]]
                        break
                except Exception:
                    continue

            n_total = len(predictions)
            n_passed = len(resolved_ids)
            unresolved_ids = [p["instance_id"] for p in predictions if p["instance_id"] not in set(resolved_ids)]
            append_transcript_record(
                t_abs,
                {
                    "event": "grade",
                    "track": self.track,
                    "case_id": self.case_id,
                    "repeat": ctx.repeat,
                    "passed": n_total > 0 and n_passed == n_total,
                    "checks_passed": n_passed,
                    "checks_total": n_total,
                    "stop_reason": "completed",
                    "failure_reasons": unresolved_ids,
                },
            )
            return CaseResult(
                track=self.track,
                track_version=TRACK_VERSIONS["anchor"],
                case_id=self.case_id,
                repeat=ctx.repeat,
                seed=ctx.seed,
                status="pass" if n_total > 0 and n_passed == n_total else "fail",
                passed=n_total > 0 and n_passed == n_total,
                score=(n_passed / float(n_total)) if n_total else 0.0,
                checks_passed=n_passed,
                checks_total=n_total,
                edit_apply_attempts=total_attempts,
                edit_apply_errors=total_errors,
                steps=n_total,
                transcript_path=t_rel,
                telemetry={
                    "ttft_s": statistics.median(ttfts) if ttfts else None,
                    "decode_tok_s": statistics.median(decode_rates) if decode_rates else None,
                    "total_s": round(time.perf_counter() - t0, 3),
                    "prompt_tokens": total_prompt,
                    "completion_tokens": total_comp,
                    "reasoning_tokens": total_reason,
                    "visible_tokens": max(0, total_comp - total_reason),
                },
                details={
                    "resolved_ids": resolved_ids,
                    "tokens_per_solved_issue": (total_comp / n_passed) if n_passed else None,
                    "reasoning_token_ratio": (total_reason / total_comp) if total_comp else 0.0,
                    "eval_returncode": eval_proc.returncode,
                },
            )


def build_anchor_cases(
    *,
    profile: str = "fast",
    include_polyglot: bool = False,
    include_swebench: bool = False,
    languages: list[str] | None = None,
) -> list[AiderPolyglotAnchorCase | SweBenchVerifiedAnchorCase]:
    cases: list[AiderPolyglotAnchorCase | SweBenchVerifiedAnchorCase] = []
    if profile == "v04":
        langs = languages or ["python", "javascript", "go", "cpp"]
        cases.append(AiderPolyglotAnchorCase(slice_name="hard60", languages=langs))
    elif profile == "v04-smoke":
        langs = languages or ["python", "javascript", "go", "cpp"]
        cases.append(AiderPolyglotAnchorCase(slice_name="fast20", languages=langs))
    elif profile == "fast":
        slice_name = "hard60" if include_polyglot else "fast20"
        cases.append(AiderPolyglotAnchorCase(slice_name=slice_name, languages=languages))
    elif include_polyglot or profile == "full":
        slice_name = "full225" if profile == "full" and not include_polyglot else "hard60"
        cases.append(AiderPolyglotAnchorCase(slice_name=slice_name, languages=languages))
    if include_swebench:
        cases.append(SweBenchVerifiedAnchorCase())
    return cases
