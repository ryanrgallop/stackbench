from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from stackbench import TRACK_VERSIONS
from stackbench.agents.code_loop import CodingSandbox, run_code_loop
from stackbench.client import OpenAICompatClient
from stackbench.packs import RunContext
from stackbench.sandbox import (
    DEFAULT_SANDBOX_IMAGE,
    docker_cp_dir_to_container,
    docker_cp_files_to_container,
    docker_read_file_from_container,
    resolve_sandbox_mode,
)
from stackbench.schema import CaseResult
from stackbench.tracks.reso_pipeline.generator import generate_dataset
from stackbench.transcripts import append_transcript_record, resolve_transcript_path

RESO_ROOT = Path(__file__).resolve().parent
SPECS_DIR = RESO_ROOT / "specs"
TESTS_HIDDEN_DIR = RESO_ROOT / "tests_hidden"
REFERENCE_DIR = RESO_ROOT / "reference"
REPO_ROOT = RESO_ROOT.parent.parent.parent

_M6_TEST_API_KEYS = json.dumps(
    {
        "key-all": ["Riverton", "Oakdale", "Pinecrest", "Westbrook", "Harborview"],
        "key-north": ["Riverton", "Oakdale"],
        "key-empty": [],
        "key-null": None,
    }
)

SYSTEM_PROMPT = (
    "You are an engineer implementing the `reso_bench` Python package in the current workspace. "
    "Read the specification and inspect any sample data provided in the workspace, implement the "
    "required CLI/API functionality cleanly using the workspace tools, verify your work with "
    "`run_command`, and stop with a concise final summary once your implementation is complete. "
    "Do not rely on external network access. Keep all changes strictly inside the workspace."
)


@dataclass
class GradeReport:
    passed: int
    total: int
    returncode: int
    checks: dict[str, bool] = field(default_factory=dict)
    stderr: str = ""
    stdout: str = ""


def _reso_harness_container_files() -> dict[str, bytes | Path]:
    files: dict[str, bytes | Path] = {
        "harness/stackbench/__init__.py": b"",
        "harness/stackbench/tracks/__init__.py": b"",
        "harness/stackbench/tracks/reso_pipeline/__init__.py": b"",
        "harness/stackbench/tracks/reso_pipeline/generator.py": RESO_ROOT / "generator.py",
        "harness/stackbench/tracks/reso_pipeline/mock_servers.py": RESO_ROOT / "mock_servers.py",
    }
    for p in sorted(TESTS_HIDDEN_DIR.rglob("*")):
        if not p.is_file() or "__pycache__" in p.parts:
            continue
        rel = p.relative_to(TESTS_HIDDEN_DIR)
        files[f"harness/stackbench/tracks/reso_pipeline/tests_hidden/{rel.as_posix()}"] = p
    return files


def grade_workspace(
    workspace_dir: Path,
    milestone_nums: list[int],
    data_dir: Path,
    *,
    is_m6_auth: bool = False,
    timeout_s: int = 120,
    sandbox_mode: str = "auto",
    docker_image: str = DEFAULT_SANDBOX_IMAGE,
) -> GradeReport:
    resolved_mode = resolve_sandbox_mode(sandbox_mode, image=docker_image)
    xml_bytes: bytes | None = None
    if resolved_mode == "docker":
        container_tests = [
            f"/harness/stackbench/tracks/reso_pipeline/tests_hidden/test_m{k}.py"
            for k in milestone_nums
        ]
        create_cmd = [
            "docker",
            "create",
            "--network=none",
            "--pids-limit=256",
            "--memory=2g",
            "--cpus=2",
            "-w",
            "/harness/stackbench/tracks/reso_pipeline/tests_hidden",
            "-e",
            "PYTHONPATH=/workspace:/harness",
            "-e",
            "RESO_DATA_DIR=/data",
            "-e",
            "PYTHONDONTWRITEBYTECODE=1",
            "-e",
            "HOME=/tmp",
        ]
        if is_m6_auth:
            create_cmd.extend(["-e", f"RESO_API_KEYS_JSON={_M6_TEST_API_KEYS}", "-e", "RESO_TEST_SCOPE_KEY=key-all"])
        create_cmd.extend(
            [
                docker_image,
                "python",
                "-m",
                "pytest",
                *container_tests,
                "--junitxml=/tmp/junit.xml",
                "-p",
                "no:cacheprovider",
                "-q",
                "--no-header",
            ]
        )
        create_proc = subprocess.run(create_cmd, capture_output=True, text=True, check=False)
        if create_proc.returncode != 0 or not create_proc.stdout.strip():
            return GradeReport(
                passed=0,
                total=0,
                returncode=create_proc.returncode or 1,
                stdout=create_proc.stdout,
                stderr=create_proc.stderr,
            )
        cid = create_proc.stdout.strip()
        try:
            docker_cp_dir_to_container(workspace_dir, cid, "/workspace", exclude_names={"__pycache__", ".pytest_cache"})
            docker_cp_dir_to_container(data_dir, cid, "/data")
            docker_cp_files_to_container(cid, _reso_harness_container_files(), dest_root="/")
            proc = subprocess.run(
                ["docker", "start", "-a", cid],
                capture_output=True,
                text=True,
                timeout=timeout_s,
                check=False,
            )
            xml_bytes = docker_read_file_from_container(cid, "/tmp/junit.xml")
            stdout, stderr, returncode = proc.stdout, proc.stderr, proc.returncode
        finally:
            subprocess.run(["docker", "rm", "-f", cid], capture_output=True, check=False)
    else:
        with tempfile.TemporaryDirectory(prefix="reso_grade_") as tmp_grade:
            xml_path = Path(tmp_grade) / "junit.xml"
            test_files = [str(TESTS_HIDDEN_DIR / f"test_m{k}.py") for k in milestone_nums]
            env = dict(os.environ)
            env["PYTHONPATH"] = f"{workspace_dir.resolve()}{os.pathsep}{REPO_ROOT}"
            env["RESO_DATA_DIR"] = str(data_dir.resolve())
            env["PYTHONDONTWRITEBYTECODE"] = "1"
            if is_m6_auth:
                env["RESO_API_KEYS_JSON"] = _M6_TEST_API_KEYS
                env["RESO_TEST_SCOPE_KEY"] = "key-all"
            else:
                env.pop("RESO_TEST_SCOPE_KEY", None)
                env.pop("RESO_API_KEYS_JSON", None)

            cmd = [
                sys.executable,
                "-m",
                "pytest",
                *test_files,
                f"--junitxml={xml_path}",
                "-p",
                "no:cacheprovider",
                "-q",
                "--no-header",
            ]
            proc = subprocess.run(
                cmd,
                cwd=str(TESTS_HIDDEN_DIR),
                env=env,
                capture_output=True,
                text=True,
                timeout=timeout_s,
                check=False,
            )
            stdout, stderr, returncode = proc.stdout, proc.stderr, proc.returncode
            if xml_path.is_file():
                xml_bytes = xml_path.read_bytes()

    checks: dict[str, bool] = {}
    if xml_bytes:
        root_el = ET.fromstring(xml_bytes)
        for tc in root_el.findall(".//testcase"):
            cname = f"{tc.attrib.get('classname', '')}::{tc.attrib.get('name', '')}"
            failed = (
                tc.find("failure") is not None
                or tc.find("error") is not None
                or tc.find("skipped") is not None
            )
            checks[cname] = not failed
    passed = sum(1 for ok in checks.values() if ok)
    total = len(checks)
    return GradeReport(
        passed=passed,
        total=total,
        returncode=returncode,
        checks=checks,
        stdout=stdout,
        stderr=stderr,
    )


def _dir_digest(root: Path) -> dict[str, str]:
    digests: dict[str, str] = {}
    for p in sorted(root.rglob("*")):
        if p.is_file():
            rel = str(p.relative_to(root))
            digests[rel] = hashlib.sha256(p.read_bytes()).hexdigest()
    return digests


def validate_reso_pipeline(*, n_properties: int = 250) -> tuple[bool, list[str]]:
    """Run Gate 2 (FAIL_TO_PASS & PASS_TO_PASS across reference/m1..m6) and Gate 3 (determinism)."""
    messages: list[str] = []
    with tempfile.TemporaryDirectory(prefix="reso_val_") as tmp_root:
        tmp = Path(tmp_root)
        d1 = tmp / "gen_a"
        d2 = tmp / "gen_b"
        generate_dataset(d1, seed=42, n_properties=n_properties)
        generate_dataset(d2, seed=42, n_properties=n_properties)

        if _dir_digest(d1) != _dir_digest(d2):
            messages.append("Determinism check failed: generator produced different bytes for seed=42")
            return False, messages

        empty_ws = tmp / "empty_ws"
        empty_ws.mkdir()

        for k in range(1, 7):
            prev_ws = empty_ws if k == 1 else (REFERENCE_DIR / f"m{k - 1}")
            curr_ws = REFERENCE_DIR / f"m{k}"

            fail_rep = grade_workspace(prev_ws, [k], d1, is_m6_auth=(k == 6), sandbox_mode="seatbelt")
            if fail_rep.returncode == 0 and fail_rep.total > 0 and fail_rep.passed == fail_rep.total:
                messages.append(
                    f"M{k} FAIL_TO_PASS violation: predecessor m{k-1} unexpectedly passed all {fail_rep.total} M{k} tests"
                )
                return False, messages

            milestones_up_to_k = list(range(1, k + 1))
            pass_rep = grade_workspace(curr_ws, milestones_up_to_k, d1, is_m6_auth=(k == 6), sandbox_mode="seatbelt")
            expected_checks = 10 * k
            if pass_rep.returncode != 0 or pass_rep.passed != expected_checks or pass_rep.total != expected_checks:
                messages.append(
                    f"M{k} reference checkpoint failed: passed {pass_rep.passed}/{pass_rep.total} "
                    f"(expected {expected_checks}/{expected_checks})\n{pass_rep.stdout}\n{pass_rep.stderr}"
                )
                return False, messages

    return True, ["reso_pipeline validated: determinism OK, M1-M6 reference checkpoints 60/60 green"]


def _milestone_prompt(milestone: int, workspace_has_prior: bool) -> str:
    spec_text = (SPECS_DIR / f"SPEC_M{milestone}.md").read_text(encoding="utf-8")
    preamble = (
        "Existing workspace code from previous milestones is already present. Inspect it before editing.\n\n"
        if workspace_has_prior
        else "Start from the empty workspace and create the `reso_bench` package.\n\n"
    )
    return f"{preamble}{spec_text}"


def seed_workspace_samples(dest: Path, *, include_v1: bool, include_v2: bool) -> None:
    """Place a small distinct-seed messy sample drop (never truth.json) in workspace for inspection."""
    if not include_v1 and not include_v2:
        return
    with tempfile.TemporaryDirectory(prefix="reso_sample_") as tmp_s:
        sroot = Path(tmp_s)
        generate_dataset(sroot, seed=99, n_properties=40)
        if include_v1 and not (dest / "sample_raw").exists():
            shutil.copytree(sroot / "raw", dest / "sample_raw")
        if include_v2 and not (dest / "sample_raw_v2").exists():
            shutil.copytree(sroot / "raw_v2", dest / "sample_raw_v2")


def _prepare_workspace(
    dest: Path,
    seed_checkpoint: Path | None,
    *,
    include_sample_v1: bool = False,
    include_sample_v2: bool = False,
) -> None:
    dest.mkdir(parents=True, exist_ok=True)
    if seed_checkpoint is not None and seed_checkpoint.is_dir():
        for item in seed_checkpoint.iterdir():
            target = dest / item.name
            if item.is_dir():
                shutil.copytree(item, target)
            else:
                shutil.copy2(item, target)
    seed_workspace_samples(dest, include_v1=include_sample_v1, include_v2=include_sample_v2)
    subprocess.run(["git", "init", "-q"], cwd=str(dest), check=False)


def _resolve_transcript_paths(
    ctx: RunContext, case_id: str
) -> tuple[Path | None, str | None]:
    return resolve_transcript_path(ctx, "reso_pipeline", case_id)


@dataclass
class ResoIsolatedMilestoneCase:
    milestone: int
    max_steps: int = 120
    wall_timeout_s: float = 0.0
    n_properties: int = 3000
    track: str = "reso_pipeline"
    case_id: str = ""
    description: str = ""

    def __post_init__(self) -> None:
        if not self.case_id:
            self.case_id = f"isolated_m{self.milestone}"
        if not self.description:
            self.description = f"RESO pipeline isolated Milestone {self.milestone} (10 checks + prior regression checks)"

    def run(self, client: OpenAICompatClient, ctx: RunContext) -> CaseResult:
        with tempfile.TemporaryDirectory(prefix=f"reso_iso_m{self.milestone}_") as tmp_root:
            root = Path(tmp_root)
            ws = root / "workspace"
            data_dir = root / "data"
            n_props = int(ctx.extra.get("reso_n_properties", self.n_properties))
            generate_dataset(data_dir, seed=42, n_properties=n_props)

            prev_cp = None if self.milestone == 1 else (REFERENCE_DIR / f"m{self.milestone - 1}")
            _prepare_workspace(
                ws,
                prev_cp,
                include_sample_v1=(self.milestone in {1, 2}),
                include_sample_v2=(self.milestone == 6),
            )

            t_abs, t_rel = _resolve_transcript_paths(ctx, self.case_id)
            sandbox_mode = str(ctx.extra.get("sandbox", "auto"))
            sandbox = CodingSandbox(ws, python_executable=sys.executable, sandbox_mode=sandbox_mode)
            try:
                loop_res = run_code_loop(
                    client=client,
                    sandbox=sandbox,
                    system_prompt=SYSTEM_PROMPT,
                    user_prompt=_milestone_prompt(self.milestone, workspace_has_prior=prev_cp is not None),
                    max_steps=int(ctx.extra.get("max_steps", self.max_steps)),
                    wall_timeout_s=float(ctx.extra.get("wall_timeout_s", self.wall_timeout_s)),
                    temperature=ctx.temperature,
                    seed=ctx.seed,
                    extra_body=ctx.extra.get("extra_body"),
                    transcript_path=t_abs,
                    transcript_context={"case_id": self.case_id, "milestone": self.milestone},
                )
            finally:
                sandbox.close()

            if loop_res.stop_reason == "infra_error":
                return CaseResult(
                    track=self.track,
                    track_version=TRACK_VERSIONS["reso_pipeline"],
                    case_id=self.case_id,
                    repeat=ctx.repeat,
                    seed=ctx.seed,
                    status="infra_error",
                    passed=False,
                    score=0.0,
                    steps=loop_res.steps,
                    stop_reason="infra_error",
                    completed_cleanly=False,
                    transcript_path=t_rel,
                    edit_apply_errors=loop_res.edit_apply_errors,
                    edit_apply_attempts=loop_res.edit_apply_attempts,
                    telemetry=loop_res.telemetry,
                    error=loop_res.infra_error,
                )

            milestones_to_grade = list(range(1, self.milestone + 1))
            grade = grade_workspace(
                ws,
                milestones_to_grade,
                data_dir,
                is_m6_auth=(self.milestone == 6),
                sandbox_mode=sandbox_mode,
            )
            m_grade = grade_workspace(
                ws,
                [self.milestone],
                data_dir,
                is_m6_auth=(self.milestone == 6),
                sandbox_mode=sandbox_mode,
            )
            prior_expected = 10 * (self.milestone - 1)
            prior_passed = max(0, grade.passed - m_grade.passed)
            regressions = max(0, prior_expected - prior_passed)
            completed_cleanly = loop_res.stop_reason == "completed"
            checks_all_green = (
                m_grade.total == 10
                and m_grade.passed == 10
                and regressions == 0
                and grade.returncode == 0
            )
            passed_strict = checks_all_green and completed_cleanly
            score = (m_grade.passed / 10.0) if m_grade.total else 0.0
            failed_checks = sorted(k for k, ok in grade.checks.items() if not ok)
            append_transcript_record(
                t_abs,
                {
                    "event": "grade",
                    "track": self.track,
                    "case_id": self.case_id,
                    "repeat": ctx.repeat,
                    "milestone": self.milestone,
                    "passed": passed_strict,
                    "checks_passed": m_grade.passed,
                    "checks_total": 10,
                    "regressions": regressions,
                    "stop_reason": loop_res.stop_reason,
                    "failure_reasons": failed_checks,
                    "telemetry": loop_res.telemetry,
                },
            )

            return CaseResult(
                track=self.track,
                track_version=TRACK_VERSIONS["reso_pipeline"],
                case_id=self.case_id,
                repeat=ctx.repeat,
                seed=ctx.seed,
                status="pass" if passed_strict else "fail",
                passed=passed_strict,
                score=score,
                checks_passed=m_grade.passed,
                checks_total=10,
                edit_apply_errors=loop_res.edit_apply_errors,
                edit_apply_attempts=loop_res.edit_apply_attempts,
                steps=loop_res.steps,
                stop_reason=loop_res.stop_reason,
                completed_cleanly=completed_cleanly,
                transcript_path=t_rel,
                telemetry=loop_res.telemetry,
                details={
                    "mode": "isolated",
                    "milestone": self.milestone,
                    "stop_reason": loop_res.stop_reason,
                    "completed_cleanly": completed_cleanly,
                    "checks_all_green": checks_all_green,
                    "milestone_passed": m_grade.passed,
                    "milestone_total": 10,
                    "cumulative_passed": grade.passed,
                    "cumulative_total": 10 * self.milestone,
                    "regressions": regressions,
                    "checks": grade.checks,
                },
            )


@dataclass
class ResoContinuousCase:
    max_steps_per_milestone: int = 120
    wall_timeout_per_milestone_s: float = 0.0
    n_properties: int = 3000
    track: str = "reso_pipeline"
    case_id: str = "continuous_m1_to_m6"
    description: str = "RESO pipeline continuous M1->M6 build on the model's own evolving workspace"

    def run(self, client: OpenAICompatClient, ctx: RunContext) -> CaseResult:
        with tempfile.TemporaryDirectory(prefix="reso_cont_") as tmp_root:
            root = Path(tmp_root)
            ws = root / "workspace"
            data_dir = root / "data"
            n_props = int(ctx.extra.get("reso_n_properties", self.n_properties))
            generate_dataset(data_dir, seed=42, n_properties=n_props)
            _prepare_workspace(ws, None, include_sample_v1=True, include_sample_v2=False)

            t_abs, t_rel = _resolve_transcript_paths(ctx, self.case_id)
            prev_passing_checks: set[str] = set()
            total_regressions = 0
            strict_milestones = 0
            total_steps = 0
            total_edit_attempts = 0
            total_edit_errors = 0
            total_prompt_tok = 0
            total_comp_tok = 0
            total_reason_tok = 0
            total_wall = 0.0
            ttfts: list[float] = []
            decode_rates: list[float] = []
            milestone_history: list[dict[str, Any]] = []
            final_checks_passed = 0
            all_completed_cleanly = True
            first_non_clean_stop: str | None = None

            sandbox_mode = str(ctx.extra.get("sandbox", "auto"))
            for k in range(1, 7):
                if k == 6:
                    seed_workspace_samples(ws, include_v1=False, include_v2=True)
                sandbox = CodingSandbox(ws, python_executable=sys.executable, sandbox_mode=sandbox_mode)
                try:
                    loop_res = run_code_loop(
                        client=client,
                        sandbox=sandbox,
                        system_prompt=SYSTEM_PROMPT,
                        user_prompt=_milestone_prompt(k, workspace_has_prior=(k > 1)),
                        max_steps=int(ctx.extra.get("max_steps", self.max_steps_per_milestone)),
                        wall_timeout_s=float(
                            ctx.extra.get("wall_timeout_s", self.wall_timeout_per_milestone_s)
                        ),
                        temperature=ctx.temperature,
                        seed=ctx.seed,
                        extra_body=ctx.extra.get("extra_body"),
                        transcript_path=t_abs,
                        transcript_context={"case_id": self.case_id, "milestone": k},
                    )
                finally:
                    sandbox.close()
                total_steps += loop_res.steps
                total_edit_attempts += loop_res.edit_apply_attempts
                total_edit_errors += loop_res.edit_apply_errors
                total_prompt_tok += int(loop_res.telemetry.get("prompt_tokens", 0))
                total_comp_tok += int(loop_res.telemetry.get("completion_tokens", 0))
                total_reason_tok += int(loop_res.telemetry.get("reasoning_tokens", 0))
                total_wall += loop_res.wall_s
                if isinstance(loop_res.telemetry.get("ttft_s"), (int, float)):
                    ttfts.append(float(loop_res.telemetry["ttft_s"]))
                if isinstance(loop_res.telemetry.get("decode_tok_s"), (int, float)):
                    decode_rates.append(float(loop_res.telemetry["decode_tok_s"]))

                if loop_res.stop_reason == "infra_error":
                    return CaseResult(
                        track=self.track,
                        track_version=TRACK_VERSIONS["reso_pipeline"],
                        case_id=self.case_id,
                        repeat=ctx.repeat,
                        seed=ctx.seed,
                        status="infra_error",
                        passed=False,
                        score=0.0,
                        steps=total_steps,
                        stop_reason="infra_error",
                        completed_cleanly=False,
                        transcript_path=t_rel,
                        edit_apply_errors=total_edit_errors,
                        edit_apply_attempts=total_edit_attempts,
                        error=f"M{k}: {loop_res.infra_error}",
                    )

                m_clean = loop_res.stop_reason == "completed"
                if not m_clean:
                    all_completed_cleanly = False
                    if first_non_clean_stop is None:
                        first_non_clean_stop = loop_res.stop_reason

                grade = grade_workspace(
                    ws,
                    list(range(1, k + 1)),
                    data_dir,
                    is_m6_auth=(k == 6),
                    sandbox_mode=sandbox_mode,
                )
                now_passing = {name for name, ok in grade.checks.items() if ok}
                regressed_now = prev_passing_checks - now_passing
                total_regressions += len(regressed_now)
                prev_passing_checks = now_passing

                if grade.passed == 10 * k and grade.total == 10 * k and m_clean:
                    strict_milestones += 1
                final_checks_passed = grade.passed
                milestone_history.append(
                    {
                        "milestone": k,
                        "steps": loop_res.steps,
                        "wall_s": round(loop_res.wall_s, 1),
                        "stop_reason": loop_res.stop_reason,
                        "completed_cleanly": m_clean,
                        "passed": grade.passed,
                        "total": 10 * k,
                        "regressed_checks": sorted(regressed_now),
                    }
                )

            import statistics

            overall_stop = "completed" if all_completed_cleanly else (first_non_clean_stop or "incomplete")
            passed_strict = final_checks_passed == 60 and all_completed_cleanly
            append_transcript_record(
                t_abs,
                {
                    "event": "grade",
                    "track": self.track,
                    "case_id": self.case_id,
                    "repeat": ctx.repeat,
                    "passed": passed_strict,
                    "checks_passed": final_checks_passed,
                    "checks_total": 60,
                    "regressions": total_regressions,
                    "stop_reason": overall_stop,
                    "failure_reasons": [
                        f"M{m['milestone']}:{m['passed']}/{m['total']}"
                        for m in milestone_history
                        if m["passed"] < m["total"] or not m["completed_cleanly"]
                    ],
                },
            )
            return CaseResult(
                track=self.track,
                track_version=TRACK_VERSIONS["reso_pipeline"],
                case_id=self.case_id,
                repeat=ctx.repeat,
                seed=ctx.seed,
                status="pass" if passed_strict else "fail",
                passed=passed_strict,
                score=final_checks_passed / 60.0,
                checks_passed=final_checks_passed,
                checks_total=60,
                edit_apply_errors=total_edit_errors,
                edit_apply_attempts=total_edit_attempts,
                steps=total_steps,
                stop_reason=overall_stop,
                completed_cleanly=all_completed_cleanly,
                transcript_path=t_rel,
                telemetry={
                    "ttft_s": statistics.median(ttfts) if ttfts else None,
                    "decode_tok_s": statistics.median(decode_rates) if decode_rates else None,
                    "total_s": total_wall,
                    "prompt_tokens": total_prompt_tok,
                    "completion_tokens": total_comp_tok,
                    "reasoning_tokens": total_reason_tok,
                    "visible_tokens": max(0, total_comp_tok - total_reason_tok),
                },
                details={
                    "mode": "continuous",
                    "stop_reason": overall_stop,
                    "completed_cleanly": all_completed_cleanly,
                    "checks_all_green": final_checks_passed == 60,
                    "strict_milestones_passed": strict_milestones,
                    "regressions": total_regressions,
                    "milestone_history": milestone_history,
                },
            )


def build_reso_cases(
    *, profile: str = "fast", mode: str | None = None
) -> list[ResoIsolatedMilestoneCase | ResoContinuousCase]:
    if mode is None and profile == "fast":
        return [ResoIsolatedMilestoneCase(milestone=6)]

    effective_mode = mode or ("both" if profile == "full" else "isolated")
    cases: list[ResoIsolatedMilestoneCase | ResoContinuousCase] = []
    if effective_mode in {"isolated", "both"}:
        for k in range(1, 7):
            cases.append(ResoIsolatedMilestoneCase(milestone=k))
    if effective_mode in {"continuous", "both"}:
        cases.append(ResoContinuousCase())
    return cases
