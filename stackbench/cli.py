from __future__ import annotations

import argparse
import json
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path

from stackbench import SUITE_VERSION
from stackbench.client import OpenAICompatClient
from stackbench.publish import write_publish_bundle
from stackbench.runner import default_run_id, run_benchmark
from stackbench.sandbox import DEFAULT_SANDBOX_IMAGE, build_sandbox_image, check_sandbox_environment
from stackbench.schema import RunMetadata
from stackbench.stats import compare_runs, format_comparison_markdown, load_run_dir
from stackbench.tracks import build_registry
from stackbench.tracks.anchor import check_anchor_environment, setup_polyglot_repo
from stackbench.tracks.legal import check_legal_environment, setup_cuad_dataset
from stackbench.tracks.v04_setup import check_v04_environment, setup_v04_benchmarks


def _parse_int_csv(raw: str | None) -> list[int] | None:
    if not raw:
        return None
    return [int(part.strip()) for part in raw.split(",") if part.strip()]


def _parse_str_csv(raw: str | None) -> list[str] | None:
    if not raw:
        return None
    return [part.strip() for part in raw.split(",") if part.strip()]


def _cmd_list(args: argparse.Namespace) -> int:
    explicit_longctx = bool(args.track and "longctx" in args.track)
    reg = build_registry(
        profile=args.profile,
        pack_dirs=args.pack_dir,
        include_longctx=True if explicit_longctx else None,
        include_long=args.include_long,
        reso_mode=args.mode,
        include_vision=not args.no_vision,
        include_web_workflow=not args.no_web,
        include_legal=not args.no_legal,
        with_anchor=args.with_anchor,
        include_swebench=args.include_swebench,
        anchor_languages=_parse_str_csv(args.languages),
        explicit_tracks=args.track,
    )
    cases = reg.cases_for(tracks=args.track)
    if args.json:
        payload = {
            "suite_version": SUITE_VERSION,
            "tracks": reg.track_names(),
            "cases": [
                {
                    "track": c.track,
                    "case_id": c.case_id,
                    "description": c.description,
                }
                for c in cases
            ],
        }
        print(json.dumps(payload, indent=2))
        return 0

    print(f"stackbench {SUITE_VERSION} ({len(cases)} cases across {len(reg.track_names())} tracks)")
    for case in cases:
        print(f"  {case.track}/{case.case_id}: {case.description}")
    return 0


def _cmd_run(args: argparse.Namespace) -> int:
    anchor_langs = _parse_str_csv(args.languages)
    explicit_longctx = bool(args.track and "longctx" in args.track)
    reg = build_registry(
        profile=args.profile,
        pack_dirs=args.pack_dir,
        perf_contexts=_parse_int_csv(args.perf_contexts),
        perf_concurrencies=_parse_int_csv(args.perf_concurrencies),
        longctx_depths=_parse_int_csv(args.longctx_depths),
        ruler_depths=_parse_int_csv(args.ruler_depths),
        include_longctx=True if explicit_longctx else None,
        include_long=args.include_long,
        reso_mode=args.mode,
        include_vision=not args.no_vision,
        include_web_workflow=not args.no_web,
        include_legal=not args.no_legal,
        with_anchor=args.with_anchor,
        include_swebench=args.include_swebench,
        anchor_languages=anchor_langs,
        explicit_tracks=args.track,
    )

    client = OpenAICompatClient(
        base_url=args.base_url,
        model=args.model,
        api_key=args.api_key,
        timeout_s=args.timeout_s,
    )

    if args.resume:
        out_dir = Path(args.resume)
        run_id = out_dir.name
    else:
        run_id = args.run_id or default_run_id(args.model, args.profile)
        out_dir = Path(args.out_dir) / run_id

    meta = RunMetadata(
        run_id=run_id,
        model=args.model,
        profile=args.profile,
        hardware_profile=args.hardware_profile,
        engine=args.engine,
        engine_version=args.engine_version,
        weights=args.weights,
        quant=args.quant,
        kv_quant=args.kv_quant,
        spec_decode=args.spec_decode,
        reasoning_effort=args.reasoning_effort,
        cua_coords=args.cua_coords,
        tp=args.tp,
        context_window=args.context_window,
        weights_gb=args.weights_gb,
        peak_memory_gb=args.peak_memory_gb,
    )

    extra: dict[str, object] = {"sandbox": args.sandbox, "cua_coords": args.cua_coords}
    if args.wall_timeout_s is not None:
        extra["wall_timeout_s"] = args.wall_timeout_s
    if args.max_turn_tokens is not None:
        extra["max_turn_tokens"] = args.max_turn_tokens
    if args.max_case_tokens is not None:
        extra["max_case_tokens"] = args.max_case_tokens
    if args.max_steps is not None:
        extra["max_steps"] = args.max_steps
    if args.max_misclicks is not None:
        extra["max_misclicks"] = args.max_misclicks
    if args.reasoning_effort and args.reasoning_effort != "default":
        extra["extra_body"] = {"reasoning_effort": args.reasoning_effort}
    if args.ruler_seed is not None:
        extra["ruler_seed"] = args.ruler_seed
    if anchor_langs:
        extra["languages"] = anchor_langs

    report = run_benchmark(
        client=client,
        registry=reg,
        out_dir=out_dir,
        metadata=meta,
        tracks=args.track,
        case_ids=args.cases,
        profile=args.profile,
        repeats=args.repeats,
        temperature=args.temperature,
        workers=args.workers,
        llm_concurrency=args.llm_concurrency,
        longctx_concurrency=args.longctx_concurrency,
        resume=bool(args.resume),
        retry_infra=not args.no_retry_infra,
        extra=extra,
    )
    print(json.dumps(report, indent=2))
    return 0


def _cmd_apply_budgets(args: argparse.Namespace) -> int:
    from stackbench.budgets import apply_budgets_to_run_dir

    results = [apply_budgets_to_run_dir(d, dry_run=args.dry_run) for d in args.run_dirs]
    print(json.dumps(results, indent=2))
    return 0


def _cmd_compare(args: argparse.Namespace) -> int:
    meta_a, rec_a = load_run_dir(args.run_a)
    meta_b, rec_b = load_run_dir(args.run_b)
    comp = compare_runs(meta_a, rec_a, meta_b, rec_b)
    if args.format == "json":
        print(json.dumps(comp, indent=2))
    else:
        print(format_comparison_markdown(comp), end="")
    return 0


def _cmd_publish(args: argparse.Namespace) -> int:
    paths = write_publish_bundle(
        args.run_dirs,
        args.out_dir,
        render_cards=args.cards,
        aspect=args.aspect,
        card_views=_parse_str_csv(args.card_views),
    )
    serial: dict[str, object] = {}
    for k, v in paths.items():
        if isinstance(v, dict):
            serial[k] = {ck: str(cv) for ck, cv in v.items()}
        else:
            serial[k] = str(v)
    print(json.dumps(serial, indent=2))
    return 0


def _cmd_replay(args: argparse.Namespace) -> int:
    from stackbench.replay import export_static_replay_html, serve_replay

    if args.export_html:
        out = export_static_replay_html(
            args.run_a,
            args.export_html,
            run_b=args.run_b,
            case_ids=args.cases,
        )
        print(json.dumps({"html": str(out)}, indent=2))
        return 0

    serve_replay(
        args.run_a,
        args.run_b,
        host=args.host,
        port=args.port,
        open_browser=not args.no_open,
    )
    return 0


def _cmd_validate(args: argparse.Namespace) -> int:
    repo_root = Path(__file__).resolve().parent.parent
    tests_dir = repo_root / "tests"
    if not tests_dir.is_dir():
        print("tests directory not found; run from source checkout.", file=sys.stderr)
        return 1

    proc = subprocess.run(
        [sys.executable, "-m", "pytest", str(tests_dir)],
        cwd=str(repo_root),
        check=False,
    )
    if proc.returncode != 0:
        return proc.returncode

    if args.pack_dir:
        reg = build_registry(pack_dirs=args.pack_dir)
        for pack in reg.packs:
            for validator in pack.validators:
                ok, msgs = validator()
                if not ok:
                    for m in msgs:
                        print(f"[pack:{pack.name}] {m}", file=sys.stderr)
                    return 1
            for suite in pack.suites:
                ok, msgs = suite.validate()
                if not ok:
                    for m in msgs:
                        print(f"[suite:{suite.track}] {m}", file=sys.stderr)
                    return 1
    return 0


def _cmd_anchor_check(_args: argparse.Namespace) -> int:
    print(json.dumps(check_anchor_environment(), indent=2))
    return 0


def _cmd_anchor_setup_polyglot(args: argparse.Namespace) -> int:
    dest = Path(args.dir) if args.dir else None
    res = setup_polyglot_repo(dest=dest, ref=args.ref)
    print(json.dumps(res, indent=2))
    return 0 if res.get("ok") else 1


def _cmd_legal_check(args: argparse.Namespace) -> int:
    dest = Path(args.dir) if args.dir else None
    print(json.dumps(check_legal_environment(cuad_dir=dest), indent=2))
    return 0


def _cmd_legal_setup_cuad(args: argparse.Namespace) -> int:
    dest = Path(args.dir) if args.dir else None
    res = setup_cuad_dataset(dest=dest, keep_zip=args.keep_zip)
    print(json.dumps(res, indent=2))
    return 0 if res.get("ok") else 1


def _cmd_sandbox_check(args: argparse.Namespace) -> int:
    print(json.dumps(check_sandbox_environment(image=args.image), indent=2))
    return 0


def _cmd_sandbox_build(args: argparse.Namespace) -> int:
    res = build_sandbox_image(image=args.image)
    print(json.dumps(res, indent=2))
    return 0 if res.get("ok") else 1


def _cmd_v04_check(_args: argparse.Namespace) -> int:
    res = check_v04_environment()
    print(json.dumps(res, indent=2))
    return 0 if res.get("all_ready") else 1


def _cmd_v04_setup(args: argparse.Namespace) -> int:
    res = setup_v04_benchmarks(
        include_polyglot=not args.no_polyglot,
        include_terminal_bench=not args.no_terminal_bench,
    )
    print(json.dumps(res, indent=2))
    ok = all(bool(v.get("ok") or v.get("ready")) for v in res.values())
    return 0 if ok else 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="stackbench", description="StackBench evaluation harness")
    sub = parser.add_subparsers(dest="command", required=True)

    p_list = sub.add_parser("list", help="List available tracks and cases")
    p_list.add_argument("--profile", choices=["v04", "v04-smoke", "fast", "full", "ab"], default="v04")
    p_list.add_argument("--mode", choices=["isolated", "continuous", "both"], default=None)
    p_list.add_argument("--track", action="append", help="Filter by track name")
    p_list.add_argument("--pack-dir", action="append", help="Load external task pack directory")
    p_list.add_argument("--include-long", action="store_true", help="Include 256k/512k longctx and ruler depths in fast profile")
    p_list.add_argument("--no-vision", action="store_true", help="Exclude vision track")
    p_list.add_argument("--no-web", action="store_true", help="Exclude web_workflow track")
    p_list.add_argument("--no-legal", action="store_true", help="Exclude legal (CUAD) track")
    p_list.add_argument("--with-anchor", action="store_true", help="Include Aider Polyglot anchor")
    p_list.add_argument("--include-swebench", action="store_true", help="Include SWE-bench Verified anchor")
    p_list.add_argument("--languages", default=None, help="Comma-separated language subset for Aider Polyglot")
    p_list.add_argument("--json", action="store_true", help="Output JSON")
    p_list.set_defaults(func=_cmd_list)

    p_run = sub.add_parser("run", help="Run benchmark tracks")
    p_run.add_argument("--profile", choices=["v04", "v04-smoke", "fast", "full", "ab"], default="v04")
    p_run.add_argument("--mode", choices=["isolated", "continuous", "both"], default=None)
    p_run.add_argument("--track", action="append", help="Track(s) to execute")
    p_run.add_argument("--cases", action="append", help="Specific case ID(s) to execute")
    p_run.add_argument("--repeats", type=int, default=None, help="Override repeat count")
    p_run.add_argument("--out-dir", default="results", help="Parent directory for run outputs")
    p_run.add_argument("--run-id", default=None, help="Explicit run identifier")
    p_run.add_argument("--resume", default=None, help="Resume an existing run directory")
    p_run.add_argument("--no-retry-infra", action="store_true", help="Skip prior infra_error jobs on resume")
    p_run.add_argument("--base-url", default=None, help="OpenAI-compatible base URL")
    p_run.add_argument("--api-key", default=None, help="API key (or BENCH_API_KEY / OPENAI_API_KEY)")
    p_run.add_argument("--model", default="local-model", help="Target model ID")
    p_run.add_argument("--temperature", type=float, default=None, help="Optional sampling temperature for quality tracks")
    p_run.add_argument(
        "--timeout-s",
        type=float,
        default=0.0,
        help="Per-chunk read idle timeout in seconds (0 = unlimited)",
    )
    p_run.add_argument("--wall-timeout-s", type=float, default=None, help="Override per-case wall-clock budget in seconds (0 = unlimited)")
    p_run.add_argument("--max-turn-tokens", type=int, default=None, help="Override per-turn completion token cap (0 = unlimited)")
    p_run.add_argument("--max-case-tokens", type=int, default=None, help="Override per-case cumulative completion token cap (0 = unlimited)")
    p_run.add_argument("--max-steps", type=int, default=None, help="Max agent loop steps per coding or web workflow case")
    p_run.add_argument("--max-misclicks", type=int, default=None, help="Max non-interactive misclicks per web_workflow case")
    p_run.add_argument("--workers", type=int, default=4, help="Concurrent worker count for non-perf jobs")
    p_run.add_argument(
        "--llm-concurrency",
        type=int,
        default=None,
        help="Max simultaneous in-flight LLM requests across all workers and nested pools (default: --workers; 0 = unlimited)",
    )
    p_run.add_argument(
        "--longctx-concurrency",
        type=int,
        default=None,
        help="Max simultaneous long-document jobs (longbench_v2/oolong; default: 4 for >=500k ctx, 2 otherwise)",
    )
    p_run.add_argument(
        "--sandbox",
        choices=["auto", "docker", "seatbelt"],
        default="auto",
        help="Execution sandbox for coding tracks and hidden grading (default: auto, prefers Docker)",
    )
    p_run.add_argument("--pack-dir", action="append", help="Load external task pack directory")
    p_run.add_argument("--perf-contexts", default=None, help="Comma-separated prefill context lengths")
    p_run.add_argument("--perf-concurrencies", default=None, help="Comma-separated decode concurrency levels")
    p_run.add_argument("--longctx-depths", default=None, help="Comma-separated longctx (and default ruler) token depths")
    p_run.add_argument("--ruler-depths", default=None, help="Comma-separated RULER token depths (overrides --longctx-depths for ruler)")
    p_run.add_argument("--ruler-seed", type=int, default=None, help="Override base RNG seed for procedural RULER task generation")
    p_run.add_argument("--include-long", action="store_true", help="Include 256k/512k longctx and ruler depths in fast profile")
    p_run.add_argument("--no-vision", action="store_true", help="Skip vision track")
    p_run.add_argument("--no-web", action="store_true", help="Skip web_workflow track")
    p_run.add_argument("--no-legal", action="store_true", help="Skip legal (CUAD) track")
    p_run.add_argument("--with-anchor", action="store_true", help="Include Aider Polyglot anchor")
    p_run.add_argument("--include-swebench", action="store_true", help="Include SWE-bench Verified anchor")
    p_run.add_argument("--languages", default=None, help="Comma-separated language subset for Aider Polyglot")
    p_run.add_argument("--hardware-profile", default="unspecified")
    p_run.add_argument("--engine", default="unspecified")
    p_run.add_argument("--engine-version", default="unspecified")
    p_run.add_argument("--weights", default="unspecified")
    p_run.add_argument("--quant", default="unspecified")
    p_run.add_argument("--kv-quant", default="unspecified")
    p_run.add_argument("--spec-decode", default="none")
    p_run.add_argument("--reasoning-effort", default="default")
    p_run.add_argument(
        "--cua-coords",
        choices=["norm1000", "pixels"],
        default="norm1000",
        help="Coordinate space for vision CUA click tasks (default: norm1000)",
    )
    p_run.add_argument("--tp", type=int, default=1)
    p_run.add_argument("--context-window", type=int, default=0)
    p_run.add_argument("--weights-gb", type=float, default=None, help="Loaded model weights memory footprint in GB")
    p_run.add_argument(
        "--peak-memory-gb",
        type=float,
        default=None,
        help="Peak active memory footprint (weights + KV cache + runtime) in GB",
    )
    p_run.set_defaults(func=_cmd_run)

    p_val = sub.add_parser("validate", help="Run zero-token harness validation")
    p_val.add_argument("--pack-dir", action="append", help="Validate external task packs too")
    p_val.set_defaults(func=_cmd_validate)

    p_cmp = sub.add_parser("compare", help="Compare two run directories")
    p_cmp.add_argument("run_a")
    p_cmp.add_argument("run_b")
    p_cmp.add_argument("--format", choices=["markdown", "json"], default="markdown")
    p_cmp.set_defaults(func=_cmd_compare)

    p_bud = sub.add_parser("apply-budgets", help="Retrospectively enforce v0.4 usability token/wall budgets on completed run directories")
    p_bud.add_argument("run_dirs", nargs="+")
    p_bud.add_argument("--dry-run", action="store_true", help="Report cases that would flip without modifying results.jsonl")
    p_bud.set_defaults(func=_cmd_apply_budgets)

    p_pub = sub.add_parser("publish", help="Export sanitized Markdown, CSV, chart JSON, interactive report.html, and optional PNG social cards")
    p_pub.add_argument("run_dirs", nargs="+")
    p_pub.add_argument("--out-dir", required=True)
    p_pub.add_argument("--cards", action="store_true", help="Render 2x-DPI PNG social cards via headless Playwright")
    p_pub.add_argument("--aspect", choices=["16:9", "1:1", "4:5", "9:16"], default="16:9", help="Aspect ratio for rendered PNG cards")
    p_pub.add_argument("--card-views", default=None, help="Comma-separated card views (heatmap,pareto,contention,swimlane,ruler,legal)")
    p_pub.set_defaults(func=_cmd_publish)

    p_rep = sub.add_parser("replay", help="Launch or export the interactive Film Room replay UI for 1 or 2 runs")
    p_rep.add_argument("run_a", help="Primary run directory")
    p_rep.add_argument("run_b", nargs="?", default=None, help="Optional second run directory for side-by-side comparison")
    p_rep.add_argument("--host", default="127.0.0.1", help="Bind host for live replay server")
    p_rep.add_argument("--port", type=int, default=8765, help="Port for live replay server")
    p_rep.add_argument("--no-open", action="store_true", help="Do not automatically open the browser")
    p_rep.add_argument("--export-html", default=None, help="Export a self-contained static replay HTML file instead of serving")
    p_rep.add_argument("--cases", action="append", help="Optional case ID filter when exporting static HTML")
    p_rep.set_defaults(func=_cmd_replay)

    p_anc = sub.add_parser("anchor", help="Optional public coding anchor utilities")
    anc_sub = p_anc.add_subparsers(dest="anchor_cmd", required=True)
    p_anc_chk = anc_sub.add_parser("check", help="Check local toolchains, Docker daemon, swebench, and disk headroom")
    p_anc_chk.set_defaults(func=_cmd_anchor_check)

    p_anc_setup = anc_sub.add_parser("setup-polyglot", help="Clone or update local Aider Polyglot benchmark exercises")
    p_anc_setup.add_argument("--dir", default=None, help="Target checkout directory (default ~/.cache/stackbench/polyglot-benchmark)")
    p_anc_setup.add_argument("--ref", default=None, help="Optional git commit/tag to pin")
    p_anc_setup.set_defaults(func=_cmd_anchor_setup_polyglot)

    p_leg = sub.add_parser("legal", help="Legal document extraction benchmark (CUAD v1) utilities")
    leg_sub = p_leg.add_subparsers(dest="legal_cmd", required=True)
    p_leg_chk = leg_sub.add_parser("check", help="Check local CUAD v1 dataset status")
    p_leg_chk.add_argument("--dir", default=None, help="CUAD cache directory (default ~/.cache/stackbench/cuad)")
    p_leg_chk.set_defaults(func=_cmd_legal_check)

    p_leg_setup = leg_sub.add_parser("setup-cuad", help="Download and extract CUAD v1 (CC BY 4.0) from Zenodo")
    p_leg_setup.add_argument("--dir", default=None, help="Target cache directory (default ~/.cache/stackbench/cuad)")
    p_leg_setup.add_argument("--keep-zip", action="store_true", help="Keep downloaded CUAD_v1.zip after extracting CUAD_v1.json")
    p_leg_setup.set_defaults(func=_cmd_legal_setup_cuad)

    p_sb = sub.add_parser("sandbox", help="Manage Docker execution sandbox image")
    sb_sub = p_sb.add_subparsers(dest="sandbox_cmd", required=True)
    p_sb_chk = sb_sub.add_parser("check", help="Check Docker daemon and sandbox image availability")
    p_sb_chk.add_argument("--image", default=DEFAULT_SANDBOX_IMAGE, help="Sandbox image tag")
    p_sb_chk.set_defaults(func=_cmd_sandbox_check)

    p_sb_bld = sb_sub.add_parser("build", help="Build the local offline Docker sandbox image")
    p_sb_bld.add_argument("--image", default=DEFAULT_SANDBOX_IMAGE, help="Sandbox image tag")
    p_sb_bld.set_defaults(func=_cmd_sandbox_build)

    p_v04 = sub.add_parser("v04", help="StackBench v0.4 curated public benchmark suite utilities")
    v04_sub = p_v04.add_subparsers(dest="v04_cmd", required=True)
    p_v04_chk = v04_sub.add_parser("check", help="Check readiness of all v0.4 packages, datasets, and Docker environments")
    p_v04_chk.set_defaults(func=_cmd_v04_check)

    p_v04_setup = v04_sub.add_parser("setup", help="Download and cache pinned v0.4 public benchmark slices")
    p_v04_setup.add_argument("--no-polyglot", action="store_true", help="Skip Aider Polyglot clone/update")
    p_v04_setup.add_argument("--no-terminal-bench", action="store_true", help="Skip Terminal-Bench 2.0 clone/update")
    p_v04_setup.set_defaults(func=_cmd_v04_setup)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))
