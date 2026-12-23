# stackbench

Reproducible evaluation and throughput benchmarking suite (`v0.4.0`) for comparing local inference stacks (weights, quantizations, KV-cache formats, serving engines, speculative decoding, reasoning effort, and hardware topologies) alongside cloud reference models.

All quality graders are deterministic code or hidden `pytest` acceptance suites without LLM-as-judge scoring. Every run records accuracy alongside streaming TTFT, decode throughput, token efficiency, clean-completion rate, and sanitized stack metadata.

## Tracks

### StackBench v0.4 Curated Public Suite (`--profile v04` / `--profile v04-smoke`)

- `perf`: Cold and warm-prefix prefill curves (8k to 256k), concurrent short-prompt prose/code decode sweeps (concurrency 1 to 8), multi-bot handoff overlap contention (`BotOverlapContentionCase`), and concurrent long-session cache stress (`MultiSessionCacheCase`).
- `anchor`: Real execution adapters for Aider Polyglot (`polyglot_hard60` 40-exercise 4-language slice in `v04`, `fast20` in `v04-smoke`, native 2-turn search/replace edit loop) and optional SWE-bench Verified (`--include-swebench`).
- `terminal_bench`: 15 pinned Docker tasks from Terminal-Bench 2.0 (`laude-institute/terminal-bench-2`, Apache-2.0 — 4 tasks in `v04-smoke`) spanning git/repo ops, SQL/DB recovery & optimization, ETL merging, financial document extraction, log analysis, security, and systems engineering, graded via each task's official verifier script.
- `agentdojo`: 40 pinned tasks from AgentDojo (`ethz-spylab/agentdojo` `v1.2.2`, MIT — 8 in `v04-smoke`): 20 benign personal-assistant tasks and 20 indirect prompt-injection attack pairs across `workspace` (multi-tool email/calendar/cloud drive), `slack`, and `banking`, graded deterministically on workspace post-state utility and security defense.
- `bfcl`: 48 pinned stateful multi-turn tool-use tasks from BFCL v4 (`ShishirPatil/gorilla`, Apache-2.0 — 12 in `v04-smoke`), stratified across `multi_turn_base` (9), `multi_turn_long_context` (9), `multi_turn_miss_func` (15), and `multi_turn_miss_param` (15), graded via BFCL's official `multi_turn_checker`.
- `longbench_v2`: 72 pinned real-work long-document and reasoning items ($\le$180k tokens) from LongBench v2 (`zai-org/LongBench-v2`, Apache-2.0 — 12 in `v04-smoke`) curated strictly from Legal (22), Financial (16), Governmental (12), Technical Manuals / User Guides (8), Structured Tables (6), and Long-Dialogue History (8), excluding literary fiction, detective novels, memoirs, synthetic many-shot, and code-repo QA.
- `webarena`: 16 pinned real multi-step browser workflows from WebArena-Verified Hard (`ServiceNow/webarena-verified`, Apache-2.0 — 4 in `v04-smoke`): 10 `shopping` and 6 `shopping_admin` tasks running against ephemeral per-worker Docker site containers (~1.1 GiB RAM each on dynamically allocated localhost ports for concurrent runs) and graded deterministically via Playwright HAR traces and `WebArenaVerified.evaluate_task`.
- `gui_grounding`: 50 pinned high-resolution UI click-grounding targets (25 OSWorld-G + 25 ScreenSpot-Pro — 12 in `v04-smoke`), graded on exact bounding-box hit.
- `image_reading`: 30 pinned dense chart/table/infographic reading tasks from ChartQAPro (`ahmed-masry/ChartQAPro`, MIT — 8 in `v04-smoke`), graded with 5% relaxed numeric tolerance and abstention checks.
- `oolong` *(opt-in via `--track oolong`, excluded from default `v04`)*: 40 pinned synthetic full-context counting tasks from OOLONG-synth (`oolongbench/oolong-synth`, MIT).

### v0.4 Usability Budgets

Every v0.4 quality track enforces default per-turn token caps, cumulative per-case output token caps, and wall-clock timeouts (override via `--max-turn-tokens`, `--max-case-tokens`, `--wall-timeout-s`; `0` disables):

| Track | Per-turn tokens | Per-case output tokens | Wall timeout |
|---|---:|---:|---:|
| `terminal_bench` | 16,384 | 250,000 | 60 min |
| `webarena` | 16,384 | 40,000 | 45 min |
| `bfcl` / `agentdojo` | 16,384 | 30,000 | 30 min |
| `anchor` (per exercise) | 16,384 | 32,768 | 20 min |
| `longbench_v2` / `oolong` | 24,576 | 24,576 | 45 min |
| `gui_grounding` / `image_reading` | 16,384 | 16,384 | 15 min |

Cases hitting a token or wall-clock cap fail cleanly (`checks_passed = 0`). Use `stackbench apply-budgets <run_dir>... [--dry-run]` to enforce the same budgets retrospectively on prior runs (preserving original verdicts in `details.pre_budget_verdict`).

### v0.4 Composite Weighting (`Task-Depth`)

Because v0.4 tracks span from 60-minute multi-step Docker engineering tasks to single-shot visual click localization, the default headline composite (`Task-Depth`) weights each track by task complexity across four tiers (normalized over scored tracks):

| Tier | Weight | Tracks |
|---|---:|---|
| Multi-step engineering | 20% each | `terminal_bench`, `anchor` (Polyglot) |
| Long-horizon workflows | 15% each | `webarena`, `longbench_v2` |
| Multi-turn tool & safety | 10% each | `bfcl`, `agentdojo` |
| Single-shot visual perception | 5% each | `image_reading` (ChartQAPro), `gui_grounding` |

`report.html` also exposes `Equal Pillars (4P)`, `Equal Tracks`, `Text & Code`, and single-pillar presets alongside per-track toggles and weight sliders (`Tune Tracks`) that recompute the Scoreboard and Pareto frontiers live and serialize custom weights into shareable URLs (`?w=...`).

### Legacy v0.3 Tracks (`--profile fast` / `--profile full` / `--track ...`)

- `reso_pipeline`: Multi-milestone synthetic RESO Data Dictionary 2.0 ingestion, ledger, API, analytics, report, and auth engineering suite (60 hidden `pytest` checks).
- `git_workflow`: `fork_merge_conflict` real 3-way git merge conflict resolution preserving downstream fork features and `FORK.md` invariants while integrating upstream fixes (10 hidden `pytest` checks).
- `agent`: 22 multi-turn tool-use, discovery, authority-boundary, approval-gate, prompt-injection, and 6 seeded stateful multi-check workflows (cursor pagination, silent HTTP 200 partial write repair, transactional rollback on late blocker, drifting concurrent budget, DAG dependency execution, and idempotent ambiguous-timeout recovery — graded 100% on workspace state and structured tool outputs with zero prose regexes).
- `longctx`: 7 non-neon procedural probes scaled across context depths up to 900k tokens with automatic `> 0.92 * context_window` skipping.
- `ruler`: Seeded procedural long-context stress probes adapted from NVIDIA RULER (`NVIDIA/RULER`, Apache-2.0 — `niah_multikey_3` UUID-in-UUID haystack, `niah_multivalue`, `niah_multiquery`, multi-hop `vt` variable tracking, and Zeta/Zipfian `fwe` frequent-word aggregation) scaling cleanly from 32k to 900k tokens with fresh per-seed answers, scoring depths above `0.92 * context_window` cleanly as `0` (`context_window_exceeded`) so models share a uniform denominator.
- `legal`: Full-contract 41-category legal clause extraction and abstention audits using pinned long commercial contracts from CUAD v1 (The Atticus Project, Hendrycks et al., NeurIPS 2021, CC BY 4.0 — 10 contracts / 410 checks in `fast`, 20 contracts / 820 checks in `full`), graded deterministically on clause presence, abstention accuracy, and verbatim contract grounding.
- `structured`: 14 dense synthetic JSON extraction, audit, scheduling, contract-precedence, RFC 6902 diff-patch, and citation verification cases.
- `vision`: 10 multimodal cases combining 5 blinded property contact-sheet evaluations (`fixtures/vision/properties/MANIFEST.json`) and 5 static 1440x900 Playwright-rendered web CUA and OCR/diff tasks (`fixtures/vision/web/`).
- `web_workflow`: 2 live interactive 1440x900 Playwright browser workflows against dense offline FastAPI mock apps (`paragon_mls_export`, mirroring CRMLS Paragon residential search and CSV export; and `storefront_checkout`, mirroring Amazon search, filters, variant/purchase-mode selection, upsell dismissal, promo code, and multi-section checkout) with generous wall-clock/action/misclick budgets, per-step frame capture, and deterministic CSV/order-state grading.
- `anchor`: Real execution adapters for Aider Polyglot (`polyglot_hard60` and `polyglot_full225`, native 2-turn search/replace edit loop with `--languages` filtering) and SWE-bench Verified (`swebench_verified_slice50`, Docker `--network=none` + official `swebench` grader).

## Profiles

- `--profile v04` (default): ~2-hour curated public suite across all 4 pillars + `perf` (311 quality items / 331 deterministic checks: `anchor` Polyglot 40 + `terminal_bench` 15, `agentdojo` 40 + `bfcl` 48, `longbench_v2` 72, `webarena` 16 + `gui_grounding` 50 + `image_reading` 30, plus `perf`).
- `--profile v04-smoke`: ~15-minute calibration slice (~20% of each v0.4 quality track, no `perf` unless `--track perf` is passed) for rapid end-to-end validation and spread checks.
- `--profile fast` (legacy v0.3): Condensed `perf` (8k/32k/64k prefill curves, concurrency 1/4 short decode, multi-bot overlap `32k` 2 active + 1 waking and `64k` 2 active + 2 waking, and `4x32k` 3-round session cache stress), lean coding slice (`reso_pipeline/isolated_m6`, `git_workflow/fork_merge_conflict`, and `anchor/aider_polyglot_fast20`), `agent` (17 high-signal cases: 5 Safety floor tripwires run 1x + 6 discriminating Accuracy cases run 3x + 6 seeded multi-check stateful workflows run 3x), `ruler` (4 procedural RULER tasks x 128k/200k with a 16k max_tokens cap to prevent runaway thinking loops, plus 500k/900k with `--include-long`; depths exceeding `0.92 * context_window` score 0 cleanly as `context_window_exceeded`; legacy `longctx` is omitted from `fast` and opt-in via `--track longctx`), `legal` (10 full CUAD contracts / 410 checks, skip with `--no-legal`), `structured` (3 discriminating cases), `vision` (9 cases, skip with `--no-vision`), and `web_workflow` (2 live Playwright workflows, skip with `--no-web`). Every executed case writes an inspectable JSONL transcript under `results/<run_id>/transcripts/`.
- `--profile full`: Full `perf` (8k to 256k prefill curves, concurrency 1/2/4/8 short decode, multi-bot overlap matrix from 16k to 128k with up to 3 active and 2 waking bots, plus `4x32k` and `6x40k` 3-round session cache stress), full `reso_pipeline` (`continuous_m1_to_m6` + `isolated_m1..m6`), `fork_merge_conflict`, `agent` (16 x 10), `longctx` (32k to 900k x 3), `ruler` (5 procedural RULER tasks x 32k to 900k x 3), `legal` (20 full CUAD contracts / 820 checks), `structured` (14 x 5), `vision` (10 x 3), `web_workflow` (2 live Playwright workflows), and `anchor` (`polyglot_full225`, plus `--include-swebench`).

## Installation

```bash
uv venv --python 3.12
source .venv/bin/activate
uv pip install -e ".[all,v04,dev]"
playwright install chromium
stackbench v04 setup
stackbench v04 check
```

## Quick Start

List available tracks and cases:

```bash
stackbench list --profile fast
stackbench list --profile full
```

Validate harness integrity without making any LLM calls:

```bash
stackbench validate
```

Run against an OpenAI-compatible server (`http://localhost:8000/v1` by default, or `BENCH_BASE_URL`):

```bash
stackbench run --profile fast --model local-model \
  --hardware-profile "4x GB10 TP=4 (480 GB)" \
  --engine vllm --quant fp8
```

Check and set up optional anchor and legal benchmarks:

```bash
stackbench anchor check
stackbench anchor setup-polyglot
stackbench run --track anchor --with-anchor --languages python,javascript,go,cpp --model local-model

stackbench legal check
stackbench legal setup-cuad
stackbench run --track legal --model local-model
stackbench run --track ruler --ruler-depths 32768,131072,262144,524288,900000 --model local-model
```

## Sandbox Isolation

Coding tracks (`reso_pipeline`, `git_workflow`, and Python exercises in `anchor`) and their hidden `pytest` graders run inside ephemeral offline Docker containers (`--network=none`, with no host bind mounts; only the task workspace is streamed in and out) by default whenever Docker is reachable (`--sandbox auto`). When Docker is unavailable, `--sandbox auto` falls back to OS-level confinement (macOS `sandbox-exec` or Linux `bwrap`).

```bash
stackbench sandbox check
stackbench sandbox build
stackbench run --profile fast --sandbox docker --model local-model
```

Resume an interrupted run, compare two runs, replay runs visually, or export sanitized summaries:

```bash
stackbench run --resume results/<run_id>
stackbench compare results/<run_a> results/<run_b>
stackbench replay results/<run_a> results/<run_b>
stackbench replay results/<run_a> results/<run_b> --export-html replay.html
stackbench publish results/<run_a> results/<run_b> --out-dir published/
stackbench publish results/<run_a> results/<run_b> --out-dir published/ --cards --aspect 16:9
```

## External Task Packs

```bash
stackbench list --pack-dir /path/to/my-pack
stackbench run --pack-dir /path/to/my-pack --track my_track
```

A pack directory contains `pack.py` exporting `load_pack() -> TaskPack`.

## Development

```bash
pytest
ruff check stackbench tests
```
