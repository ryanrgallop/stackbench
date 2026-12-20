# stackbench

Reproducible evaluation and throughput benchmarking suite (`v0.3.0`) for comparing local inference stacks (weights, quantizations, KV-cache formats, serving engines, speculative decoding, reasoning effort, and hardware topologies) alongside cloud reference models.

All quality graders are deterministic code or hidden `pytest` acceptance suites without LLM-as-judge scoring. Every run records accuracy alongside streaming TTFT, decode throughput, token efficiency, clean-completion rate, and sanitized stack metadata.

## Tracks

- `perf`: Cold and warm-prefix prefill curves (8k to 256k), concurrent short-prompt prose/code decode sweeps (concurrency 1 to 8), multi-bot handoff overlap contention (`BotOverlapContentionCase`), and concurrent long-session cache stress (`MultiSessionCacheCase`). The multi-bot cases replicate a peer-bot chat workspace (for example, Grok-bot-style multi-agent rooms) where active bots stream replies to the user or peer bots while simultaneously waking idle bots into cold prefill, and where multiple long-lived bot sessions compete for prefix cache and shared KV memory across turns.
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

- `--profile fast`: Condensed `perf` (8k/32k/64k prefill curves, concurrency 1/4 short decode, multi-bot overlap `32k` 2 active + 1 waking and `64k` 2 active + 2 waking, and `4x32k` 3-round session cache stress), lean coding slice (`reso_pipeline/isolated_m6`, `git_workflow/fork_merge_conflict`, and `anchor/aider_polyglot_fast20`), `agent` (17 high-signal cases: 5 Safety floor tripwires run 1x + 6 discriminating Accuracy cases run 3x + 6 seeded multi-check stateful workflows run 3x), `ruler` (4 procedural RULER tasks x 128k/200k with a 16k max_tokens cap to prevent runaway thinking loops, plus 500k/900k with `--include-long`; depths exceeding `0.92 * context_window` score 0 cleanly as `context_window_exceeded`; legacy `longctx` is omitted from `fast` and opt-in via `--track longctx`), `legal` (10 full CUAD contracts / 410 checks, skip with `--no-legal`), `structured` (3 discriminating cases), `vision` (9 cases, skip with `--no-vision`), and `web_workflow` (2 live Playwright workflows, skip with `--no-web`). Every executed case writes an inspectable JSONL transcript under `results/<run_id>/transcripts/`.
- `--profile full`: Full `perf` (8k to 256k prefill curves, concurrency 1/2/4/8 short decode, multi-bot overlap matrix from 16k to 128k with up to 3 active and 2 waking bots, plus `4x32k` and `6x40k` 3-round session cache stress), full `reso_pipeline` (`continuous_m1_to_m6` + `isolated_m1..m6`), `fork_merge_conflict`, `agent` (16 x 10), `longctx` (32k to 900k x 3), `ruler` (5 procedural RULER tasks x 32k to 900k x 3), `legal` (20 full CUAD contracts / 820 checks), `structured` (14 x 5), `vision` (10 x 3), `web_workflow` (2 live Playwright workflows), and `anchor` (`polyglot_full225`, plus `--include-swebench`).

## Installation

```bash
uv venv --python 3.12
source .venv/bin/activate
uv pip install -e ".[all,dev]"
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
