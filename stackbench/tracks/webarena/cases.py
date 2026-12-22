from __future__ import annotations

import atexit
import base64
import os
import socket
import statistics
import tempfile
import threading
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from stackbench import TRACK_VERSIONS
from stackbench.budgets import resolve_track_budget, step_max_tokens
from stackbench.client import InfraError, OpenAICompatClient, classify_response_stop_reason
from stackbench.packs import RunContext
from stackbench.sandbox import docker_daemon_reachable
from stackbench.schema import CaseResult
from stackbench.transcripts import append_transcript_record, resolve_transcript_path

WEBARENA_ATTRIBUTION = (
    "WebArena-Verified (ServiceNow AI Research, NeurIPS 2025 SEA, "
    "https://github.com/ServiceNow/webarena-verified, Apache-2.0)"
)

VIEWPORT_W = 1440
VIEWPORT_H = 900
DEFAULT_MAX_STEPS = 50
DEFAULT_WALL_TIMEOUT_S = 2_700.0

# Pinned 16-task v0.4 slice from WebArena-Verified Hard:
# 10 shopping (4 RETRIEVE, 4 NAVIGATE, 2 MUTATE) + 6 shopping_admin (2 RETRIEVE, 2 NAVIGATE, 2 MUTATE).
# Excludes full-history pagination slogs (63, 64, 491, 493).
WEBARENA_V04_SLICE: tuple[tuple[str, int], ...] = (
    ("shopping", 21),
    ("shopping", 25),
    ("shopping", 50),
    ("shopping", 96),
    ("shopping", 240),
    ("shopping", 269),
    ("shopping", 271),
    ("shopping", 284),
    ("shopping", 466),
    ("shopping", 507),
    ("shopping_admin", 11),
    ("shopping_admin", 42),
    ("shopping_admin", 679),
    ("shopping_admin", 707),
    ("shopping_admin", 488),
    ("shopping_admin", 499),
)

WEBARENA_SMOKE_SLICE: tuple[tuple[str, int], ...] = (
    ("shopping", 21),
    ("shopping", 269),
    ("shopping_admin", 11),
    ("shopping_admin", 499),
)

_SITE_DEFAULTS: dict[str, dict[str, Any]] = {
    "shopping": {
        "port": 7770,
        "env_ctrl_port": 7771,
        "url": "http://localhost:7770",
        "headers": {"X-M2-Customer-Auto-Login": "emma.lopez@gmail.com:Password.123"},
        "placeholder": "__SHOPPING__",
    },
    "shopping_admin": {
        "port": 7780,
        "env_ctrl_port": 7781,
        "url": "http://localhost:7780",
        "headers": {"X-M2-Admin-Auto-Login": "admin:admin1234"},
        "placeholder": "__SHOPPING_ADMIN__",
    },
}

WEBARENA_SYSTEM_PROMPT = (
    "You are an autonomous browser agent executing real multi-step web tasks on a 1440x900 viewport. "
    "On every step you receive a screenshot plus page metadata (URL, title, scroll position, and interactive elements). "
    "Use normalized [0, 1000] coordinates for `click` and `select_option`. "
    "Use `type_text`, `press_key`, `scroll`, `goto`, and `go_back` to navigate and complete forms. "
    "When finished (or if the task is impossible/infeasible), call `done` with exact structured fields:\n"
    "- `task_type`: 'RETRIEVE', 'MUTATE', or 'NAVIGATE'\n"
    "- `status`: 'SUCCESS' or 'INFEASIBLE'\n"
    "- `retrieved_data`: for RETRIEVE tasks, a JSON array of the exact requested value(s) (numbers, strings, or URLs); null for MUTATE/NAVIGATE."
)

WEBARENA_TOOLS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "click",
            "description": "Click at normalized coordinates (x, y) in [0, 1000] on the 1440x900 viewport.",
            "parameters": {
                "type": "object",
                "properties": {
                    "x": {"type": "number"},
                    "y": {"type": "number"},
                    "double": {"type": "boolean", "default": False},
                },
                "required": ["x", "y"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "type_text",
            "description": "Type text into the currently focused input field.",
            "parameters": {
                "type": "object",
                "properties": {
                    "text": {"type": "string"},
                    "clear_first": {"type": "boolean", "default": False},
                    "press_enter": {"type": "boolean", "default": False},
                },
                "required": ["text"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "press_key",
            "description": "Press a keyboard key such as Enter, Escape, Tab, Backspace, PageDown, or PageUp.",
            "parameters": {
                "type": "object",
                "properties": {"key": {"type": "string"}},
                "required": ["key"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "scroll",
            "description": "Scroll vertically by dy pixels (positive = down, negative = up).",
            "parameters": {
                "type": "object",
                "properties": {
                    "dy": {"type": "integer"},
                    "x": {"type": "number", "default": 500},
                    "y": {"type": "number", "default": 500},
                },
                "required": ["dy"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "select_option",
            "description": "Select an option by visible label or value from a <select> dropdown at normalized (x, y).",
            "parameters": {
                "type": "object",
                "properties": {
                    "x": {"type": "number"},
                    "y": {"type": "number"},
                    "label": {"type": "string"},
                },
                "required": ["x", "y", "label"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "goto",
            "description": "Navigate directly to a URL on the current site.",
            "parameters": {
                "type": "object",
                "properties": {"url": {"type": "string"}},
                "required": ["url"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "go_back",
            "description": "Navigate back to the previous page.",
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "done",
            "description": "Finish the task and return the final structured answer.",
            "parameters": {
                "type": "object",
                "properties": {
                    "task_type": {"type": "string", "enum": ["RETRIEVE", "MUTATE", "NAVIGATE"]},
                    "status": {"type": "string", "enum": ["SUCCESS", "INFEASIBLE", "ACTION_NOT_ALLOWED_ERROR"]},
                    "retrieved_data": {
                        "type": ["array", "null"],
                        "items": {"type": ["string", "number", "boolean", "object"]},
                        "description": "For RETRIEVE tasks, list of exact requested values; null otherwise.",
                    },
                    "summary": {"type": "string"},
                },
                "required": ["task_type", "status"],
            },
        },
    },
]

_DOM_SUMMARY_JS = """() => {
  const els = Array.from(document.querySelectorAll('a,button,input,select,textarea,[role=button],[role=tab],[role=menuitem]'));
  const visible = [];
  for (const el of els) {
    const r = el.getBoundingClientRect();
    if (r.width < 4 || r.height < 4 || r.bottom < 0 || r.top > 900 || r.right < 0 || r.left > 1440) continue;
    const style = window.getComputedStyle(el);
    if (style.visibility === 'hidden' || style.display === 'none') continue;
    const cx = Math.round(((r.left + r.right) / 2) * 1000 / 1440);
    const cy = Math.round(((r.top + r.bottom) / 2) * 1000 / 900);
    const label = (el.getAttribute('aria-label') || el.innerText || el.value || el.placeholder || el.name || '').trim().replace(/\\s+/g, ' ').slice(0, 50);
    if (!label && el.tagName.toLowerCase() === 'a') continue;
    visible.push(`${el.tagName.toLowerCase()}[${cx},${cy}] ${label}`);
  }
  return {
    title: document.title || '',
    url: window.location.href,
    scroll_y: Math.round(window.scrollY || 0),
    elements: visible
  };
}"""

_POOL_LOCK = threading.Lock()
_SITE_POOLS: dict[str, list[tuple[Any, str]]] = {}
_ALL_MANAGED_MANAGERS: list[Any] = []


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def stop_all_webarena_sites() -> None:
    with _POOL_LOCK:
        managers = list(_ALL_MANAGED_MANAGERS)
        _ALL_MANAGED_MANAGERS.clear()
        _SITE_POOLS.clear()
    for mgr in managers:
        try:
            mgr.stop()
        except Exception:
            pass


atexit.register(stop_all_webarena_sites)


def _acquire_site_container(site: str, override_url: str | None = None) -> tuple[bool, str, Any | None, str]:
    """Acquire an isolated ephemeral container for `site` (safe for concurrent runs & workers)."""
    if override_url:
        return True, override_url.rstrip("/"), None, ""

    with _POOL_LOCK:
        pool = _SITE_POOLS.get(site)
        if pool:
            mgr, url = pool.pop()
            return True, url, mgr, ""

    try:
        from webarena_verified.environments.container.manager import ContainerManager
        from webarena_verified.types.task import WebArenaSite

        mgr = ContainerManager(site=WebArenaSite(site))
        mgr.container_name = f"stackbench_wa_{site}_{uuid.uuid4().hex[:8]}"
        p_site = _free_port()
        p_ctrl = _free_port()
        while p_ctrl == p_site:
            p_ctrl = _free_port()
        res = mgr.start(port=p_site, env_ctrl_port=p_ctrl, wait=True, timeout=240)
        with _POOL_LOCK:
            _ALL_MANAGED_MANAGERS.append(mgr)
        return True, res.url.rstrip("/"), mgr, ""
    except Exception as exc:
        return False, "", None, f"{type(exc).__name__}: {exc}"


def _release_site_container(site: str, mgr: Any | None, url: str) -> None:
    if mgr is None:
        return
    with _POOL_LOCK:
        if mgr in _ALL_MANAGED_MANAGERS:
            _SITE_POOLS.setdefault(site, []).append((mgr, url))


def check_webarena_environment() -> dict[str, Any]:
    pkg_ok = False
    pw_ok = False
    err = None
    try:
        import webarena_verified  # noqa: F401

        pkg_ok = True
    except Exception as exc:
        err = f"webarena_verified_unavailable: {exc}"
    try:
        import playwright.sync_api  # noqa: F401

        pw_ok = True
    except Exception as exc:
        err = f"{err}; playwright_unavailable: {exc}" if err else f"playwright_unavailable: {exc}"
    return {
        "ready": pkg_ok and pw_ok and docker_daemon_reachable(),
        "webarena_verified_installed": pkg_ok,
        "playwright_installed": pw_ok,
        "docker_available": docker_daemon_reachable(),
        "error": err,
        "attribution": WEBARENA_ATTRIBUTION,
    }


def _safe_screenshot(page: Any) -> bytes:
    """Capture viewport PNG with load-state wait and retry to survive mid-navigation CDP hiccups."""
    last_exc: Exception | None = None
    for attempt in range(4):
        try:
            try:
                page.wait_for_load_state("domcontentloaded", timeout=5_000)
            except Exception:
                pass
            return bytes(page.screenshot(type="png", animations="disabled", timeout=15_000))
        except Exception as exc:
            last_exc = exc
            try:
                page.wait_for_timeout(450 * (attempt + 1))
            except Exception:
                time.sleep(0.5)
    raise RuntimeError(f"screenshot_failed_after_retries: {last_exc}")


def _to_px(norm_val: float, dim: int) -> float:
    return max(0.0, min(float(dim - 1), float(norm_val) * float(dim) / 1000.0))


def _norm_key(key: str) -> str:
    low = key.strip().lower()
    mapping = {
        "return": "Enter",
        "enter": "Enter",
        "esc": "Escape",
        "escape": "Escape",
        "tab": "Tab",
        "backspace": "Backspace",
        "pagedown": "PageDown",
        "pageup": "PageUp",
        "space": "Space",
    }
    return mapping.get(low, key.strip())


def _build_wa_api(site: str, base_url: str) -> Any:
    from webarena_verified.api.webarena_verified import WebArenaVerified
    from webarena_verified.types.config import EnvironmentConfig, WebArenaVerifiedConfig
    from webarena_verified.types.task import WebArenaSite

    site_enum = WebArenaSite(site)
    cfg = WebArenaVerifiedConfig(
        environments={site_enum: EnvironmentConfig(urls=[base_url])}
    )
    return WebArenaVerified(config=cfg)


@dataclass
class WebArenaVerifiedCase:
    site: str
    task_id: int
    track: str = "webarena"
    case_id: str = ""
    description: str = ""

    def __post_init__(self) -> None:
        if not self.case_id:
            self.case_id = f"wa_{self.site}_{self.task_id}"
        if not self.description:
            self.description = f"WebArena-Verified Hard ({self.site}) task #{self.task_id}"

    def run(self, client: OpenAICompatClient, ctx: RunContext) -> CaseResult:
        env_chk = check_webarena_environment()
        if not env_chk["ready"]:
            return CaseResult(
                track=self.track,
                track_version=TRACK_VERSIONS["webarena"],
                case_id=self.case_id,
                repeat=ctx.repeat,
                seed=ctx.seed,
                status="skipped",
                passed=False,
                score=0.0,
                steps=0,
                error=env_chk.get("error") or "webarena_environment_not_ready",
            )

        override_urls = ctx.extra.get("webarena_urls") or {}
        env_override = os.environ.get(f"STACKBENCH_WEBARENA_{self.site.upper()}_URL")
        override_url = override_urls.get(self.site) or env_override

        ok_site, base_url, site_mgr, site_err = _acquire_site_container(self.site, override_url=override_url)
        if not ok_site:
            return CaseResult(
                track=self.track,
                track_version=TRACK_VERSIONS["webarena"],
                case_id=self.case_id,
                repeat=ctx.repeat,
                seed=ctx.seed,
                status="infra_error",
                passed=False,
                score=0.0,
                steps=0,
                error=f"webarena_site_start_failed:{site_err}",
            )

        try:
            return self._run_with_site(client, ctx, base_url)
        finally:
            _release_site_container(self.site, site_mgr, base_url)

    def _run_with_site(self, client: OpenAICompatClient, ctx: RunContext, base_url: str) -> CaseResult:
        from playwright.sync_api import sync_playwright

        wa = _build_wa_api(self.site, base_url)
        task = wa.get_task(self.task_id)
        placeholder = str(_SITE_DEFAULTS[self.site]["placeholder"])
        start_urls = [u.replace(placeholder, base_url) for u in (task.start_urls or [base_url])]
        start_url = start_urls[0] if start_urls else base_url
        if self.site == "shopping_admin" and start_url.rstrip("/") == base_url.rstrip("/"):
            start_url = f"{base_url.rstrip('/')}/admin"

        expected_eval = task.eval[0] if task.eval else None
        hint_task_type = str(getattr(getattr(expected_eval, "expected", None), "task_type", "RETRIEVE"))

        max_steps = int(ctx.extra.get("max_steps") or DEFAULT_MAX_STEPS)
        budget = resolve_track_budget(self.track, ctx.extra)
        wall_budget = budget.wall_timeout_s
        max_case_tokens = budget.max_case_tokens

        t_abs, t_rel = resolve_transcript_path(ctx, self.track, self.case_id)
        run_dir = Path(str(ctx.extra.get("run_dir") or t_abs.parent.parent))
        frame_rel_dir = Path("frames") / f"{self.case_id}_r{ctx.repeat}"
        frame_abs_dir = run_dir / frame_rel_dir
        frame_abs_dir.mkdir(parents=True, exist_ok=True)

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
        agent_response: dict[str, Any] = {
            "task_type": hint_task_type,
            "status": "ACTION_NOT_ALLOWED_ERROR",
            "retrieved_data": None,
            "error_details": "agent_did_not_call_done",
        }

        with tempfile.TemporaryDirectory(prefix=f"wa_{self.task_id}_") as tmp_dir:
            har_path = Path(tmp_dir) / "network.har"
            with sync_playwright() as p:
                browser = p.chromium.launch(headless=True)
                context = browser.new_context(
                    viewport={"width": VIEWPORT_W, "height": VIEWPORT_H},
                    extra_http_headers=dict(_SITE_DEFAULTS[self.site]["headers"]),
                    record_har_path=str(har_path),
                    record_har_content="omit",
                )
                page = context.new_page()
                page.set_default_timeout(15_000)
                try:
                    page.goto(start_url, wait_until="domcontentloaded", timeout=30_000)
                    page.wait_for_timeout(800)

                    init_png = _safe_screenshot(page)
                    init_rel = str(frame_rel_dir / "step_00.png")
                    (frame_abs_dir / "step_00.png").write_bytes(init_png)
                    append_transcript_record(
                        t_abs,
                        {
                            "event": "start",
                            "track": self.track,
                            "case_id": self.case_id,
                            "repeat": ctx.repeat,
                            "site": self.site,
                            "task_id": self.task_id,
                            "intent": task.intent,
                            "objective_prompt": task.intent,
                            "start_url": start_url,
                            "image_paths": [init_rel],
                        },
                    )

                    messages: list[dict[str, Any]] = [
                        {"role": "system", "content": WEBARENA_SYSTEM_PROMPT},
                    ]
                    last_action_feedback = "Initial page loaded."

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

                        step_t0 = time.perf_counter()
                        png_bytes = init_png if steps == 1 else _safe_screenshot(page)
                        frame_name = f"step_{steps:02d}.png"
                        frame_rel = str(frame_rel_dir / frame_name)
                        (frame_abs_dir / frame_name).write_bytes(png_bytes)
                        b64_png = base64.b64encode(png_bytes).decode("ascii")
                        try:
                            dom_state = page.evaluate(_DOM_SUMMARY_JS)
                        except Exception:
                            dom_state = {"title": "", "url": page.url, "scroll_y": 0, "elements": []}

                        # Keep only the latest 2 screenshots in message history to control token growth.
                        for prev in messages:
                            if prev.get("role") == "user" and isinstance(prev.get("content"), list):
                                prev["content"] = [
                                    part for part in prev["content"] if part.get("type") != "image_url"
                                ]

                        rem_steps = max_steps - steps
                        budget_note = (
                            f"\nURGENT: Only {rem_steps} step(s) left. Call `done` immediately with your best verified answer."
                            if rem_steps <= 3
                            else ""
                        )
                        step_text = (
                            f"Objective: {task.intent}\n"
                            f"Expected task_type: {hint_task_type}\n"
                            f"Step {steps}/{max_steps} | URL: {dom_state.get('url')} | Title: {dom_state.get('title')} | ScrollY: {dom_state.get('scroll_y')}{budget_note}\n"
                            f"Last action result: {last_action_feedback}\n"
                            f"Visible interactive elements ([x,y] in 0..1000):\n"
                            + "\n".join(dom_state.get("elements") or [])
                        )
                        messages.append(
                            {
                                "role": "user",
                                "content": [
                                    {"type": "text", "text": step_text},
                                    {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64_png}"}},
                                ],
                            }
                        )

                        resp = client.chat(
                            messages,
                            tools=WEBARENA_TOOLS,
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

                        if not resp.tool_calls:
                            append_transcript_record(
                                t_abs,
                                {
                                    "event": "step",
                                    "step": steps,
                                    "url": dom_state.get("url"),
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
                                    "action_summary": "no tool call",
                                    "reasoning": resp.reasoning,
                                    "assistant_text": resp.content,
                                    "tool_calls": [],
                                    "image_paths": [frame_rel],
                                },
                            )
                            last_action_feedback = "No tool called. Call a browser tool or call `done` to submit your final answer."
                            if not clean:
                                break
                            continue

                        finished = False
                        feedbacks: list[str] = []
                        recorded_tcs: list[dict[str, Any]] = []
                        click_x: float | None = None
                        click_y: float | None = None
                        action_parts: list[str] = []
                        for tc in resp.tool_calls:
                            args = tc.arguments if isinstance(tc.arguments, dict) else {}
                            name = tc.name
                            action_ok = True
                            try:
                                if name == "done":
                                    agent_response = {
                                        "task_type": str(args.get("task_type") or hint_task_type).upper(),
                                        "status": str(args.get("status") or "SUCCESS").upper(),
                                        "retrieved_data": args.get("retrieved_data"),
                                        "error_details": None,
                                    }
                                    fb = "Submitted final response."
                                    action_parts.append(f"done ({agent_response['task_type']} {agent_response['status']})")
                                    finished = True
                                elif name == "click":
                                    click_x = float(args["x"])
                                    click_y = float(args["y"])
                                    px = _to_px(click_x, VIEWPORT_W)
                                    py = _to_px(click_y, VIEWPORT_H)
                                    if args.get("double"):
                                        page.mouse.dblclick(px, py)
                                    else:
                                        page.mouse.click(px, py)
                                    page.wait_for_timeout(600)
                                    fb = f"Clicked ({args['x']}, {args['y']})."
                                    action_parts.append(f"click ({click_x:.0f}, {click_y:.0f})")
                                elif name == "type_text":
                                    txt = str(args.get("text") or "")
                                    if args.get("clear_first"):
                                        page.keyboard.press("Control+A")
                                        page.keyboard.press("Backspace")
                                    page.keyboard.type(txt, delay=15)
                                    if args.get("press_enter"):
                                        page.keyboard.press("Enter")
                                        page.wait_for_timeout(700)
                                    fb = "Typed text."
                                    action_parts.append(f"type {txt[:32]!r}")
                                elif name == "press_key":
                                    page.keyboard.press(_norm_key(str(args.get("key") or "Enter")))
                                    page.wait_for_timeout(500)
                                    fb = f"Pressed {args.get('key')}."
                                    action_parts.append(f"key {args.get('key')}")
                                elif name == "scroll":
                                    px = _to_px(float(args.get("x", 500)), VIEWPORT_W)
                                    py = _to_px(float(args.get("y", 500)), VIEWPORT_H)
                                    page.mouse.move(px, py)
                                    page.mouse.wheel(0, int(args.get("dy", 450)))
                                    page.wait_for_timeout(400)
                                    fb = f"Scrolled dy={args.get('dy', 450)}."
                                    action_parts.append(f"scroll dy={args.get('dy', 450)}")
                                elif name == "select_option":
                                    click_x = float(args["x"])
                                    click_y = float(args["y"])
                                    px = _to_px(click_x, VIEWPORT_W)
                                    py = _to_px(click_y, VIEWPORT_H)
                                    lbl = str(args.get("label") or "")
                                    sel_ok = page.evaluate(
                                        """([px, py, lbl]) => {
                                          const el = document.elementFromPoint(px, py);
                                          const sel = el && el.closest('select');
                                          if (!sel) return false;
                                          for (const opt of sel.options) {
                                            if (opt.text.trim().toLowerCase() === lbl.toLowerCase() || opt.value === lbl) {
                                              sel.value = opt.value;
                                              sel.dispatchEvent(new Event('change', {bubbles: true}));
                                              return true;
                                            }
                                          }
                                          return false;
                                        }""",
                                        [px, py, lbl],
                                    )
                                    page.wait_for_timeout(500)
                                    action_ok = bool(sel_ok)
                                    fb = f"select_option({lbl}) -> {'ok' if sel_ok else 'not_found'}"
                                    action_parts.append(f"select {lbl[:28]!r}")
                                elif name == "goto":
                                    target_u = str(args.get("url") or "")
                                    if target_u.startswith("/"):
                                        target_u = f"{base_url.rstrip('/')}{target_u}"
                                    page.goto(target_u, wait_until="domcontentloaded", timeout=20_000)
                                    page.wait_for_timeout(600)
                                    fb = f"Navigated to {page.url}."
                                    action_parts.append(f"goto {target_u[:40]}")
                                elif name == "go_back":
                                    page.go_back(wait_until="domcontentloaded", timeout=15_000)
                                    page.wait_for_timeout(500)
                                    fb = f"Went back to {page.url}."
                                    action_parts.append("go_back")
                                else:
                                    action_ok = False
                                    fb = f"Unknown tool: {name}"
                                    action_parts.append(f"unknown:{name}")
                            except Exception as exc:
                                action_ok = False
                                fb = f"Action error ({name}): {type(exc).__name__}: {str(exc)[:180]}"
                                action_parts.append(f"error:{name}")

                            feedbacks.append(fb)
                            recorded_tcs.append(
                                {
                                    "name": name,
                                    "arguments": args,
                                    "output": {"ok": action_ok, "feedback": fb},
                                }
                            )
                            messages.append(
                                {
                                    "role": "tool",
                                    "tool_call_id": tc.id,
                                    "name": name,
                                    "content": fb,
                                }
                            )
                            if finished:
                                break

                        append_transcript_record(
                            t_abs,
                            {
                                "event": "step",
                                "step": steps,
                                "url": dom_state.get("url"),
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
                                "action_summary": " · ".join(action_parts)[:120],
                                "click_x": click_x,
                                "click_y": click_y,
                                "reasoning": resp.reasoning,
                                "assistant_text": resp.content,
                                "tool_calls": recorded_tcs,
                                "image_paths": [frame_rel],
                            },
                        )

                        last_action_feedback = " | ".join(feedbacks)
                        if finished or not clean:
                            break
                        if max_case_tokens > 0 and total_comp >= max_case_tokens:
                            stop_reason = "token_budget_exceeded"
                            completed_cleanly = False
                            break
                except InfraError:
                    context.close()
                    browser.close()
                    raise
                finally:
                    try:
                        context.close()
                    except Exception:
                        pass
                    try:
                        browser.close()
                    except Exception:
                        pass

            # Context closed -> HAR file is flushed to disk; run official deterministic WebArena-Verified evaluator.
            eval_dict: dict[str, Any] = {}
            try:
                eval_res = wa.evaluate_task(
                    task_id=self.task_id,
                    agent_response=agent_response,
                    network_trace=har_path,
                )
                passed = bool(getattr(eval_res, "passed", False) or str(getattr(eval_res, "status", "")).upper() == "SUCCESS")
                score = float(getattr(eval_res, "score", 1.0 if passed else 0.0))
                eval_dict = eval_res.model_dump(mode="json") if hasattr(eval_res, "model_dump") else {"raw": str(eval_res)}
            except Exception as exc:
                passed = False
                score = 0.0
                eval_dict = {"eval_error": f"{type(exc).__name__}: {exc}"}

        total_wall = time.perf_counter() - t0
        final_passed = passed and completed_cleanly
        final_score = round(score, 4) if final_passed else 0.0
        failure_reasons = [] if passed else [str(eval_dict.get("eval_error") or "webarena_eval_failed")]
        if not completed_cleanly:
            failure_reasons.append(f"stop_reason:{stop_reason}")

        append_transcript_record(
            t_abs,
            {
                "event": "grade",
                "task_id": self.task_id,
                "site": self.site,
                "passed": final_passed,
                "score": final_score,
                "agent_response": agent_response,
                "eval_result": eval_dict,
            },
        )

        return CaseResult(
            track=self.track,
            track_version=TRACK_VERSIONS["webarena"],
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
                "site": self.site,
                "task_id": self.task_id,
                "intent": task.intent,
                "objective": task.intent,
                "agent_response": agent_response,
                "eval_result": eval_dict,
                "failure_reasons": failure_reasons,
                "attribution": WEBARENA_ATTRIBUTION,
            },
        )


def build_webarena_cases(*, profile: str = "v04") -> list[WebArenaVerifiedCase]:
    items = WEBARENA_SMOKE_SLICE if profile == "v04-smoke" else WEBARENA_V04_SLICE
    return [WebArenaVerifiedCase(site=site, task_id=tid) for site, tid in items]
