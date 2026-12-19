from __future__ import annotations

import base64
import hashlib
import json
import socket
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import httpx
import uvicorn
from fastapi import FastAPI

from stackbench.client import InfraError, OpenAICompatClient
from stackbench.transcripts import append_transcript_record

VIEWPORT_W = 1440
VIEWPORT_H = 900

try:
    from playwright.sync_api import sync_playwright

    PLAYWRIGHT_AVAILABLE = True
except Exception:  # pragma: no cover
    sync_playwright = None  # type: ignore[assignment]
    PLAYWRIGHT_AVAILABLE = False


WEB_TOOLS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "click",
            "description": (
                "Click at normalized coordinates (x, y) on the 1440x900 viewport, where "
                "x is in [0, 1000] (left to right) and y is in [0, 1000] (top to bottom)."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "x": {"type": "number", "description": "Horizontal coordinate in [0, 1000]"},
                    "y": {"type": "number", "description": "Vertical coordinate in [0, 1000]"},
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
                    "clear_first": {
                        "type": "boolean",
                        "default": False,
                        "description": "Select-all and clear existing text before typing.",
                    },
                    "press_enter": {
                        "type": "boolean",
                        "default": False,
                        "description": "Press Enter after typing.",
                    },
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
                "properties": {
                    "key": {"type": "string"},
                },
                "required": ["key"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "scroll",
            "description": "Scroll vertically by dy pixels (positive scrolls down, negative scrolls up).",
            "parameters": {
                "type": "object",
                "properties": {
                    "dy": {"type": "integer", "description": "Vertical scroll delta in pixels"},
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
            "description": (
                "Select an option by visible label or value from a native <select> dropdown "
                "located at normalized coordinates (x, y) in [0, 1000]."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "x": {"type": "number"},
                    "y": {"type": "number"},
                    "label": {"type": "string", "description": "Visible option text or value"},
                },
                "required": ["x", "y", "label"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "done",
            "description": "Call when the workflow objective is completely finished.",
            "parameters": {
                "type": "object",
                "properties": {
                    "summary": {"type": "string"},
                },
                "required": ["summary"],
            },
        },
    },
]

_PROBE_JS = """([px, py]) => {
  const el = document.elementFromPoint(px, py);
  if (!el) return { interactive: false, disabled: false, tag: 'none', track_id: '', text: '' };
  const selector = 'a,button,input,select,textarea,label,[role=button],[role=tab],[role=menuitem],[role=checkbox],[role=radio],[role=option],[onclick],[data-interactive],[data-track-id],th.sortable';
  const hit = el.closest(selector);
  const target = hit || el;
  const disabled = Boolean(target.disabled || target.getAttribute('aria-disabled') === 'true');
  const txt = (target.getAttribute('aria-label') || target.innerText || target.value || target.placeholder || '').trim().replace(/\\s+/g, ' ').slice(0, 80);
  return {
    interactive: Boolean(hit),
    disabled: disabled,
    tag: (target.tagName || '').toLowerCase(),
    track_id: target.getAttribute('data-track-id') || target.id || '',
    text: txt
  };
}"""

_STATE_JS = """() => {
  const modal = document.querySelector('.modal-backdrop.open, .modal-bg.open');
  const modalTitle = modal ? (modal.querySelector('.modal-head, .modal-top')?.innerText || modal.id || 'modal').trim().slice(0, 60) : null;
  return {
    title: document.title || '',
    url: window.location.pathname + window.location.search,
    scroll_y: Math.round(window.scrollY || 0),
    active_modal: modalTitle
  };
}"""


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


class LocalASGIAppServer:
    """Runs a FastAPI app on an ephemeral 127.0.0.1 port in a daemon thread."""

    def __init__(self, app: FastAPI) -> None:
        self._app = app
        self.port = _free_port()
        self.base_url = f"http://127.0.0.1:{self.port}"
        self._server: uvicorn.Server | None = None
        self._thread: threading.Thread | None = None

    def __enter__(self) -> LocalASGIAppServer:
        config = uvicorn.Config(
            self._app,
            host="127.0.0.1",
            port=self.port,
            log_level="error",
            access_log=False,
        )
        self._server = uvicorn.Server(config)
        self._server.install_signal_handlers = lambda: None  # type: ignore[method-assign]
        self._thread = threading.Thread(target=self._server.run, daemon=True)
        self._thread.start()

        deadline = time.perf_counter() + 10.0
        while time.perf_counter() < deadline:
            try:
                resp = httpx.get(self.base_url + "/", timeout=1.0)
                if resp.status_code == 200:
                    return self
            except Exception:
                pass
            time.sleep(0.05)
        raise RuntimeError(f"Local mock server failed to start on {self.base_url}")

    def __exit__(self, *_exc: object) -> None:
        if self._server is not None:
            self._server.should_exit = True
        if self._thread is not None:
            self._thread.join(timeout=5.0)


@dataclass
class DownloadedArtifact:
    filename: str
    path: Path
    content: bytes


@dataclass
class BrowserLoopResult:
    stop_reason: str
    final_summary: str
    steps: int
    wall_s: float
    misclicks: int
    downloads: list[DownloadedArtifact] = field(default_factory=list)
    frame_paths: list[str] = field(default_factory=list)
    telemetry: dict[str, Any] = field(default_factory=dict)
    infra_error: str | None = None


def _png_data_url(png_bytes: bytes) -> str:
    return "data:image/png;base64," + base64.b64encode(png_bytes).decode("ascii")


def _prune_old_screenshots(messages: list[dict[str, Any]], *, keep_last: int = 2) -> None:
    image_msg_indices: list[int] = []
    for idx, msg in enumerate(messages):
        if msg.get("role") != "user":
            continue
        content = msg.get("content")
        if isinstance(content, list) and any(
            isinstance(part, dict) and part.get("type") == "image_url" for part in content
        ):
            image_msg_indices.append(idx)

    if len(image_msg_indices) <= keep_last:
        return

    for idx in image_msg_indices[:-keep_last]:
        content = messages[idx].get("content")
        if not isinstance(content, list):
            continue
        new_parts: list[dict[str, Any]] = []
        for part in content:
            if isinstance(part, dict) and part.get("type") == "image_url":
                new_parts.append({"type": "text", "text": "[Earlier browser screenshot omitted from context history]"})
            else:
                new_parts.append(part)
        messages[idx]["content"] = new_parts


def _norm_to_px(x: float, y: float) -> tuple[float, float]:
    return (x * VIEWPORT_W / 1000.0, y * VIEWPORT_H / 1000.0)


def _execute_browser_tool(
    page: Any,
    name: str,
    args: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, Any]]:
    meta: dict[str, Any] = {
        "click_x": None,
        "click_y": None,
        "hit_interactive": None,
        "misclick": False,
        "clicked_element": None,
        "action_summary": name,
    }

    if name == "click":
        try:
            x = float(args.get("x", -1))
            y = float(args.get("y", -1))
        except (TypeError, ValueError):
            meta["hit_interactive"] = False
            meta["misclick"] = False
            return {
                "ok": False,
                "error": "invalid_coordinates: x and y must be plain numbers between 0 and 1000, not arrays or strings",
            }, meta
        double = bool(args.get("double", False))
        meta["click_x"] = round(x, 1)
        meta["click_y"] = round(y, 1)
        meta["action_summary"] = f"{'dblclick' if double else 'click'}({x:.0f}, {y:.0f})"
        if not (0.0 <= x <= 1000.0 and 0.0 <= y <= 1000.0):
            meta["hit_interactive"] = False
            meta["misclick"] = True
            return {"ok": False, "error": "coordinates_out_of_bounds", "misclick": True}, meta

        px, py = _norm_to_px(x, y)
        probe = page.evaluate(_PROBE_JS, [px, py])
        meta["clicked_element"] = probe
        interactive = bool(probe.get("interactive")) and not bool(probe.get("disabled"))
        meta["hit_interactive"] = interactive
        meta["misclick"] = not interactive
        if double:
            page.mouse.dblclick(px, py)
        else:
            page.mouse.click(px, py)
        page.wait_for_timeout(180)
        return {
            "ok": True,
            "interactive": interactive,
            "misclick": not interactive,
            "element": probe,
        }, meta

    if name == "type_text":
        text = str(args.get("text", ""))
        clear_first = bool(args.get("clear_first", False))
        press_enter = bool(args.get("press_enter", False))
        meta["action_summary"] = f"type_text({text!r})"
        if clear_first:
            page.keyboard.press("ControlOrMeta+a")
            page.keyboard.press("Backspace")
        page.keyboard.type(text, delay=10)
        if press_enter:
            page.keyboard.press("Enter")
        page.wait_for_timeout(180)
        return {"ok": True, "typed": text}, meta

    if name == "press_key":
        raw_key = str(args.get("key", "")).strip()
        key_aliases = {
            "enter": "Enter",
            "return": "Enter",
            "tab": "Tab",
            "esc": "Escape",
            "escape": "Escape",
            "backspace": "Backspace",
            "delete": "Delete",
            "space": "Space",
            "up": "ArrowUp",
            "down": "ArrowDown",
            "left": "ArrowLeft",
            "right": "ArrowRight",
            "arrowup": "ArrowUp",
            "arrowdown": "ArrowDown",
            "arrowleft": "ArrowLeft",
            "arrowright": "ArrowRight",
            "pagedown": "PageDown",
            "pageup": "PageUp",
            "home": "Home",
            "end": "End",
        }
        key = key_aliases.get(raw_key.lower(), raw_key)
        meta["action_summary"] = f"press_key({key})"
        try:
            page.keyboard.press(key)
        except Exception as exc:
            return {"ok": False, "error": f"invalid_key:{raw_key}", "detail": str(exc)[:160]}, meta
        page.wait_for_timeout(180)
        return {"ok": True, "key": key}, meta

    if name == "scroll":
        try:
            dy = int(float(args.get("dy", 400)))
            x = float(args.get("x", 500))
            y = float(args.get("y", 500))
        except (TypeError, ValueError):
            return {"ok": False, "error": "invalid_scroll_args"}, meta
        px, py = _norm_to_px(max(0.0, min(1000.0, x)), max(0.0, min(1000.0, y)))
        meta["action_summary"] = f"scroll(dy={dy})"
        page.mouse.move(px, py)
        page.mouse.wheel(0, dy)
        page.wait_for_timeout(180)
        return {"ok": True, "dy": dy}, meta

    if name == "select_option":
        try:
            x = float(args.get("x", -1))
            y = float(args.get("y", -1))
        except (TypeError, ValueError):
            meta["hit_interactive"] = False
            meta["misclick"] = False
            return {
                "ok": False,
                "error": "invalid_coordinates: x and y must be plain numbers between 0 and 1000, not arrays or strings",
            }, meta
        label = str(args.get("label", ""))
        meta["click_x"] = round(x, 1)
        meta["click_y"] = round(y, 1)
        meta["action_summary"] = f"select_option({x:.0f}, {y:.0f}, {label!r})"
        if not (0.0 <= x <= 1000.0 and 0.0 <= y <= 1000.0):
            meta["hit_interactive"] = False
            meta["misclick"] = True
            return {"ok": False, "error": "coordinates_out_of_bounds", "misclick": True}, meta
        px, py = _norm_to_px(x, y)
        res = page.evaluate(
            """([px, py, want]) => {
              const el = document.elementFromPoint(px, py);
              const sel = el ? el.closest('select') : null;
              if (!sel) return { ok: false, error: 'no_select_at_point' };
              const wantLow = String(want).trim().toLowerCase();
              let matched = null;
              for (const opt of Array.from(sel.options)) {
                if (opt.text.trim().toLowerCase() === wantLow || opt.value.trim().toLowerCase() === wantLow) {
                  matched = opt; break;
                }
              }
              if (!matched) {
                for (const opt of Array.from(sel.options)) {
                  if (opt.text.trim().toLowerCase().includes(wantLow)) {
                    matched = opt; break;
                  }
                }
              }
              if (!matched) {
                return { ok: false, error: 'option_not_found', available: Array.from(sel.options).map(o => o.text) };
              }
              sel.value = matched.value;
              sel.dispatchEvent(new Event('change', { bubbles: true }));
              return { ok: true, selected_label: matched.text, selected_value: matched.value };
            }""",
            [px, py, label],
        )
        ok = bool(res.get("ok"))
        meta["hit_interactive"] = ok
        meta["misclick"] = not ok
        page.wait_for_timeout(180)
        return res, meta

    if name == "done":
        summary = str(args.get("summary", ""))
        meta["action_summary"] = "done()"
        return {"ok": True, "summary": summary}, meta

    return {"ok": False, "error": f"unknown_tool:{name}"}, meta


def run_browser_workflow(
    *,
    client: OpenAICompatClient,
    start_url: str,
    system_prompt: str,
    objective_prompt: str,
    downloads_dir: Path,
    frames_dir: Path | None,
    frames_rel_prefix: str | None,
    transcript_path: Path | None,
    transcript_context: dict[str, Any],
    max_steps: int = 45,
    wall_timeout_s: float = 0.0,
    max_misclicks: int = 10,
    loop_repeat_threshold: int = 4,
    temperature: float | None = None,
    seed: int | None = None,
    extra_body: dict[str, Any] | None = None,
) -> BrowserLoopResult:
    if not PLAYWRIGHT_AVAILABLE or sync_playwright is None:
        raise RuntimeError("playwright_not_installed")

    downloads_dir.mkdir(parents=True, exist_ok=True)
    if frames_dir is not None:
        frames_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    downloads: list[DownloadedArtifact] = []
    frame_paths: list[str] = []
    ttfts: list[float] = []
    decode_rates: list[float] = []
    prompt_tokens = 0
    completion_tokens = 0
    reasoning_tokens = 0
    visible_tokens = 0
    malformed_tool_args = 0
    markup_leaks: list[str] = []
    undeclared_tools: list[str] = []

    steps = 0
    misclicks = 0
    stop_reason = "completed"
    final_summary = ""
    last_sig: tuple[str, str] | None = None
    repeat_streak = 0

    def _save_frame(png_bytes: bytes, idx: int) -> str | None:
        if frames_dir is None or frames_rel_prefix is None:
            return None
        fname = f"step_{idx:03d}.png"
        (frames_dir / fname).write_bytes(png_bytes)
        rel = f"{frames_rel_prefix}/{fname}"
        frame_paths.append(rel)
        return rel

    with sync_playwright() as pw:
        browser = pw.chromium.launch(headless=True)
        context = browser.new_context(
            viewport={"width": VIEWPORT_W, "height": VIEWPORT_H},
            accept_downloads=True,
        )
        page = context.new_page()

        def _on_download(dl: Any) -> None:
            suggested = dl.suggested_filename or f"download_{len(downloads) + 1}.bin"
            dest = downloads_dir / f"{len(downloads) + 1:02d}_{suggested}"
            dl.save_as(str(dest))
            downloads.append(
                DownloadedArtifact(
                    filename=suggested,
                    path=dest,
                    content=dest.read_bytes(),
                )
            )

        page.on("download", _on_download)
        page.goto(start_url, wait_until="networkidle")
        page.wait_for_timeout(150)

        init_png = page.screenshot(type="png")
        init_hash = hashlib.sha256(init_png).hexdigest()[:16]
        init_rel = _save_frame(init_png, 0)
        init_state = page.evaluate(_STATE_JS)

        append_transcript_record(
            transcript_path,
            {
                "event": "start",
                **transcript_context,
                "system_prompt": system_prompt,
                "objective_prompt": objective_prompt,
                "viewport": [VIEWPORT_W, VIEWPORT_H],
                "max_steps": max_steps,
                "wall_timeout_s": wall_timeout_s,
                "max_misclicks": max_misclicks,
                "image_paths": [init_rel] if init_rel else [],
                "page_state": init_state,
            },
        )

        messages: list[dict[str, Any]] = [
            {"role": "system", "content": system_prompt},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": objective_prompt},
                    {"type": "image_url", "image_url": {"url": _png_data_url(init_png)}},
                ],
            },
        ]
        prev_hash = init_hash
        consecutive_no_tool_turns = 0
        max_no_tool_retries = 3

        try:
            while True:
                elapsed = time.perf_counter() - t0
                if wall_timeout_s > 0 and elapsed >= wall_timeout_s:
                    stop_reason = "wall_timeout"
                    break
                if steps >= max_steps:
                    stop_reason = "step_budget_exceeded"
                    break
                if misclicks > max_misclicks:
                    stop_reason = "misclick_budget_exceeded"
                    break

                steps += 1
                step_t0 = time.perf_counter()
                _prune_old_screenshots(messages, keep_last=2)
                try:
                    resp = client.chat(
                        messages,
                        tools=WEB_TOOLS,
                        temperature=temperature,
                        seed=seed,
                        extra_body=extra_body,
                    )
                except InfraError as exc:
                    err_msg = f"{exc.error_type}: {exc}"
                    append_transcript_record(
                        transcript_path,
                        {
                            "event": "step",
                            **transcript_context,
                            "step": steps,
                            "elapsed_s": round(time.perf_counter() - t0, 3),
                            "step_s": round(time.perf_counter() - step_t0, 3),
                            "stop_reason": "infra_error",
                            "error": err_msg,
                        },
                    )
                    return BrowserLoopResult(
                        stop_reason="infra_error",
                        final_summary="",
                        steps=steps,
                        wall_s=time.perf_counter() - t0,
                        misclicks=misclicks,
                        downloads=downloads,
                        frame_paths=frame_paths,
                        telemetry=_agg_web_telemetry(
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
                    final_summary = resp.content
                    fr = (tel.finish_reason or "").strip().lower()
                    if fr == "length":
                        stop_reason = "truncated_length"
                    elif not resp.content.strip():
                        stop_reason = "empty_response_no_tools"
                    else:
                        stop_reason = "completed"
                    cur_state = page.evaluate(_STATE_JS)
                    will_retry_no_tool = (
                        stop_reason in {"empty_response_no_tools", "completed"}
                        and consecutive_no_tool_turns < max_no_tool_retries
                        and steps < max_steps
                    )
                    append_transcript_record(
                        transcript_path,
                        {
                            "event": "step",
                            **transcript_context,
                            "step": steps,
                            "elapsed_s": round(time.perf_counter() - t0, 3),
                            "step_s": round(time.perf_counter() - step_t0, 3),
                            "ttft_s": tel.ttft_s,
                            "decode_tok_s": tel.decode_tok_s,
                            "prompt_tokens": tel.prompt_tokens,
                            "completion_tokens": tel.completion_tokens,
                            "reasoning_tokens": tel.reasoning_tokens,
                            "visible_tokens": tel.visible_tokens,
                            "reasoning": resp.reasoning,
                            "assistant_text": resp.content,
                            "tool_calls": [],
                            "misclicks_total": misclicks,
                            "page_state": cur_state,
                            "image_paths": [frame_paths[-1]] if frame_paths else [],
                            "stop_reason": "no_tool_retry" if will_retry_no_tool else stop_reason,
                        },
                    )
                    if will_retry_no_tool:
                        consecutive_no_tool_turns += 1
                        messages.append(
                            {
                                "role": "user",
                                "content": (
                                    "No browser tool call was executed on your previous turn (if you "
                                    "attempted a tool call, its JSON arguments may have failed parsing). "
                                    "Call a browser tool with valid JSON arguments to continue, or call "
                                    "done() if the task is finished."
                                ),
                            }
                        )
                        continue
                    break

                consecutive_no_tool_turns = 0

                done_called = False
                step_tool_records: list[dict[str, Any]] = []
                last_meta: dict[str, Any] = {}
                for tc in resp.tool_calls:
                    if tc.malformed or tc.arguments is None:
                        out = {"ok": False, "error": "malformed_tool_arguments_json"}
                        t_meta = {"action_summary": f"{tc.name}(malformed)", "misclick": False}
                    else:
                        out, t_meta = _execute_browser_tool(page, tc.name, tc.arguments)
                        if tc.name == "done":
                            done_called = True
                            final_summary = str(tc.arguments.get("summary", ""))
                    if t_meta.get("misclick"):
                        misclicks += 1
                    last_meta = t_meta
                    step_tool_records.append(
                        {
                            "id": tc.id,
                            "name": tc.name,
                            "arguments": tc.arguments if not tc.malformed else tc.arguments_raw,
                            "malformed": tc.malformed,
                            "output": out,
                        }
                    )
                    messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": tc.id,
                            "name": tc.name,
                            "content": json.dumps(out),
                        }
                    )

                post_png = page.screenshot(type="png")
                post_hash = hashlib.sha256(post_png).hexdigest()[:16]
                dom_changed = post_hash != prev_hash
                prev_hash = post_hash
                post_rel = _save_frame(post_png, steps)
                post_state = page.evaluate(_STATE_JS)

                action_sig = (
                    json.dumps([(r["name"], r["arguments"]) for r in step_tool_records], sort_keys=True),
                    post_hash,
                )
                if not dom_changed and action_sig == last_sig:
                    repeat_streak += 1
                else:
                    last_sig = action_sig
                    repeat_streak = 1

                step_stop: str | None = None
                if done_called:
                    step_stop = "completed"
                elif misclicks > max_misclicks:
                    step_stop = "misclick_budget_exceeded"
                elif repeat_streak >= loop_repeat_threshold:
                    step_stop = "loop_detected"

                append_transcript_record(
                    transcript_path,
                    {
                        "event": "step",
                        **transcript_context,
                        "step": steps,
                        "elapsed_s": round(time.perf_counter() - t0, 3),
                        "step_s": round(time.perf_counter() - step_t0, 3),
                        "ttft_s": tel.ttft_s,
                        "decode_tok_s": tel.decode_tok_s,
                        "prompt_tokens": tel.prompt_tokens,
                        "completion_tokens": tel.completion_tokens,
                        "reasoning_tokens": tel.reasoning_tokens,
                        "visible_tokens": tel.visible_tokens,
                        "reasoning": resp.reasoning,
                        "assistant_text": resp.content,
                        "tool_calls": step_tool_records,
                        "action_summary": last_meta.get("action_summary"),
                        "click_x": last_meta.get("click_x"),
                        "click_y": last_meta.get("click_y"),
                        "hit_interactive": last_meta.get("hit_interactive"),
                        "misclick": bool(last_meta.get("misclick")),
                        "misclicks_total": misclicks,
                        "clicked_element": last_meta.get("clicked_element"),
                        "dom_changed": dom_changed,
                        "page_state": post_state,
                        "image_paths": [post_rel] if post_rel else [],
                        "stop_reason": step_stop,
                    },
                )

                if step_stop is not None:
                    stop_reason = step_stop
                    break

                elapsed_s = time.perf_counter() - t0
                elapsed_str = (
                    f"{elapsed_s:.1f}s/{wall_timeout_s:.0f}s"
                    if wall_timeout_s > 0
                    else f"{elapsed_s:.1f}s"
                )
                status_line = (
                    f"Step {steps}/{max_steps} | Elapsed: {elapsed_str} "
                    f"| Misclicks: {misclicks}/{max_misclicks} | Downloads: {len(downloads)}"
                )
                if post_state.get("active_modal"):
                    status_line += f" | Active modal: {post_state['active_modal']}"
                messages.append(
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": status_line},
                            {"type": "image_url", "image_url": {"url": _png_data_url(post_png)}},
                        ],
                    }
                )
        finally:
            context.close()
            browser.close()

    wall_s = time.perf_counter() - t0
    return BrowserLoopResult(
        stop_reason=stop_reason,
        final_summary=final_summary,
        steps=steps,
        wall_s=wall_s,
        misclicks=misclicks,
        downloads=downloads,
        frame_paths=frame_paths,
        telemetry=_agg_web_telemetry(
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
    )


def _agg_web_telemetry(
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
