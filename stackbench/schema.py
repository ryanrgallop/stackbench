from __future__ import annotations

import ipaddress
import re
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from typing import Any
from urllib.parse import urlparse

from stackbench import SUITE_VERSION, TRACK_VERSIONS

_TS_DOMAIN_RE = re.compile(r"\b[a-zA-Z0-9-]+\." + "ts" + r"\.net\b", re.IGNORECASE)
_LOCAL_DOMAIN_RE = re.compile(
    r"\b[a-zA-Z0-9-]+\.(?:" + "local|lan|internal|home\\.arpa" + r")\b",
    re.IGNORECASE,
)
_HOME_PATH_RE = re.compile(
    r"(?:/" + "Users" + r"/[A-Za-z0-9._-]+|/" + "home" + r"/[A-Za-z0-9._-]+|[A-Za-z]:\\\\" + "Users" + r"\\\\[A-Za-z0-9._-]+)"
)
_IPV4_RE = re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b")
_SECRET_PREFIX_RE = re.compile(
    r"\b(?:" + "sk" + r"-[A-Za-z0-9_-]{16,}|" + "ghp" + r"_[A-Za-z0-9]{20,}|" + "github_pat" + r"_[A-Za-z0-9_]{20,}|" + "AKIA" + r"[0-9A-Z]{16})\b"
)
_URL_RE = re.compile(r"https?://[^\s'\"<>]+", re.IGNORECASE)

_ALLOWED_DOC_NETS = (
    ipaddress.ip_network("127.0.0.0/8"),
    ipaddress.ip_network("192.0.2.0/24"),
    ipaddress.ip_network("198.51.100.0/24"),
    ipaddress.ip_network("203.0.113.0/24"),
    ipaddress.ip_network("0.0.0.0/32"),
)


def _is_private_or_tailnet_ip(ip_str: str) -> bool:
    try:
        addr = ipaddress.ip_address(ip_str)
    except ValueError:
        return False
    if any(addr in net for net in _ALLOWED_DOC_NETS):
        return False
    if addr.is_private or addr.is_link_local:
        return True
    cgnat = ipaddress.IPv4Network((0x64400000, 10))
    return isinstance(addr, ipaddress.IPv4Address) and addr in cgnat


def find_leak_violations(text: str) -> list[str]:
    violations: list[str] = []
    if _TS_DOMAIN_RE.search(text):
        violations.append("tailnet_domain")
    if _LOCAL_DOMAIN_RE.search(text):
        violations.append("local_hostname")
    if _HOME_PATH_RE.search(text):
        violations.append("local_home_path")
    if _SECRET_PREFIX_RE.search(text):
        violations.append("secret_token")
    for match in _IPV4_RE.finditer(text):
        if _is_private_or_tailnet_ip(match.group(0)):
            violations.append("private_ip")
            break
    return violations


def sanitize_text(text: str) -> str:
    cleaned = _SECRET_PREFIX_RE.sub("[REDACTED_SECRET]", text)
    cleaned = _TS_DOMAIN_RE.sub("[REDACTED_HOST]", cleaned)
    cleaned = _LOCAL_DOMAIN_RE.sub("[REDACTED_HOST]", cleaned)
    cleaned = _HOME_PATH_RE.sub("[REDACTED_PATH]", cleaned)

    def _replace_ip(match: re.Match[str]) -> str:
        ip_str = match.group(0)
        return "[REDACTED_IP]" if _is_private_or_tailnet_ip(ip_str) else ip_str

    cleaned = _IPV4_RE.sub(_replace_ip, cleaned)

    def _replace_url(match: re.Match[str]) -> str:
        raw = match.group(0)
        if "[REDACTED" in raw:
            return "[REDACTED_URL]"
        try:
            parsed = urlparse(raw)
        except ValueError:
            return "[REDACTED_URL]"
        host = (parsed.hostname or "").lower()
        if host in {"localhost", "127.0.0.1"}:
            return raw
        if _is_private_or_tailnet_ip(host) or host.endswith(".local") or host.endswith(".lan"):
            return "[REDACTED_URL]"
        return raw

    return _URL_RE.sub(_replace_url, cleaned)


def sanitize_obj(value: Any) -> Any:
    if isinstance(value, str):
        return sanitize_text(value)
    if isinstance(value, list):
        return [sanitize_obj(v) for v in value]
    if isinstance(value, dict):
        return {str(k): sanitize_obj(v) for k, v in value.items()}
    return value


def redact_base_url(base_url: str) -> str:
    parsed = urlparse(base_url)
    host = (parsed.hostname or "").lower()
    if host in {"localhost", "127.0.0.1", "::1"}:
        return "localhost"
    if not host or _is_private_or_tailnet_ip(host) or find_leak_violations(host):
        return "private-endpoint"
    return f"remote:{host}"


def utc_now_iso() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds").replace("+00:00", "Z")


@dataclass
class RunMetadata:
    run_id: str
    model: str
    suite_version: str = SUITE_VERSION
    track_versions: dict[str, str] = field(default_factory=lambda: dict(TRACK_VERSIONS))
    started_at: str = field(default_factory=utc_now_iso)
    profile: str = "custom"
    hardware_profile: str = "unspecified"
    engine: str = "unspecified"
    engine_version: str = "unspecified"
    weights: str = "unspecified"
    quant: str = "unspecified"
    kv_quant: str = "unspecified"
    spec_decode: str = "none"
    reasoning_effort: str = "default"
    cua_coords: str = "norm1000"
    tp: int = 1
    context_window: int = 0
    weights_gb: float | None = None
    peak_memory_gb: float | None = None
    sampling: dict[str, Any] = field(default_factory=dict)
    endpoint_kind: str = "localhost"

    def to_sanitized_dict(self) -> dict[str, Any]:
        return sanitize_obj(asdict(self))


@dataclass
class StepTelemetry:
    ttft_s: float | None = None
    ttft_visible_s: float | None = None
    total_s: float = 0.0
    reasoning_s: float | None = None
    visible_s: float | None = None
    decode_tok_s: float | None = None
    reasoning_tok_s: float | None = None
    visible_tok_s: float | None = None
    prefill_tok_s: float | None = None
    max_itl_s: float | None = None
    p95_itl_s: float | None = None
    prompt_tokens: int = 0
    completion_tokens: int = 0
    reasoning_tokens: int = 0
    visible_tokens: int = 0
    usage_estimated: bool = False
    finish_reason: str | None = None
    malformed_tool_args: int = 0
    markup_leaks: list[str] = field(default_factory=list)
    undeclared_tools: list[str] = field(default_factory=list)
    error_type: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class CaseResult:
    track: str
    track_version: str
    case_id: str
    repeat: int
    seed: int | None
    status: str
    passed: bool
    score: float
    checks_passed: int = 0
    checks_total: int = 0
    edit_apply_errors: int = 0
    edit_apply_attempts: int = 0
    steps: int = 1
    stop_reason: str = "completed"
    completed_cleanly: bool = True
    transcript_path: str | None = None
    telemetry: dict[str, Any] = field(default_factory=dict)
    details: dict[str, Any] = field(default_factory=dict)
    error: str | None = None
    recorded_at: str = field(default_factory=utc_now_iso)

    def to_sanitized_dict(self) -> dict[str, Any]:
        return sanitize_obj(asdict(self))
