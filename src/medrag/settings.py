"""Service configuration, read once from the environment.

Everything here is about running the API (caching, limits, tracing, alerts). The
pipeline's own knobs (model, effort, embedder) stay in ``pipeline.py``.
"""

from __future__ import annotations

import json
import os
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


def _flag(value: str | None, default: bool) -> bool:
    if value is None or value.strip() == "":
        return default
    return value.strip().lower() not in {"0", "off", "false", "no"}


def _number(env: Mapping[str, str], name: str, default: float) -> float:
    raw = env.get(name)
    if raw is None or raw.strip() == "":
        return default
    try:
        return float(raw)
    except ValueError as exc:
        raise ValueError(f"{name} must be a number, got {raw!r}.") from exc


def _optional(env: Mapping[str, str], name: str) -> float | None:
    raw = env.get(name)
    return None if raw is None or raw.strip() == "" else _number(env, name, 0.0)


@dataclass(frozen=True)
class Settings:
    # "production" refuses to serve admin endpoints without an admin token.
    env: str = "development"

    # Redis. Unset means an in-process store: fine for one instance, not shared across many.
    redis_url: str | None = None

    # Caching.
    cache_enabled: bool = True
    answer_cache_ttl: int = 3600
    embedding_cache_ttl: int = 30 * 86400

    # Protection.
    rate_limit_per_minute: int = 30          # per client; 0 disables
    request_timeout: float = 120.0           # whole-request backstop, seconds
    api_keys: frozenset[str] = frozenset()   # empty means the query API is open
    admin_token: str | None = None           # guards traces, metrics, alerts, dashboard data
    # Reverse proxies in front of the service. With N > 0 the client address is the N-th
    # entry from the right of X-Forwarded-For (the one the outermost trusted proxy
    # appended), which a client cannot forge. 0 ignores the header entirely.
    proxy_hops: int = 0

    # Tracing.
    trace_content: bool = True               # store question, passages, prompt and answer text
    trace_retention: int = 7 * 86400
    trace_max: int = 5000                    # trace summaries kept for the dashboard

    # Quality.
    eval_report_path: Path = Path("eval_report.json")

    # Alerts. Each rule needs ``alert_min_requests`` in the window before it can fire.
    alert_interval: float = 60.0             # seconds between checks; 0 disables the loop
    alert_window_minutes: int = 15
    alert_min_requests: int = 20
    alert_p95_ms: float = 15000.0
    alert_p95_regression: float = 1.5        # p95 vs the previous window
    alert_error_rate: float = 0.05
    alert_fallback_rate: float = 0.20
    alert_min_feedback: int = 5
    alert_positive_feedback: float = 0.60
    alert_eval_pass_rate: float = 0.80
    alert_cost_per_query: float | None = None
    alert_webhook: str | None = None         # Slack-compatible: receives {"text": "..."}

    # Overrides for the built-in price table: {"model": {"input": 4.0, "output": 20.0}}.
    prices: dict[str, Any] = field(default_factory=dict)

    @property
    def production(self) -> bool:
        return self.env.lower() in {"production", "prod"}

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> "Settings":
        env = os.environ if env is None else env
        prices: dict[str, Any] = {}
        if env.get("MEDRAG_PRICES"):
            try:
                prices = json.loads(env["MEDRAG_PRICES"])
            except json.JSONDecodeError as exc:
                raise ValueError("MEDRAG_PRICES must be a JSON object.") from exc
        keys = frozenset(k.strip() for k in env.get("MEDRAG_API_KEYS", "").split(",") if k.strip())
        return cls(
            env=env.get("MEDRAG_ENV", "development"),
            redis_url=env.get("REDIS_URL") or env.get("MEDRAG_REDIS_URL") or None,
            cache_enabled=_flag(env.get("MEDRAG_CACHE"), True),
            answer_cache_ttl=int(_number(env, "MEDRAG_CACHE_TTL", 3600)),
            embedding_cache_ttl=int(_number(env, "MEDRAG_EMBEDDING_CACHE_TTL", 30 * 86400)),
            rate_limit_per_minute=int(_number(env, "MEDRAG_RATE_LIMIT", 30)),
            request_timeout=_number(env, "MEDRAG_REQUEST_TIMEOUT", 120.0),
            api_keys=keys,
            admin_token=env.get("MEDRAG_ADMIN_TOKEN") or None,
            proxy_hops=int(_number(env, "MEDRAG_PROXY_HOPS", 0)),
            trace_content=_flag(env.get("MEDRAG_TRACE_CONTENT"), True),
            trace_retention=int(_number(env, "MEDRAG_TRACE_RETENTION", 7 * 86400)),
            trace_max=int(_number(env, "MEDRAG_TRACE_MAX", 5000)),
            eval_report_path=Path(env.get("MEDRAG_EVAL_REPORT", "eval_report.json")),
            alert_interval=_number(env, "MEDRAG_ALERT_INTERVAL", 60.0),
            alert_window_minutes=int(_number(env, "MEDRAG_ALERT_WINDOW_MINUTES", 15)),
            alert_min_requests=int(_number(env, "MEDRAG_ALERT_MIN_REQUESTS", 20)),
            alert_p95_ms=_number(env, "MEDRAG_ALERT_P95_MS", 15000.0),
            alert_p95_regression=_number(env, "MEDRAG_ALERT_P95_REGRESSION", 1.5),
            alert_error_rate=_number(env, "MEDRAG_ALERT_ERROR_RATE", 0.05),
            alert_fallback_rate=_number(env, "MEDRAG_ALERT_FALLBACK_RATE", 0.20),
            alert_min_feedback=int(_number(env, "MEDRAG_ALERT_MIN_FEEDBACK", 5)),
            alert_positive_feedback=_number(env, "MEDRAG_ALERT_POSITIVE_FEEDBACK", 0.60),
            alert_eval_pass_rate=_number(env, "MEDRAG_ALERT_EVAL_PASS_RATE", 0.80),
            alert_cost_per_query=_optional(env, "MEDRAG_ALERT_COST_PER_QUERY"),
            alert_webhook=env.get("MEDRAG_ALERT_WEBHOOK") or None,
            prices=prices,
        )
