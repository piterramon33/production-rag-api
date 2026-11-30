"""Alert when quality, latency, errors or cost get worse.

Rules are evaluated on a rolling window of traces and on the latest evaluation report.
A rule that starts or stops firing is logged and, when a webhook is configured, posted
to it once per transition (not once per check).
"""

from __future__ import annotations

import json
import logging
import urllib.request
from collections.abc import Callable
from dataclasses import asdict, dataclass
from typing import Any

from .settings import Settings
from .store import Store

log = logging.getLogger("medrag.alerts")
STATE_KEY = "alerts:state"


@dataclass(frozen=True)
class Alert:
    name: str
    severity: str  # warning | critical
    message: str
    value: float | None = None
    threshold: float | None = None


def _ms(value: float) -> str:
    return f"{value / 1000:.1f}s" if value >= 1000 else f"{value:.0f}ms"


def evaluate_rules(
    summary: dict[str, Any], eval_report: dict[str, Any] | None, settings: Settings
) -> list[Alert]:
    """Pure function: the alerts that should be firing for these numbers."""
    current, previous = summary["current"], summary["previous"]
    minutes = summary["window_seconds"] // 60
    alerts: list[Alert] = []
    enough = current["requests"] >= settings.alert_min_requests

    p95 = current["latency_ms"]["p95"]
    if enough and p95 is not None and p95 > settings.alert_p95_ms:
        alerts.append(Alert(
            "latency_p95_high", "critical",
            f"p95 latency is {_ms(p95)} over the last {minutes} min "
            f"(threshold {_ms(settings.alert_p95_ms)}).",
            p95, settings.alert_p95_ms,
        ))
    before = previous["latency_ms"]["p95"]
    if (
        enough and p95 is not None and before
        and previous["requests"] >= settings.alert_min_requests
        and p95 > before * settings.alert_p95_regression
        and p95 - before > 200.0  # ignore noise between two already-fast windows
    ):
        alerts.append(Alert(
            "latency_p95_regression", "warning",
            f"p95 latency rose from {_ms(before)} to {_ms(p95)} against the previous "
            f"{minutes} min ({p95 / before:.1f}x).",
            p95, before * settings.alert_p95_regression,
        ))

    error_rate = current["error_rate"]
    if enough and error_rate is not None and error_rate > settings.alert_error_rate:
        alerts.append(Alert(
            "error_rate_high", "critical",
            f"{error_rate:.1%} of requests failed over the last {minutes} min "
            f"(threshold {settings.alert_error_rate:.0%}).",
            error_rate, settings.alert_error_rate,
        ))

    fallback_rate = current["fallback_rate"]
    if enough and fallback_rate is not None and fallback_rate > settings.alert_fallback_rate:
        alerts.append(Alert(
            "quality_fallback_high", "warning",
            f"{fallback_rate:.0%} of fresh answers were degraded (fallback model or verbatim "
            f"excerpts) over the last {minutes} min (threshold {settings.alert_fallback_rate:.0%}).",
            fallback_rate, settings.alert_fallback_rate,
        ))

    feedback = current["feedback"]
    rated = feedback["up"] + feedback["down"]
    if (
        rated >= settings.alert_min_feedback
        and feedback["positive_rate"] < settings.alert_positive_feedback
    ):
        alerts.append(Alert(
            "quality_feedback_low", "warning",
            f"Only {feedback['positive_rate']:.0%} of {rated} ratings were positive over the "
            f"last {minutes} min (threshold {settings.alert_positive_feedback:.0%}).",
            feedback["positive_rate"], settings.alert_positive_feedback,
        ))

    cost = current["cost"]["per_query_usd"]
    limit = settings.alert_cost_per_query
    if enough and limit is not None and cost is not None and cost > limit:
        alerts.append(Alert(
            "cost_per_query_high", "warning",
            f"Cost per query is ${cost:.4f} over the last {minutes} min (threshold ${limit:.4f}).",
            cost, limit,
        ))

    if eval_report:
        pass_rate = eval_report.get("pass_rate")
        if pass_rate is not None and pass_rate < settings.alert_eval_pass_rate:
            alerts.append(Alert(
                "eval_pass_rate_low", "critical",
                f"The latest evaluation run passed {pass_rate:.0%} of cases "
                f"(threshold {settings.alert_eval_pass_rate:.0%}).",
                pass_rate, settings.alert_eval_pass_rate,
            ))
        regressions = eval_report.get("regressions") or []
        if regressions:
            alerts.append(Alert(
                "eval_regression", "warning",
                "The latest evaluation run regressed against its baseline: "
                + "; ".join(regressions[:3]),
            ))
    return alerts


def post_webhook(url: str, text: str) -> None:
    """POST {"text": ...} (the Slack incoming-webhook shape). Failures are logged, not raised."""
    if not url.lower().startswith(("https://", "http://")):
        log.warning("alert webhook ignored: not an http(s) URL")
        return
    request = urllib.request.Request(
        url, data=json.dumps({"text": text}).encode("utf-8"),
        headers={"Content-Type": "application/json"}, method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=5):  # noqa: S310 - scheme checked above
            pass
    except Exception as exc:
        log.warning("alert webhook failed: %s: %s", type(exc).__name__, exc)


class AlertManager:
    """Remembers which alerts are firing so each change is announced exactly once."""

    def __init__(
        self, settings: Settings, store: Store,
        notify: Callable[[str], None] | None = None,
    ) -> None:
        self._settings = settings
        self._store = store
        if notify is None and settings.alert_webhook:
            webhook = settings.alert_webhook
            notify = lambda text: post_webhook(webhook, text)  # noqa: E731
        self._notify = notify

    def _load(self) -> dict[str, float]:
        raw = self._store.get(STATE_KEY)
        try:
            return json.loads(raw) if raw else {}
        except ValueError:
            return {}

    def check(
        self, summary: dict[str, Any], eval_report: dict[str, Any] | None, now: float
    ) -> list[dict[str, Any]]:
        """Evaluate the rules, announce transitions, and return what is firing."""
        alerts = evaluate_rules(summary, eval_report, self._settings)
        state = self._load()
        firing = {alert.name: alert for alert in alerts}
        for name, alert in firing.items():
            if name not in state:
                state[name] = now
                log.warning("ALERT firing: %s: %s", name, alert.message)
                if self._notify:
                    self._notify(f"[medrag] {alert.severity.upper()} {name}: {alert.message}")
        for name in [n for n in state if n not in firing]:
            del state[name]
            log.warning("ALERT resolved: %s", name)
            if self._notify:
                self._notify(f"[medrag] RESOLVED {name}")
        self._store.set(STATE_KEY, json.dumps(state).encode("utf-8"))
        return [{**asdict(alert), "since": state[alert.name]} for alert in alerts]
