"""Turn trace summaries into the numbers the dashboard and alerts use.

Everything is computed on demand from the stored trace summaries, so there is one
source of truth and no counters to drift out of sync with it.
"""

from __future__ import annotations

import math
from typing import Any


def percentile(values: list[float], q: float) -> float | None:
    """The q-th percentile (0-100) by linear interpolation between closest ranks."""
    if not values:
        return None
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    position = (len(ordered) - 1) * q / 100.0
    lower = math.floor(position)
    upper = math.ceil(position)
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (position - lower)


def _ratio(part: float, whole: float) -> float | None:
    return part / whole if whole else None


def _round(value: float | None, digits: int = 2) -> float | None:
    return None if value is None else round(value, digits)


def window_stats(rows: list[dict[str, Any]], feedback: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate one time window of trace summaries."""
    requests = len(rows)
    errors = [r for r in rows if r["status"] != "ok"]
    served = [r for r in rows if r["status"] == "ok"]
    cached = [r for r in served if r["cached"]]
    uncached = [r for r in served if not r["cached"]]
    latencies = [r["latency_ms"] for r in rows]
    ttfts = [r["ttft_ms"] for r in rows if r.get("ttft_ms") is not None]
    priced = [r["cost_usd"] for r in rows if r.get("cost_usd") is not None]
    total_cost = sum(priced)
    answered = [r for r in served if r.get("abstained") is False]
    confidences = [r["confidence"] for r in answered if r.get("confidence") is not None]
    fallbacks = [r for r in uncached if r.get("fallback")]
    up = sum(1 for f in feedback if f["rating"] == "up")
    down = sum(1 for f in feedback if f["rating"] == "down")
    generators: dict[str, int] = {}
    for r in served:
        name = r.get("generator") or "unknown"
        generators[name] = generators.get(name, 0) + 1
    return {
        "requests": requests,
        "errors": len(errors),
        "error_rate": _ratio(len(errors), requests),
        "cache_hits": len(cached),
        "cache_hit_rate": _ratio(len(cached), len(served)),
        "latency_ms": {
            "p50": _round(percentile(latencies, 50)),
            "p95": _round(percentile(latencies, 95)),
            "p99": _round(percentile(latencies, 99)),
            "mean": _round(sum(latencies) / requests if requests else None),
        },
        "latency_uncached_ms": {
            "p50": _round(percentile([r["latency_ms"] for r in uncached], 50)),
            "p95": _round(percentile([r["latency_ms"] for r in uncached], 95)),
        },
        "ttft_ms": {"p50": _round(percentile(ttfts, 50)), "p95": _round(percentile(ttfts, 95))},
        "cost": {
            "total_usd": round(total_cost, 6),
            "per_query_usd": _round(_ratio(total_cost, len(served)), 6),
            "per_uncached_query_usd": _round(_ratio(total_cost, len(uncached)), 6),
            # Requests answered by a model missing from the price table: cost unknown.
            "unpriced_requests": sum(1 for r in rows if r.get("cost_usd") is None),
        },
        "tokens": {
            "input": sum(r.get("input_tokens") or 0 for r in rows),
            "output": sum(r.get("output_tokens") or 0 for r in rows),
        },
        "abstention_rate": _ratio(len(served) - len(answered), len(served)),
        "mean_confidence": _round(sum(confidences) / len(confidences) if confidences else None, 3),
        "fallbacks": len(fallbacks),
        "fallback_rate": _ratio(len(fallbacks), len(uncached)),
        "feedback": {"up": up, "down": down, "positive_rate": _ratio(up, up + down)},
        "generators": generators,
    }


def summarize(
    rows: list[dict[str, Any]],
    feedback: list[dict[str, Any]],
    *,
    now: float,
    window_seconds: int,
    buckets: int = 30,
) -> dict[str, Any]:
    """Stats for the current window, the one before it, and a time series of the current."""
    start = now - window_seconds
    current = [r for r in rows if start <= r["ts"] <= now]
    previous = [r for r in rows if start - window_seconds <= r["ts"] < start]
    width = window_seconds / buckets
    series: list[dict[str, Any]] = []
    grouped: list[list[dict[str, Any]]] = [[] for _ in range(buckets)]
    for row in current:
        grouped[min(buckets - 1, int((row["ts"] - start) / width))].append(row)
    for position, bucket in enumerate(grouped):
        series.append(
            {
                "t": round(start + position * width, 3),
                "requests": len(bucket),
                "errors": sum(1 for r in bucket if r["status"] != "ok"),
                "cache_hits": sum(1 for r in bucket if r["cached"] and r["status"] == "ok"),
                "p95_ms": _round(percentile([r["latency_ms"] for r in bucket], 95)),
                "cost_usd": round(sum(r["cost_usd"] or 0.0 for r in bucket), 6),
            }
        )
    return {
        "generated_at": now,
        "window_seconds": window_seconds,
        "bucket_seconds": width,
        "current": window_stats(current, [f for f in feedback if start <= f["ts"] <= now]),
        "previous": window_stats(
            previous, [f for f in feedback if start - window_seconds <= f["ts"] < start]
        ),
        "series": series,
    }


def render_prometheus(
    summary: dict[str, Any], eval_report: dict[str, Any] | None, firing: int,
    rate_limited: int, embedding: dict[str, Any],
) -> str:
    """The summary as Prometheus text exposition (gauges over the summary's window)."""
    stats = summary["current"]
    window = summary["window_seconds"]
    lines: list[str] = []

    def gauge(name: str, value: float | int | None, help_text: str, labels: str = "") -> None:
        if value is None:
            return
        if not any(line.startswith(f"# TYPE {name} ") for line in lines):
            lines.append(f"# HELP {name} {help_text}")
            lines.append(f"# TYPE {name} gauge")
        lines.append(f"{name}{{{labels}}} {value}" if labels else f"{name} {value}")

    scope = f'window="{window}"'
    gauge("medrag_requests", stats["requests"], "Query requests in the window.", scope)
    gauge("medrag_errors", stats["errors"], "Failed query requests in the window.", scope)
    gauge("medrag_error_rate", stats["error_rate"], "Share of requests that failed.", scope)
    gauge("medrag_cache_hit_rate", stats["cache_hit_rate"], "Share of answers served from cache.", scope)
    for name, quantile in (("p50", "0.5"), ("p95", "0.95"), ("p99", "0.99")):
        gauge("medrag_latency_ms", stats["latency_ms"][name], "Request latency in milliseconds.",
              f'{scope},quantile="{quantile}"')
    gauge("medrag_cost_usd", stats["cost"]["total_usd"], "Model spend in the window.", scope)
    gauge("medrag_cost_per_query_usd", stats["cost"]["per_query_usd"], "Mean model spend per answer.", scope)
    gauge("medrag_fallback_rate", stats["fallback_rate"], "Share of uncached answers that were degraded.", scope)
    gauge("medrag_feedback_positive_rate", stats["feedback"]["positive_rate"], "Share of ratings that were positive.", scope)
    gauge("medrag_embedding_cache_hit_rate", embedding.get("hit_rate"), "Share of query embeddings served from cache.")
    gauge("medrag_rate_limited_total", rate_limited, "Requests rejected by the rate limiter since the counter began.")
    gauge("medrag_eval_pass_rate", (eval_report or {}).get("pass_rate"), "Pass rate of the latest evaluation run.")
    gauge("medrag_alerts_firing", firing, "Alerts currently firing.")
    return "\n".join(lines) + "\n"
