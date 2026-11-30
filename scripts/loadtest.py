"""Load-test a running medrag service and report the capstone metrics.

    python scripts/loadtest.py --url http://127.0.0.1:8080 --requests 300 --concurrency 8

Questions are drawn from evals/eval_set.jsonl. ``--unique`` sets how many distinct
questions the run cycles through, which decides how often a repeat (a cache hit) can
occur. Standard library only, so it runs anywhere Python does.

It reports what clients saw (latency percentiles, error rate, cache hit rate, cost per
query) and then the server's own view from /metrics/summary. Run the server with
MEDRAG_RATE_LIMIT=0 unless the limiter itself is what you are testing.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

DEFAULT_CASES = Path(__file__).resolve().parent.parent / "evals" / "eval_set.jsonl"


def percentile(values: list[float], q: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    position = (len(ordered) - 1) * q / 100.0
    lower, upper = math.floor(position), math.ceil(position)
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (position - lower)


def load_questions(path: Path) -> list[dict]:
    payloads = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        case = json.loads(line)
        payloads.append({k: case[k] for k in ("question", "doc_types", "min_year") if case.get(k)})
    return payloads


def call(url: str, payload: dict, api_key: str | None, timeout: float) -> dict:
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["X-API-Key"] = api_key
    request = urllib.request.Request(
        url + "/query", data=json.dumps(payload).encode("utf-8"), headers=headers, method="POST"
    )
    started = time.perf_counter()
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:  # noqa: S310
            body = json.loads(response.read())
            return {
                "status": response.status,
                "ms": (time.perf_counter() - started) * 1000.0,
                "cached": response.headers.get("X-Cache") == "HIT",
                "cost": body["meta"]["cost_usd"],
                "fallback": body["meta"]["fallback"],
            }
    except urllib.error.HTTPError as exc:
        return {"status": exc.code, "ms": (time.perf_counter() - started) * 1000.0}
    except Exception as exc:  # connection refused, timeout
        return {"status": 0, "ms": (time.perf_counter() - started) * 1000.0, "error": type(exc).__name__}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--url", default="http://127.0.0.1:8080")
    parser.add_argument("--requests", type=int, default=300)
    parser.add_argument("--concurrency", type=int, default=8)
    parser.add_argument("--unique", type=int, default=20, help="distinct questions to cycle through")
    parser.add_argument("--cases", type=Path, default=DEFAULT_CASES)
    parser.add_argument("--api-key")
    parser.add_argument("--admin-token", help="to read the server's /metrics/summary afterwards")
    parser.add_argument("--timeout", type=float, default=150.0)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--output", type=Path, help="write the results as JSON")
    args = parser.parse_args()

    url = args.url.rstrip("/")
    if not url.lower().startswith(("http://", "https://")):
        sys.exit("--url must be an http(s) URL")
    pool = load_questions(args.cases)[: max(1, args.unique)]
    rng = random.Random(args.seed)
    plan = [rng.choice(pool) for _ in range(args.requests)]

    results: list[dict] = []
    lock = threading.Lock()
    cursor = iter(plan)

    def worker() -> None:
        while True:
            with lock:
                payload = next(cursor, None)
            if payload is None:
                return
            outcome = call(url, payload, args.api_key, args.timeout)
            with lock:
                results.append(outcome)

    started = time.perf_counter()
    threads = [threading.Thread(target=worker, daemon=True) for _ in range(args.concurrency)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    elapsed = time.perf_counter() - started

    ok = [r for r in results if r["status"] == 200]
    limited = [r for r in results if r["status"] == 429]
    failed = [r for r in results if r["status"] not in (200, 429)]
    latencies = [r["ms"] for r in ok]
    hits = [r for r in ok if r["cached"]]
    misses = [r for r in ok if not r["cached"]]
    costs = [r["cost"] for r in ok if r["cost"] is not None]
    report = {
        "url": url,
        "requests": len(results),
        "concurrency": args.concurrency,
        "distinct_questions": len(pool),
        "seconds": round(elapsed, 2),
        "throughput_rps": round(len(results) / elapsed, 1) if elapsed else None,
        "ok": len(ok),
        "rate_limited": len(limited),
        "errors": len(failed),
        "error_rate": round(len(failed) / len(results), 4) if results else None,
        "cache_hit_rate": round(len(hits) / len(ok), 4) if ok else None,
        "latency_ms": {
            "p50": percentile(latencies, 50), "p95": percentile(latencies, 95),
            "p99": percentile(latencies, 99),
        },
        "latency_miss_ms": {"p50": percentile([r["ms"] for r in misses], 50),
                            "p95": percentile([r["ms"] for r in misses], 95)},
        "latency_hit_ms": {"p50": percentile([r["ms"] for r in hits], 50),
                           "p95": percentile([r["ms"] for r in hits], 95)},
        "cost_per_query_usd": round(sum(costs) / len(ok), 6) if ok else None,
        "cost_total_usd": round(sum(costs), 6),
        "degraded_answers": sum(1 for r in ok if r.get("fallback")),
    }

    def ms(value: float | None) -> str:
        return "n/a" if value is None else f"{value:.1f} ms"

    print(f"{report['requests']} requests, concurrency {args.concurrency}, "
          f"{report['distinct_questions']} distinct questions, {report['seconds']} s "
          f"({report['throughput_rps']} req/s)")
    print(f"  ok {report['ok']} | rate-limited {report['rate_limited']} | errors {report['errors']} "
          f"(error rate {report['error_rate']:.1%})")
    print(f"  latency  p50 {ms(report['latency_ms']['p50'])} | p95 {ms(report['latency_ms']['p95'])} "
          f"| p99 {ms(report['latency_ms']['p99'])}")
    print(f"  cache miss p95 {ms(report['latency_miss_ms']['p95'])} | cache hit p95 "
          f"{ms(report['latency_hit_ms']['p95'])}")
    if report["cache_hit_rate"] is not None:
        print(f"  cache hit rate {report['cache_hit_rate']:.1%} | cost per query "
              f"${report['cost_per_query_usd']:.6f} | degraded answers {report['degraded_answers']}")

    # The server's own numbers exclude network time. Needs the admin token in production.
    headers = {"Authorization": f"Bearer {args.admin_token}"} if args.admin_token else {}
    try:
        request = urllib.request.Request(url + "/metrics/summary?window_minutes=15", headers=headers)
        with urllib.request.urlopen(request, timeout=10) as response:  # noqa: S310
            server = json.loads(response.read())["current"]
        report["server"] = {
            "requests": server["requests"], "p95_ms": server["latency_ms"]["p95"],
            "cache_hit_rate": server["cache_hit_rate"], "error_rate": server["error_rate"],
            "cost_per_query_usd": server["cost"]["per_query_usd"],
        }
        print(f"  server view (last 15 min): p95 {ms(server['latency_ms']['p95'])} over "
              f"{server['requests']} requests")
    except Exception as exc:
        print(f"  (server metrics not read: {type(exc).__name__})")

    if args.output:
        args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(f"Results -> {args.output}")
    if failed:
        sys.exit(1)


if __name__ == "__main__":
    main()
