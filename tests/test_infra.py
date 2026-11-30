"""Store, caches, rate limiter, metrics and alert rules: no HTTP, no model."""

import json

import fakeredis
import pytest

from medrag import MedicalRAG
from medrag.alerts import AlertManager, evaluate_rules
from medrag.cache import AnswerCache, CachedEmbedder, embedding_cache_stats, normalize_question
from medrag.metrics import percentile, render_prometheus, summarize
from medrag.models import Usage
from medrag.ratelimit import RateLimiter
from medrag.settings import Settings
from medrag.store import MemoryStore, RedisStore, ResilientStore
from medrag.tracing import cost_usd


@pytest.fixture(params=["memory", "redis"])
def store(request):
    """The same contract is checked against the in-process store and a fake Redis server."""
    if request.param == "memory":
        return MemoryStore()
    return RedisStore(client=fakeredis.FakeRedis())


def test_store_contract(store):
    assert store.get("missing") is None and store.ping()
    store.set("k", b"value")
    assert store.get("k") == b"value"

    assert [store.incr("n"), store.incr("n"), store.incr("n")] == [1, 2, 3]
    assert int(store.get("n")) == 3  # counters are readable as plain values

    for item in (b"a", b"b", b"c", b"d"):
        store.push("list", item, maxlen=3)
    assert store.range("list") == [b"d", b"c", b"b"]  # newest first, oldest trimmed
    assert store.range("list", 0, 1) == [b"d", b"c"]
    assert store.range("empty") == []


def test_memory_store_expires_entries_and_stays_bounded():
    now = [0.0]
    store = MemoryStore(max_keys=3, clock=lambda: now[0])
    store.set("short", b"x", ttl=10)
    assert store.incr("counter", ttl=10) == 1
    now[0] = 11.0
    assert store.get("short") is None
    assert store.incr("counter", ttl=10) == 1  # the window restarted

    for name in "abcde":
        store.set(name, b"1")
    assert store.get("a") is None and store.get("e") == b"1"  # oldest evicted at the cap


def test_redis_store_prefixes_keys_and_sets_expiry():
    client = fakeredis.FakeRedis()
    store = RedisStore(client=client, prefix="medrag:")
    store.set("answer:1", b"x", ttl=60)
    store.incr("ratelimit:a", ttl=120)
    assert 0 < client.ttl("medrag:answer:1") <= 60
    assert 0 < client.ttl("medrag:ratelimit:a") <= 120
    assert client.get("answer:1") is None  # nothing is written outside the prefix


class Flaky:
    """A store that fails on demand, like Redis during an outage."""

    backend = "redis"

    def __init__(self):
        self.down = False
        self.inner = MemoryStore()

    def __getattr__(self, name):
        def call(*args):
            if self.down:
                raise ConnectionError("connection refused")
            return getattr(self.inner, name)(*args)
        return call


def test_resilient_store_degrades_to_memory_and_recovers():
    now = [0.0]
    primary = Flaky()
    store = ResilientStore(primary, retry_after=5.0, clock=lambda: now[0])
    store.set("k", b"primary")
    assert store.backend == "redis" and store.ping()

    primary.down = True
    assert store.get("k") is None            # served by the empty in-memory fallback
    store.set("k", b"fallback")
    assert store.get("k") == b"fallback" and store.incr("n") == 1
    assert store.degraded and store.errors == 1 and "unavailable" in store.backend
    assert not store.ping() and "ConnectionError" in store.last_error

    primary.down = False
    assert store.get("k") == b"fallback"     # still inside the retry window
    now[0] = 6.0
    assert store.get("k") == b"primary" and not store.degraded


def test_answer_cache_key_ignores_wording_noise_but_not_meaning():
    key = AnswerCache.key
    base = key("ns", "First-line vasopressor in septic shock?", None, None, None)
    assert base == key("ns", "  first-line   VASOPRESSOR in septic shock ", None, None, None)
    assert normalize_question("What is X?!") == "what is x"
    assert base != key("ns", "First-line vasopressor in septic shock?", 3, None, None)
    assert base != key("ns", "First-line vasopressor in septic shock?", None, ["guideline"], None)
    assert base != key("ns", "First-line vasopressor in septic shock?", None, None, 2020)
    assert base != key("other-index", "First-line vasopressor in septic shock?", None, None, None)
    # Filter order does not matter.
    assert key("ns", "q", None, ["protocol", "guideline"], None) == key(
        "ns", "q", None, ["guideline", "protocol"], None
    )


def test_answer_cache_roundtrip_and_bad_entries(rag: MedicalRAG, store):
    cache = AnswerCache(store, ttl=60)
    answer = rag.ask("Which vasopressor is first-line in septic shock?")
    cache.set("answer:x", answer)
    assert cache.get("answer:x") == answer
    assert cache.get("answer:absent") is None

    store.set("answer:corrupt", b"{not json")
    assert cache.get("answer:corrupt") is None  # unreadable entries are misses, not errors

    disabled = AnswerCache(store, ttl=60, enabled=False)
    disabled.set("answer:y", answer)
    assert disabled.get("answer:x") is None and store.get("answer:y") is None


def test_index_change_changes_the_cache_namespace(index, rag: MedicalRAG):
    from medrag import CorpusIndex
    from medrag.models import Chunk

    grown = CorpusIndex()
    grown.documents = dict(index.documents)
    grown.chunks = [*index.chunks, Chunk(chunk_id="new#0000", doc_id=index.chunks[0].doc_id,
                                         text="A newly ingested passage.")]
    assert MedicalRAG(grown).cache_namespace != rag.cache_namespace
    assert MedicalRAG(index).cache_namespace == rag.cache_namespace


class CountingEmbedder:
    name = "counting-embedder"

    def __init__(self):
        self.query_calls: list[str] = []
        self.passage_calls: list[list[str]] = []

    def embed_query(self, text):
        self.query_calls.append(text)
        return [float(len(text)), 0.5, -1.25]

    def embed_passages(self, texts):
        self.passage_calls.append(list(texts))
        return [[float(len(t)), 1.0, 2.0] for t in texts]


def test_cached_embedder_embeds_each_text_once(store):
    inner = CountingEmbedder()
    embedder = CachedEmbedder(inner, store, ttl=60)

    first = embedder.embed_query("septic shock")
    assert embedder.embed_query("septic shock") == first == [12.0, 0.5, -1.25]
    assert inner.query_calls == ["septic shock"]
    assert embedding_cache_stats(store) == {"hits": 1, "misses": 1, "hit_rate": 0.5}

    embedder.embed_passages(["a", "bb"])
    vectors = embedder.embed_passages(["a", "ccc", "bb"])  # only the new passage is embedded
    assert inner.passage_calls == [["a", "bb"], ["ccc"]]
    assert vectors == [[1.0, 1.0, 2.0], [3.0, 1.0, 2.0], [2.0, 1.0, 2.0]]
    assert embedder.name == "counting-embedder"


def test_rate_limiter_blocks_over_the_limit_and_resets_each_window(store):
    now = [1000.0]
    limiter = RateLimiter(store, limit=2, window=60, clock=lambda: now[0])

    assert limiter.check("alice").remaining == 1
    assert limiter.check("alice").allowed
    blocked = limiter.check("alice")
    assert not blocked.allowed and blocked.retry_after == 20  # 1000 -> window ends at 1020
    assert blocked.headers()["Retry-After"] == "20"
    assert limiter.check("bob").allowed  # limits are per client
    assert limiter.rejected_total() == 1

    now[0] = 1021.0
    assert limiter.check("alice").allowed
    assert RateLimiter(store, limit=0).check("anyone").allowed  # 0 disables limiting


def test_percentile_interpolates():
    assert percentile([], 95) is None and percentile([7.0], 95) == 7.0
    values = [float(v) for v in range(1, 101)]
    assert percentile(values, 50) == 50.5
    assert percentile(values, 95) == pytest.approx(95.05)
    assert percentile([10.0, 20.0], 50) == 15.0


def row(ts, latency=100.0, *, status="ok", cached=False, cost=0.0, fallback=None,
        abstained=False, confidence=0.6, ttft=None):
    return {"trace_id": f"t{ts}", "ts": ts, "route": "query", "status": status, "error": None,
            "question": None, "cached": cached, "latency_ms": latency, "ttft_ms": ttft,
            "generator": "claude", "model": "claude-opus-5-5", "fallback": fallback,
            "input_tokens": 1000, "output_tokens": 100, "cost_usd": cost,
            "abstained": abstained, "confidence": confidence, "citations": 1}


def test_summarize_reports_the_capstone_metrics():
    now, window = 10_000.0, 600
    rows = [row(now - 10 * i, 100.0 + i, cost=0.01) for i in range(1, 17)]          # 16 fresh
    rows += [row(now - 5 * i, 5.0, cached=True) for i in range(1, 4)]               # 3 cache hits
    rows += [row(now - 50, 900.0, status="error", cost=None)]                       # 1 failure
    rows += [row(now - 700, 50.0)]                                                  # previous window
    feedback = [{"trace_id": "a", "rating": "up", "ts": now - 5},
                {"trace_id": "b", "rating": "down", "ts": now - 6},
                {"trace_id": "c", "rating": "up", "ts": now - 900}]
    summary = summarize(rows, feedback, now=now, window_seconds=window, buckets=6)
    current = summary["current"]

    assert current["requests"] == 20 and current["errors"] == 1
    assert current["error_rate"] == pytest.approx(0.05)
    assert current["cache_hit_rate"] == pytest.approx(3 / 19)        # of successful answers
    assert current["cost"]["total_usd"] == pytest.approx(0.16)
    assert current["cost"]["per_query_usd"] == pytest.approx(0.16 / 19, abs=1e-6)
    assert current["cost"]["per_uncached_query_usd"] == pytest.approx(0.01)
    assert current["cost"]["unpriced_requests"] == 1
    assert current["latency_ms"]["p95"] > current["latency_ms"]["p50"] > 5.0
    assert current["latency_uncached_ms"]["p50"] == pytest.approx(108.5)
    assert current["feedback"] == {"up": 1, "down": 1, "positive_rate": 0.5}
    assert summary["previous"]["requests"] == 1
    assert sum(b["requests"] for b in summary["series"]) == 20 and len(summary["series"]) == 6

    text = render_prometheus(summary, {"pass_rate": 0.88}, 2, 7, {"hit_rate": 0.5})
    assert 'medrag_latency_ms{window="600",quantile="0.95"}' in text
    assert "medrag_eval_pass_rate 0.88" in text and "medrag_alerts_firing 2" in text
    assert "medrag_rate_limited_total 7" in text


def test_empty_window_has_no_rates():
    current = summarize([], [], now=100.0, window_seconds=60)["current"]
    assert current["requests"] == 0 and current["error_rate"] is None
    assert current["cache_hit_rate"] is None and current["latency_ms"]["p95"] is None


def alert_names(rows, settings, feedback=(), eval_report=None, now=10_000.0, window=900):
    summary = summarize(list(rows), list(feedback), now=now, window_seconds=window)
    return {alert.name for alert in evaluate_rules(summary, eval_report, settings)}


def test_alert_rules_fire_on_latency_errors_quality_and_cost():
    now = 10_000.0
    settings = Settings(alert_min_requests=10, alert_p95_ms=1000.0, alert_cost_per_query=0.05)
    healthy = [row(now - i, 200.0, cost=0.01) for i in range(1, 31)]
    assert alert_names(healthy, settings) == set()

    slow = [row(now - i, 3000.0, cost=0.01) for i in range(1, 31)]
    assert alert_names(slow, settings) == {"latency_p95_high"}

    # Still under the absolute threshold, but three times slower than the window before.
    before = [row(now - 900 - i, 200.0) for i in range(1, 31)]
    worse = [row(now - i, 600.0) for i in range(1, 31)]
    assert alert_names(before + worse, settings) == {"latency_p95_regression"}

    failing = healthy[:27] + [row(now - 40 - i, 200.0, status="error") for i in range(3)]
    assert alert_names(failing, settings) == {"error_rate_high"}

    degraded = [row(now - i, 200.0, fallback="extractive") for i in range(1, 31)]
    assert alert_names(degraded, settings) == {"quality_fallback_high"}

    pricey = [row(now - i, 200.0, cost=0.20) for i in range(1, 31)]
    assert alert_names(pricey, settings) == {"cost_per_query_high"}

    thumbs = [{"trace_id": str(i), "rating": "down" if i < 4 else "up", "ts": now - i}
              for i in range(6)]
    assert alert_names(healthy, settings, feedback=thumbs) == {"quality_feedback_low"}

    report = {"pass_rate": 0.6, "regressions": ["pass rate fell from 88% to 60%"]}
    assert alert_names(healthy, settings, eval_report=report) == {
        "eval_pass_rate_low", "eval_regression"}

    # Too little traffic to judge: no alert, however bad the numbers look.
    assert alert_names(slow[:5], settings) == set()


def test_alert_manager_announces_each_transition_once():
    now = 10_000.0
    settings = Settings(alert_min_requests=10, alert_p95_ms=1000.0)
    sent: list[str] = []
    manager = AlertManager(settings, MemoryStore(), notify=sent.append)
    slow = summarize([row(now - i, 3000.0) for i in range(1, 31)], [], now=now, window_seconds=900)
    fine = summarize([row(now - i, 100.0) for i in range(1, 31)], [], now=now, window_seconds=900)

    first = manager.check(slow, None, now)
    assert [a["name"] for a in first] == ["latency_p95_high"] and first[0]["since"] == now
    again = manager.check(slow, None, now + 60)
    assert again[0]["since"] == now and len(sent) == 1  # still firing: not re-announced
    assert manager.check(fine, None, now + 120) == []
    assert len(sent) == 2 and sent[0].startswith("[medrag] CRITICAL latency_p95_high")
    assert sent[1] == "[medrag] RESOLVED latency_p95_high"


def test_cost_uses_the_price_table_and_admits_what_it_does_not_know():
    usage = Usage(input_tokens=1_000_000, output_tokens=100_000, cache_read_input_tokens=1_000_000)
    assert cost_usd("claude-opus-5-5", usage) == pytest.approx(4.0 + 2.0 + 0.20)
    assert cost_usd("claude-sonnet-5-5", Usage(input_tokens=500_000)) == pytest.approx(1.0)
    assert cost_usd("claude-opus-5-5", Usage()) == 0.0 and cost_usd(None, None) == 0.0
    assert cost_usd("some-new-model", usage) is None  # unknown price is not "free"
    override = {"some-new-model": {"input": 1.0, "output": 2.0}}
    assert cost_usd("some-new-model", Usage(input_tokens=1_000_000), override) == pytest.approx(1.0)


def test_settings_read_the_environment():
    settings = Settings.from_env({
        "MEDRAG_ENV": "production", "REDIS_URL": "redis://cache:6379/0", "MEDRAG_CACHE": "off",
        "MEDRAG_RATE_LIMIT": "5", "MEDRAG_API_KEYS": "k1, k2", "MEDRAG_ADMIN_TOKEN": "t",
        "MEDRAG_ALERT_COST_PER_QUERY": "0.02", "MEDRAG_PRICES": json.dumps({"m": {"input": 1}}),
    })
    assert settings.production and settings.redis_url == "redis://cache:6379/0"
    assert not settings.cache_enabled and settings.rate_limit_per_minute == 5
    assert settings.api_keys == {"k1", "k2"} and settings.alert_cost_per_query == 0.02
    assert settings.prices == {"m": {"input": 1}}
    assert Settings.from_env({}).redis_url is None and Settings.from_env({}).cache_enabled
    with pytest.raises(ValueError, match="MEDRAG_RATE_LIMIT"):
        Settings.from_env({"MEDRAG_RATE_LIMIT": "many"})
