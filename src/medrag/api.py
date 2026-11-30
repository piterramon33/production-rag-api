"""HTTP API, web UI and operations dashboard.

Read-only by design: documents are ingested with the CLI, not over HTTP.

* ``POST /query`` answers in one JSON response; ``POST /query/stream`` streams the same
  answer as server-sent events while it is written.
* Both go through the answer cache, the rate limiter and a request deadline, and both
  leave a trace (retrieved passages, prompt, tokens, cost) behind.
* ``/traces``, ``/metrics``, ``/alerts`` and the dashboard data are admin endpoints.

Logs are JSON lines on stdout and never contain question text.
"""

from __future__ import annotations

import asyncio
import functools
import hmac
import json
import logging
import os
import re
import sys
import threading
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import Body, Depends, FastAPI, HTTPException, Query, Request, Response
from fastapi.responses import FileResponse, PlainTextResponse, StreamingResponse
from pydantic import BaseModel
from starlette.datastructures import MutableHeaders

from .alerts import AlertManager
from .evaluation import EvalReport, load_report
from .events import PipelineObserver
from .generation import GenerationError
from .index import DEFAULT_INDEX_PATH
from .metrics import render_prometheus, summarize
from .models import QueryResponse, RetrievedChunk, SourceDocument
from .pipeline import MedicalRAG, open_rag
from .ratelimit import RateDecision, RateLimiter
from .service import FeedbackRequest, QueryRequest, QueryService, client_fingerprint
from .settings import Settings
from .store import Store, build_store
from .tracing import LangfuseExporter, Trace

STATIC_DIR = Path(__file__).parent / "static"
EVAL_KEY = "eval:report"
PAGE_CSP = (
    "default-src 'self'; script-src 'self' 'unsafe-inline'; style-src 'self' 'unsafe-inline'; "
    "img-src 'self' data:; frame-ancestors 'none'; base-uri 'none'; form-action 'self'"
)
_REQUEST_ID = re.compile(r"^[A-Za-z0-9._-]{1,64}$")

log = logging.getLogger("medrag.api")


class JsonFormatter(logging.Formatter):
    """One JSON object per line: what Cloud Run, CloudWatch and friends parse natively."""

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "ts": self.formatTime(record, "%Y-%m-%dT%H:%M:%S%z"),
            "severity": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        payload.update(getattr(record, "medrag", {}))
        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)
        return json.dumps(payload, default=str)


def configure_logging() -> None:
    root = logging.getLogger("medrag")
    if root.handlers:
        return
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(JsonFormatter())
    root.addHandler(handler)
    root.setLevel(os.environ.get("MEDRAG_LOG_LEVEL", "INFO").upper())
    root.propagate = False


class ObservabilityMiddleware:
    """Request id, security headers and one access-log line per request.

    Written as plain ASGI (not ``BaseHTTPMiddleware``) so streamed responses pass
    through untouched, one event at a time.
    """

    def __init__(self, app: Any) -> None:
        self.app = app

    async def __call__(self, scope: dict[str, Any], receive: Any, send: Any) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        supplied = dict(scope["headers"]).get(b"x-request-id", b"").decode("latin-1")
        request_id = supplied if _REQUEST_ID.match(supplied) else uuid.uuid4().hex[:16]
        scope.setdefault("state", {})["request_id"] = request_id
        path = scope["path"]
        started = time.perf_counter()
        status = 500

        async def send_with_headers(message: dict[str, Any]) -> None:
            nonlocal status
            if message["type"] == "http.response.start":
                status = message["status"]
                headers = MutableHeaders(scope=message)
                headers["X-Request-ID"] = request_id
                headers["X-Content-Type-Options"] = "nosniff"
                headers["Referrer-Policy"] = "no-referrer"
                if path in {"/", "/dashboard"}:
                    headers["Content-Security-Policy"] = PAGE_CSP
            await send(message)

        try:
            await self.app(scope, receive, send_with_headers)
        finally:
            if path != "/healthz":
                log.info("request", extra={"medrag": {
                    "request_id": request_id, "method": scope["method"], "path": path,
                    "status": status, "ms": round((time.perf_counter() - started) * 1000.0, 1),
                }})


class Health(BaseModel):
    status: str
    version: str
    documents: int
    chunks: int
    generator: str
    model: str | None = None
    store: str
    store_ok: bool
    cache: bool


def load_rag(index_path: Path | None = None, store: Store | None = None,
             settings: Settings | None = None) -> MedicalRAG:
    path = Path(index_path or os.environ.get("MEDRAG_INDEX") or DEFAULT_INDEX_PATH)
    if not path.exists():
        raise FileNotFoundError(
            f"No index at {path}. Build one first: medrag ingest <folder-of-documents>"
        )
    ttl = settings.embedding_cache_ttl if settings else None
    cached_store = store if (settings is None or settings.cache_enabled) else None
    return open_rag(path, store=cached_store, embedding_cache_ttl=ttl)


def _sse(event: str, data: Any) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


def _passage_preview(items: list[RetrievedChunk]) -> list[dict[str, Any]]:
    return [
        {
            "title": item.document.title,
            "doc_type": item.document.doc_type.value,
            "year": item.document.year,
            "section": item.chunk.section,
            "query_coverage": round(item.query_coverage, 3),
        }
        for item in items
    ]


def create_app(
    rag: MedicalRAG | None = None,
    settings: Settings | None = None,
    store: Store | None = None,
    exporter: LangfuseExporter | None = None,
) -> FastAPI:
    from . import __version__

    configure_logging()
    settings = settings or Settings.from_env()
    store = store if store is not None else build_store(settings.redis_url)
    limiter = RateLimiter(store, settings.rate_limit_per_minute)
    alert_manager = AlertManager(settings, store)
    state: dict[str, QueryService] = {}
    state_lock = threading.Lock()

    def get_service() -> QueryService:
        with state_lock:
            if "service" not in state:
                try:
                    current = rag or load_rag(store=store, settings=settings)
                except FileNotFoundError as exc:
                    raise HTTPException(status_code=503, detail=str(exc)) from exc
                state["service"] = QueryService(
                    current, settings, store,
                    exporter=exporter if exporter is not None else LangfuseExporter.from_env(),
                )
            return state["service"]

    def latest_eval() -> dict[str, Any] | None:
        raw = store.get(EVAL_KEY)
        if raw is not None:
            try:
                return json.loads(raw)
            except ValueError:
                pass
        return load_report(settings.eval_report_path)

    def build_summary(window_minutes: int) -> dict[str, Any]:
        service = get_service()
        now = time.time()
        window = window_minutes * 60
        since = now - 2 * window  # the previous window is needed for regression rules
        return summarize(
            service.traces.summaries(since=since), service.traces.feedback(since=since),
            now=now, window_seconds=window,
        )

    def check_alerts() -> list[dict[str, Any]]:
        summary = build_summary(settings.alert_window_minutes)
        return alert_manager.check(summary, latest_eval(), time.time())

    async def in_thread(func: Any, *args: Any, **kwargs: Any) -> Any:
        # Not starlette's run_in_threadpool: that one waits for the thread to finish
        # before honouring a timeout, which would defeat the request deadline.
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(None, functools.partial(func, *args, **kwargs))

    async def alert_loop() -> None:
        while True:
            await asyncio.sleep(settings.alert_interval)
            try:
                await in_thread(check_alerts)
            except HTTPException:
                pass  # no index yet: nothing to evaluate
            except Exception:
                log.exception("alert check failed")

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        task = asyncio.create_task(alert_loop()) if settings.alert_interval > 0 else None
        try:
            yield
        finally:
            if task is not None:
                task.cancel()
            service = state.get("service")
            if service is not None and service.exporter is not None:
                service.exporter.flush()

    app = FastAPI(
        title="Medical RAG Assistant",
        version=__version__,
        description="Evidence-based answers from your clinical library, with citations and "
        "confidence scoring. Decision support for professionals; not a medical device.",
        lifespan=lifespan,
    )
    app.add_middleware(ObservabilityMiddleware)

    # --- who is calling, and are they allowed -------------------------------------

    def supplied_key(request: Request) -> str:
        key = request.headers.get("x-api-key", "")
        if not key:
            scheme, _, token = request.headers.get("authorization", "").partition(" ")
            key = token.strip() if scheme.lower() == "bearer" else ""
        return key

    def client_identity(request: Request) -> str:
        key = supplied_key(request)
        if key and settings.api_keys:
            return "key:" + key
        address = request.client.host if request.client else "unknown"
        if settings.proxy_hops > 0:
            hops = [h.strip() for h in request.headers.get("x-forwarded-for", "").split(",") if h.strip()]
            if len(hops) >= settings.proxy_hops:
                address = hops[-settings.proxy_hops]
        return "ip:" + address

    def require_api_key(request: Request) -> None:
        if not settings.api_keys:
            return
        key = supplied_key(request).encode("utf-8")
        if not any(hmac.compare_digest(key, valid.encode("utf-8")) for valid in settings.api_keys):
            raise HTTPException(
                status_code=401, detail="A valid API key is required (X-API-Key header).",
                headers={"WWW-Authenticate": "Bearer"},
            )

    def require_admin(request: Request) -> None:
        if not settings.admin_token:
            if settings.production:
                raise HTTPException(
                    status_code=503,
                    detail="Admin endpoints are disabled until MEDRAG_ADMIN_TOKEN is set.",
                )
            return  # development: open, so the dashboard works out of the box
        scheme, _, token = request.headers.get("authorization", "").partition(" ")
        supplied = token.strip().encode("utf-8") if scheme.lower() == "bearer" else b""
        if not hmac.compare_digest(supplied, settings.admin_token.encode("utf-8")):
            raise HTTPException(
                status_code=401, detail="Admin token required (Authorization: Bearer ...).",
                headers={"WWW-Authenticate": "Bearer"},
            )

    def guard(request: Request, _: None = Depends(require_api_key)) -> RateDecision:
        """Authenticate, then spend one unit of the caller's rate limit."""
        decision = limiter.check(client_fingerprint(client_identity(request)))
        if not decision.allowed:
            raise HTTPException(
                status_code=429,
                detail=f"Rate limit of {decision.limit} requests per minute exceeded. "
                f"Retry in {decision.retry_after}s.",
                headers=decision.headers(),
            )
        return decision

    # --- health -------------------------------------------------------------------

    @app.get("/healthz", include_in_schema=False)
    def liveness() -> dict[str, str]:
        """Liveness: the process is up. Does not touch the index or Redis."""
        return {"status": "ok"}

    @app.get("/health", response_model=Health)
    def health() -> Health:
        """Readiness: the index is loaded. Redis being down degrades, it does not fail."""
        service = get_service()
        current = service.rag
        return Health(
            status="ok",
            version=__version__,
            documents=len(current.index.documents),
            chunks=len(current.index.chunks),
            generator=current.generator.name,
            model=getattr(current.generator, "model", None),
            store=store.backend,
            store_ok=store.ping(),
            cache=service.cache.enabled,
        )

    @app.get("/documents", response_model=list[SourceDocument], dependencies=[Depends(require_api_key)])
    def documents() -> list[SourceDocument]:
        return sorted(get_service().rag.index.documents.values(), key=lambda d: d.title.lower())

    # --- answering ----------------------------------------------------------------

    @app.post("/query", response_model=QueryResponse)
    async def query(
        body: QueryRequest, request: Request, response: Response,
        decision: RateDecision = Depends(guard),
    ) -> QueryResponse:
        service = await in_thread(get_service)
        client = client_fingerprint(client_identity(request))
        abandoned = threading.Event()
        started, ts = time.perf_counter(), time.time()
        try:
            result: QueryResponse = await asyncio.wait_for(
                in_thread(service.answer, body, route="query", client=client, abandoned=abandoned),
                timeout=settings.request_timeout,
            )
        except asyncio.TimeoutError:
            abandoned.set()
            service.record_failure(
                uuid.uuid4().hex, body, route="query", client=client, ts=ts,
                latency_ms=(time.perf_counter() - started) * 1000.0,
                error=f"Timeout: no answer within {settings.request_timeout:.0f}s",
            )
            raise HTTPException(
                status_code=504, detail="The answer took too long. Try again.",
                headers=decision.headers(),
            ) from None
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        except GenerationError as exc:
            raise HTTPException(status_code=502, detail=str(exc)) from exc
        response.headers.update(decision.headers())
        response.headers["X-Trace-Id"] = result.meta.trace_id
        response.headers["X-Cache"] = "HIT" if result.meta.cached else "MISS"
        return result

    @app.post("/query/stream")
    async def query_stream(
        body: QueryRequest, request: Request, decision: RateDecision = Depends(guard)
    ) -> StreamingResponse:
        """The same answer as ``/query``, as server-sent events.

        Events: ``sources`` (retrieval finished), ``delta`` (draft text), ``reset``
        (discard the draft: another model is taking over), ``answer`` (the final,
        citation-checked answer, identical to the ``/query`` body), ``error``, ``done``.
        Draft text is provisional. Only ``answer`` has passed citation validation.
        """
        service = await in_thread(get_service)
        client = client_fingerprint(client_identity(request))
        loop = asyncio.get_running_loop()
        queue: asyncio.Queue[tuple[str, Any] | None] = asyncio.Queue()
        closed = threading.Event()     # the client went away: stop sending
        abandoned = threading.Event()  # the deadline passed: the worker's trace is void

        def emit(event: str, data: Any) -> None:
            if not closed.is_set():
                loop.call_soon_threadsafe(queue.put_nowait, (event, data))

        class Live(PipelineObserver):
            def retrieved(self, items: list[RetrievedChunk], elapsed_ms: float) -> None:
                emit("sources", {"retrieval_ms": round(elapsed_ms, 1),
                                 "passages": _passage_preview(items)})

            def text(self, delta: str) -> None:
                emit("delta", {"text": delta})

            def reset(self, reason: str) -> None:
                emit("reset", {"reason": reason})

        def work() -> None:
            try:
                result = service.answer(
                    body, route="stream", client=client, observer=Live(), abandoned=abandoned
                )
                emit("answer", result.model_dump(mode="json"))
            except ValueError as exc:
                emit("error", {"status": 422, "detail": str(exc)})
            except GenerationError as exc:
                emit("error", {"status": 502, "detail": str(exc)})
            except Exception:
                log.exception("stream worker failed")
                emit("error", {"status": 500, "detail": "Internal error."})
            finally:
                loop.call_soon_threadsafe(queue.put_nowait, None)

        async def events():
            started, ts = time.perf_counter(), time.time()
            deadline = loop.time() + settings.request_timeout
            loop.run_in_executor(None, work)
            try:
                while True:
                    remaining = deadline - loop.time()
                    if remaining <= 0:
                        abandoned.set()
                        service.record_failure(
                            uuid.uuid4().hex, body, route="stream", client=client, ts=ts,
                            latency_ms=(time.perf_counter() - started) * 1000.0,
                            error=f"Timeout: no answer within {settings.request_timeout:.0f}s",
                        )
                        yield _sse("error", {"status": 504,
                                             "detail": "The answer took too long. Try again."})
                        break
                    try:
                        item = await asyncio.wait_for(queue.get(), timeout=min(remaining, 15.0))
                    except asyncio.TimeoutError:
                        yield ": keep-alive\n\n"  # stops idle proxies closing the stream
                        continue
                    if item is None:
                        break
                    yield _sse(*item)
                yield _sse("done", {})
            finally:
                closed.set()

        headers = {"Cache-Control": "no-cache", "X-Accel-Buffering": "no", **decision.headers()}
        return StreamingResponse(events(), media_type="text/event-stream", headers=headers)

    @app.post("/feedback")
    def feedback(body: FeedbackRequest, _: RateDecision = Depends(guard)) -> dict[str, str]:
        """Thumbs-up or thumbs-down on an answer, by its trace id."""
        if not get_service().feedback(body):
            raise HTTPException(status_code=404, detail="Unknown or expired trace id.")
        return {"status": "recorded"}

    # --- operations (admin) ---------------------------------------------------------

    @app.get("/traces", dependencies=[Depends(require_admin)])
    def traces(limit: int = Query(default=50, ge=1, le=500)) -> list[dict[str, Any]]:
        return get_service().traces.summaries(limit=limit)

    @app.get("/traces/{trace_id}", response_model=Trace, dependencies=[Depends(require_admin)])
    def trace(trace_id: str) -> Trace:
        found = get_service().traces.get(trace_id) if re.fullmatch(r"[0-9a-f]{8,64}", trace_id) else None
        if found is None:
            raise HTTPException(status_code=404, detail="Unknown or expired trace id.")
        return found

    @app.get("/metrics/summary", dependencies=[Depends(require_admin)])
    def metrics_summary(window_minutes: int = Query(default=60, ge=1, le=10080)) -> dict[str, Any]:
        """Everything the dashboard shows, for one time window."""
        service = get_service()
        summary = build_summary(window_minutes)
        generator = service.rag.generator
        breaker = getattr(generator, "breaker", None)
        return {
            **summary,
            "eval": latest_eval(),
            "alerts": check_alerts(),
            "embedding_cache": service.embedding_cache(),
            "rate_limited_total": limiter.rejected_total(),
            "service": {
                "version": __version__,
                "generator": generator.name,
                "model": getattr(generator, "model", None),
                "fallback_models": list(getattr(generator, "fallback_models", ())),
                "circuit": breaker.state() if breaker is not None else {},
                "store": store.backend,
                "cache_enabled": service.cache.enabled,
                "cache_ttl_seconds": service.cache.ttl,
                "rate_limit_per_minute": settings.rate_limit_per_minute,
                "trace_content": settings.trace_content,
            },
        }

    @app.get("/metrics", response_class=PlainTextResponse, dependencies=[Depends(require_admin)])
    def metrics() -> str:
        """Prometheus text exposition over the alert window."""
        service = get_service()
        summary = build_summary(settings.alert_window_minutes)
        firing = len(alert_manager.check(summary, latest_eval(), time.time()))
        return render_prometheus(
            summary, latest_eval(), firing, limiter.rejected_total(), service.embedding_cache()
        )

    @app.get("/alerts", dependencies=[Depends(require_admin)])
    def alerts() -> list[dict[str, Any]]:
        return check_alerts()

    @app.post("/admin/eval-report", dependencies=[Depends(require_admin)])
    def publish_eval_report(report: EvalReport = Body(...)) -> dict[str, Any]:
        """CI posts the latest evaluation report here so the dashboard can show quality."""
        store.set(EVAL_KEY, report.model_dump_json().encode("utf-8"))
        return {"status": "stored", "pass_rate": report.pass_rate}

    # --- pages ----------------------------------------------------------------------

    @app.get("/", include_in_schema=False)
    def ui() -> FileResponse:
        return FileResponse(STATIC_DIR / "index.html")

    @app.get("/dashboard", include_in_schema=False)
    def dashboard() -> FileResponse:
        # The page itself holds no data; everything it shows comes from admin endpoints.
        return FileResponse(STATIC_DIR / "dashboard.html")

    return app


app = create_app()
