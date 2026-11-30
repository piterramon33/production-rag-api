# syntax=docker/dockerfile:1

# --- build: install the package and its dependencies into a clean prefix ---------------
FROM python:3.13-slim AS build
WORKDIR /src
COPY pyproject.toml README.md LICENSE ./
COPY src ./src
RUN pip install --no-cache-dir --prefix=/install ".[llm,obs]"

# --- runtime ---------------------------------------------------------------------------
FROM python:3.13-slim
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    MEDRAG_ENV=production \
    MEDRAG_INDEX=/app/.medrag/index.json \
    MEDRAG_EVAL_REPORT=/app/eval_report.json \
    PORT=8080
RUN useradd --create-home --uid 10001 medrag
WORKDIR /app
COPY --from=build /install /usr/local
COPY data ./data
COPY evals ./evals

# Build the index into the image, then run the evaluation set against it. A build whose
# answers regress against evals/baseline.json fails here and never becomes an image;
# the report it writes is what the dashboard shows as "eval pass rate".
# To ship your own library, replace data/sample_corpus (or mount an index at MEDRAG_INDEX).
RUN medrag ingest data/sample_corpus \
 && medrag eval --corpus data/sample_corpus --baseline evals/baseline.json --output eval_report.json \
 && chown -R medrag:medrag /app

USER medrag
EXPOSE 8080

# Liveness only: /healthz does not touch the index or Redis, so a Redis outage never
# gets a healthy container restarted. Readiness (index loaded) is GET /health.
HEALTHCHECK --interval=30s --timeout=3s --start-period=15s --retries=3 \
  CMD ["python", "-c", "import os, urllib.request; urllib.request.urlopen('http://127.0.0.1:%s/healthz' % os.environ.get('PORT', '8080'), timeout=2)"]

# One worker per container: the index lives in memory and shared state lives in Redis,
# so scale by adding containers. The app writes its own JSON access log.
CMD ["sh", "-c", "exec uvicorn medrag.api:app --host 0.0.0.0 --port ${PORT:-8080} --no-access-log --timeout-graceful-shutdown 20"]
