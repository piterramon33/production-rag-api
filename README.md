# Production RAG API

The Medical RAG Assistant, made production-ready: a cached, traced, rate-limited API that
streams its answers, runs its evaluation set on every change, and shows quality, p95
latency and cost per query on a dashboard.

It answers clinical questions from your own library of guidelines, research papers and
protocols. Every statement carries a citation to the passage that supports it, and every
answer carries a confidence score you can inspect.

> [!WARNING]
> **Decision support for qualified healthcare professionals. Not a medical device.**
> This software has not been clinically validated or cleared by any regulator. It can
> retrieve the wrong passage, and a language model can misread a correct one. Verify every
> statement against the cited source before acting on it. The bundled documents are
> **synthetic demo content**, not real guidance.

## What "production-ready" means here

| Capability | What it does | Where |
|---|---|---|
| Streaming API | `POST /query/stream` sends the answer as server-sent events while it is written | `api.py` |
| Caching | Repeated questions are served from Redis; query and passage embeddings are embedded once | `cache.py`, `store.py` |
| Tracing | Every answer leaves a trace: retrieved passages, prompt, tokens, cost, timings | `tracing.py`, `service.py` |
| Evaluation in CI | 79 cases run on every push; the build fails if quality regresses | `evaluation.py`, `evals/`, `ci.yml` |
| Rate limits | Per-client requests per minute, shared across instances | `ratelimit.py` |
| Timeouts | A hard deadline per model attempt, and a whole-request backstop | `generation.py`, `api.py` |
| Fallback | Primary model, then a fallback model, then verbatim excerpts; a circuit breaker skips a model that keeps failing | `generation.py`, `pipeline.py` |
| Deploy | Docker image with a health check, compose stack with Redis, Cloud Run service | `Dockerfile`, `docker-compose.yml`, `deploy/` |
| Dashboard | Quality, p95 latency, cost per query, cache hit rate, error rate, recent traces | `/dashboard` |
| Alerts | Fires when latency, errors, quality or cost get worse; optional webhook | `alerts.py` |
| Feedback | Thumbs up/down on each answer, logged against its trace | `/feedback`, web UI |

## Quickstart

Requires Python 3.11 or newer.

```bash
git clone https://github.com/piterramon33/production-rag-api.git
cd production-rag-api
python -m venv .venv
# Windows: .venv\Scripts\activate        macOS/Linux: source .venv/bin/activate
pip install -e ".[llm]"

medrag ingest data/sample_corpus
medrag serve        # http://127.0.0.1:8000  (UI)   /dashboard   /docs
```

Out of the box this runs in offline **extractive** mode: no API key, no cost, nothing
leaves the machine. For synthesized answers set a Claude API key before `serve`:

```bash
export ANTHROPIC_API_KEY=...        # PowerShell: $env:ANTHROPIC_API_KEY = "..."
```

With Docker, the API and Redis come up together:

```bash
docker compose up --build           # http://127.0.0.1:8080 and /dashboard
```

## HTTP API

| Endpoint | Purpose |
|---|---|
| `POST /query` | Answer in one JSON response. Body: `question`, optional `top_k`, `doc_types`, `min_year` |
| `POST /query/stream` | The same answer as server-sent events |
| `POST /feedback` | `{"trace_id", "rating": "up" \| "down", "comment"}` |
| `GET /documents` | Indexed sources |
| `GET /healthz` | Liveness: the process is up |
| `GET /health` | Readiness: index loaded, store status, active generator |
| `GET /traces`, `GET /traces/{id}` | Recent answers, and one answer in full (admin) |
| `GET /metrics/summary` | Everything the dashboard shows, as JSON (admin) |
| `GET /metrics` | Prometheus text exposition (admin) |
| `GET /alerts` | Alerts currently firing (admin) |
| `POST /admin/eval-report` | CI publishes the latest evaluation report (admin) |
| `GET /`, `GET /dashboard` | Web UI and operations dashboard |

```bash
curl -s http://127.0.0.1:8000/query \
  -H "Content-Type: application/json" \
  -d '{"question": "First-line drug treatment for hypertension?", "doc_types": ["guideline"]}'
```

The response is the answer (`statements`, `citations`, `confidence`, `abstained`,
`warnings`, `retrieved`) plus `meta`: `trace_id`, `cached`, `latency_ms`, `model`, `usage`,
`cost_usd` and `fallback`. Response headers repeat the essentials: `X-Trace-Id`,
`X-Cache: HIT|MISS`, `X-RateLimit-Remaining`, `X-Request-ID`.

### Streaming

```bash
curl -N http://127.0.0.1:8000/query/stream \
  -H "Content-Type: application/json" \
  -d '{"question": "Which vasopressor is first-line in septic shock?"}'
```

| Event | Meaning |
|---|---|
| `sources` | Retrieval finished: the passages found |
| `delta` | A fragment of draft answer text |
| `reset` | Discard the draft: a model failed part-way and another is taking over |
| `answer` | The final answer, identical to the `/query` body |
| `error` | `{status, detail}`; the stream then ends |
| `done` | End of stream |

Draft text is provisional. Citations are validated only once the answer is complete, and
an answer left with no valid citation is withheld. Clients must replace the draft with
the `answer` event, which is what the bundled web UI does.

## Caching

- **Answers.** The key is a hash of the normalized question (case, spacing and trailing
  punctuation ignored), the filters, and the pipeline's namespace: index fingerprint,
  generator, model, effort. Re-ingesting documents or changing model therefore invalidates
  the cache by itself. TTL is one hour (`MEDRAG_CACHE_TTL`).
- **No stampedes.** When several identical questions miss the cache at once, the first
  one calls the model and the others wait for its answer instead of each paying for a call.
- **Degraded answers are never cached.** If a fallback model or verbatim excerpts answered,
  the next asker gets a fresh attempt instead of an hour of the degraded answer.
- **Embeddings.** With dense retrieval enabled, each query and each passage is embedded once
  per TTL (30 days). Re-ingesting re-embeds only passages that changed.
- **Redis down?** The service keeps answering from an in-process store and reconnects on
  its own. You lose cache hits and cross-instance rate limits, not answers.

Without `REDIS_URL` everything uses the in-process store: fine for one instance, not
shared across several.

## Tracing

Every answer gets a trace id (in the response, the headers and the logs). `GET /traces/{id}`
and the dashboard show, for that answer: the retrieved passages with their scores, the
prompt sent to the model, token counts, cost, per-stage timings, which model answered,
any fallback and why, and the user's feedback.

Traces are kept in the store for 7 days. To also send them to **Langfuse**, install the
extra and set the keys; feedback is forwarded as a score on the same trace:

```bash
pip install "medrag[obs]"
export LANGFUSE_PUBLIC_KEY=... LANGFUSE_SECRET_KEY=... LANGFUSE_HOST=https://cloud.langfuse.com
```

Cost is computed from the tokens the API reports and a price table in `tracing.py`
(USD per million tokens, a November 2026 snapshot of Anthropic's first-party rates).
Override it with `MEDRAG_PRICES` when prices change. A model missing from the table is
reported as *unpriced*, never as free.

## Reliability

| Failure | What happens |
|---|---|
| Too many requests from one client | `429` with `Retry-After`. 30 per minute per API key or IP (`MEDRAG_RATE_LIMIT`) |
| A model is slow | Each attempt has a hard deadline (`MEDRAG_LLM_TIMEOUT`, 60 s); then the next model is tried |
| A model fails (5xx, overload, rate limit, timeout) | The fallback model answers (`MEDRAG_FALLBACK_MODELS`); the response says so in `meta.fallback` and `warnings` |
| Every model fails | Verbatim excerpts from the retrieved passages, flagged as such |
| A model keeps failing | After 3 failures in a row it is skipped for 30 s instead of costing its timeout on every request |
| Bad credentials | No other model is tried (it would fail the same way) |
| The whole request overruns | `504` after `MEDRAG_REQUEST_TIMEOUT` (120 s), recorded as an error |
| A safety filter declines | The API retries on the model's default fallback (`MEDRAG_FALLBACKS`) |
| Redis is down | In-process store until it returns |

## Evaluation in CI

`evals/eval_set.jsonl` holds 79 cases for the bundled corpus. Each states what a correct
answer must do: cite a given source, contain given terms, or abstain because the library
does not cover the question. A case passes only if all of that holds **and** the answer is
grounded: every citation points at a retrieved passage and every quote appears in it verbatim.

```bash
medrag eval --corpus data/sample_corpus --baseline evals/baseline.json --min-pass-rate 0.85
```

```text
Evaluation: 72/79 cases passed (91%), generator extractive
  retrieval_hit_rate     100%
  answerable_pass_rate   94%
  abstention_accuracy    85%
  groundedness           100%
  FAIL heldout2-hypertension-controlled: did not cite any of: hypertension-adults-guideline; answer is missing: once a year
  FAIL heldout2-sepsis-recognised-and-treated: did not cite any of: sepsis-initial-management-protocol; answer is missing: organ dysfunction
  FAIL heldout6-bp-target-over-80: answer is missing: 80 years
  FAIL heldout6-vaccines-septic-shock: answered a question the library does not cover (expected abstention)
  FAIL tuning7-potassium-septic-shock: answered a question the library does not cover (expected abstention)
  FAIL tuning7-insulin-hypertension: answered a question the library does not cover (expected abstention)
  FAIL tuning7-weight-septic-shock: answered a question the library does not cover (expected abstention)
```

The first version scored 22/25 (88%). Three changes fixed its failures:

- **Inflections are folded.** "reviewed" now matches "Review treatment 3 months after any
  change". A sentence also no longer has to repeat its document's topic: that line is
  about type 2 diabetes because the guideline is.
- **Sources that state their scope are respected.** The sepsis protocol says it "does not
  cover children or pregnancy", so it no longer answers questions about either. The
  answer names the source and what it excludes. A term counts as excluded only if the
  document never discusses it elsewhere, so "does not cover type 1 diabetes" cannot
  knock out a type 2 guideline.
- **A short list of clinical synonyms** ("pressor" → "vasopressor", "renal" → "kidney")
  is spelled out like abbreviations. This fixes listed words, not paraphrase in general.

Seven cases marked held-out were written after those fixes and not used to tune them. Five
passed. Both failures had the same cause: the question's rarest word appears once in the
library, in another sense, and BM25 gives a rare word the most weight. "controlled"
matched only the trial's "controlled trial", and "recognised" only a diabetes sentence
about recognising hypoglycaemia. That single match decided which passage answered.

**Stray words no longer decide the answer.** A question term counts only if the library
uses it together with another term of the same question somewhere: in the same or an
adjacent sentence, the section heading or the document title. A term that titles a document
always counts. A stray term still lowers coverage, like a word the library never uses, and
the answer still warns that the cited sources do not mention it. Both cases now pass, and
the right sentence comes first. Across all 59 answers (the eval set, the reworded questions
and the new cases), only those two questions' answers changed.

Those two cases are no longer held-out, since the rule was written for them. Eight more,
marked held-out-2, were written before the rule was run. Four pass, the same four as
without the rule, so it fixed its targets without helping or hurting new questions. The
three failures that remain stay in the set:

- "How often should **hypertension** be reviewed once it is controlled?" The trial uses
  "controlled" next to "hypertension", so the word is not stray here.
- "How should sepsis be recognised **and treated**?" "recognise and treat" sit together in
  the diabetes sentence, so "recognise" is not stray either.

The third, "How soon should blood pressure be checked at routine follow-up after changing
treatment?", is covered below. The fourth, "How is malaria recognised?", was answered from the hypoglycaemia sentence.
"recognise" is the only word of it the library uses, so the stray-word rule has nothing to
weigh it against, and that one match was enough to answer.

**Passing words do not make a question answerable.** The library now abstains when part of
the question is a word it never uses and none of the words it shares names a document or a
section, so nothing in it is about the question. The abstention says which words are only
used in passing. A topic word keeps the rule out of the way: "first-line for a hospitalised
adult in septic shock" still answers, because "septic shock" heads a section, even though
"hospitalised" appears nowhere. Across 64 answers, three changed, all to correct
abstentions: malaria and two new questions written before the rule ran, tuberculosis
recognised and sulfonylureas causing weight gain. Five such cases, marked held-out-3, all
pass; three did before the rule.

**A wrong guess at the subject no longer discards the answer.** The extractive generator
treats the question's rarest matched word as its subject and drops sentences without it, so
that a sentence sharing only the setting ("septic shock" without "vasopressor") stays out.
For the routine follow-up question that word is "checked", and the only sentence using it is
"Check serum creatinine and potassium...". The answer, "Reassess blood pressure within 4
weeks of starting or changing drug treatment", was dropped, and with "routine follow-up"
adding weight the creatinine sentence fell under the bar too, so the pipeline abstained.
Now a sentence without the subject is kept when it states every other term the passages
matched and carries more of the question than any sentence with the subject. A near miss
that shares only the setting still lacks the rest of the question. A first version without
the "every other term" condition let two septic shock sentences into the pressor answer; the
answer diff caught it. Across 70 answers, two changed, both for the better: the follow-up
case, and "When should blood pressure be checked again after starting drug treatment?",
which had quoted only the creatinine sentence and now leads with the reassessment one.

Six cases marked held-out-4 were written before the rule ran. Four pass; three did before.
Two fail, with or without the rule, and stay in the set:

- "When should treatment be checked after a change in type 2 diabetes?" abstains. "Review
  treatment 3 months after any change" is retrieved, but "type 2 diabetes" sits only in the
  guideline's title, which the sentence score does not count, so it falls under the bar.
  A later rule fixes it.
- "How soon should cholesterol be checked after changing treatment?" was answered from the
  creatinine sentence. The library never mentions cholesterol, but "treatment" heads
  sections, so the passing-words rule did not apply. The next rule fixes it.

**A heading word in every document does not name a topic.** The passing-words rule lets a
question through when a shared word heads a section or titles a document. "treatment",
"adult", "synthetic" and "demo" do that in all five documents, so they say nothing about
which one a question is for, while real topic words ("septic shock", "hypertension",
"diabetes") head one or two. Such a word no longer counts as a topic. With a single document
there is nothing to tell apart, so its headings still count. Across 76 answers, three
changed, all to correct abstentions: cholesterol, and two new questions about liver enzymes
and migraine; the migraine one had been answered with a sepsis sentence about adjusted
mortality. Six cases marked held-out-5 were written before the rule ran, including two that
must still answer ("first-line drug treatment for adults with hypertension", antibiotics
for a hospitalised adult with sepsis). All six pass; four did before. Every abstention case
in the set then passed.

**A sentence need not restate its guideline's title.** A sentence must carry at least a
quarter of the question's weight. "Review treatment 3 months after any change" carries 17%
of "When should treatment be checked after a change in type 2 diabetes?": the guideline
says "Review", not "checked", and "type 2 diabetes" is in its title, not the sentence. Now
the minimum is also met by carrying a quarter of what the question asks beyond the
document's title, which that sentence does (41%). Ranking still uses the whole question, so
a sentence that clears only the lowered bar does not outrank one carrying more of it. A first
version scored sentences only on the words beyond the title. It fixed the case, but it broke
comparisons between documents whose titles do and do not name the topic. "How is sepsis
recognised?" then quoted the cohort study instead of the protocol, the eval dropped from
54 to 53, and 23 of 84 answers changed. With the narrower rule two of 84 answers changed,
both to "Review treatment 3 months after any change": this case and a new one asking when
treatment should be "reassessed".

The fix holds by a narrow margin. The answer still scores only 0.17 on the whole question,
and it wins because the guideline's first-line passage misses the passage floor (coverage
0.60 against about 0.61). Lower that floor from 0.8 to 0.78 and the passage gets in, the
metformin sentence sets the bar, and both questions are answered with "Metformin is the
first-line drug treatment...". That is a wrong answer, not an abstention. Nothing moves the
floor today, but new documents could change coverage enough to tip it.

Eight cases marked held-out-6 were written before the rule ran. Four pass; three did
before. The other four fail with or without the rule and stay in the set:

- "What blood pressure target applies to adults aged 80 or over with hypertension?" quotes
  the general 130/80 target and leaves out the sentence about adults aged 80 or over.
- Three questions the library does not cover are answered: "When should cholesterol be
  checked in type 2 diabetes?", "Which vaccines are recommended for adults with
  hypertension?" and "Which vaccines should an adult in septic shock receive?". Each
  pairs a topic the library covers with a subject it never mentions. The topic word titles a
  document or heads a section, so the passing-words rule stays out of the way, and the answer
  is general sentences about the topic. Abstention in the set was therefore 84% (16 of 19), not 100%.
  A later rule fixes the first two.

**An answer that only restates its document's title is withheld.** "When should cholesterol
be checked in type 2 diabetes?" was answered with "For most adults with type 2 diabetes, aim
for an HbA1c below 7%": the library never mentions cholesterol, and the sentence shares only
"type 2 diabetes", which the guideline's title already states. Now, when part of the question
appears in no document and every quoted sentence shares nothing with the question beyond its
document's title, the system abstains and names the missing words. A section heading the
question names still counts ("What glycaemic target suits elderly adults with type 2
diabetes?" is answered from "Glycaemic Targets"), and a word every document uses, such as
"treatment", counts for nothing. The check runs after the answer is drafted, so the stream
sends `reset` to withdraw the draft before the abstention.

A first version also discounted the section heading. It abstained on questions it should
answer: "What is the first-line treatment for newly diagnosed type 2 diabetes?" (metformin),
the first hour of sepsis in a frail adult, and the glycaemic target for elderly adults. The
heading now counts. With the rule, 7 of 92 answers changed, all to abstentions:

- Cholesterol and vaccines in hypertension, the two held-out-6 failures it was written for.
- Eyes, aspirin, statins and feet, four of eight held-out-7 cases written before it ran. The
  other four (influenza vaccine in sepsis, and three that must still answer) passed before and
  still do. The abstention cases there all hinge on a word the library never uses, so 8 of 8
  does not test the harder kind below.
- "How is hypertension diagnosed?". The old answer quoted targets and lifestyle advice, which
  was wrong, but the abstention is not right either: the guideline has a "Diagnosis" section.
  The stemmer turns "diagnosed" into `diagnos` and "Diagnosis" into `diagnosis`, so they never
  match, and the abstention wrongly says "diagnosed" is not in the library.

It does not catch a subject the library uses elsewhere. "How should potassium be managed in
septic shock?", "How should insulin be dosed in hypertension?" and "Should weight be
monitored in septic shock?" are still answered with general sentences: each word appears in
another guideline. Nor does it catch "Which vaccines should an adult in septic shock
receive?", whose answer shares "received". These four stay in the set, failing, as
`tuning7-*` and `heldout6-vaccines-septic-shock`. The `tuning7` cases were written after the
first version and used to narrow it, so they are not held-out. Abstention is 85% (23 of 27).

CI runs this on every push and pull request (`.github/workflows/ci.yml`). The job fails if
the pass rate is below 85%, below the committed baseline, or if a case that passed in the
baseline now fails. The Docker build runs the same gate, so a regressed build never
becomes an image. After an intended improvement, record the new bar:

```bash
medrag eval --corpus data/sample_corpus --baseline evals/baseline.json --update-baseline
```

CI uses the extractive generator because it is deterministic and free. To evaluate the
Claude path, run `medrag eval --generator claude` with a key set; that spends tokens.

## Dashboard and alerts

`/dashboard` shows, for a window of 15 minutes to 24 hours: p95 latency, cost per query,
cache hit rate, eval pass rate and error rate (each against the previous window), requests
and spend over time, firing alerts, quality signals, and recent answers with their traces.

| Alert | Fires when (defaults) |
|---|---|
| `latency_p95_high` | p95 over the last 15 min exceeds 15 s |
| `latency_p95_regression` | p95 is more than 1.5x the previous 15 min |
| `error_rate_high` | more than 5% of requests failed |
| `quality_fallback_high` | more than 20% of fresh answers were degraded |
| `quality_feedback_low` | fewer than 60% of at least 5 ratings were positive |
| `eval_pass_rate_low` | the latest evaluation run passed under 80% |
| `eval_regression` | the latest evaluation run regressed against its baseline |
| `cost_per_query_high` | cost per query exceeds `MEDRAG_ALERT_COST_PER_QUERY` (off by default) |

Traffic rules need at least 20 requests in the window before they can fire. Each alert is
logged when it starts and when it resolves, and posted once per change to
`MEDRAG_ALERT_WEBHOOK` (Slack-compatible) if set.

## The five numbers

| Metric | Where to read it |
|---|---|
| p95 latency | Dashboard, `GET /metrics/summary` (`current.latency_ms.p95`), `medrag_latency_ms{quantile="0.95"}` |
| Cost per query | Dashboard, `current.cost.per_query_usd`, `meta.cost_usd` on each answer |
| Cache hit rate | Dashboard, `current.cache_hit_rate`, `X-Cache` header |
| Eval pass rate in CI | The `eval` job summary and its `eval-report` artifact; dashboard |
| Error rate | Dashboard, `current.error_rate`, `error_rate_high` alert |

To produce them under load:

```bash
python scripts/loadtest.py --url http://127.0.0.1:8080 --requests 300 --concurrency 8
```

`docs/POST.md` has the numbers measured for this repository and how they were taken.

## Deploy

### Docker

The image runs as a non-root user, builds the index and runs the evaluation gate at build
time, and declares a `HEALTHCHECK` on `/healthz`. It defaults to `MEDRAG_ENV=production`,
which keeps the admin endpoints closed until `MEDRAG_ADMIN_TOKEN` is set.

```bash
docker build -t medrag .
docker run -p 8080:8080 -e MEDRAG_ADMIN_TOKEN=... -e REDIS_URL=redis://host:6379/0 medrag
```

To serve your own library, replace `data/sample_corpus` before building, or mount an index
at `MEDRAG_INDEX`. Scale by adding containers: each holds the index in memory and shares
cache, limits and traces through Redis.

### Cloud Run

`deploy/cloudrun/service.yaml` defines the service (start-up and liveness probes, secrets
from Secret Manager) and `.github/workflows/deploy.yml` builds and applies it on demand.
One-time setup:

1. Create an Artifact Registry repository named `medrag` and enable Cloud Run and Cloud Build.
2. Create the secrets `anthropic-api-key`, `medrag-admin-token`, `medrag-api-keys` and
   `medrag-redis-url` in Secret Manager, readable by the service's runtime account.
3. Set up Workload Identity Federation for GitHub and add the repository variables
   `GCP_PROJECT_ID`, `GCP_WORKLOAD_IDENTITY_PROVIDER` and `GCP_DEPLOY_SERVICE_ACCOUNT`.
4. Run the **Deploy to Cloud Run** workflow. It ends with a smoke test of `/healthz` and `/health`.

To show the eval pass rate of the latest commit on the deployed dashboard, add the
variable `MEDRAG_URL` and the secret `MEDRAG_ADMIN_TOKEN` to the repository.

## Security

- **API keys.** Set `MEDRAG_API_KEYS` and callers must send `X-API-Key` (or a bearer token).
  Unset, the query API is open: keep it on a private network.
- **Admin token.** Traces contain question text. `MEDRAG_ADMIN_TOKEN` guards `/traces`,
  `/metrics` and `/alerts`; in production mode they refuse to serve without it.
- **Client address.** Behind a proxy set `MEDRAG_PROXY_HOPS` to the number of proxies you
  trust; the address is then taken from the right of `X-Forwarded-For`, which a client
  cannot forge. Left at 0 the header is ignored.
- **Logs** are JSON lines on stdout and never contain question text.

## Privacy

- In extractive mode nothing leaves the machine.
- With Claude enabled, the question and the retrieved passages are sent to the Anthropic
  API. **Do not put patient-identifiable information in questions** unless your agreement
  with the provider covers it.
- Traces and cached answers store the question and answer text in Redis for their
  retention period. Set `MEDRAG_TRACE_CONTENT=off` to keep only ids, numbers and a hash of
  the question; set `MEDRAG_CACHE=off` to store no answers at all.
- With Langfuse enabled, trace content is also sent there.

## Configuration

Every variable is listed with its default in [`.env.example`](.env.example). The ones you
are most likely to set: `ANTHROPIC_API_KEY`, `REDIS_URL`, `MEDRAG_API_KEYS`,
`MEDRAG_ADMIN_TOKEN`, `MEDRAG_MODEL`, `MEDRAG_EFFORT`, `MEDRAG_RATE_LIMIT`,
`MEDRAG_ALERT_WEBHOOK`.

`MEDRAG_EFFORT` (default `high`) is the main latency and cost lever on the Claude path:
lower effort answers faster and cheaper. Measure it against the eval set before changing it.

## How an answer is made

```mermaid
flowchart LR
    Q[Question] --> L{Rate limit<br/>and auth}
    L --> C{Answer<br/>cache}
    C -- hit --> A
    C -- miss --> R[Hybrid retrieval<br/>BM25 + optional dense]
    R --> G{Enough of the<br/>question covered?}
    G -- no --> X[Abstain]
    G -- yes --> S[Generate<br/>model, fallback model,<br/>or excerpts]
    S --> V[Validate citations<br/>and score confidence]
    V --> A[Answer + trace<br/>tokens, cost, timings]
    X --> A
```

Retrieval, the evidence gate, citation validation and confidence scoring are unchanged
from the original assistant; the code comments in `retrieval.py`, `pipeline.py` and
`confidence.py` describe them. Confidence is a transparent heuristic, not a calibrated
probability.

## Limitations

- **No live model calls in the tests.** The Claude path (streaming, fallback chain,
  deadlines, usage) is tested against a fake client that mimics the SDK's stream.
- **Cost after a refusal fallback is approximate.** When the API reroutes a declined request
  to another model server-side, the whole call is priced at the answering model's rate.
- **Request coalescing is per instance.** Two replicas that receive the same new question
  at the same moment each call the model once.
- **The rate limiter uses a fixed window**, so a client can spend two windows' budget
  across a boundary.
- **A timed-out model call is abandoned, not cancelled.** Its thread runs until the SDK's
  own timeout, so tokens already generated are still billed.
- **The extractive fallback misses paraphrase.** A curated synonym list covers a few words
  ("pressor"), and stray rare words no longer pick the passage. Neither reads meaning:
  "controlled" next to "hypertension" in a trial still beats "at target" in the guideline.
  Dense retrieval did not help with this: measured with bge-small on the earlier 32-case
  set, it scored the same as lexical retrieval, 30/32.
- **Dense retrieval ranks passages but does not count as evidence.** At least one passage
  must still share enough of the question's terms, so a question worded entirely
  differently from the source gets an abstention even with an embedder on. This is
  deliberate. With bge-small, "septic shock in pregnant women", which the corpus cannot
  answer, scores 0.74, the same as an answerable question (0.737), so no threshold
  separates them. `MedicalRAG(min_dense_similarity=...)` lets similarity count for a model
  whose scores you have checked. The `fastembed` adapter itself is not covered by tests.
- **Scope exclusions are read from two phrasings only**: "does not cover" and "does not
  apply to". Other wording, such as "excludes" or a study's "patients over 80 were
  excluded", is not treated as a scope limit, because the same words also state content
  ("treatment does not include beta blockers") that answers questions.
- **Confidence is uncalibrated**, and disagreement between sources is left to the model to report.
- **English only. Single process per container, in-memory search**: suited to thousands of
  passages, not millions.

## Development

```bash
pip install -e ".[dev]"
pytest
```

## License

MIT. See [LICENSE](LICENSE).
