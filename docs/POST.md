# From a RAG demo to a RAG service: what changed, and what it bought

The Medical RAG Assistant answered clinical questions from a library of guidelines with
citations and a confidence score. It worked on a laptop. This is what it took to make it
something you could put in front of users, and the numbers that came out of it.

## The starting point

One FastAPI endpoint that waited for the whole answer, no cache, no record of what was
retrieved or what the model was sent, no limits, and a test suite that never asked whether
the *answers* were still good. If the model API slowed down, so did every request; if it
failed, the request failed.

## What I changed

**Streaming.** `POST /query/stream` sends server-sent events: the passages found as soon as
retrieval finishes, then the draft text as it is written, then the final answer. The draft
is marked provisional because citations can only be validated once the answer is complete.
The final event replaces it. If a model dies half-way through, a `reset` event withdraws
the half answer before the fallback starts writing.

**Caching, keyed on everything that changes the answer.** The key covers the normalized
question, the filters, and a fingerprint of the index plus the model and its settings.
Re-ingesting a document or switching model invalidates the cache without anyone having
to remember to flush it. Degraded answers are never cached, so a five-minute model outage
does not become an hour of excerpt-only answers.

**Tracing.** Every answer has a trace id. The trace holds the retrieved passages with their
scores, the exact prompt, token counts, cost, and per-stage timings. The dashboard opens
any recent answer to that level; Langfuse gets a copy when configured.

**Evaluation on every change.** 65 questions with known expectations: cite this source,
contain this dose, or abstain because the library does not cover it. A case passes only if
its citations point at retrieved passages and every quote appears there verbatim. CI fails
the build when the pass rate drops below 85% or below the committed baseline, and the
Docker build runs the same gate.

**Failure handling.** Each model attempt has a hard deadline. A failed or slow primary
model hands over to a fallback model, then to verbatim excerpts. A circuit breaker stops
paying the timeout on every request once a model has failed three times in a row. Bad
credentials skip the fallback, since every model would fail the same way. Per-client rate
limits and a whole-request deadline sit in front of all of it.

**A dashboard and alerts.** p95 latency, cost per query, cache hit rate, eval pass rate and
error rate, each against the previous window, plus alerts when latency, errors, degraded
answers, user feedback, eval results or cost cross a threshold.

**Feedback buttons.** Helpful / not helpful on every answer, with an optional comment,
stored against the trace so a bad rating leads straight to what was retrieved and sent.

## The numbers

All measurements were taken on one Windows laptop, single process per instance, with the
bundled 5-document synthetic corpus, using `scripts/loadtest.py` at concurrency 8 with
questions drawn from a pool of 20 distinct ones.

### Quality (CI gate)

| Metric | First version | Now |
|---|---|---|
| Eval pass rate | 88% (22 of 25) | **91%** (72 of 79) |
| Groundedness (quotes verbatim in the cited passage) | 100% | 100% |
| Expected source retrieved | 100% | 100% |
| Abstained when it should | 75% (3 of 4) | 85% (23 of 27) |

The set grew from 25 to 79 cases, so the two columns are not the same test. The seven
failures are cases written to test later rules, and are covered below. Four of them are
questions the library does not cover that still get an answer.

The first version failed three cases. Each had a different cause:

- **The diabetes review interval.** I first blamed a strict sentence selector, but the
  cause was lexical. "reviewed" did not match "Review", so the right sentence fell just
  under the threshold. Folding "-ed" and "-ing" fixed the match. It also exposed a second
  problem: the sentence never says "diabetes" because the guideline's title does. Now a
  sentence that states everything the question asks beyond its document's topic is kept.
- **Sepsis in children.** The protocol says it "does not cover children", and the
  pipeline quoted exactly that sentence as the answer. Sources that state their scope are
  now held to it. The protocol no longer answers for children or pregnancy, and the
  abstention names the source and what it excludes.
- **"Pressor" for "vasopressor".** This is fixed by a short curated synonym list, not by
  any understanding of paraphrase.

Folding inflections changed every question's term weights, so I diffed all 25 answers
before and after, not just the pass count. The diff showed three things:

- One answer lost an irrelevant sentence, and two lost a useful one, such as the
  out-of-office exception in the hypertension diagnosis answer. All three still pass.
- Five false warnings disappeared, such as "the sources do not mention: targeted" on an
  answer quoting "Target a mean arterial pressure…".
- My first attempt at the title rule let near-miss sentences into two answers that had been
  fine. Both cases still passed, so only the diff caught it.

The pass rate is not the whole picture, so I also compared old and new answers on 19
reworded questions outside the set:

- 15 answers were unchanged.
- Three improved: "narrowed" now finds "narrow it once the pathogen is known", and
  "hypertension in children" no longer quotes the sepsis protocol's scope line as an answer.
- One got worse: "How is sepsis recognised?" now quotes a diabetes sentence about
  recognising hypoglycaemia. Folding made "recognised" match "recognise", a word only the
  diabetes guideline uses, and BM25 lets one rare word outweigh "sepsis".

That regression went into the set as a held-out case, next to six written after the fixes
and not used to tune them. Five of the seven passed. I called the other failure a real
paraphrase, "once it is controlled" for the guideline's "at target", and expected dense
retrieval to fix both. It fixed neither (see below).

Tracing them showed one cause. In each question the rarest word appears once in the
library, in another sense: "controlled" only in "controlled trial", "recognised" only in
"how to recognise and treat" hypoglycaemia. BM25 gives a rare word the most weight, so that
one off-sense match picked the passage, and the right one fell under the bar. Now a term
counts only if the library uses it together with another term of the question, nearby or
under the same heading or title. A term that titles a document always counts. Both cases
pass, and of 59 answers only those two questions' changed.

The rule was written for those two, so I wrote eight new cases before running it. Four
pass, the same four as before the rule: it fixed what it targeted and did nothing for new
questions, good or bad. Two of the failures show its limit. Add "hypertension" to the
controlled question, or "and treated" to the recognised one, and the stray word sits next
to another question term, so it counts again. The third, "How is malaria recognised?", was
answered from the hypoglycaemia sentence, which no rule about co-occurrence can catch when
"recognise" is the only word the library knows.

What does catch it is asking what the shared words are about. "malaria" appears nowhere,
and "recognise" names no document or section, so nothing in the library is about any part
of the question. The pipeline now abstains in that case and says which words it only uses
in passing. A word that heads a section, like "septic shock", keeps the rule out of the
way, so an unknown word next to a real topic still gets an answer. I wrote five new cases
before running it. All pass; three did before. Of 64 answers, three changed, all to
correct abstentions: malaria, "How is tuberculosis recognised?" and "Do sulfonylureas cause
weight gain?", which had all been answered with the same hypoglycaemia sentence.

The last held-out-2 failure, "How soon should blood pressure be checked at routine
follow-up after changing treatment?", abstained, and the cause was in sentence selection,
not retrieval. The extractive generator takes the question's rarest matched word as its
subject and drops sentences without it. Here that word is "checked", which only "Check serum
creatinine and potassium..." uses, so "Reassess blood pressure within 4 weeks of starting or
changing drug treatment" was dropped even though it shares more of the question. Now a
sentence without the subject survives if it states every other matched term and outweighs
every sentence that has the subject. My first version skipped the "every other term" part,
and the answer diff showed it pulling two septic shock sentences into the pressor answer.
With the condition, two of 70 answers changed, both for the better. Of six new cases written
before the rule ran, four pass, one more than before. The other two fail for other reasons:
a sentence score that ignores the document title, and "cholesterol checked" being answered
because "treatment" heads a section.

The cholesterol case was the last wrong answer to a question the library does not cover, so
it went next. The passing-words rule trusts any shared word that heads a section, but
"treatment" heads one in all five documents, as do "adult", "synthetic" and "demo". Real
topic words head one or two. A word in every document now no longer counts as a topic
(unless the library is a single document). Three of 76 answers changed, all to correct
abstentions, and six new cases written before the rule ran all pass, two of them questions
that must still answer. Every abstention case in the set then passed.

That left the diabetes case. "Review treatment 3 months after any change" carries 17% of
"When should treatment be checked after a change in type 2 diabetes?", under the 25% a
sentence needs: the guideline says "Review", and "type 2 diabetes" is in its title. My
first fix scored every sentence only on the words its document's title leaves open. It
fixed the case and broke the eval (54 → 53), because documents whose titles name the topic
lost all its weight while the others kept it: "How is sepsis recognised?" moved from the
protocol to the cohort study, and 23 of 84 answers changed. The rule that stayed applies the
title discount only to the minimum. Ranking still uses the whole question. Two of 84 answers
changed, both for the better. It is a narrow fix: the guideline's first-line passage misses
the passage floor by about 0.01, and with the floor at 0.78 instead of 0.8 both questions
are answered with the metformin sentence, which is wrong.

I wrote eight new cases before running it, and they found something worse than the case I
was fixing. Four pass, one more than before. Of the four that fail with or without the rule,
three are questions the library does not cover that still get an answer: cholesterol in
type 2 diabetes, and vaccines in hypertension and in septic shock. Each pairs a real topic
with a subject the library never mentions, and the topic word keeps the passing-words rule
quiet. Abstention had been 100% on the cases the rules were written for. On new ones it is
not, and those three stay in the set, failing, until a rule handles them.

The next rule handles two of them. When part of the question is in no document and every
quoted sentence shares nothing with the question beyond its document's title, the answer only
restates the topic, so the system abstains. My first version also discounted section
headings, and probes caught it abstaining on questions it should answer, such as the
first-line treatment for newly diagnosed type 2 diabetes. Headings count again, and words
every document uses count for nothing. Seven of 92 answers changed, all to abstentions, and
all eight new cases pass. That 8 of 8 is weaker than it sounds: I had looked up which words
the library knows before writing them, and each abstention case hinges on a word it never
uses. A subject the library uses in another guideline still gets an answer (potassium in
septic shock, insulin in hypertension, weight in septic shock), and so does vaccines in
septic shock, whose answer shares "received". Those four stay in the set, failing. One of
the seven changes is a new problem: "How is hypertension diagnosed?" now abstains, though the
guideline has a "Diagnosis" section, because the stemmer leaves "diagnosed" and "Diagnosis"
as different words. The old answer was wrong too; the fix is in the stemmer.

### Offline mode (no model), 400 requests

| | Cache off | Cache on |
|---|---|---|
| Server-side p95 | 1.6 ms | 0.8 ms |
| Client p95 | 130 ms | 90 ms |
| Cache hit rate | 0% | 95% |
| Error rate | 0% | 0% |
| Cost per query | $0 | $0 |

In offline mode an answer takes about a millisecond to compute, so these latencies are
almost entirely HTTP and thread scheduling on a busy machine. The cache cannot show its
value here; that needs a model.

### With a model: simulated

This machine has no Claude API key, so the second run replaces only the network client
with a stand-in. Everything else is the production path: the streaming generator, the
fallback chain, token accounting and pricing. The stand-in streams each answer for 1.5 to
4 seconds and reports about 3,000 input and 180 to 420 output tokens, priced at Claude
Opus 5.5 rates ($4 / $20 per million). **These are simulated latencies and token counts,
not measurements of Claude.** 160 requests each:

| | Cache off | Cache on | Cache on + coalescing |
|---|---|---|---|
| p50 latency | 2,817 ms | 15 ms | 41 ms |
| p95 latency | 3,949 ms | 3,350 ms | 3,201 ms |
| Cache hit rate | 0% | 76.9% | **87.5%** |
| Cost per query | $0.0181 | $0.0041 | **$0.0023** |
| Throughput | 2.7 req/s | 10.7 req/s | 12.7 req/s |
| Error rate | 0% | 0% | 0% |

Two things stand out.

**The median user stops waiting; the p95 user does not.** With 20 distinct questions in
160 requests, one request in eight is a new question and still takes the model's full
time. p95 falls only when more than 95% of traffic repeats. Caching is a cost and median
latency lever. For p95 the levers are a faster model, lower reasoning effort, and
streaming, which makes the wait visible rather than shorter.

**The first cache run left money on the table.** 76.9% hits when 87.5% was possible: with
eight concurrent clients, several identical questions missed the cache at the same moment
and each paid for its own model call. The fix was request coalescing (the first miss calls
the model, identical requests wait for its answer). It reached the ceiling and cut cost per
query by another 44%. The requests that waited count as hits, which is why their latency
is not near zero. Coalescing is per instance; across replicas the same new question can
still be answered once per replica.

Against no cache at all: **87% lower cost per query and 4.7 times the throughput**, with
the same answers.

### Protection, checked over real HTTP

- A request without an API key gets 401; admin endpoints without the admin token get 401,
  and in production mode with no token configured they refuse with 503.
- The 31st request in a minute gets 429 with `Retry-After`.
- A request that overruns its deadline gets 504, is recorded as an error, and the
  abandoned work adds no second trace.

## What is not verified here

- **No live Claude calls.** The Claude path is tested against fakes that mimic the SDK's
  stream; the numbers above are simulated. Real latency depends on the model and effort.
- **Cloud Run has not been deployed to.** The workflow and service definition exist but have
  not been run against a Google Cloud project. The Docker image itself is verified in CI:
  the `docker` job builds it, starts it with Redis, checks that `/health` reports
  `"store": "redis"`, that a repeated question goes from `X-Cache: MISS` to `HIT`, and runs
  the load test. On the first run, 200 requests against the container on a GitHub runner
  (offline mode) gave 0 errors, p95 32.5 ms and a 90.5% cache hit rate.
- **Langfuse** export was checked for API compatibility with the installed SDK (5.2.0)
  but not against a Langfuse server.

## What I would do next

1. Handle paraphrase without a model, or accept that the offline mode will not. The
   remaining failures need meaning, not more rules about where words appear. I expected
   dense retrieval to fix the two cases above, and measured it with bge-small instead of
   assuming. It fixed neither: both already retrieved the right passage and lost it to the
   stray word afterwards. It also cost one case (30/32 → 29/32) and dropped abstention from 100% to 83%, because
   any similarity of 0.6 or more counted as evidence. On this corpus unanswerable questions
   score as high as answerable ones, 0.74 against 0.737, so "septic shock in pregnant
   women" was answered from a cohort study that covers a third of the question. Similarity
   now ranks passages but does not vouch for them on its own, which brings dense mode back
   to 30/32 and 100%. It matches lexical mode here and does not beat it, so it stays off
   by default.
2. Run the eval set against Claude on a schedule (it costs tokens, so not on every push)
   and track that pass rate alongside the offline one.
3. Coalesce across replicas with a short Redis lock, if traffic ever needs more than one.
