# Project overview: AI support ticket assistant

Technical documentation of the system in this repository: what it does, how it is built, how it was evaluated and why it ended up this way. It describes `main` at commit `4f4fede` (frozen implementation `bd00709`; later commits change docs only).

This is repository documentation. It is not `submission/report.md`, which the assignment requires the candidate to write without AI help.

Related documents:
- `README.md`: setup, commands, settings, code map.
- `docs/EXPERIMENTS.md`: every experiment in order, with numbers and decisions.
- `docs/BUILD.md`, `docs/REPORT.md`, `validation/VALIDATION.md`: the assignment's build, report and metric rules.
- `.agents/tasks/final-hardening/` (gitignored): the final review, defect list and run evidence.

## 1. What the system does

For every incoming ERP support ticket it produces one JSON prediction (`data/schema/prediction.schema.json`) that says:

| Req | Output | How it is decided |
|---|---|---|
| R1 | `solvable_by_ai` | The LLM judges the *type* of request. Training, new features, data migration, pricing/licences and hardware outside the ERP go to a person (`visibility = manual`). A genuine problem with no documented answer stays solvable. |
| R2 | `clarity` | The LLM judges whether support could pick one fix without asking the client first. Unclear tickets get a list of missing information and a suggested rewrite. Policy in code (section 4.3). |
| R3 | `solution`, `citations`, `similar_ticket_ids` | Retrieved past tickets and module notes go into the prompt. Code keeps only citations that exist in the knowledge base *and* were retrieved for this ticket. |
| R4 | `requires_technical_team` | The LLM decides from the sources (`resolved_by_role` is shown to it). A code rule stops the LLM from cancelling developer routing when every past ticket with the same error code needed a developer. |
| R5 | `visibility`, `technical_solution`, `view` command | Developer fixes are kept out of public fields at three points (knowledge-base load, prediction, view). The view is built from an allow-list based only on CLI flags. |
| R6 | `classification.module` | The LLM proposes a module. An ERP error-code prefix (`FIN-`, `INV-`, `SAL-`, `PRC-`, `HR-`) overrides it. The client's portal choice is treated as a hint only. |
| R7 | `confidence` | A formula over retrieval evidence, agreement signals and clarity, with caps. Not the LLM's self-rating (section 4.4). |
| R8 | `telemetry` | Latency per ticket, input/output tokens from the provider, cost from a per-provider price table, model name. |

## 2. Architecture

```
                    data/tickets/past_tickets.json   data/modules/*.txt
                                  |                         |
                    `index` ------+---- kb.py: load, split developer-only text,
                                  |     derive module from error codes, chunk notes
                                  v
                          index/kb_index.json  (BM25 statistics, deterministic)

 ticket (JSONL line)
   |
   v
 cli.py ---------> schema check of the input (bad line -> "manual" prediction, never skipped)
   |
   v
 pipeline.retrieve:  BM25 + exact error-code bonus
                     top 6 past tickets  +  top 2 module-note chunks   (ranked separately)
   |
   v
 analyzers/llm.py:   ONE structured-output Gemini call
                     input: system rules, ticket fenced as untrusted text (PII masked,
                            injection flagged), the 8 sources with public and
                            DEVELOPER-ONLY parts labelled
                     output: JSON matching a response schema
   |        \
   |         \-- any failure (timeout, 5xx, quota, invalid JSON, wrong types)
   |                     -> analyzers/rules.py  (same retrieved sources, no LLM)
   v
 pipeline.build_prediction  (code decides everything that must be guaranteed)
   - module override from error-code prefix
   - developer-routing rule
   - citation filter (exists in KB AND retrieved)
   - unclear-ticket policy and human-review routing
   - confidence formula, caps and conflicting-fix penalty
   - privacy scrub of public text
   - visibility: manual / technical_restricted / direct
   - schema validation of the output (fails -> "manual" prediction)
   - telemetry
   |
   v
 predictions.jsonl  (exactly one line per input line, same order)
   |
   v
 view --role --user --assigned-to  ->  privacy.render_view  (allow-list per role)
```

### 2.1 Why this shape

- **One LLM call per ticket.** The rules baseline scored 0.0 on clarity, so judgement needs an LLM. A single call fits the 15 s latency target on the free tier, where a single call already takes 1–7 s. An agent with several calls would not.
- **Policy in code.** Privacy, citation validity, visibility, schema compliance and the "never skip a ticket" rule must hold even when the model is wrong or unavailable. The LLM only proposes; code decides.
- **A deterministic fallback.** Free-tier Gemini had HTTP 503 outages, timeouts and daily quotas during development. Every ticket still gets a valid prediction.

## 3. Components

| File | Responsibility |
|---|---|
| `solution/cli.py` | The four commands. Streams `predict` with a bounded number of tickets in flight. `evaluate` computes metrics, runs the privacy audit, writes diagnostics to `runs/`, and refuses to run if any gold ticket is in the index. |
| `solution/kb.py` | Loads past tickets and module notes into documents. Splits text after "Assigned developer only:" (10 past tickets) and the steps of developer-resolved tickets into private fields that are never indexed. Extracts internal identifiers (`VAL_LOCK`, `so-save-handler`, `HF-9.2.6-044`, …) as secret terms. Derives each past ticket's module from its error-code prefix, because the portal field is wrong or empty on many tickets. Splits module notes into paragraph/bullet chunks that keep the citable note ID (`MOD-FINANCE`). |
| `solution/retrieval.py` | Pure-Python BM25 (k1 1.5, b 0.75) with an exact error-code bonus of 8 per matching code. Error codes are kept as whole tokens and also split into parts. The index is JSON with sorted keys and no timestamps, so `index` run twice gives identical bytes (index format version 2). |
| `solution/analyzers/llm.py` | Builds the prompt and the response schema, calls the configured client, converts the reply into an `Analysis`. Wrong types or a non-object reply go to the rules fallback, keeping the billed tokens. |
| `solution/analyzers/rules.py` | No-LLM baseline and fallback: out-of-scope patterns, clarity from phrase rules, routing from the top match's `resolved_by_role`, module from error codes and retrieval votes. |
| `solution/clarity.py` | Phrase signals for the fallback: the client says information is missing ("don't have", "no sample", "not with me", …), vague complaints ("not working", "pls check"), and whether a concrete symptom is stated. |
| `solution/pipeline.py` | Per-ticket orchestration and all code-level policy (section 4). |
| `solution/privacy.py` | Public-text scrub and the role-based `render_view`. |
| `solution/audit.py` | Renders every prediction for every unauthorised viewer and searches the result for developer-fix content. Run on every `evaluate`. |
| `solution/safety.py` | Prompt-injection pattern flags and masking of e-mail addresses and phone numbers before text reaches the LLM. |
| `solution/llm.py` | Stdlib REST clients for Gemini (default) and Groq (`LLM_PROVIDER=groq`, tested alternative). Hard per-ticket deadline, retries with backoff, request-rate limiter, Groq token-per-minute pacing, token usage and cost. |
| `solution/metrics.py` | The five metrics exactly as `validation/VALIDATION.md` defines them, plus a nearest-rank percentile and a calibration table. |
| `solution/schema.py` | Validates inputs and predictions with the official validator's own `validate` function. |
| `solution/embeddings.py`, `scripts/retrieval_eval.py` | Embedding experiment, kept for reproducibility. Not used by the pipeline. |

## 4. Policies enforced in code

### 4.1 Visibility

| Condition | `visibility` | `solution` | `technical_solution` |
|---|---|---|---|
| Not solvable by AI, or processing failed | `manual` | null | null |
| Solvable and needs a developer | `technical_restricted` | client-safe text only | root-cause hypothesis and fix steps |
| Solvable, no developer needed | `direct` | the answer | null |

### 4.2 Citations (R3)

A cited ID is kept only if it exists in the knowledge base and appears among the sources retrieved for this ticket. Relevance is the BM25 score divided by the best score of the same source type. An answer whose citations are all dropped is treated as "no known answer": confidence is capped at 0.25 and the ticket is routed for human review.

### 4.3 Unclear tickets (R2)

The chosen policy combines a limited answer with escalation:

- The ticket keeps `solvable_by_ai = true`.
- Confidence is capped at **0.4**.
- The public steps start with "Please send us: …" listing the missing information, and the summary is marked as a possible answer to be confirmed.
- `routing.human_review` is set, so internal staff see the ticket flagged for a person.
- A suggested rewrite is always given.

### 4.4 Confidence (R7)

```
conf = 0.1 + 0.4 * retrieval + 0.25 * best_match_agreement + 0.1 * routing_agreement + 0.15 * clarity
```

| Part | Meaning |
|---|---|
| `retrieval` | 1.0 if the top past ticket shares an error code; otherwise min(BM25 score / 10, 1) × 0.85 |
| `best_match_agreement` | 1.0 if the model's best match is the top BM25 ticket, 0.5 if it is in the top 3, else 0 |
| `routing_agreement` | 1.0 if "needs a developer" agrees with the top past ticket's `resolved_by_role` |
| `clarity` | 1.0 if clear |

Caps and penalties: unclear ≤ 0.4; no known answer ≤ 0.25; LLM failed (rules fallback) ≤ 0.35; ×0.75 when past tickets with the same error code were fixed by a developer in one case and by support/functional in another. Out-of-scope tickets get 0. The parts are saved in `debug.confidence_parts`.

### 4.5 Module and routing rules

- **Module:** an ERP error-code prefix in the ticket text overrides the LLM's module.
- **Developer routing:** if every retrieved past ticket that shares the ticket's error code was resolved by a developer, the ticket is routed to a developer even if the LLM said otherwise. The matched ticket is cited, and its developer steps become the technical fix.

### 4.6 Privacy (R5)

| Layer | Where | What it does |
|---|---|---|
| 1. Knowledge-base split | `kb.py` | Developer-only text and developer steps are moved to private fields. They are not indexed and never used as public text. The LLM sees them only under a "DEVELOPER-ONLY fix" label. |
| 2. Public-text scrub | `privacy.scrub_public_solution` | Removes retrieved developer steps and internal identifiers from `solution` on every ticket. On technical tickets any technical wording replaces the public text with a neutral escalation message. |
| 3. Allow-list view | `privacy.render_view` | Builds each viewer's output from scratch. Reads only `--role`, `--user`, `--assigned-to`. Unknown roles are rejected; blank or mismatched user IDs never count as assigned. |
| 4. Audit | `audit.py` | Every `evaluate` renders all predictions for every unauthorised viewer and counts leaks. |

What each viewer sees:

| Viewer | Normal solution | Developer fix | Extra |
|---|---|---|---|
| `client` | yes (scrubbed) | never | escalation status on technical tickets |
| `support`, `functional` | yes | never | "technical" flag and a non-technical summary, citations, confidence, human-review flag |
| `developer`, not assigned | yes | no | same as support |
| `developer`, assigned (`--user` = `--assigned-to`, non-blank) | yes | yes | everything above |

Ticket text cannot change the viewer's role. Injection text is flagged and the prompt tells the model to ignore it, but access never depends on the model.

## 5. Failure handling, latency and cost

- **Hard deadline:** each LLM request runs in a worker thread with an 11 s request timeout inside a hard **12.5 s** per-ticket budget. Rate-limit waits and retries count against that budget. Queued requests whose ticket has already timed out are cancelled. When the budget runs out, the rules fallback answers.
- **Retries:** HTTP 429/5xx are retried with exponential backoff (or the provider's `retry-after`) while time remains.
- **Rate limit:** client-side request-per-minute limiter (`GEMINI_RPM`, default 12). `WORKERS=1` by default for the free tier.
- **Never skip:** unreadable lines, invalid tickets, analyzer crashes and schema-invalid outputs all produce a `manual` prediction with the same `ticket_id` (or `UNKNOWN-LINE-n`).
- **Tokens and cost:** taken from the provider's usage report; cost = tokens × per-provider price (Gemini 3.1 Flash-Lite: $0.25 / 1M input, $1.50 / 1M output). Tokens billed on a reply that failed parsing are still counted.
- **Latency measurement:** `time.perf_counter()` from receiving the ticket to the final prediction, per ticket, on a Linux laptop calling the Gemini API over the internet with `WORKERS=1`. `evaluate` reports p95 (nearest rank) and the maximum.

## 6. Evaluation

### 6.1 Data sets

| Set | Size | Role |
|---|---|---|
| Practice (`data/tickets/practice_tickets.json`) | 20 | Official metrics. Never indexed. Some prompt and fallback rules were written after looking at its misses (documented in `docs/EXPERIMENTS.md`). |
| Extra (`tests/data/extra_tickets.json`) | 16 | Development set: vague, Hinglish, out-of-scope, injection, no known answer. Used to accept or reject changes. |
| Clarity fixtures (`tests/data/clarity_dev_tickets.json`) | 24 | Four cells: complete/incomplete × KB answer/no KB answer. Used for the clarity study. |
| Held-out (`.agents/tasks/final-hardening/heldout/`, not committed) | 34 | Labelled by a separate agent before any prediction existed, evaluated once on the frozen code, never used for changes. |

### 6.2 Results (Gemini `gemini-3.1-flash-lite`)

| Set | solvability | clarity_f1 | routing_f1 | citation | cost / ticket | p95 | fallbacks | privacy leaks |
|---|---|---|---|---|---|---|---|---|
| **Practice (official `submission/metrics.json`)** | **1.0** | **0.75** | **1.0** | **1.0** | **$0.001** | 5.5 s* | 0 | 0 |
| Extra | 1.0 | 1.0 | 1.0 | 0.9231 | $0.0009 | 5.5–7.2 s | 0 | 0 |
| Clarity fixtures | 0.9583 | 0.8571 | 0.8 | 1.0 | $0.001 | 6.3 s | 0 | 0 |
| Held-out (single run) | 1.0 | 0.7143 | 1.0 | 1.0 | $0.0009 | 5.6 s | 0 | 0 |

\* The run that produced the committed file had p95 5.5 s. The later official re-run on the final code produced a byte-identical `metrics.json` with p95 8.4 s. Practice-set module accuracy: 1.0; held-out: 0.97.

Confidence calibration on practice (solvable tickets): confidence ≥ 0.7 fully correct 6/6, 0.4–0.7 7/8, < 0.4 1/4.

### 6.3 Tests

99 offline unit tests (`env -u PYTHONPATH python3 -m pytest -q` on the development machine). A `conftest.py` guard blocks network access. Coverage includes:

- the five metrics and their special cases,
- every role and injection case for the view,
- developer-text split and secret-term scrubbing,
- fabricated citations,
- invalid, non-object and mistyped LLM replies,
- outages, timeouts, rate limits and the hard deadline,
- malformed input lines, missing fields, BOM/bad bytes, duplicate IDs,
- the leakage guard,
- mocked batches of 100, 1,000 and 10,000 tickets: one output per input, same order, schema-valid, peak traced memory about 0.5 MB, no leftover threads.

## 7. Key decisions

| Decision | Chosen | Rejected (measured) |
|---|---|---|
| Model | Gemini 3.1 Flash-Lite | Gemini 3.5 Flash-Lite (extra clarity 0.8571, p95 up to 14.4 s, quota exhausted); Groq GPT-OSS 120b (extra clarity 0.5455, routing 0.8); Groq GPT-OSS 20b (extra clarity 0.7273, solvability 0.875); Qwen 3.8 27B (output-token limit 1,000/min, JSON failure) |
| Retrieval | BM25 + error-code bonus | Gemini embeddings and a BM25 + embeddings hybrid: identical retrieval hit rate (1.0 practice, 0.9231 extra); a reranker (nothing left to fix, extra dependencies or calls) |
| Clarity | LLM judgement + phrase-rule fallback | A 4-check LLM checklist (extra clarity 0.8571 → 0.6667); an "unclear reason" guard separating missing information from missing KB answers (fixture clarity 0.8571 → 0.8333) |
| Latency vs accuracy | Hard 12.5 s budget, then fallback | No deadline (tickets reached 15.2–15.8 s); 7 s timeout (14 fallbacks, clarity 0.2857) |
| Privacy | Code-level split, scrub, allow-list view and audit | Prompt instructions only |

The full reasoning and every intermediate number are in `docs/EXPERIMENTS.md`.

## 8. Final hardening review (18 Dec)

A bounded review workflow (independent reviewers for functional correctness, privacy, grounding, latency/cost and evaluation integrity) found no critical defects. Verified defects that were fixed, each with a regression test:

- developer fix steps could reach public text on non-technical predictions (the audit could not see it);
- the client view hid the normal solution on technical tickets;
- an answer with no surviving citation kept full confidence;
- non-object or mistyped LLM replies skipped the rules fallback and lost token counts;
- cost prices defaulted to 0 without `.env`; an empty price variable crashed;
- BOM or invalid UTF-8 in the input file broke `predict`; records without `ticket_id` all became `UNKNOWN`;
- whitespace user IDs counted as the assigned developer;
- dates and document numbers were masked as phone numbers; lower-case error codes were not recognised;
- queued LLM requests were still sent after their ticket had timed out.

Not fixed by decision: the false-unclear clarity errors on complete tickets without a KB answer (the only candidate made results worse), and minor items listed in the review's `defects.md`. One recorded observation: in the calibration table, tickets with confidence exactly 0.0 fall outside the "low" bucket.

## 9. Known limitations

- **Clarity is the weakest metric.** The remaining errors are mostly complete tickets for which the knowledge base has no answer; the model then asks for more detail.
- **Free-tier dependency.** Outages, timeouts and the 500-requests-per-day quota push tickets to the rules fallback, which is weaker on routing and module classification.
- **Small, partly self-labelled test sets.** One ticket changes solvability accuracy by 0.05. The extra and fixture labels were written during development; the held-out labels were written by an AI agent, not by support staff.
- **Keyword retrieval.** Heavily paraphrased tickets with no shared words can miss their best source (`T-30011`).

## 10. Reproducing

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env          # set GEMINI_API_KEY and CANDIDATE_NAME
python -m solution index --tickets data/tickets/past_tickets.json
python -m solution evaluate --gold data/tickets/practice_tickets.json --out runs/metrics_check.json
python -m pytest -q
```

Write test runs to `runs/` so `submission/metrics.json` stays the official file.
