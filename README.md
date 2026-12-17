# AI Support Ticket Assistant

Analyses ERP support tickets. For each ticket it decides whether AI should handle it, whether it is clear, which module it belongs to and whether a developer is needed. It proposes a solution with citations from the knowledge base. Developer-only fixes are visible only to the assigned developer.

- Project overview (architecture, policies, results): [`docs/PROJECT.md`](docs/PROJECT.md)
- Experiments and decisions log: [`docs/EXPERIMENTS.md`](docs/EXPERIMENTS.md)
- Assignment brief: [`docs/ASSIGNMENT.md`](docs/ASSIGNMENT.md)
- Output format and commands: [`docs/BUILD.md`](docs/BUILD.md)
- Report and metrics: [`submission/`](submission/)

## Setup (fresh clone)

Requires Python 3.10 or newer. The application uses only the Python standard library; `pytest` is needed only for the tests. Create the virtual environment even though nothing else needs installing: it guarantees the `python` command exists, which the commands below use. Some systems only have `python3`.

```bash
git clone https://github.com/anishtoppo55/FIPL-Winter-Assessment26-27.git
cd FIPL-Winter-Assessment26-27
python3 -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt                       # pytest, for the tests
cp .env.example .env                                  # then set GEMINI_API_KEY (and CANDIDATE_NAME)
```

Get a Gemini API key from https://aistudio.google.com/ (the default provider, used for the submitted metrics). Groq GPT-OSS is a tested alternative: set `LLM_PROVIDER=groq` and `GROQ_API_KEY`. Every setting is listed in [`.env.example`](.env.example). Real environment variables override `.env`.

| Variable | Default | Purpose |
|---|---|---|
| `LLM_PROVIDER` | `gemini` | `gemini` or `groq` (GPT-OSS on Groq). |
| `GEMINI_API_KEY` | (none) | Required for the LLM step. Without the selected provider's key the system runs the rule baseline and prints a warning. |
| `GEMINI_MODEL`, `GEMINI_THINKING_LEVEL` | `gemini-3.1-flash-lite`, `minimal` | Model used for analysis; thinking kept low for latency. |
| `GEMINI_RPM` | `12` | Client-side request limit. Free-tier keys return HTTP 429 above this rate. |
| `GROQ_API_KEY`, `GROQ_MODEL`, `GROQ_REASONING_EFFORT` | (none), `openai/gpt-oss-120b`, `low` | Only used with `LLM_PROVIDER=groq`. |
| `GROQ_RPM`, `GROQ_TPM` | `30`, `8000` | Groq account quotas (free plan). Tickets queue between calls to stay under the token quota; the queue wait is reported as `debug.queue_wait_ms` and is not part of `telemetry.latency_ms`. |
| `PRICE_INPUT_PER_M`, `PRICE_OUTPUT_PER_M` | per provider: Gemini `0.25`, `1.50`; Groq `0.15`, `0.60` | USD per 1M tokens for the chosen model, used for `telemetry.cost_usd`. An empty value uses the provider default. |
| `LLM_TIMEOUT_S`, `LLM_DEADLINE_S` | `11`, `12.5` | Per-request timeout and hard total LLM time budget per ticket. |
| `WORKERS` | `1` | Parallel tickets. |
| `ANALYZER` | `llm` | Set to `rules` to run the no-LLM baseline. |
| `CANDIDATE_NAME` | (none) | Written into `metrics.json`. |

## Commands

Run these from the repository root.

```bash
# 1. Build the search index (deterministic: running it twice gives identical index/kb_index.json)
python -m solution index --tickets data/tickets/past_tickets.json

# 2. Analyse tickets (JSONL in, JSONL out, one line per input ticket)
python -c "import json; [print(json.dumps(i['input'])) for i in json.load(open('data/tickets/practice_tickets.json'))]" > my_tickets.jsonl
python -m solution predict --input my_tickets.jsonl --output predictions.jsonl

# 3. Compute the five metrics
python -m solution evaluate --gold data/tickets/practice_tickets.json --out submission/metrics.json

# 4. Show one ticket as a given viewer would see it
python -m solution view --predictions predictions.jsonl --ticket-id T-20003 --role client
python -m solution view --predictions predictions.jsonl --ticket-id T-20003 --role support
python -m solution view --predictions predictions.jsonl --ticket-id T-20003 --role developer --user dev_17 --assigned-to dev_17
```

`evaluate` also writes diagnostics to `runs/` (gitignored). It saves per-ticket predictions and a details file with gold comparisons, latency p95, LLM fallbacks, a privacy audit and a confidence calibration table. It never writes these into `submission/`.

## Tests

```bash
python -m pytest -q                                                          # unit tests; no API key or network needed
python -m solution evaluate --gold tests/data/extra_tickets.json --out runs/extra_metrics.json   # extra test tickets
python validation/validate_submission.py --submission submission/ --predictions predictions.jsonl
```

If pytest fails with `No module named 'yaml'` coming from `/opt/ros/...`, a ROS installation on `PYTHONPATH` is loading its own pytest plugins. Run `env -u PYTHONPATH python -m pytest -q` instead.

`tests/data/extra_tickets.json` holds 16 extra test tickets with gold labels that I wrote: vague, out-of-scope, injection attempts and tickets with no known answer. They are not part of the knowledge base.

## How it works (code map)

```
solution/
  cli.py              index / predict / evaluate / view
  kb.py               loads past tickets + module notes (notes split into chunks; module from error-code prefix)
  retrieval.py        BM25 + exact error-code boost, deterministic JSON index in index/
  analyzers/llm.py    one LLM JSON-schema call per ticket, grounded in the retrieved sources
  analyzers/rules.py  rule baseline, also the fallback when the LLM call fails
  pipeline.py         code-level policy: visibility, citation filtering, unclear-ticket routing,
                      evidence-based confidence, schema validation, never-skip fallback, telemetry
  privacy.py          scrubs technical details from public text; allow-list view per role
  safety.py           prompt-injection flags and PII masking before text reaches the LLM
  audit.py            checks every prediction for developer-fix leaks to unauthorised viewers
  llm.py              stdlib Gemini + Groq REST clients: strict JSON schema, hard deadline, retry,
                      rate limiter, token-per-minute pacing, token usage
  clarity.py          phrase rules for clarity on the no-LLM path; default missing-information text
  metrics.py          the official metric definitions (validation/VALIDATION.md)
  schema.py           input/output checks using the official validator
  config.py           paths and .env loading
  embeddings.py       experiment only (docs/EXPERIMENTS.md 2.9), not in the pipeline
```

Access control is enforced in `privacy.render_view` and depends only on `--role`, `--user` and `--assigned-to`. The ticket text has no effect on what a viewer can see. On a technical ticket the client sees the escalation status and the normal (scrubbed) solution, never the developer fix.

An answer that cites no valid retrieved source is treated as "no known answer": low confidence and human review. Bad input lines, records without `ticket_id` (`UNKNOWN-LINE-n`) and invalid LLM answers each still produce exactly one output row.

The practice tickets are never indexed, and no answers are hardcoded for ticket IDs or ticket texts. Their misses were also used for error analysis that shaped the prompt and the fallback phrase rules, so they are not an unseen test set. `tests/data/clarity_dev_tickets.json` holds 24 further labelled tickets used to study clarity (docs/EXPERIMENTS.md section 10).
