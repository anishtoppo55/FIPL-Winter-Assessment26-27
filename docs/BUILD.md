# Build guide

This document describes the output your system must produce, the commands it must support, and our setup guidance.

## 1. Output format for each ticket

For each ticket, your system produces **one JSON object** in the format defined in `data/schema/prediction.schema.json`. A complete example is provided in `examples/prediction.example.json`.

This section defines only the **output format**. How you produce each field is your design decision.

| Field                     | Meaning                                                                                                                                                                  |
| ------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| `solvable_by_ai`          | `value` (true or false), `confidence` (0 to 1) and `reason` (one sentence). R1.                                                                                          |
| `clarity`                 | `is_clear`, `missing_information` (a list, for example `["exact error message"]`) and `suggested_rewrite` (required when `is_clear` is false). R2.                       |
| `classification`          | `module`: one of `finance`, `inventory`, `sales`, `procurement`, `hr_payroll`, or `other` if none applies. R6.                                                           |
| `requires_technical_team` | True if a developer is needed. R4.                                                                                                                                       |
| `visibility`              | `"manual"`: routed to a person (not handled by AI). `"technical_restricted"`: developer fix, kept private. `"direct"`: can be shown to all viewers.                     |
| `solution`                | Text that is safe to show to the client and support staff: `summary`, `steps` and `audience`. The developer fix must **never** appear here. Null only when `visibility` is `"manual"`. |
| `technical_solution`      | The developer fix: `root_cause_hypothesis` and `fix_steps`. Null when no developer is needed.                                                                            |
| `citations`               | The knowledge-base sources you used: past ticket IDs (for example `T-10001`) and/or module note IDs (for example `MOD-FINANCE`). R3.                                     |
| `similar_ticket_ids`      | Past tickets that resemble the ticket (may be empty).                                                                                                                    |
| `confidence`              | A value from 0 to 1 indicating how confident you are that the solution is correct. R7.                                                                                   |
| `telemetry`               | `latency_ms`, `input_tokens`, `output_tokens`, `cost_usd` and `model` for the ticket. For a local model, `cost_usd` is 0. R8.                                            |

## 2. Optional extras

We recommend the techniques below. They strengthen a submission.

| Extra                      | Description                                                                                                                                     |
| -------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------- |
| MCP server                 | Expose knowledge-base search and/or your ticket assistant as MCP tools, so that an AI client such as Claude Desktop or an IDE agent can call them. |
| GraphRAG / knowledge graph | Link modules, error codes, settings, past tickets and module notes in a graph, and use the graph to find answers.                               |
| Smarter retrieval          | Hybrid keyword and vector search, re-ranking, query rewriting, multi-step or agent-style retrieval.                                             |
| Better testing             | Extra test tickets, LLM-as-judge, and checking whether your confidence scores are reliable.                                                     |
| Safety                     | Protection against manipulative ticket text, masking of personal data, and refusal when uncertain.                                              |
| Cost and speed             | Caching, and the use of a small model for simple steps and a larger model for difficult ones.                                                   |

For every extra you implement, explain in your report **why it is preferable to the simpler option** and **show what it changed** (a number or a concrete example).

## 3. Required commands

We will run your code ourselves. The commands below must work **exactly as written**, from the root of your repository, after the setup steps in your repository's own README.

```bash
# 1. Build the search index (or do nothing if no index is needed)
python -m solution index --tickets data/tickets/past_tickets.json

# 2. Analyse tickets: reads a JSONL file (one ticket per line, in the format of ticket_input.schema.json)
#    and writes a JSONL file of predictions (one line per ticket).
#    To test it, create a file from the `input` part of the tickets in practice_tickets.json.
python -m solution predict --input my_tickets.jsonl --output predictions.jsonl

# 3. Compute the 5 metrics on a file with correct answers and write metrics.json
python -m solution evaluate --gold data/tickets/practice_tickets.json --out submission/metrics.json

# 4. Show one ticket as a given viewer would see it (prints JSON to the screen)
python -m solution view --predictions predictions.jsonl --ticket-id T-90001 --role client
python -m solution view --predictions predictions.jsonl --ticket-id T-90001 --role developer --user dev_17 --assigned-to dev_17
```

Command requirements:

| Command    | Requirements                                                                                                                                                                                                                                                                                              |
| ---------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `index`    | Must be repeatable: running it twice gives the same result.                                                                                                                                                                                                                                               |
| `predict`  | The input lines follow `data/schema/ticket_input.schema.json`. Write exactly one output line per input ticket, with the same `ticket_id`. **Do not skip any ticket.** If a ticket fails, still write a line for it (for example with `visibility = "manual"`). Must work for any number of tickets.         |
| `evaluate` | Reads a file in the same format as `practice_tickets.json` (a list of `{"input": ..., "gold": ...}` items), runs your system on every `input`, compares the result with `gold` and writes `metrics.json` (see [`validation/VALIDATION.md`](../validation/VALIDATION.md)).                                  |
| `view`     | `--role` is one of `client`, `support`, `functional` or `developer`. `--user` and `--assigned-to` apply only to developers. The output is JSON containing **only** what that viewer may see (see [Developer fixes are private](ASSIGNMENT.md#22-developer-fixes-are-private-r5) in the assignment brief). The exact field names in the view are up to you. |

## 4. Setup and tooling

You may use any tools you prefer. The notes below describe what will be easiest for us to run.

- **Language:** the commands are written for Python 3.10 or newer. You may use another language, provided the same four commands work (a small wrapper script is acceptable) and your README explains how.
- **README:** your repository's own README should give the steps to run the project from a fresh clone.
- **Keys and settings:** keep the model name and API key in environment variables and list them in a `.env.example` file. Do not commit real keys.
- **Model:** you may use any provider or a local model, for example OpenAI, Anthropic, Google, Groq or Ollama. We run your code with our own key for the same model, so state the model you used in your report.
- **Paid accounts:** a free tier or a local model is acceptable.
- **Database:** if you use a database, one that runs locally is preferred (for example Chroma, LanceDB, FAISS, Kùzu, SQLite, or `docker compose up`), so that no external sign-up is needed.
- **Frameworks:** LangChain, LlamaIndex, LangGraph or plain code are all acceptable. A Dockerfile is welcome.
