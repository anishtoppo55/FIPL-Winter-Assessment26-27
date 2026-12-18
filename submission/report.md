---
candidate_name: "Anish Deep Toppo"
github_repo: "https://github.com/anishtoppo55/FIPL-Winter-Assessment26-27.git"
llm_models: [Google gemini-3.1-flash-lite, thinking minimal, for faster respones]                # provider, model and purpose, e.g. ["OpenAI gpt-x (solutions)"]. Use ["none"] if no LLM is used.
embedding_model: "None, increased latency without any improvement"           # e.g. "bge-small-en". Use "none" if none is used.
retrieval: "BM25 + exact error-code bonus, top 6 tickets + top 2 note chunks"                 # one line, e.g. "BM25 + vector search, top 5"
storage: [JSON index file (index/kb_index.json)]                   # e.g. ["LanceDB"] or ["JSON files"]
extensions_built: [safety,better_testing]          # optional extras built, from: mcp, graphrag, smarter_retrieval, better_testing, safety, cost_speed
avg_cost_usd_per_ticket: 0.001  # must equal the value in metrics.json
p95_latency_seconds: 5.6      # 95% of tickets complete within this many seconds
---



# Report

## 1. Summary
This project implements an **AI-powered ERP support-ticket assistant** using
Gemini 3.1 Flash-Lite and BM25 retrieval with error-code boosting. It provides
ticket classification, clarity assessment, evidence-backed solutions, secure
developer routing, confidence scoring, and rule-based fallbacks. On the official
practice dataset, it achieved **100% solvability accuracy, 75% clarity F1,
100% routing F1 and citation hit rate**, with **8.4-second p95 latency**,
**$0.001 average cost per ticket**, and **99 passing tests**.

## 2. Architecture


```mermaid
flowchart LR
    A(["Incoming<br/>Ticket"])

    B["**Preprocessing**<br/>──────────<br/>Input Validation<br/>PII Masking<br/>Injection Detection"]

    C["**Knowledge Retrieval**<br/>──────────<br/>BM25 Search<br/>Error-Code Boosting<br/>Top-K Evidence"]

    D["**AI Analysis**<br/>──────────<br/>Gemini 3.1 Flash-Lite<br/>Structured JSON<br/>Rules Fallback"]

    E["**Policy Engine**<br/>──────────<br/>Classification & Routing<br/>Citation Verification<br/>Confidence Scoring<br/>Privacy & Validation"]

    F(["JSON<br/>Prediction"])

    K[("Past Tickets<br/>& Module Notes")]
    T["Latency · Tokens · Cost"]
    R{"RBAC"}
    U["Public Solution"]
    V["Public + Technical<br/>Solution"]

    A --> B --> C --> D --> E --> F
    K --> C
    D -.-> T
    F --> R
    R -->|Other Viewers| U
    R -->|Assigned Developer| V

    classDef input fill:#DBEAFE,stroke:#2563EB,color:#1E3A8A
    classDef retrieval fill:#E0E7FF,stroke:#4F46E5,color:#312E81
    classDef ai fill:#F3E8FF,stroke:#9333EA,color:#581C87
    classDef policy fill:#FEF3C7,stroke:#D97706,color:#78350F
    classDef output fill:#DCFCE7,stroke:#16A34A,color:#14532D
    classDef telemetry fill:#F1F5F9,stroke:#64748B,color:#334155

    class A,B input
    class C,K retrieval
    class D ai
    class E policy
    class F,R,U,V output
    class T telemetry
```

## 3. How it decides
- **R1: Can AI handle the ticket?**  
  The LLM evaluates the nature and scope of the ticket. ERP-related problems are classified as AI-solvable, even if the knowledge base lacks a documented solution. Requests involving training, new features, data migration, licensing, pricing, or external hardware are routed for manual handling. A rule-based classifier acts as a fallback if the LLM fails.

- **R2: Is the ticket clear?**  
  The LLM determines whether sufficient information is available to identify a specific solution without further clarification. If unclear, the system identifies missing information, suggests a rewritten ticket, caps confidence at 0.4, and flags it for human review.

- **R4: Does it need a developer?**  
  The LLM evaluates retrieved historical tickets, their resolutions, and the roles that resolved them. A deterministic rule overrides the LLM's decision if all retrieved historical tickets sharing the same error code required a developer.

- **R5: Who sees what?**  
  Clients receive client-safe solutions, while support staff, functional teams, and unassigned developers receive additional metadata but not restricted fixes. Privacy is enforced at three code levels:

  - `kb.py`: Separates developer-only content from public knowledge.
  - `privacy.scrub_public_solution()`: Removes restricted technical information from public responses.
  - `privacy.render_view()`: Reveals technical fixes only when `role == developer` and the non-empty user ID matches the assigned developer's ID.

  Access decisions depend exclusively on CLI parameters rather than ticket content or LLM instructions. Therefore, prompt injection cannot override view permissions. This enforces view-level authorization, not independent user authentication.

## 4. Finding the right sources
The system uses BM25 with exact error-code boosting to retrieve relevant
historical tickets and module notes.

- BM25 ranks documents based on term frequency, inverse document frequency,
  and document length normalization (`k1 = 1.5`, `b = 0.75`).
- A bonus score of 8 is added for each matching ERP error code.
- Module notes are divided into smaller paragraph-level and bullet-level chunks.
- The top 6 past tickets and top 2 module-note chunks are passed to the LLM.

**Alternative approaches tested:**

| Approach | Practice Hit Rate | Extra Dataset Hit Rate |
|---|---:|---:|
| BM25 + Error-code boosting | 100% | 92.31% |
| Gemini Embeddings | 100% | 92.31% |
| Hybrid Retrieval | 100% | 92.31% |

**Why BM25?**

Simple keyword matching overlooks term importance, while exact error-code
matching cannot effectively handle tickets without error codes. Gemini
embeddings and hybrid retrieval were tested to capture semantic similarities
but showed no improvement. BM25 was therefore selected for its equivalent
retrieval performance, lower complexity, reduced latency, deterministic
behaviour, and independence from external APIs.

## 5. Techniques and why
| Technique | Simpler option | Why I chose it | Evidence |
|---|---|---|---|
| BM25 + error-code boosting | Keyword matching or embeddings | Accurate retrieval without external API dependency | 100% practice and 92.31% extra dataset retrieval hit rate; embeddings showed no improvement |
| LLM-based ticket analysis | Rule-based classification | Better contextual understanding of solvability, clarity, and routing | Practice clarity F1: 0.75 vs 0.0 for rules baseline |
| Deterministic developer-routing override | LLM-only routing | Prevents incorrect routing when historical error-code evidence requires a developer | Routing F1: 1.0 on practice and held-out datasets |
| Code-level privacy enforcement | Prompt-based restrictions | Prevents ticket instructions from overriding developer-only view permissions | Zero privacy leaks across all four evaluated datasets |
| Hard deadline with rule-based fallback | Unlimited LLM waiting or retries | Maintains responsiveness during API failures and timeouts | Practice p95 latency: 5.5s; without deadline, individual tickets reached 15.8s |
## 6. Results
| Metric | Value on practice_tickets |
|---|---:|
| solvability_accuracy | 1.0 |
| clarity_f1 | 0.75 |
| technical_routing_f1 | 1.0 |
| citation_hit_rate | 1.0 |
| avg_cost_usd_per_ticket | 0.001 |

**Error Analysis:**

- **T-20018:** A financial statement omitted a posted bill (FIN-STMT-733).
  The system incorrectly classified the ticket as unclear and requested
  customer details, bill number, and date range. Clarity should be assessed
  independently of the availability of a documented solution.

- **T-20019:** The reported store inventory was 63, while shelf quantities
  totalled 59. Despite the clearly stated discrepancy, the system requested
  store, product, and pending movement details. Distinguishing a clearly
  described symptom from missing diagnostic information could prevent this.

- **T-20020:** Cancelling a half-day leave incorrectly reduced the leave
  balance again. The system requested employee ID, leave date, and balances.
  Differentiating information needed to understand the problem from
  information needed to resolve it could improve classification.

All three tickets lacked documented solutions and received a confidence
score of 0.25. A clarity guard was tested but reverted because it reduced
development-set clarity F1 from 0.8571 to 0.8333.

**Additional testing:** 16 extra tickets, 24 clarity-specific development
fixtures, and 34 independently AI-labelled held-out tickets were evaluated.

## 7. Limitations and next steps
**Limitations:**

- Clarity remains the weakest metric (practice F1: 0.75; held-out F1: 0.7143).
  Missing knowledge-base answers cause false-unclear predictions, while vague
  tickets with error codes cause false-clear predictions.
- False-clear predictions can receive confidence scores of 1.0.
- Out-of-scope requests sometimes receive incorrect module labels.
- BM25 and embeddings miss heavily paraphrased tickets.
- API outages and quotas trigger a less accurate fallback.

**With one more week:**

- Improve clarity assessment and confidence calibration.
- Enforce `other` module classification for out-of-scope requests.
- Explore query expansion and strengthen fallback rules.
- Evaluate using larger datasets labelled by ERP support professionals.

**Assumptions:**

- Solvability depends on request scope rather than answer availability.
- Missing identifiers alone do not imply ambiguity.
- Unclear tickets receive tentative solutions and human-review escalation.
- CLI role and identity parameters are trusted.