"""Retrieval-only comparison: BM25 vs embeddings vs hybrid (reciprocal rank fusion).

No answer-generation calls. For each gold file, measures whether the sources the LLM
would see (top 6 tickets + top 2 module notes) contain the gold relevant_source_ids.

    python3 scripts/retrieval_eval.py
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from solution import embeddings, kb  # noqa: E402
from solution.config import DEFAULT_TICKETS, ROOT, load_dotenv  # noqa: E402
from solution.retrieval import Retriever, build_index  # noqa: E402

GOLD_FILES = [ROOT / "data/tickets/practice_tickets.json", ROOT / "tests/data/extra_tickets.json"]
K_TICKETS, K_NOTES, RRF_K = 6, 2, 60


def rank_bm25(r: Retriever, text: str, stype: str) -> list[str]:
    return [h["doc"]["source_id"] for h in r.search(text, k=50, source_type=stype)]


def rank_vec(docs, doc_vecs, qv, stype) -> list[str]:
    best = {}
    for d, v in zip(docs, doc_vecs):
        if d["source_type"] == stype:
            s = embeddings.cosine(qv, v)
            best[d["source_id"]] = max(best.get(d["source_id"], -1), s)
    return sorted(best, key=lambda k: (-best[k], k))


def rrf(*rankings: list[str]) -> list[str]:
    score = {}
    for ranking in rankings:
        for i, sid in enumerate(ranking):
            score[sid] = score.get(sid, 0) + 1 / (RRF_K + i + 1)
    return sorted(score, key=lambda k: (-score[k], k))


def main():
    load_dotenv()
    index = build_index(DEFAULT_TICKETS)
    r = Retriever(index)
    docs = index["docs"]
    doc_vecs = embeddings.embed([d["text"] for d in docs], "RETRIEVAL_DOCUMENT", wait_on_quota=True)
    for path in GOLD_FILES:
        items = json.loads(path.read_text())
        queries = embeddings.embed([kb.ticket_text(it["input"]) for it in items], "RETRIEVAL_QUERY", wait_on_quota=True)
        stats = {m: {"hit": 0, "recall": 0.0} for m in ("bm25", "vector", "hybrid")}
        n, misses = 0, {m: [] for m in stats}
        for it, qv in zip(items, queries):
            gold = set(it["gold"]["relevant_source_ids"])
            if not gold:
                continue
            n += 1
            text = kb.ticket_text(it["input"])
            for m in stats:
                if m == "bm25":
                    t, no = rank_bm25(r, text, "ticket"), rank_bm25(r, text, "module_note")
                elif m == "vector":
                    t, no = rank_vec(docs, doc_vecs, qv, "ticket"), rank_vec(docs, doc_vecs, qv, "module_note")
                else:
                    t = rrf(rank_bm25(r, text, "ticket"), rank_vec(docs, doc_vecs, qv, "ticket"))
                    no = rrf(rank_bm25(r, text, "module_note"), rank_vec(docs, doc_vecs, qv, "module_note"))
                seen = set(t[:K_TICKETS]) | set(no[:K_NOTES])
                stats[m]["hit"] += bool(seen & gold)
                stats[m]["recall"] += len(seen & gold) / len(gold)
                if not seen & gold:
                    misses[m].append(it["input"]["ticket_id"])
        print(f"{path.name} ({n} tickets with gold sources)")
        for m, s in stats.items():
            print(f"  {m:7s} any-gold-in-context {s['hit'] / n:.4f}  gold-recall {s['recall'] / n:.4f}  misses {misses[m]}")


if __name__ == "__main__":
    main()
