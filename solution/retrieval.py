"""Keyword retrieval: a small BM25 implementation plus an exact error-code boost.

Pure Python so the index is deterministic and needs no downloads. Phase 2 adds
vector search on top of this.
"""
import json
import math
import re
from collections import Counter
from pathlib import Path

from solution import kb
from solution.config import INDEX_FILE, MODULES_DIR

STOPWORDS = set("""a an the and or but if of to in on at for from by with is are was were be been it its this that
these those i we you they he she our my your their me us them pls please can cannot not no yes do does did done
have has had will would should could just so as again any some all also there here what when which who how""".split())

TOKEN_RE = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*")

INDEX_VERSION = 2  # 2: developer-only text split out of searchable/public fields
K1, B = 1.5, 0.75
ERROR_CODE_BOOST = 8.0


def tokenize(text: str) -> list[str]:
    tokens = []
    for tok in TOKEN_RE.findall((text or "").lower()):
        if "-" in tok:  # keep "fin-ap-217" whole and also its parts
            tokens.append(tok)
            tokens.extend(p for p in tok.split("-") if p not in STOPWORDS)
        elif tok not in STOPWORDS and len(tok) > 1:
            tokens.append(tok)
    return tokens


def build_index(tickets_path: Path, modules_dir: Path = MODULES_DIR) -> dict:
    docs = kb.load_past_tickets(tickets_path) + kb.load_module_notes(modules_dir)
    docs.sort(key=lambda d: d["doc_id"])
    for d in docs:
        d["tokens"] = tokenize(d["text"])
    df = Counter(t for d in docs for t in set(d["tokens"]))
    return {
        "version": INDEX_VERSION,
        "n_docs": len(docs),
        "avgdl": sum(len(d["tokens"]) for d in docs) / max(len(docs), 1),
        "df": dict(sorted(df.items())),
        "docs": docs,
    }


def save_index(index: dict, path: Path = INDEX_FILE) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    # sort_keys + no timestamps => running `index` twice gives byte-identical output.
    path.write_text(json.dumps(index, sort_keys=True, ensure_ascii=False, indent=1), encoding="utf-8")


def load_index(path: Path = INDEX_FILE) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


class Retriever:
    def __init__(self, index: dict):
        self.docs = index["docs"]
        self.df = index["df"]
        self.n = index["n_docs"]
        self.avgdl = index["avgdl"]
        self.tf = [Counter(d["tokens"]) for d in self.docs]
        self.valid_ids = kb.valid_source_ids(self.docs)

    def _idf(self, term: str) -> float:
        df = self.df.get(term, 0)
        return math.log(1 + (self.n - df + 0.5) / (df + 0.5))

    def search(self, text: str, k: int = 5, source_type: str | None = None) -> list[dict]:
        """Return top-k *sources* (chunks merged by source_id, best chunk wins)."""
        q_terms = set(tokenize(text))
        q_codes = set(kb.extract_error_codes(text))
        best: dict[str, dict] = {}
        for doc, tf in zip(self.docs, self.tf):
            if source_type and doc["source_type"] != source_type:
                continue
            dl = len(doc["tokens"])
            score = 0.0
            for term in q_terms:
                f = tf.get(term)
                if f:
                    score += self._idf(term) * f * (K1 + 1) / (f + K1 * (1 - B + B * dl / self.avgdl))
            code_hits = sorted(q_codes & set(doc["error_codes"]))
            score += ERROR_CODE_BOOST * len(code_hits)
            if score <= 0:
                continue
            sid = doc["source_id"]
            if sid not in best or score > best[sid]["score"]:
                best[sid] = {"doc": doc, "score": round(score, 6), "code_hits": code_hits}
        # Tie-break on ID so results are deterministic.
        return sorted(best.values(), key=lambda h: (-h["score"], h["doc"]["source_id"]))[:k]
