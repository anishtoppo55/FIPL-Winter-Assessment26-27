"""Gemini text embeddings (stdlib REST) and cosine similarity.

Documents are embedded once by `index` and stored in the JSON index; each new ticket
needs one small query-embedding call. Vectors are rounded so the index file is
byte-identical across runs.
"""
import json
import math
import os
import re
import time
import urllib.error
import urllib.request

URL = "https://generativelanguage.googleapis.com/v1beta/models/{model}:batchEmbedContents"
BATCH = 20
DECIMALS = 6


class EmbeddingError(RuntimeError):
    pass


def model_name() -> str:
    return os.environ.get("EMBEDDING_MODEL", "gemini-embedding-001")


def dims() -> int:
    return int(os.environ.get("EMBEDDING_DIMS", "768"))


def available() -> bool:
    return os.environ.get("EMBEDDINGS", "on") != "off" and bool(os.environ.get("GEMINI_API_KEY"))


def _normalise(v: list[float]) -> list[float]:
    n = math.sqrt(sum(x * x for x in v)) or 1.0
    return [round(x / n, DECIMALS) for x in v]


def _retry_delay(err: urllib.error.HTTPError) -> float:
    try:
        m = re.search(r'"retryDelay":\s*"(\d+(?:\.\d+)?)s"', err.read().decode("utf-8", "ignore"))
        return float(m.group(1)) + 1 if m else 20.0
    except Exception:
        return 20.0


def embed(texts: list[str], task: str, timeout_s: float = 10.0, wait_on_quota: bool = False) -> list[list[float]]:
    """task: RETRIEVAL_DOCUMENT for the knowledge base, RETRIEVAL_QUERY for tickets.
    wait_on_quota: sleep and retry on HTTP 429 (used by `index`, never on the per-ticket path)."""
    key = os.environ.get("GEMINI_API_KEY", "")
    if not key:
        raise EmbeddingError("GEMINI_API_KEY is not set")
    model = model_name()
    out = []
    for i in range(0, len(texts), BATCH):
        body = {"requests": [{"model": f"models/{model}", "content": {"parts": [{"text": t[:8000]}]},
                              "taskType": task, "outputDimensionality": dims()} for t in texts[i:i + BATCH]]}
        req = urllib.request.Request(URL.format(model=model), data=json.dumps(body).encode(), method="POST",
                                     headers={"x-goog-api-key": key, "Content-Type": "application/json"})
        for attempt in range(8):
            try:
                with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                    data = json.load(resp)
                break
            except urllib.error.HTTPError as e:
                if e.code in (429, 503) and wait_on_quota and attempt < 7:
                    time.sleep(_retry_delay(e))
                    continue
                raise EmbeddingError(f"embedding request failed: HTTP {e.code}") from e
            except (urllib.error.URLError, TimeoutError, OSError) as e:
                raise EmbeddingError(f"embedding request failed: {type(e).__name__}") from e
        out.extend(_normalise(e["values"]) for e in data["embeddings"])
    return out


def cosine(a: list[float], b: list[float]) -> float:
    return sum(x * y for x, y in zip(a, b))  # vectors are unit length
