"""Load the knowledge base (past tickets + module notes) into uniform documents.

A document is the unit of retrieval. Past tickets are one document each.
Module notes are split into one document per paragraph/bullet, because the notes
mix relevant fixes with unrelated office details; whole-note matching would be noisy.
Every chunk keeps the note's citable ID (e.g. MOD-FINANCE).
"""
import json
import re
from pathlib import Path

from solution.config import MODULES

# Error-code prefix -> module. Used because the portal `module` field is unreliable.
CODE_PREFIX_MODULE = {
    "FIN": "finance",
    "INV": "inventory",
    "SAL": "sales",
    "PRC": "procurement",
    "HR": "hr_payroll",
}

ERROR_CODE_RE = re.compile(r"\b([A-Z]{2,4}(?:-[A-Z]{2,6})?-\d{3})\b")


def extract_error_codes(text: str) -> list[str]:
    return sorted(set(ERROR_CODE_RE.findall((text or "").upper())))


def module_from_codes(codes: list[str]) -> str | None:
    for code in codes:
        mod = CODE_PREFIX_MODULE.get(code.split("-")[0])
        if mod:
            return mod
    return None


DEV_MARKER = re.compile(r"assigned developer only:", re.I)
# Internal identifiers that appear in developer fixes: TABLE_NAMES, service-names-like-this, hotfix IDs.
INTERNAL_ID_RE = re.compile(r"\b[A-Z][A-Z0-9]*(?:_[A-Z0-9]+)+\b|\b[a-z0-9]+(?:-[a-z0-9]+){1,}\b|\bHF-[\w.-]+\b")


def split_solution(solution: str) -> tuple[str, str]:
    """Split a past solution into (public part, developer-only part).
    Everything after the 'Assigned developer only:' marker is treated as developer-only (fail closed)."""
    m = DEV_MARKER.search(solution or "")
    if not m:
        return (solution or "").strip(), ""
    return solution[:m.start()].strip(), solution[m.end():].strip()


def secret_terms(*texts: str) -> list[str]:
    """Internal identifiers from developer-only text. Error codes are public, so they are excluded."""
    codes = {c.lower() for t in texts for c in extract_error_codes(t)}
    terms = {m.group(0) for t in texts for m in INTERNAL_ID_RE.finditer(t or "")}
    return sorted(t for t in terms if t.lower() not in codes and (("_" in t) or t.count("-") >= 1) and len(t) >= 6)


def ticket_text(t: dict) -> str:
    parts = [t.get("subject") or "", t.get("description") or "", t.get("attachments_text") or ""]
    return "\n".join(p for p in parts if p)


def load_past_tickets(path: Path) -> list[dict]:
    tickets = json.loads(Path(path).read_text(encoding="utf-8"))
    docs = []
    for t in tickets:
        codes = sorted(set(t.get("error_codes") or []) | set(extract_error_codes(ticket_text(t))))
        portal = t.get("module") if t.get("module") in MODULES + ["other"] else None
        public, dev_fix = split_solution(t.get("solution") or "")
        steps = list(t.get("resolution_steps") or [])
        is_dev = t.get("resolved_by_role") == "developer"
        docs.append({
            "doc_id": t["ticket_id"],
            "source_id": t["ticket_id"],
            "source_type": "ticket",
            # Error-code prefix beats the client-chosen portal module, which can be wrong.
            "module": module_from_codes(codes) or portal,
            # Searchable text: developer-only fix text is never indexed.
            "text": "\n".join([
                ticket_text(t), t.get("root_cause") or "", public,
                "" if is_dev else " ".join(steps), " ".join(t.get("config_keys") or []),
            ]),
            "error_codes": codes,
            "config_keys": sorted(t.get("config_keys") or []),
            "resolved_by_role": t.get("resolved_by_role"),
            "subject": t.get("subject") or "",
            "root_cause": t.get("root_cause") or "",
            "solution": public,
            "developer_fix": dev_fix,
            # For developer tickets the resolution steps are the developer fix, so they are private too.
            "resolution_steps": [] if is_dev else steps,
            "developer_steps": steps if is_dev else [],
            "secret_terms": secret_terms(dev_fix, *(steps if is_dev else [])),
        })
    return docs


def load_module_notes(modules_dir: Path) -> list[dict]:
    docs = []
    for mod in MODULES:
        path = Path(modules_dir) / f"{mod}.txt"
        if not path.exists():
            continue
        note_id = f"MOD-{mod.upper()}"
        chunks = [c.strip(" -\t") for c in re.split(r"\n\s*\n|\n(?=\s*- )", path.read_text(encoding="utf-8"))]
        for i, chunk in enumerate(c for c in chunks if len(c.split()) >= 4):
            docs.append({
                "doc_id": f"{note_id}#{i}",
                "source_id": note_id,
                "source_type": "module_note",
                "module": mod,
                "text": chunk,
                "error_codes": extract_error_codes(chunk),
                "config_keys": [],
                "resolved_by_role": None,
                "secret_terms": [],
            })
    return docs


def valid_source_ids(docs: list[dict]) -> set[str]:
    return {d["source_id"] for d in docs}
