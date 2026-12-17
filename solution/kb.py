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
    return sorted(set(ERROR_CODE_RE.findall(text or "")))


def module_from_codes(codes: list[str]) -> str | None:
    for code in codes:
        mod = CODE_PREFIX_MODULE.get(code.split("-")[0])
        if mod:
            return mod
    return None


def ticket_text(t: dict) -> str:
    parts = [t.get("subject") or "", t.get("description") or "", t.get("attachments_text") or ""]
    return "\n".join(p for p in parts if p)


def load_past_tickets(path: Path) -> list[dict]:
    tickets = json.loads(Path(path).read_text(encoding="utf-8"))
    docs = []
    for t in tickets:
        codes = sorted(set(t.get("error_codes") or []) | set(extract_error_codes(ticket_text(t))))
        portal = t.get("module") if t.get("module") in MODULES + ["other"] else None
        docs.append({
            "doc_id": t["ticket_id"],
            "source_id": t["ticket_id"],
            "source_type": "ticket",
            # Error-code prefix beats the client-chosen portal module, which can be wrong.
            "module": module_from_codes(codes) or portal,
            "text": "\n".join([
                ticket_text(t), t.get("root_cause") or "", t.get("solution") or "",
                " ".join(t.get("resolution_steps") or []), " ".join(t.get("config_keys") or []),
            ]),
            "error_codes": codes,
            "config_keys": sorted(t.get("config_keys") or []),
            "resolved_by_role": t.get("resolved_by_role"),
            "subject": t.get("subject") or "",
            "root_cause": t.get("root_cause") or "",
            "solution": t.get("solution") or "",
            "resolution_steps": list(t.get("resolution_steps") or []),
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
            })
    return docs


def valid_source_ids(docs: list[dict]) -> set[str]:
    return {d["source_id"] for d in docs}
