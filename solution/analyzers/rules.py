"""Phase-1 baseline: deterministic rules on top of retrieval. No LLM.

This exists to give an honest reference number. Later analyzers must beat it.
"""
import re
from collections import Counter

from solution import kb
from solution.analyzers import Analysis
from solution.config import MODULES

# Requests that are not support problems (R1). Matched on the new ticket's own text.
OUT_OF_SCOPE_PATTERNS = [
    r"\b(build|create|design|develop)\b.{0,40}\b(new )?(report|screen|dashboard|feature|module|app)\b",
    r"\bnew (report|screen|dashboard|feature|project)\b",
    r"\btrain(ing)?\b", r"\bdemo\b", r"\bworkshop\b",
    r"\b(price|pricing|quote for|renewal|licen[cs]e cost|how much)\b",
    r"\b(migrat\w*|bring .{0,30}records|old system)\b",
    r"\b(scanner|keyboard|monitor|laptop|mouse)\b",
]

TECH_HINTS = [r"\bafter (the )?update\b", r"\bsince the update\b", r"\bversion \d", r"\b9\.\d\.\d\b",
              r"\blog\b", r"\bservice\b.{0,20}\bstopped\b", r"\btimeout\b", r"\bdeadlock\b", r"\bstuck\b"]

VAGUE_PHRASES = [r"\bnot working\b", r"\bpls check\b", r"\bplease check\b", r"\bhelp\b", r"\bissue\b",
                 r"\bwrong\b", r"\bproblem\b", r"\bdoes ?n.?t work\b"]

STRONG_MATCH = 10.0  # BM25 score above which we treat the top ticket as the same issue


def _matches(patterns: list[str], text: str) -> bool:
    return any(re.search(p, text, re.I) for p in patterns)


def classify_module(ticket: dict, hits: list[dict]) -> str:
    codes = kb.extract_error_codes(kb.ticket_text(ticket))
    by_code = kb.module_from_codes(codes)
    if by_code:
        return by_code
    votes = Counter()
    for rank, h in enumerate(hits[:5]):
        if h["doc"]["module"] in MODULES:
            votes[h["doc"]["module"]] += h["score"] / (rank + 1)
    if votes:
        return votes.most_common(1)[0][0]
    return ticket.get("module") if ticket.get("module") in MODULES else "other"


def assess_clarity(ticket: dict, module: str) -> tuple[bool, list[str], str | None]:
    text = kb.ticket_text(ticket)
    words = len(text.split())
    has_code = bool(kb.extract_error_codes(text))
    has_doc_ref = bool(re.search(r"\b[A-Z]{1,4}[-/]?\d{2,}\b|\b\d{3,}\b", text))
    vague = _matches(VAGUE_PHRASES, text)
    is_clear = has_code or (words >= 12 and not (vague and words < 20))
    if is_clear:
        return True, [], None
    missing = []
    if not has_code:
        missing.append("exact error message or code")
    if not has_doc_ref:
        missing.append("document number or record affected")
    missing.append("steps to reproduce and what you expected to happen")
    rewrite = (f"In the {module} module, when I [action] on [document number], I get the error "
               f"'[exact message/code]'. Expected: [what should happen]. It started on [date] "
               f"and affects [one user / all users].")
    return False, missing, rewrite


def analyze(ticket: dict, hits: list[dict]) -> Analysis:
    text = kb.ticket_text(ticket)
    module = classify_module(ticket, hits)
    tickets = [h for h in hits if h["doc"]["source_type"] == "ticket"]
    notes = [h for h in hits if h["doc"]["source_type"] == "module_note"]
    top = tickets[0] if tickets else None
    strong = bool(top and (top["score"] >= STRONG_MATCH or top["code_hits"]))

    if _matches(OUT_OF_SCOPE_PATTERNS, text):
        return Analysis(
            module=module, solvable=False,
            solvable_reason="Looks like a request (new work, training, pricing or hardware), not a support problem.",
            is_clear=True, missing_information=[], suggested_rewrite=None,
            requires_technical_team=False, solution_summary="", solution_steps=[], audience="support",
            cited_ids=[h["doc"]["source_id"] for h in tickets[:1]], has_known_answer=False)

    is_clear, missing, rewrite = assess_clarity(ticket, module)
    requires_tech = bool(strong and top["doc"]["resolved_by_role"] == "developer") or (
        _matches(TECH_HINTS, text) and bool(kb.extract_error_codes(text)))

    cited = []
    if strong:
        cited.append(top["doc"]["source_id"])
    same_module_notes = [h for h in notes if h["doc"]["module"] == module]
    if same_module_notes:
        cited.append(same_module_notes[0]["doc"]["source_id"])

    if requires_tech:
        summary = "This looks like a technical issue. It has been escalated to the technical team."
        steps = ["Avoid repeating the failing action until the technical team confirms the fix."]
        audience = "client"
        root = top["doc"]["root_cause"] if strong else "Unknown; needs investigation by the technical team."
        fix = top["doc"]["resolution_steps"] if strong else ["Investigate logs for the failing job or service."]
    elif strong:
        summary, steps = top["doc"]["solution"], top["doc"]["resolution_steps"]
        audience = top["doc"]["resolved_by_role"] if top["doc"]["resolved_by_role"] in ("support", "functional") else "support"
        root, fix = None, []
    else:
        summary = "No matching known issue was found in our records. A support person will review this ticket."
        steps = []
        audience = "support"
        root, fix = None, []

    if not is_clear:
        steps = [f"Ask the client for: {', '.join(missing)}."] + steps

    return Analysis(
        module=module, solvable=True,
        solvable_reason="Reads as a support problem with the ERP system.",
        is_clear=is_clear, missing_information=missing, suggested_rewrite=rewrite,
        requires_technical_team=requires_tech, solution_summary=summary, solution_steps=steps,
        audience=audience, root_cause_hypothesis=root, fix_steps=fix, cited_ids=cited,
        has_known_answer=strong)
