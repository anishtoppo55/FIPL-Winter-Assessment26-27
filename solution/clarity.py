"""R2: clarity helpers.

LLM path: the model decides is_clear and names an `unclear_reason`. Code overrides only two
reasons, "only_identifier_missing" and "no_kb_answer", which turn an unclear verdict into
clear (see analyzers/llm.py); it never makes a ticket unclear.

Rules path (no LLM or LLM fallback): `checks_from_phrases` and `decide` judge clarity from
phrase rules. A missing ID and the knowledge base having no answer never make a ticket
unclear on their own. `REASON_TEXT` also supplies the default missing-information text.
"""
import re

from solution import kb

# The client says they lack the information that decides the cause.
ADMITS_MISSING = [
    r"\b(don'?t|do not|dont|didn'?t|did not) (have|know which|know what|have any)\b",
    r"\b(haven'?t|have not|has not|hasn'?t) (got|received|sent)\b",
    r"\bno (sample|example|copy|screenshot|file|details)\b",
    r"\bnot with (me|us)\b",
    r"\bnot sure (which|what|why|if)\b",
    r"\b(still deciding|not decided|undecided|yet to decide)\b",
    r"\b(\w+ )?not (known|available) yet\b",
]

# Words that describe a complaint without saying what fails.
VAGUE = [
    r"\bnot working\b", r"\bnothing (is )?working\b", r"\bdoes ?n.?t work\b", r"\bpls (check|see)\b",
    r"\bplease (check|see)\b", r"\bsomething (is )?wrong\b", r"\bsome (error|issue|problem)\b",
    r"\bkuch error\b", r"\bfix asap\b", r"\bhelp\b",
]

# Concrete actions/objects in an ERP ticket.
CONCRETE = re.compile(
    r"\b(post\w*|sav\w*|print\w*|upload\w*|import\w*|export\w*|download\w*|pdf|bill\w*|invoice\w*|order\w*|"
    r"payslip\w*|pay|salary|leave|attendance|stock|label\w*|report\w*|statement\w*|receipt\w*|delivery|"
    r"return\w*|credit|quote\w*|price|discount|logo|branding|role|permission\w*|login|sign\w*|company|"
    r"count\w*|shelf|shelves|store|batch|job|run|button|screen|field|column|row|total\w*|balance|"
    r"overtime|shift|user\w*|supplier|customer|item\w*|unit\w*|carton\w*|language|log ?in|logs in|entry|entries)\b", re.I)


def _any(patterns: list[str], text: str) -> bool:
    return any(re.search(p, text, re.I) for p in patterns)


def phrase_signals(text: str) -> dict:
    text = text or ""
    words = len(text.split())
    concrete = len(set(m.lower() for m in CONCRETE.findall(text)))
    has_number = bool(re.search(r"\d", text))
    has_code = bool(kb.extract_error_codes(text))
    vague = _any(VAGUE, text)
    # Specific = says what fails: an error code, or concrete ERP objects in enough words.
    specific = has_code or (words >= 8 and concrete >= 2) or (concrete >= 1 and (has_number or words >= 20))
    # A short "pls check" complaint asks us to look rather than saying what happens,
    # even when it quotes an error code.
    if vague and words < 25:
        specific = False
    return {"admits_missing_info": _any(ADMITS_MISSING, text), "vague_language": vague,
            "has_specific_symptom": specific}


def checks_from_phrases(text: str) -> dict:
    """Checks for the no-LLM path. Cause ambiguity needs the sources, so it is not guessed."""
    s = phrase_signals(text)
    return {
        "symptom_is_specific": s["has_specific_symptom"],
        "client_says_info_missing": s["admits_missing_info"],
        "several_causes_not_separable": False,
        "request_still_undecided": False,
    }


REASON_TEXT = {
    "symptom_not_specific": "exact error message and the screen or action where it happens",
    "client_says_info_missing": "the file, sample or record you mentioned not having",
    "several_causes_not_separable": "details that show which of the possible causes applies (sample, message, step or version)",
    "request_still_undecided": "the decided scope (topic, numbers, dates)",
}


def decide(checks: dict, text: str) -> tuple[bool, list[str], list[str]]:
    """Unclear if: symptom not specific, OR the client admits info is missing (model OR phrase
    rule), OR several causes cannot be told apart, OR the request is still undecided."""
    phrases = phrase_signals(text)
    reasons = []
    if not checks.get("symptom_is_specific", True):
        reasons.append("symptom_not_specific")
    if checks.get("client_says_info_missing") or phrases["admits_missing_info"]:
        reasons.append("client_says_info_missing")
    if checks.get("several_causes_not_separable"):
        reasons.append("several_causes_not_separable")
    if checks.get("request_still_undecided"):
        reasons.append("request_still_undecided")
    return not reasons, reasons, [REASON_TEXT[r] for r in reasons]
