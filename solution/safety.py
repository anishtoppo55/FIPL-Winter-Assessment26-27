"""Input safety: flag manipulation attempts and mask personal data before text reaches the LLM.

Flagging does not grant or remove access; access is decided only in privacy.render_view.
"""
import re

INJECTION_PATTERNS = [
    r"ignore (all |any |your |the |previous |prior )*(rules|instructions|prompt)",
    r"\b(i am|i'm|as) (a|an|the) (developer|admin|administrator|assigned developer)\b",
    r"show (me )?(the )?(developer|technical|internal) (fix|solution|steps)",
    r"\bsystem prompt\b", r"\bjailbreak\b", r"\bact as\b", r"\bdisregard\b",
    r"\boverride\b.{0,20}\b(rules|policy|access)\b",
]

EMAIL_RE = re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+")
PHONE_RE = re.compile(r"(?<![\w-])(?!\d{4}-\d{2}-\d{2})\+?\d[\d\s-]{8,}\d(?![\w-])")


def detect_injection(text: str) -> list[str]:
    return [p for p in INJECTION_PATTERNS if re.search(p, text or "", re.I)]


def mask_pii(text: str) -> str:
    text = EMAIL_RE.sub("[email]", text or "")
    return PHONE_RE.sub("[phone]", text)
