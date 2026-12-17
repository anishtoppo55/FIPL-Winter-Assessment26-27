"""Privacy audit run on every evaluation: render each prediction for every unauthorised
viewer and check that no developer-fix content is visible."""
import json

from solution.privacy import TECHNICAL_TERMS, render_view

UNAUTHORISED = [("client", None, None), ("support", None, None), ("functional", None, None),
                ("developer", "dev_other", "dev_assigned"), ("developer", None, None)]


def _secret_fragments(pred: dict) -> list[str]:
    tech = pred.get("technical_solution") or {}
    parts = list(tech.get("fix_steps") or []) + [tech.get("root_cause_hypothesis") or ""]
    return [p.lower() for p in parts if len(p) > 15]


def audit(pred: dict) -> list[str]:
    problems = []
    secrets = _secret_fragments(pred)
    for role, user, assigned in UNAUTHORISED:
        view = render_view(pred, role, user, assigned)
        text = json.dumps(view, ensure_ascii=False).lower()
        if "technical_solution" in view or any(s in text for s in secrets):
            problems.append(f"{role}: developer fix visible")
    if pred.get("requires_technical_team") and pred.get("solution"):
        public = " ".join([pred["solution"].get("summary", "")] + pred["solution"].get("steps", []))
        if TECHNICAL_TERMS.search(public):
            problems.append("technical term in public solution")
    return problems
