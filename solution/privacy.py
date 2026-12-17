"""R5: privacy rules enforced in code.

Two layers:
1. `scrub_public_solution` runs at predict time and keeps developer-fix details out of
   `solution` (which is shown to everyone).
2. `render_view` runs at view time and builds each viewer's output from an allow-list.
   It reads only the CLI-supplied role/user/assignee, never the ticket text.
"""
import re

TECHNICAL_TERMS = re.compile(
    r"\b(sql|database|db|table|row|query|patch|hotfix|hf-[\w.-]+|kill|session|server|restart|"
    r"script|code|stack ?trace|log file|deploy|token service|cache|index|lock row|val_lock)\b", re.I)

ESCALATED_SUMMARY = "This looks like a technical issue. It has been escalated to the technical team."
ESCALATED_STEPS = ["Avoid repeating the failing action until the technical team confirms the fix."]


def _norm(s: str | None) -> str:
    return " ".join(re.findall(r"[a-z0-9]+", (s or "").lower()))


def contains_fragment(text: str, fragments) -> bool:
    """True when any fragment longer than 15 normalised characters appears in `text` as whole words."""
    hay = f" {_norm(text)} "
    return any(len(_norm(f)) > 15 and f" {_norm(f)} " in hay for f in fragments or [])


def _leaks(text: str, technical: dict | None, secrets: list[str], dev_steps=()) -> bool:
    if contains_fragment(text, dev_steps):
        return True
    if TECHNICAL_TERMS.search(text) and technical:
        return True
    lowered = text.lower()
    if any(term.lower() in lowered for term in secrets):
        return True
    if technical:
        for step in technical.get("fix_steps", []):
            if len(step) > 15 and step.lower() in lowered:
                return True
    return False


def scrub_public_solution(solution: dict | None, technical: dict | None,
                          secrets: list[str] | None = None,
                          dev_steps: list[str] | None = None) -> tuple[dict | None, bool]:
    """Keep developer-fix details out of public text. Returns (solution, scrubbed?).

    `secrets` are internal identifiers (tables, services, hotfix IDs) taken from the
    developer-only part of the retrieved sources. Technical tickets with any leak get the
    neutral escalation text; non-technical tickets lose only the leaking sentences/steps.
    `dev_steps` are the retrieved sources' developer steps; they never appear in public text.
    """
    secrets = secrets or []
    dev_steps = dev_steps or []
    if solution is None:
        return solution, False
    public = " ".join([solution.get("summary", "")] + list(solution.get("steps", [])))
    if not _leaks(public, technical, secrets, dev_steps):
        return solution, False
    if technical is not None:
        return {"summary": ESCALATED_SUMMARY, "steps": list(ESCALATED_STEPS),
                "audience": solution.get("audience", "client")}, True
    sentences = re.split(r"(?<=[.!?])\s+", solution.get("summary", ""))
    summary = " ".join(x for x in sentences if not _leaks(x, None, secrets, dev_steps))
    steps = [x for x in solution.get("steps", []) if not _leaks(x, None, secrets, dev_steps)]
    return {"summary": summary or "A support person will review this ticket.", "steps": steps,
            "audience": solution.get("audience", "client")}, True


ROLES = ("client", "support", "functional", "developer")


def is_assigned_developer(role: str, user: str | None, assigned_to: str | None) -> bool:
    user, assigned_to = (user or "").strip(), (assigned_to or "").strip()
    return role == "developer" and bool(user) and bool(assigned_to) and user == assigned_to


def render_view(pred: dict, role: str, user: str | None = None, assigned_to: str | None = None) -> dict:
    """Build the viewer's output from scratch (allow-list), never by deleting from the prediction."""
    if role not in ROLES:
        raise ValueError(f"unknown role {role!r}; expected one of {ROLES}")

    visibility = pred.get("visibility")
    solution = pred.get("solution") or None
    view = {
        "ticket_id": pred.get("ticket_id"),
        "viewer": {"role": role},
        "module": (pred.get("classification") or {}).get("module"),
        "visibility": visibility,
    }

    if visibility == "manual":
        view["status"] = "routed_to_person"
        view["message"] = "This ticket has been passed to a member of our team."
        return view

    technical = visibility == "technical_restricted"

    if role == "client":
        if technical:
            view["status"] = "escalated_to_technical_team"
            view["message"] = "Your ticket has been escalated to our technical team."
            view["solution"] = _public_solution(solution)
        else:
            view["status"] = "solution_available"
            view["solution"] = _public_solution(solution)
        return view

    # Internal staff (support, functional, any developer).
    routing = pred.get("routing") or {}
    if routing.get("human_review"):
        view["human_review"] = {"required": True, "reasons": list(routing.get("reasons", []))}
        view["missing_information"] = list((pred.get("clarity") or {}).get("missing_information", []))
    view["status"] = "technical" if technical else "solution_available"
    view["is_technical"] = technical
    view["solution"] = _public_solution(solution)
    view["citations"] = [c.get("id") for c in pred.get("citations", [])]
    view["confidence"] = pred.get("confidence")
    if technical:
        view["technical_summary"] = "Needs a developer fix. Details are visible only to the assigned developer."

    if is_assigned_developer(role, user, assigned_to):
        view["viewer"]["user"] = user
        view["viewer"]["assigned"] = True
        view["technical_solution"] = pred.get("technical_solution")
    elif role == "developer":
        view["viewer"]["assigned"] = False
    return view


def _public_solution(solution: dict | None) -> dict | None:
    if not solution:
        return None
    return {"summary": solution.get("summary", ""), "steps": list(solution.get("steps", []))}
