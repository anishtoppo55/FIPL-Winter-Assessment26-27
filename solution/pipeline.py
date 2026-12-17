"""Per-ticket pipeline: retrieve -> analyze -> apply policy in code -> validate -> telemetry.

Analyzer output is treated as a proposal. Everything that must be guaranteed
(visibility, privacy, valid citations, schema, never skipping a ticket, unclear-ticket
policy, confidence) is decided here in code.
"""
import os
import sys
import time
import traceback

from solution import clarity, kb, privacy, safety, schema
from solution.analyzers import Analysis, rules
from solution.retrieval import Retriever

TOP_TICKETS = 6
TOP_NOTES = 2

# R2 policy: unclear tickets get a tentative answer, low confidence, a list of what the
# client should add, AND are routed to a person for follow-up.
UNCLEAR_CONFIDENCE_CAP = 0.4
NO_ANSWER_CONFIDENCE_CAP = 0.25
FALLBACK_CONFIDENCE_CAP = 0.35
UNSURE_THRESHOLD = 0.4
CONFLICT_PENALTY = 0.75  # same error code, past fixes by different roles


def retrieve(retriever: Retriever, ticket: dict) -> list[dict]:
    """Past tickets and module-note chunks are ranked separately so notes are never crowded out."""
    text = kb.ticket_text(ticket)
    return retriever.search(text, k=TOP_TICKETS, source_type="ticket") + \
        retriever.search(text, k=TOP_NOTES, source_type="module_note")


def _retrieval_strength(hits: list[dict]) -> float:
    top = next((h for h in hits if h["doc"]["source_type"] == "ticket"), None)
    if not top:
        return 0.0
    if top["code_hits"]:
        return 1.0
    return min(top["score"] / rules.STRONG_MATCH, 1.0) * 0.85


def confidence_score(a: Analysis, hits: list[dict]) -> tuple[float, dict]:
    """R7: confidence from evidence, not model self-report.

    Components (each 0..1): retrieval strength of the best past ticket; whether the
    model's chosen best match is also the top retrieved ticket (two independent signals
    agreeing); whether the neighbours' resolved_by_role agrees with the routing decision;
    ticket clarity. Then hard caps for unclear / no-answer / fallback cases.
    """
    if not a.solvable:
        return 0.0, {"reason": "not handled by AI"}
    tickets = [h for h in hits if h["doc"]["source_type"] == "ticket"]
    r = _retrieval_strength(hits)
    best = a.signals.get("best_match_id") or ""
    agree = 1.0 if tickets and best == tickets[0]["doc"]["source_id"] else (0.5 if best in {h["doc"]["source_id"] for h in tickets[:3]} else 0.0)
    if "best_match_id" not in a.signals:  # rule analyzer: top hit is its match by construction
        agree = 1.0 if a.has_known_answer else 0.0
    neighbour_dev = bool(tickets) and tickets[0]["doc"]["resolved_by_role"] == "developer"
    route_agree = 1.0 if neighbour_dev == a.requires_technical_team else 0.0
    clear = 1.0 if a.is_clear else 0.0

    conf = 0.1 + 0.4 * r + 0.25 * agree + 0.1 * route_agree + 0.15 * clear
    caps = []
    if not a.is_clear:
        conf, caps = min(conf, UNCLEAR_CONFIDENCE_CAP), caps + ["unclear"]
    if not a.has_known_answer:
        conf, caps = min(conf, NO_ANSWER_CONFIDENCE_CAP), caps + ["no_known_answer"]
    if a.model.startswith("rules-fallback"):
        conf, caps = min(conf, FALLBACK_CONFIDENCE_CAP), caps + ["llm_failed"]
    if _conflicting_fixes(hits):
        conf, caps = conf * CONFLICT_PENALTY, caps + ["same_error_code_different_fixes"]
    parts = {"retrieval": round(r, 2), "best_match_agreement": agree, "routing_agreement": route_agree,
             "clarity": clear, "caps": caps}
    return round(conf, 2), parts


def solvable_confidence(a: Analysis, ticket: dict) -> float:
    """Agreement between the model and the independent out-of-scope rule."""
    rule_out_of_scope = rules._matches(rules.OUT_OF_SCOPE_PATTERNS, kb.ticket_text(ticket))
    return 0.9 if rule_out_of_scope == (not a.solvable) else 0.6


def _citations(a: Analysis, hits: list[dict], valid_ids: set[str]) -> list[dict]:
    """R3: keep only IDs that exist in the knowledge base AND were retrieved for this ticket."""
    by_id = {h["doc"]["source_id"]: h for h in hits}
    out, seen = [], set()
    wanted = list(a.cited_ids)
    best = a.signals.get("best_match_id")
    if best and best not in wanted:
        wanted.insert(0, best)
    for sid in wanted:
        if sid in seen or sid not in valid_ids or sid not in by_id:
            continue
        seen.add(sid)
        h = by_id[sid]
        same_type_top = max(x["score"] for x in hits if x["doc"]["source_type"] == h["doc"]["source_type"]) or 1.0
        out.append({
            "source_type": h["doc"]["source_type"],
            "id": sid,
            "relevance": round(min(h["score"] / same_type_top, 1.0), 2),
            "quote": (h["doc"].get("subject") or h["doc"]["text"])[:200] or None,
        })
    return out


def _apply_module_rule(a: Analysis, ticket: dict) -> None:
    """An ERP error-code prefix (FIN-, INV-, ...) is a deterministic module signal and wins."""
    by_code = kb.module_from_codes(kb.extract_error_codes(kb.ticket_text(ticket)))
    if by_code and by_code != a.module:
        a.signals["module_overridden"] = f"{a.module}->{by_code}"
        a.module = by_code


def _code_matched_tickets(hits: list[dict]) -> list[dict]:
    """Retrieved past tickets that share an error code with the new ticket."""
    return [h for h in hits if h["doc"]["source_type"] == "ticket" and h["code_hits"]]


def _apply_routing_rule(a: Analysis, hits: list[dict]) -> None:
    """The LLM may not cancel developer routing when every past ticket with the same error
    code needed a developer. It can still add developer routing on its own evidence."""
    matched = _code_matched_tickets(hits)
    if not a.solvable or a.requires_technical_team or not matched:
        return
    if all(h["doc"]["resolved_by_role"] == "developer" for h in matched):
        top = matched[0]["doc"]
        a.requires_technical_team = True
        if top["source_id"] not in a.cited_ids:
            a.cited_ids.append(top["source_id"])
        a.root_cause_hypothesis = a.root_cause_hypothesis or top["root_cause"] or None
        a.fix_steps = a.fix_steps or list(top.get("developer_steps") or [])
        a.solution_summary = ("This matches a known technical issue. It has been escalated to the technical team."
                              if a.has_known_answer else privacy.ESCALATED_SUMMARY)
        a.solution_steps = []
        a.signals["routing_overridden"] = f"error code matches developer fix {top['source_id']}"


def _conflicting_fixes(hits: list[dict]) -> bool:
    """Past tickets with the same error code were resolved by a developer AND by support/functional."""
    roles = {h["doc"]["resolved_by_role"] == "developer" for h in _code_matched_tickets(hits)}
    return len(roles) == 2


def build_prediction(ticket: dict, a: Analysis, hits: list[dict], valid_ids: set[str]) -> dict:
    _apply_module_rule(a, ticket)
    _apply_routing_rule(a, hits)
    citations = _citations(a, hits, valid_ids)
    if a.solvable and a.has_known_answer and not citations:
        # An answer that cites no valid retrieved source is not grounded: treat it as no known answer.
        a.has_known_answer = False
        a.signals["no_valid_citation"] = True
    confidence, conf_parts = confidence_score(a, hits)
    missing = [] if a.is_clear else (list(a.missing_information) or [clarity.REASON_TEXT["symptom_not_specific"]])
    routing = {"human_review": False, "reasons": []}

    if not a.solvable:
        visibility, solution, technical = "manual", None, None
        routing = {"human_review": True, "reasons": ["not a support problem"]}
    else:
        technical = None
        if a.requires_technical_team:
            technical = {
                "root_cause_hypothesis": a.root_cause_hypothesis or "Unknown; needs investigation.",
                "fix_steps": list(a.fix_steps) or ["Investigate; no documented fix in the knowledge base."],
                "affected_components": list(a.affected_components),
            }
        summary, steps = a.solution_summary, list(a.solution_steps)
        if not a.is_clear:
            routing["human_review"] = True
            routing["reasons"].append("unclear ticket")
            steps.insert(0, "Please send us: " + "; ".join(missing) + ".")
            steps.append("A support person will follow up on this ticket.")
        if not a.has_known_answer:
            routing["human_review"] = True
            routing["reasons"].append("no matching answer in the knowledge base")
        if confidence < UNSURE_THRESHOLD or not a.is_clear:
            prefix = ("Possible answer, to be confirmed once we have the details below. " if a.is_clear is False
                      else "We are not sure about this yet. ")
            summary = prefix + (summary or "No matching known issue was found.")
        solution = {"summary": summary, "steps": steps, "audience": a.audience}
        secrets = sorted({t for h in hits for t in h["doc"].get("secret_terms", [])})
        dev_steps = [x for h in hits for x in h["doc"].get("developer_steps") or []]
        solution, scrubbed = privacy.scrub_public_solution(solution, technical, secrets, dev_steps)
        if scrubbed:
            a.signals["public_solution_scrubbed"] = True
        visibility = "technical_restricted" if technical else "direct"

    return {
        "ticket_id": ticket["ticket_id"],
        "solvable_by_ai": {"value": a.solvable, "confidence": solvable_confidence(a, ticket), "reason": a.solvable_reason[:400]},
        "clarity": {
            "is_clear": a.is_clear,
            "missing_information": missing,
            "suggested_rewrite": None if a.is_clear else (a.suggested_rewrite or "Please describe the exact error, the document affected and the steps you took."),
        },
        "classification": {"module": a.module},
        "requires_technical_team": bool(a.solvable and a.requires_technical_team),
        "visibility": visibility,
        "solution": solution,
        "technical_solution": technical,
        "citations": citations,
        "similar_ticket_ids": [h["doc"]["source_id"] for h in hits if h["doc"]["source_type"] == "ticket"][:3],
        "confidence": confidence,
        "routing": routing,
        "telemetry": {},
        "debug": {"confidence_parts": conf_parts, "signals": a.signals},
    }


def fallback_prediction(ticket_id: str, reason: str) -> dict:
    """Used when anything fails: route to a person, show nothing technical."""
    return {
        "ticket_id": ticket_id,
        "solvable_by_ai": {"value": False, "confidence": 0.0, "reason": f"Processing failed; routed to a person. ({reason})"[:400]},
        "clarity": {"is_clear": False, "missing_information": [], "suggested_rewrite": "Could not analyse this ticket automatically."},
        "classification": {"module": "other"},
        "requires_technical_team": False,
        "visibility": "manual",
        "solution": None,
        "technical_solution": None,
        "citations": [],
        "similar_ticket_ids": [],
        "confidence": 0.0,
        "routing": {"human_review": True, "reasons": ["processing failed"]},
        "telemetry": {},
    }


def default_analyzer():
    """ANALYZER=rules forces the baseline; otherwise the LLM_PROVIDER client when its key is set."""
    from solution.llm import make_client
    if os.environ.get("ANALYZER", "llm") == "rules":
        return rules.analyze
    client = make_client()
    if not client.available:
        print(f"warning: {client.key_env} is not set; using the rule baseline (no LLM)", file=sys.stderr)
        return rules.analyze
    from solution.analyzers.llm import LLMAnalyzer
    return LLMAnalyzer()


class Assistant:
    def __init__(self, retriever: Retriever, analyzer=None):
        self.retriever = retriever
        self.analyzer = analyzer or default_analyzer()

    def predict(self, ticket: dict, fallback_id: str | None = None) -> dict:
        # Batch queueing for the provider's token quota happens before the ticket's clock starts
        # and is reported separately as debug.queue_wait_ms.
        pace = getattr(self.analyzer, "pace", None)
        queue_wait_ms = round(pace() * 1000, 1) if pace else 0.0
        start = time.perf_counter()
        ticket_id = str(ticket.get("ticket_id") or fallback_id or "UNKNOWN")
        a = None
        try:
            errs = schema.ticket_errors(ticket)
            if errs:
                raise ValueError(f"invalid ticket: {errs[0]}")
            hits = retrieve(self.retriever, ticket)
            a = self.analyzer(ticket, hits)
            pred = build_prediction(ticket, a, hits, self.retriever.valid_ids)
            pred["debug"]["retrieval"] = [{"id": h["doc"]["source_id"], "score": h["score"],
                                           "code_hits": h["code_hits"]} for h in hits]
            pred["debug"]["injection_flags"] = len(safety.detect_injection(kb.ticket_text(ticket)))
        except Exception as exc:  # never skip a ticket
            pred = fallback_prediction(ticket_id, type(exc).__name__)
            pred["debug"] = {"error": "".join(traceback.format_exception_only(type(exc), exc)).strip()}

        pred["telemetry"] = {
            "latency_ms": round((time.perf_counter() - start) * 1000, 1),
            "input_tokens": a.input_tokens if a else 0,
            "output_tokens": a.output_tokens if a else 0,
            "cost_usd": round(a.cost_usd, 6) if a else 0.0,
            "model": a.model if a else "none",
        }
        pred.setdefault("debug", {})["queue_wait_ms"] = queue_wait_ms
        errs = schema.prediction_errors(pred)
        if errs:
            bad = fallback_prediction(ticket_id, "output failed schema check")
            bad["telemetry"] = pred["telemetry"]
            bad["debug"] = {"schema_errors": errs[:5]}
            return bad
        return pred
