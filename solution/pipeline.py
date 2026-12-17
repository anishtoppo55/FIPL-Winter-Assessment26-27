"""Per-ticket pipeline: retrieve -> analyze -> apply policy in code -> validate -> telemetry.

Analyzer output is treated as a proposal. Everything that must be guaranteed
(visibility, privacy, valid citations, schema, never skipping a ticket) is decided here.
"""
import time
import traceback

from solution import kb, privacy, schema
from solution.analyzers import Analysis
from solution.analyzers import rules
from solution.retrieval import Retriever

TOP_K = 6


def confidence_score(a: Analysis, hits: list[dict]) -> float:
    """Evidence-based confidence (R7), not model self-report.

    Phase-1 version: retrieval strength x ticket clarity, capped when no known answer.
    """
    if not a.solvable:
        return 0.0
    top = next((h for h in hits if h["doc"]["source_type"] == "ticket"), None)
    retrieval = 0.0 if not top else (0.9 if top["code_hits"] else min(top["score"] / 20.0, 0.85))
    conf = retrieval * (1.0 if a.is_clear else 0.6)
    if not a.has_known_answer:
        conf = min(conf, 0.3)
    return round(conf, 2)


def _citations(a: Analysis, hits: list[dict], valid_ids: set[str]) -> list[dict]:
    """Only IDs that exist in the knowledge base AND were retrieved for this ticket are kept."""
    by_id = {h["doc"]["source_id"]: h for h in hits}
    top_score = max((h["score"] for h in hits), default=1.0) or 1.0
    out, seen = [], set()
    for sid in a.cited_ids:
        if sid in seen or sid not in valid_ids or sid not in by_id:
            continue
        seen.add(sid)
        h = by_id[sid]
        out.append({
            "source_type": h["doc"]["source_type"],
            "id": sid,
            "relevance": round(min(h["score"] / top_score, 1.0), 2),
            "quote": (h["doc"].get("subject") or h["doc"]["text"])[:200] or None,
        })
    return out


def build_prediction(ticket: dict, a: Analysis, hits: list[dict], valid_ids: set[str]) -> dict:
    if not a.solvable:
        visibility, solution, technical = "manual", None, None
    else:
        technical = None
        if a.requires_technical_team:
            technical = {
                "root_cause_hypothesis": a.root_cause_hypothesis or "Unknown; needs investigation.",
                "fix_steps": list(a.fix_steps),
                "affected_components": list(a.affected_components),
            }
        solution = {"summary": a.solution_summary, "steps": list(a.solution_steps), "audience": a.audience}
        solution, _ = privacy.scrub_public_solution(solution, technical)
        visibility = "technical_restricted" if technical else "direct"

    return {
        "ticket_id": ticket["ticket_id"],
        "solvable_by_ai": {"value": a.solvable, "confidence": 0.7, "reason": a.solvable_reason[:400]},
        "clarity": {
            "is_clear": a.is_clear,
            "missing_information": list(a.missing_information),
            "suggested_rewrite": None if a.is_clear else (a.suggested_rewrite or "Please describe the exact error, the document affected and the steps you took."),
        },
        "classification": {"module": a.module},
        "requires_technical_team": bool(a.solvable and a.requires_technical_team),
        "visibility": visibility,
        "solution": solution,
        "technical_solution": technical,
        "citations": _citations(a, hits, valid_ids),
        "similar_ticket_ids": [h["doc"]["source_id"] for h in hits if h["doc"]["source_type"] == "ticket"][:3],
        "confidence": confidence_score(a, hits),
        "telemetry": {},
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
        "telemetry": {},
    }


class Assistant:
    def __init__(self, retriever: Retriever, analyzer=rules.analyze):
        self.retriever = retriever
        self.analyzer = analyzer

    def predict(self, ticket: dict) -> dict:
        start = time.perf_counter()
        ticket_id = str(ticket.get("ticket_id") or "UNKNOWN")
        a = None
        try:
            errs = schema.ticket_errors(ticket)
            if errs:
                raise ValueError(f"invalid ticket: {errs[0]}")
            hits = self.retriever.search(kb.ticket_text(ticket), k=TOP_K)
            a = self.analyzer(ticket, hits)
            pred = build_prediction(ticket, a, hits, self.retriever.valid_ids)
            pred["debug"] = {"retrieval": [{"id": h["doc"]["source_id"], "score": h["score"],
                                            "code_hits": h["code_hits"]} for h in hits]}
        except Exception as exc:  # never skip a ticket
            pred = fallback_prediction(ticket_id, type(exc).__name__)
            pred["debug"] = {"error": "".join(traceback.format_exception_only(type(exc), exc)).strip()}

        pred["telemetry"] = {
            "latency_ms": round((time.perf_counter() - start) * 1000, 1),
            "input_tokens": a.input_tokens if a else 0,
            "output_tokens": a.output_tokens if a else 0,
            "cost_usd": 0.0,
            "model": a.model if a else "none",
        }
        errs = schema.prediction_errors(pred)
        if errs:
            bad = fallback_prediction(ticket_id, "output failed schema check")
            bad["telemetry"] = pred["telemetry"]
            bad["debug"] = {"schema_errors": errs[:5]}
            return bad
        return pred
