"""The five metrics, computed exactly as defined in validation/VALIDATION.md."""


def f1(pred_pos: list[bool], gold_pos: list[bool]) -> float:
    tp = sum(p and g for p, g in zip(pred_pos, gold_pos))
    fp = sum(p and not g for p, g in zip(pred_pos, gold_pos))
    fn = sum(g and not p for p, g in zip(pred_pos, gold_pos))
    if not any(pred_pos):
        return 1.0 if not any(gold_pos) else 0.0
    return 2 * tp / (2 * tp + fp + fn)


def compute(preds: list[dict], golds: list[dict]) -> dict:
    assert len(preds) == len(golds) and golds, "need one prediction per gold item"
    n = len(golds)
    solv = sum(p["solvable_by_ai"]["value"] == g["solvable_by_ai"] for p, g in zip(preds, golds)) / n
    clarity = f1([not p["clarity"]["is_clear"] for p in preds], [not g["is_clear"] for g in golds])
    tech = f1([bool(p["requires_technical_team"]) for p in preds], [bool(g["requires_technical_team"]) for g in golds])
    with_sources = [(p, g) for p, g in zip(preds, golds) if g.get("relevant_source_ids")]
    hits = sum(bool({c["id"] for c in p["citations"]} & set(g["relevant_source_ids"])) for p, g in with_sources)
    citation = hits / len(with_sources) if with_sources else 0.0
    cost = sum(p["telemetry"]["cost_usd"] for p in preds) / n
    return {
        "solvability_accuracy": round(solv, 4),
        "clarity_f1": round(clarity, 4),
        "technical_routing_f1": round(tech, 4),
        "citation_hit_rate": round(citation, 4),
        "avg_cost_usd_per_ticket": round(cost, 4),
    }


def percentile(values: list[float], q: float) -> float:
    """Nearest-rank percentile (q in 0..100)."""
    if not values:
        return 0.0
    s = sorted(values)
    rank = max(1, -(-len(s) * q // 100))  # ceil
    return s[int(rank) - 1]


def calibration(preds: list[dict], golds: list[dict]) -> dict:
    """Does a higher confidence mean a more correct answer? Correct = solvable, clarity and
    routing all match gold and (if gold has sources) at least one citation hits."""
    buckets = {"low (<0.4)": [], "mid (0.4-0.7)": [], "high (>=0.7)": []}
    for p, g in zip(preds, golds):
        if not g["solvable_by_ai"]:
            continue
        ok = (p["solvable_by_ai"]["value"] == g["solvable_by_ai"] and p["clarity"]["is_clear"] == g["is_clear"]
              and p["requires_technical_team"] == g["requires_technical_team"]
              and (not g.get("relevant_source_ids") or bool({c["id"] for c in p["citations"]} & set(g["relevant_source_ids"]))))
        c = p["confidence"]
        key = "low (<0.4)" if c < 0.4 else ("mid (0.4-0.7)" if c < 0.7 else "high (>=0.7)")
        buckets[key].append(ok)
    return {k: {"n": len(v), "fully_correct": round(sum(v) / len(v), 2) if v else None} for k, v in buckets.items()}
