from solution.metrics import compute, f1, percentile


def test_f1_formula():
    # TP=1, FP=1, FN=1 -> 2/(2+1+1)
    assert f1([True, True, False], [True, False, True]) == 0.5


def test_f1_special_cases():
    assert f1([False, False], [False, False]) == 1.0
    assert f1([False, False], [True, False]) == 0.0
    assert f1([True, False], [False, False]) == 0.0


def _pred(solvable=True, clear=True, tech=False, cites=(), cost=0.0):
    return {"solvable_by_ai": {"value": solvable}, "clarity": {"is_clear": clear},
            "requires_technical_team": tech, "citations": [{"id": c} for c in cites],
            "telemetry": {"cost_usd": cost}}


def _gold(solvable=True, clear=True, tech=False, sources=()):
    return {"solvable_by_ai": solvable, "is_clear": clear, "requires_technical_team": tech,
            "relevant_source_ids": list(sources)}


def test_compute_and_rounding():
    preds = [_pred(cites=["T-1"], cost=0.01), _pred(solvable=False, cites=["T-9"]), _pred(clear=False, cost=0.00005)]
    golds = [_gold(sources=["T-1"]), _gold(sources=["T-2"]), _gold(clear=False)]
    m = compute(preds, golds)
    assert m["solvability_accuracy"] == round(2 / 3, 4)
    assert m["clarity_f1"] == 1.0
    assert m["technical_routing_f1"] == 1.0  # no positives on either side
    assert m["citation_hit_rate"] == 0.5     # only the 2 tickets with gold sources count
    assert m["avg_cost_usd_per_ticket"] == round(0.01005 / 3, 4)


def test_citation_rate_zero_when_no_gold_sources():
    assert compute([_pred(cites=["T-1"])], [_gold()])["citation_hit_rate"] == 0.0


def test_percentile_nearest_rank():
    assert percentile(list(range(1, 21)), 95) == 19
    assert percentile([5.0], 95) == 5.0
