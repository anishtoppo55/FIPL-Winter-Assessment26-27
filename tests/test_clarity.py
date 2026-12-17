"""R2 clarity rule. All texts are written for these tests, not copied from the data."""
from solution import kb
from solution.analyzers import rules
from solution.clarity import checks_from_phrases, decide, phrase_signals

ALL_OK = {"symptom_is_specific": True, "client_says_info_missing": False,
          "several_causes_not_separable": False, "request_still_undecided": False}


def _clear(checks, text="Goods receipt for the order fails to save with ABC-GR-101."):
    return decide(checks, text)[0]


def test_each_condition_makes_unclear():
    assert _clear(ALL_OK)
    assert not _clear({**ALL_OK, "symptom_is_specific": False})
    assert not _clear({**ALL_OK, "client_says_info_missing": True})
    assert not _clear({**ALL_OK, "several_causes_not_separable": True})
    assert not _clear({**ALL_OK, "request_still_undecided": True})


def test_phrase_rule_catches_admitted_missing_info_even_if_model_misses_it():
    is_clear, reasons, missing = decide(ALL_OK, "Upload stops with ABC-UP-310 and I do not have the sample file.")
    assert not is_clear and reasons == ["client_says_info_missing"] and missing


def test_specific_ticket_without_kb_answer_or_id_is_clear():
    text = "Overtime hours on night shifts are paid at the normal rate in this month's pay run."
    assert decide(checks_from_phrases(text), text)[0]
    text = "The customer copy of the bill prints in the wrong language; amounts are correct."
    assert decide(checks_from_phrases(text), text)[0]


def test_vague_short_text_is_unclear():
    for text in ["system not working pls check", "something wrong, help", "kuch error aa raha hai"]:
        assert not phrase_signals(text)["has_specific_symptom"], text
        assert not decide(checks_from_phrases(text), text)[0], text


def test_rules_fallback_uses_clarity_module():
    t = {"ticket_id": "T-99300", "subject": "upload fails",
         "description": "XYZ-ABC-123 on the upload, I don't have the sample file."}
    is_clear, missing, rewrite = rules.assess_clarity(t, "finance")
    assert not is_clear and missing and rewrite
    t2 = {"ticket_id": "T-99301", "subject": "price list",
          "description": "The new price list rate does not appear on sales orders created after its start date."}
    assert rules.assess_clarity(t2, "sales")[0]
    assert kb.ticket_text(t2)
