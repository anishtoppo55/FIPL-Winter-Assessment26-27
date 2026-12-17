"""Failure modes: invalid LLM output, price defaults, input decoding, masking and error codes."""
import json

import pytest

import solution.llm as llm_mod
from solution import cli, kb
from solution.analyzers import rules
from solution.analyzers.llm import LLMAnalyzer
from solution.config import DEFAULT_TICKETS
from solution.pipeline import Assistant
from solution.retrieval import Retriever, build_index
from solution.safety import mask_pii
from solution.schema import prediction_errors

BASE = {
    "module": "inventory", "solvable": True, "solvable_reason": "Support problem.", "is_clear": True,
    "missing_information": [], "suggested_rewrite": "", "requires_technical_team": False, "answer_found": True,
    "public_summary": "Check the run.", "public_steps": ["Wait for confirmation."], "audience": "client",
    "root_cause_hypothesis": "", "fix_steps": [], "affected_components": [],
    "used_source_ids": ["T-10002"], "best_match_id": "T-10002",
}


class RawClient:
    """Returns whatever it is given, unchecked, like a provider returning odd JSON."""
    model = "fake-model"

    def __init__(self, output):
        self.output = output

    def generate_json(self, system, user, schema):
        return self.output, 1000, 200

    def cost(self, i, o):
        return (i * 0.25 + o * 1.5) / 1e6


@pytest.fixture(scope="module")
def retriever():
    return Retriever(build_index(DEFAULT_TICKETS))


def _ticket(tid="T-99200", desc="INV-VAL-900 after five hours, stock value run stopped."):
    return {"ticket_id": tid, "created_at": "2026-12-01T10:00:00Z", "client_id": "C-1", "priority": "P2",
            "module": None, "subject": "Value run stuck", "description": desc, "attachments_text": None}


def _predict(retriever, client):
    return Assistant(retriever, analyzer=LLMAnalyzer(client)).predict(_ticket())


# Invalid LLM responses (F5) ----------------------------------------------------

@pytest.mark.parametrize("output", [None, [], "text", 3])
def test_non_object_output_falls_back_with_tokens(retriever, output):
    pred = _predict(retriever, RawClient(output))
    assert prediction_errors(pred) == []
    assert pred["telemetry"]["model"].startswith("rules-fallback")
    assert (pred["telemetry"]["input_tokens"], pred["telemetry"]["output_tokens"]) == (1000, 200)
    assert pred["telemetry"]["cost_usd"] > 0


def test_wrong_field_types_are_coerced(retriever):
    pred = _predict(retriever, RawClient({**BASE, "public_steps": [1], "audience": "admin"}))
    assert prediction_errors(pred) == [] and pred["visibility"] != "manual"
    assert pred["solution"]["audience"] == "client"


def test_string_false_is_false(retriever):
    pred = _predict(retriever, RawClient({**BASE, "solvable": "false"}))
    assert pred["solvable_by_ai"]["value"] is False


def test_truncated_gemini_text_keeps_billed_tokens(retriever, monkeypatch):
    body = {"candidates": [{"content": {"parts": [{"text": "{\"module\":\"fin"}]}}],
            "usageMetadata": {"promptTokenCount": 3000, "candidatesTokenCount": 400}}
    monkeypatch.setattr(llm_mod, "_post", lambda req, timeout: body)
    client = llm_mod.GeminiClient(api_key="x")
    client.limiter = llm_mod.RateLimiter(0)
    pred = _predict(retriever, client)
    assert (pred["telemetry"]["input_tokens"], pred["telemetry"]["output_tokens"]) == (3000, 400)
    assert pred["telemetry"]["model"] == "rules-fallback (LLMError)"


# Price defaults (F6) -------------------------------------------------------------

@pytest.mark.parametrize("value", [None, ""])
def test_gemini_price_defaults(monkeypatch, value):
    for name in ("PRICE_INPUT_PER_M", "PRICE_OUTPUT_PER_M"):
        if value is None:
            monkeypatch.delenv(name, raising=False)
        else:
            monkeypatch.setenv(name, value)
    assert llm_mod.GeminiClient(api_key="x").cost(10**6, 10**6) == pytest.approx(1.75)


# Input decoding (F7) -------------------------------------------------------------

def _run_predict(tmp_path, monkeypatch, data: bytes):
    inp, out = tmp_path / "in.jsonl", tmp_path / "out.jsonl"
    inp.write_bytes(data)
    monkeypatch.setattr(cli, "_assistant", lambda: Assistant(Retriever(build_index(DEFAULT_TICKETS)), analyzer=rules.analyze))
    cli.main(["predict", "--input", str(inp), "--output", str(out)])
    return [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()]


def test_bom_keeps_first_ticket_id(tmp_path, monkeypatch):
    rows = _run_predict(tmp_path, monkeypatch, b"\xef\xbb\xbf" + json.dumps(_ticket("T-99201")).encode() + b"\n")
    assert [r["ticket_id"] for r in rows] == ["T-99201"]


def test_invalid_byte_does_not_stop_the_batch(tmp_path, monkeypatch):
    data = b'{"ticket_id": "T-99202", "bad": "\xe9"\n' + json.dumps(_ticket("T-99203")).encode() + b"\n"
    rows = _run_predict(tmp_path, monkeypatch, data)
    assert len(rows) == 2 and rows[1]["ticket_id"] == "T-99203"
    assert all(prediction_errors(r) == [] for r in rows)


# Masking and error codes (F8) ----------------------------------------------------

def test_document_numbers_and_dates_are_not_phones():
    text = "Invoice INV-2024-000123 failed on 2024-01-15 10:30"
    assert mask_pii(text) == text


def test_phone_numbers_are_masked():
    assert "[phone]" in mask_pii("call +91 98765 43210")
    assert "[phone]" in mask_pii("ph 9876543210")


def test_lower_case_error_codes_are_recognised(retriever):
    assert kb.extract_error_codes("fin-ap-217 when posting") == ["FIN-AP-217"]
    assert retriever.search("fin-ap-217 when posting bill")[0]["code_hits"] == ["FIN-AP-217"]
