"""Schema checks, reusing the official validator so we test against the same rules the graders use."""
import importlib.util
import json
from functools import lru_cache

from solution.config import ROOT, SCHEMA_DIR


@lru_cache(maxsize=None)
def _validator():
    spec = importlib.util.spec_from_file_location("validate_submission", ROOT / "validation" / "validate_submission.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.validate


@lru_cache(maxsize=None)
def _schema(name: str) -> dict:
    return json.loads((SCHEMA_DIR / name).read_text(encoding="utf-8"))


def prediction_errors(pred: dict) -> list[str]:
    return _validator()(pred, _schema("prediction.schema.json"))


def ticket_errors(ticket: dict) -> list[str]:
    return _validator()(ticket, _schema("ticket_input.schema.json"))
