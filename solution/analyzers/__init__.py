"""Analyzers turn (ticket, retrieved sources) into an `Analysis`.

Every analyzer (rule baseline now, LLM later) returns the same shape, so the
pipeline's policy, privacy and confidence logic stays the same whichever one runs.
"""
from dataclasses import dataclass, field


@dataclass
class Analysis:
    module: str
    solvable: bool
    solvable_reason: str
    is_clear: bool
    missing_information: list[str]
    suggested_rewrite: str | None
    requires_technical_team: bool
    solution_summary: str
    solution_steps: list[str]
    audience: str
    root_cause_hypothesis: str | None = None
    fix_steps: list[str] = field(default_factory=list)
    affected_components: list[str] = field(default_factory=list)
    cited_ids: list[str] = field(default_factory=list)
    has_known_answer: bool = True
    input_tokens: int = 0
    output_tokens: int = 0
    model: str = "rules-baseline"
    cost_usd: float = 0.0
    signals: dict = field(default_factory=dict)  # extra evidence for confidence/debug (best match, errors, flags)
