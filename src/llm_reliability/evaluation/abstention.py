"""Detect answers where the model declined to answer ("I don't know").

Why this exists: in EXP-001 and EXP-003 the faithfulness judge (rubric v1)
labelled every "I don't know" answer as "supported", as if it were a
grounded answer. Counting abstentions separately keeps them from being
mistaken for real answers.

The rule is the one the EXP-003 study script used: an answer is an
abstention when, after SQuAD normalization (lowercase, no punctuation,
no a/an/the, single spaces), it equals "i dont know".
"""

from __future__ import annotations

from collections.abc import Iterable

from llm_reliability.evaluation.squad_match import squad_normalize

ABSTENTION_PHRASES: frozenset[str] = frozenset({"i dont know"})


def is_abstention(text: str | None) -> bool:
    """Return True if ``text`` is an "I don't know" answer."""
    if text is None:
        return False
    return squad_normalize(text) in ABSTENTION_PHRASES


def count_abstentions(texts: Iterable[str | None]) -> int:
    """Return how many of ``texts`` are abstentions."""
    return sum(1 for text in texts if is_abstention(text))
