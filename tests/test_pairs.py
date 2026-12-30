"""Two labelled values side by side: neither may cancel the other."""

import pytest

from evaluation import pairs
from hush_engine.detectors import PIIDetector


@pytest.fixture(scope="module")
def detector():
    return PIIDetector()


def test_no_value_leaks_beside_another(detector):
    alone, beside = pairs.run(detector)
    assert [k for k, leaked in alone.items() if leaked] == []
    assert {pair: n for pair, n in beside.items() if n} == {}


@pytest.mark.parametrize("text", [
    "Order 2024-555-0100 shipped", "Version 12.415.555.0147", "Item 415-555-01470", "Score 482-91-48213",
])
def test_similar_numbers_are_not_exact_matches(text):
    from hush_engine.detectors.structured import find_structured
    assert not [m for m in find_structured(text) if m.entity_type in ("PHONE_NUMBER", "NATIONAL_ID")]
