"""National ID checks must be switched on, and right."""

import pytest

from hush_engine.detectors import PIIDetector, validators
from hush_engine.detectors.id_checks import japan_my_number, singapore_nric, stdnum_check, uk_nino


@pytest.fixture(scope="module")
def detector():
    return PIIDetector()


def test_every_country_has_a_working_check():
    """A wrong module name used to turn every valid ID of that country into a failure."""
    for country, module in validators.NATIONAL_ID_MODULES.items():
        assert country == "ZA" or stdnum_check(module), f"{country}: stdnum.{module} does not exist"


@pytest.mark.parametrize("check, good, bad", [
    (uk_nino, ["AB 12 34 56 C", "AB123456C"], ["GB123456A", "DA123456A", "AB123456E", "AO123456A"]),
    (singapore_nric, ["S1234567D"], ["S1234567A", "X1234567D"]),
    (japan_my_number, ["123456789018", "1234 5678 9018"], ["123456789012", "000000000000"]),
])
def test_own_checks(check, good, bad):
    assert all(check(v) for v in good) and not any(check(v) for v in bad)


@pytest.mark.parametrize("value, country", [
    ("AB123456C", "GB"), ("S1234567D", "SG"), ("123456789018", "JP"), ("44051401359", "PL"), ("234123412346", "IN")])
def test_valid_ids_pass(detector, value, country):
    assert validators.validate_national_id(value, country)[0]
    assert detector._validate_national_id_with_stdnum(value) == "valid"


@pytest.mark.parametrize("text, value", [
    ("My National Insurance number is AB 12 34 56 C.", "AB 12 34 56 C"),
    ("NI no: ab123456c", "ab123456c"),
    ("NRIC S1234567D", "S1234567D"),
    ("PESEL: 44051401359", "44051401359"),
    ("My Number: 1234 5678 9018", "1234 5678 9018"),
    ("Aadhaar 2341 2341 2346", "2341 2341 2346"),
])
def test_ids_are_hidden(detector, text, value):
    start = text.index(value)
    assert any(e.entity_type in ("NATIONAL_ID", "SSN") and e.start <= start and e.end >= start + len(value)
               for e in detector.analyze_text(text)), detector.analyze_text(text)
