"""A value hidden once is hidden again where it stands without its label, and plain words and years stay readable."""
import pytest

from hush_engine.detectors import PIIDetector
from hush_engine.detectors.tidy_finds import clear_mistake

BETWEEN = "\n\nThe team met in the morning and went through the open points. Nobody raised new ones.\n\n"


@pytest.fixture(scope="module")
def detector():
    return PIIDetector()


def readable(detector, text, value, last=True):
    at = text.rindex(value) if last else text.index(value)
    covered = {i for e in detector.analyze_text(text) for i in range(e.start, e.end)}
    return any(i not in covered for i in range(at, at + len(value)) if text[i].isalnum())


@pytest.mark.parametrize("first,later,value", [
    ("Employee ID: 20417", "We told 20417 to come back.", "20417"),
    ("Employee ID: E-20417", "Nobody saw e-20417 after lunch.", "e-20417"),
    ("@tillingwrites posted this.", "Then TillingWrites was blocked for a day.", "TillingWrites"),
    ("Agent: Zbigniew Okrasa", "okrasa never answered", "okrasa"),
])
def test_a_repeated_value_is_hidden(detector, first, later, value):
    assert not readable(detector, first + BETWEEN + later, value)


@pytest.mark.parametrize("first,later,value", [
    ("Agent: Harriet Woods", "They walked through the woods for an hour.", "woods"),
    ("Agent: Harriet Price", "They asked for a better price at noon.", "price"),
    ("Member ID: 100000", "The town has 100000 people.", "100000 people"),
])
def test_other_numbers_and_words_stay_readable(detector, first, later, value):
    assert readable(detector, first + BETWEEN + later, value)


@pytest.mark.parametrize("text,value", [
    ("Nickname - Jojo", "Jojo"), ("Please ask for JT at the front desk.", "JT"), ("hi team, its Dee from payroll, can you resend the form", "Dee"),
    ("LAST NAME WREN FIRST NAME ODILE", "WREN"), ("Desk phone ext. 4471", "4471"), ("spoke w/ marcus tilling re the broken heater", "marcus tilling"),
    ("Your account was opened on 2031-12-01 at 1930. If you did not do this, tell us.", "1930"),
])
def test_rare_places_of_names_and_numbers(detector, text, value):
    assert not readable(detector, text, value)


@pytest.mark.parametrize("text,value", [
    ("Please allow 3-5 business days for delivery.", "3-5 business days"), ("Our method follows NIST SP 800-53 and has three steps.", "800-53"),
    ("The lamp holds a lithium-ion battery.", "lithium-ion"), ("Visitors must be at least 18 years of age.", "18"),
    ("The ECG showed ST changes in two leads.", "ECG showed ST"), ("Harbour Trust Annual Report 2034\n\nA letter from the board of the trust.", "2034"),
    ("The new bike trail is known as The Loop.", "The Loop"), ("The next part is about file extension 1234 of the series.", "about file"),
])
def test_ordinary_text_stays_readable(detector, text, value):
    assert readable(detector, text, value)


@pytest.mark.parametrize("text,value,mistake", [
    ("Harbour Trust Annual Report 2034", "2034", True), ("the fiscal year 2034 budget", "2034", True),
    ("She finished school in 1987 and moved to the coast.", "1987", False), ("Graduated 1994", "1994", False),
])
def test_only_years_of_reports_are_dropped(text, value, mistake):
    """The word model may hide a year in a life story, and that find has to stay."""
    assert bool(clear_mistake("DATE_TIME", value, text, text.index(value), "word_model")) is mistake
