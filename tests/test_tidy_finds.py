"""Finds cover the value and not the words around it. All texts are invented."""

import pytest

from hush_engine.detectors import PIIDetector


@pytest.fixture(scope="module")
def detector():
    return PIIDetector()


def shown(detector, text):
    hidden = {i for e in detector.analyze_text(text) for i in range(e.start, e.end)}
    return "".join("#" if i in hidden and not c.isspace() else c for i, c in enumerate(text))


@pytest.mark.parametrize("text,readable,private", [
    ("The property is located at 14 Harrow Oak Rd. The lease ends in May.", "The lease", "14 Harrow Oak Rd"),
    ("You can reach us at 415-555-0137 or via email.", "or via email", "415-555-0137"),
    ("The form was submitted by Nadia Okafor yesterday.", "submitted by", "Nadia Okafor"),
    ("City: Cary, State: NC, Postcode: 27599, Country: USA", "Postcode", "27599"),
    ("Patient, age 30, blood type B+, was seen at noon.", "blood type", "B"),
    ("The shelf came with the device identifier 482915360274861 on the back.", "identifier", "482915360274861"),
])
def test_only_the_value_is_hidden(detector, text, readable, private):
    out = shown(detector, text)
    assert readable in out
    assert private not in out
    a = text.index(private)
    assert not any(c.isalnum() for c in out[a:a + len(private)])


@pytest.mark.parametrize("text,value", [
    ("**Building Permit**\n\nThe work starts on Monday and ends within three weeks.", "Building Permit"),
    ("- **Shipping Method:** Standard\n- **Weight:** two boxes", "Shipping Method"),
    ("I am applying for a loan. My street address is 34 Harrow Oak Rd.", "My street"),
    ("| Item | Description |\n|---|---|\n| ITM003 | Recycled pens |\n| ITM004 | Paper |", "ITM003"),
    ("Mozilla/5.0 (Windows NT 10.0; Win64; x64; rv:53.0)", "Win64"),
    ("These cookies may be placed by third-party networks.", "third-party"),
    ("**Bill of Lading**\n\nThe goods are in the storage room.", "Bill of"), ("Superior Court, County of Marlow\nThe case was closed.", "County of"), ("Use the Allen wrench for the shelf.", "Allen"),
    ("The defendant shall provide Plaintiff with a copy, in order to close the case.", "provide"),
    ("Our aims:\n- Foster a friendly mood in the shop\n- Close on time", "Foster"), ("In case of contact: Rinse with plenty of water.", "Rinse"),
    ("Stock on hand: 700, Reorder Point: 90, Supplier: none", "Reorder Point"), ("The aircraft was cleared for takeoff Runway 31, climb and maintain.", "Runway"),
    ("The new plan will have a positive impact on the team.", "a positive"),
    ("Temperature is fine, and the respiratory rate is 18.", "respiratory"),
])
def test_labels_and_codes_stay_readable(detector, text, value):
    assert value in shown(detector, text)


@pytest.mark.parametrize("text,value", [
    ("Username: ITM003\nLast seen: today", "ITM003"), ("Her login is third-party for the portal", "third-party"), ("She lives on Market Street near the station.", "Market Street"),
    ("The goods were shipped by Harrowgate Logistics Ltd last week.", "Harrowgate Logistics Ltd"), ("Ship it to 12 County Road 4, St. Mary's, before noon.", "County Road 4"), ("She lives at 14 Pin Oak Street in Leeds.", "14 Pin Oak Street"),
    ("Name: Bill Payment\nFloor: 2", "Bill"), ("Bill said that he will come.", "Bill"), ("Signed by Grant Okafor in spring.", "Grant Okafor"), ("Please call Nadia Price. The shop is closed.", "Nadia Price"),
    ("He was diagnosed with hypertension in spring.", "hypertension"),
])
def test_values_are_still_hidden(detector, text, value):
    before = shown(detector, text)
    assert value not in before


def test_what_a_user_adds_is_left_as_it_is():
    from presidio_analyzer import Pattern, PatternRecognizer
    for warm in (False, True):
        mine = PIIDetector()
        if warm:
            mine.analyze_text("warm up")
        mine.analyzer.registry.add_recognizer(PatternRecognizer(supported_entity="LOCATION", patterns=[Pattern("mine", r"\bShipping Method The\b", 0.9)]))
        assert "Shipping Method The" not in shown(mine, "It says Shipping Method The on the box.")
