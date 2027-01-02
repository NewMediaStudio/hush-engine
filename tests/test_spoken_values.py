"""Whole addresses, and dates, numbers and passwords in rare wordings. All values are invented."""

import pytest

from hush_engine.detectors import PIIDetector


@pytest.fixture(scope="module")
def detector():
    return PIIDetector()


def shown(detector, text, value):
    """The letters and digits of the value that stay readable."""
    covered = {i for e in detector.analyze_text(text) for i in range(e.start, e.end)}
    at = text.index(value)
    return "".join(text[i] for i in range(at, at + len(value)) if i not in covered and text[i].isalnum())


@pytest.mark.parametrize("address", [
    "H-61, Sector 14, Near Lotus Hospital, Noida, Uttar Pradesh - 201301",
    "Hinterhaus 3. OG, Ahornallee 61, 10435 Berlin, Deutschland",
    "Villa 23, Street 7B, Al Barsha 3, Dubai, United Arab Emirates",
    "Trg Vrta 7/III, 10000 Zagreb, Croatia",
    "No. 31, Jalan Kebun 4/2, Taman Intan, 53100 Kuala Lumpur, Malaysia",
    "Holt & Marsh Ltd, 61 Quarry Rise, Brackenford BF4 8QT",
    "Flat No. 61 Otter Path, Lampur 482177, Tripura",
])
@pytest.mark.parametrize("sentence", ["He works at {} and takes the bus.", "| Anna | {} | active |", "Address: {}"])
def test_every_part_of_an_address_is_hidden(detector, address, sentence):
    value = address.split("Ltd, ")[-1]
    assert shown(detector, sentence.replace("{}", address), value) == ""


@pytest.mark.parametrize("text, value", [
    ("Date of birth: the ninth of May 1971", "ninth of May 1971"),
    ("She was born on 9-V-1971 in Leeds.", "9-V-1971"),
    ("geboren am 9. März 1971", "9. März 1971"),
    ("DOB 1971, May 9", "1971, May 9"),
    ("Badge 61382 opened the north door.", "61382"),
    ("Staff no. 61 382 called in sick.", "61 382"),
    ("The officer at the border wrote down C6138204K.", "C6138204K"),
    ("Visa: holder P613820A, single entry.", "P613820A"),
    ("Server: [2a02:4d60::7]:8443", "2a02:4d60::7]:8443"),
    ("ssh login from 84.12.7[.]31 failed", "84.12.7[.]31"),
    ("Allow 84.12.7.31 255.255.255.0 in the firewall.", "84.12.7.31 255.255.255.0"),
    ("The password is purple ladder window for now.", "purple ladder window"),
    ("He typed P@rsley as his password.", "P@rsley"),
    ("Use 9f!Viola to sign in, then change it.", "9f!Viola"),
])
def test_rare_wordings(detector, text, value):
    assert shown(detector, text, value) == ""


@pytest.mark.parametrize("text", [
    "The password is sent by email after the first login.",
    "Use the form to sign in, and keep the password safe.",
    "Employee 2024 handbook, section 12, page 4.",
    "Quantity on hand: 500, reorder point: 100, shelf 12.",
    "Version 1.2.3.4 port 8443 was released.",
    "The results are in table 4, row 12, and in figure 3.",
])
def test_ordinary_sentences_stay_readable(detector, text):
    assert [e.text for e in detector.analyze_text(text)] == []


def test_an_address_ends_where_the_sentence_goes_on(detector):
    text = "Carla Smith, 5850 Harbour View Lane, Montreal, QC H3B 4T6 and Dana Whitlock agree.\nPaid in full."
    found = [e.text for e in detector.analyze_text(text) if e.entity_type == "LOCATION"]
    assert found == ["5850 Harbour View Lane, Montreal, QC H3B 4T6"]
