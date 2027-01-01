"""A web address is hidden whole, whatever the sentence puts after it."""
import pytest

from hush_engine.detectors import PIIDetector
from hush_engine.detectors.pii_detector import without_sentence_marks

PAGE = "https://northwindclinic.com/patients/reports"


@pytest.fixture(scope="module")
def detector():
    return PIIDetector()


def hidden(detector, text):
    found = [False] * len(text)
    for e in detector.analyze_text(text):
        found[e.start:e.end] = [True] * (e.end - e.start)
    return found


@pytest.mark.parametrize("after", ["", ".", ". Then call us.", ", then call.", "; or call.", "!", "?", ").", "/", "/.", "**.", "'.", "...", "\n"])
def test_whole_address_hidden_in_any_sentence(detector, after):
    before = "More details are at "
    found = hidden(detector, before + PAGE + after)
    assert all(found[len(before):len(before) + len(PAGE)])


@pytest.mark.parametrize("address", [
    "https://northwindclinic.com", "www.northwindclinic.com", "http://plans.northwind.com:8080/a/b", "https://northwindclinic.com/find?a=1&b=2",
    "http://10.2.3.4:8080/admin/users", "https://medium.com/@harrowviaduct", "https://northwindclinic.com/report#method", "https://northwindclinic.com/unit_(b)"])
def test_address_at_the_end_of_a_sentence(detector, address):
    before = "The page moved to "
    found = hidden(detector, before + address + ". Please update it.")
    assert all(found[len(before):len(before) + len(address)])
    assert not any(found[len(before) + len(address) + 1:])  # a user name may take the full stop along


@pytest.mark.parametrize("text", ["Turn it on/off.", "See section 4.2. Then sign.", "Use and/or.", "The file is saved. To see it, open the folder."])
def test_ordinary_text_stays_readable(detector, text):
    assert not [e for e in detector.analyze_text(text) if e.entity_type == "URL"]


def test_marks_inside_the_address_stay():
    assert without_sentence_marks("https://a.com/b_(c).") == "https://a.com/b_(c)"
    assert without_sentence_marks("https://a.com/b).") == "https://a.com/b"
    assert without_sentence_marks("https://a.com/v1.2/") == "https://a.com/v1.2/"
