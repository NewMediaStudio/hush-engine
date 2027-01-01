"""Words of a form, units and names in code are not private. Real names that are also such words stay hidden."""

import pytest

from hush_engine.detectors.tidy_finds import clear_mistake


@pytest.mark.parametrize("kind, text, value", [
    ("PERSON", "| Price | $20 |", "Price"), ("PERSON", "Subscriber: active", "Subscriber"), ("PERSON", "| CAS Number | 64-17-5 |", "CAS Number"), ("LOCATION", "Zip Code:", "Zip Code"),
    ("USERNAME", "a cable of 20ft", "20ft"), ("USERNAME", "the field mac_address is empty", "mac_address"), ("USERNAME", "signed with HS256", "HS256"),
    ("USERNAME", "call requests.post with it", "requests.post"), ("ID", "over IPv4 only", "IPv4"),
])
def test_mistakes(kind, text, value):
    assert clear_mistake(kind, value, text, text.index(value))


@pytest.mark.parametrize("kind, text, value", [
    ("PERSON", "Ms. Price called", "Price"), ("PERSON", "Price said the boat is for sale.", "Price"), ("PERSON", "Price, Petra", "Price"), ("PERSON", "Ola Farmer", "Farmer"), ("PERSON", "Petra Price", "Petra Price"),
    ("USERNAME", "username: blue_table", "blue_table"), ("USERNAME", "petra_quill wrote", "petra_quill"), ("USERNAME", "zorvan77", "zorvan77"),
    ("CREDENTIAL", "password: payload", "payload"), ("FINANCIAL", "$300", "$300"),
])
def test_still_hidden(kind, text, value):
    assert not clear_mistake(kind, value, text, text.index(value))
