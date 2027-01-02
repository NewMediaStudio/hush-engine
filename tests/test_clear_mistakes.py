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
    ("USERNAME", "username: blue_table", "blue_table"), ("USERNAME", "petra_quill wrote", "petra_quill"), ("USERNAME", "zorvan77", "zorvan77"), ("USERNAME", "status: self-employed", "self-employed"),
    ("CREDENTIAL", "password: payload", "payload"), ("FINANCIAL", "$300", "$300"),
])
def test_still_hidden(kind, text, value):
    assert not clear_mistake(kind, value, text, text.index(value))


@pytest.mark.parametrize("kind, value, source, wrong", [
    ("ID", "500.00", "word_model", True), ("ID", "92/100", "word_model", True), ("ID", "001", "column_unique", True), ("ID", "00417", "column_unique", False), ("ID", "4417820", "word_model", False),
    ("DATE_TIME", "3000", "word_model", True), ("DATE_TIME", "1001-2000", "word_model", True), ("DATE_TIME", "1987", "word_model", False), ("DATE_TIME", "1730", "word_model", False), ("DATE_TIME", "2024-2025", "word_model", False),
    ("DATE_TIME", "1st of each month", "word_model", True), ("DATE_TIME", "3 May", "word_model", False),
    ("IP_ADDRESS", "255.255.255.0", "ipv4", True), ("IP_ADDRESS", "192.168.1.7", "ipv4", False),
])
def test_numbers(kind, value, source, wrong):
    assert clear_mistake(kind, value, f"It says {value} here", 8, source) == wrong


def test_words_as_passwords():
    assert clear_mistake("CREDENTIAL", "Click-Through", "the Click-Through rate", 4)
    assert not clear_mistake("CREDENTIAL", "click-through", "password: click-through", 10)
    assert not clear_mistake("CREDENTIAL", "click-through", "the password is click-through", 16)
