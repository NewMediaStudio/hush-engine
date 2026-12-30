"""Exact formats: keys, IDs, wallets and labelled sensitive details.

Every value is made up. Keys are joined from parts so that secret scanners do
not mistake them for real ones. The cases started as the research probes.
"""

import pytest

from hush_engine.detectors.structured import find_structured

BODY = "Ab12Cd34Ef56Gh78Ij90Kl12Mn34Op56Qr78St90Uv12Wx34Yz56"
KEYS = {
    "openai": "sk-" + "proj-" + BODY,
    "anthropic": "sk-" + "ant-api03-" + BODY + "-abCDefGH",
    "openrouter": "sk-" + "or-v1-" + "0a1b2c3d" * 8,
    "hugging face": "h" + "f_AbCdEfGhIjKlMnOpQrStUvWxYzAbCdEfGh",
    "github fine-grained": "github_" + "pat_11ABCDEFG0aBcDeFgHiJkL_mNoPqRsTuVwXyZ0123456789aBcDeFgHiJkLmNoPqRsTuVwXyZ01234567",
    "github classic": "gh" + "p_AbCdEfGhIjKlMnOpQrStUvWxYz0123456789",
    "gitlab": "glp" + "at-Ab12Cd34Ef56Gh78Ij90",
    "slack": "xox" + "b-123456789012-1234567890123-AbCdEfGhIjKlMnOpQrStUvWx",
    "sendgrid": "SG" + ".Ab12Cd34Ef56Gh78Ij90Kl." + BODY[:43],
    "jwt": "eyJ" + "hbGciOiJIUzI1NiJ9.eyJ" + "zdWIiOiIxMjM0NTY3ODkwIn0.dozjgNryP4J3jVmNHl0w5N_XgL0n3I9PlFUP0THsR8U",
}


def hidden(text):
    marks = [False] * len(text)
    for m in find_structured(text):
        marks[m.start:m.end] = [True] * (m.end - m.start)
    return marks


def covers(text, value):
    at = text.index(value)
    return all(hidden(text)[at:at + len(value)])


@pytest.mark.parametrize("before", ["", "My key is ", "API key: ", "OPENAI_API_KEY=", 'token="'])
@pytest.mark.parametrize("name", KEYS)
def test_whole_key_is_hidden(name, before):
    assert covers(before + KEYS[name], KEYS[name])


@pytest.mark.parametrize("text, value", [
    ("postgres://admin:S3cretPw99@db.example.com:5432/prod", "S3cretPw99"),
    ("Recovery phrase: abandon ability able about above absent absorb abstract absurd abuse access accident", "abandon ability able about above absent absorb abstract absurd abuse access accident"),
    ("Wallet 0x71C7656EC7ab88b098defB751B7401B5f6d8976F", "0x71C7656EC7ab88b098defB751B7401B5f6d8976F"),
    ("Alien Registration Number: A123-456-789", "A123-456-789"),
    ("Ontario Health Card 1234-567-897-AB", "1234-567-897-AB"),
    ("RAMQ: TREM 1234 5678", "TREM 1234 5678"),
    ("PAN: ABCPE1234F", "ABCPE1234F"),
    ("HEGG560427MVZRRL04", "HEGG560427MVZRRL04"),
    ("P<CANMARTIN<<SARAH<<<<<<<<<<<<<<<<<<<<<<<<<<<\nZE000509<9CAN8501019F2301147<<<<<<<<<<<<<<08", "ZE000509<9CAN8501019F2301147<<<<<<<<<<<<<<08"),
    ("Religion: Muslim", "Muslim"),
    ("Immigration status: asylum seeker", "asylum seeker"),
    ("Ethnicity: Hispanic or Latino", "Hispanic or Latino"),
    ("Sexual orientation: bisexual", "bisexual"),
    ("Patient is 14 weeks pregnant", "14 weeks pregnant"),
    ("Convicted of aggravated assault in 2019", "aggravated assault"),
    ("She is transgender", "transgender"),
])
def test_value_is_hidden(text, value):
    assert covers(text, value)


@pytest.mark.parametrize("text", [
    "Religion: N/A", "Immigration status: ____", "The history of religion: a short study of belief",
    "Please pick a race, then meet us at the finish line.", "sk-learn-contrib-extension-package",
    "the quick brown fox jumps over the lazy dog and then runs away home",
    "Order A1234567 shipped", "SECTION TWO OF THE PLAN DOCUMENT",
])
def test_ordinary_text_is_left_alone(text):
    assert find_structured(text) == []
