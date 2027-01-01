"""Numbers, codes and handles without a label beside them. All values are invented."""

import time

import pytest

from hush_engine.detectors import PIIDetector
from hush_engine.detectors.free_codes import find_free_codes, rest_of_codes, same_again


@pytest.fixture(scope="module")
def detector():
    return PIIDetector()


def redact(detector, text):
    out = list(text)
    for e in detector.analyze_text(text):
        out[e.start:e.end] = "█" * (e.end - e.start)
    return "".join(out)


@pytest.mark.parametrize("text, values", [
    # by shape
    ("We spoke to W-482193-K this morning", ["W-482193-K"]),
    ("Meeting notes for ID-48-R and SHOP-482193", ["ID-48-R", "SHOP-482193"]),
    ("Sent from K48-2193-551-20 to 48-219355-71", ["K48-2193-551-20", "48-219355-71"]),
    ("Q376-Z8292-In has left the building", ["Q376-Z8292-In"]),
    ("It was 4KW8N1T7Q2M5 all along", ["4KW8N1T7Q2M5"]),
    ("Thanks to H4821R907 we know", ["H4821R907"]),
    ("QXKWRT-BNAZLP arrived on Monday", ["QXKWRT-BNAZLP"]),
    # mentioned in passing
    ('Her order "48/2177/93" was lost', ["48/2177/93"]),
    ("Ticket #48217 is a duplicate of #48102", ["48217", "48102"]),
    ("I called about 4821776 twice already", ["4821776"]),
    ("Yes, my number is 48 21 77 and the other one 4821.77.93", ["48 21 77", "4821.77.93"]),
    ("Your order 482176 has shipped, case 48217 is open", ["482176", "48217 "]),
    # the same value again
    ("Customer ID: CUST-48213-AB. We sent 48213 a mail and CUST 48213 AB replied", ["CUST-48213-AB", "sent 48213", "CUST 48213 AB"]),
    ("Order no 4821-77 is late; 482177 was paid", ["4821-77", "482177"]),
    ("Account number: 77482193. Use the one ending in 2193.", ["77482193", "2193"]),
    ("Booking reference: QXKTLM. Later QXKTLM was cancelled", ["QXKTLM"]),
    # handles
    ("My Instagram is quietfox and hers is Instagram: river.garden", ["quietfox", "river.garden"]),
    ("Dm quietfox on X, or find me as river_garden on Snapchat", ["quietfox", "river_garden"]),
    ("Thanks to @marshmallowfan for the tip", ["marshmallowfan"]),
    ("Written by u/quiet-fox and foxy#4821", ["quiet-fox", "foxy#4821"]),
    ("Version 2 was released by kevinkerr last week", ["kevinkerr"]),
    # passports
    ("His passport has expired. The new one is 482193377.", ["482193377"]),
    ("Travel document C48X21T93 was checked at the gate", ["C48X21T93"]),
    ("P<GBRHOLT<<ANNA<MAY<<<<<<", ["HOLT", "ANNA"]),
    # codes sent to a phone, phones
    ("482193 is your login code", ["482193"]),
    ("Two-factor authentication code for user gholt: 4821", ["4821"]),
    ("Ring (0191) 4960032 or 236 049 8832", ["4960032", "236 049 8832"]),
    ("Note: 0482 563 178, 01632 960 032, 04 82 17 73 01 or 1300 482 177 answered", ["563 178", "960 032", "17 73 01", "482 177"]),
    ("Employees E-4821 and K-4822 were absent, technician 48217 was not", ["E-4821", "K-4822", "48217"]),
    ("Approved by E-4821 and assigned to KH/4821", ["E-4821", "KH/4821"]),
    # addresses on a network
    ("Blocked: 84.12.9.0/24, 84.12.9.10-84.12.9.55, 84.12.9.10-55, 84.12.9.* and 84.12.9.10:443", ["84.12.9.0/24", "84.12.9.55", "10-55", "84.12.9.*", "84.12.9.10"]),
])
def test_hides(detector, text, values):
    shown = redact(detector, text)
    for value in values:
        assert value not in shown, shown


@pytest.mark.parametrize("text", [
    "Instagram is popular and Twitter is down. The social isolation of 2020.",
    "The workshop began by thanking each of the residing members; robberies fell.",
    "The network 10.0.0.0/8 and 192.168.1.0/24 are private.",
    "WH-1000XM4 headphones, RTX 4090 card, M3 screws",
    "@property\ndef size(self): pass\n@Override\npublic void run()",
    "Your order #48217 will ship soon.",
    "Orders rose 4821 to a new high. Order 66 parts.",
    "The code is easy to read. Order in the court, case in point.",
])
def test_leaves_ordinary_text_alone(text):
    assert not find_free_codes(text)


@pytest.mark.parametrize("piece", ["3af9", "4", "a", "A1", "a@", "@a ", "A1-", "ID-48213-A ", "passport A4821933 ", "by gholtby ", "instagram ", "1.2.3.4-", "order #48213, ", "my number is 48 ", "P<GBR"])
def test_stays_fast(piece):
    text = (piece * 20000)[:20000]
    start = time.process_time()
    found = find_free_codes(text)
    same_again(text, found)
    rest_of_codes(text, found)
    assert time.process_time() - start < 1
