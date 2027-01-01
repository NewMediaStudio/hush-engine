"""Addresses after words that announce one. All places are invented."""

import pytest

from hush_engine.detectors.told_addresses import told_addresses


def hidden(text):
    return {i for m in told_addresses(text) for i in range(m.start, m.end)}


@pytest.mark.parametrize("before,address,after", [
    ("She resides at ", "5 Harrow viaduct, Lambley", "."), ("**Address:** ", "41/118, Tamba Chowk, Kalipur, Kerala", "\nPhone: 1"),
    ("Your order is on its way to ", "Ottoline heights, Port Harlow", "."), ("The office is located at ", "H.No. 318 Tamba Path, Kalipur", "."),
    ("Shipper: Maude Tilling, ", "529, Tamba Path, Kalipur, Nagaland", ". Contact: x"), ("Consignee: ", "65, Haldar Nagar", "\nItems: 1"),
    ("He lives at ", "3 Everard neck", ", contactable later"), ("residing at ", "Suite 044, Adair Extension, Tylerford", "."),
    ("Payments go to us at ", "217 Reeve via, QX4 7ZP, South Kimble", "\n"), ("Customer: ", "3 Smithers centers", ", 45 items"),
    ("**Location:** ", "Wilsonbury", "\n"), ("**Postcode:**\n", "5108", "\n"), ("Mia resides at ", "6134", "."),
])
def test_whole_address(before, address, after):
    found, start = hidden(before + address + after), len(before)
    assert not [c for i, c in enumerate(address, start) if c.isalnum() and i not in found]
    assert not [i for i in found if i >= start + len(address) and after[i - start - len(address)].isalnum()]


@pytest.mark.parametrize("text", [
    "The office opens at 9, Monday to Friday.", "We looked at 3 options, 2 of them good.", "Quantity on Hand: 500, Reorder Point: 100", "Connected at IP 151 on port 80",
    "The team met at 10 Downtown staff were there.", "Visit us for 20 percent off, today only.", "Address the 3 open points, then close.", "Location: Remote", "It was sent to 12 members, 3 guests and the board.",
])
def test_ordinary_text_stays(text):
    assert not hidden(text)
