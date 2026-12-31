"""Addresses are found from the first digit to the postcode, however rare the street word."""

import pytest

from hush_engine.detectors.addresses import find_addresses, whole_addresses


def longest(text):
    return max((text[m.start:m.end].strip(" .") for m in whole_addresses(text)), key=len, default=None)


@pytest.mark.parametrize("before, address, after", [
    ("Left at ", "8573 Dorsaby Extensions Apt. 123, New Kesden, WY 12345", " by mistake."),
    ("She lives at ", "77 Morden Shoals", " for now"),
    ("Ship to:\n", "412 N Vexton Trafficway Suite 9\nPort Galmont, OH 72666-0012", "\n\nThanks"),
    ("Damage at ", "19 Quinsby Run, Calbatonville", " on the ground floor."),
    ("Our office is at ", "40 Kesrick Pike, Lake Tarmont, ON M4C 2B7", ". It is closed."),
    ("", "Flat 3, 12 Vexton Lane, Kesborough, LS1 4AB", ""),
    ("Close to ", "Dorsickstraße 12a, 10115 Morheim", ", behind the station"),
    ("", "5 bis rue de la Vextonne, 75002 Dorville", ""),
    ("Envíos a ", "Calle Dorsal 5, 28013 Morena", "."),
    ("", "Keldergracht 113, 1015 CJ Vexdam", " (rear)"),
    ("", "Unit 4471 Box 0912\nAPO AE 09321", ""),
    ("the parcel went to ", "8573 dorsaby extensions apt. 123, new kesden, wy 12345", " by mistake"),
    ("SENT TO ", "8573 DORSABY EXTENSIONS APT. 123, NEW KESDEN, WY 12345", ""),
    ("sent to ", "8573 Dorsaby Shoals Kesden WY 12345", ""),
])
def test_all_of_it(before, address, after):
    assert longest(before + address + after) == address


@pytest.mark.parametrize("text", [
    "Chapter 3 Key Points about teamwork",
    "In 2020 Global Summit guests arrived.",
    "We tried 5 different ways to solve 3 main points.",
    "The 10 Best Practices, Lessons and Tools",
    "It took 15 Minutes. Then 20 Students left.",
])
def test_not_an_address(text):
    assert not find_addresses(text) and not whole_addresses(text)


def test_a_person_after_a_street_is_no_town():
    text = "They met at 12 Fox Street, Anna said."
    assert longest(text) == "12 Fox Street"


def test_long_text_without_an_address_is_quick():
    import time
    text = "1 Aa Bb Cc Dd Ee Ff, " * 2000
    began = time.process_time()
    whole_addresses(text)
    assert time.process_time() - began < 10
