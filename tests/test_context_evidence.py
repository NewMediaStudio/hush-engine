"""Places, names and times found by the words and the layout around them. All values are invented."""

import re

import pytest

from hush_engine.detectors.addresses import whole_addresses
from hush_engine.detectors.context_evidence import names, places, whole_times
from hush_engine.detectors.place_parts import find_place_parts


def left(text, matches):
    for m in matches:
        text = text[:m.start] + "#" * (m.end - m.start) + text[m.end:]
    return re.sub("#+", "#", text)


@pytest.mark.parametrize("text,expected", [
    ("The depot is located in Yelmar. We open at nine.", "The depot is located in #. We open at nine."),
    ("He moved from the city of St. Orwin last year.", "He moved from the city of # last year."),
    ("Made in Yelmar, Upper Dorne, Germany. Offices are closed.", "Made in #, #, Germany. Offices are closed."),
    ("Our base: Yelmar, Upper Dorne, Germany, 73915.", "Our base: #, #, Germany, #."),
    ("Shipped to Yelmar, Iowa today.", "Shipped to #, # today."),
    ("Ask in Yelmar, 61874, for the key.", "Ask in #, for the key."),
    ("The postcode for this office is 48213.", "The postcode for this office is #."),
    ("An office in **Dorne County**, **Iowa**, **USA**, is open.", "An office in **#**, **#**, **USA**, is open."),
    ("Kielo\nNorth Dorne\n73915\n", "#\n#\n#\n"),
    ("Lipova 12\n1000 Kranjek\nSlovenia", "#\n#\nSlovenia"),
])
def test_places(text, expected):
    assert left(text, places(text)) == expected


@pytest.mark.parametrize("text", [
    "We sell in France, Spain, Italy.", "The state of emergency ended.", "The state of the art is the goal.", "Revenue, 45000.",
    "In March, 45000 people came.", "The files are located in Google Drive.", "The zip file has 2024 entries", "Total\n73915",
])
def test_no_places(text):
    assert not list(places(text))


@pytest.mark.parametrize("text,value", [
    ("The depot is at Al Morva Street 45.", "Al Morva Street 45"), ("Ship to King Harlow Road, Bldg 7 in Yelmar", "King Harlow Road, Bldg 7"),
    ("She lives at Ulitsa Belova, 9.", "Ulitsa Belova, 9"), ("Send it to Lipova cesta 18, please", "Lipova cesta 18"),
    ("He resides at Villa 12, Al Morva Street in town.", "Villa 12, Al Morva Street"), ("He resides at Ermouli 56.", "Ermouli 56"),
    ("Yulmok Foundation\n\n75 Yulmok-ro\n", "75 Yulmok-ro"), ("Inspection at 88 Fox Ln 1873 was done.", "88 Fox Ln 1873"),
])
def test_streets_with_the_number_last(text, value):
    assert any(value in text[m.start:m.end] for m in whole_addresses(text))


@pytest.mark.parametrize("text", ["We met in Kovarna 12 days ago.", "Lives in Yelmar 3 months.", "On Main Street 12 people came.", "Stored at Zone 7."])
def test_no_streets(text):
    assert not whole_addresses(text)


@pytest.mark.parametrize("text,expected", [
    ("Lunara Vossk wrote from lvossk@example.org. Vossk is well.", "# wrote from lvossk@example.org. # is well."),
    ("Write to Tuomari at tuomari@example.org", "Write to # at tuomari@example.org"),
    ("My first name is Tuomari and my last name is Le.", "My first name is # and my last name is #."),
    ("I, Ostrin Falke, born in May, agree.", "I, #, born in May, agree."),
    ("Hi Tessaly,\n\nAll is fine.\n\nSincerely,\nNomvula M.", "Hi #,\n\nAll is fine.\n\nSincerely,\n#"),
    ("Officer Ratkov took the statement.", "Officer # took the statement."),
    ("**Presenter:** Kerrin Galvo\n", "**Presenter:** #\n"),
])
def test_names(text, expected):
    assert left(text, names(text)) == expected


@pytest.mark.parametrize("text", ["Hi Team,", "Contact Support Team at support@example.org", "Regards,\nCustomer Service", "Host: Server\n", "The file name is Report.", "Officer Training is on Monday.", "Judge Panel, room 2"])
def test_no_names(text):
    assert not list(names(text))


@pytest.mark.parametrize("text,part,expected", [
    ("Due Mon, 15 Oct 2024.", "15 Oct 2024", "Due #."),
    ("On the 15th day of July, 2024", "July, 2024", "On the #"),
    ("at 10:35:45 PM EST sharp", "10:35:45", "at # sharp"),
    ("log 14:23:00.001 ok", "14:23:00", "log # ok"),
    ("log 18:23:45Z ok", "18:23", "log # ok"),
    ("Signed on 20240915.", "", "Signed on #."),
])
def test_whole_times(text, part, expected):
    at = text.index(part)
    assert left(text, whole_times(text, [(at, at + len(part))] if part else [])) == expected


def test_two_column_table():
    text = "| **Destination City** | Yelmar |\n| Postcode | 62010 |\n| State | active |"
    assert left(text, find_place_parts(text)) == "| **Destination City** | # |\n| Postcode | # |\n| State | active |"
