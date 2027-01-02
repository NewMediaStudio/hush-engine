"""Values written loosely, bent by a scan, or covered only in part. All examples are invented."""

import pytest

from hush_engine.detectors.bent_values import bent


def hidden(text, seen=()):
    spans = [(text.index(v), text.index(v) + len(v), k) for v, k in seen]
    return {text[m.start:m.end] for m in bent(text, spans)}


@pytest.mark.parametrize("text, value", [
    ("mail me: ulla.brandt at oakbarn dot example", "ulla.brandt at oakbarn dot example"),
    ("write to ulla.brandt (at) oakbarn.example", "ulla.brandt (at) oakbarn.example"),
    ("write to ulla_brandt @ oakbarn.example", "ulla_brandt @ oakbarn.example"),
    ("mail u.brandt@oakbarn\n.example now", "u.brandt@oakbarn\n.example"),
    ("You can contact us at helpdeskoakbarn.co.uk. Next,", "helpdeskoakbarn.co.uk"),
    ("email ullabrandtoakbarn.example", "ullabrandtoakbarn.example"),
    ("see https://oakbarn.example/ field/soil-report now", "https://oakbarn.example/ field/soil-report"),
    ("on https://oak barn.example for more", "https://oak barn.example"),
    ("home ip is 198.51.100 .9, please", "198.51.100 .9"),
    ("from 10,9,8,77 in the scan", "10,9,8,77"),
    ("mob 0 7 7 0 0 9 0 0 1 2 3", "0 7 7 0 0 9 0 0 1 2 3"),
    ("phone: ask first, 555 - 01 23", "555 - 01 23"),
    ("Tel: 555 OI23", "555 OI23"),
    ("call five five five oh one two three", "five five five oh one two three"),
    ("desk x4410, back soon", "x4410"),
    ("| Work Order Number     | 604118277   |", "604118277"),
    ("a=b; _ga=GA1.2.1849320011.1700991; path=/", "_ga=GA1.2.1849320011.1700991"),
    ("Shipper: Harlow, Birch and Stone Co. Ltd.", "Harlow, Birch and Stone"), ("contact us at helpdeskoakbarn.co.il.", "helpdeskoakbarn.co.il"), ("Flag: Trinidad and Tobago", "Trinidad and Tobago"),
    ("shield #20931", "#20931"),
    ("pp no. 533 902 117 (old)", "533 902 117"),
])
def test_loose_shapes(text, value):
    assert value in hidden(text)


@pytest.mark.parametrize("text, seen, rest", [
    ("staff no 30415 swapped with 30576", [("30415", "EMPLOYEE_ID")], "30576"),
    ("ping 10.8.0.6 / 10.8.0.9 fails", [("10.8.0.6", "IP_ADDRESS")], "10.8.0.9"),
    ("address (451/7 Gorse Pocket)", [("Gorse Pocket", "LOCATION")], "451/7 "),
    ("at 3½ Gorse Alley", [("Gorse Alley", "LOCATION")], "3½ "),
    ("by calling 11 54 9 11 5550-1234", [("5550-1234", "PHONE_NUMBER")], "11 54 9 11 "),
    ("Shipment UID-QWERTZ01 left", [("QWERTZ01", "ID")], "UID-"),
    ("Host: Ulla, 555-0123", [("Ulla", "PERSON")], "555-0123"),
])
def test_the_rest_of_a_find(text, seen, rest):
    assert rest in hidden(text, seen)


@pytest.mark.parametrize("text, seen", [
    ("We meet at noon and look at the dot on the map", ()), ("Look at oakbarn.example for prices", ()), ("Our mail server is slow", ()), ("e-mail us for help. Thanks", ()),
    ("version 10,4 and 18,77", ()), ("The server took 1.2 to 3.4 s", ()), ("the host has 4, 8, 16, 32 cores", ()), ("call us in 2 or 3 days", ()),
    ("The number of visits from 2019 - 2024 - 2025", ()), ("one two three four five six seven", ()), ("zoom x100 lens", ()), ("Work order number is at the top", ()),
    ("Policy no 3 applies", ()), ("staff 12 hours", ()), ("in May 2026 Gorse Road opened", [("Gorse Road", "LOCATION")]), ("rooms 101 and 102", [("101", "ID")]),
    ("for $40 Gorse Alley", [("Gorse Alley", "LOCATION")]),
])
def test_ordinary_text_stays(text, seen):
    assert hidden(text, seen) == set()


@pytest.mark.parametrize("text", ["Version 4.10.2.1 fixes the crash, update from 4.9.0.3 first.", "x200 zoom, x1000 magnification on the microscope."])
def test_versions_and_zoom_stay(text):
    assert not bent(text, [])
