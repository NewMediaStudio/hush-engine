"""Awkward text must not take long: no pattern may start over at every character."""

import random
import re
import time

import pytest

from hush_engine.detectors.bent_values import bent
from hush_engine.detectors.secrets_and_handles import secrets_and_handles
from hush_engine.detectors import PIIDetector
from hush_engine.detectors.address_runs import address_runs
from hush_engine.detectors.addresses import whole_addresses
from hush_engine.detectors.labelled_ids import find_columns, find_labelled_ids, whole_code
from hush_engine.detectors.lower_case import lower_case_names, lower_case_places
from hush_engine.detectors.name_evidence import names_by_position, numbers_and_usernames
from hush_engine.detectors.names_addresses import find_names_and_addresses
from hush_engine.detectors.national_numbers import find_national_numbers
from hush_engine.detectors.numbers_by_place import _arabic_codes, _context, _find, _user_names
from hush_engine.detectors.own_words import _addresses, _languages, find_in_own_language
from hush_engine.detectors.place_parts import find_place_columns, find_place_parts
from hush_engine.detectors.second_reader import read_again, still_readable, takes_back
from hush_engine.detectors.spoken_values import find_spoken_values
from hush_engine.detectors.structured import Match, find_structured
from hush_engine.detectors.word_model import find_unseen

SIZE = 5000
_UNITS = {
    "one long word": "a", "digits": "1234567890", "at signs": "a@", "apostrophes": "'", "newlines": "\n", "commas": ",", "tabs": "\t", "json": '{"a": "b", "city": 12}, ',
    "csv": "Dana Whitlock,Port Ulwick,Called back late\n", "password": "password ", "capital words": "Aaa Bbb ", "all capitals": "AAA BBB ", "joined capitals": "Aaa-Bbb-", "house numbers": "12 Aaa, ", "flats": "Flat 2, ", "passphrase": "password is aaa bbb ccc ", "birth": "born on the ", "network": "1.2.3.4,", "colons": "ab:", "номер": "дело номер ", "案号": "案号", "رقم": "القضية رقم ", "번호": "사건 번호 ", "email": "a.b@c.d.", "brazil": "Vila Rosa, 32, 61382-177 Lago / CE ", "arabic codes": "ق/1-", "pinyin": "wangxiao", "codes": "A1-", "digit groups": "4821 ", "handles": "ab_cd.", "labels": "Nome 4821-77: ", "card": "HID Card ", "digits card": "HID 123 ", "calle": "Calle de la Paz ", "straat": "Aaastraat ", "number field": "número de ", "titles": "Dr. ",
    "chat": "[10:00] Abc: hi\n",
}
TEXTS = {name: (unit * (SIZE // len(unit) + 1))[:SIZE] for name, unit in _UNITS.items()}
# The small nets read every word once, so their time grows evenly with the words. "at signs" has 5,000 of them, five times as many as
# ordinary text of this length: 0.5 s on a Mac with an M2 Max, 4.7 s on the virtual machines of GitHub, which have no matrix unit
LIMIT = {"second_reading": 8}
TEXTS["hex run"] = "".join(random.Random(1).choices("ABCDEFabcdef0123456789+/", k=SIZE))


def _widen_every_code(text):
    for m in re.finditer(r"\d+", text):
        whole_code(text, *m.span(), "ID")


def _second_reading(text):
    text = "a " * 40 + text
    found = [(m.start, m.end, m.entity_type) for m in find_unseen(text, [])] + [(i, i + 3, "PERSON") for i in range(0, len(text), 40)]
    again = read_again(text, [(*f, False) for f in found])
    still_readable(text, found, again), takes_back(text, found, again)


FUNCTIONS = {
    "second_reading": _second_reading,
    "whole_addresses": lambda t: whole_addresses(t, t), "whole_code": _widen_every_code, "find_unseen": lambda t: find_unseen("a " + t, []),
    "own_languages": lambda t: [(list(_addresses(t, x)), find_in_own_language(f"{x.sample} {t}", [(i, i + 3) for i in range(0, len(t), 40)])) for x in _languages().values()],
    "numbers_by_place": lambda t: [list(f(t, w, c, bytearray(len(t) + 1))) for c, w in _context().items() for f in (_find, lambda t, w, c, _: _user_names(t, w, c), lambda t, w, c, _: _arabic_codes(t, w))],
    "bent": lambda t: bent(t, []), "secrets_and_handles": lambda t: secrets_and_handles(t, []),
    "national_numbers": lambda t: find_national_numbers("дело 案件 " + t),
    "address_runs": lambda t: list(address_runs(t, [Match(i, i + 9, "LOCATION", 0.9, "street") for i in range(0, len(t), 40)])),
    **{f.__name__: (lambda t, f=f: list(f(t))) for f in (
        find_place_parts, find_place_columns, find_labelled_ids, find_columns, lower_case_names, lower_case_places, names_by_position, numbers_and_usernames,
        find_names_and_addresses, find_structured, find_spoken_values, find_national_numbers)},
}


@pytest.mark.parametrize("name", TEXTS)
def test_no_finder_is_slow(name):
    slow = {}
    for function, run in FUNCTIONS.items():
        start = time.process_time()
        run(TEXTS[name])
        if (seconds := time.process_time() - start) > LIMIT.get(function, 2):
            slow[function] = round(seconds, 1)
    assert not slow


@pytest.fixture(scope="module")
def detector():
    return PIIDetector()


@pytest.mark.parametrize("name", ["hex run", "capital words", "all capitals", "csv", "at signs", "password"])
def test_a_whole_scan_is_not_slow(detector, name):
    # Far above the usual half second, far below the 7 to 50 seconds these took
    start = time.process_time()
    detector.analyze_text(TEXTS[name])
    assert time.process_time() - start < 6 + (LIMIT["second_reading"] if name == "at signs" else 0)


@pytest.mark.parametrize("text,part,whole", [
    ("no. CUST-48213-AB today", "48213", "CUST-48213-AB"), ("ref AB/12.C-9 x", "9", "AB/12.C-9"), ("see ab/12-9 x", "9", "12-9"), ("a -12-9 x", "9", "12-9"),
])
def test_a_code_is_widened_as_before(text, part, whole):
    at = text.rindex(part)
    start, end = whole_code(text, at, at + len(part), "ID")
    assert text[start:end] == whole
