"""Streets, towns, regions and postcodes that stand alone in fields, tables and text."""

import pytest

from hush_engine.detectors.addresses import whole_addresses
from hush_engine.detectors.place_parts import find_place_columns, find_place_parts, kind_of


def found(text):
    return [text[m.start:m.end] for m in find_place_parts(text) + find_place_columns(text)]


@pytest.mark.parametrize("key,kind", [
    ("homeCity", "city"), ("billing.zip", "code"), ("Zip/Postal Code", "code"), ("ADDRESS_LINE_1", "street"), ("State/Province", "region"), ("Town or city", "city"),
    ("shipping_postcode", "code"), ("line1", "street"), ("ip_address", None), ("Email address", None), ("macAddress", None), ("capacity", None), ("zip_file", None), ("line", None),
])
def test_what_a_field_holds(key, kind):
    assert kind_of(key) == kind


@pytest.mark.parametrize("text,values", [
    ('{"street": "12 Tarvell Loop", "city": "Port Ulwick", "state": "OH", "zip": "44210"}', ["12 Tarvell Loop", "Port Ulwick", "OH", "44210"]),
    ("<city>Port Ulwick</city><zipCode>44210</zipCode>", ["Port Ulwick", "44210"]),
    ("City: Port Ulwick\nState: Ohio\nZIP: 44210", ["Port Ulwick", "Ohio", "44210"]),
    ("name,city,zip\nAnn,Port Ulwick,44210", ["Port Ulwick", "44210"]),
    ("name\tstreet\ttown\nAnn\t12 Tarvell Loop\tUlwick", ["12 Tarvell Loop", "Ulwick"]),
    ("INSERT INTO t (name, city, zip) VALUES ('Ann', 'Port Ulwick', '44210')", ["Port Ulwick", "44210"]),
    ("Agent: what's your postcode?\nCaller: it's 44210", ["44210"]),
    ("Postal code\n44210", ["44210"]),
    ("He was born in Ulwick and lives in Port Tarvell.", ["Ulwick", "Port Tarvell"]),
    ("Address: 12 Tarvell Loop, and the bell is broken", ["12 Tarvell Loop"]),
])
def test_parts(text, values):
    assert set(values) <= set(found(text))


@pytest.mark.parametrize("text", [
    '{"state": "active", "code": "44210", "region": "eu-west-1", "city": null}', "City: required\nState: required\nZip: required", "State: OK", "Address: see attached form.",
    "ip_address=10.20.30.40", "CREATE TABLE places (street TEXT, city TEXT, zip CHAR(5));", "Postal code format: five digits.", "He lives in the city.", "She was born in March.",
    "def label(street, city, zip_code):\n    return street", "size,zip_pocket\n12,yes",
])
def test_not_parts(text):
    assert found(text) == []


@pytest.mark.parametrize("text,value", [
    ("Write to Rose Cottage, Tarvell Lane, Ulwick, XN11 5GZ.", "Rose Cottage, Tarvell Lane, Ulwick, XN11 5GZ"),
    ("It stands at 446 Highway 3 South, Ulwick, OH 44210.", "446 Highway 3 South, Ulwick, OH 44210"),
    ("Send it to Post Office Box 771, Ulwick, OH 44210.", "Post Office Box 771, Ulwick, OH 44210"),
    ("Flat 11\nVenx Court\nTarvell Close\nUlwick\nKent\nL3 6HZ", "Flat 11\nVenx Court\nTarvell Close\nUlwick\nKent\nL3 6HZ"),
    ("ADR;TYPE=home:;;12 Tarvell Loop;Ulwick;OH;44210;USA", "12 Tarvell Loop;Ulwick;OH;44210;USA"),
    ("N3*12 Tarvell Loop~\nN4*Ulwick*OH*44210~", "12 Tarvell Loop~\nN4*Ulwick*OH*44210"),
    ("the Tenant, who for now lives at 12\nTarvell Loop, Ulwick, OH 44210", "Tarvell Loop, Ulwick, OH 44210"),
])
def test_whole(text, value):
    hidden = set()
    for m in whole_addresses(text, text):
        hidden.update(range(m.start, m.end))
    at = text.index(value)
    assert set(range(at, at + len(value))) <= hidden
