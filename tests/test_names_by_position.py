"""Names that no list knows, found by the words around them."""

import pytest

from hush_engine.detectors.name_evidence import names_by_position


def names(text):
    return {text[m.start:m.end] for m in names_by_position(text)}


@pytest.mark.parametrize("text, name", [
    ("Ask Zeldra about the invoice, she keeps the receipts.", "Zeldra"),
    ("On behalf of the Vexmoor family, thank you.", "Vexmoor"),
    ("I told Zeldra's teacher that he would be absent.", "Zeldra"),
    ("Give it to Zeldrick when he comes back.", "Zeldrick"),
    ("Sent from my phone\n\nZeldra Vexmoor\nSales assistant", "Zeldra Vexmoor"),
    ("Vexmoor, Zeldra\nQuandrel, Oberic", "Vexmoor, Zeldra"),
    ("The doctor says Zeldra Vexmoor was diagnosed with asthma.", "Zeldra Vexmoor"),
])
def test_found(text, name):
    assert name in names(text)


@pytest.mark.parametrize("text", [
    "Ask Google about the weather.", "The Marketing team asked for it.", "Tell Management that it is late.", "Design Thinking\n\nMind Mapping",
    "France, Germany\nItaly, Spain", "We thank Everyone for coming.", "Hello World",
])
def test_left_alone(text):
    assert not names(text)
