"""tools/write_documents.py: every value it puts in is marked, and so is what the model made up."""
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
import write_documents as w  # noqa: E402

VALUES = {"0.first": "Odalys", "0.last": "Ferncastle", "0.nick": "Oda", "0.staff": "KT-4471", "0.email": "odalys.ferncastle@rivermoon.example", "plain0": "room 2.14"}
TEXT = "Oda here. Odalys Ferncastle (KT-4471) moved to room 2.14, write to odalys.ferncastle@rivermoon.example. Case 88213 is closed. Oda's desk is free."


def test_values_become_slots():
    text = w.template(TEXT, VALUES)
    assert text.startswith("{{0.nick}} here. {{0.first}} {{0.last}} ({{0.staff}}) moved to {{plain0}}, write to {{0.email}}.")
    assert "{{0.nick}}'s desk" in text


def test_the_same_values_give_the_same_text():
    text, spans, parts = w.fill({"text": w.template(TEXT, VALUES), "values": VALUES}, random.Random(1), same=True)
    assert text == TEXT
    found = {text[a:b]: part for (a, b, _), part in zip(spans, parts)}
    assert found["Oda"] == "nick" and found["KT-4471"] == "staff" and found["88213"] == "unsure"
    assert "room 2.14" not in found


def test_new_values_are_marked_where_they_stand():
    d = {"text": w.template(TEXT, VALUES), "values": VALUES}
    text, spans, parts = w.fill(d, random.Random(2))
    assert "Ferncastle" not in text and "room 2.14" in text
    assert parts.count("nick") == 2 and len({text[a:b] for (a, b, _), part in zip(spans, parts) if part == "nick"}) == 1


def test_a_value_written_again_in_another_case_is_unsure():
    text, spans, parts = w.fill({"text": w.template(TEXT + " ask ferncastle about the room", VALUES), "values": VALUES}, random.Random(2))
    assert "unsure" in [part for (a, b, _), part in zip(spans, parts) if text[a:b].lower() == "ferncastle"]


def test_places_the_model_made_up_are_unsure_and_ordinary_words_are_not():
    docs = [{"text": "the timestamp is late", "values": {}}] * 3
    text, spans, _ = w.fill({"text": "Timestamp: Monday. The van left Quillfern Drive for Quorrington.", "values": {}}, random.Random(2), ordinary=w.ordinary_words(docs))
    assert [text[a:b] for a, b, _ in spans] == ["Quillfern Drive", "Quorrington"]


def test_years_and_amounts_are_ordinary_where_nobody_is_named():
    d = {"text": "Annual Report 2031. Opens 08:15, costs 1,250.00, ticket 88213.", "values": {}}
    marked = [[t[a:b] for a, b, _ in spans] for t, spans, _ in (w.fill({**d, **more}, random.Random(1), ordinary={"annual", "report", "opens"}) for more in ({"nobody": True}, {}))]
    assert [x.rstrip(".,") for x in marked[0]] == ["88213"] and len(marked[1]) == 4


def test_a_street_without_its_house():
    for address, street in {"14 Quillfern Drive": "Quillfern Drive", "Calle de Aguado 24": "Calle de Aguado", "5 Puke Street, RD 2": "Puke Street", "15, Raman Path": "Raman Path", "9 Steven Estates Apt. 6": "Steven Estates", "Block 19 Lot 3": "Block 19 Lot 3", "po box 9": "po box 9"}.items():
        assert w.bare_street(address) == street, address


def test_the_prompt_holds_the_values():
    for seed in range(50):
        prompt, values = w.situation(random.Random(seed))
        assert values and all(v in prompt for v in values.values())
