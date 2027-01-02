"""Names that are also ordinary words: the words around them decide."""

import pytest

from hush_engine.detectors import PIIDetector

AROUND = "The note below was left on the table in the small office. Nobody has answered it yet.\n\n"


@pytest.fixture(scope="module")
def detector():
    return PIIDetector()


def hidden(detector, text, word, which=0):
    full = AROUND + text
    at = -1
    for _ in range(which + 1):
        at = full.index(word, at + 1)
    found = [e for e in detector.analyze_text(full) if e.entity_type == "PERSON"]
    return all(any(e.start <= i < e.end for e in found) for i in range(at, at + len(word)))


@pytest.mark.parametrize("text, name", [
    ("Could you ask Hazel whether the van is free?", "Hazel"),
    ("Later that day Reed wrote back with two corrections.", "Reed"),
    ("Mr Bean has the keys to the cellar.", "Bean"),
    ("I spoke to Dr. Savage about the results.", "Savage"),
    ("Hey Bill, did the plumber come?", "Bill"),
    ("Let me know if that works.\n\nCheers,\nBrook", "Brook"),
    ("The cake was lovely! - Poppy", "Poppy"),
    ("Assignee: Chase\nPriority: low", "Chase"),
    ("Prepared by: Amber Steel\nVersion: 3", "Amber Steel"),
    ('{"author": "Hope Buyers", "stars": 4}', "Hope Buyers"),
    ("| Employee | Shift |\n|---|---|\n| Joy | early |\n| Miles | late |", "Miles"),
    ("Name\tRole\nPearl Fields\tcleaner\nGene Wood\tporter", "Gene Wood"),
    ("Who is coming:\n1. Hope\n2. Jack\n3. Autumn", "Autumn"),
    ("Penny: can you open the door?\nme: two minutes", "Penny"),
    ("Has Robin signed the lease yet?", "Robin"),
    ("According to Baker, the lock was already broken.", "Baker"),
    ("Price said the boat is for sale.", "Price"),
    ("Summer and her sister run the bakery.", "Summer"),
])
def test_people(detector, text, name):
    assert hidden(detector, text, name)


@pytest.mark.parametrize("text, word", [
    ("Mark the box next to your answer.", "Mark"),
    ("Will you be at the office on Monday?", "Will"),
    ("The report is due in May 2026.", "May"),
    ("May I open the window?", "May"),
    ("Young people pay half.", "Young"),
    ("Price: 20 per box", "Price"),
    ("Banks are closed on Sunday.", "Banks"),
    ("Bill the client at the end of the month.", "Bill"),
    ("Grant access to the folder before noon.", "Grant"),
    ("In Summer the pool is open until nine.", "Summer"),
    ("Green paint, two cans", "Green"),
    ("## Grace Period", "Grace"),
    ("**Young Adults**", "Young"),
    ("## Price List", "Price"),
    ("The Price is fixed until the end of the year.", "Price"),
    ("A field called Price is missing in the export.", "Price"),
    ("To do:\n- Park the van\n- Bill the client\n- Mark the boxes", "Mark"),
    ("| Item | Price |\n|---|---|\n| Rice | 2.00 |\n| Salt | 1.00 |", "Rice"),
    ("Hope Street is closed for repairs.", "Hope Street"),
    ("**Were the rooms clean?**\n- Good\n- Fair\n- Poor", "Fair"),
])
def test_words(detector, text, word):
    assert not hidden(detector, text, word)


def test_every_mention_of_a_proven_name(detector):
    text = "Ms. Large came first. Later Large left the room, and nobody saw Large again."
    assert all(hidden(detector, text, "Large", n) for n in range(3))


def test_an_email_address_proves_the_name(detector):
    assert hidden(detector, "Keys: rose.field@example.com\nThe second set is with Rose until Friday.", "Rose")


def test_a_proven_name_may_still_be_a_word(detector):
    text = "Mark Temple called. Mark the box, then give the form to Mark."
    assert hidden(detector, text, "Mark", 0) and hidden(detector, text, "Mark", 2)
    assert not hidden(detector, text, "Mark", 1)


def test_a_faith_stays_hidden(detector):
    full = AROUND + "She told the school about her Christian values and asked for a free Sunday."
    at = full.index("Christian")
    assert any(e.start <= at and at + 9 <= e.end for e in detector.analyze_text(full))
