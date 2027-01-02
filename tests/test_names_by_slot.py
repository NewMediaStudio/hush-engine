"""Names told by their place in loose English. All examples are invented."""

import pytest

from hush_engine.detectors.names_by_slot import names_by_slot


def hidden(text, seen=()):
    return sorted({text[m.start:m.end] for m in names_by_slot(text, list(seen))})


@pytest.mark.parametrize("text, name", [
    ("pls fwd this to Okwuosa before noon", "Okwuosa"),
    ("Handed over to Vestergard, all quiet.", "Vestergard"),
    ("Room 7 - Hollingbrook - no nuts", "Hollingbrook"),
    ("Desk 12: Vestergard", "Vestergard"),
    ("On call: Hollingbrook x218", "Hollingbrook"),
    ("Driver Okwuosa, truck 9", "Okwuosa"),
    ("sgt okwuosa has the log", "okwuosa"),
    ("coach vestergard wants the forms", "vestergard"),
    ("okwuosa said she would bring it", "okwuosa"),
    ("my dad (Okwuosa) was there", "Okwuosa"),
    ("Vestergard has my ladder", "Vestergard"),
    ("lunch with Hollingbrook on Monday", "Hollingbrook"),
    # What somebody wants to be called, also an ordinary word if the label ends with a mark
    ("Preferred name: Moss", "Moss"),
    ("preferred name zuzka, legal name on file", "zuzka"),
    ("Name to use on the badge: Kit", "Kit"),
    ("Please address the patient as Bunny.", "Bunny"),
    ("Student prefers AJ.", "AJ"),
    ("What should we call you? Zuzka", "Zuzka"),
    ("Q.R. asked to stay unnamed", "Q.R."),
])
def test_found(text, name):
    assert name in hidden(text)


def test_lines_that_begin_with_a_code():
    text = "1A Hollingbrook paid\n1B Garcia paid\n2A Empty\n2B Vestergard late\n3C Nguyen paid"
    assert hidden(text) == ["Garcia", "Hollingbrook", "Nguyen", "Vestergard"]


def test_the_neighbour_of_a_name():
    assert hidden("Rao (kitchen) and Okwuosa (front) are off", [(0, 3, "PERSON")]) == ["Okwuosa"]
    assert hidden("birthdays - Zuzka 4th, Rao 11th", [(23, 26, "PERSON")]) == ["Zuzka"]


@pytest.mark.parametrize("text", [
    "Please forward this to Accounting before noon.", "Send it to Jira or Slack.", "Return it to Reception.", "Forwarded to Amazon, as agreed.",
    "The client Microsoft is happy.", "Owner Occupied", "Author unknown",
    "Room 7 - Kitchen - closed", "Desk 12: Empty", "On call: Nobody", "the officer approved it", "a nurse practitioner called", "coach trips run daily",
    "Support said it is fixed. Monday is fine.", "ask for help, ask questons, tell somone", "Grafana is down", "Python has lists", "my dad (retired) was there",
    "Preferred name: optional", "Preferred name will be printed", "Preferred name: Same as above", "Nickname: None", "PREFERRED NAME (OPTIONAL)", "Preferred name Address City", "known as Agile",
    "The patient prefers Tylenol.", "She prefers Friday.", "He prefers French.", "What is your name? Required", "Please call me Monday.", "The U.S. said no.",
    "I've had no issues. No-shows will be charged.", "BioNex has a robust plan", "We had lunch. It has been great.", "Call Sign KXDA",
    "Cleared for takeoff Runway 31, climb and maintain.",
    "Apodo: sí", "Alcunha: nenhuma", "Spitzname: keiner", "Nombre preferido: No indicado",
    "1. Kubernetes runs\n2. Terraform plans\n3. Ansible", "Ward 3: Full\nWard 4: Closed", "3 Bosch drills\n4 Makita saws",
])
def test_ordinary_text_stays(text):
    assert hidden(text) == []
