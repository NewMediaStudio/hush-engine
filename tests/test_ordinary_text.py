"""Ordinary words stay readable, and no value is uncovered for it."""

import pytest

from hush_engine.detectors import PIIDetector
from hush_engine.detectors.ordinary_text import QuickContextEnhancer, password_hashes, without_labels, written_with_capitals
from hush_engine.detectors.pii_detector import PIIEntity
from presidio_analyzer.context_aware_enhancers import LemmaContextAwareEnhancer

PROSE = "The members talked about the plan for a while and then they all went home. "


@pytest.fixture(scope="module")
def detector():
    return PIIDetector()


def covered(detector, text):
    out = list(text)
    for e in detector.analyze_text(text):
        out[e.start:e.end] = "#" * (e.end - e.start)
    return "".join(out)


@pytest.mark.parametrize("text", [
    "We then went to the group and asked about the energy market.",
    "The course covers Analysis & Design and nothing else.",
    "Set upload_limit and window_width in the file.",
    "The mark-up is easy to read.",
    "The desk is open from 9:00 to 17:30 and on some days 10:15 - 12:45.",
])
def test_ordinary_words_stay_readable(detector, text):
    assert "#" not in covered(detector, PROSE + text)


@pytest.mark.parametrize("text, value", [
    ("The invoice came from Bank of America Corp last week.", "Bank of America Corp"),
    ("The invoice came from Halvorsen Logistics last week.", "Halvorsen Logistics"),
    ("The invoice came from Northwind Traders Ltd last week.", "Northwind Traders Ltd"),
    ("Seen on 2024-05-04 from 9:00 to 10:30.", "2024-05-04"),
    ("Born at 14:35", "14:35"),
    ("Comment by qwertzov", "qwertzov"),
    ("They live at 14 Mill Lane, Newcastle upon Tyne.", "Newcastle upon Tyne"),
])
def test_values_stay_covered(detector, text, value):
    out = covered(detector, PROSE + text)
    at = (PROSE + text).index(value)
    assert not any(c.isalnum() for c in out[at:at + len(value)])


@pytest.mark.parametrize("text, readable, value", [
    ("Account number: 4481920375 at the branch", "Account number", "4481920375"),
    ("Phone: 212-555-0147", "Phone", "212-555-0147"),
    ("The patient is a 47-year-old who came in", "year-old", "47"),
])
def test_labels_stay_readable(detector, text, readable, value):
    out = covered(detector, text)
    assert readable in out and value not in out


def test_case_says_nothing_in_lower_case_or_capitals():
    assert written_with_capitals("Dear Anna. " + PROSE)
    assert not written_with_capitals(PROSE.lower() * 3)
    assert not written_with_capitals(PROSE.upper() * 3)


def test_same_token_as_presidio():
    tokens, starts, at = "one two  three, four".replace(",", " ,").split(), [], 0
    for t in tokens:
        starts.append(at)
        at += len(t) + 1
    for start in range(at - 1):
        assert QuickContextEnhancer._find_index_of_match_token("x", start, tokens, starts) == \
            LemmaContextAwareEnhancer._find_index_of_match_token("x", start, tokens, starts)


@pytest.mark.parametrize("text", [
    '{"user_id": 7, "contact_phone": null, "order_total": 12}',
    "level=info billing_address=none shipping-method=ground",
    "settings:\n  customer_segment: retail\n  retry-count: 4\n",
    '{"unit_price": 4, "cust_ref": "blue"}',
])
def test_field_names_are_not_usernames(detector, text):
    assert [e.text for e in detector.analyze_text(text) if e.entity_type == "USERNAME"] == []


@pytest.mark.parametrize("text, value", [
    ('{"username": "jane_doe", "page_size": 2}', "jane_doe"),
    ("user=sara_lind42 action=open", "sara_lind42"),
    ("username=blue_falcon", "blue_falcon"),
    ("login: mike.ross", "mike.ross"),
    ("handle: @paul_west", "paul_west"),
    ('"assignee": "tom-baker"', "tom-baker"),
    ("jane_doe: see you at noon", "jane_doe"),
    ('{"mary_jones": {"score": 4}}', "mary_jones"),
    ("zxq_77: hello there", "zxq_77"),
])
def test_usernames_beside_a_colon_stay_hidden(detector, text, value):
    assert value in [e.text for e in detector.analyze_text(text) if e.entity_type == "USERNAME"]


@pytest.mark.parametrize("text, value", [
    ("Customer ID: ID-20417", "ID-20417"),
    ("Your account ACCT-204175 is open", "ACCT-204175"),
    ("Account number: ACCT20417538", "ACCT20417538"),
    ("The code ORDER-20417 is on the slip", "ORDER-20417"),
    ("ACCT 20417538", "ACCT 20417538"),
    ("Account number: 4481-920-375", "4481-920-375"),
    ("Acct #20417538", "20417538"),
])
def test_a_prefix_is_part_of_the_value(text, value):
    entity = PIIEntity("NATIONAL_ID", text, 0, len(text), 0.9)
    trimmed, = without_labels([entity], text)
    assert value in trimmed.text


def test_only_the_label_is_cut_off():
    text = "Account number: 4481920375"
    trimmed, = without_labels([PIIEntity("BANK_NUMBER", text, 0, len(text), 0.9)], text)
    assert trimmed.text == "4481920375"


@pytest.mark.parametrize("text, value", [
    ("Customer ID: ACCT#20417", "ACCT#20417"),
    ('{"customer_id": "ID#20417"}', "ID#20417"),
    ("customer_id,plan\nPolicy 881-204-7,gold", "Policy 881-204-7"),
])
def test_a_label_word_inside_a_labelled_value_is_part_of_it(detector, text, value):
    at = text.index(value)
    assert not any(c.isalnum() for c in covered(detector, text)[at:at + len(value)])


@pytest.mark.parametrize("text", [
    "**Balance Sheet**\n\n| Total Assets | Notes |\n|---|---|\n| 12 | none |",
    "## Plan\n\n**Target Audience**: families\n\n**Keyword Research**\nFor this we use a tool.",
    "| Beneficiary Name | Relationship |\n|---|---|\n",
    "Course Name: Advanced Mathematics\nRoom: upstairs",
    "Applicant Name: Not Applicable",
    "| Quantity | Unit Price |\n| 4 | see list |",
])
def test_headings_and_labels_are_not_people(detector, text):
    assert [e.text for e in detector.analyze_text(text) if e.entity_type == "PERSON"] == []


@pytest.mark.parametrize("text, value", [
    ("The report was written by **Miriam Castellan** last week.", "Miriam Castellan"),
    ("**Grace Winter**\nSenior partner", "Grace Winter"),
    ("**Cardholder Name**: Henrik Solberg\nExpires soon", "Henrik Solberg"),
    ("| Name | Role |\n|---|---|\n| Miriam Price | lead |", "Miriam Price"),
    ("First Name: Precious\nLast Name: Okafor", "Precious"),
    ("Thank you,\nMark Foster", "Mark Foster"),
    ("Please ask Nurse Foster about it.", "Foster"),
])
def test_people_stay_covered(detector, text, value):
    out = covered(detector, text)
    at = text.index(value)
    assert not any(c.isalnum() for c in out[at:at + len(value)])


@pytest.mark.parametrize("text", [
    "She is a 37-year-old teacher with a long-standing interest in state-of-the-art tools.",
    '{"grant_type": "none", "mark_read": true, "grace_period": 3}',
    "**Account Setup**\nChoose a plan.",
])
def test_compounds_and_field_names_are_not_usernames(detector, text):
    assert [e.text for e in detector.analyze_text(text) if e.entity_type == "USERNAME"] == []


def test_words_after_an_account_number_stay_readable():
    text = "account number 4481920375 with us"
    trimmed, = without_labels([PIIEntity("BANK_NUMBER", text, 0, len(text), 0.9)], text)
    assert trimmed.text == "4481920375"


@pytest.mark.parametrize("before, value", [
    ("Password: ", "winter-garden-chair"),
    ("**Password**: ", "GreenTable"),
    ("The wifi password is ", "Grace-Harbor"),
    ("root:", "max_power"),
    ("NT hash: ", "9f1c3a5be07d42689f1c3a5be07d4268"),
    ("**LM Hash:**\n", "0fca347d71804efa72ffbc989107b96a"),
    ("| Password hash | ", "$2b$12$kQ8vJx2mN5tR7wZ1cF4gHu"),
])
def test_secrets_stay_covered(detector, before, value):
    text = f"Host FS-02, seen at night.\n{before}{value}\nPort 22 was open."
    out = covered(detector, text)
    at = text.index(value)
    assert not any(c.isalnum() for c in out[at:at + len(value)])


def test_a_file_checksum_is_not_a_password_hash():
    assert not list(password_hashes("File hash: 9f1c3a5be07d42689f1c3a5be07d4268"))


def test_a_passphrase_keeps_its_first_words():
    text = "Password: my home is on 42 Elm"
    trimmed, = without_labels([PIIEntity("CREDENTIAL", text, 0, len(text), 0.9)], text)
    assert trimmed.text == "my home is on 42 Elm"


@pytest.mark.parametrize("text,value", [
    ("| First name | |\n| Last name | |\n| Date of birth | 1988-03-04 |\n| Phone number | |\n", "Date of birth"),
    ("| Stage | Cost |\n| --- | --- |\n| Post-Production | 400 |\n| Filming | 900 |\n", "Post-Production"),
    ("**Eco-Friendly Packaging**\n\nWe use less plastic than before.", "Eco-Friendly"),
])
def test_labels_and_compounds_stay_readable(detector, text, value):
    at = text.index(value)
    assert not [e.text for e in detector.analyze_text(text) if e.start < at + len(value) and at < e.end]


def test_a_user_name_with_a_hyphen_is_still_hidden(detector):
    for text, value in (("username: eco-friendly\nlast seen today", "eco-friendly"), ("| First name | Ines |\n| Last name | Okafor |", "Okafor")):
        at = text.index(value)
        assert any(e.start <= at and at + len(value) <= e.end for e in detector.analyze_text(text))


@pytest.mark.parametrize("text,labels,name", [
    ("| Field | Value |\n|---|---|\n| First Name | Ines |\n| Requested Dates | 3 to 9 May |\n| Date of Birth | 1988-03-04 |\n| Type of Leave | Vacation |\n",
     ["Requested Dates", "Date of Birth", "Type of Leave"], "Ines"),
    ("| **Patient Name** | Tomasz Okafor |\n|---|---|\n| **Diagnosis** | Hypertension |\n| **Prescribed Medications** | once daily |\n| **Physician's Signature** | |\n",
     ["Diagnosis", "Prescribed Medications", "Physician's Signature"], "Tomasz Okafor"),
])
def test_the_labels_of_a_form_are_no_names(detector, text, labels, name):
    people = [(e.start, e.end) for e in detector.analyze_text(text) if e.entity_type == "PERSON"]
    for label in labels:
        at = text.index(label)
        assert not [p for p in people if p[0] < at + len(label) and at < p[1]], label
    assert any(a <= text.index(name) and text.index(name) + len(name) <= b for a, b in people)


def test_a_column_of_names_is_still_hidden(detector):
    text = "| Customer name | City | Status |\n|---|---|---|\n| Ines Okafor | Porto | open |\n| Tomasz Brandt | Gdansk | closed |\n| Price Hollister | Leeds | open |\n"
    people = [(e.start, e.end) for e in detector.analyze_text(text) if e.entity_type == "PERSON"]
    for name in ("Ines Okafor", "Tomasz Brandt", "Price Hollister"):
        assert any(a <= text.index(name) and text.index(name) + len(name) <= b for a, b in people), name


@pytest.mark.parametrize("text,value", [
    ("Name: N/A\nPhone: N/A\n", "N"),
    ("Dear Valued Customer,\n\nthe shop is closed on Monday.", "Valued"),
    ("Dear Guest,\n\nthe pool is closed on Monday.", "Guest"),
    ("Customer Name:\nFirst Name: Ines\nLast Name: Okafor\n", "First"),
    ("Two boxes of butter, Price per unit: 7.00", "Price"), ("| Item | Price |\n|---|---|\n| Rope | 4.00 |\n**Parts Used:** rope\n", "Parts"), ("Vehicle\n- Make: Nissan\n- Year: 2019\n", "Nissan"),
    ("Product Name: Sodium Hydroxide\nProduct Code: none\n", "Sodium Hydroxide"),
    ("| Employee | Name | Biometric Identifier | Scan |\n|---|---|---|---|\n| 1 | Ines Okafor | left | done |\n", "Biometric Identifier"),
])
def test_labels_that_announce_no_person(detector, text, value):
    at = text.index(value)
    assert not [e.text for e in detector.analyze_text(text) if e.entity_type == "PERSON" and e.start < at + len(value) and at < e.end]


@pytest.mark.parametrize("text,value", [
    ("Name: Nadia\nPhone: none\n", "Nadia"), ('{"author": "Gene Race", "status": "draft"}', "Gene Race"), ("The order was signed by Vincent Price: two copies.", "Vincent Price"), ("Dear Hunter,\n\nthe shop is closed.", "Hunter"),
    ("First name: Precious\nDepartment: Billing\n", "Precious"), ("Customer Name: Mark Price\nEmail: none\n", "Mark Price"), ("Inspector Name: Grace Long\nInspector Email: none", "Grace Long"),
])
def test_names_after_a_label_are_hidden(detector, text, value):
    at = text.index(value)
    assert any(e.start <= at and at + len(value) <= e.end for e in detector.analyze_text(text))
