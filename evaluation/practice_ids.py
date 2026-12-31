"""Practice documents for labelled numbers, codes and secrets.

    python -m evaluation --split ids | ids-clean

Each document puts one kind of value, under one of many labels, into one of many
settings: a sentence, a form, JSON, a log, code, a table. `ids-clean` has numbers
and codes that are not private, for false alarms. Tune on these freely. The second
halves (`ids-check`, `ids-clean-check`) use other labels, shapes and settings: look
at their scores, not at their misses.
"""

import random
import re
import string
from typing import List

from .documents import Document
from .values import luhn_digit

SPLITS = ["ids", "ids-check", "ids-clean", "ids-clean-check"]

# Shapes: 9 digit, A upper case, a lower case, X upper case or digit, x lower case or digit, h hexadecimal,
# H upper-case hexadecimal, * letter of any case or digit, ? lower-case letter. A backslash keeps the next
# character as it is. In web addresses only ? and 9 are filled in.
KINDS = {
    "CUSTOMER_ID": {
        "tune": (["Customer ID", "customer number", "Client no.", "Client ID", "Cust. No", "account holder ID", "Shopper ID"],
                 ["CUST-99999-AA", "99999-AA-999", "AA-9999-X9X9", "999 999 9999", "AA99 9999", "cus_****9***9**", "A9999999", "999999", "AAA/9999/99"]),
        "check": (["Customer No", "Customer reference", "client number", "Customer code", "Subscriber no.", "Buyer ID", "Patron number"],
                  ["CLT_9999_AA9", "9999-9999-99", "AAA 999 AA9", "KD.99999.A", "a999-xx99-9aa", "99-AAA-99999", "99999999", "CX#99999"]),
    },
    "LICENSE_PLATE": {
        "tune": (["License plate", "Plate number", "licence plate", "Vehicle registration", "Tag number"],
                 ["AAA-9999", "9AAA999", "AA99 AAA", "AAA 999", "A 999 AA", "999 AAA", "AA-999-AA", "A-AA 9999"]),
        "check": (["Number plate", "Plate no.", "license plate number", "Registration plate", "Plate #"],
                  ["AAA 99A", "A99-9AA", "AAAA 999", "9AA A99", "AA 99 AAA", "999-AAA", "AA 9999 AA", "AA99AAA"]),
    },
    "LICENCE_NUMBER": {
        "tune": (["Certificate number", "License number", "Licence no.", "Driver's license number", "Permit No.", "Certification ID", "medical license"],
                 ["CERT-9999-99999", "A999-9999-9999", "AA 999999", "99-999999-A", "RN9999999", "AAA.99.9999", "9999/AA/99", "D99999999"]),
        "check": (["Certificate no", "Professional licence number", "Driving licence", "Permit ID", "Cert #", "Pilot license number", "Credential ID"],
                  ["LIC-AA-999999", "A99999-99999-99999", "AAA 9999 99", "99AA9999-9", "PE.99999", "AAAAA999999A99AA", "9-999-9999", "X9X9-X9X9-X9X9"]),
    },
    "DEVICE": {
        "tune": (["Device ID", "Serial number", "IMEI", "MAC address", "device identifier", "S/N", "Advertising ID"],
                 ["99-999999-999999-9", "999999999999999", "HH:HH:HH:HH:HH:HH", "hhhhhhhh-hhhh-4hhh-8hhh-hhhhhhhhhhhh", "SN-X9X9X9-99", "C9XXXX9XXXX9", "AAA-9999-AA-99", "hhhhhhhhhhhhhhhh"]),
        "check": (["Device serial no.", "IMEI number", "Hardware ID", "UDID", "Serial", "handset ID", "Implant serial number"],
                  ["999999 99 999999 9", "HH-HH-HH-HH-HH-HH", "HHHHHHHH-HHHHHHHHHHHHHHHH", "DEV_99999_hhhh", "XX99-XXXX-9XXX", "99AA999999", "hhhh.hhhh.hhhh", "SM.9999.AAA.9"]),
    },
    "UNIQUE_ID": {
        "tune": (["Reference number", "Unique ID", "ID", "Tracking number", "Transaction ID", "Record ID", "Confirmation code", "User ID", "Case ref"],
                 ["AA-999999-A", "hhhhhhhh-hhhh-4hhh-9hhh-hhhhhhhhhhhh", "X9X9X9X9X9", "9999-AAA-9999", "REF/99999/AA", "usr_x9x9x9x9x9", "1Z9XX9999999999999", "99999999"]),
        "check": (["Ref no.", "Identifier", "Booking reference", "Session ID", "Unique identifier", "File number", "Profile ID", "Member reference", "Application number"],
                  ["AAA999-99-X9", "hhhhhhhhhhhhhhhhhhhhhhhh", "A9A9A9", "99.999.AA.9", "ID_9999_9999", "AA9999999999AA", "9999 9999 99", "ses-9xx9xx-99"]),
    },
    "SECRET": {
        "tune": (["API key", "password", "Access token", "Client secret", "Pwd", "Secret key", "auth token"],
                 ["********************************", "Aaaaa#9999!", "aaaaaa99", "sk_live_************************", "*9**-****-*9**-****", "hhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhh", "aA9$aa&9A!", "*******9****.***9******"]),
        "check": (["API token", "Passphrase", "Login password", "secret access key", "Bearer token", "Temporary password", "webhook secret"],
                  ["************************/******+********", "9aaaa_AAAA?", "Aaaaaa.Aaaa.99", "tok_9**************9*****", "aaaaA99%", "****************9*******==", "AAAA-9999-aaaa", "(aA9]aaa{9"]),
    },
    "EMPLOYEE_ID": {
        "tune": (["Employee ID", "Staff number", "Badge number", "Payroll no.", "Emp ID"],
                 ["EMP-99999", "E999999", "99999", "AA-9999-99", "9999 AA", "HR/9999/A9", "emp9999"]),
        "check": (["Employee no.", "Personnel number", "Staff ID", "Worker ID", "employee number", "Badge ID"],
                  ["WD_999999", "AAA-99-999", "9999999", "P 99999", "S99-A999", "99-9999-A", "AA.99.999"]),
    },
    "HEALTH_PLAN": {
        "tune": (["Member ID", "Health plan number", "Policy number", "Insurance ID", "Medicare number", "beneficiary number"],
                 ["AAA999999999", "9AA9-AA9-AA99", "A99 999 999", "HP-9999-9999-99", "999-99-9999-A", "XYZ-999999-99", "9999999999"]),
        "check": (["Health insurance number", "Subscriber ID", "Plan member number", "Insurance policy no.", "Group number", "Health plan beneficiary number"],
                  ["A999999999-99", "AAAA 9999 9999", "99999-AA9", "HPB9999999999", "9A99-AA9-AA99", "AA/999/999999", "AAA.999.999.9"]),
    },
    "CARD": {
        "tune": (["Card number", "Credit card", "Visa", "Debit card number", "card"],
                 ["4999 9999 9999 9999", "5199-9999-9999-9999", "4999999999999999", "3799 999999 99999", "6011999999999999"]),
        "check": (["Payment card", "Mastercard", "card no.", "Credit card number", "Amex", "CC"],
                  ["5599 9999 9999 9999", "4999-9999-9999-9999", "349999999999999", "5399999999999999", "4999999999999", "6304 9999 9999 9999 999"]),
    },
    "NATIONAL": {
        "tune": (["SSN", "Social Security Number", "National Insurance number", "National ID", "NINO"],
                 ["999-99-9999", "999999999", "999 99 9999", "TN 01019\\9 M", "99A99999", "AA 99 99 99 A", "999.99.9999", "AA999999A"]),
        "check": (["Social security no.", "social security", "NI number", "National identity number", "Personal identity number", "SSN/TIN"],
                  ["999-99-9999", "999999999", "TN03129\\9F", "99 A 99999", "AA-99-99-99-A", "9 99 99 99 999 999 99", "999999-9999", "99999999A"]),
    },
    "IP": {
        "tune": (["IP address", "Client IP", "source ip", "Remote host", "from"],
                 ["1\\99.51.99.99", "10.9.99.1\\99", "2001:db8:hhhh:hhhh::hhhh", "fe80::hhhh:hhhh:hhhh:hhhh", "2001:0db8:hhhh:hhhh:hhhh:hhhh:hhhh:hhhh", "172.1\\9.99.9"]),
        "check": (["IP", "Host address", "Last login IP", "ip_addr", "peer"],
                  ["203.0.113.99", "1\\92.168.9.99", "2\\a02:hhh:hhhh:hhhh:hhhh:hhhh:hhhh:hhhh", "2607:f8b0:hhhh:hhh::hhhh", "fd00:hhhh::9", "85.99.1\\99.9"]),
    },
    "URL": {
        "tune": (["Website", "Personal site", "LinkedIn", "Profile", "Homepage"],
                 ["https://www.??????-?????.com/about", "https://linkedin.com/in/??????-??????-99", "http://????????.net", "www.???????.org", "https://github.com/??????99"]),
        "check": (["Portfolio", "Blog", "Web address", "Facebook page", "URL"],
                  ["https://??????????.io/portfolio", "www.??????.co.uk/team", "https://facebook.com/?????.??????", "https://???????.dev", "http://blog.???????.com/9999"]),
    },
}

# L label as written, l label in lower case, s snake_case, c camelCase, S SNAKE_CASE. V the value. The rest is invented filler.
SETTINGS = {
    "tune": [
        "{L}: {V}",
        "{L}\n{V}",
        "ACCOUNT SUMMARY\nStatus: Active\n{L}: {V}\nRegion: North\nNotes: none",
        "Please quote your {l} {V} whenever you write to us.",
        "Their {l} is {V}, and the request came in this morning.",
        "We have updated the record with {l} {V}. No further action is needed.",
        "The {l} on file is {V}. Can you confirm that it is right?",
        '{"status": "active", "{s}": "{V}", "retries": 3}',
        '{\n  "{c}": "{V}",\n  "enabled": true\n}',
        "status,{s},region\nactive,{V},north\nclosed,{V},south",
        "Region\t{L}\tStatus\nNorth\t{V}\tOpen\nSouth\t{V}\tClosed",
        "2026-03-04 10:22:31 INFO handler started {s}={V} status=ok",
        "{s}: {V}\nretries: 3\nverbose: false",
        "<record><{s}>{V}</{s}><status>open</status></record>",
        "agent: could you read me the {l}?\ncustomer: sure, it's {V}\nagent: thank you",
        "Hello,\n\nI lost the letter with my {l} ({V}) on it. Could you send a new one?\n\nThanks",
        "| Field | Entry |\n|---|---|\n| {L} | {V} |\n| Status | Open |",
    ],
    "check": [
        "{L} - {V}",
        "{L} = {V}",
        "INTAKE FORM\n\nType of request     Renewal\n{L}     {V}\nPriority     Normal",
        "I was told to give you my {l}, which is {V}.",
        "{V} is the {l} we were given over the phone.",
        "You can log the visit under {l}: {V}; the form is attached.",
        "Could you check whether {l} {V} is still valid?",
        '[{"id_type": "main", "{c}": "{V}"}, {"id_type": "other", "{c}": "{V}"}]',
        "INSERT INTO records ({s}, status) VALUES ('{V}', 'open');",
        "name;{s};state\nfirst;{V};open\nsecond;{V};closed",
        "| Status | {L} | Priority |\n|---|---|---|\n| Open | {V} | High |\n| Closed | {V} | Low |",
        "[warn] retrying job: {c}={V}, attempt=2",
        "settings:\n  {s}: \"{V}\"\n  timeout: 30",
        '{S}="{V}"\nMODE=fast',
        "Q: What is the {l}?\nA: {V}",
        "Voicemail notes: caller gave {l} as {V} and wants a call back.",
        "Subject: Update to {l} {V}\n\nThe change you asked for is done.",
    ],
}

CLEAN = {
    "tune": [
        "Part number: {99-9999}\nSKU: {AAA-9999-AA}\nQuantity: {99}\nUnit price: ${99}.50",
        "Version {9}.{99}.{9} fixes the export and the printer driver. Build {9999} is out on Monday.",
        "commit {hhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhh}\nFix the off-by-one error in the table parser",
        "Order quantity {9999}, minimum order {999} units, lead time {99} days.",
        "Invoice total: ${9},{999}.00\nTax: ${999}.40\nDue in 30 days",
        "def parse(token, password=None):\n    key = config.get('api_key')\n    return token.strip()",
        "The password must be at least 12 characters long and contain a number.",
        "Meeting on 2026-0{9}-1{9} at 10:30 in room {999}. Dial-in details to follow.",
        "Model number {AA-9999} replaces the older {AA-999} from 2019.",
        "Chapter {9}, section 4.{9}, page {999}: see figure {99}.",
        "ISO 9001:2015 and ISO 27001:2022 certification took {99} weeks. The standard is EN-{9999}-1.",
        "Customers rated the service {9}.{9} out of 10 in 2024, up from {9}.1 in 2023.",
        "sha256: {hhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhh}  release.tar.gz",
        "The licence covers {999} seats. Employees receive 25 days of leave, and members get 10% off.",
        "Error E{9999}: timeout after {9999} ms at line {999}, port 8080",
        "customer_id INTEGER NOT NULL,\nstatus VARCHAR(255),\ncreated_at TIMESTAMP DEFAULT 0",
        "In {99} cases the device failed after 2,000 hours. Serial production starts in 2027.",
        "item,quantity,price\nbolt,{999},0.{99}\nnut,{9999},0.{99}",
        "Set `api_key` to your own key: api_key = os.environ[\"SERVICE_KEY\"]",
        "Flight times vary. Gate B{99} closes 15 minutes before departure; boarding starts at 18:{99}.",
    ],
    "check": [
        "Item code {AA99-999} is out of stock. Try {AA99-999} or {AAA-99} instead.",
        "Upgrade from {9}.{9}.{99} to {99}.0.{9} before running the migration.",
        "index {hhhhhhh}..{hhhhhhh} 100644\n--- a/src/table.py\n+++ b/src/table.py\n@@ -{999},7 +{999},9 @@",
        "We shipped {9999} units in Q3 and {9999} in Q4, a rise of {99}%.",
        "Subtotal {999}.00\nShipping 12.50\nTotal {999}.50 USD",
        "const token = await getToken();\nif (!password) { throw new Error('password required'); }",
        "Forgot your password? Choose a new one. The access token expires after {99} minutes.",
        "The survey ran from 1{9} January to 2{9} March 2025 with {9999} participants.",
        "Batch {A9999} passed. Lot size {999}. Tolerance 0.0{9} mm. Drawing {AAA-9999} rev B.",
        "See RFC {9999}, CVE-2024-{9999} and ticket #{999} for background.",
        "ISBN 978-3-16-148410-0, {999} pages, second edition 2019.",
        "integrity sha512-{********************************************************************}==",
        "Client satisfaction reached {99}% in 2025. The certificate programme takes 18 months.",
        "Members save {99}% on plans from ${99} per month. Policy changes apply from 2026.",
        "HTTP 404 in {999} ms, 2 retries, cache size {9999} KB, pid {9999}",
        "type Record = { customerId: string; serialNumber: number; password?: string };",
        "The plate is 20 cm wide and the tag says 100% cotton. Serial dilution 1:{99} was used.",
        "product;stock;reorder\nlamp;{99};{99}\ndesk;{999};{99}",
        "password: ${DB_PASSWORD}\napi_key: <your key here>\nsecret: null",
        "Route {99} runs every {99} minutes until 23:{99}. Platform {9} is closed.",
    ],
}

_POOLS = {"9": string.digits, "A": "ABCDEFGHJKLMNPRSTUVWXYZ", "a": string.ascii_lowercase, "?": string.ascii_lowercase,
          "X": string.ascii_uppercase + string.digits, "x": string.ascii_lowercase + string.digits,
          "h": "0123456789abcdef", "H": "0123456789ABCDEF", "*": string.ascii_letters + string.digits}


def _value(shape: str, r: random.Random) -> str:
    pools = {c: _POOLS[c] for c in "9?"} if shape.startswith(("http", "www")) else {**_POOLS, "?": "?"}
    return "".join(m[1] or (r.choice(pools[m[0]]) if m[0] in pools else m[0]) for m in re.finditer(r"\\(.)|.", shape))


def _card(shape: str, r: random.Random) -> str:
    """Half of them pass the card check, the others are as good as a typing mistake."""
    v = _value(shape, r)
    return v[:-1] + luhn_digit(re.sub(r"\D", "", v[:-1])) if r.random() < 0.5 else v


def _written(label: str) -> dict:
    words = re.findall(r"[A-Za-z]+", label.replace("'s", "").replace("#", " number").replace("S/N", "serial number"))
    snake = "_".join(w.lower() for w in words)
    brands = ("LinkedIn", "Visa", "Medicare", "Mastercard", "Amex", "Facebook")
    lower = label if label.isupper() else " ".join(w if w.isupper() or w in brands else w.lower() for w in label.split())
    return {"L": label, "l": lower, "s": snake, "S": snake.upper(), "c": words[0].lower() + "".join(w.capitalize() for w in words[1:])}


def practice_ids(split: str, seed: int = 20270104) -> List[Document]:
    half = "check" if split.endswith("-check") else "tune"
    docs = []
    if "clean" in split:
        for t, template in enumerate(CLEAN[half]):
            r = random.Random(f"{seed}/{split}/{t}")
            for i in range(8):
                text = re.sub(r"\{([9AXhx*\-]+)\}", lambda m: _value(m[1], r), template)
                docs.append(Document(f"{split}-{t}-{i}", text, [], f"{split}-{t}", ["clean"]))
        return docs
    for kind, halves in KINDS.items():
        labels, shapes = halves[half]
        r = random.Random(f"{seed}/{split}/{kind}")
        for t, setting in enumerate(SETTINGS[half]):
            for i, label in enumerate(r.sample(labels, min(5, len(labels)))):
                names, text, spans, at = _written(label), "", [], 0
                for m in re.finditer(r"\{([LlscSV])\}", setting):
                    text += setting[at:m.start()]
                    at = m.end()
                    if m[1] == "V":
                        value = (_card if kind == "CARD" else _value)(r.choice(shapes), r)
                        spans.append((len(text), len(text) + len(value), kind))
                        text += value
                    else:
                        text += names[m[1]]
                docs.append(Document(f"{split}-{kind}-{t}-{i}", text + setting[at:], spans, f"{split}-{kind}-{label}", [kind]))
    return docs
