"""Practice documents for last names that stand alone, in records, logs and chats.

    python -m evaluation --split surnames          tune on these
    python -m evaluation --split surnames-check    other templates and names: scores only
    python -m evaluation --split surnames-clean    the same shapes without a name

LAST is a surname by itself, FIRST a first name by itself, HANDLE a name written into a login.
"""

import random
import re
from typing import Dict, List

from .documents import Document
from .practice import _unlisted_names

_LAST = {
    "tune": "Henderson Whitaker Kowalski Nakamura Okafor Fernández Lindqvist O'Connell Papadopoulos Schneider Baker Young Price Rivera Nguyen Haddad Petrov Van Dijk|De Luca|Smith-Jones "
            "Chowdhury Yilmaz Tanaka Moreau Berg Kaplan Mensah Castillo Dubois Hughes Stone Marsh Ivanova Suzuki Mbeki Larsen Ricci Cho Wood Abdullah",
    "check": "Patterson Gallagher Wiśniewski Yamamoto Adeyemi Gutiérrez Johansson O'Brien Georgiou Hoffmann Cook Long Rose Delgado Tran Khalil Sokolov Van den Berg|Di Marco|Hall-Moore "
             "Banerjee Demir Kobayashi Lefebvre Holm Rosen Boateng Navarro Girard Murphy Fields Lake Volkova Watanabe Dlamini Nielsen Conti Park Field Rahman",
}
_FIRST = {"tune": "Emma Daniel Aisha Carlos Mei Olga Kevin Fatima Lukas Rachel".split(), "check": "Sophie Brian Amina Diego Yuki Irina Jason Leila Felix Monica".split()}

# "^" before a template writes its names in capitals
_T: Dict[str, List[str]] = {
    "surnames": [
        '{{"id": 118, "first_name": "{FIRST}", "last_name": "{LAST}", "plan": "basic"}}', '{{"lastName":"{LAST}","active":true}}', "last_name={LAST}\nstatus=open",
        "id,first_name,last_name,plan\n1,{FIRST},{LAST},basic\n2,{FIRST},{LAST},gold", "id;surname;balance\n17;{LAST};20.50\n18;{LAST};11.00", "First name: {FIRST}\nLast name: {LAST}\nDepartment: Sales",
        "Surname\t{LAST}\nGiven name\t{FIRST}", "<person><firstName>{FIRST}</firstName><lastName>{LAST}</lastName></person>", "customer:\n  given_name: {FIRST}\n  family_name: {LAST}\n  tier: 2",
        "INSERT INTO staff (id, first_name, last_name) VALUES (4, '{FIRST}', '{LAST}');", "2025-03-01 09:12:44 INFO user={HANDLE} action=login result=ok",
        "2025-03-01 09:12:44 WARN session closed for {HANDLE} after 300 s", "[09:14] {LAST}: the invoice is wrong again\n[09:15] Agent: let me check that for you",
        "{LAST}: can you call me back?\nAgent: of course.", "Mr. {LAST} called twice about the broken heater.", "Please forward this to Ms. {LAST} and Dr. {LAST} before noon.",
        "Dear Mrs {LAST},\n\nyour appointment has been moved.", "Professor {LAST} will hold the lecture on Monday.", "The {LAST} family moved out in June.", "Hi {FIRST}, did {LAST} sign the form?",
        "Officer {LAST} took the statement. {LAST} noted damage to the door.", "Agent: Thank you, Mr {LAST}. Anything else?\nCustomer: No.", "Assigned to: {LAST}\nPriority: high", "Patient {LAST}, room 14, resting well.",
        "^PATIENT: {LAST}\nWARD: 4", "^MR {LAST} WAS SEEN BY DR {LAST} ON MONDAY.", "| Last name | Team |\n|---|---|\n| {LAST} | North |\n| {LAST} | South |",
        "ticket 5512 owner={LAST} queue=billing", "Signed: {LAST}", "The nurse told {LAST} to rest for a week.", "audit: record 77 changed by {LAST}, old value kept", "username: {HANDLE}\nrole: viewer",
        "Coach {LAST} was proud of the team.", "{{'surname': '{LAST}', 'age_group': 'B'}}",
    ],
    "surnames-check": [
        '{{"employee": {{"givenName": "{FIRST}", "familyName": "{LAST}"}}, "shift": "late"}}', '{{"surname": "{LAST}", "score": 7}}', "user.lastname = {LAST}\nuser.lang = en",
        "last_name,first_name,site\n{LAST},{FIRST},West\n{LAST},{FIRST},East", "no|lastname|state\n3|{LAST}|open\n4|{LAST}|closed", "Family name: {LAST}\nGiven names: {FIRST}\nGrade: 7",
        "Last Name    {LAST}\nFirst Name    {FIRST}", "<contact><surname>{LAST}</surname><forename>{FIRST}</forename></contact>", "member:\n  last_name: \"{LAST}\"\n  level: silver",
        "UPDATE staff SET last_name = '{LAST}' WHERE id = 9;", "09:31:02 DEBUG auth accepted login={HANDLE} ip=local", "Mar 01 09:12:44 host sshd: session opened for user {HANDLE}",
        "[10:02:11] {LAST}> where is my order?\n[10:02:40] Support> checking now", "Support: hello\n{LAST}: hello, my card was declined", "Mrs. {LAST} asked for a refund yesterday.", "We met with Mr. {LAST} and Prof. {LAST} last week.",
        "Dear Dr. {LAST}:\n\nThank you for the referral.", "Judge {LAST} denied the motion.", "The {LAST}s are our neighbours.", "Thanks {FIRST}. Has {LAST} paid yet?",
        "Detective {LAST} arrived first. Later {LAST} spoke to the owner.", "Bot: Is that right, Ms. {LAST}?\nUser: yes", "Reviewer: {LAST}\nVerdict: accept", "Pt {LAST} tolerated the procedure well.",
        "^SURNAME: {LAST}\nSEAT: 12A", "^MRS {LAST} AND CAPTAIN {LAST} SIGNED THE REPORT.", "| Surname | Points |\n|---|---|\n| {LAST} | 12 |\n| {LAST} | 9 |",
        "job 88 requested_by={LAST} status=done", "Approved by {LAST}", "The doctor asked {LAST} to come back.", "note: call moved to Friday by {LAST}, no charge", "login: {HANDLE}\nshell: none",
        "Senator {LAST} voted against the bill.", "row = {{'last_name': '{LAST}', 'visits': 3}}",
    ],
}
_CLEAN = [
    '{{"last_name": null, "first_name": "", "plan": "basic"}}', "last_name,first_name\n,", "Last name: required\nFirst name: required", "2025-03-01 09:12:44 INFO user=system action=cleanup result=ok",
    "2025-03-01 09:12:44 WARN session closed for backup after 300 s", "Agent: hello\nCustomer: hello\nSystem: chat closed", "Assigned to: Billing\nPriority: high", "ticket 5512 owner=support queue=billing",
    "The Main Street store opens at nine. The Long Walk starts at ten.", "PATIENT: UNKNOWN\nWARD: 4", "Signed: yes\nApproved by the board", "Warning: disk almost full\nNote: Restart the service\nStatus: Green",
    "Price: 20\nStone: 14 kg\nWood: oak\nField: empty", "SELECT last_name, first_name FROM staff ORDER BY last_name;", "Reviewer: pending\nVerdict: none", "username: admin\nrole: viewer",
    "Total: 12\nBerg: see glossary\nPark: open until 9", "Monday: closed\nFriday: Open\nSummer: Late hours", "The surname field accepts 40 letters. Mr and Mrs are optional.", "Coach class was full. Professor posts are listed below.",
]
SURNAMES = [*_T, "surnames-clean"]


def surnames(split: str, per_template: int = 12) -> List[Document]:
    half = "check" if split.endswith("-check") else "tune"
    listed = _LAST[half].split("|")
    first_part, last_part = listed[0].split(" "), listed[-1].split(" ")
    # "Van Dijk" is one name: the marks | stand around the names of more than one word
    several = 3 if half == "check" else 2
    lasts = [*first_part[:-several], " ".join(first_part[-several:]), *listed[1:-1], *last_part]
    unlisted = _unlisted_names(half)["last"]
    docs = []
    for t, template in enumerate(_CLEAN if split == "surnames-clean" else _T[split]):
        rng = random.Random(f"{split}/{t}")
        capitals, body = template.startswith("^"), template.lstrip("^")
        for i in range(per_template if split != "surnames-clean" else 2):
            text, spans, at = "", [], 0
            for m in re.finditer(r"\{\{|\}\}|\{([A-Z]+)\}", body):
                text += body[at:m.start()]
                at = m.end()
                if not m[1]:
                    text += m.group()[0]
                    continue
                last = rng.choice(lasts) if rng.random() < 0.8 else rng.choice(unlisted)
                first = rng.choice(_FIRST[half])
                value = {"LAST": last, "FIRST": first}.get(m[1])
                if value is None:
                    a, b = first.lower(), re.sub(r"[^a-z]", "", last.lower())
                    value = rng.choice([f"{a}.{b}", f"{a[0]}{b}", f"{b}{rng.randint(1, 99)}", f"{b}_{a[0]}", f"{a}_{b}{rng.randint(1, 9)}"])
                value = value.upper() if capitals else value
                spans.append((len(text), len(text) + len(value), m[1]))
                text += value
            docs.append(Document(f"{'check-' * (half == 'check')}{split}-{t}-{i}", text + body[at:], spans, f"{split}-{t}", ["surnames"]))
    return docs
