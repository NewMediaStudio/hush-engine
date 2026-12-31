"""Every way a private value can sit in a document, crossed with every kind of value.

    python -m evaluation --split ids-4 | ids-4-clean

The check halves (`ids-4-check`, `ids-4-clean-check`) say each of these ways in other words, with other labels
and shapes, and were written before the rules. Look at their scores, not at their misses.
"""

import random
import re
from typing import List

from .documents import Document
from .practice_ids import _value

SPLITS = ["ids-4", "ids-4-check", "ids-4-clean", "ids-4-clean-check"]

# Shapes as in practice_ids.py; %w is a word, %n a first name, %s a family name, %M a month.
# In phone numbers and dates only the nines are filled in, and \9 stays a nine.
_FILL = {
    "tune": {"w": "summer tiger coffee orange dragon garden pepper silver window rocket".split(), "n": "anna omar lucia peter mei david".split(),
             "s": "keller osei marsh ivanov duarte holt".split(), "M": "January March May August October December".split()},
    "check": {"w": "winter monkey banana purple falcon kitchen cookie golden bridge comet".split(), "n": "clara yusuf irene tomas priya mark".split(),
              "s": "brandt adeyemi lowe petrov salas finch".split(), "M": "February April June July September November".split()},
}

# kind: (who, labels, labels in other languages, shapes) for each half
KINDS = {
    "CUSTOMER_ID": {
        "tune": ("customer", ["customer ID", "client number", "customer reference", "account number"],
                 ["Kundennummer", "numéro de client", "número de cliente", "codice cliente"],
                 ["99999", "9999", "999999", "AAAAAA", "AA99AA", "aaa-9999", "9999/AA-99", "C 99 9999", "A.9999.99", "9aa9-9aa", "AAA_99-9", "99 99 99"]),
        "check": ("client", ["client ID", "customer no.", "customer code", "customer account"],
                  ["Kunden-Nr.", "n° client", "nº de cliente", "klantnummer"],
                  ["999999", "99999", "9999", "AAAAA", "A9A9A", "aa99999", "99-AAA/9", "K 999 99", "99.AA.999", "aaa9aa99", "A-99_AAA", "999 9999"]),
    },
    "EMPLOYEE_ID": {
        "tune": ("employee", ["employee ID", "staff number", "badge number", "payroll number"],
                 ["Personalnummer", "matricule", "número de empleado", "matricola"],
                 ["9999", "99999", "999999", "E-9999", "aa9999", "AAA99", "99/9999", "S 9999", "999-99", "A9999A"]),
        "check": ("staff member", ["staff ID", "employee no.", "personnel number", "worker ID"],
                  ["Mitarbeiternummer", "numéro d'employé", "legajo", "personeelsnummer"],
                  ["99999", "9999", "9999999", "W9999", "aaa999", "AA-999", "9-99999", "P 99 999", "99A99", "9999.99"]),
    },
    "USERNAME": {
        "tune": ("user", ["username", "user name", "login", "user ID"],
                 ["Benutzername", "nom d'utilisateur", "nombre de usuario", "nome utente"],
                 ["%n.%s", "%n%s", "%n_99", "%s%n9", "%w%w", "a%s", "%w-%w", "%n.%s99", "%w99", "T\\he%w"]),
        "check": ("user", ["user name", "login name", "handle", "account name"],
                  ["Anmeldename", "identifiant", "usuario", "gebruikersnaam"],
                  ["%s.%n", "%n9%s", "%w_%n", "%s99", "%w%n", "%na", "%n-%s", "%w.%w9", "\\x%wx", "%n%w"]),
    },
    "PASSWORD": {
        "tune": ("user", ["password", "passcode", "access code", "pass phrase"],
                 ["Passwort", "mot de passe", "contraseña", "parola d'ordine"],
                 ["%w999", "aA9$aa9!", "%w-%w-%w", "9999", "aaaaaa9", "AAAA9999", "%w!%w", "*******", "A9#a A9#a", "999999"]),
        "check": ("user", ["login password", "secret code", "access password", "passphrase"],
                  ["Kennwort", "mdp", "clave", "wachtwoord"],
                  ["99%w", "9!Aa&aa9", "%w.%w.%w", "99999", "a9aaaa", "9999AAAA", "%w?9", "********", "a#9A a#9A", "9999"]),
    },
    "DEVICE": {
        "tune": ("device", ["serial number", "device ID", "IMEI", "MAC address"],
                 ["Seriennummer", "numéro de série", "número de serie", "numero di serie"],
                 ["AAAAAAAAAA", "9999999", "aa9999aa", "HHHH-HHHH", "999 999 999 999 999", "99/AAA/9999", "hhhhhhhhhhhh", "A99 9999 AA", "AA:99:99", "X9X9X9X9"]),
        "check": ("handset", ["serial no.", "device number", "hardware ID", "device identifier"],
                  ["Gerätenummer", "n° de série", "nº de serie", "serienummer"],
                  ["AAAAAAAA", "99999999", "aaa-99-aa", "HHHHHHHHHHHH", "99 999999 999999 9", "AA/9999.9", "hhhh.hhhh.hhhh", "9A 99A9 9A", "99:AA:9999", "XX9X-9XXX"]),
    },
    "UNIQUE_ID": {
        "tune": ("case", ["reference", "case number", "tracking number", "record ID"],
                 ["Aktenzeichen", "numéro de dossier", "número de expediente", "numero di pratica"],
                 ["AAAAAA", "99999", "999999", "A9A9A9", "aa-9999", "9999-999", "99/AA/99", "AAA 9999 9", "hhhhhhhh", "AA.99.999"]),
        "check": ("file", ["reference number", "file number", "booking code", "unique identifier"],
                  ["Vorgangsnummer", "n° de référence", "número de referencia", "dossiernummer"],
                  ["AAAAAAA", "9999", "9999999", "9A9A9A", "aaa999", "99-9999", "AA/999/A", "9999 AA 99", "hhhhhhhhhh", "9.AA.9999"]),
    },
    "PHONE": {
        "tune": ("caller", ["phone", "mobile", "telephone number", "contact number"],
                 ["Telefon", "téléphone", "teléfono", "cellulare"],
                 ["(415) 999-9999", "415-999-9999", "415.999.9999", "+44 7911 999999", "07911 999999", "415 999 9999", "+49 30 99999999", "4159999999", "06 12 99 99 99", "999-9999"]),
        "check": ("caller", ["cell", "phone number", "tel. no.", "fax"],
                  ["Handynummer", "tél.", "móvil", "telefoonnummer"],
                  ["(212) 999-9999", "212 999-9999", "1-212-999-9999", "+33 6 99 99 99 99", "020 7946 9999", "2129999999", "+91 98765 99999", "+61 4 9999 9999", "030/9999999", "999 9999"]),
    },
    "DATE": {
        "tune": ("patient", ["date of birth", "DOB", "birth date", "birthday"],
                 ["Geburtsdatum", "date de naissance", "fecha de nacimiento", "data di nascita"],
                 ["03/1\\9/198\\4", "198\\4-07-1\\9", "1\\9 %M 1979", "%M 1\\9, 1991", "1\\9.04.1968", "07-1\\9-72", "%M 7", "1\\979041\\2", "1\\9-Mar-1988", "4/7/65"]),
        "check": ("patient", ["born", "date of birth", "D.O.B.", "birthdate"],
                  ["geboren am", "né le", "nacido el", "geboortedatum"],
                  ["11/2\\9/1973", "1\\966/02/1\\9", "2\\9 %M 1\\958", "%M 2\\9 1\\987", "2\\9. 06. 1\\994", "2\\9-11-61", "the 7th of %M", "2\\9041\\985", "Aug 1\\9, 1\\990", "\\9.5.77"]),
    },
    "NATIONAL": {
        "tune": ("applicant", ["SSN", "social security number", "national ID", "tax ID"],
                 ["Steuer-ID", "numéro de sécurité sociale", "DNI", "codice fiscale"],
                 ["482-99-4821", "482 99 4821", "482994821", "AA 99 99 99 A", "99999999A", "99 999 999 999", "999.999.999-99", "AAAAAA99A99A999A", "999-99-999"]),
        "check": ("applicant", ["social security no.", "national identity number", "NI number", "SIN"],
                  ["Sozialversicherungsnummer", "numéro fiscal", "NIF", "burgerservicenummer"],
                  ["531-69-7204", "531 69 7204", "531697204", "AA999999A", "A9999999A", "999 999 999", "99999999-9", "9 99 99 99 999 999", "99-999999"]),
    },
}

_IDS = {"CUSTOMER_ID", "EMPLOYEE_ID", "DEVICE", "UNIQUE_ID"}
_CODES = _IDS | {"NATIONAL", "USERNAME"}
_ALL = set(KINDS)
# way: (the kinds it makes sense for, a wording for each half). l label, L with a capital, T in another language, S who; V W X values
WAYS = {
    "far label": (_ALL, "We looked up the {l} again because the first letter came back, and after two calls to the branch it turned out to be {V}.",
                  "About the {l}: the form was hard to read, the scan was cut off on the right, and we think it says {V}."),
    "sentence before": (_ALL, "You asked for the {l}. It is {V}.", "Please update the {l} in the system. The right one is {V} from now on."),
    "sentence before, bare": (_ALL, "I finally found my {l}. {V}. Is that enough?", "Can you check the {l}? I wrote down {V}."),
    "who, no word for ID": (_IDS, "The {S} {V} was here at noon and left a note.", "The note is from {S} {V}, who asked for a call."),
    "who, brackets": (_CODES, "The {S} ({V}) agreed to the new terms.", "One {S} [{V}] did not answer."),
    "value first": (_ALL, "{V} is listed as the {l}.", "{V} was entered in the field for the {l}."),
    "value first, brackets": (_ALL, "{V} ({l}) was missing on page two.", "Found {V} [{l}] on the back of the envelope."),
    "list": (_ALL, "{L}s on this sheet: {V}, {W}, {X}", "The following {l}s are affected: {V}; {W}; {X}."),
    "numbered list": (_ALL, "{L}s\n1. {V}\n2. {W}\n3. {X}", "{L}s to check:\n\n- {V}\n- {W}\n- {X}"),
    "pair": (_ALL, "The {l}s {V} and {W} were swapped by mistake.", "Neither {l} {V} nor {W} is right."),
    "quotes": (_ALL, "The clerk typed '{V}' as {l}.", "The {l} field contains \u201c{V}\u201d since yesterday."),
    "slashes": (_ALL, "Main office / {l} / {V} / north wing", "{L}/{V}/checked"),
    "url": (_IDS, "Open https://portal.example.com/{s}/{V}/details to see it.", "See https://intranet.example.org/view?type=full&{s}={V}#top"),
    "file name": (_IDS, "Attached: {s}_{V}_scan.pdf", "The export is called {s}-{V}.xlsx"),
    "odd heading": (_ALL, "Row | Our {l} | Seen\n1 | {V} | yes\n2 | {W} | no", "#;{l} (new);OK?\n1;{V};y\n2;{W};n"),
    "tab table, two words": (_ALL, "Line\tCurrent {l}\tNote\nA\t{V}\tnone\nB\t{W}\tlate", "Site\t{L} on file\tNote\nEast\t{V}\tnone\nWest\t{W}\tlate"),
    "contract": (_ALL, "THIS AGREEMENT is made between the Supplier and the person holding {l} {V} (the \"Buyer\"), as amended.",
                 "WHEREAS the Tenant, identified by {l} {V}, has accepted the terms set out in Schedule 2;"),
    "email": (_ALL, "Subject: {l} {V}\n\nHi,\n\nsame question as last week.\n\nBest", "Hi team,\n\n{l} attached to this thread: {V}\n\nThanks!"),
    "medical paper": (_ALL, "ADMISSION NOTE\n{L} {V}   Ward 3   Bed 12\nHistory: stable, no fever.", "Ward round\n{L}........: {V}\nPlan........: rest and fluids"),
    "shipping paper": (_ALL, "PACKING SLIP\nParcels: 2   Weight: 4 kg   {L}: {V}\nHandle with care", "Waybill\n{L}\n{V}\nPieces\n2"),
    "other language": (_ALL, "{T}: {V}", "{T} {V}\nStatus OK"),
    "other language, table": (_ALL, "Nr;{T};Status\n1;{V};offen\n2;{W};zu", "| {T} | Status |\n|---|---|\n| {V} | OK |\n| {W} | OK |"),
    "lower-case chat": (_ALL, "hey can u check {l} {V} for me pls", "ok so the {l} was {V} i think, thx"),
    "correction": (_ALL, "The {l} should be {V}, not {W}.", "Wrong {l}: we have {V} but the letter says {W}."),
    "spoken": (_ALL, "Agent: your {l}, please.\nCaller: yes, {V}.\nAgent: thanks.", "Operator: I need the {l}.\nCaller: that would be {V}.\nOperator: got it."),
    "nested data": (_ALL, '{"type": "{l}", "value": "{V}", "active": true}', '<field name="{l}"><value>{V}</value></field>'),
    "log": (_ALL, "2026-03-04 10:22:31 WARN no match for {s} {V}, giving up", "10:22:31 [worker-2] {s}:{V} state:done"),
    "sticky note": (_ALL, "{V}\n^ {l}, do not lose", "{l} -> {V} !!"),
}

CLEAN = {
    "tune": [
        "The customer called at 14:30 about order 99999 and was told to wait {99} days.",
        "Employee 3 of 12 has finished the course. Staff numbers fell to {9999} in 2025.",
        "User guide, version {9}.{99}. The user name field is on page {99}. A username can have {99} letters.",
        "Reference: see chapter {9}. The case study covers {99} schools. Reference values are listed in table {9}.",
        "The device weighs {999} g and runs for {99} hours. Device type: tablet. Serial console on port 9600.",
        "Phone support is open 9-5. The phone costs ${999}. Call center staff answered {9999} calls.",
        "The login page loads in {999} ms. Login is required. The password policy changed in 2024.",
        "Case closed. File size: {9999} KB. File name: notes.txt. The file is read only.",
        "Dear customer, your order has shipped. Item {99999-9}, quantity {9}, total ${99}.95.",
        "Clients in {99} countries use the product. The client side code is in main.js, line {999}.",
        "The access code of conduct applies to all staff. Badge holders enter by door {9}.",
        "Tracking the budget: {99} percent spent, {9999} EUR left. Record high of 41 degrees.",
        "The board met on Tuesday. SUMMARY: sales rose, costs fell. ACTION: hire {9} people.",
        "Social security reform was debated for {99} hours. The tax rate is {99}%.",
        "URL: https://example.com/products/{99999}/reviews?page={9}",
        "Birthday party for {99} guests, room {999}, from 18:00. Bring your own drinks.",
        "customer,visits,region\nretail,{9999},NORTH\nonline,{999},SOUTH",
        "The unique identifier must be a string. Identifier names use lower case. The ID column is empty.",
    ],
    "check": [
        "Each client receives {9} letters a year. Client feedback is due on Friday, item {99} on the list.",
        "Staff member of the month: vote before Friday. We hired {99} workers and {9} managers.",
        "Handle with care. The handle broke after {999} uses. Account name rules are on page {99}.",
        "File a complaint within {99} days. File formats: PDF, DOCX, XLSX. Reference books are on floor {9}.",
        "The hardware shop sells {9999} parts. Hardware version {9}.{9}. Device drivers are free.",
        "The cell has a size of {99} by {99}. Fax machines are rare. Number of phones sold: {99999}.",
        "Users online: {9999}. User rating {9}.{9}. The user must accept the terms before {9} pm.",
        "Client wants {999} units of model {AA-999}. Lead time {99} days, price {9999} USD.",
        "She was born in a small town and moved in {99} days. The company was born in a garage.",
        "Secret code words are fun for children aged {9} to {99}. The passphrase must have four words.",
        "Booking opens at 8:00. Booking fee ${9}.50. The code is on GitHub, issue {999}.",
        "WARNING: STOP the machine before cleaning. NOTICE: door {99} is locked.",
        "National identity and social policy, volume {9}, pages {999}-{999}.",
        "See https://example.org/docs/v{9}/install#step-{9} and https://example.org/blog/2024/05/post",
        "The worker threads: {99}. Worker 2 restarted after {9999} ms. File handle leak fixed in {9}.{9}.{9}.",
        "region;clients;growth\neast;{9999};{9}%\nwest;{999};{9}%",
        "Customer code of practice, edition {9}. The customer account team grew to {99} people.",
        "Reference letter templates are in folder {9}. Unique visitors: {99999}. Personnel costs: {999}k.",
    ],
}


def _make(shape: str, kind: str, half: str, r: random.Random) -> str:
    if kind in ("PHONE", "DATE"):
        shape = re.sub(r"19(?=\d\d|\\)|\+49|791|794|987", lambda m: m[0].replace("9", r"\9"), shape)
        shape = re.sub(r"(%\w)|(\\.)|([A-Za-z])", lambda m: m[1] or m[2] or "\\" + m[3], shape)
    return _value(re.sub(r"%([wnsM])", lambda m: "".join("\\" + c for c in r.choice(_FILL[half][m[1]])), shape), r)


def practice_ids_4(split: str, seed: int = 20270125) -> List[Document]:
    half = "check" if split.endswith("-check") else "tune"
    name, docs = f"check-{split}" if half == "check" else split, []
    if "clean" in split:
        for t, template in enumerate(CLEAN[half]):
            r = random.Random(f"{seed}/{split}/{t}")
            for i in range(6):
                text = re.sub(r"\{([9A\-]+)\}", lambda m: _value(m[1], r), template)
                docs.append(Document(f"{name}-{t}-{i}", text, [], f"{split}-{t}", ["clean"]))
        return docs
    for kind, halves in KINDS.items():
        who, labels, foreign, shapes = halves[half]
        for w, (way, (kinds, *wordings)) in enumerate(WAYS.items()):
            if kind not in kinds:
                continue
            r = random.Random(f"{seed}/{split}/{kind}/{way}")
            for i, shape in enumerate(r.sample(shapes, 4)):
                label = labels[(i + w) % len(labels)]
                slots = {"l": label, "L": label[0].upper() + label[1:], "s": re.sub(r"\W+", "_", label.lower()).strip("_"),
                         "S": who, "T": foreign[(i + w) % len(foreign)]}
                setting, text, spans, at = wordings[half == "check"], "", [], 0
                for m in re.finditer(r"\{([lLsSTVWX])\}", setting):
                    text += setting[at:m.start()]
                    at = m.end()
                    if m[1] in slots:
                        text += slots[m[1]]
                        continue
                    value = _make(shape if m[1] == "V" else r.choice(shapes), kind, half, r)
                    if way in ("url", "file name"):
                        value = re.sub(r"[ /]", "-", value)
                    spans.append((len(text), len(text) + len(value), kind))
                    text += value
                docs.append(Document(f"{name}-{kind}-{w}-{i}", text + setting[at:], spans, f"{split}-{kind}-{w}", [kind]))
    return docs
