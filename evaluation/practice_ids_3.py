"""A third set for customer numbers and passwords: nested data, paths, commands, other languages.

    python -m evaluation --split ids-3         tune on these
    python -m evaluation --split ids-3-check   other templates and shapes: scores only
"""

import random
import re
from typing import List

from .documents import Document
from .practice_ids_2 import _fill

SHAPES = {
    "tune": {
        "C": ["99999999", "a9a9a9a9", "CUST99999", "AAA-999-A9", "99-9999-99", "cus_9a9A9a9A9a", "9999 9999", "AA9A9A9A", "AA99 9999", "C.99.9999", "999.999.99", "99999/A"],
        "P": ["«99»", "aA9aA9aA", "»-»-99", "«!99", "aaaa99#", "99»»", "A9a!A9a!", "«$«$9", "»»»", "a9~a9~A", "%A9aa&99", "»_»_99!"],
    },
    "check": {
        "C": ["9999999", "9a9a9a9a", "KD-999999", "A99-999-AA", "999 999 99", "c_9A9a9A9a9A", "AAAA9999", "9A9A9A9A9", "99 AAA 999", "K-99-999", "A9999.99", "9999-A"],
        "P": ["»99«", "9Aa9Aa9Aa", "»99-»", "99!«", "#aaaa99", "«9»9", "a!A9a!A9", "9$«$»", "»»9", "~a9A~9a", "A9&aa%99", "9»_»?"],
    },
}
TEMPLATES = {
    "tune": {
        "CUSTOMER_ID": [
            '{{"customer": {{"id": "{V}", "tier": "gold"}}, "total": 12}}', "GET /api/v2/customers/{V}/orders 200 14ms", '<customer id="{V}" status="open"/>', "customer:\n  id: {V}\n  plan: basic",
            "Kundennummer: {V}\nRechnung offen", "N° client : {V}", "Customer Ref: {V}", "[cust:{V}] payment retried", "https://shop.example/account?customer_id={V}&tab=bills", "Account no. {V} - customer since 2019",
            "customers {V} and {V} asked for the same slot", "I'm calling about account {V}, the one in my name.", "Client ID\tRegion\n{V}\tNorth\n{V}\tSouth", "REF*CR*{V}~\nDTM*011*20250301~",
            "event customerId={V} type=signup", "Your account ({V}) is paid up.", "crm_id: {V}\nsegment: retail", "Customer: {V} / Order: open",
        ],
        "PASSWORD": [
            '{{"auth": {{"user": "guest", "pass": "{V}"}}}}', "curl -u guest:{V} https://files.example/list", "postgres://guest:{V}@db.example:5432/shop", "DB_PASSWORD={V}\nDB_PORT=5432", "Passwort: {V}\nBenutzer: gast",
            "pw: {V}", "Credentials: guest / {V}", "login is guest, pw is {V}", "export ADMIN_PASS='{V}'", "- user: guest\n  passwd: {V}", "<password>{V}</password>", "sshpass -p '{V}' ssh guest@files",
            "The code for the safe and the password are the same: {V}", "my pass is {V} but don't tell anyone", "user,pass\nguest,{V}\nother,{V}", "Mot de passe : {V}",
        ],
    },
    "check": {
        "CUSTOMER_ID": [
            '{{"client": {{"ref": "{V}", "since": 2020}}}}', "POST /customers/{V}/refund 201", '<client number="{V}" region="west"/>', "client:\n  number: {V}\n  active: yes", "Kunden-Nr. {V}\nZahlung erhalten",
            "Numéro de client : {V}", "Cust Ref {V}", "(customer={V}) address changed", "https://app.example/login?client_id={V}&lang=en", "Customer since 2018, account no: {V}",
            "clients {V} and {V} were merged", "The account in question is {V}, please check.", "Customer No;Rep\n{V};open\n{V};open", "REF*11*{V}~\nPER*IC*Desk~", "event clientId={V} type=cancel",
            "Your customer account [{V}] was closed.", "crm-id={V}\nsource=web", "Client: {V} | Balance: 0",
        ],
        "PASSWORD": [
            '{{"db": {{"username": "guest", "passwd": "{V}"}}}}', "wget --user=guest --password={V} https://files.example/a", "mysql://guest:{V}@db.example/shop", "SMTP_PASS={V}\nSMTP_PORT=25", "Kennwort: {V}\nName: gast",
            "pwd: {V}", "Login details: guest / {V}", "user guest, pass {V}", "set MAIL_PASSWORD={V}", "users:\n  guest:\n    pwd: {V}", "<pwd>{V}</pwd>", "net use z: /user:guest {V}",
            "For both accounts the password is the same: {V}", "ok the pw is {V} thanks", "login;pwd\nguest;{V}\nother;{V}", "Contraseña: {V}",
        ],
    },
}
SPLITS = ["ids-3", "ids-3-check"]


def practice_ids_3(split: str, seed: int = 20270131) -> List[Document]:
    half = "check" if split.endswith("-check") else "tune"
    docs = []
    for kind, templates in TEMPLATES[half].items():
        for t, template in enumerate(templates):
            r = random.Random(f"{seed}/{split}/{kind}/{t}")
            for i, shape in enumerate(SHAPES[half][kind[0]]):
                text, spans, at = "", [], 0
                for m in re.finditer(r"\{\{|\}\}|\{V\}", template):
                    text += template[at:m.start()]
                    at = m.end()
                    if m[0] != "{V}":
                        text += m[0][0]
                        continue
                    value = _fill(shape, half, r)
                    if "/customers/" in template or "?" in template or "://" in template:
                        value = re.sub(r"[ /#?@%&]", "-", value)
                    spans.append((len(text), len(text) + len(value), kind))
                    text += value
                docs.append(Document(f"{'check-' * (half == 'check')}{split}-{kind}-{t}-{i}", text + template[at:], spans, f"{split}-{kind}-{t}", [kind]))
    return docs
