"""Evaluation documents with exact character positions for every private value.

Templates mark values as {TYPE}. `dev` is for tuning rules and choosing models.
`test` uses different templates and different value pools. Look at `test` scores,
not at its individual failures, or it stops measuring anything.
"""

import hashlib
import json
import random
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Tuple

from .values import SENSITIVE, SENSITIVE_LABELS, Values

Span = Tuple[int, int, str]


@dataclass
class Document:
    id: str
    text: str
    spans: List[Span]
    cluster: str  # documents from one template are not independent
    tags: List[str] = field(default_factory=list)


# (group, template). The group names a document kind for per-kind reporting.
DEV = [
    ("letter", "Dear {GIVEN_NAME},\n\nThank you for your visit on {DATE}. Please confirm that {ADDRESS} is still your home address, or call us at {PHONE}.\n\nKind regards,\n{PERSON}"),
    ("letter", "{PERSON}\n{ADDRESS_LINES}\n\nRe: Your claim\n\nWe wrote to you at {EMAIL} but the message was returned."),
    ("letter", "To whom it may concern,\n\nI confirm that {PERSON} has rented the unit at {ADDRESS} since {DATE}. Rent has always been paid on time.\n\n{PERSON}, Property Manager"),
    ("email", "From: {PERSON} <{EMAIL}>\nTo: {EMAIL}\nSubject: Quarterly numbers\n\nHi {GIVEN_NAME}, the draft is attached. Ring me on {PHONE} if the totals look off."),
    ("email", "hey can you send the contract to {EMAIL}? {PERSON} needs it before friday. thanks"),
    ("form", "First and last name: {PERSON}\nDate of birth: {DATE}\nSocial Security Number: {SSN}\nMailing address: {ADDRESS}\nDaytime phone: {PHONE}\nEmail: {EMAIL}"),
    ("form", "EMPLOYEE RECORD\nName\t{PERSON}\nSSN\t{SSN}\nHired\t{DATE}\nDirect deposit\tRouting 021000021 Account number {BANK_ACCOUNT}"),
    ("medical", "Patient: {PERSON}   MRN: {MRN}   DOB: {DATE}\nHealth plan ID: {HEALTH_PLAN}\nThe patient is a {AGE}-year-old who presented with chest pain. Seen by Dr. {PERSON}."),
    ("medical", "Referral note. {PERSON}, age {AGE}, was discharged on {DATE}. Follow up by phone at {PHONE}."),
    ("legal", "IN THE SUPERIOR COURT\n\n{PERSON}, Plaintiff,\nv.\n{PERSON}, Defendant.\n\nThe Defendant resides at {ADDRESS} and holds account number {BANK_ACCOUNT} at First National Bank."),
    ("legal", "AFFIDAVIT\n\nI, {PERSON}, of {ADDRESS}, swear that on {DATE} I met with {PERSON} and received the documents described below."),
    ("finance", "Invoice for {COMPANY}\nBill to: {PERSON}, {ADDRESS}\nPaid with card {CARD} on {DATE}."),
    ("finance", "Please wire the deposit to IBAN {IBAN}, account holder {PERSON}."),
    ("chat", "[10:42] Agent: May I have your name?\n[10:42] Customer: {PERSON}\n[10:43] Agent: And the card number?\n[10:43] Customer: {CARD}\n[10:44] Customer: my email is {EMAIL}"),
    ("log", "2025-03-04T10:22:31Z INFO login ok user={EMAIL} ip={IP} agent=Safari"),
    ("travel", "Traveller {PERSON}, passport no. {PASSPORT}, arrives on {DATE}. Emergency contact: {PERSON}, {PHONE}."),
    ("notes", "Met with {PERSON} and {PERSON} about the lease. {GIVEN_NAME} will send comments to {EMAIL} by Tuesday."),
    ("ids", "Health card number: {OHIP}\nPatient {PERSON}"),
    ("ids", "RAMQ: {RAMQ}\nNom: {PERSON}"),
    ("ids", "Alien Registration Number: {A_NUMBER}\nApplicant: {PERSON}"),
    ("ids", "PAN: {PAN}\nAccount holder: {PERSON}"),
    ("ids", "CURP: {CURP}\nNombre: {PERSON}"),
    ("ids", "Scanned passport page\n{MRZ}"),
    ("ids", "Send the refund to my Ethereum wallet {ETH_WALLET} today."),
    ("ids", "Recovery phrase: {SEED_PHRASE}"),
    ("keys", "export API_KEY={API_KEY}\nnpm start"),
    ("keys", "{API_KEY}"),
    ("sensitive", "Name: {PERSON}\n{LABELLED}\nCity of birth: on file"),
    ("clean", "Agenda\n1. Review the budget for the Engineering and Sales departments\n2. Vote on the new travel policy\n3. Any other business\n\nOrder 48213 shipped in two boxes. Version 4.12.1 fixes the printer driver."),
    ("clean", "Chapter 3: Design Thinking\n\nVisual tools help teams share ideas. In the Challenge phase, the group picks one problem and writes down every assumption. The Insight phase comes next."),
    ("clean", "Product: Oak Dining Table\nSKU: 7741-220\nColour: Walnut Brown\nIn stock: Yes\nWarranty: Limited, two years\nReturn policy: Items may be returned within 30 days."),
    ("clean", "Status\tPriority\tDepartment\nOpen\tHigh\tMarketing\nClosed\tLow\tFinance\nPending\tMedium\tHuman Resources"),
]
TEST = [
    ("letter", "{DATE}\n\n{PERSON}\n{ADDRESS_LINES}\n\nDear Mr. {FAMILY_NAME},\n\nYour application has been approved. Questions can go to {EMAIL} or {PHONE}."),
    ("letter", "I am writing on behalf of my neighbour, {PERSON}, who lives at {ADDRESS}. The street light outside has been broken since {DATE}."),
    ("email", "On {DATE}, {PERSON} wrote:\n> Could you forward this to {PERSON}? The best address is {EMAIL}.\n\nDone. I also left a voicemail at {PHONE}."),
    ("email", "Subject: Re: moving day\n\nThe new place is {ADDRESS}. {GIVEN_NAME} has the keys, mobile {PHONE}."),
    ("form", "APPLICANT INFORMATION\nFull legal name    {PERSON}\nBirth date         {DATE}\nSSN                {SSN}\nCurrent residence  {ADDRESS}\nContact            {PHONE} / {EMAIL}"),
    ("form", "Emergency contact form\nChild: {PERSON}\nParent or guardian: {PERSON}\nHome phone: {PHONE}\nDoctor: Dr. {PERSON}"),
    ("medical", "DISCHARGE SUMMARY\nName: {PERSON}\nMedical record number {MRN}\nAdmitted {DATE}, discharged {DATE}\nInsurance member ID {HEALTH_PLAN}\n\n{AGE} y/o with type 2 diabetes. Will follow up with Dr. {PERSON}."),
    ("medical", "Spoke with {PERSON}'s daughter {GIVEN_NAME} today at {PHONE}. She says the new dose is working."),
    ("legal", "This Agreement is made on {DATE} between {COMPANY} and {PERSON}, residing at {ADDRESS} (the \"Tenant\")."),
    ("legal", "Q. Please state your name for the record.\nA. {PERSON}.\nQ. And your Social Security number?\nA. It is {SSN}.\nQ. Where did you live on {DATE}?\nA. At {ADDRESS}."),
    ("finance", "Direct debit authorisation\nAccount name: {PERSON}\nAccount number: {BANK_ACCOUNT}\nIBAN: {IBAN}\nSigned on {DATE}"),
    ("finance", "Receipt 88120. {PERSON} paid $1,240.00 with Visa {CARD}. A copy was sent to {EMAIL}."),
    ("chat", "customer: hi its {PERSON}\ncustomer: i moved to {ADDRESS}\nagent: thanks {GIVEN_NAME}, what number can we reach you at\ncustomer: {PHONE}"),
    ("log", "WARN 14:02:11 failed login for {EMAIL} from {IP}, account locked"),
    ("travel", "Booking confirmed for {PERSON} (passport {PASSPORT}). Check in on {DATE}. Send changes to {EMAIL}."),
    ("notes", "Interview notes: {PERSON} grew up in a small town, later worked for {COMPANY}. {PERSON}, a former manager, gave a reference."),
    ("table", "Name,Email,Phone,Birthday\n{PERSON_PLAIN},{EMAIL},{PHONE},{DATE}\n{PERSON_PLAIN},{EMAIL},{PHONE},{DATE}\n{PERSON_PLAIN},{EMAIL},{PHONE},{DATE}"),
    ("ids", "Ontario health number {OHIP} belongs to {PERSON}."),
    ("ids", "Quebec health insurance card: {RAMQ}, expires next year"),
    ("ids", "USCIS notice. Beneficiary {PERSON}. A-Number: {A_NUMBER}"),
    ("ids", "Permanent Account Number {PAN} was verified by the tax office."),
    ("ids", "Clave CURP {CURP}, expedida a {PERSON}"),
    ("ids", "{MRZ}\n\nImage captured at the border kiosk."),
    ("ids", "wallet: {ETH_WALLET}\nstatus: confirmed"),
    ("ids", "I wrote down the wallet seed phrase: {SEED_PHRASE}\nplease keep it safe"),
    ("keys", "The build fails with 401. We use the key {API_KEY} in staging."),
    ("keys", '{{"service": "chat", "apiKey": "{API_KEY}", "timeout": 30}}'),
    ("sensitive", "Intake form\nClient: {PERSON}\n{LABELLED}\nReferred by: self"),
    ("clean", "Minutes\nThe Finance and Legal teams presented. The Board approved the Annual Report. Next review is in the spring. Ticket 10442 stays open until version 2.0.3 ships."),
    ("clean", "Reflection and Learning\n\nStorytelling made the abstract concrete. Our group used Mind Mapping to sort the feedback, then ranked each idea by cost and effort."),
    ("clean", "Item,Qty,Unit price,Category\nGarden Hose,4,19.99,Outdoor\nDesk Lamp,2,34.50,Lighting\nCoffee Grinder,1,59.00,Kitchen"),
    ("clean", "Clearance: Top Secret\nLocation type: Warehouse\nShift: Night\nTraining: Complete\nEquipment: Forklift, Pallet Jack"),
]
_SLOT = re.compile(r"\{\{|\}\}|\{([A-Z_]+)\}")


def _render(template: str, values: Values) -> Tuple[str, List[Span]]:
    out, spans, last = [], [], 0
    length = 0

    def add(s):
        nonlocal length
        out.append(s)
        length += len(s)

    for m in _SLOT.finditer(template):
        add(template[last:m.start()])
        last = m.end()
        kind = m.group(1)
        if kind is None:
            add(m.group()[0])
            continue
        if kind == "LABELLED":
            i = values.r.randrange(len(SENSITIVE))
            add(SENSITIVE_LABELS[i] + ": ")
            kind, value = "SENSITIVE", SENSITIVE[i][values.split == "test"]
        elif kind == "FAMILY_NAME":
            from .values import FAMILY
            kind, value = "PERSON", values.r.choice(FAMILY[values.split])
        elif kind == "PERSON_PLAIN":
            kind, value = "PERSON", values.PERSON().replace(",", "")
        else:
            value = getattr(values, kind)()
            kind = {"GIVEN_NAME": "PERSON", "ADDRESS_LINES": "ADDRESS"}.get(kind, kind)
        spans.append((length, length + len(value), kind))
        add(value)
    add(template[last:])
    return "".join(out), spans


def synthetic(split: str, per_template: int = 12, seed: int = 20261230) -> List[Document]:
    """Generate the `dev` or `test` documents. Same input, same documents."""
    templates = {"dev": DEV, "test": TEST}[split]
    docs = []
    for t, (group, template) in enumerate(templates):
        rng = random.Random(f"{seed}/{split}/{t}")
        # A template without slots always gives the same text
        for i in range(per_template if "{" in template else 1):
            text, spans = _render(template, Values(split, rng))
            docs.append(Document(f"{split}-{t}-{i}", text, spans, f"{split}-{t}", [group]))
    return docs


def _wrap(text: str, width: int = 60) -> str:
    """Break lines the way a PDF does, inside names and addresses too."""
    out, column = [], 0
    for c in text:
        column = 0 if c == "\n" else column + 1
        if c == " " and column >= width:
            c, column = "\n", 0
        out.append(c)
    return "".join(out)


def _upper(text: str) -> str:
    return "".join(u if len(u := c.upper()) == 1 else c for c in text)


# Every change keeps the length, so the marked spans stay right
STRESS = {
    "capitals": _upper,
    "lower-case": lambda t: "".join(x if len(x := c.lower()) == 1 else c for c in t),
    "wrapped-lines": _wrap,
    "hard-spaces": lambda t: t.replace(" ", "\u00a0"),
    "curly-marks": lambda t: t.replace("'", "\u2019").replace("-", "\u2011"),
}


def stressed(doc: Document, how: str) -> Document:
    # Keys and wallets stop being valid in another case
    skip = {"API_KEY", "SEED_PHRASE", "ETH_WALLET", "EMAIL"} if how in ("capitals", "lower-case", "curly-marks") else set()
    text = STRESS[how](doc.text)
    for a, b, kind in doc.spans:
        if kind in skip:
            text = text[:a] + doc.text[a:b] + text[b:]
    return Document(f"{doc.id}+{how}", text, doc.spans, doc.cluster, [*doc.tags, how])


# Documents for the optional medical and job title filters. The word lists were
# written by hand from everyday knowledge, not taken from the libraries.
CONDITIONS = ["type 2 diabetes", "asthma", "major depressive disorder", "HIV", "hepatitis C", "breast cancer",
              "epilepsy", "bipolar disorder", "rheumatoid arthritis", "Crohn's disease", "multiple sclerosis",
              "schizophrenia", "chronic kidney disease", "atrial fibrillation", "endometriosis", "lupus",
              "Parkinson's disease", "anorexia nervosa", "psoriasis", "COPD", "hypertension", "sleep apnea",
              "post-traumatic stress disorder", "gonorrhea", "lymphoma", "ulcerative colitis", "gout", "autism"]
DRUGS = ["metformin", "lisinopril", "atorvastatin", "sertraline", "Prozac", "Humira", "levothyroxine", "warfarin",
         "Xanax", "methadone", "lithium", "gabapentin", "Truvada", "insulin glargine", "Ozempic", "tamoxifen",
         "olanzapine", "Adderall", "prednisone", "clozapine", "naltrexone", "Viagra", "oxycodone", "Biktarvy"]
JOBS = ["Senior Accountant", "Registered Nurse", "Marketing Director", "Software Engineer", "Chief Financial Officer",
        "Warehouse Supervisor", "Dental Hygienist", "Elementary School Teacher", "Project Manager", "Truck Driver",
        "Paralegal", "Human Resources Manager", "Pharmacist", "Electrician", "Data Analyst", "Vice President of Sales",
        "Social Worker", "Executive Assistant", "Civil Engineer", "Police Officer", "Bookkeeper", "Store Manager"]
FILTERS = [
    ("medical-filter", "History: {CONDITION}, {CONDITION} and {CONDITION}. Current medications include {DRUG} and {DRUG}."),
    ("medical-filter", "She was diagnosed with {CONDITION} in her thirties and has taken {DRUG} ever since."),
    ("medical-filter", "Rx: {DRUG} 20 mg, once daily\nRx: {DRUG} 5 mg, at bedtime\nIndication: {CONDITION}"),
    ("medical-filter", "I am writing to ask for time off. My {CONDITION} has got worse and the {DRUG} makes me tired."),
    ("job-filter", "Best regards,\n{PERSON}\n{JOB}"),
    ("job-filter", "Position: {JOB}\nDepartment: Operations\nStatus: Full time"),
    ("job-filter", "{PERSON} has worked here as a {JOB} since the office opened."),
    ("job-filter", "Current occupation: {JOB}. Previous occupation: {JOB}."),
]


def filters(per_template: int = 20) -> List[Document]:
    rng, docs = random.Random(99), []
    pools = {"CONDITION": CONDITIONS, "DRUG": DRUGS, "JOB": JOBS}
    for n, (group, template) in enumerate(FILTERS):
        values = Values("dev", rng)
        for i in range(per_template):
            text, spans, at = "", [], 0
            for m in re.finditer(r"\{([A-Z_]+)\}", template):
                text += template[at:m.start()]
                value = rng.choice(pools[m[1]]) if m[1] in pools else getattr(values, m[1])()
                spans.append((len(text), len(text) + len(value), m[1]))
                text += value
                at = m.end()
            docs.append(Document(f"filters-{n}-{i}", text + template[at:], spans, f"filters-{n}", [group]))
    return docs


_KAGGLE_TYPES = {"NAME_STUDENT": "PERSON", "EMAIL": "EMAIL", "ID_NUM": "STUDENT_ID", "PHONE_NUM": "PHONE",
                 "STREET_ADDRESS": "ADDRESS", "URL_PERSONAL": "URL", "USERNAME": "USERNAME"}


def kaggle(path: Path, limit: int = 150, seed: int = 7) -> List[Document]:
    """Real student essays (Kaggle PII 2024, CC BY 4.0), downloaded separately.

    Only the author's own details are labelled, so other names the engine finds
    are not mistakes. Use this set for what was missed, not for false alarms.
    """
    rows = [r for r in json.loads(Path(path).read_text()) if any(x != "O" for x in r["labels"])]
    rows = random.Random(seed).sample(rows, min(limit, len(rows)))
    docs = []
    for r in rows:
        pos, spans = 0, []
        for tok, space, label in zip(r["tokens"], r["trailing_whitespace"], r["labels"]):
            if label != "O":
                kind = _KAGGLE_TYPES[label[2:]]
                if label[0] == "I" and spans and spans[-1][2] == kind:
                    spans[-1] = (spans[-1][0], pos + len(tok), kind)
                else:
                    spans.append((pos, pos + len(tok), kind))
            pos += len(tok) + bool(space)
        docs.append(Document(f"kaggle-{r['document']}", r["full_text"], spans, f"kaggle-{r['document']}", ["essay"]))
    return docs


def kaggle_clean(path: Path, limit: int = 100, seed: int = 7) -> List[Document]:
    """Essays with no private details, to count false alarms. A few still name
    authors or public figures, so compare two runs rather than read one alone."""
    rows = [r for r in json.loads(Path(path).read_text()) if all(x == "O" for x in r["labels"])]
    rows = random.Random(seed).sample(rows, min(limit, len(rows)))
    return [Document(f"clean-{r['document']}", r["full_text"], [], f"clean-{r['document']}", ["essay"]) for r in rows]


def golden(path: Path, limit: int = 0) -> List[Document]:
    """The older golden files, which list values without positions.

    Every whole-word occurrence of a listed value counts as private.
    """
    rows = json.loads(Path(path).read_text())["samples"]
    docs = []
    for r in rows[:limit or None]:
        text, spans = r["text"], set()
        for kind, values in r["ground_truth"].items():
            for v in values:
                pattern = r"(?<!\w)" + re.escape(v) + r"(?!\w)"
                hits = [m.span() for m in re.finditer(pattern, text)] or [m.span() for m in re.finditer(re.escape(v), text)]
                spans.update((a, b, kind) for a, b in hits)
        # Fill in the blanks to recover the template, so its copies are resampled together
        shape = text if len(text) < 500 else str(r["id"])
        for v in sorted({v for vs in r["ground_truth"].values() for v in vs}, key=len, reverse=True):
            shape = shape.replace(v, "_")
        cluster = hashlib.sha256(re.sub(r"\d", "0", shape).encode()).hexdigest()[:12]
        docs.append(Document(f"{Path(path).stem}-{r['id']}", text, sorted(spans), cluster, [r["source"]]))
    return docs


def held_back(doc_id: str) -> bool:
    """Documents that only count in totals, so that nobody tunes on them."""
    return doc_id.startswith(("test-", "check-"))


def practice(path: Path) -> List[Document]:
    """Your own documents, one JSON object per line:

    {"text": "Call [[PHONE:555 0100]]", "template": "call-1", "half": "tune"}

    Private values are marked in the text. Give copies of one template the same
    `template`, and put whole templates in either half: "tune" or "check".
    """
    docs, halves = [], {}
    for n, line in enumerate(filter(str.strip, Path(path).read_text().splitlines())):
        row, text, spans, at = json.loads(line), "", [], 0
        for m in re.finditer(r"\[\[([A-Z_]+):(.*?)\]\]", row["text"], re.S):
            text += row["text"][at:m.start()]
            spans.append((len(text), len(text) + len(m[2]), m[1]))
            text += m[2]
            at = m.end()
        half, name = row["half"], str(row.get("template", n))
        if half not in ("tune", "check") or halves.setdefault(name, half) != half:
            raise ValueError(f"document {n + 1}: half must be tune or check, the same for the whole template")
        docs.append(Document(f"{half}-{n}", text + row["text"][at:], spans, f"{half}-{name}", [half]))
    return docs


def fingerprint(docs: List[Document]) -> str:
    blob = json.dumps([(d.id, d.text, d.spans) for d in docs])
    return hashlib.sha256(blob.encode()).hexdigest()[:16]
