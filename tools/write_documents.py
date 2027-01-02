#!/usr/bin/env python3
"""Varied documents to train and test on, written by a language model on this computer around invented people.

    python tools/write_documents.py write MODEL OUT.jsonl --count 3000 [--seed 1] [--at-once 6] [--nobody]
    python tools/write_documents.py fill TEMPLATES.jsonl OUT.jsonl [--times 10] [--seed 1]

`write` invents people, numbers and a situation, and asks a model in Ollama on this computer (nothing leaves it) for a document
with exactly these values. What comes back is kept with a slot for every value, so it is known what is private and where.
What the model made up by itself is marked "unsure" and counts neither way. `fill` puts new invented values in the slots.
With --nobody the documents name no person: menus, labels, reports and the like, where years, times and amounts are ordinary too.
Use a model whose licence allows this: Gemma 4 and Qwen 3.5 are Apache 2.0. Test on documents by another model than the one trained on.
"""

import argparse
import json
import random
import re
import sys
import urllib.request
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path[:0] = [str(Path(__file__).resolve().parent.parent), str(Path(__file__).resolve().parent)]
import word_model_texts as made  # noqa: E402

HERE = "http://127.0.0.1:11434/api/chat"
PLACES = """a small hospital|a parcel company|a secondary school|a city council office|a law firm|an insurance company|a hotel|a software company|a bank branch
a housing association|a trade union|a music festival|a car repair shop|a charity|a university department|a police station|a restaurant kitchen|a building site
an online shop|a recruitment agency|a sports club|a care home|a travel agency|a warehouse|a newspaper|a dental practice|an airline crew office|a farm cooperative
a theatre company|an energy supplier|a family planning a reunion|a group of old friends|neighbours in one street|a gaming community|a parents' group|a research lab""".replace("\n", "|").split("|")
SHAPES = """a group chat with many short messages|a support chat|an email thread with several replies, newest first|a single informal email|a formal letter
meeting minutes|an incident report|a handover note between shifts|a transcript of a phone call|a filled-in form|a case file note|a performance review
a forum thread with several posters|a page of social media posts and replies|a witness statement|a complaint|a ticket with comments and status changes|a diary entry
a reference letter|a newsletter item about colleagues|a log of a working day with times|an interview with questions and answers|a memo|a to-do list with names
a farewell speech|a table of staff followed by remarks|a voice message typed out|notes scribbled during a visit|an onboarding checklist|a dispute between two people""".replace("\n", "|").split("|")
TONES = ["plain and businesslike", "very casual, with slang", "hurried, with typing mistakes and hardly any capital letters", "warm and chatty", "stiff and official", "annoyed", "dry and detailed"]
LENGTHS = [(60, 3), (150, 4), (300, 4), (450, 3), (650, 2)]
CLIPPED = ["sunny", "bear", "ace", "red", "duke", "bug", "moose", "doc", "skip", "pepper", "smiley", "turbo", "sparky", "birdie", "tank", "coach", "books", "lucky", "ginger", "chip"]

NOBODY = """the cover and contents page of an annual report|the settings screen of an app, as a list of its menus, buttons and labels|a release note with sections for new things, changes and bugs|a system log with times and levels
an empty form with its field names and instructions|a price list as a table|a user manual page with numbered steps|a glossary of abbreviations|a timetable|a safety sheet with warnings|a risk register as a table with columns such as Likelihood and Severity
a policy about passwords or data|a recipe card|a product label|a course outline by week|a quarterly summary with figures|an error message and how to solve it|a checklist|a questionnaire with answer options|a terms and conditions section
a configuration file with comments|an agenda without names|a job advert|a weather bulletin|the rules of a game|a maintenance schedule|a data dictionary that explains the columns of a database|a table of test results|an invoice template with its fields empty
a frequently asked questions page|signs and notices in a building|a slide with bullet points|a meeting template|a list of medical abbreviations with meanings|a packing list|a product review without a signature|a status page with incidents|a legal definition list""".replace("\n", "|").split("|")


def nickname(r, first, last):
    """Short forms and pet names."""
    a, b = (re.sub(r"[^\w]", "", x) or x for x in (first, last))
    half = a[:r.choice((2, 3, 3, 4))]
    how = r.random()
    name = (half if how < 0.3 else half + r.choice(("y", "ie", "o", "s", "i")) if how < 0.55 else b[:r.choice((3, 4))] + r.choice(("", "y", "o")) if how < 0.65
            else a[0] + b[0] if how < 0.72 else a[0] + r.choice(("J", ".J.", "-" + b[:3])) if how < 0.78 else a[-4:] if how < 0.84 else r.choice(CLIPPED))
    return name[0].upper() + name[1:]


def staff_number(r):
    d = lambda n: "".join(r.choice("0123456789") for _ in range(n))  # noqa: E731
    c = lambda n: "".join(r.choice("ABCDEFGHJKLMNPRSTVWXZ") for _ in range(n))  # noqa: E731
    return r.choice((lambda: d(r.choice((4, 5, 5, 6, 7, 8))), lambda: c(r.choice((1, 2, 3))) + d(r.choice((3, 4, 5, 6))), lambda: c(r.choice((2, 3, 4))) + "-" + d(r.choice((3, 4, 5, 6))),
                     lambda: c(2) + "-" + d(2) + "-" + d(4), lambda: d(2) + "-" + d(4), lambda: c(3) + "/" + d(4) + "/" + c(1), lambda: "#" + d(5), lambda: made.code(r)))()


def person(r):
    first, last = made.first_name(r).strip("."), made.last_name(r)
    while len(first) < 3:
        first = made.first_name(r).strip(".")
    return {"first": first, "last": last, "nick": nickname(r, first, last), "staff": staff_number(r), "user": made.username(r, first, last), "ref": made.code(r),
            "phone": r.choice(("555-01{:02d}", "+1 (415) 555-01{:02d}", "+44 20 7946 09{:02d}", "0161 496 07{:02d}", "212.555.01{:02d}")).format(r.randint(0, 99)),
            "email": re.sub(r"[^a-z]", "", first.lower()) + "." + re.sub(r"[^a-z]", "", last.lower()) + "@" + r.choice(made.WORDS) + r.choice(made.WORDS) + r.choice((".example", ".test", ".com", ".org")),
            "street": made.address(r, True), "born": f"{r.randint(1, 28)} {r.choice(made.MONTHS)} {r.randint(1938, 2008)}"}


PLAIN = [lambda r: f"form {made._letters(r, 2)}-{r.randint(10, 999)}", lambda r: f"room {r.randint(1, 9)}.{r.randint(10, 60)}", lambda r: f"error E{r.randint(100, 9999)}", lambda r: f"model {made._letters(r, 2)}{r.randint(100, 9900)}",
         lambda r: f"version {r.randint(1, 12)}.{r.randint(0, 20)}", lambda r: f"gate {r.choice('ABCD')}{r.randint(1, 40)}", lambda r: f"line {r.randint(2, 99)}", lambda r: f"page {r.randint(2, 400)}", lambda r: f"section {r.randint(1, 20)}.{r.randint(1, 9)}"]
LABEL = {"first": "first_name", "last": "last_name", "nick": "first_name", "staff": "employee_id", "user": "user_name", "ref": "customer_id", "phone": "phone_number", "email": "email",
         "street": "street_address", "born": "date_of_birth", "firm": "company_name", "plain": "ordinary"}


def situation(r):
    """A prompt and the values in it, by slot."""
    cast = [person(r) for _ in range(r.choice((1, 2, 2, 3, 3, 4, 5)))]
    words = r.choices([n for n, _ in LENGTHS], [w for _, w in LENGTHS])[0]
    values, lines = {}, []
    for i, p in enumerate(cast):
        say = {"first": "first name {}", "last": "last name {}"}
        if r.random() < 0.55:
            say["nick"] = r.choice(("called {} by everyone", "goes by {}", "signs messages as {}", "nickname {}, which the text uses without explaining it", "known as {}"))
        for what, how, often in (("staff", r.choice(("staff number {}", "employee ID {}", "badge {}", "personnel number {}, in a sentence rather than after a label", "payroll number {}")), 0.45), ("user", "user name {}", 0.2), ("ref", r.choice(("customer number {}", "case reference {}", "member number {}")), 0.2),
                                 ("phone", "phone {}", 0.2), ("email", "email {}", 0.2), ("street", "lives at {}", 0.15), ("born", "born on {}", 0.1)):
            if r.random() < often * (0.6 if words < 100 else 1):
                say[what] = how
        for what in say:
            values[f"{i}.{what}"] = p[what]
        lines.append("- " + ", ".join(how.format(p[what]) for what, how in say.items()))
    if r.random() < 0.4:
        values["firm"] = f"{made.last_name(r)} {r.choice(('Ltd', 'Group', '& Sons', 'Partners', 'Logistics', 'Clinic', 'Trust'))}"
        lines.append(f"- The organisation is called {values['firm']}")
    for k in range(r.choice((0, 0, 1, 2, 3))):
        values[f"plain{k}"] = r.choice(PLAIN)(r)
        lines.append(f"- Also mention {values[f'plain{k}']}, which has nothing to do with a person")
    names = r.choice(("After the first mention, use only first names or nicknames.", "Use mostly last names, some of them alone.", "Mix full names, first names and nicknames the way people do.",
                      "Never write a full name; people use first names or nicknames.", "Use nicknames more than once, also in the middle of sentences.", "Name some people only once, in passing."))
    return (f"Write {r.choice(SHAPES)} from {r.choice(PLACES)}. About {words} words. Tone: {r.choice(TONES)}.\nPeople and details:\n" + "\n".join(lines) + f"\n{names} Write every value exactly as given, "
            "with the same capitals. Not every detail has to be used. Do not invent other names of people or places, numbers, codes, addresses or dates. Give only the document itself, without an introduction or remarks."), values


def ordinary_situation(r):
    """A prompt for a document that names nobody."""
    words = r.choices([n for n, _ in LENGTHS], [w for _, w in LENGTHS])[0]
    look = r.choice(("Put short labels of one word on lines of their own.", "Use headings in Title Case.", "Use **bold** labels followed by a colon.", "Use a table with | between the columns.", "Use capitals for abbreviations.", "Write it as plain text without any layout.", "Use bullet points."))
    return (f"Write {r.choice(NOBODY)} from {r.choice(PLACES)}. About {words} words. {look} Where a year fits, use {r.randint(1985, 2045)}. Name no person, no company and no town or street, and give no phone number, "
            "address of mail, user name or personal number. Give only the document itself, without an introduction or remarks.")


def template(text, values):
    """The text with {{slot}} for every value. Longest first, so that a first name in an address of mail stays there."""
    for slot, value in sorted(values.items(), key=lambda x: -len(x[1])):
        what = slot.split(".")[-1]
        flags = 0 if what in ("nick", "first", "last", "plain") else re.IGNORECASE
        text = re.sub(r"(?<![\w{.])" + re.escape(value) + r"(?![\w}])", "{{" + slot + "}}", text, flags=flags)
    return text


def ask(model, prompt, seed, words=900):
    body = {"model": model, "messages": [{"role": "user", "content": prompt}], "stream": False, "think": False, "options": {"temperature": 1.0, "seed": seed, "num_predict": words * 2, "num_ctx": 4096}}
    with urllib.request.urlopen(urllib.request.Request(HERE, json.dumps(body).encode(), {"Content-Type": "application/json"}), timeout=900) as f:
        answer = json.load(f)
    return answer["message"]["content"].strip() if answer.get("done_reason") == "stop" else ""


def write(model, out, count, seed, at_once, nobody=False):
    """Goes on where it stopped."""
    done = {json.loads(x)["n"] for x in out.open(encoding="utf-8")} if out.exists() else set()

    def one(n):
        if nobody:
            return n, re.sub(r"\A```\w*\n|\n```\Z", "", ask(model, ordinary_situation(random.Random(f"nobody-{seed}-{n}")), seed * 100000 + n)), {}
        prompt, values = situation(random.Random(f"{seed}-{n}"))
        return n, template(re.sub(r"\A```\w*\n|\n```\Z", "", ask(model, prompt, seed * 100000 + n)), values), values
    with ThreadPoolExecutor(at_once) as pool, out.open("a", encoding="utf-8") as f:
        for n, text, values in pool.map(one, (n for n in range(count) if n not in done)):
            used = set(re.findall(r"\{\{([\w.]+)\}\}", text))
            f.write(json.dumps({"n": n, "text": text if nobody or len(used) >= 2 else "", "values": {k: v for k, v in values.items() if k in used}, **({"nobody": True} if nobody else {})}, ensure_ascii=False) + "\n")
            f.flush()


SLOT = re.compile(r"\{\{([\w.]+)\}\}")
OWN = re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+|https?://\S+|@\w+|[\w./:#-]*\d[\w./:#-]*\d[\w./#-]*|\b[A-Z][a-z]+(?: [A-Z][a-z]+)*")

# a year, a time, an amount, a share or a number of steps: never private in a document that names nobody
AMOUNT = re.compile(r"(?:19|20)\d\d(?:[-/](?:19|20)?\d\d)?|[012]?\d:[0-5]\d(?::[0-5]\d)?|\d{1,3}(?:[.,]\d+)*|\d{1,3}[./]\d{1,3}")
ROADS = set("street road avenue drive lane boulevard way court place square park crescent terrace highway bridge bay hill valley river lake".split())
CALENDAR = set("january february march april may june july august september october november december monday tuesday wednesday thursday friday saturday sunday".split())


def bare_street(address):
    """"14 Quillfern Drive" to "Quillfern Drive": people name a street without the house too. As it is when nothing clear is left."""
    street = re.sub(r" (?:Suite|Apt\.?|Unit) \d+$", "", re.sub(r"^\d+\w?,? ", "", address).split(",")[0])
    street = re.sub(r" \d+\w?$", "", street).strip()
    return street if re.search(r"[^\W\d]{4}", street) and not re.search(r"\d", street) and len(street) > 6 else address


def ordinary_words(docs, often=3):
    """Words that the documents also write in lower case: with a capital they are no name that the model made up."""
    count = Counter(w for d in docs for w in set(re.findall(r"\b[a-z]+\b", SLOT.sub(" ", d["text"]))))
    return {w for w, n in count.items() if n >= often} | CALENDAR


def fill(d, r, same=False, ordinary=CALENDAR):
    """(text, spans, parts): one document with values. `same` keeps those it was written with."""
    common = set(made._common_words())
    again = {w for k, v in d["values"].items() if "." in k for w in v.lower().split() if len(w) > 3 and w not in common}
    own = re.compile("|".join([rf"(?i:\b{re.escape(w)}\b)" for w in sorted(again)] + [OWN.pattern]))
    cast, out, spans, parts, size = {}, [], [], [], 0
    for k, piece in enumerate(SLOT.split(d["text"])):
        if k % 2:
            who, _, what = piece.rpartition(".")
            kind = what if who else re.sub(r"\d", "", what)
            if same or kind == "plain":
                value = d["values"].get(piece, "")
            elif kind == "firm":
                value = cast.setdefault("firm", f"{made.last_name(r)} {d['values'][piece].split(' ')[-1]}")
            else:
                value = cast.setdefault(who, person(r))[kind]
                if kind == "street" and r.random() < 0.35:
                    value = bare_street(value)
            if kind != "plain":
                spans.append([size, size + len(value), LABEL[kind]])
                parts.append(kind)
            piece = value
        else:       # what the model made up itself, and values it wrote again in another case
            for m in own.finditer(piece):
                if d.get("nobody") and AMOUNT.fullmatch(m[0].rstrip(".:/")):
                    continue
                words = m[0].lower().split()
                name = m[0][0].isalpha() and not any(c.isdigit() or c == "@" for c in m[0])
                if not name or any(w in again or (len(w) > 2 and w not in common and w not in ordinary) for w in words) or (len(words) > 1 and words[-1] in ROADS):
                    spans.append([size + m.start(), size + m.end(), "unsure"])
                    parts.append("unsure")
        out.append(piece)
        size += len(piece)
    return "".join(out), spans, parts


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="what", required=True)
    w, f = sub.add_parser("write"), sub.add_parser("fill")
    w.add_argument("model")
    w.add_argument("out", type=Path)
    w.add_argument("--count", type=int, default=3000)
    w.add_argument("--at-once", type=int, default=6)
    w.add_argument("--nobody", action="store_true", help="documents that name no person")
    f.add_argument("templates", type=Path)
    f.add_argument("out", type=Path)
    f.add_argument("--times", type=int, default=1, help="1 keeps the values it was written with")
    for p in (w, f):
        p.add_argument("--seed", type=int, default=1)
    args = ap.parse_args()
    if args.what == "write":
        return write(args.model, args.out, args.count, args.seed, args.at_once, args.nobody)
    docs, r = [d for d in map(json.loads, args.templates.open(encoding="utf-8")) if d["text"]], random.Random(args.seed)
    ordinary = ordinary_words(docs)
    with args.out.open("w", encoding="utf-8") as out:
        for k in range(args.times):
            for d in docs:
                if k % 2 and d.get("nobody"):       # nothing new comes into these, so half as often
                    continue
                text, spans, parts = fill(d, r, args.times == 1, ordinary)
                if args.times > 1:
                    text, spans = made.other_case(text, spans, r)
                out.write(json.dumps({"text": text, "spans": spans, "parts": parts}, ensure_ascii=False) + "\n")
    print(len(docs), "documents,", args.times, "times")


if __name__ == "__main__":
    sys.exit(main())
