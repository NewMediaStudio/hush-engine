"""A second count beside the plain one: what still shows, without labels that cannot be right.

    python -m evaluation.label_check DOCS.jsonl FINDS.json [MORE.json ...] [--skip occupation,age] [--read 20]

Test sets have wrong labels: "STATE OF" on an empty form marked as a state, "[Your Name]" as a name, "via email" as
an address. No engine should be blamed for leaving those readable, and none should be excused for a real value.

The rule reads the label, the value and the text, never what an engine found, so it is the same for every engine.
It was fixed before its first count (1 January 2027). Reading the labels it let go, without looking at any engine,
showed real values among them (web addresses in brackets, a county whose name is also a word, a phone number marked as a mail address, a speaker in brackets), so
it was made stricter once. Changing it again means counting every engine again. It lets go of a label only if:

  empty      a place to fill in: no letter or digit, only X's, "N/A", or ordinary words in square, pointed or curly brackets
  field      the value is the name of a field and nothing else ("Temporary Password", "your email", "county of")
  impossible ordinary words as a PIN, card, phone, account or social security number or as a mail address,
             ordinary words in small letters as a place, in a text that does use capitals ("local", "in"),
             or the bare name of a cookie with no value. A private value under the wrong label still counts

Everything else counts as before, also where a reader would call the label wrong (a concert hall as a home address).
A document whose doubtful labels are all that shows is not counted as showing; it stays in the number of documents.
Always give the plain count first. This one never replaces it.

DOCS has one document a line: text, spans ([start, end, label] or {start, end, label}). FINDS is a list with one entry
for each document, in the same order: [[start, end, ...], ...].
"""

import argparse
import json
import random
import re
from collections import Counter
from functools import lru_cache
from pathlib import Path
from typing import Iterable, List, Optional, Sequence, Tuple

# Words that name a field. One of them has to be there; the words of _BESIDE may stand with it
_FIELD = frozenset("""name names surname username login email emails mail address addresses street city town state county province region country
zip postal postcode code phone telephone cell fax number numbers id ids identifier pin password passwords passcode ssn cookie cookies
api key token account contact birth date license licence plate""".split())
_BESIDE = frozenset("""a an the of via by for in on or and to your my our his her their this that first last middle full given family maiden user guest
customer client patient employee member emergency origin destination home work temporary current new old http https secure session sso text
field information service services law firm s e""".split())
_SMALL = frozenset("a an the of in on at or and to for by from with within across all any each other this that".split())
_NOTHING = frozenset(("n/a", "none", "null", "tbd", "not applicable", "not available", "not provided", "confidential", "redacted"))
_BRACKETS = re.compile(r"\[[^\[\]\d@:/.=]*\]|<[^<>\d@:/.=]*>|\{+[^{}\d@:/.=]*\}+")
_ONLY_DIGITS = re.compile(r"^(?:pin|cvv|ssn|phone_number|fax_number|account_number|credit_debit_card|credit_card_number|credit_card_numbers|bank_routing_number|ipv4|telephone_numbers_\w+)$")
_PLACE = frozenset(("state", "county", "city", "country"))


@lru_cache(maxsize=1)
def _ordinary() -> frozenset:
    words = Path(__file__).resolve().parent.parent / "hush_engine" / "data" / "common_words.txt"
    return frozenset(w.strip().lower() for w in words.read_text(encoding="utf-8").splitlines() if w.strip() and not w.startswith("#"))


def why_doubtful(label: str, text: str, a: int, b: int) -> Optional[str]:
    """"empty", "field", "impossible", or None for a label that counts."""
    label, value = label.lower(), text[a:b].strip()
    words = re.findall(r"[^\W\d_]+", value.lower())
    digits = any(c.isdigit() for c in value)
    if not any(c.isalnum() for c in value) or value.lower().strip(" []<>{}().") in _NOTHING or re.fullmatch(r"(?:[xX]{2,}[\W_]*)+", value):
        return "empty"
    usual = all(w in _SMALL or w in _FIELD or w in _BESIDE or w in _ordinary() or len(w) == 1 for w in words)
    if usual and (_BRACKETS.fullmatch(value) or _BRACKETS.fullmatch(text[max(0, a - 1):b + 1])):
        return "empty"
    # People and firms are called Street, Key or Field, and streets State Street: there the word itself has to stand in the value
    needed = "name" if "name" in label and "user" not in label else "address" if "address" in label and "email" not in label else None
    if not digits and all(w in _FIELD or w in _BESIDE for w in words):
        fields = [w for w in words if w in _FIELD and not (w == "id" and label in _PLACE)]      # Idaho
        if fields and (not needed or any(w.startswith(needed) for w in fields)):
            return "field"
    ordinary = bool(words) and not digits and all(w in _SMALL or w in _ordinary() for w in words)
    if ordinary and (_ONLY_DIGITS.match(label) or "email" in label and "@" not in value and "." not in value):
        return "impossible"
    if ordinary and label in _PLACE and value == value.lower() and any(c.isupper() for c in text[:a] + text[b:]):
        return "impossible"
    if "cookie" in label and "=" not in value and not digits and len(value.split()) == 1:
        return "impossible"
    return None


def _triple(s) -> Tuple[int, int, str]:
    return (s["start"], s["end"], s.get("label") or s.get("entity_type")) if isinstance(s, dict) else (s[0], s[1], s[2])


def missed(text: str, spans: Iterable, found: Sequence[Sequence], skip=()) -> List[Tuple[int, int, str, Optional[str]]]:
    """Every labelled value that still shows a letter or digit, and why its label is in doubt."""
    hidden = bytearray(len(text))
    for a, b, *_ in found:
        hidden[a:b] = b"\1" * (b - a)
    return [(a, b, kind, why_doubtful(kind, text, a, b)) for a, b, kind in map(_triple, spans)
            if kind not in skip and not all(hidden[i] for i in range(a, b) if text[i].isalnum())]


def count(docs: Sequence[dict], finds: Sequence[Sequence], skip=()) -> dict:
    """Documents that still show something: by all labels, and without the doubtful ones."""
    rows = [missed(d["text"], d["spans"], f, skip) for d, f in zip(docs, finds)]
    return {"documents": len(docs), "showing": sum(bool(r) for r in rows), "showing_beyond_doubt": sum(any(not why for *_, why in r) for r in rows),
            "values": sum(len(r) for r in rows), "values_beyond_doubt": sum(not why for r in rows for *_, why in r)}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("docs")
    p.add_argument("finds", nargs="*")
    p.add_argument("--skip", default="", help="labels that nobody asked to hide, with commas between them")
    p.add_argument("--read", type=int, default=0, help="print this many labels of each reason. Only for sets that may be read")
    args = p.parse_args()
    with open(args.docs, encoding="utf-8") as f:
        docs = [json.loads(x) for x in f]
    skip = set(args.skip.split(","))
    labels = [(d["text"], a, b, kind, why_doubtful(kind, d["text"], a, b)) for d in docs for a, b, kind in map(_triple, d["spans"]) if kind not in skip]
    doubts = Counter(why for *_, why in labels if why)
    print(f"{len(docs)} documents, {len(labels)} labels, in doubt {sum(doubts.values())} ({100 * sum(doubts.values()) / max(1, len(labels)):.2f}%): {dict(doubts)}")
    for path in args.finds:
        with open(path, encoding="utf-8") as f:
            finds = json.load(f)
        if len(finds) != len(docs):
            p.error(f"{path} has {len(finds)} entries for {len(docs)} documents")
        c = count(docs, finds, skip)
        print(f"{Path(path).stem:20s} still showing {c['showing']:5d} = {100 * c['showing'] / len(docs):.2f}%   without doubtful labels "
              f"{c['showing_beyond_doubt']:5d} = {100 * c['showing_beyond_doubt'] / len(docs):.2f}%   values {c['values']} and {c['values_beyond_doubt']}")
    for why in doubts if args.read else ():
        some = [x for x in labels if x[4] == why]
        for text, a, b, kind, _ in random.Random(1).sample(some, min(args.read, len(some))):
            print(f"{why:10s} {kind:24s} {text[max(0, a - 30):a]}[[{text[a:b]}]]{text[b:b + 15]}".replace("\n", "/"))


if __name__ == "__main__":
    main()
