"""Do the word model's cuts uncover people whose names are also words: Grace, Mark, Bill, Price, Long?

    python -m evaluation.names_that_are_words [--part read|check] [--show 10]
    python -m evaluation.names_that_are_words --docs DOCS.jsonl     # the same names put into other documents

Each case is an invented text with one person. It counts a name as uncovered if it is hidden
without the cuts and readable with them. Half of the cases are for reading ("read"). For the
others look at the totals only.
"""

import argparse
import json
import multiprocessing as mp
import random
import re
import zlib
from pathlib import Path

FIRST = ("Grace Hope Mark Rose Will May June Art Bill Dawn Frank Grant Joy Faith Summer Chase Hunter Mason Autumn April Ivy Lily Daisy Violet Olive Ruby Pearl Amber Crystal Jade "
         "Destiny Harmony Melody Charity Patience Prudence Constance Honor Mercy Sage Basil Heath Cliff Dale Glen Forest River Brook Skye Sunny Star Angel Christian Miles Rob Pat Sue "
         "Drew Jack Nick Gene Earnest Guy Rusty Sandy Penny Ginger Holly Robin Jay Wade Lance Pierce Chance Ace King Duke Major Justice Royal Precious Treasure Sterling Cash Carter").split()
LAST = ("Price Banks Fields Rich Young Long Stone Brown Baker Cook King Hill Woods Rivers Lake Field Bush Marsh Moss Reed Rice Bean Berry Cherry Pepper Salt Waters Snow Frost Winter Summers "
        "Day Knight Bishop Pope Abbott Dean Judge Marshall Page Porter Potter Taylor Turner Walker Weaver Wheeler Carpenter Mason Miller Farmer Gardener Shepherd Fisher Hunter Archer Bowman "
        "Sharp Short Small Little Large Strong Swift Wise Good Best Noble Love Joy Hope Power Child Cross Church Temple Castle House Hall Park Street Bridge Ford Wells Pool Case Law Bond "
        "Cash Money Penny Sellers Buyers Bills Parts Sales Grant Ward Order Service Battle Wall Board Ball Bell Horn Post Key Lock Chase Low Savage Race Rush Speed Carey Early Light Black White "
        "Green Gray Gold Silver Steel Glass Wood Cotton Silk Fox Wolf Bird Crane Drake Swan Finch Hawk Bull Lamb Hogg Fish Pike Bass Salmon").split()

# {F} first name, {L} last name, {N} both, {U} both in capitals
LAYOUTS = {
    "sentence": "The office told us that {N} paid the bill on time.", "first in a sentence": "We asked {F} to bring the keys back.", "last in a sentence": "According to {L}, the repair took three days.",
    "start": "{N} moved to the second floor last week.", "first at the start": "{F} called again about the heating.", "last at the start": "{L} signed the form yesterday.",
    "owner": "It was {F}'s idea to change the lock.", "last owner": "We found {L}'s jacket in the hall.", "two people": "{F} and her brother will pick up the parcel.", "by": "The photos were taken by {N}.",
    "title": "Please forward this to Mr. {L} before noon.", "doctor": "The patient was seen by Dr. {L} on the ward.", "form": "Name: {N}\nDepartment: Billing\nFloor: 2", "first in a form": "First name: {F}\nDepartment: Billing",
    "last in a form": "Last name: {L}\nDepartment: Billing", "contact": "Contact: {N}\nHours: weekdays", "customer": "Customer: {F}\nOrder status: open", "bold field": "**Manager:** {N}\n**Team:** Support",
    "bold alone": "**{N}**\n\nResponsible for the archive and the front desk.", "bold last": "**{L}**\n\nResponsible for the archive.", "heading": "## {N}\n\nResponsible for the archive.",
    "table": "| Name | Team |\n|---|---|\n| {N} | Support |\n| Team total | 1 |", "first in a table": "| Member | Days off |\n|---|---|\n| {F} | 12 |\n| Total | 12 |",
    "last in a table": "| Driver | Trips |\n|---|---|\n| {L} | 4 |\n| Total | 4 |", "second cell": "| Shift | Who |\n|---|---|\n| Morning | {F} |\n| Evening | nobody |", "two cells": "| First | Last | Seat |\n|---|---|---|\n| {F} | {L} | 4 |",
    "form in a table": "| Field | Value |\n|---|---|\n| Assigned to | {N} |\n| Status | open |", "list": "Coming to the meeting:\n- {N}\n- one more guest", "first in a list": "Who brings what:\n- {F}: bread\n- nobody yet: plates",
    "last in a list": "On duty:\n1. {L}\n2. open", "with a note": "- {N} (front desk)\n- spare key (back office)", "chat": "{F}: are we still on for lunch?\nme: yes, at the usual place", "chat with time": "[10:42] {F}: the file is ready",
    "greeting": "Hi {F},\n\nthe file is ready.", "dear": "Dear {L},\n\nthe file is ready.", "sign-off": "Thank you for your help.\n\nBest regards,\n{N}", "first sign-off": "See you on the day.\n\nThanks,\n{F}",
    "sign-off with a dash": "See you on the day. - {F}", "last sign-off": "Kind regards,\n{L}\nFront desk", "capitals": "SIGNED BY {U} ON BEHALF OF THE OFFICE", "capitals alone": "{U}\nFRONT DESK", "line of its own": "{N}\nFront desk",
    "comma": "The list has {L}, {F} on page two.", "minutes": "Present: {N}, two guests. Absent: none.", "question": "Has {F} seen the new price list?", "thanks": "Thanks to {N} for the new shelves.",
    "verb": "{F} will mark the boxes, and the rest can wait.", "json": '{{"author": "{N}", "status": "draft"}}', "spreadsheet": "Name\tTeam\tDays\n{N}\tSupport\t12\nTotal\t\t12",
}
AROUND = ("This note is about the work on the second floor. The old shelves were taken down on both days, and the new ones are in the storage room until the paint is dry.",
          "**Maintenance Report**\n\n**Parts used:** two hinges, one lock\n**Price per unit:** see the order\n\nThe lift was out of service, so all boxes had to be carried up the stairs by hand.",
          "| Item | Quantity | Price |\n|---|---|---|\n| Paint | 2 | 14.50 |\n| Brush set | 1 | 9.00 |\n\nPlease check the list before you send the order to the shop.",
          "The meeting is moved to the small room because the large one is being cleaned. Bring the printed plan with you, and close the windows when you leave the building.")
AFTER = ("The rest of the plan stays as it is. If anything changes, we will put a note on the board next to the door, as we did the last time.",
         "## Next steps\n\n- Order the missing parts\n- Check the invoice\n- Return the ladder to the shop before the end of the week")


def cases():
    dice = random.Random(7)
    for layout, text in LAYOUTS.items():
        for _ in range(24):
            first, last = dice.choice(FIRST), dice.choice(LAST)
            body = text.format(F=first, L=last, N=f"{first} {last}", U=f"{first} {last}".upper())
            at = [(m.start(), m.end()) for used, name in (("{F}" in text or "{N}" in text or "{U}" in text, first), ("{F}" not in text or "{L}" in text, last)) if used
                  for m in [re.search(rf"(?<!\w){name}(?!\w)", body, re.IGNORECASE)] if m]
            before = dice.choice(AROUND) + "\n\n"
            yield {"kind": layout, "text": before + body + "\n\n" + dice.choice(AFTER), "spans": [(a + len(before), b + len(before), "name") for a, b in at],
                   "part": "read" if zlib.crc32(f"{layout}{first}{last}".encode()) % 2 else "check"}


def with_such_names(docs):
    """Each first and last name in the documents becomes one that is a word. Usernames and emails stay."""
    for d in docs:
        dice, text, at, spans, new = random.Random(zlib.crc32(d["text"].encode())), d["text"], 0, [], {}
        out = ""
        for a, b, label, *_ in sorted(d["spans"]):
            if label not in ("first_name", "last_name") or a < at or not text[a:b].isalpha():
                continue
            name = new.setdefault((label, text[a:b].lower()), dice.choice(FIRST if label == "first_name" else LAST))
            name = name.upper() if text[a:b].isupper() and b - a > 1 else name.lower() if text[a:b].islower() else name
            out += text[at:a]
            spans.append((len(out), len(out) + len(name), "name"))
            out, at = out + name, b
        if spans:
            yield {"kind": "document", "text": out + text[at:], "spans": spans, "part": d.get("part", "read")}


def _start():
    global _detector
    from hush_engine.detectors import PIIDetector
    _detector = PIIDetector()
    _detector.analyze_text("Ann Lee called.")


def _hidden(text, switch, limit):
    from hush_engine.detection_config import get_config
    from hush_engine.detectors import word_model
    get_config().config["enabled_integrations"]["word_model_cuts"] = switch
    word_model.CERTAIN = limit
    return {i for e in _detector.analyze_text(text) for i in range(e.start, e.end)}


def _check(d):
    runs = [_hidden(d["text"], False, 8.0), _hidden(d["text"], True, 8.0), _hidden(d["text"], True, 4.0)]
    return [[all(i in run for i in range(a, b)) for a, b, _ in d["spans"]] for run in runs]


def main():
    ap = argparse.ArgumentParser(prog="python -m evaluation.names_that_are_words")
    ap.add_argument("--docs", type=Path)
    ap.add_argument("--part", choices=("read", "check"))
    ap.add_argument("--show", type=int, default=0)
    ap.add_argument("--workers", type=int, default=2)
    args = ap.parse_args()
    docs = list(with_such_names(map(json.loads, args.docs.read_text(encoding="utf-8").splitlines())) if args.docs else cases())
    docs = [d for d in docs if not args.part or d["part"] == args.part]
    with mp.get_context("spawn").Pool(args.workers, _start) as pool:
        done = pool.map(_check, docs, 20)
    names = [(d, s, no[k], eight[k], four[k]) for d, (no, eight, four) in zip(docs, done) for k, s in enumerate(d["spans"])]
    lost8, lost4 = ([x for x in names if x[2] and not x[i]] for i in (3, 4))
    print(f"{len(docs)} texts, {len(names)} names. Hidden without cuts {sum(x[2] for x in names)}, uncovered at a limit of 8: {len(lost8)}, at 4: {len(lost4)}")
    for d, (a, b, _), *_ in [x for x in lost4 if x[0]["part"] == "read"][:args.show]:
        print(f"  {d['kind']:20s} {d['text'][max(0, a - 40):a] + '[[' + d['text'][a:b] + ']]' + d['text'][b:b + 30]!r}")


if __name__ == "__main__":
    main()
