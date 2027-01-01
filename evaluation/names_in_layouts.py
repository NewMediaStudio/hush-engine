"""Invented names from many countries in many layouts: in how many does part of a name still show?

    python -m evaluation.names_in_layouts [--show 2]

One mention left readable spoils the whole case. The names and layouts are made up for this
file, so they may be read and worked from.
"""

import argparse
import re
from collections import Counter, defaultdict

NAMES = {
    "English": [("Maude", "Tilling"), ("Desmond", "Achterly"), ("Rosalind Fay", "Pemberwick")],
    "Spanish": [("Rocío", "Arizmendi Vela"), ("José Luis", "Tordesillas Peña"), ("Maricarmen", "de la Vega Ortuño")],
    "Portuguese": [("João Pedro", "Vasconcelos Brandão"), ("Thaís", "dos Santos Queirós")],
    "French": [("Élodie", "Charbonnel"), ("Jean-Baptiste", "de Montvallon")],
    "German": [("Jürgen", "Hölzenbein"), ("Annegret", "von der Wieden")],
    "Dutch": [("Sanne", "van den Heuvelink"), ("Joris", "de Graauw")],
    "Italian": [("Gianluca", "Di Benedettis"), ("Fiorenza", "Colantuoni")],
    "Polish": [("Zbigniew", "Wójtowicki"), ("Agnieszka", "Kowalczewska-Lis")],
    "Turkish": [("Özgür", "Karadağlı"), ("Ayşegül", "Yıldırımer")],
    "Arabic": [("Abdulrahman", "Al-Mutlaqi"), ("Noura bint Khalid", "Al Harthi"), ("Youssef", "El Khattabi")],
    "Indian": [("Venkata Subramanian", "Iyer"), ("Harpreet", "Kaur Dhaliwal"), ("Aniruddha", "Mukhopadhyay")],
    "Chinese": [("Xiaoming", "Ouyang"), ("Wei-Ling", "Zhao")],
    "Korean": [("Min-jun", "Gwak"), ("Seo-yeon", "Namgung")],
    "Japanese": [("Takumi", "Hoshikawa"), ("Ayaka", "Shiratori")],
    "Vietnamese": [("Thị Hồng", "Nguyễn"), ("Quang Huy", "Đặng")],
    "African": [("Chukwuemeka", "Okonkwo-Eze"), ("Nomthandazo", "Mkhabela"), ("Kwabena", "Asante-Boateng"), ("Tesfaye", "Woldemariam")],
    "Russian and Ukrainian": [("Yevgeniya", "Chernyshova"), ("Oleksandr", "Hrytsenko")],
    "Greek, Finnish, Hungarian": [("Evangelos", "Papathanasiou"), ("Päivi", "Hämäläinen-Koski"), ("Zsófia", "Szentgyörgyi")],
    "Irish": [("Siobhán", "Ní Dhomhnaill"), ("Cormac", "O’Shaughnessy")],
    "Indonesian, Hebrew": [("Dewi Lestari", "Kusumawardhani"), ("Budi", "Hartonoputra"), ("Yonatan", "Ben-Ami")],
}
# {F} {L} first and last name, {FU} {LU} in capitals, {fl} {ll} in small letters, {f} the initial. "Zuzi" and "Petra" are names too
LAYOUTS = {
    "sentence": "The report says that {F} {L} paid on time.",
    "object": "We sent the file to {F} {L} yesterday.",
    "start": "{F} {L} is a nurse in Leeds.",
    "question": "Is {F} {L} coming?",
    "owner": "{F} {L}'s claim was paid.",
    "capitals": "ACCOUNT HOLDER NOTICE\n{FU} {LU}\nPAYMENT IS DUE ON RECEIPT",
    "capitals label": "NAME: {FU} {LU}   STATUS: OPEN",
    "last in capitals": "{F} {LU} attended.",
    "last, first in capitals": "{LU}, {F}",
    "small letters": "hi its {fl} {ll} here, can u check my order pls",
    "last, first": "Attendees\n{L}, {F}\nRoom 4",
    "split over lines": "The tenant who signed the lease on the second floor is {F}\n{L}, and the deposit has been returned in full today.",
    "list": "Present: Ann Lee, {F} {L}, and Bob Ray.",
    "bullets": "Team:\n- {F} {L}\n- Ann Lee",
    "numbered": "1. {F} {L} (chair)\n2. Ann Lee",
    "signature": "Kind regards,\n\n{F} {L}\nHead of Operations",
    "first name signature": "Thanks,\n{F}",
    "table": "| ID | Contact | City |\n|---|---|---|\n| 7 | {F} {L} | Leeds |",
    "csv": "id,owner,total\n7,{F} {L},44.10\n8,Ann Lee,12.00",
    "chat": "[10:02] {F} {L}: hello\n[10:03] Support: hi",
    "chat first name": "{F}: are you there?\nAnna: yes",
    "log": "2024-05-02 10:14:22 INFO session opened for {F} {L} from 10.0.0.4",
    "json": '{"customer":{"displayName":"{F} {L}"},"id":7}',
    "xml": "<approver>{F} {L}</approver>",
    "email head": "From: {F} {L} <info@example.org>\nTo: desk@example.org",
    "email last, first": 'From: "{L}, {F}" <x1@example.org>',
    "quoted mail": "On Monday, {F} {L} wrote:\n> fine",
    "copied in": "cc: {F} {L}; Ann Lee",
    "initial": "Signed by {f}. {L} on Monday.",
    "initial after": "Ref {L} {f}. 2021",
    "initial between": "{F} Q. {L} was there.",
    "nickname in quotes": '{F} "Zuzi" {L} is our guide.',
    "nickname in brackets": "{F} ({N}) {L} is our guide.",
    "goes by": "{F} {L} goes by Zuzi at work. Zuzi likes tea.",
    "call me": "My name is {F} {L} but call me Zuzi. Thanks, Zuzi",
    "title": "Please call Dr. {L} today.",
    "neutral title": "Contact us at Mx. {F} {L}, desk 4",
    "two people": "Dear {F} {L} & Ann Lee,",
    "couple": "{F} and Petra {L} bought the house.",
    "first name later": "{F} {L} called. {F}'s claim was paid.",
    "both later": "{F} {L} called on Monday.\n\nNotes: {L} wants a refund. Later {F} agreed.",
    "later in capitals": "{F} {L} called on Monday.\n\nNOTE: {LU} WANTS A REFUND.",
    "later in small letters": "{F} {L} called on Monday.\n\nnote: told {fl} to wait",
    "slash": "Owner: {F} {L}/Ann Lee",
    "dashes": "{F} {L} - Plumber - Leeds",
    "brackets": "The buyer ({F} {L}) agreed.",
    "age": "{F} {L}, 44, of Leeds, was fined.",
    "heading": "# {F} {L}\n\nProfile",
    "bold": "Assigned to **{F} {L}** today",
    "form, two lines": "Applicant\n{F} {L}\nDate\n1 May",
    "form, two fields": "First name: {F}\nLast name: {L}",
    "form, one line": "Surname {L} Forename {F} DOB 1/2/80",
    "scan": "Patient Name {F} {L} Ward 7",
    "letter head": "{F} {L}\n12 Fox Lane\nLeeds LS1 4AB",
}


def fill(layout, first, last):
    """The text and the places of every name in it."""
    words = {"F": first, "L": last, "FU": first.upper(), "LU": last.upper(), "fl": first.lower(), "ll": last.lower(), "f": first[0], "N": "Zuzi"}
    text, spans = "", []
    for piece in re.split(r"(\{\w+\})", layout):
        if piece[:1] == "{" and piece[1:-1] in words:
            piece = words[piece[1:-1]]
            spans.append((len(text), len(text) + len(piece)))
        text += piece
    return text, spans + [m.span() for m in re.finditer("Zuzi|Petra", text)]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--show", type=int, default=0, help="print this many cases of each layout that fails, with what is hidden as _")
    args = ap.parse_args()
    from hush_engine.detectors import PIIDetector
    detector, total, failed, by_name = PIIDetector(), 0, defaultdict(list), Counter()
    for kind, layout in LAYOUTS.items():
        for first, last in [name for names in NAMES.values() for name in names]:
            text, spans = fill(layout, first, last)
            hidden = {i for e in detector.analyze_text(text) for i in range(e.start, e.end)}
            total += 1
            if any(text[i].isalnum() and i not in hidden for a, b in spans for i in range(a, b)):
                failed[kind].append("".join("_" if i in hidden else c for i, c in enumerate(text)))
                by_name[last] += 1
    bad = sum(map(len, failed.values()))
    print(f"A name still shows in {bad} of {total} cases ({100 * bad / total:.1f}%)")
    print("Layouts:", ", ".join(f"{k} {len(v)}" for k, v in sorted(failed.items(), key=lambda x: -len(x[1]))))
    print("Names:", ", ".join(f"{k} {v}" for k, v in by_name.most_common(20)))
    for kind, cases in failed.items():
        for case in cases[:args.show]:
            print(f"{kind:12} {case!r}")


if __name__ == "__main__":
    main()
