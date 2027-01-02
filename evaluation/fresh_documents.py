"""Short invented documents in fourteen languages: notes, chats, forms, records and logs about people.

    python -m evaluation.fresh_documents                 # both parts, by language
    python -m evaluation.fresh_documents --misses        # what part "read" still shows
    python -m evaluation.fresh_documents --save/--compare FILE

The documents were written before anybody looked at what the engine does with them. Their private values stand
between white square brackets, and everything else may stay readable. Rules are written with part "read" in view;
of part "check" only numbers are looked at.
"""

import argparse
import json
import os
import re
import sys
from collections import defaultdict

from . import runner

FOLDER = os.path.join(os.path.dirname(__file__), "fresh")


def documents(part):
    with open(os.path.join(FOLDER, part + ".txt"), encoding="utf-8") as f:
        for block in f.read().split("\n--\n"):
            lang, *lines = block.strip().split("\n")
            for line in lines:
                text, spans = "", []
                for piece in re.split(r"(⟦[^⟧]*⟧)", line.replace("\\n", "\n")):
                    if piece.startswith("⟦"):
                        piece = piece[1:-1]
                        spans.append((len(text), len(text) + len(piece)))
                    text += piece
                yield lang, text, spans


def measure(part, show=False):
    """Language -> documents, documents still showing something, values, values hidden, other letters, those covered."""
    score = defaultdict(lambda: [0] * 6)
    for lang, text, spans in documents(part):
        found = runner._detector.analyze_text(text)
        hidden = {i for e in found for i in range(e.start, e.end)}
        left = [(a, b) for a, b in spans if any(text[i].isalnum() and i not in hidden for i in range(a, b))]
        marked = {i for a, b in spans for i in range(a, b)}
        free = {i for i, c in enumerate(text) if c.isalnum() and i not in marked}
        over = free & {i for e in found if e.entity_type not in ("DATE_TIME", "FINANCIAL") for i in range(e.start, e.end)}
        for i, x in enumerate((1, bool(left), len(spans), len(spans) - len(left), len(free), len(over))):
            score[lang][i] += int(x)
        if show and (left or over):
            line = "".join("█" if i in hidden and i in marked else "▒" if i in over else c for i, c in enumerate(text))
            print(f"{lang}  {[text[a:b] for a, b in left]}  {line}".replace("\n", "/"))
    return dict(score)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--misses", action="store_true")
    p.add_argument("--save")
    p.add_argument("--compare")
    args = p.parse_args()
    out = sys.stdout
    runner._start(False, ())  # quiet while it loads
    sys.stdout = out
    now = {part: measure(part, args.misses and part == "read") for part in ("read", "check")}
    before = json.load(open(args.compare, encoding="utf-8")) if args.compare else now
    for part, langs in now.items():
        print(f"{part}: documents still showing something, values hidden, other text covered")
        rows = {**langs, "all": [sum(x) for x in zip(*langs.values())]}
        old = {**before[part], "all": [sum(x) for x in zip(*before[part].values())]}
        for lang, (docs, leaks, total, ok, free, over) in rows.items():
            _, leaks0, total0, ok0, free0, over0 = old[lang]
            print(f"{lang:6s} {docs:3d}   {leaks0:3d} -> {leaks:3d}   {ok0 / total0:4.0%} -> {ok / total:4.0%}   {over0 / free0:5.1%} -> {over / free:5.1%}")
    if args.save:
        with open(args.save, "w", encoding="utf-8") as f:
            json.dump(now, f)


if __name__ == "__main__":
    main()
