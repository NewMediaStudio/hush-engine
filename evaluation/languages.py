"""Scores per language on a study set: outside documents with a language and marked values.

    python -m evaluation.languages FILE --part read --save before.json
    python -m evaluation.languages FILE --part check --compare before-check.json
    python -m evaluation.languages FILE --part read --only NL,ES --misses Full_Name,Address_Personal
    python -m evaluation.languages FILE --part read --only DE --covered 30

FILE has one JSON document a line: id, language, text, spans, part, and "neutral": text that may be
covered or not, and dates, times and amounts do not count as needless. Misses and needless covering are only shown for documents that may be read.
"""

import argparse
import json
import random
from collections import Counter, defaultdict

from . import runner
from .documents import Document
from .scoring import score_document
from .study import _span


def _run(row):
    found = [(e.start, e.end, e.entity_type, e.pattern_name or "") for e in runner._detector.analyze_text(row["text"])]
    return row["id"], found


# Dates, times and amounts are hidden on purpose, so they are not needless
WANTED = ("DATE_TIME", "FINANCIAL")


def measure(row, found):
    text, spans = row["text"], [_span(s) for s in row["spans"]]
    score = score_document(Document(str(row["id"]), text, spans, "study", ["study"]), [f[:3] for f in found])
    hidden, free = set(), set(range(len(text)))
    for a, b, kind, _ in found:
        if kind not in WANTED:
            hidden.update(range(a, b))
    for a, b, _ in [*spans, *map(_span, row.get("neutral", []))]:
        free.difference_update(range(a, b))
    free = {i for i in free if text[i].isalnum()}
    return score, len(free), len(free & hidden)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("file")
    p.add_argument("--part", choices=["read", "check"], required=True)
    p.add_argument("--only", help="languages, with commas between them")
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--save")
    p.add_argument("--compare")
    p.add_argument("--types", action="store_true", help="a table of the value types")
    p.add_argument("--misses", help="value types, with commas between them")
    p.add_argument("--covered", type=int, default=0, help="show this many needless detections per language")
    p.add_argument("--count", type=int, default=15)
    args = p.parse_args()
    if (args.misses or args.covered) and args.part == "check":
        p.error("the check part is not for reading")
    with open(args.file, encoding="utf-8") as f:
        rows = [r for r in map(json.loads, f) if r["part"] == args.part and (not args.only or r["language"] in args.only.split(","))]
    found = dict(runner.in_workers(rows, _run, runner._start, args.workers, (False, (), None)))
    totals, kinds = defaultdict(lambda: [0] * 6), defaultdict(lambda: [0, 0])
    missed, covered = defaultdict(set), defaultdict(Counter)
    for row in rows:
        score, free, over = measure(row, found[row["id"]])
        lang, text = row["language"], row["text"]
        pairs = list(score.private.values())
        for i, x in enumerate((1, score.leaks, sum(t for t, _ in pairs), sum(h for _, h in pairs), free, over)):
            totals[lang][i] += x
        for kind, (total, ok) in score.private.items():
            kinds[kind][0] += total
            kinds[kind][1] += ok
        marked = {i for a, b, _ in [*map(_span, row["spans"]), *map(_span, row.get("neutral", []))] for i in range(a, b)}
        for a, b, kind, rule in found[row["id"]]:
            if kind not in WANTED and not marked & set(range(a, b)):
                covered[lang][kind, rule, text[a:b].replace("\n", "/")[:60], text[max(0, a - 20):a].replace("\n", "/")] += 1
        hidden = {i for a, b, *_ in found[row["id"]] for i in range(a, b)}
        for a, b, kind in map(_span, row["spans"]):
            if any(text[i].isalnum() and i not in hidden for i in range(a, b)):
                left = "".join("█" if i in hidden else text[i] for i in range(a, b))
                missed[kind].add(f"{lang}  {text[max(0, a - 50):a]}[[{left[:70]}]]{text[b:b + 20]}".replace("\n", "/"))
    now = {"languages": totals, "types": kinds}
    before = json.load(open(args.compare, encoding="utf-8")) if args.compare else now
    print("language  docs   still showing      values covered     needless covering")
    for lang, (docs, leaks, total, ok, free, over) in sorted(totals.items()):
        _, leaks0, total0, ok0, free0, over0 = before["languages"][lang]
        print(f"{lang:8s} {docs:5d}   {leaks0 / docs:5.1%} -> {leaks / docs:5.1%}   {ok0 / total0:5.1%} -> {ok / total:5.1%}   {over0 / free0:5.1%} -> {over / free:5.1%}")
    if args.types:
        for kind, (total, ok) in sorted(kinds.items(), key=lambda x: x[1][1] - x[1][0]):
            total0, ok0 = before["types"][kind]
            print(f"{kind:34s} missed {total0 - ok0:4d} -> {total - ok:4d} of {total}")
    rng = random.Random(1)
    for kind in args.misses.split(",") if args.misses else ():
        print(f"## {kind}: {len(missed[kind])}")
        for line in sorted(rng.sample(sorted(missed[kind]), min(args.count, len(missed[kind])))):
            print("  ", line)
    for lang, c in covered.items() if args.covered else ():
        print(f"## {lang}: {sum(c.values())}", Counter((k, r) for k, r, *_ in c.elements()).most_common(12))
        for k, r, value, ahead in rng.sample(sorted(c), min(args.covered, len(c))):
            print(f"   {k}/{r}  {ahead}[[{value}]]")
    if args.save:
        with open(args.save, "w", encoding="utf-8") as f:
            json.dump(now, f)


if __name__ == "__main__":
    main()
