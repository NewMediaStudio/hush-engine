"""Scores on a study set: outside documents with marked values, kept out of this repository.

    python -m evaluation.study FILE --part read --save before.json
    python -m evaluation.study FILE --part check --compare before.json
    python -m evaluation.study FILE --part read --misses customer_id,user_name

FILE has one JSON document a line: id, text, spans ([start, end, label]) and, if the set is
divided, part ("read" or "check"). Misses are only shown for documents that may be read.
"docs" counts the documents that still show a value of that type, "alone" those with no other type.
"""

import argparse
import json
import random

from .documents import Document
from .runner import evaluate
from .scoring import by_type, summarize


def _span(s):
    return (s["start"], s["end"], s["label"]) if isinstance(s, dict) else tuple(s)


def load(path, part=None, first=0, last=None):
    with open(path, encoding="utf-8") as lines:
        rows = [json.loads(line) for line in lines]
    return [Document(r["id"], r["text"], [_span(s) for s in r["spans"]], "study", ["study"])
            for r in rows[first:last] if part is None or r.get("part", part) == part]


def table(scores):
    """type: values, hidden, documents that show one, documents that show nothing else"""
    shown = [{kind for kind, _ in s.missed} for s in scores]
    return {kind: [total, hidden, sum(kind in x for x in shown), sum(x == {kind} for x in shown)]
            for kind, (total, hidden) in by_type(scores).items()}


def misses(docs, scores, kinds, count):
    texts = {d.id: d for d in docs}
    for kind in kinds:
        found = set()
        for s in scores:
            for k, left in s.missed:
                text = texts[s.id].text
                for a, b, label in texts[s.id].spans if k == kind else ():
                    if label == k and b - a == len(left) and all(x in (y, "█") for x, y in zip(left, text[a:b])):
                        found.add((text[max(0, a - 60):a] + "[[" + left[:50] + "]]" + text[b:b + 20]).replace("\n", "/"))
                        break
        print(f"## {kind}: {len(found)}")
        for line in random.Random(1).sample(sorted(found), min(count, len(found))):
            print("   ", line)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("file")
    p.add_argument("--part", choices=["read", "check"])
    p.add_argument("--first", type=int, default=0)
    p.add_argument("--last", type=int)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--save")
    p.add_argument("--compare")
    p.add_argument("--misses", help="types, with commas between them")
    p.add_argument("--count", type=int, default=12)
    args = p.parse_args()
    if args.misses and args.part == "check":
        p.error("misses of the check part are not for reading")
    docs = load(args.file, args.part, args.first, args.last)
    scores, speed = evaluate(docs, args.workers)
    now = {"summary": summarize(scores), "types": table(scores)}
    before = json.load(open(args.compare, encoding="utf-8")) if args.compare else now
    for name, value in now["summary"].items():
        print(f"{name:28s} {before['summary'][name]:8.4f} -> {value:8.4f}")
    print("median {median_ms:.0f} ms, p95 {p95_ms:.0f} ms".format(**speed))
    for kind, new in sorted(now["types"].items(), key=lambda x: -x[1][2]):
        old = before["types"].get(kind, new)
        if not args.compare or old != new:
            print(f"{kind:32s} {old[1] / old[0]:6.1%} -> {new[1] / new[0]:6.1%} of {new[0]:4d}   docs {old[2]:3d} -> {new[2]:3d}   alone {old[3]:3d} -> {new[3]:3d}")
    if args.save:
        with open(args.save, "w", encoding="utf-8") as f:
            json.dump(now, f)
    if args.misses:
        misses(docs, scores, args.misses.split(","), args.count)


if __name__ == "__main__":
    main()
