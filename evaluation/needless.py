"""Which rules hide text that protects nobody?

    python -m evaluation.needless DOCS.jsonl [--part read] [--show RULE] [--top 25]

DOCS.jsonl has one document per line: {"text": ..., "spans": [[start, end, label], ...]}.
For each rule: finds that touch no marked value, the letters they cover that nothing else covers,
and how many marked values only this rule hides. A rule high in the first and low in the last can go.
Use it on documents that may be read.
"""

import argparse
import collections
import json
import multiprocessing as mp
import random
from pathlib import Path

from .word_model import _start


def _rules(text):
    from . import word_model
    return [(e.start, e.end, e.entity_type, f"{e.entity_type} {e.pattern_name or (e.recognition_metadata or {}).get('recognizer_name') or '?'}")
            for e in word_model._detector.analyze_text(text)]


def main():
    ap = argparse.ArgumentParser(prog="python -m evaluation.needless")
    ap.add_argument("docs", type=Path)
    ap.add_argument("--part")
    ap.add_argument("--show", help="print finds of the rules whose name contains this")
    ap.add_argument("--top", type=int, default=25)
    ap.add_argument("--workers", type=int, default=2)
    args = ap.parse_args()
    docs = [d for d in map(json.loads, args.docs.read_text(encoding="utf-8").splitlines()) if not args.part or d.get("part") == args.part]
    with mp.get_context("spawn").Pool(args.workers, _start, (True,)) as pool:
        found = pool.map(_rules, [d["text"] for d in docs], 20)
    alarms, letters, right, only, shown = (collections.Counter() for _ in range(4)), None, None, None, []
    alarms, letters, right, only = alarms
    for d, spans in zip(docs, found):
        text, private = d["text"], bytearray(len(d["text"]))
        for a, b, *_ in d["spans"]:
            private[a:b] = b"\1" * (b - a)
        cover = collections.Counter(i for a, b, *_ in spans for i in range(a, b))
        for a, b, _, rule in spans:
            if any(private[a:b]):
                right[rule] += 1
                only[rule] += any(private[i] and cover[i] == 1 and text[i].isalnum() for i in range(a, b))
            else:
                alarms[rule] += 1
                shown.append((rule, text[max(0, a - 40):a] + "[[" + text[a:b] + "]]" + text[b:b + 25]))
            letters[rule] += sum(text[i].isalnum() and not private[i] and cover[i] == 1 for i in range(a, b))
    print(f"{len(docs)} documents, {sum(alarms.values()) / len(docs):.3f} false alarms each\n{'rule':48s} alarms letters right only")
    for rule, n in alarms.most_common(args.top):
        print(f"{rule[:48]:48s} {n:6d} {letters[rule]:7d} {right[rule]:5d} {only[rule]:4d}")
    if args.show:
        random.Random(0).shuffle(shown)
        for rule, line in [x for x in shown if args.show in x[0]][:40]:
            print(f"  {rule[:30]:30s} {line!r}")


if __name__ == "__main__":
    main()
