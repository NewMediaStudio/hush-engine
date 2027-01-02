#!/usr/bin/env python3
"""Count what is still readable in the documents of tools/write_documents.py (the output of `fill`).

    python -m evaluation.written_documents DOCS.jsonl [--save RUN.json] [--compare RUN.json] [--workers 4]

What the language model made up by itself ("unsure") counts neither way, and firms, dates and the like are not asked for.
"""

import argparse
import json
import multiprocessing as mp
import os
from collections import Counter

NOT_ASKED = {"firm", "unsure"}


def _start():
    os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
    global _detector
    from hush_engine.detectors import PIIDetector
    _detector = PIIDetector()


def _look(line):
    d = json.loads(line)
    text, hidden = d["text"], bytearray(len(d["text"]))
    for e in _detector.analyze_text(text):
        hidden[e.start:e.end] = b"\1" * (e.end - e.start)
    missed, asked, plain = [], [], [True] * len(text)
    for (a, b, _), part in zip(d["spans"], d["parts"]):
        plain[a:b] = [False] * (b - a)
        if part not in NOT_ASKED:
            asked.append(part)
            if not all(hidden[i] for i in range(a, b) if text[i].isalnum()):
                missed.append([part, a, b])
    ordinary = [i for i, c in enumerate(text) if plain[i] and c.isalnum()]
    return missed, asked, sum(hidden[i] for i in ordinary), len(ordinary)


def measure(path, workers=4):
    with open(path, encoding="utf-8") as f, mp.get_context("spawn").Pool(workers, _start) as pool:
        return pool.map(_look, f, 10)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("docs")
    ap.add_argument("--save")
    ap.add_argument("--compare")
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    runs = [measure(args.docs, args.workers)]
    if args.save:
        with open(args.save, "w", encoding="utf-8") as f:
            json.dump(runs[0], f)
    if args.compare:
        with open(args.compare, encoding="utf-8") as f:
            runs.insert(0, json.load(f))
    for name, run in zip(("before", "after") if args.compare else ("now",), runs):
        n = len(run)
        print(f"{name}: {sum(bool(m) for m, *_ in run)} of {n} documents still show something, ordinary text covered {100 * sum(x[2] for x in run) / sum(x[3] for x in run):.2f}%")
        asked, missed = Counter(p for x in run for p in x[1]), Counter(p for x in run for p, *_ in x[0])
        print("   " + ", ".join(f"{p} {missed[p]}/{asked[p]}" for p in sorted(asked, key=lambda p: -missed[p])))
    if args.compare:
        a, b = runs
        print(f"fixed {sum(bool(x[0]) and not y[0] for x, y in zip(a, b))}, newly showing {sum(bool(y[0]) and not x[0] for x, y in zip(a, b))}")


if __name__ == "__main__":
    main()
