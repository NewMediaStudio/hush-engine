"""How many documents still show a value, on a file of labelled outside documents.

    python -m evaluation.study FILE --save now.json
    python -m evaluation.study FILE --saved now.json --against before.json
    python -m evaluation.study FILE --saved now.json --misses 40 --kinds name,address

FILE has one JSON object per line: {"text", "spans": [[start, end, kind]], "part"}. Misses are
printed only for documents whose part is "read"; "check" gives totals, so that rules made from
the misses are measured on documents nobody looked at. The files stay out of this repository.
"""

import argparse
import json
import os
import random
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

NAMES_AND_ADDRESSES = "name,first_name,last_name,street_address,address,city,postcode,state"
_detector = None


def _start():
    global _detector
    sys.stdout = sys.stderr = open(os.devnull, "w")
    from hush_engine.detectors import PIIDetector
    _detector = PIIDetector()


def _find(text):
    return [(e.start, e.end, e.entity_type) for e in _detector.analyze_text(text)]


def measure(docs, found, kinds):
    """{part: {line: [total, hits]}}, and the misses in the "read" part."""
    score, misses = {"read": defaultdict(lambda: [0, 0]), "check": defaultdict(lambda: [0, 0])}, []
    for d, spans in zip(docs, found):
        text, part = d["text"], d.get("part", "check")
        hidden, labelled, shows = bytearray(len(text)), bytearray(len(text)), set()
        for a, b, *_ in spans:
            hidden[a:b] = b"\1" * (b - a)
        for a, b, kind in d["spans"]:
            labelled[a:b] = b"\1" * (b - a)
            ok = all(hidden[i] or not text[i].isalnum() for i in range(a, b))
            score[part][kind][0] += 1
            score[part][kind][1] += ok
            if not ok:
                shows.add(kind)
                if part == "read" and kind in kinds:
                    seen = "".join("_" if hidden[i] else text[i] for i in range(a, b))
                    misses.append(f"{kind}: {text[max(0, a - 45):a]!r} [{seen!r} of {text[a:b]!r}] {text[b:b + 25]!r}")
        for line, total, hits in (
                ("documents that still show a value", 1, bool(shows)),
                ("documents that still show one of --kinds", any(kind in kinds for _, _, kind in d["spans"]), bool(shows & kinds)),
                ("false alarms per 100 documents", 1, sum(not any(labelled[a:b]) for a, b, *_ in spans)),
                ("needless covering, % of the text", sum(c.isalnum() for c in text),
                 sum(hidden[i] and not labelled[i] and c.isalnum() for i, c in enumerate(text)))):
            score[part][line][0] += total
            score[part][line][1] += hits
    return score, misses


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("file", type=Path)
    ap.add_argument("--save", type=Path, help="write what was found, for --saved and --against")
    ap.add_argument("--saved", type=Path, help="use this instead of looking again")
    ap.add_argument("--against", type=Path, help="an earlier result to put beside this one")
    ap.add_argument("--kinds", default=NAMES_AND_ADDRESSES)
    ap.add_argument("--misses", type=int, default=0)
    ap.add_argument("--workers", type=int, default=2)
    args = ap.parse_args()
    docs = [json.loads(line) for line in args.file.read_text(encoding="utf-8").splitlines()]
    if args.saved:
        found = json.loads(args.saved.read_text())
    else:
        with ProcessPoolExecutor(args.workers, get_context("spawn"), _start) as pool:
            found = list(pool.map(_find, [d["text"] for d in docs], chunksize=20))
    if args.save:
        args.save.write_text(json.dumps(found))
    kinds = set(args.kinds.split(","))
    score, misses = measure(docs, found, kinds)
    if args.misses:
        random.Random(1).shuffle(misses)
        print(f"{len(misses)} misses\n" + "\n".join(misses[:args.misses]))
        return
    results = [score] + ([measure(docs, json.loads(args.against.read_text()), kinds)[0]] if args.against else [])
    lines = {**score["check"], **score["read"]}
    print(f"{'%':44}{'read':>6}{'check':>8}" + (f"{'before':>10}{'check':>8}" if args.against else ""))
    for line in sorted(lines, key=lambda x: (" " not in x, -lines[x][0])):
        print(f"{line:42}" + " |".join("".join(f"{100 * s[p][line][1] / max(1, s[p][line][0]):8.1f}" for p in ("read", "check")) for s in results))


if __name__ == "__main__":
    main()
