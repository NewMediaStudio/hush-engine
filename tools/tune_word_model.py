#!/usr/bin/env python3
"""Show what each kind of value gains and costs at each threshold of the word model.

    python tools/tune_word_model.py DOCS.jsonl FOUND.json [--weights FILE]

FOUND.json comes from `python -m evaluation.word_model DOCS.jsonl --without-model --save FOUND.json`.
Use the held-out part that tools/train_word_model.py writes. Prints totals, no values.
"""

import argparse
import collections
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from evaluation.word_model import OTHER  # noqa: E402
from hush_engine.detectors import word_model as w  # noqa: E402

STEPS = (-2, -1.5, -1, -0.5, 0, 0.5, 1, 2)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("docs", type=Path)
    ap.add_argument("found", type=Path)
    ap.add_argument("--weights", type=Path, default=w.FOLDER / "weights.npz")
    args = ap.parse_args()
    model = w.WordModel(args.weights)
    gain, cost = collections.Counter(), collections.Counter()
    for line, (found, _) in zip(args.docs.read_text(encoding="utf-8").splitlines(), json.loads(args.found.read_text())):
        d = json.loads(line)
        text, private = d["text"], bytearray(len(d["text"]))
        hidden = bytearray(len(text))
        for a, b, _ in found:
            hidden[a:b] = b"\1" * (b - a)
        for a, b, label in d["spans"]:
            private[a:b] = bytes([1 + (label not in OTHER)]) * (b - a)
        for a, b, kind, sure in model.find(text, dict.fromkeys(w.TYPES, STEPS[0]), -STEPS[0]):
            new = [i for i in range(a, b) if text[i].isalnum() and not hidden[i]]
            if new:
                right = any(private[i] for i in new)
                for step in STEPS:
                    if sure >= step:
                        (gain if right else cost)[kind, step] += 1
    print("right/wrong additions at each threshold\n" + " " * 10 + "".join(f"{s:>10}" for s in STEPS))
    for kind in w.TYPES:
        print(f"{kind:10s}" + "".join(f"{gain[kind, s]:>6}/{cost[kind, s]:<3}" for s in STEPS))


if __name__ == "__main__":
    main()
