#!/usr/bin/env python3
"""Write what tools/train_page_reader.py learns from.

    python tools/prepare_page_reader.py DOCS.jsonl OUT [--plain] [--workers 7]

The documents are those of tools/train_word_model.py; the part it holds out is left out, unless --plain is given.
Without --plain each comes as it is and once more with other values, with invented texts in between, and some
with ordinary words as names. The rules run on all of them. Nothing is downloaded or sent.
"""

import argparse
import json
import multiprocessing as mp
import os
import sys
from pathlib import Path

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parent.parent), str(Path(__file__).resolve().parent)]
import train_word_model as words  # noqa: E402
import word_model_texts  # noqa: E402

from hush_engine.detectors import page_reader, word_model  # noqa: E402

PLACES = {"country": "state"}       # the engine hides countries too


def _start():
    os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
    global _detector, _asked
    from hush_engine.detectors import PIIDetector
    _asked = []

    def listen(self, text, entities, spoken_for, *rest):       # what comes after the rules is not needed
        _asked.append((text, self._for_the_second_reader(entities, spoken_for)))
        return entities
    PIIDetector._second_look = listen
    _detector = PIIDetector()


def _examples(line):
    from hush_engine.preprocessing.text_normalizer import normalize_with_offsets
    d = json.loads(line)
    _asked.clear()
    _detector.analyze_text(d["text"])
    if len(_asked) != 1:
        return None
    text, found = _asked[0]
    places = [m.span() for m in word_model.WORD.finditer(text)]
    if len(places) < 2:
        return None
    offsets, kind = normalize_with_offsets(d["text"])[1], np.zeros(len(text) + 1, np.int8)
    for a, b, label in d["spans"]:
        a, b = offsets.to_normalized(a, b) if offsets else (a, b)
        kind[a:b] = words.KIND.get(PLACES.get(label, label), -1)
    return page_reader.describe_page(text, places), page_reader.hidden_by_rules(places, found).astype(np.uint8), kind[[a for a, _ in places]]


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("docs", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--plain", action="store_true")
    ap.add_argument("--workers", type=int, default=7)
    args = ap.parse_args()
    lines = args.docs.read_text(encoding="utf-8").splitlines()
    if not args.plain:
        lines = [x for x in lines if not words.held_out(x)]
        other = [json.dumps({"text": t, "spans": s}) for t, s in words.texts(lines, 11, 1.0, 0.3, 0.4)]
        lines = lines + other + list(word_model_texts.with_word_names(lines, 12, 9000))
    print(len(lines), "texts", flush=True)
    args.out.mkdir(parents=True, exist_ok=True)
    lengths = []
    with mp.get_context("spawn").Pool(args.workers, _start) as pool, open(args.out / "words", "wb") as f, open(args.out / "flags", "wb") as g, open(args.out / "kinds", "wb") as h:
        for i, x in enumerate(pool.imap(_examples, lines, 50)):
            if x is None:
                if args.plain:
                    lengths.append(0)
                continue
            for part, to in zip(x, (f, g, h)):
                part.tofile(to)
            lengths.append(len(x[2]))
            if i % 20000 == 0:
                print(i, flush=True)
    np.save(args.out / "lengths.npy", np.array(lengths))
    print(len(lengths), "texts,", sum(lengths), "words")


if __name__ == "__main__":
    main()
