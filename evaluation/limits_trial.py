"""Two trials on what the small nets are unsure of. What counts as a gain is in TRIALS.md.

    python -m evaluation.limits_trial run DOCS.jsonl OUT.json [--workers 2]
    python -m evaluation.limits_trial doubt DOCS.jsonl OUT.json [--skip LABELS] [--way sum]
    python -m evaluation.limits_trial promise CHOOSE.jsonl CHOOSE.json COUNT.jsonl COUNT.json [--skip LABELS]

`run` lets the engine read each document once and repeats only its last step, with all limits of the nets moved by each of MOVES.
DOCS has one document a line: text, spans and src. --skip holds for documents whose src is "nemotron".
"""

import argparse
import copy
import json
import math
import multiprocessing as mp
import os
import random

from .label_check import _triple, missed

MOVES = (-3.0, -2.0, -1.0, 0.0, 1.0, 2.0, 3.0, 4.0, 6.0, 8.0)        # above zero: more is hidden


def _start():
    os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
    global _detector, _asked, _look
    from hush_engine.detectors import PIIDetector
    _asked, _look = [], PIIDetector._second_look

    def listen(self, text, entities, *rest):
        _asked.append((text, copy.deepcopy(entities), rest))
        return _look(self, text, entities, *rest)
    PIIDetector._second_look = listen
    _detector = PIIDetector()


def _moved(by, call):
    from hush_engine.detectors import second_reader as r
    from hush_engine.detectors import word_model as w
    names = [(w, "SURE"), (w, "SURE_IN_SHORT"), (w, "LEAN"), (w, "LEAN_IN_SHORT"), (r, "SURE"), (r, "SURE_OF_THE_REST"), (r, "SURE_IN_SHORT")]
    before = [getattr(m, n) for m, n in names]
    try:
        for (m, n), x in zip(names, before):
            # LEAN is how far below "nothing" a word may be to be looked at at all: it grows with the move, and stays when less is hidden
            setattr(m, n, {k: v - by for k, v in x.items()} if isinstance(x, dict) else x + max(by, 0) if "LEAN" in n else x - by)
        return call()
    finally:
        for (m, n), x in zip(names, before):
            setattr(m, n, x)


def _one(text, moves=MOVES):
    """The finds at each move, and for each word that stays readable today how much likelier the nets think it private than not."""
    from hush_engine.detectors.second_reader import SURE, read_again
    from hush_engine.detectors.word_model import KINDS, _model
    from hush_engine.preprocessing.text_normalizer import normalize_with_offsets
    _asked.clear()
    today = [(e.start, e.end) for e in _detector.analyze_text(text)]
    if len(_asked) != 1:
        return [today] * len(moves), None
    asked, entities, rest = _asked[0]
    offsets = normalize_with_offsets(text)[1]
    finds, plain = [], []
    for by in moves:
        found = _moved(by, lambda: _look(_detector, asked, copy.deepcopy(entities), *copy.deepcopy(rest)))
        spans = [(e.start, e.end) for e in found]
        if not by:
            plain = spans
        finds.append(sorted({tuple(offsets.to_original(a, b)) if offsets else (a, b) for a, b in spans}))
    again = read_again(asked, _detector._for_the_second_reader(entities, rest[0]))
    if not again:
        return finds, None
    places, score, _ = again
    hidden = bytearray(len(asked))
    for a, b in plain:
        hidden[a:b] = b"\1" * (b - a)
    hides = [1 + KINDS.index(k) for k in SURE]
    private, asked_for = ((score[:, kinds].max(1) - score[:, 0]) / _model().scale for kinds in (range(1, len(KINDS) + 1), hides))
    return finds, [(round(float(s), 2), round(float(t), 2)) for (a, b), s, t in zip(places, private, asked_for) if asked[a].isalnum() and not all(hidden[a:b])]


def _today(text):
    return _one(text, (0.0,))


WAYS = {"highest": lambda d: max(d, default=-99), "sum": lambda d: sum(1 / (1 + math.exp(-x)) for x in d),
        "three": lambda d: sum(sorted(d)[-3:]) / 3 if len(d) > 2 else -99, "length": len}


def _load(docs, out, skip):
    with open(docs, encoding="utf-8") as f, open(out, encoding="utf-8") as g:
        docs, rows = [json.loads(x) for x in f], json.load(g)
    return docs, rows, lambda d: skip if d.get("src") == "nemotron" else ()


def _misses(d, found, skip):
    """(still showing, still showing beyond doubt)"""
    m = missed(d["text"], d["spans"], found, skip)
    return bool(m), any(not why for *_, why in m)


def doubt(args, skip):
    docs, rows, left_out = _load(args.files[0], args.files[1], skip)
    today = MOVES.index(0) if len(rows[0][0]) > 1 else 0
    rows = [(finds, d and [x[args.hides] for x in d]) for finds, d in rows]
    bad = [_misses(d, r[0][today], left_out(d)) for d, r in zip(docs, rows)]
    print(f"{len(docs)} documents, still showing {sum(a for a, _ in bad)}, beyond doubt {sum(b for _, b in bad)}, without a reading {sum(r[1] is None for r in rows)}")
    for name in [args.way, "length"] if args.way else WAYS:
        score = [WAYS[name](r[1]) if r[1] is not None else -99 for r in rows]
        order = sorted(range(len(docs)), key=lambda i: -score[i])
        for share in (0.01, 0.02, 0.05, 0.10, 0.20):
            top = order[:round(share * len(docs))]
            print(f"{name:8s} flags {share:4.0%} (from {score[top[-1]]:7.2f}): {sum(bad[i][1] for i in top):3d} of {sum(b for _, b in bad)} beyond doubt, "
                  f"{sum(bad[i][0] for i in top):3d} of {sum(a for a, _ in bad)} by all labels, needless {sum(not bad[i][0] for i in top)}")


def _table(docs, rows, left_out):
    """[move][document]: (showing, showing beyond doubt, ordinary letters covered, ordinary letters, false alarms)"""
    out = []
    for k in range(len(MOVES)):
        line = []
        for d, r in zip(docs, rows):
            text, found = d["text"], r[0][k]
            hidden, gold = bytearray(len(text)), bytearray(len(text))
            for a, b in found:
                hidden[a:b] = b"\1" * (b - a)
            for a, b, _ in map(_triple, d["spans"]):
                gold[a:b] = b"\1" * (b - a)
            free = [hidden[i] for i, c in enumerate(text) if c.isalnum() and not gold[i]]
            line.append((*_misses(d, found, left_out(d)), sum(free), len(free), sum(not any(gold[a:b]) for a, b in found)))
        out.append(line)
    return out


def chosen(showing, promise):
    """The smallest move that keeps the promise. `showing` [move][document]; the worst of this and every larger move counts, as the method asks. None: no move does."""
    n, best, worst = len(showing[0]), None, 0
    for k in range(len(showing) - 1, -1, -1):
        worst = max(worst, sum(showing[k]))
        if (worst + 1) / (n + 1) > promise:
            break
        best = k
    return best


def promise(args, skip):
    a, b = (_table(*_load(*pair, skip)) for pair in (args.files[:2], args.files[2:]))
    for name, t in (("choose", a), ("count", b)):
        n = len(t[0])
        for by, line in zip(MOVES, t):
            print(f"{name:6s} {by:+.0f}  showing {sum(x[0] for x in line):4d} = {100 * sum(x[0] for x in line) / n:.2f}%  beyond doubt {sum(x[1] for x in line):4d} = {100 * sum(x[1] for x in line) / n:.2f}%  "
                  f"ordinary {100 * sum(x[2] for x in line) / sum(x[3] for x in line):.2f}%  alarms {sum(x[4] for x in line) / n:.3f}")
    both = [x + y for x, y in zip(a, b)]
    n = len(both[0])
    for which, name in ((0, "all labels"), (1, "beyond doubt")):
        for most in (0.005, 0.0075, 0.01, 0.0125, 0.015, 0.02):
            moves, shares, r = [], [], random.Random(1)
            for _ in range(200):
                order = r.sample(range(n), n)
                half, rest = order[:n // 2], order[n // 2:]
                k = chosen([[line[i][which] for i in half] for line in both], most)
                moves.append(k)
                if k is not None:
                    shares.append(sum(both[k][i][which] for i in rest) / len(rest))
            k = chosen([[x[which] for x in line] for line in a], most)
            there = "no move keeps it" if k is None else f"move {MOVES[k]:+.0f}, on the other set {100 * sum(x[which] for x in b[k]) / len(b[k]):.2f}%"
            print(f"{name:12s} promise {100 * most:.2f}%: chosen on the first set {there}; 200 halves: kept a move in {len(shares)}, "
                  f"showing {100 * sum(shares) / max(1, len(shares)):.2f}% on average, over the promise in {sum(s > most for s in shares)}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("what", choices=["run", "doubt", "promise"])
    p.add_argument("files", nargs="+")
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--skip", default="")
    p.add_argument("--today", action="store_true", help="run: no moves, enough for `doubt`")
    p.add_argument("--hides", action="store_true", help="doubt: only the kinds that the nets may hide")
    p.add_argument("--way", choices=list(WAYS))
    args = p.parse_args()
    if args.what != "run":
        return (doubt if args.what == "doubt" else promise)(args, set(args.skip.split(",")))
    with open(args.files[0], encoding="utf-8") as f:
        texts = [json.loads(x)["text"] for x in f]
    with mp.get_context("spawn").Pool(args.workers, _start) as pool:
        rows = pool.map(_today if args.today else _one, texts, 20)
    with open(args.files[1], "w", encoding="utf-8") as f:
        json.dump(rows, f)


if __name__ == "__main__":
    main()
