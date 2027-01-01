#!/usr/bin/env python3
"""Train hush_engine/detectors/second_reader.py.

    python tools/train_second_reader.py TRAIN.jsonl [--also MORE.jsonl ...] [--documents 99999]

The files are those of tools/train_word_model.py. Documents given with --also teach the second reader
only: the word models never see them. Use only texts whose licence allows it. One with "partly": true, such as an essay where only the author is
labelled, says nothing about names and dates that the rules find in it and that have no label.

The training file is cut in two halves. A word model is trained on each, and read on the other half: what
it thinks of documents it has learned by heart would say nothing about new ones. Then the rules run on the
same documents, and a small net learns from both what is private. Some documents come a second time with
ordinary words as names ("Will Order"): without them the net takes people called Price or Glen for words. Needs scipy. Nothing is downloaded or sent.
"""

import argparse
import json
import multiprocessing as mp
import random
import sys
import tempfile
from functools import lru_cache
from pathlib import Path
from zlib import crc32

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parent.parent), str(Path(__file__).resolve().parent)]
import train_word_model as words  # noqa: E402
import word_model_texts  # noqa: E402

from hush_engine.detectors import second_reader, word_model  # noqa: E402

PLACES = {"country": "state"}       # the engine hides countries too
NO_VERDICT = set("occupation education_level language employment_status race_ethnicity religious_belief political_view sexuality blood_type gender age".split())
AS_WORDS = {"first_name": 0.4, "last_name": 0.8}     # so many of the names become ordinary words in the documents that come again
ONE_IN = 8                          # so many of the words that everybody takes for ordinary


def _start(weights):
    global _detector, _model, _asked
    from hush_engine.detectors import PIIDetector
    _model, _asked = word_model.WordModel(weights), []
    look = PIIDetector._second_look

    def listen(self, text, entities, spoken_for, *rest):
        _asked.append((text, self._for_the_second_reader(entities, spoken_for)))
        return look(self, text, entities, spoken_for, *rest)
    PIIDetector._second_look = listen
    _detector = PIIDetector()


def _examples(line):
    """(features, kind, weight) of the words of a document that are worth learning from."""
    from hush_engine.preprocessing.text_normalizer import normalize_with_offsets
    d = json.loads(line)
    _asked.clear()
    _detector.analyze_text(d["text"])
    if len(_asked) != 1:
        return None
    text, found = _asked[0]
    page = word_model.describe(text)
    if len(page.places) < 2:
        return None
    offsets, kind = normalize_with_offsets(d["text"])[1], np.zeros(len(text) + 1, np.int8)
    for a, b, label in d["spans"]:
        a, b = offsets.to_normalized(a, b) if offsets else (a, b)
        kind[a:b] = words.KIND.get(PLACES.get(label, label), -1)
    kind = kind[[a for a, _ in page.places]]
    seen = second_reader.facts(text, page.places, found)
    odds, mixed = second_reader.opinion(_model, page)
    hidden = seen.flags[:, :8].max(1) > 0
    if d.get("partly"):
        kind[(kind == 0) & ((seen.flags[:, 0] > 0) | (seen.flags[:, 4] > 0))] = -1
    doubt = (kind != 0) | hidden | (odds[:, 1:].max(1) - odds[:, 0] > -7)
    keep = doubt | (np.random.default_rng(crc32(text.encode())).random(len(kind)) < 1 / ONE_IN)
    keep &= kind >= 0
    return second_reader.features(seen, odds, mixed)[keep].astype(np.float16), kind[keep], np.where(doubt, 1, ONE_IN)[keep].astype(np.float32)


def _word_names(text, spans, r):
    """The same text, where most last names and some first names are ordinary words."""
    out, at, new, moved = "", 0, {}, []
    for a, b, label in sorted(map(tuple, spans)):
        if a < at:
            continue
        value = text[a:b]
        if label in AS_WORDS and value.isalpha():
            name = new.setdefault((label, value.lower()), r.choice(_words()).capitalize() if r.random() < AS_WORDS[label] else value)
            value = name.upper() if value.isupper() and b - a > 1 else name.lower() if value.islower() else name
        out += text[at:a]
        moved.append([len(out), len(out) + len(value), label])
        out, at = out + value, b
    return out + text[at:], moved


@lru_cache(maxsize=1)
def _words():
    lines = (Path(word_model.__file__).parent.parent / "data" / "common_words.txt").read_text(encoding="utf-8").split()
    return [w for w in lines if w.isalpha() and 3 <= len(w) <= 10]


def with_word_names(lines, seed, count=4500):
    """`count` documents with such names, and a text about invented people after every third."""
    r = random.Random(seed)
    lines = r.sample(lines, len(lines))
    for line in lines:
        d = json.loads(line)
        if count and any(label in AS_WORDS for *_, label in d["spans"]):
            count -= 1
            texts = [(d["text"], d["spans"])] + ([word_model_texts.people(r)] if count % 3 == 0 else [])
            yield from (json.dumps(dict(zip(("text", "spans"), _word_names(*x, r)))) for x in texts)


def examples(lines, weights, workers=2):
    with mp.get_context("spawn").Pool(workers, _start, (weights,)) as pool:
        parts = [x for x in pool.imap(_examples, lines, 40) if x is not None]
    return [np.concatenate(x) for x in zip(*parts)]


def fit(x, y, weight, mixtures=256, rounds=6, rate=2e-3, drop=0.15, batch=2048, seed=1):
    """One layer of mixtures and a straight way past it, by Adam."""
    r, n, kinds = np.random.default_rng(seed), len(y), len(word_model.KINDS) + 1
    some = x[np.sort(r.choice(n, min(n, 2 * 10 ** 5), replace=False))].astype(np.float32)
    mean, spread, d = some.mean(0), some.std(0) + 0.05, x.shape[1]
    parts = [(r.normal(0, 1, (d, mixtures)) / np.sqrt(d)).astype(np.float32), np.zeros(mixtures, np.float32), r.normal(0, 0.1, (mixtures, kinds)).astype(np.float32),
             np.zeros((d, kinds), np.float32), np.zeros(kinds, np.float32)]
    first, second = [np.zeros_like(p) for p in parts], [np.zeros_like(p) for p in parts]
    step, steps = 0, rounds * (n // batch)
    for k in range(rounds):
        order, loss = r.permutation(n), 0.0
        for s in range(0, n - batch + 1, batch):
            i = np.sort(order[s:s + batch])
            v = np.clip((x[i].astype(np.float32) - mean) / spread, -6, 6)
            v *= (r.random(v.shape, np.float32) > drop) / (1 - drop)
            w = weight[i] / weight[i].sum()
            h = np.maximum(v @ parts[0] + parts[1], 0)
            p = h @ parts[2] + v @ parts[3] + parts[4]
            p = np.exp(p - p.max(1, keepdims=True))
            p /= p.sum(1, keepdims=True)
            at = np.arange(batch), y[i]
            loss -= float((w * np.log(p[at] + 1e-9)).sum())
            p[at] -= 1
            p *= w[:, None]
            back = (p @ parts[2].T) * (h > 0)
            step += 1
            speed = rate * min(1, step / 200) * (1 + np.cos(np.pi * step / steps)) / 2
            for j, g in enumerate((v.T @ back, back.sum(0), h.T @ p, v.T @ p, p.sum(0))):
                g = g + 1e-5 * parts[j]
                first[j] += 0.1 * (g - first[j])
                second[j] += 0.001 * (g * g - second[j])
                parts[j] -= speed * (first[j] / (1 - 0.9 ** step)) / (np.sqrt(second[j] / (1 - 0.999 ** step)) + 1e-8)
        print(f"round {k + 1}: loss {loss / (n // batch):.5f}", flush=True)
    return dict(zip(second_reader.Net.PARTS, [mean, spread, *parts]))


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("train", type=Path)
    ap.add_argument("--also", type=Path, nargs="*", default=[])
    ap.add_argument("--documents", type=int, default=99999, help="of each half, for the second reader")
    ap.add_argument("--only-net", action="store_true", help="keep the two word models that are there")
    ap.add_argument("--out", type=Path, default=word_model.FOLDER)
    args = ap.parse_args()
    lines = [x for x in args.train.read_text(encoding="utf-8").splitlines() if not words.held_out(x)]
    also = [x for f in args.also for x in f.read_text(encoding="utf-8").splitlines()]
    halves = [[x for x in lines if crc32(x.encode() + b"h") % 2 == h] for h in (0, 1)]
    nets = {}
    for h, half in enumerate(halves):
        weights = args.out / f"half{h}.npz"
        if not args.only_net:
            random.Random(5 + h).shuffle(half)
            with tempfile.TemporaryDirectory() as folder:
                words.write(weights, *words.fit(*words.load(half, 5 + h, (0.7, 0.5, 0.6), folder), 2))
        x, y, w = examples(halves[1 - h][:args.documents] + also + list(with_word_names(halves[1 - h], 40 + h, 4500 if args.documents > 4500 else args.documents)), weights)
        print(f"{len(y)} words for the second reader of half {h}", flush=True)
        nets.update({f"{k}{h}": v.astype(np.float16) for k, v in fit(x, y.astype(np.int64), w).items()})
    np.savez_compressed(args.out / "second.npz", **nets)


if __name__ == "__main__":
    main()
