#!/usr/bin/env python3
"""Train the model in hush_engine/detectors/word_model.py.

    python tools/train_word_model.py TRAIN.jsonl [--documents 80000] [--epochs 2]
    python tools/train_word_model.py TRAIN.jsonl --held-out DIR     # only write the held-out part

One document per line: {"text": ..., "spans": [[start, end, label], ...]}, with the labels of
Nemotron-PII (https://huggingface.co/datasets/nvidia/Nemotron-PII, NVIDIA, CC BY 4.0).
Leave every document of a test set out of the file first. Nothing is downloaded or sent.
One in thirty documents is held out. tools/word_model_texts.py swaps values for invented ones
and adds texts of its own. Needs scipy. The same file, settings and Python give the same weights.
"""

import argparse
import json
import multiprocessing as mp
import random
import sys
import tempfile
from pathlib import Path
from zlib import crc32

import numpy as np
import scipy.sparse as sp

sys.path[:0] = [str(Path(__file__).resolve().parent.parent), str(Path(__file__).resolve().parent)]
import word_model_texts  # noqa: E402

from hush_engine.detectors.word_model import BITS, FOLDER, KINDS, P2, P3, S2, S3, S4, TEMPLATES, W, describe  # noqa: E402

LABELS = {
    "PERSON": "first_name last_name name", "STREET": "street_address address", "PLACE": "city state county postcode",
    "NUMBER": "customer_id employee_id medical_record_number health_plan_beneficiary_number certificate_license_number unique_id "
              "biometric_identifier device_identifier license_plate vehicle_identifier account_number tax_id national_id ssn "
              "bank_routing_number swift_bic",
    "USERNAME": "user_name", "SECRET": "password api_key pin http_cookie cvv",
    # Not reported, but learned, so that the model can tell them from the others
    "FIRM": "company_name", "WHEN": "date time date_time date_of_birth",
    "CONTACT": "email url phone_number fax_number ipv4 ipv6 mac_address",
}
KIND = {name: 1 + KINDS.index(kind) for kind, names in LABELS.items() for name in names.split()}
# Descriptions that name the word itself. Left out at random, so that the words around it count as well
SELF = np.array([i for i, t in enumerate(TEMPLATES) if any(what in (W, P2, P3, S2, S3, S4) and d == 0 for what, d in t)])
ROWS = (1 << BITS) + 1      # the last one stands for a description left out


def held_out(line):
    return crc32(line.encode()) % 30 == 0


def texts(lines, seed, swap=0.7, people=0.5, clean=0.6):
    """(text, spans) of each document, often with other values, and invented texts in between."""
    r = random.Random(seed)
    for line in lines:
        d = json.loads(line)
        text, spans = d["text"], d["spans"]
        if r.random() < swap:
            text, spans = word_model_texts.varied(text, spans, r)
        yield word_model_texts.other_case(text, spans, r)
        if r.random() < people:
            yield word_model_texts.other_case(*word_model_texts.people(r), r)
        if r.random() < clean:
            yield word_model_texts.other_case(*word_model_texts.clean(r), r)


def _read(job):
    lines, seed, mix = job
    rows, kinds = [], []
    for text, spans in texts(lines, seed, *mix):
        page, kind = describe(text), np.zeros(len(text) + 1, np.int8)
        for a, b, label in spans:
            kind[a:b] = KIND.get(label, 0)
        if page.places:
            rows.append(page.rows.astype(np.int32))
            kinds.append(kind[[a for a, _ in page.places]])
    return np.concatenate(rows), np.concatenate(kinds)


def load(lines, seed, mix, folder, workers=2):
    """The descriptions of every word, in a file as they can take more room than the memory has."""
    jobs = [(lines[i:i + 250], seed * 1000 + i, mix) for i in range(0, len(lines), 250)]
    kinds, path = [], Path(folder) / "rows"
    with mp.get_context("spawn").Pool(workers) as pool, open(path, "wb") as f:
        for rows, kind in pool.imap(_read, jobs):
            rows.tofile(f)
            kinds.append(kind)
    kinds = np.concatenate(kinds).astype(np.int64)
    return np.memmap(path, np.int32, "r").reshape(len(kinds), -1), kinds


def fit(x, y, rounds, mixtures=32, drop_word=0.3, drop=0.1, batch=4096, block=1 << 20, seed=0):
    """Logistic regression with one layer of mixtures, by Adagrad, averaged over the second half of the last round."""
    r, kinds = np.random.default_rng(seed), len(KINDS) + 1
    w = np.zeros((ROWS, kinds + mixtures), np.float32)
    w[:-1, kinds:] = r.normal(0, 0.05, (ROWS - 1, mixtures))
    mix, start = r.normal(0, 0.3, (mixtures, kinds)).astype(np.float32), np.zeros(mixtures, np.float32)
    parts, seen = [w, mix, start], [np.full_like(p, 1e-2) for p in (w, mix, start)]
    mean, steps, rate = [np.zeros_like(p) for p in parts], 0, np.where(np.arange(w.shape[1]) < kinds, 0.3, 0.1).astype(np.float32)
    for n in range(rounds):
        loss, done = 0.0, 0
        for first in r.permutation(range(0, len(x), block)):        # a block at a time, shuffled inside
            bx, by = np.array(x[first:first + block]), y[first:first + block]
            order = r.permutation(len(bx))
            for s in range(0, len(bx), batch):
                pick = order[s:s + batch]
                part, at, c = bx[pick], np.arange(len(pick)), 64 / len(pick)
                part[np.ix_(r.random(len(pick)) < drop_word, SELF)] = ROWS - 1
                part[r.random(part.shape) < drop] = ROWS - 1
                m = sp.csr_matrix((np.ones(part.size, np.float32), part.ravel(), np.arange(0, part.size + 1, part.shape[1])), (len(pick), ROWS))
                z = m @ w
                h = np.maximum(z[:, kinds:] + start, 0)
                p = z[:, :kinds] + h @ mix
                p = np.exp(p - p.max(1, keepdims=True))
                p /= p.sum(1, keepdims=True)
                loss -= np.log(p[at, by[pick]] + 1e-9).sum()
                p[at, by[pick]] -= 1
                back, used = (p @ mix.T) * (h > 0), np.unique(part)
                g = (m.T.tocsr()[used] @ np.hstack([p, back]).astype(np.float32)) * c
                seen[0][used] += g * g
                w[used] -= rate * g / np.sqrt(seen[0][used])
                w[-1] = 0
                for value, past, g in ((mix, seen[1], (h.T @ p) * c), (start, seen[2], back.sum(0) * c)):
                    past += g * g
                    value -= 0.1 * g / np.sqrt(past)
                done += len(pick)
                if n == rounds - 1 and done > len(x) // 2 and s // batch % 4 == 0:
                    steps += 1
                    for total, value in zip(mean, parts):
                        total += value
        print(f"round {n + 1}: loss {loss / len(x):.4f}", flush=True)
    mean[0][seen[0][:, 0] <= 0.01] = 0      # never met in training: says nothing
    return mean[0][:-1] / steps, mean[1] / steps, mean[2] / steps


def write(path, w, mix, start):
    """As whole numbers, so that every computer adds them up to the same answer."""
    kinds = len(KINDS) + 1

    def small(part):
        scale = 127 / np.quantile(np.abs(part), 0.9999)
        return np.clip(np.round(part * scale), -127, 127).astype(np.int8), scale
    (alone, scale), (mixed, hidden) = small(w[:, :kinds]), small(w[:, kinds:])
    times = max(1, round(256 * hidden / scale))
    np.savez_compressed(path, rows=np.hstack([alone, mixed]), times=times, scale=scale * times,
                        mix=np.round(mix * scale * times / hidden).astype(np.int32), start=np.round(start * hidden).astype(np.int32))
    print(f"{path.name}: {path.stat().st_size / 1e6:.1f} MB")


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("train", type=Path)
    ap.add_argument("--documents", type=int, default=80000)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--mix", type=float, nargs=3, default=(0.7, 0.5, 0.6), metavar=("SWAP", "PEOPLE", "CLEAN"))
    ap.add_argument("--drop-word", type=float, default=0.3)
    ap.add_argument("--out", type=Path, default=FOLDER / "weights.npz")
    ap.add_argument("--held-out", type=Path, help="folder for the held-out part, as it is and with other values")
    args = ap.parse_args()
    lines = args.train.read_text(encoding="utf-8").splitlines()
    if args.held_out:
        part = [x for x in lines if held_out(x)]
        for name, mix in (("plain", (0, 0, 0)), ("swapped", (1, 0, 0))):
            with open(args.held_out / f"{name}.jsonl", "w", encoding="utf-8") as f:
                for text, spans in texts(part[len(part) // 2:] if name == "swapped" else part[:len(part) // 2], 999, *mix):
                    f.write(json.dumps({"text": text, "spans": spans}, ensure_ascii=False) + "\n")
        return
    lines = [x for x in lines if not held_out(x)]
    random.Random(args.seed).shuffle(lines)
    with tempfile.TemporaryDirectory() as folder:
        x, y = load(lines[:args.documents], args.seed, tuple(args.mix), folder)
        print(f"{min(args.documents, len(lines))} documents, {len(x)} words, {x.nbytes / 1e9:.1f} GB", flush=True)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        write(args.out, *fit(x, y, args.epochs, drop_word=args.drop_word))


if __name__ == "__main__":
    main()
