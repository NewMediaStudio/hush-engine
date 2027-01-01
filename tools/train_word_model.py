#!/usr/bin/env python3
"""Train the model in hush_engine/detectors/word_model.py.

    python tools/train_word_model.py TRAIN.jsonl [--documents 30000] [--epochs 2]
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


def texts(lines, seed, swap=0.7, people=0.3, clean=0.5):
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


def load(lines, seed, mix, workers=2):
    jobs = [(lines[i:i + 250], seed * 1000 + i, mix) for i in range(0, len(lines), 250)]
    with mp.get_context("spawn").Pool(workers) as pool:
        rows, kinds = zip(*pool.imap(_read, jobs))
    return np.concatenate(rows), np.concatenate(kinds).astype(np.int64)


def fit(x, y, epochs, rate=0.3, keep_small=1e-7, drop_word=0.3, drop=0.1, batch=4096, seed=0):
    """Logistic regression with Adagrad, averaged over the second half of the last round."""
    weights, squares = np.zeros((ROWS, len(KINDS) + 1), np.float32), np.full((ROWS, len(KINDS) + 1), 1e-2, np.float32)
    mean, steps, rng = np.zeros_like(weights), 0, np.random.default_rng(seed)
    for epoch in range(epochs):
        order, loss = rng.permutation(len(x)), 0.0
        for s in range(0, len(x), batch):
            pick = np.sort(order[s:s + batch])
            part, n = x[pick].copy(), np.arange(len(pick))
            words = rng.random(len(pick)) < drop_word
            part[np.ix_(words, SELF)] = ROWS - 1
            part[rng.random(part.shape) < drop] = ROWS - 1
            m = sp.csr_matrix((np.ones(part.size, np.float32), part.ravel(), np.arange(0, part.size + 1, part.shape[1])), (len(pick), ROWS))
            p = m @ weights
            p = np.exp(p - p.max(1, keepdims=True))
            p /= p.sum(1, keepdims=True)
            loss -= np.log(p[n, y[pick]] + 1e-9).sum()
            p[n, y[pick]] -= 1
            used = np.unique(part)
            step = (m.T.tocsr()[used] @ p) * (64 / len(pick)) + keep_small * weights[used]
            squares[used] += step * step
            weights[used] -= rate * step / np.sqrt(squares[used])
            weights[-1] = 0
            if epoch == epochs - 1 and s >= len(x) // 2:
                mean += weights
                steps += 1
        print(f"round {epoch + 1}: loss {loss / len(x):.4f}", flush=True)
    return mean[:-1] / steps


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("train", type=Path)
    ap.add_argument("--documents", type=int, default=30000)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--mix", type=float, nargs=3, default=(0.7, 0.3, 0.5), metavar=("SWAP", "PEOPLE", "CLEAN"))
    ap.add_argument("--keep-small", type=float, default=1e-7)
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
    x, y = load(lines[:args.documents], args.seed, tuple(args.mix))
    print(f"{min(args.documents, len(lines))} documents, {len(x)} words, {x.nbytes / 1e9:.1f} GB", flush=True)
    weights = fit(x, y, args.epochs, keep_small=args.keep_small, drop_word=args.drop_word)
    scale = 127 / np.quantile(np.abs(weights[weights != 0]), 0.9999)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out, weights=np.clip(np.round(weights * scale), -127, 127).astype(np.int8), scale=np.float32(scale))
    print(f"{args.out.name}: {args.out.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
