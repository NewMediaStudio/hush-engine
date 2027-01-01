#!/usr/bin/env python3
"""Train the model in hush_engine/detectors/word_model.py.

    python tools/train_word_model.py TRAIN.jsonl [--documents 5000] [--epochs 3]

One document per line: {"text": ..., "spans": [[start, end, label], ...]}, with the labels of
Nemotron-PII (https://huggingface.co/datasets/nvidia/Nemotron-PII, NVIDIA, CC BY 4.0).
Leave every document of a test set out of the file first. Nothing is downloaded or sent.
Needs scipy. The same file and settings give the same weights.
"""

import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np
import scipy.sparse as sp

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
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


def load(lines):
    rows, kinds = [], []
    for line in lines:
        d = json.loads(line)
        page, kind = describe(d["text"]), np.zeros(len(d["text"]) + 1, np.int64)
        for a, b, label in d["spans"]:
            kind[a:b] = KIND.get(label, 0)
        if page.places:
            rows.append(page.rows.astype(np.int32))
            kinds.append(kind[[a for a, _ in page.places]])
    return np.concatenate(rows), np.concatenate(kinds)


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
    ap.add_argument("--documents", type=int, default=5000)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out", type=Path, default=FOLDER / "weights.npz")
    args = ap.parse_args()
    lines = args.train.read_text(encoding="utf-8").splitlines()
    random.Random(args.seed).shuffle(lines)
    x, y = load(lines[:args.documents])
    print(f"{min(args.documents, len(lines))} documents, {len(x)} words")
    weights = fit(x, y, args.epochs)
    scale = 127 / np.quantile(np.abs(weights[weights != 0]), 0.9999)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out, weights=np.clip(np.round(weights * scale), -127, 127).astype(np.int8), scale=np.float32(scale))
    print(f"{args.out}: {args.out.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
