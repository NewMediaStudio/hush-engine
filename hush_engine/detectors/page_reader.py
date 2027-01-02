"""Reads a whole page at once: what a word means can depend on a heading twenty lines above it.

The word model sees four words to each side. This net sees up to 512 words together, and for each of them
what it is in itself, the label before it, and what the rules hid.
"""

import re
from typing import Sequence, Tuple

import numpy as np

from .packed_table import read_table
from .word_model import _hash, _labels, _word

_GROUP = {"PERSON": 0, "LOCATION": 1, "ADDRESS": 1, "COORDINATES": 1, "USERNAME": 2, "CREDENTIAL": 3, "DATE_TIME": 4, "AGE": 4, "COMPANY": 5,
          "EMAIL_ADDRESS": 6, "PHONE_NUMBER": 6, "URL": 6, "IP_ADDRESS": 6}
_REST, _WEAK, _FLAGS = 7, 8, 9

SLOTS = 17                  # descriptions of each word
ROWS = 1 << 17
# The first half of the table is for what has few values (shapes, lengths), the second for words
HALF = np.array([1, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 1, 1, 0, 0, 1, 0], np.int64) << 16


def describe_page(text: str, places: Sequence[Tuple[int, int]]) -> np.ndarray:
    """[word, description], numbers below 65,536."""
    n = len(places)
    out = np.zeros((n, SLOTS), np.uint32)
    words = [text[a:b] for a, b in places]
    out[:, :10] = np.array([_word(w)[:10] for w in words], np.uint32).reshape(n, 10)
    gaps = [2] + [0 if a == b else 2 if "\n" in text[a:b] else 1 for a, b in ((places[i - 1][1], places[i][0]) for i in range(1, n))]
    out[:, 10] = [_hash(f"gap{g}") for g in gaps]
    out[:, 11:15] = np.array(_labels(text, places), np.uint32).reshape(n, 4)
    shapes = [re.sub(r"(.)\1+", r"\1", re.sub(r"\d", "9", re.sub(r"[^\W\d_]", lambda m: "A" if m[0].isupper() else "a", w))) for w in words]
    first = 0
    for i in range(1, n + 1):
        if i == n or gaps[i]:
            whole = _hash("whole" + "".join(shapes[first:i])[:24])
            for k in range(first, i):
                out[k, 15], out[k, 16] = whole, _hash(f"order{min(k - first, 12)}")
            first = i
    return ((out ^ out >> 16) & 0xFFFF).astype(np.uint16)


def hidden_by_rules(places: Sequence[Tuple[int, int]], found: Sequence[Tuple[int, int, str, bool]]) -> np.ndarray:
    """[word, group]: hidden by the rules, and whether only a weak guess hid it. `found`: (start, end, type, only a weak guess)."""
    flags = np.zeros((len(places), _FLAGS), np.float32)
    starts, ends = np.array(places).T
    for a, b, kind, weak in found:
        i, j = np.searchsorted(ends, a, "right"), np.searchsorted(starts, b, "left")
        flags[i:j, _GROUP.get(kind, _REST)] = 1
        if weak:
            flags[i:j, _WEAK] = 1
    flags[flags[:, :_WEAK].sum(1) == 0, _WEAK] = 0
    return flags


SIZE, OVERLAP = 512, 128


def _norm(x, w, b):
    x = x - x.mean(-1, keepdims=True)
    return x / np.sqrt((x * x).mean(-1, keepdims=True) + 1e-5) * w + b


class PageReader:
    """The net of tools/train_page_reader.py, in numpy."""

    def __init__(self, path):
        with np.load(path) as f:
            p = {k: f[k] for k in f.files}
        self.table = read_table(p, "rows.weight")                 # int8, or floats straight from training
        self.scale = p.pop("rows.scale", None)
        p = self.p = {k: v.astype(np.float32) for k, v in p.items()}
        self.blocks = 1 + max(int(k.split(".")[1]) for k in p if k.startswith("blocks."))
        self.width = len(p["last.weight"])
        self.heads = self.width // 32

    def scores(self, page: np.ndarray, flags: np.ndarray) -> np.ndarray:
        """[word, kind] before the softmax. Long texts go through in pieces that overlap."""
        n = len(page)
        if n <= SIZE:
            return self._read(page, flags)
        total, weight = np.zeros((n, self.p["out.bias"].size), np.float32), np.zeros((n, 1), np.float32)
        for at in range(0, n - OVERLAP, SIZE - OVERLAP):
            a, b = max(0, min(at, n - SIZE)), min(n, at + SIZE)
            # a word near a cut sees less of its surroundings, so it counts less there
            side = np.minimum(np.arange(b - a) if a else OVERLAP, np.arange(b - a)[::-1] if b < n else OVERLAP)
            w = (np.minimum(side, OVERLAP) + 1.0).astype(np.float32).reshape(-1, 1) * np.ones((b - a, 1), np.float32)
            total[a:b] += w * self._read(page[a:b], flags[a:b])
            weight[a:b] += w
        return total / weight

    def _read(self, page, flags):
        p, n, h = self.p, len(page), self.heads
        rows = self.table[page.astype(np.int64) + HALF].astype(np.float32).sum(1)
        if self.scale is not None:
            rows *= self.scale
        f = np.ones((n, p["flags.weight"].shape[1]), np.float32)
        f[:, :flags.shape[1]] = flags
        x = np.maximum(rows @ p["into.weight"].T + p["into.bias"], 0) + f @ p["flags.weight"].T + p["flags.bias"]
        half = self.width // h // 2
        at = np.arange(n)[:, None] * np.exp(-np.log(1000) * np.arange(half) / half)
        c, s = np.cos(at).astype(np.float32), np.sin(at).astype(np.float32)

        def turn(v):
            a, b = v[..., :half], v[..., half:]
            return np.concatenate([a * c - b * s, a * s + b * c], -1)
        for i in range(self.blocks):
            g = {k[len(f"blocks.{i}."):]: v for k, v in p.items() if k.startswith(f"blocks.{i}.")}
            apart = 1 + i % 3
            y = np.pad(_norm(x, g["n1.weight"], g["n1.bias"]), ((apart, apart), (0, 0)))
            near = sum(y[k * apart:k * apart + n] @ g["near.weight"][:, :, k].T for k in range(3)) + g["near.bias"]
            x = x + np.maximum(near, 0)
            q, k, v = (_norm(x, g["n2.weight"], g["n2.bias"]) @ g["ask.weight"].T).reshape(n, 3, h, 2 * half).transpose(1, 2, 0, 3)
            a = turn(q) @ turn(k).transpose(0, 2, 1) / np.sqrt(np.float32(2 * half))
            a = np.exp(a - a.max(-1, keepdims=True))
            a /= a.sum(-1, keepdims=True)
            x = x + (a @ v).transpose(1, 0, 2).reshape(n, -1) @ g["join.weight"].T
            x = x + np.maximum(_norm(x, g["n3.weight"], g["n3.bias"]) @ g["up.weight"].T + g["up.bias"], 0) @ g["down.weight"].T + g["down.bias"]
        return _norm(x, p["last.weight"], p["last.bias"]) @ p["out.weight"].T + p["out.bias"]


def pack(source, target):
    """What training saved, in the form that ships: whole numbers from -127 to 127 for the table, half precision for the rest."""
    with np.load(source) as f:
        p = {k: f[k] for k in f.files}
    table = p.pop("rows.weight")[:ROWS]
    scale = np.maximum(np.abs(table).max(0), 1e-9) / 127        # one scale for each column
    np.savez_compressed(target, **{"rows.weight": np.round(table / scale).astype(np.int8), "rows.scale": scale.astype(np.float32)},
                        **{k: v.astype(np.float16) for k, v in p.items()})
