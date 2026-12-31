"""Letopis, an optional on-device model that is good at names (macOS only).

Off unless switched on: `get_config().set_enabled_integration("letopis", True)`.
It adds to what the engine finds and takes nothing away. To install it:

    pip install "hush-engine[letopis]"
    python -m hush_engine.offline letopis

Detection never downloads it. `HUSH_LETOPIS_MODEL` can name a folder instead.
Model: https://huggingface.co/smkrv/letopis-pii-mmbert-small-int8-coreml (Apache 2.0)
"""

import json
import os
import re
import sys
import threading
from pathlib import Path
from typing import List, Optional

import numpy as np

from .structured import Match

MODEL_ID = "smkrv/letopis-pii-mmbert-small-int8-coreml"
REVISION = "6ea31de6ae89f2dfc0a758d3fb8ae79a61239e8f"       # the one that was tested

TYPES = {
    "PERSON": "PERSON", "STREET_ADDRESS": "LOCATION", "HOUSE_APT": "LOCATION", "POSTCODE": "LOCATION",
    "CITY_REGION": "LOCATION", "ORG_PRIVATE": "COMPANY", "PHONE": "PHONE_NUMBER", "EMAIL": "EMAIL_ADDRESS",
    "CREDIT_CARD": "CREDIT_CARD", "BANK_ACCOUNT": "FINANCIAL", "GOV_ID": "NATIONAL_ID", "PASSPORT": "PASSPORT",
    "MEDICAL_ID": "ID", "DRIVER_VEHICLE_ID": "ID", "DATE_OF_BIRTH": "DATE_TIME", "USERNAME_HANDLE": "USERNAME",
    "SECRET": "CREDENTIAL",
}
SCORE = 0.85


def _places(text, tokens):
    """Where each token is in the text, as (start, end). tokenizers 1.0 no longer tells.

    A token is the text itself, with "▁" for a space, and "▁" is also put before a word that
    has no space. Letters the model does not know come as bytes, such as "<0xE2>".
    Every letter has to match, so a place is right or this fails.
    """
    places, at, rest = [], 0, b""       # rest: bytes still to come of the letter at `at`
    plain = text.replace("▁", " ")
    for token in tokens:
        byte = int(token[3:5], 16) if re.fullmatch("<0x[0-9A-F]{2}>", token) else None
        rest = rest or (text[at:at + 1].encode() if byte is not None else b"")
        if rest:
            if rest[0] != byte:
                break
            places.append((at, at + 1))
            rest = rest[1:]
            at += not rest
            continue
        piece = token.replace("▁", " ")
        if piece[0] == " " and plain[at:at + 1] != " ":
            piece = piece[1:]
            if not piece:                       # a "▁" on its own: the same letter as the next token
                places.append((at, at + 1))
                continue
        start = at
        if not plain.startswith(piece, at):     # "<mask>" takes the spaces before it
            while plain[at:at + 1].isspace():
                at += 1
            if not plain.startswith(piece, at):
                break
        at += len(piece)
        places.append((start, at))
    if len(places) != len(tokens) or at != len(text):
        raise RuntimeError("Letopis: the tokens do not fit the text")     # without the text, as this is logged
    return places


def _splitter(tokenizer):
    """A function from a text to its token ids and their places, with any version of tokenizers."""
    if hasattr(tokenizer, "compile"):       # 1.0 and later
        compiled = tokenizer.compile()

        def split(text):
            ids = compiled.encode(text, add_special_tokens=False, truncation=None, padding=None).ids
            return ids, _places(text, compiled.decode_tokens(ids))
    else:
        tokenizer.no_truncation()
        tokenizer.no_padding()

        def split(text):
            encoded = tokenizer.encode(text, add_special_tokens=False)
            return encoded.ids, encoded.offsets
    return split


class Letopis:
    def __init__(self, folder: Path):
        import CoreML
        from Foundation import NSURL
        from tokenizers import Tokenizer
        self.CoreML = CoreML
        self._one_at_a_time = threading.Lock()      # Apple: one prediction at a time per model
        config = json.loads((folder / "config.json").read_text())
        self.labels = [config["id2label"][str(i)] for i in range(config["num_labels"])]
        self.length, self.o_bias = config["seq_len"], config["o_bias"]
        self._split = _splitter(Tokenizer.from_file(str(folder / "tokenizer.json")))
        self.model, error = CoreML.MLModel.modelWithContentsOfURL_error_(
            NSURL.fileURLWithPath_(str(folder / config["model_file"])), None)
        if self.model is None:
            raise RuntimeError(error)
        n = len(self.labels)
        self.allowed = np.full((n, n), -1e9, dtype=np.float32)
        for i, a in enumerate(self.labels):
            for j, b in enumerate(self.labels):
                inside = a[0] in "BI"
                if (inside and b[0] in "IE" and a[2:] == b[2:]) or (not inside and b[0] in "OBS"):
                    self.allowed[i, j] = 0

    def _array(self, values):
        a, _ = self.CoreML.MLMultiArray.alloc().initWithShape_dataType_error_([1, self.length], self.CoreML.MLMultiArrayDataTypeInt32, None)
        for i, v in enumerate(values):
            a.setObject_atIndexedSubscript_(int(v), i)
        return a

    def _logits(self, ids):
        pad = self.length - len(ids) - 2
        features, _ = self.CoreML.MLDictionaryFeatureProvider.alloc().initWithDictionary_error_({
            "input_ids": self._array([2, *ids, 1] + [0] * pad),
            "attention_mask": self._array([1] * (len(ids) + 2) + [0] * pad)}, None)
        with self._one_at_a_time:
            out, error = self.model.predictionFromFeatures_error_(features, None)
        if out is None:
            raise RuntimeError(error)
        array = out.featureValueForName_("logits").multiArrayValue()
        steps = [int(s) for s in array.strides()]
        size = steps[1] * self.length
        raw = np.frombuffer(array.dataPointer().as_buffer(size * 2) if hasattr(array.dataPointer(), "as_buffer")
                            else array.dataPointer()[:size * 2], dtype=np.float16, count=size)
        return raw.reshape(self.length, steps[1])[1:len(ids) + 1, :len(self.labels)].astype(np.float32)

    def find(self, text):
        """Spans as (start, end, the model's label)."""
        ids, places = self._split(text)
        if not ids:
            return []
        room, step = self.length - 2, (self.length - 2) // 2
        logits, best = np.zeros((len(ids), len(self.labels)), np.float32), np.full(len(ids), -1)
        for start in range(0, max(1, len(ids) - room + step), step):
            part = self._logits(ids[start:start + room])
            at = np.arange(start, start + len(part))
            # Each word is read where it has the most text around it
            around = np.minimum(at - start if start else np.full(len(part), room), start + len(part) - 1 - at
                                if start + room < len(ids) else np.full(len(part), room))
            use = around > best[at]
            logits[at[use]], best[at[use]] = part[use], around[use]
        logits -= logits.max(axis=1, keepdims=True)
        logits[:, 0] += self.o_bias
        start_ok = np.array([0 if x[0] in "OBS" else -1e9 for x in self.labels], np.float32)
        score, back = logits[0] + start_ok, []
        for row in logits[1:]:
            options = score[:, None] + self.allowed
            back.append(options.argmax(axis=0))
            score = options.max(axis=0) + row
        path = [int((score + np.array([0 if x[0] in "OES" else -1e9 for x in self.labels])).argmax())]
        for b in reversed(back):
            path.append(int(b[path[-1]]))
        spans, begin = [], None
        for i, label in enumerate(self.labels[p] for p in reversed(path)):
            if label[0] in "BS":
                begin = places[i][0]
            if label[0] in "ES":
                a, b = begin, places[i][1]
                while a < b and text[a].isspace():
                    a += 1
                spans.append((a, b, label[2:]))
        return spans


FILES = ["config.json", "tokenizer.json", "MMBertPII.mlmodelc/*"]     # what the engine reads
_model: Optional[Letopis] = None
_failed = False
_loading = threading.Lock()


def _load() -> Optional[Letopis]:
    global _model, _failed
    with _loading:
        if _model is None and not _failed:
            from hush_engine.offline import local_model, report
            try:
                _model = Letopis(Path(local_model(os.environ.get("HUSH_LETOPIS_MODEL") or MODEL_ID, REVISION, FILES)))
                report("letopis", None)
            except Exception as e:
                _failed = True
                report("letopis", str(e))
                sys.stderr.write(f"[Letopis] Switched on, but not used: {e}\n")
        return _model


def available() -> bool:
    """True if the model is on this computer and loads."""
    return _load() is not None


def find_with_letopis(text: str) -> List[Match]:
    model = _load() if text.strip() else None
    if model is None:
        return []
    return [Match(a, b, TYPES[label], SCORE, "letopis") for a, b, label in model.find(text) if a < b]
