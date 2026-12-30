"""Compare the engine with the Letopis model, alone and together:

    python -m evaluation.letopis --model FOLDER --split test [--stress lower-case]

Needs macOS and `tokenizers`. FOLDER holds config.json, tokenizer.json and
MMBertPII.mlmodelc from smkrv/letopis-pii-mmbert-small-int8-coreml. It is not
in git. Nothing here downloads anything.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np

from . import __main__ as cli
from .documents import STRESS, golden, kaggle, stressed, synthetic
from .scoring import by_type, paired_change, score_document, summarize


class Letopis:
    def __init__(self, folder: Path):
        import CoreML
        from Foundation import NSURL
        from tokenizers import Tokenizer
        self.CoreML = CoreML
        config = json.loads((folder / "config.json").read_text())
        self.labels = [config["id2label"][str(i)] for i in range(config["num_labels"])]
        self.length, self.o_bias = config["seq_len"], config["o_bias"]
        self.tokenizer = Tokenizer.from_file(str(folder / "tokenizer.json"))
        self.tokenizer.no_truncation()
        self.tokenizer.no_padding()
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
        encoded = self.tokenizer.encode(text, add_special_tokens=False)
        ids, places = encoded.ids, encoded.offsets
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


def main():
    ap = argparse.ArgumentParser(prog="python -m evaluation.letopis")
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--split", choices=["dev", "test", "kaggle", *cli.GOLDEN], default="dev")
    ap.add_argument("--stress", choices=sorted(STRESS))
    ap.add_argument("--limit", type=int, default=150)
    args = ap.parse_args()
    docs = (kaggle(cli.KAGGLE, args.limit) if args.split == "kaggle" else golden(cli.ROOT / "tests/data" / cli.GOLDEN[args.split])[:args.limit]
            if args.split in cli.GOLDEN else synthetic(args.split))
    if args.stress:
        docs = [stressed(d, args.stress) for d in docs]

    from hush_engine.detectors import PIIDetector
    engine, letopis = PIIDetector(), Letopis(args.model)
    letopis.find("warm up")
    ours, theirs, took = [], [], []
    for d in docs:
        ours.append([(e.start, e.end, e.entity_type) for e in engine.analyze_text(d.text)])
        began = time.perf_counter()
        theirs.append(letopis.find(d.text))
        took.append(time.perf_counter() - began)
    systems = {
        "engine": ours, "Letopis": theirs, "both": [a + b for a, b in zip(ours, theirs)],
        "engine + its names": [a + [s for s in b if s[2] == "PERSON"] for a, b in zip(ours, theirs)],
    }
    print(f"\n{args.split}{', ' + args.stress if args.stress else ''}: {len(docs)} documents, Letopis median {1000 * sorted(took)[len(took) // 2]:.0f} ms")
    scores = {name: [score_document(d, f) for d, f in zip(docs, found)] for name, found in systems.items()}
    for name, s in scores.items():
        r, people = summarize(s), by_type(s).get("PERSON", (0, 0))
        line = f"  {name:20s} leaks {r['documents_with_a_leak']:6.1%}  names {people[1]:4d}/{people[0]:<4d}  false alarms {r['false_alarms_per_document']:5.2f}"
        if name != "engine":
            line += "   change in leaks {:+.3f} [{:+.3f}, {:+.3f}]".format(*paired_change(scores["engine"], s, "documents_with_a_leak"))
        print(line)


if __name__ == "__main__":
    main()
