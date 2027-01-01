"""Builds hush_engine/data/work_words.txt: words of forms, contracts, tables and manuals ("hazard", "lessee").

    python tools/work_words.py TRAIN.jsonl

Takes the training texts of the word model (Nemotron-PII, CC BY 4.0, without our test and study
sets), one {"text": ..., "spans": [[start, end, label], ...]} per line. A word counts if at least
20 documents use it in lower case outside every private value, and 30 times as many as use it in
a person's name. The word model may only drop a guess whose words are all known.
"""

import collections
import json
import re
import sys
import zlib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from hush_engine.detectors.name_evidence import _ordinary_words  # noqa: E402

NAMES = {"first_name", "last_name"}


def main():
    used, named = collections.Counter(), collections.Counter()
    with open(sys.argv[1], encoding="utf-8") as lines:
        for line in lines:
            d = json.loads(line)
            if zlib.crc32(line.rstrip("\n").encode()) % 30 == 0:        # held out from training
                continue
            text, rest = d["text"], list(d["text"])
            for a, b, label, *_ in d["spans"]:
                rest[a:b] = "@" * (b - a)
                if label in NAMES:
                    named.update(set(re.findall(r"[a-z]{3,}", text[a:b].lower())))
            used.update(set(re.findall(r"(?<![\w@./\-])[a-z]{3,}(?![\w@])", "".join(rest))))
    words = sorted(w for w, n in used.items() if n >= 20 and n >= 30 * named[w] and w not in _ordinary_words())
    (ROOT / "hush_engine/data/work_words.txt").write_text("\n".join(words) + "\n")
    print(len(words), "words")


if __name__ == "__main__":
    main()
