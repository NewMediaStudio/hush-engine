"""Builds hush_engine/data/common_words.txt: ordinary English words, to tell them from names.

    python tools/common_words.py

A word counts if at least 8 essays use it in lower case. The essays are those in
the Kaggle PII 2024 set (CC BY 4.0) that have no private details and are not in
the benchmark's 1,000. Known names are left out.
"""

import collections
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from hush_engine.data.names_database import get_names_database  # noqa: E402

DATA = ROOT / "tests/data"


def main():
    used = {str(s["id"]) for s in json.loads((DATA / "kaggle_golden_1000.json").read_text())["samples"]}
    counts = collections.Counter()
    for row in json.loads((DATA / "pii-detection-removal-from-educational-data/train.json").read_text()):
        if str(row["document"]) not in used and all(label == "O" for label in row["labels"]):
            counts.update(set(re.findall(r"(?<![\w@./\-])[a-z]{3,}(?![\w@])", row["full_text"])))
    names = get_names_database()
    words = sorted(w for w, n in counts.items() if n >= 8 and not names.is_name(w.title()))
    (ROOT / "hush_engine/data/common_words.txt").write_text("\n".join(words) + "\n")
    print(len(words), "words")


if __name__ == "__main__":
    main()
