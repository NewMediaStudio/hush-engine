"""Builds hush_engine/data/rare_words.txt: English words that are in none of our other lists ("charcoal", "purple").

    python tools/rare_words.py TRAIN.jsonl [/usr/share/dict/web2]

`names_by_slot.py` takes a capitalized word that nobody knows for a name, so it has to know many words. A word counts if the
training texts of the word model (Nemotron-PII, CC BY 4.0, without our test and study sets) have it in lower case in at least
three documents outside every private value, the old public word list "web2" has it too (or eight documents do), and no name there holds it.
"""

import collections
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from hush_engine.data.names_database import get_names_database  # noqa: E402
from hush_engine.detectors.name_evidence import _name_words, _ordinary_words, work_words  # noqa: E402


def main():
    dictionary = set(Path(sys.argv[2] if len(sys.argv) > 2 else "/usr/share/dict/web2").read_text().split())
    used, named = collections.Counter(), set()
    with open(sys.argv[1], encoding="utf-8") as lines:
        for line in lines:
            d = json.loads(line)
            text, rest = d["text"], list(d["text"])
            for a, b, label, *_ in d["spans"]:
                rest[a:b] = "@" * (b - a)
                if label in ("first_name", "last_name"):
                    named.update(re.findall(r"[a-z]{3,}", text[a:b].lower()))
            used.update(set(re.findall(r"(?<![\w@./\-])[a-z]{3,}(?![\w@])", "".join(rest))))
    known, names = _ordinary_words() | work_words() | set(_name_words()), get_names_database()
    words = sorted(w for w, n in used.items() if n >= 3 and w not in named and w not in known and not names.is_name(w.capitalize())
                   and (n >= 8 or w in dictionary or any(w.endswith(e) and w[:-len(e)] + r in dictionary for e, r in (("s", ""), ("es", ""), ("ies", "y"), ("ed", ""), ("ed", "e"), ("ing", ""), ("ing", "e")))))
    (ROOT / "hush_engine/data/rare_words.txt").write_text("\n".join(words) + "\n")
    print(len(words), "words")


if __name__ == "__main__":
    main()
