"""Harder English texts: chats, call notes, forms without layout, logs, scans, lists. All invented.

    python -m evaluation.harder [--misses] [--kind last] [--save FILE] [--compare FILE]

The texts were written before looking at how the engine does on them. Each file in `practice_docs` has a half
for reading ("read") and one for counting ("check"), with ordinary text beside them. `--misses` shows what stays
readable in the "read" half, and what is hidden there in ordinary text. It never shows the "check" half.
"""

import argparse
import json
import re
from collections import Counter
from pathlib import Path

from hush_engine.detectors import PIIDetector

FOLDER = Path(__file__).parent / "practice_docs"
_MARK = re.compile(r"\[\[([a-z]+):(.*?)\]\]", re.DOTALL)


def texts(name, half):
    """[(text, [(start, end, kind)])]"""
    raw = (FOLDER / f"{name}_{half}.txt").read_text(encoding="utf-8")
    if "documents" in name:
        parts = [p.strip("\n") for p in raw.split("\n=====\n")[1:]]
    else:
        parts = [line.replace("\\n", "\n") for line in raw.split("\n") if line and not line.startswith("# ")]
    out = []
    for part in parts:
        text, spans, last = "", [], 0
        for m in _MARK.finditer(part):
            text += part[last:m.start()]
            spans.append((len(text), len(text) + len(m[2]), m[1]))
            text, last = text + m[2], m.end()
        out.append((text + part[last:], spans))
    return out


def hidden(detector, text):
    covered = bytearray(len(text))
    for e in detector.analyze_text(text):
        covered[e.start:e.end] = b"\1" * (e.end - e.start)
    return covered


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--misses", action="store_true")
    p.add_argument("--kind")
    p.add_argument("--save")
    p.add_argument("--compare")
    args = p.parse_args()
    detector, now = PIIDetector(), {}
    for half in ("read", "check"):
        for name in ("harder_lines", "harder_documents", "harder_ordinary", "harder_plain_documents"):
            rows, bad, kinds = texts(name, half), 0, Counter()
            for text, spans in rows:
                covered = hidden(detector, text)
                if spans:
                    left = [(a, b, k) for a, b, k in spans if any(text[i].isalnum() and not covered[i] for i in range(a, b))]
                    kinds.update({k for *_, k in left})
                else:
                    left = [(m.start(), m.end(), "needless") for m in re.finditer("\1+", covered.decode("latin-1"))]
                bad += bool(left)
                if args.misses and half == "read":
                    for a, b, k in left:
                        if args.kind in (None, k):
                            shown = "".join("█" if covered[i] and spans else c for i, c in enumerate(text[a:b], a))
                            print(f"{k:9s} {text[max(0, a - 40):a]}[[{shown}]]{text[b:b + 30]}".replace("\n", "⏎"))
            now[f"{name} {half}"] = [bad, len(rows), dict(kinds.most_common())]
    before = json.loads(Path(args.compare).read_text()) if args.compare else now
    for key, (bad, total, kinds) in now.items():
        print(f"{key:32s} {before[key][0]:3d} -> {bad:3d} of {total}   {'' if 'plain' in key or 'ordinary' in key else kinds}")
    if args.save:
        Path(args.save).write_text(json.dumps(now))


if __name__ == "__main__":
    main()
