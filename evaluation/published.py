"""Work out the published numbers again, from the counts of every document.

    python -m evaluation.published

`results/1.16.0.csv.gz` has one line per document and system: the document's id in the public data set (Gretel's `uid`, Nemotron-PII's `uid`), how many
private values it has and how many of them still show something, its letters that are not private and how many of those are covered, and the false
alarms. No text and no value is in it. The brackets are 95% intervals from drawing the documents again 1,000 times.
"""

import csv
import gzip
import random
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

FILE = Path(__file__).parent / "results" / "1.16.0.csv.gz"
Row = Tuple[int, int, int, int, int]        # values, missed, ordinary, covered, alarms


def load(path=FILE) -> Dict[str, Dict[str, Dict[Tuple[str, str], Row]]]:
    """test -> system -> (source, uid) -> counts"""
    out: dict = defaultdict(lambda: defaultdict(dict))
    with gzip.open(path, "rt", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            out[r["test"]][r["system"]][r["source"], r["uid"]] = tuple(int(r[k]) for k in ("values", "missed", "ordinary", "covered", "alarms"))
    return out


def showing(rows: List[Row]) -> float:
    """Of the documents that have something private in them."""
    return 100 * sum(r[1] > 0 for r in rows) / sum(r[0] > 0 for r in rows)


def hidden(rows: List[Row]) -> float:
    return 100 * (1 - sum(r[1] for r in rows) / sum(r[0] for r in rows))


def ordinary(rows: List[Row]) -> float:
    return 100 * sum(r[3] for r in rows) / sum(r[2] for r in rows)


def alarms(rows: List[Row]) -> float:
    return sum(r[4] for r in rows) / len(rows)


def interval(rows: List[Row], score, times=1000, seed=2) -> Tuple[float, float]:
    r = random.Random(seed)
    drawn = sorted(score(r.choices(rows, k=len(rows))) for _ in range(times))
    return drawn[times // 40], drawn[times - times // 40 - 1]


def main():
    for test, systems in load().items():
        sources = sorted({source for rows in systems.values() for source, _ in rows})
        for source in ([*sources, "all"] if len(sources) > 1 else sources):
            print(f"\n{test}, {source}")
            for name, counts in systems.items():
                rows = [v for (s, _), v in counts.items() if source in (s, "all")]
                parts = [f"{label} {f(rows):.2f} ({a:.2f} to {b:.2f})" for label, f in (("showing %", showing), ("values hidden %", hidden), ("ordinary covered %", ordinary), ("alarms", alarms))
                         for a, b in [interval(rows, f)]]
                print(f"  {name:20}{len(rows):5}  " + "  ".join(parts))


if __name__ == "__main__":
    main()
