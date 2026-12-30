"""Fail when the engine hides less, or flags more, than the last release:

    python -m evaluation.gate

The limits sit a little above the current scores, because Apple's name finder
differs between macOS versions. Lower them when the engine gets better. Raising
one means shipping a leak: say why in the commit.
"""

import sys

from .__main__ import GOLDEN, ROOT
from .documents import golden, stressed, synthetic
from .runner import evaluate
from .scoring import summarize

# Documents with a leak, and false alarms per document
LIMITS = {
    "dev": (0.02, 0.70),
    "test": (0.09, 0.50),
    "capitals": (0.09, 0.90),
    "wrapped-lines": (0.02, 0.70),
    "hard-spaces": (0.02, 0.70),
    "curly-marks": (0.02, 0.70),
    "lower-case": (0.04, 0.60),
}
# The set tests/benchmark_accuracy.py --golden uses. Not in git, so it counts only on a computer that has it
GOLDEN_FILE = ROOT / "tests/data" / GOLDEN["golden-synthetic"]
if GOLDEN_FILE.exists():
    LIMITS["golden-synthetic"] = (0.02, 0.03)


def documents(name):
    if name in ("dev", "test"):
        return synthetic(name)
    if name == "golden-synthetic":
        return golden(GOLDEN_FILE)[:400]
    return [stressed(d, name) for d in synthetic("dev", 4)]


def main(workers=3):
    sets = {name: documents(name) for name in LIMITS}
    scores, _ = evaluate([d for docs in sets.values() for d in docs], workers)
    failed, at = False, 0
    for name, (most_leaks, most_alarms) in LIMITS.items():
        result = summarize(scores[at:at + len(sets[name])])
        at += len(sets[name])
        leaks, alarms = result["documents_with_a_leak"], result["false_alarms_per_document"]
        ok = leaks <= most_leaks and alarms <= most_alarms
        failed |= not ok
        print(f"{'ok  ' if ok else 'FAIL'} {name:14s} leaks {leaks:6.1%} (limit {most_leaks:.0%})   "
              f"false alarms {alarms:.2f} (limit {most_alarms:.2f})")
    return int(failed)


if __name__ == "__main__":
    sys.exit(main())
