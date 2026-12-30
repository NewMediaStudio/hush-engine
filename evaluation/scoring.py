"""Scores that answer one question: what could a reader still see?

Each document is scored on its own. A private value counts as hidden only if
every letter and digit in it is covered by some detection. The label does not
matter for hiding, so it is reported separately.
"""

import random
from collections import defaultdict
from dataclasses import dataclass
from typing import Callable, Dict, List, Sequence, Tuple

from .documents import Document

Prediction = Tuple[int, int, str]


@dataclass
class DocScore:
    id: str
    cluster: str
    group: str
    private: Dict[str, List[int]]   # type -> [values, fully hidden]
    private_chars: int
    visible_chars: int
    other_chars: int                # letters and digits that are not private
    over_redacted: int
    false_alarms: int               # detections touching no private value
    missed: List[Tuple[str, str]]
    found: Dict[str, List[int]]     # engine type -> [detections, touching any private value]

    @property
    def leaks(self) -> bool:
        return any(total > hidden for total, hidden in self.private.values())


def score_document(doc: Document, predictions: Sequence[Prediction]) -> DocScore:
    n = len(doc.text)
    hidden, gold = bytearray(n), bytearray(n)
    for s, e, _ in predictions:
        hidden[max(0, s):min(n, e)] = b"\1" * max(0, min(n, e) - max(0, s))
    private, missed = defaultdict(lambda: [0, 0]), []
    for s, e, kind in doc.spans:
        gold[s:e] = b"\1" * (e - s)
        ok = all(hidden[i] for i in range(s, e) if doc.text[i].isalnum())
        private[kind][0] += 1
        private[kind][1] += ok
        if not ok:
            left = "".join(doc.text[i] if not hidden[i] else "█" for i in range(s, e))
            missed.append((kind, left))
    found = defaultdict(lambda: [0, 0])
    for s, e, kind in set(predictions):
        found[kind][0] += 1
        found[kind][1] += any(gold[s:e])
    alnum = [i for i, c in enumerate(doc.text) if c.isalnum()]
    return DocScore(
        doc.id, doc.cluster, doc.tags[0], dict(private),
        private_chars=sum(gold[i] for i in alnum),
        visible_chars=sum(gold[i] and not hidden[i] for i in alnum),
        other_chars=sum(not gold[i] for i in alnum),
        over_redacted=sum(hidden[i] and not gold[i] for i in alnum),
        false_alarms=sum(total - right for total, right in found.values()),
        missed=missed,
        found=dict(found),
    )


def _ratio(a, b):
    return a / b if b else 0.0


METRICS: Dict[str, Callable[[List[DocScore]], float]] = {
    # Share of documents with private data where at least one value is readable
    "documents_with_a_leak": lambda ds: _ratio(sum(d.leaks for d in ds), sum(bool(d.private) for d in ds)),
    # Share of private values that are fully hidden
    "values_hidden": lambda ds: _ratio(sum(h for d in ds for _, h in d.private.values()),
                                       sum(t for d in ds for t, _ in d.private.values())),
    # Share of private letters and digits still readable
    "characters_visible": lambda ds: _ratio(sum(d.visible_chars for d in ds), sum(d.private_chars for d in ds)),
    # Share of ordinary letters and digits hidden for no reason
    "over_redaction": lambda ds: _ratio(sum(d.over_redacted for d in ds), sum(d.other_chars for d in ds)),
    "false_alarms_per_document": lambda ds: _ratio(sum(d.false_alarms for d in ds), len(ds)),
}
LOWER_IS_BETTER = {"documents_with_a_leak", "characters_visible", "over_redaction", "false_alarms_per_document"}


def summarize(scores: List[DocScore]) -> Dict[str, float]:
    return {name: metric(scores) for name, metric in METRICS.items()}


def by_type(scores: List[DocScore], field: str = "private") -> Dict[str, Tuple[int, int]]:
    """Totals per type. `private` gives recall by gold type; `found` gives
    precision by engine type (a detection is right if it touches private text)."""
    out = defaultdict(lambda: [0, 0])
    for d in scores:
        for kind, (total, ok) in getattr(d, field).items():
            out[kind][0] += total
            out[kind][1] += ok
    return {k: tuple(v) for k, v in sorted(out.items())}


def paired_change(before: List[DocScore], after: List[DocScore], metric: str, rounds: int = 1000,
                  seed: int = 0) -> Tuple[float, float, float]:
    """Change in a metric with a 95% interval, on the same documents.

    Whole templates are resampled, not documents: twelve copies of a template
    are closer to one piece of evidence than to twelve.
    """
    a, b = {d.id: d for d in before}, {d.id: d for d in after}
    if a.keys() != b.keys():
        raise ValueError("Both runs must score the same documents")
    clusters = defaultdict(list)
    for d in before:
        clusters[d.cluster].append(d.id)
    names, f, rng = sorted(clusters), METRICS[metric], random.Random(seed)
    changes = []
    for _ in range(rounds):
        ids = [i for c in rng.choices(names, k=len(names)) for i in clusters[c]]
        changes.append(f([b[i] for i in ids]) - f([a[i] for i in ids]))
    changes.sort()
    return f(after) - f(before), changes[int(0.025 * rounds)], changes[int(0.975 * rounds) - 1]
