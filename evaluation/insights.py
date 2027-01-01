"""Why private values leak and ordinary text gets covered, in about 40 lines:

    python -m evaluation.insights --split dev          # runs the engine and traces every step
    python -m evaluation.insights --docs practice.jsonl --goals goals.json
    python -m evaluation.insights --saved before.json  # counts only, a saved run has no trace
    python -m evaluation.insights --history            # trends in tests/benchmark_history

Values are never printed, only their shapes: letters become A or a, digits 9.
Documents from `test`, and check halves of practice files, count in the totals
and nowhere else.
"""

import argparse
import copy
import json
import os
import re
import statistics
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Dict, List, Tuple

from . import runner
from .documents import STRESS, held_back
from .scoring import LOWER_IS_BETTER, METRICS, DocScore, by_type, score_document, summarize

HISTORY = Path(__file__).parent.parent / "tests/benchmark_history"


def mask(text: str, width: int = 34) -> str:
    """The shape of a text. Nothing of the value itself is left."""
    out = "".join("9" if c.isdigit() else "A" if c.isupper() else "a" if c.isalpha() else
                  "/" if c == "\n" else c if c.isascii() and c.isprintable() else "·" for c in text)
    return out if len(out) <= width else out[:width - 2] + ".."


def kind_of(text: str) -> str:
    """What ordinary text looks like, for grouping false alarms."""
    words = re.findall(r"[^\W\d_]+", text)
    if not words:
        return "number"
    if re.search(r"://|www\.|\w\.(com|org|net|edu)\b", text):
        return "web address"
    if re.search(r"\d", text):
        return "words with a number" if " " in text.strip() else "code"
    size = "one word" if len(words) == 1 else "several words"
    if all(w.isupper() for w in words):
        return f"{size}, CAPITALS"
    if words[0][0].isupper():
        return f"{size}, Capitalised" if all(w[0].isupper() for w in words) else "phrase, part Capitalised"
    return f"{size}, lower case"


def shortfall(seen: List[bool]) -> str:
    """Which part of a half-hidden value is still readable."""
    if all(seen):
        return "all of it"
    return "both ends" if seen[0] and seen[-1] else "start" if seen[0] else "end" if seen[-1] else "middle"


@dataclass
class Trace:
    """What one document taught us. Holds shapes, never values."""
    score: DocScore
    misses: List[Tuple[str, str, str]] = field(default_factory=list)              # type, cause, shape
    alarms: List[Tuple[str, str, str, str, int]] = field(default_factory=list)    # type, detector, kind, shape, characters
    overreach: List[Tuple[str, str, str, str, int]] = field(default_factory=list)


def _source(e, raw=()) -> str:
    """The detector and pattern behind a detection. Presidio keeps the pattern on its own results only."""
    meta = e.recognition_metadata or {}
    name = str(meta.get("detection_source") or meta.get("recognizer_name") or "").replace("Recognizer", "")
    pattern = e.pattern_name
    if not pattern and name:
        same = [r for r in raw if r.entity_type.removeprefix("US_") == e.entity_type and r.start < e.end and e.start < r.end]
        best = max(same, key=lambda r: (min(r.end, e.end) - max(r.start, e.start), r.score), default=None)
        pattern = getattr(getattr(best, "analysis_explanation", None), "pattern_name", None)
    return ":".join(dict.fromkeys(str(p) for p in (name, pattern) if p)) or "labelled field"


def _filter_line(original, entity, others, text) -> str:
    """The rule in _filter_false_positives that drops this entity."""
    code = getattr(original, "__func__", original).__code__
    source = Path(code.co_filename).read_text().splitlines()
    loop = next((n for n in range(code.co_firstlineno, len(source))
                 if source[n - 1].strip() == "for entity in entities:"), None)
    lines, headers = [], 0

    def local(frame, event, arg):
        nonlocal headers
        if event == "line" and headers < 2:
            if frame.f_lineno == loop:
                headers += 1
            elif headers:
                lines.append(frame.f_lineno)
        return local

    before = sys.gettrace()
    sys.settrace(lambda frame, event, arg: local if frame.f_code is code else None)
    try:
        original([copy.copy(entity)] + [copy.copy(o) for o in others], text)
    finally:
        sys.settrace(before)
    if not lines or source[lines[-1] - 1].strip() != "continue":
        return "filter"
    at = lines[-1]
    note = next((source[n - 1].strip("# ") for n in range(at, max(at - 40, 0), -1)
                 if source[n - 1].strip().startswith("#")), "")
    return f"filter line {at} ({note[:48].strip()})"


class Tracer:
    """Records what each step of analyze_text let through, without changing it."""

    METHODS = {"_resolve_nhs_phone_conflicts": ("word denylist", "NHS or phone conflict"),
               "_filter_false_positives": ("name trimming", "filter"),
               "_deduplicate_entities": ("type switched off", "duplicate removal"),
               "_validate_entities": (None, "format check")}

    def __init__(self, detector):
        from hush_engine.detectors import pii_detector as module
        self.module, self.detector = module, detector
        self.steps, self.filter_input, self.raw = [], [], None
        self.original_filter = detector._filter_false_positives
        for name, labels in self.METHODS.items():
            setattr(detector, name, self._method(getattr(detector, name), *labels))
        certain = detector._certain_matches

        def certain_matches(text, entities):
            self._note("evidence elsewhere in the document", entities)
            found = certain(text, entities)
            self._note(None, [*entities, *(self._as_entity(m, text) for m in found)])
            return found
        detector._certain_matches = certain_matches
        verify = getattr(module, "filter_with_heuristics", None)
        if verify:
            module.filter_with_heuristics = lambda entities, text: self._note("heuristic verifier", verify(entities, text))
        analyze = detector.analyzer.analyze

        def analyzed(*args, **kwargs):
            results = analyze(*args, **kwargs)
            if self.raw is None:
                self.raw = results
                self._note(None, [self._as_entity(r, kwargs["text"]) for r in results])
            return results
        detector.analyzer.analyze = analyzed

    def _as_entity(self, m, text):
        return self.module.PIIEntity(m.entity_type, text[m.start:m.end], m.start, m.end, m.score, getattr(m, "kind", None),
                                     None, getattr(m, "recognition_metadata", None))

    def _note(self, step, entities):
        """Remember copies: later steps move the ends of the same objects."""
        self.steps.append((step, [copy.copy(e) for e in entities]))
        return entities

    def _method(self, original, before, after):
        def wrapped(entities, *args, **kwargs):
            self._note(before, entities)
            if after == "filter":
                self.filter_input = self.steps[-1][1]
            return self._note(after, original(entities, *args, **kwargs))
        return wrapped

    def run(self, doc) -> Trace:
        self.steps, self.raw, self.filter_input = [], None, []
        final = self.detector.analyze_text(doc.text)
        trace = Trace(score_document(doc, [(e.start, e.end, e.entity_type) for e in final]))
        if held_back(doc.id):
            trace.score = replace(trace.score, missed=[])
            return trace
        normal, offsets = doc.text, None
        if self.module.TEXT_NORMALIZER_AVAILABLE:
            normal, offsets = self.module.normalize_with_offsets(doc.text)

        def place(e):
            return offsets.to_original(e.start, e.end) if offsets is not None else (e.start, e.end)
        steps = [(step, [(*place(e), e) for e in entities]) for step, entities in self.steps]
        steps.append(("confidence threshold", [(e.start, e.end, e) for e in final]))
        hidden = bytearray(len(doc.text))
        for e in final:
            hidden[e.start:e.end] = b"\1" * (e.end - e.start)
        for s, e, kind in doc.spans:
            chars = [i for i in range(s, e) if doc.text[i].isalnum()]
            if any(not hidden[i] for i in chars):
                trace.misses.append((kind, self._cause(chars, hidden, steps, normal), mask(doc.text[s:e])))
        self._needless(doc, final, self.raw or [], trace)
        return trace

    def _cause(self, chars, hidden, steps, normal) -> str:
        """The reason that explains most of what is readable."""
        lost, never = Counter(), 0
        for i in chars:
            if hidden[i]:
                continue
            last = max((n for n, (_, es) in enumerate(steps) if any(a <= i < b for a, b, _ in es)), default=None)
            if last is None:
                never += 1
            else:
                best = max(range(len(steps[last][1])), key=lambda k: (steps[last][1][k][0] <= i < steps[last][1][k][1],
                                                                       steps[last][1][k][2].confidence))
                lost[last, best] += 1
        if never:
            if never == len(chars):
                return "no detector proposed it"
            return f"span too short, {shortfall([not hidden[i] for i in chars])} readable" + (
                " (longer guess removed)" if lost else "")
        (last, best), _ = lost.most_common(1)[0]
        entity = steps[last][1][best][2]
        # A step without a name only adds, so the removal happened at the next named one
        step = next(s for s, _ in steps[last + 1:] if s)
        if step == "filter":
            same = (entity.start, entity.end, entity.entity_type)
            step = _filter_line(self.original_filter, entity,
                                [e for e in self.filter_input if (e.start, e.end, e.entity_type) != same], normal)
        elif step == "confidence threshold":
            step += f" ({entity.confidence:.1f})"
        return f"{entity.entity_type} removed by {step}"

    @staticmethod
    def _needless(doc, final, raw, trace):
        gold = bytearray(len(doc.text))
        for s, e, _ in doc.spans:
            gold[s:e] = b"\1" * (e - s)
        unique = list({(e.start, e.end, e.entity_type): e for e in final}.values())
        cover = Counter(i for a, b in {(e.start, e.end) for e in final} for i in range(a, b))
        for e in unique:
            extra = [i for i in range(e.start, e.end) if not gold[i] and doc.text[i].isalnum()]
            alone = sum(cover[i] == 1 for i in extra)
            if not any(gold[e.start:e.end]):
                text = doc.text[e.start:e.end]
                trace.alarms.append((e.entity_type, _source(e, raw), kind_of(text), mask(text), alone))
            elif extra:
                first = next(i for i in range(e.start, e.end) if gold[i])
                part = "".join(" " if gold[i] else doc.text[i] for i in range(e.start, e.end)).strip()
                trace.overreach.append((e.entity_type, _source(e, raw), "before the value" if extra[0] < first else "after the value",
                                        mask(part), alone))


_tracer = None


def _start(without):
    global _tracer
    runner._start(False, without, None)
    _tracer = Tracer(runner._detector)


def _run(doc):
    return _tracer.run(doc)


def trace_documents(docs, workers=3, without=()) -> List[Trace]:
    return runner.in_workers(docs, _run, _start, workers, (tuple(without),))


def _grouped(items):
    """key -> [count, documents, letters, two different shapes]"""
    out: Dict[tuple, list] = defaultdict(lambda: [0, set(), 0, []])
    for doc, key, shape, chars in items:
        row = out[key]
        row[0] += 1
        row[1].add(doc)
        row[2] += chars
        if shape not in row[3] and len(row[3]) < 2:
            row[3].append(shape)
    return out


def totals(scores: List[DocScore]) -> str:
    s = summarize(scores)
    return (f"{len(scores)} documents: {s['documents_with_a_leak']:.1%} leak, {s['values_hidden']:.1%} of values hidden, "
            f"{s['false_alarms_per_document']:.2f} false alarms each, {s['over_redaction']:.1%} of ordinary text covered")


def goal_lines(scores: List[DocScore], goals: Dict[str, float]) -> List[str]:
    """Reached or not, for value types and for the metrics in scoring.py."""
    kinds, overall, out = by_type(scores), summarize(scores), []
    for name, goal in goals.items():
        if name in METRICS:
            now, less = overall[name], name in LOWER_IS_BETTER
        elif name in kinds:
            now, less = kinds[name][1] / kinds[name][0], False
        else:
            out.append(f"  {name}: none in these documents")
            continue
        reached = now <= goal if less else now >= goal
        show = "{:.2f}" if name.startswith("false") else "{:.1%}"
        out.append(f"  {'reached    ' if reached else 'NOT reached'} {name} {show.format(now)} (goal {show.format(goal)})")
    return out


def _types(scores: List[DocScore]) -> List[str]:
    part = Counter(kind for s in scores for kind, left in s.missed if "█" in left)
    rows, fine = [], []
    for kind, (total, ok) in by_type(scores).items():
        if ok == total:
            fine.append(f"{kind} {total}")
        else:
            rows.append((total - ok, f"  {kind:16s}{ok:6d}{part[kind]:8d}{total - ok - part[kind]:11d}"))
    out = [f"  {'':16s}{'hidden':>6s}{'partly':>8s}{'untouched':>11s}"] if rows else []
    rows.sort(key=lambda r: -r[0])
    out += [r for _, r in rows[:8]]
    if len(rows) > 8:
        out.append(f"  and {len(rows) - 8} more types with misses")
    if fine:
        line = "  All hidden: " + ", ".join(fine)
        out.append(line if len(line) < 170 else line[:165] + " ...")
    return out


def _halves(scores: List[DocScore], goals: Dict[str, float]):
    """Totals of what is held back, and the documents that may be looked at."""
    closed = [s for s in scores if held_back(s.id)]
    out = [f"Held back, totals only. {totals(closed)}", *goal_lines(closed, goals)] if closed else []
    scores = [s for s in scores if not held_back(s.id)]
    return out + ([totals(scores), *goal_lines(scores, goals), *_types(scores)] if scores else []), scores


def report(traces: List[Trace], top: int = 7, goals: Dict[str, float] = {}) -> List[str]:
    out, scores = _halves([t.score for t in traces], goals)
    traces = [t for t in traces if not held_back(t.score.id)]
    misses = _grouped((t.score.id, (kind, cause), shape, 0) for t in traces for kind, cause, shape in t.misses)
    fixes = Counter()
    for t in traces:
        causes = {(kind, cause) for kind, cause, _ in t.misses}
        if len(causes) == 1:
            fixes[causes.pop()] += 1
    if misses:
        out.append(f"\nCauses of misses ({len(misses)}). First number: documents that stop leaking if this alone is fixed")
        for key, (n, _, _, shapes) in sorted(misses.items(), key=lambda x: (-fixes[x[0]], -x[1][0]))[:top]:
            out.append(f"  {fixes[key]:4d}  {n:4d} values  {key[0]}: {key[1]}   {' | '.join(shapes)}")
    for title, name, most in (("False alarms", "alarms", top), ("Right detections that reach too far", "overreach", max(3, top - 3))):
        rows = _grouped((t.score.id, x[:3], x[3], x[4]) for t in traces for x in getattr(t, name))
        if rows:
            out.append(f"\n{title} ({sum(r[0] for r in rows.values())}, {len(rows)} causes). Letters: covered by nothing else")
            for key, (n, docs, chars, shapes) in sorted(rows.items(), key=lambda x: (-len(x[1][1]), -x[1][2]))[:most]:
                out.append(f"  {n:4d} in {len(docs):3d} docs {chars:5d} letters  {key[0]} by {key[1][:44]}, {key[2]}   {' | '.join(shapes)}")
    return out


def saved(path: Path, goals: Dict[str, float] = {}) -> List[str]:
    out, scores = _halves([DocScore(**s) for s in json.loads(path.read_text())["scores"]], goals)
    groups = _grouped((s.id, (kind, "untouched" if "█" not in left else
                              shortfall([c != "█" for c in left if c == "█" or c.isalnum()]) + " readable"),
                       "".join(c if c == "█" else mask(c) for c in left)[:34], 0) for s in scores for kind, left in s.missed)
    if groups:
        out.append("\nWhat stayed readable (run with --split or --docs for the causes)")
        out += [f"  {n:4d} values in {len(docs):3d} docs  {key[0]}: {key[1]}   {' | '.join(shapes)}"
                for key, (n, docs, _, shapes) in sorted(groups.items(), key=lambda x: -len(x[1][1]))[:12]]
    wrong = {k: t - ok for k, (t, ok) in by_type(scores, "found").items() if t > ok}
    if wrong:
        out.append("False alarms by engine type: " + ", ".join(f"{k} {n}" for k, n in sorted(wrong.items(), key=lambda x: -x[1])[:10]))
    return out


# ---- The archive -------------------------------------------------------------

def load_history(folder: Path = HISTORY) -> List[dict]:
    runs = {}
    for path in sorted(folder.glob("benchmark_history*.json")):
        for r in json.loads(path.read_text()).get("runs", []):
            # Language models were scored through the same file. They are not this engine
            if not str(r.get("engine_version", "")).startswith("LLM") and r.get("csv_recall_by_type"):
                runs[r["timestamp"]] = r
    return [runs[k] for k in sorted(runs)]


def comparable(runs: List[dict]) -> List[List[dict]]:
    """Runs on the same documents: same set and size, and as many values of every type."""
    groups = defaultdict(list)
    for r in runs:
        groups[r.get("dataset"), r["samples"], r["sets"],
               tuple(sorted((k, v["total"]) for k, v in r["csv_recall_by_type"].items()))].append(r)
    return [g for g in groups.values() if len(g) > 1]


def history(runs: List[dict], top: int = 7) -> List[str]:
    groups = comparable(runs)
    if not groups:
        return [f"{len(runs)} runs, none on the same documents as another"]
    out = [f"{len(runs)} engine runs from {runs[0]['timestamp'][:10]} to {runs[-1]['timestamp'][:10]}. {sum(map(len, groups))} can be "
           f"compared, in {len(groups)} groups with the same documents.",
           "Recall here accepts partial matches, so it is higher than in `python -m evaluation`.",
           f"  {'':15s}{'runs':>5s}{'worst':>7s}{'median':>8s}{'best':>6s}{'last':>6s}   first to last run, same documents"]
    by_kind, drops = defaultdict(list), []
    for g in groups:
        for kind, first in g[0]["csv_recall_by_type"].items():
            if first["total"] < 20:
                continue
            series = [(r, r["csv_recall_by_type"][kind]) for r in g]
            by_kind[kind].append(series)
            for n, ((r0, a), (r1, b)) in enumerate(zip(series, series[1:])):
                if a["tp"] - b["tp"] >= 5:
                    back = any(v["tp"] >= a["tp"] for _, v in series[n + 2:])
                    drops.append((a["tp"] - b["tp"], kind, a, b, r0, r1, back))
    rows = []
    for kind, every in by_kind.items():
        recalls = [v["recall"] for s in every for _, v in s]
        middle = statistics.median(recalls)
        last = max((s[-1] for s in every), key=lambda x: x[0]["timestamp"])[1]["recall"]
        change = sum(s[-1][1]["tp"] - s[0][1]["tp"] for s in every) / sum(s[0][1]["total"] for s in every)
        always = sum(v["tp"] < v["total"] for s in every for _, v in s) / len(recalls)
        rows.append((middle, always, kind, f"  {kind:15s}{len(recalls):5d}{min(recalls):7.0%}{middle:8.0%}"
                     f"{max(recalls):6.0%}{last:6.0%}   {100 * change:+.1f} points"))
    rows.sort()
    out += [r[-1] for r in rows[:18]]
    stuck = [f"{kind} ({1 - m:.0%})" for m, always, kind, _ in rows if always >= 0.95][:10]
    out.append("\nMissed something in nearly every run (usual share missed): " + (", ".join(stuck) or "none"))
    out.append("\nLargest drops between two neighbouring runs on the same documents")
    for lost, kind, a, b, r0, r1, back in sorted(drops, key=lambda d: -d[0])[:top]:
        v0, v1 = r0["engine_version"], r1["engine_version"]
        out.append(f"  {r1['timestamp'][:16].replace('T', ' ')}  {v0 if v0 == v1 else f'{v0} to {v1}'}  {kind} {a['recall']:.0%} to {b['recall']:.0%}, "
                   f"{lost} values, {'won back later' if back else 'not won back in a later run of the group'}")
    return out


def main():
    from .__main__ import SPLITS, load
    ap = argparse.ArgumentParser(prog="python -m evaluation.insights", description=__doc__.splitlines()[0])
    what = ap.add_mutually_exclusive_group()
    what.add_argument("--split", choices=SPLITS, default="dev")
    what.add_argument("--docs", type=Path, help="practice documents, see evaluation/README.md")
    what.add_argument("--saved", type=Path, help="a file written by python -m evaluation --save")
    what.add_argument("--history", action="store_true", help="trends in the benchmark archive")
    ap.add_argument("--goals", type=Path, help='JSON such as {"ADDRESS": 0.85, "false_alarms_per_document": 0.7}')
    ap.add_argument("--stress", choices=sorted(STRESS))
    ap.add_argument("--per-template", type=int, default=12)
    ap.add_argument("--limit", type=int, default=150)
    ap.add_argument("--workers", type=int, default=min(3, os.cpu_count() or 1))
    ap.add_argument("--top", type=int, default=7, help="causes to list")
    args = ap.parse_args()
    goals = json.loads(args.goals.read_text()) if args.goals else {}
    if args.history:
        lines = history(load_history(), args.top)
    elif args.saved:
        lines = saved(args.saved, goals)
    else:
        lines = report(trace_documents(load(args), args.workers), args.top, goals)
    print("\n".join(lines))


if __name__ == "__main__":
    main()
