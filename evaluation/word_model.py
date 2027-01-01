"""Score the engine on a file of labelled documents from outside this repository:

    python -m evaluation.word_model DOCS.jsonl [--part check] [--without-model] [--without-cuts] [--save OUT] [--compare OUT]

One document per line: {"text": ..., "spans": [[start, end, label], ...]}, with the labels of
Nemotron-PII. It prints totals only, never a value from the documents.
"""

import argparse
import collections
import json
import multiprocessing as mp
import os
import time
from pathlib import Path

# What the learned model looks for (detectors/word_model.py)
OWN = set("""first_name last_name name street_address address customer_id employee_id medical_record_number health_plan_beneficiary_number
certificate_license_number unique_identifier unique_id biometric_identifier device_identifier license_plate vehicle_identifier account_number
tax_id national_id ssn user_name password api_key pin""".split())
# What the engine does not set out to hide
OTHER = set("""occupation education_level language employment_status company_name country race_ethnicity religious_belief political_view sexuality
blood_type gender age""".split())


def _start(model, cuts=True):
    global _detector
    os.environ["HF_HUB_OFFLINE"] = "1"
    from hush_engine.detection_config import get_config
    from hush_engine.detectors import PIIDetector
    get_config().config["enabled_integrations"]["word_model"] = model
    get_config().config["enabled_integrations"]["word_model_cuts"] = cuts
    _detector = PIIDetector()
    _detector.analyze_text("My name is Ann Lee.")


def _find(text):
    began = time.perf_counter()
    return [(e.start, e.end, e.entity_type) for e in _detector.analyze_text(text)], time.perf_counter() - began


def find(docs, model=True, workers=2, cuts=True):
    with mp.get_context("spawn").Pool(workers, _start, (model, cuts)) as pool:
        return pool.map(_find, [d["text"] for d in docs], 20)


def score(docs, found, own=False):
    with_values = showing = alarms = over = other = 0
    types = collections.defaultdict(lambda: [0, 0])
    for d, spans in zip(docs, found):
        text, hidden, private = d["text"], bytearray(len(d["text"])), bytearray(len(d["text"]))
        for a, b, _ in spans:
            hidden[a:b] = b"\1" * (b - a)
        left = values = 0
        for a, b, label in d["spans"]:
            private[a:b] = b"\1" * (b - a)
            if label in OTHER or own and label not in OWN:
                continue
            ok = all(hidden[i] for i in range(a, b) if text[i].isalnum())
            types[label][0] += 1
            types[label][1] += ok
            values, left = values + 1, left + (not ok)
        with_values += values > 0
        showing += left > 0
        alarms += sum(not any(private[a:b]) for a, b, _ in {tuple(s) for s in spans})
        for i, c in enumerate(text):
            if c.isalnum() and not private[i]:
                other += 1
                over += hidden[i]
    total, ok = (sum(v[i] for v in types.values()) for i in (0, 1))
    return {"showing": showing / max(1, with_values), "covered": ok / max(1, total), "alarms": alarms / len(docs), "over": over / max(1, other), "types": dict(types)}


def main():
    ap = argparse.ArgumentParser(prog="python -m evaluation.word_model")
    ap.add_argument("docs", type=Path)
    ap.add_argument("--part")
    ap.add_argument("--without-model", action="store_true")
    ap.add_argument("--without-cuts", action="store_true", help="keep the weak guesses that the model would drop")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--save", type=Path)
    ap.add_argument("--compare", type=Path)
    args = ap.parse_args()
    docs = [json.loads(line) for line in args.docs.read_text(encoding="utf-8").splitlines()]
    done = find(docs, not args.without_model, args.workers, not args.without_cuts)
    if args.save:
        args.save.write_text(json.dumps(done))
    runs = ([json.loads(args.compare.read_text())] if args.compare else []) + [done]
    keep = [i for i, d in enumerate(docs) if not args.part or d.get("part") == args.part]
    took = [sorted(run[i][1] for i in keep)[len(keep) // 2] * 1000 for run in runs]
    print(f"{len(keep)} documents, median ms {' -> '.join(f'{t:.0f}' for t in took)}")
    for name, own in (("all", False), ("the model's types", True)):
        s = [score([docs[i] for i in keep], [run[i][0] for i in keep], own) for run in runs]
        print(f"{name:18s}" + " -> ".join("still showing {showing:.1%}, covered {covered:.2%}, false alarms {alarms:.3f}, needless {over:.2%}".format(**x) for x in s))
    print(", ".join(f"{k} " + ">".join(f"{x['types'][k][1] / x['types'][k][0]:.0%}" for x in s) for k in sorted(s[-1]["types"])))


if __name__ == "__main__":
    main()
