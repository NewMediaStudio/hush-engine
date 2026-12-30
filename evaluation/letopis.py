"""Compare the engine with the optional Letopis model, alone and together:

    python -m evaluation.letopis [--model FOLDER] --split test [--stress lower-case]

`python -m hush_engine.offline letopis` downloads the model. Nothing here does.
"""

import argparse
import os
import time

from . import __main__ as cli
from .documents import STRESS, golden, kaggle, stressed, synthetic
from .scoring import by_type, paired_change, score_document, summarize


def main():
    ap = argparse.ArgumentParser(prog="python -m evaluation.letopis")
    ap.add_argument("--model", help="folder, if it is not in the Hugging Face cache")
    ap.add_argument("--split", choices=["dev", "test", "kaggle", *cli.GOLDEN], default="dev")
    ap.add_argument("--stress", choices=sorted(STRESS))
    ap.add_argument("--limit", type=int, default=150)
    args = ap.parse_args()
    docs = (kaggle(cli.KAGGLE, args.limit) if args.split == "kaggle" else golden(cli.ROOT / "tests/data" / cli.GOLDEN[args.split])[:args.limit]
            if args.split in cli.GOLDEN else synthetic(args.split))
    if args.stress:
        docs = [stressed(d, args.stress) for d in docs]

    from hush_engine.detection_config import get_config
    from hush_engine.detectors import PIIDetector, letopis
    if args.model:
        os.environ["HUSH_LETOPIS_MODEL"] = args.model
    if not letopis.available():
        raise SystemExit("The model is not on this computer.")
    engine, switches = PIIDetector(), get_config().config["enabled_integrations"]
    ours, theirs, option, took = [], [], [], []
    for d in docs:
        switches["letopis"] = False
        ours.append([(e.start, e.end, e.entity_type) for e in engine.analyze_text(d.text)])
        began = time.perf_counter()
        theirs.append([(m.start, m.end, m.entity_type) for m in letopis.find_with_letopis(d.text)])
        took.append(time.perf_counter() - began)
        switches["letopis"] = True
        option.append([(e.start, e.end, e.entity_type) for e in engine.analyze_text(d.text)])
    systems = {"engine": ours, "Letopis": theirs, "engine with option": option}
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
