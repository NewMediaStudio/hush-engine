"""Evaluate the engine:  python -m evaluation --split dev

Runs with a clean HOME, so personal settings in ~/.hush neither change the
result nor get changed by it.
"""

import argparse
import json
import os
import sys
from dataclasses import asdict, replace
from pathlib import Path

from hush_engine.detection_config import VERSION

from .documents import (
    STRESS,
    filters,
    fingerprint,
    golden,
    held_back,
    kaggle,
    kaggle_clean,
    practice,
    stressed,
    synthetic,
)
from .practice import PRACTICE, generated
from .practice_ids import SPLITS as ID_SPLITS
from .practice_ids import practice_ids
from .practice_ids_2 import SPLITS as ID_SPLITS_2
from .practice_ids_2 import practice_ids_2
from .practice_ids_3 import SPLITS as ID_SPLITS_3
from .practice_ids_3 import practice_ids_3
from .practice_ids_4 import SPLITS as ID_SPLITS_4
from .practice_ids_4 import practice_ids_4
from .practice_languages import LANGUAGES, languages
from .practice_places import PLACES, places
from .practice_scripts import SCRIPTS, scripts
from .practice_surnames import SURNAMES, surnames
from .practice_world import WORLD, world
from .runner import COMPONENTS, evaluate
from .scoring import LOWER_IS_BETTER, METRICS, DocScore, by_type, paired_change, summarize

ROOT = Path(__file__).parent.parent
KAGGLE = ROOT / "tests/data/pii-detection-removal-from-educational-data/train.json"
GOLDEN = {"golden-synthetic": "synthetic_golden.json", "golden-kaggle": "kaggle_golden_1000.json"}


SPLITS = ["dev", "test", "kaggle", "kaggle-clean", "filters", *GOLDEN, *PRACTICE, *ID_SPLITS, *ID_SPLITS_2, *ID_SPLITS_3, *ID_SPLITS_4, *PLACES, *SURNAMES, *WORLD, *SCRIPTS, *LANGUAGES]


def load(args):
    """The documents that --split or --docs, --limit, --per-template and --stress ask for."""
    if args.docs:
        docs = practice(args.docs)
    elif args.split == "kaggle":
        docs = kaggle(KAGGLE, args.limit)
    elif args.split == "kaggle-clean":
        docs = kaggle_clean(KAGGLE, min(args.limit, 100))
    elif args.split == "filters":
        docs = filters()
    elif args.split in PRACTICE:
        docs = generated(args.split, args.per_template)
    elif args.split in SURNAMES:
        docs = surnames(args.split, args.per_template)
    elif args.split in WORLD:
        docs = world(args.split)
    elif args.split in LANGUAGES:
        docs = languages(args.split)
    elif args.split in SCRIPTS:
        docs = scripts(args.split)
    elif args.split in PLACES:
        docs = places(args.split, args.per_template)
    elif args.split in ID_SPLITS:
        docs = practice_ids(args.split)
    elif args.split in ID_SPLITS_4:
        docs = practice_ids_4(args.split)
    elif args.split in ID_SPLITS_3:
        docs = practice_ids_3(args.split)
    elif args.split in ID_SPLITS_2:
        docs = practice_ids_2(args.split)
    elif args.split in GOLDEN:
        docs = golden(ROOT / "tests/data" / GOLDEN[args.split])
    else:
        docs = synthetic(args.split, args.per_template)
    return [stressed(d, args.stress) for d in docs] if args.stress else docs


def main():
    ap = argparse.ArgumentParser(prog="python -m evaluation", description=__doc__.splitlines()[0])
    ap.add_argument("--split", choices=SPLITS, default="dev")
    ap.add_argument("--docs", type=Path, help="your own practice documents instead of a split")
    ap.add_argument("--per-template", type=int, default=12)
    ap.add_argument("--limit", type=int, default=150, help="documents to sample from kaggle")
    ap.add_argument("--workers", type=int, default=min(6, max(1, (os.cpu_count() or 2) // 2)))
    ap.add_argument("--save", type=Path, help="write scores for a later --compare")
    ap.add_argument("--compare", type=Path, help="scores saved from an earlier run on the same documents")
    ap.add_argument("--misses", type=int, default=0, help="print this many missed values (dev only)")
    ap.add_argument("--without", action="append", default=[], choices=sorted(COMPONENTS), help="run as if this were not installed")
    ap.add_argument("--no-nltagger", action="append_const", dest="without", const="nltagger", help="same as --without nltagger")
    ap.add_argument("--models", type=Path, help="folder with a newly trained name model, to compare with the one in use")
    ap.add_argument("--stress", choices=sorted(STRESS), help="change how every document is written")
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()
    if args.misses and (args.split == "test" or args.split.endswith("-check")):
        ap.error(f"{args.split} failures stay hidden so nobody tunes on them; use --split dev or the first half")

    docs = load(args)
    scores, speed = evaluate(docs, args.workers, args.verbose, args.without, args.models)

    # Neither printed nor saved, so nobody tunes on them
    scores = [replace(s, missed=[]) if held_back(s.id) else s for s in scores]

    print(f"\n{args.docs.stem if args.docs else args.split}, engine {VERSION}{''.join(f', no {c}' for c in args.without)}{f', {args.stress}' if args.stress else ''}: {len(docs)} documents, fingerprint {fingerprint(docs)}, "
          f"median {speed['median_ms']:.0f} ms, p95 {speed['p95_ms']:.0f} ms")
    for name, value in summarize(scores).items():
        print(f"  {name:28s} {value:.2f}" if name.startswith("false") else f"  {name:28s} {value:6.1%}")
    print("\n  Fully hidden, by type")
    for kind, (total, ok) in by_type(scores).items():
        print(f"    {kind:14s} {ok:4d}/{total:<4d} {ok / total:5.0%}")
    print("\n  Detections that touch private text, by engine type")
    for kind, (total, ok) in by_type(scores, "found").items():
        print(f"    {kind:22s} {ok:4d}/{total:<4d} {ok / total:5.0%}")
    if args.misses:
        print("\n  Missed (█ = hidden)")
        for kind, left in [m for s in scores for m in s.missed][:: max(1, sum(len(s.missed) for s in scores) // args.misses)]:
            print(f"    {kind:12s} {left!r}")
    if args.save:
        args.save.write_text(json.dumps({"fingerprint": fingerprint(docs), "scores": [asdict(s) for s in scores]}))
    if args.compare:
        old = json.loads(args.compare.read_text())
        if old["fingerprint"] != fingerprint(docs):
            sys.exit("The saved scores come from different documents")
        before = [DocScore(**s) for s in old["scores"]]
        print("\n  Change from saved run (95% interval)")
        for name in METRICS:
            d, lo, hi = paired_change(before, scores, name)
            sign = -1 if name in LOWER_IS_BETTER else 1
            verdict = "better" if min(sign * lo, sign * hi) > 0 else "worse" if max(sign * lo, sign * hi) < 0 else "unclear"
            print(f"    {name:28s} {d:+.3f}  [{lo:+.3f}, {hi:+.3f}]  {verdict}")


if __name__ == "__main__":
    main()
