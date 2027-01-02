#!/usr/bin/env python3
"""Make the files of the learned models small: hush_engine/detectors/packed_table.py says how.

    python tools/pack_models.py TRAIN.jsonl WHOLE PACKED [--documents 99999] [--words 1] [--page 0.025]

WHOLE is a folder with weights.npz as tools/train_word_model.py wrote it, and page.npz from `page_reader.pack`. PACKED is
the folder for the small files. TRAIN.jsonl is the file the models learned from. It is read only to count
how often each row is met and which mixtures answer: a row that is met four times less often gets steps that are a
quarter coarser, a row that is never met and a mixture that never answers are left out. --words and --page are the
steps of the rows met most. --pages PAGES ... packs the page reader alone, from the pages it was trained on. The same files and settings give the same packed tables. Nothing is downloaded or sent.
"""

import argparse
import itertools
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from hush_engine.detectors.packed_table import pack_table, unpack_table  # noqa: E402
from hush_engine.detectors.page_reader import HALF, ROWS, describe_page  # noqa: E402
from hush_engine.detectors.word_model import BITS, KINDS, WordModel, describe  # noqa: E402

GROUPS, RARER, COARSER = 6, 4.0, 4.0 ** 0.15
NEVER = 5e-4            # a mixture that answers to fewer words than this is left out


def groups(count):
    """1 for the rows met most, one more for every four times rarer, 0 for never."""
    top = np.quantile(count[count > 0], 0.99)
    rarer = np.floor(np.log(top / np.clip(count, top * RARER ** -GROUPS, top)) / np.log(RARER) + 1e-9).astype(int)
    return np.where(count > 0, np.minimum(rarer, GROUPS - 1) + 1, 0)


def steps(first):
    return first[None] * COARSER ** np.arange(GROUPS)[:, None]


def look(lines, model):
    """How often each row of the two tables is met, and the share of words each mixture answers to."""
    words, pages, answers, seen = np.zeros(1 << BITS, np.int64), np.zeros(ROWS, np.int64), 0, 0
    for line in lines:
        text = json.loads(line)["text"]
        page = describe(text)
        if page.places:
            words += np.bincount(page.rows.ravel(), minlength=len(words))
            pages += np.bincount((describe_page(text, page.places).astype(np.int64) + HALF).ravel(), minlength=len(pages))
            seen += len(page.places)
            answers = answers + (model.parts(page)[1] > 0).sum(0)
    return words, pages, answers / seen


def count_pages(folder, words=1 << 20):
    """How often each row is met in the pages the reader was trained on."""
    rows, count = np.memmap(folder / "words", np.uint16, "r").reshape(-1, len(HALF)), np.zeros(ROWS, np.int64)
    for a in range(0, len(rows), words):
        count += np.bincount((rows[a:a + words].astype(np.int64) + HALF).ravel(), minlength=ROWS)
    return count


def pack_words(path, model, count, answers, step):
    kinds, live = len(KINDS) + 1, np.flatnonzero(answers >= NEVER)
    # What a mistake of one in a column does to the scores: as much as the mixture counts, when it answers
    weight = np.sqrt((model.mix[live].astype(float) ** 2).sum(1) * answers[live]) / model.times
    table = model.rows[:, np.r_[:kinds, kinds + live]]
    small = pack_table(table, groups(count), steps(step / np.r_[np.ones(kinds), weight]))
    np.savez_compressed(path, **{f"rows.{k}": v for k, v in small.items()}, live=live.astype(np.uint8), mix=model.mix.astype(np.int32),
                        start=model.start.astype(np.int32), times=model.times, scale=np.float32(model.scale))
    return table, unpack_table(**small)


def pack_page(path, source, count, step):
    with np.load(source) as f:
        p = {k: f[k] for k in f.files}
    table, scale = p.pop("rows.weight"), p["rows.scale"]
    weight = np.sqrt((p["into.weight"].astype(float) ** 2).sum(0))
    small = pack_table(table, groups(count), steps(step * np.median(weight) / weight / scale))
    np.savez_compressed(path, **{f"rows.weight.{k}": v for k, v in small.items()}, **p)
    return table, unpack_table(**small)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("train", type=Path)
    ap.add_argument("whole", type=Path)
    ap.add_argument("packed", type=Path)
    ap.add_argument("--documents", type=int, default=99999)
    ap.add_argument("--words", type=float, default=1.0)
    ap.add_argument("--page", type=float, default=0.025)
    ap.add_argument("--pages", type=Path, nargs="+", help="pack only the page reader, and count its rows in these folders of tools/prepare_page_reader.py")
    args = ap.parse_args()
    model = WordModel(args.whole / "weights.npz")
    if args.packed.resolve() == args.whole.resolve():
        ap.error("keep the whole files: PACKED has to be another folder")
    args.packed.mkdir(parents=True, exist_ok=True)
    if args.pages:
        pages = sum(count_pages(folder) for folder in args.pages)
        return tell(args.packed, {"page": pack_page(args.packed / "page.npz", args.whole / "page.npz", pages, args.page)})
    with open(args.train, encoding="utf-8") as f:
        words, pages, answers = look(itertools.islice(f, args.documents), model)
    tell(args.packed, {"weights": pack_words(args.packed / "weights.npz", model, words, answers, args.words),
            "page": pack_page(args.packed / "page.npz", args.whole / "page.npz", pages, args.page)})


def tell(packed, done):
    for n, (before, after) in done.items():
        lost = ((before.astype(float) - after) ** 2).sum() / (before.astype(float) ** 2).sum()
        print(f"{n}: {(packed / f'{n}.npz').stat().st_size / 1e6:.2f} MB, {after.shape[1]} columns, {(~after.any(1)).mean():.0%} of the rows empty, {lost:.1%} of the squares lost")


if __name__ == "__main__":
    main()
