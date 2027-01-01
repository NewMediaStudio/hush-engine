"""Runs the engine over documents in worker processes."""

import multiprocessing as mp
import os
import sys
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor

from .scoring import score_document

_detector = None


# Making the import fail is what a computer without the component looks like
COMPONENTS = {"nltagger": "NaturalLanguage", "lightgbm": "hush_engine.detectors.tree_model"}


def _start(verbose, without, models):
    global _detector
    for component in without:
        sys.modules[COMPONENTS[component]] = None
    os.environ["HF_HUB_OFFLINE"] = "1"
    if not verbose:
        sys.stderr = open(os.devnull, "w")
        sys.stdout = open(os.devnull, "w")
    if models:
        from hush_engine.detectors import lgbm_ner
        lgbm_ner.DEFAULT_MODEL_DIR = models
    from hush_engine.detectors import PIIDetector
    _detector = PIIDetector()
    _detector.analyze_text("warm up")


def _run(doc):
    began = time.perf_counter()
    found = _detector.analyze_text(doc.text)
    took = time.perf_counter() - began
    return score_document(doc, [(e.start, e.end, e.entity_type) for e in found]), took


def in_workers(docs, run, start, workers, settings):
    """Run every document in worker processes that have a clean HOME."""
    real_home = os.environ.get("HOME")
    with tempfile.TemporaryDirectory(prefix="hush-eval-") as home:
        os.environ["HOME"] = home
        try:
            # Unlike multiprocessing.Pool, this raises if a worker cannot start
            with ProcessPoolExecutor(workers, mp.get_context("spawn"), start, settings) as pool:
                return list(pool.map(run, docs, chunksize=4))
        finally:
            if real_home is not None:
                os.environ["HOME"] = real_home


def evaluate(docs, workers=6, verbose=False, without=(), models=None):
    results = in_workers(docs, _run, _start, workers, (verbose, tuple(without), models))
    times = sorted(t for _, t in results)
    return [s for s, _ in results], {"median_ms": 1000 * times[len(times) // 2],
                                     "p95_ms": 1000 * times[int(len(times) * 0.95)]}
