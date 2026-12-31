"""Reads the token classifiers in models/lgbm and gives the answers LightGBM gives.

LightGBM trains them (tools/train_lgbm_ner.py) but is not used here: it brings its own
OpenMP, and with torch's in the same process the Privacy Filter never answered (#16).
"""

import functools
import math
import re
from pathlib import Path

import numpy as np

NUMERIC_SPLIT = 2       # a number, compared with <=, and no special branch for missing values
ROWS_AT_ONCE = 4096


class TreeModel:
    """A binary LightGBM model with numeric splits. Anything else is refused, not guessed at."""

    def __init__(self, path):
        head, *trees = Path(path).read_text(encoding="utf-8").split("\nend of trees")[0].split("\nTree=")
        settings = _fields(head)
        sigmoid = re.fullmatch(r"binary sigmoid:(\S+)", settings.get("objective", ""))
        if not (sigmoid and trees and settings.get("num_class") == settings.get("num_tree_per_iteration") == "1") or "average_output" in head.split("\n"):
            raise ValueError(f"{Path(path).name} is not a binary LightGBM model")
        if len(trees) != len(settings["tree_sizes"].split()):
            raise ValueError(f"{Path(path).name} is not complete")
        self._sigmoid, self._features = float(sigmoid[1]), int(settings["max_feature_idx"]) + 1

        # All trees in one list of nodes. A leaf leads to itself, so rows that arrive early stay there
        feature, threshold, left, right, value, self._roots = [], [], [], [], [], []
        for text in trees:
            tree = _fields(text)
            leaves = [float(v) for v in tree["leaf_value"].split()]
            splits, first = len(leaves) - 1, len(feature)
            if tree.get("num_cat") != "0" or tree.get("is_linear", "0") != "0" or set(tree.get("decision_type", "").split()) - {str(NUMERIC_SPLIT)}:
                raise ValueError(f"{Path(path).name} has a kind of split that is not supported")
            leaf_nodes = range(first + splits, first + splits + len(leaves))
            self._roots.append(first)
            feature += [int(v) for v in tree.get("split_feature", "").split()] + [0] * len(leaves)
            threshold += [float(v) for v in tree.get("threshold", "").split()] + [0.0] * len(leaves)
            for side, name in ((left, "left_child"), (right, "right_child")):
                # A child under zero is a leaf: -1 is the first
                side += [first + c if c >= 0 else leaf_nodes[-c - 1] for c in map(int, tree.get(name, "").split())]
                side += leaf_nodes
            value += [0.0] * splits + leaves
            if not len(feature) == len(threshold) == len(left) == len(right) == len(value):
                raise ValueError(f"{Path(path).name} is damaged")
        self._roots, self._feature, self._threshold = np.array(self._roots), np.array(feature), np.array(threshold)
        self._next, self._value = np.array([right, left]), np.array(value)      # [is it <= the threshold, node]

    def predict(self, rows):
        """The probability for each row."""
        rows = np.asarray(rows, dtype=np.float64)
        if rows.ndim != 2 or rows.shape[1] != self._features:
            raise ValueError(f"Expected rows of {self._features} features, got {rows.shape}")
        rows = np.where(np.isnan(rows), 0.0, rows)      # as LightGBM does for these splits
        return np.array([p for i in range(0, len(rows), ROWS_AT_ONCE) for p in self._predict(rows[i:i + ROWS_AT_ONCE])], dtype=np.float64)

    def _predict(self, rows):
        at = np.repeat(self._roots[:, None], len(rows), axis=1)     # the node of each tree, for each row
        row = np.arange(len(rows))
        while True:
            to = self._next[(rows[row, self._feature[at]] <= self._threshold[at]).astype(np.intp), at]
            if np.array_equal(to, at):
                break
            at = to
        # One tree after the other, and math.exp: the rounding is then LightGBM's too
        totals = np.add.accumulate(self._value[at], axis=0)[-1]
        return [1.0 / (1.0 + math.exp(-self._sigmoid * total)) for total in totals.tolist()]


def _fields(text):
    return dict(line.split("=", 1) for line in text.split("\n") if "=" in line)


@functools.lru_cache(maxsize=None)
def load_model(path):
    """The model in a file. It is read once and shared, as predicting does not change it."""
    return TreeModel(path)
