"""The tables of the learned models, small on disk and as whole numbers from -127 to 127 in memory.

Most of a table says little: some rows were hardly met in training, and some columns never matter. So the file
keeps coarser steps for rows that are met less often, and leaves out rows and columns that are not used. `tools/pack_models.py`
decides which. A table is then an ordinary array again, and the models read it as before. Files with the whole
table in them load too.
"""

import numpy as np

PARTS = ("group", "step", "levels")


def pack_table(table: np.ndarray, group: np.ndarray, step: np.ndarray) -> dict:
    """`group` [row]: 0 leaves the row out, so that it reads as zeros, k uses the steps of `step[k - 1]` [group, column]."""
    table, step = table.astype(np.float32), np.asarray(step, np.float32)
    levels = [np.clip(np.rint(table[group == k + 1] / s), -127, 127).astype(np.int8).T.ravel() for k, s in enumerate(step)]
    return {"group": group.astype(np.uint8), "step": step, "levels": np.concatenate(levels)}


def unpack_table(group: np.ndarray, step: np.ndarray, levels: np.ndarray) -> np.ndarray:
    """[row, column], the same on every computer."""
    table, at = np.zeros((len(group), step.shape[1]), np.int8), 0
    for k, s in enumerate(step):
        rows = np.flatnonzero(group == k + 1)
        part = levels[at:at + len(rows) * len(s)].reshape(len(s), len(rows))
        at += part.size
        # One table of 255 answers for each column is much quicker than to multiply and round every value
        answers = np.clip(np.rint(np.arange(-128, 128, dtype=np.float32)[:, None] * s), -127, 127).astype(np.int8)
        whole = np.empty((len(rows), len(s)), np.int8)
        for c, column in enumerate(part):
            whole[:, c] = answers[column.astype(np.int16) + 128, c]
        table[rows] = whole
    if at != len(levels) or group.max(initial=0) > len(step):
        raise ValueError("the table is not whole")
    return table


def read_table(parts: dict, name: str) -> np.ndarray:
    """Takes the table out of `parts`, packed or whole."""
    if name in parts:
        return parts.pop(name)
    return unpack_table(*(parts.pop(f"{name}.{p}") for p in PARTS))
