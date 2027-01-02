"""The packed tables of the learned models give what the whole ones give. All numbers here are made up."""

import sys
from pathlib import Path

import numpy as np
import pytest

from hush_engine.detectors import word_model
from hush_engine.detectors.packed_table import pack_table, read_table, unpack_table
from hush_engine.detectors.page_reader import PageReader

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
import pack_models  # noqa: E402

KINDS = len(word_model.KINDS) + 1


@pytest.fixture
def table():
    r = np.random.default_rng(3)
    return np.clip(np.rint(r.normal(0, 25, (4096, KINDS + 3))), -127, 127).astype(np.int8)


def test_a_table_comes_back_within_half_a_step(table):
    group = np.random.default_rng(4).integers(0, 4, len(table))
    step = np.array([[1.0], [3.0], [8.0]]) * np.linspace(1, 1.5, table.shape[1])
    back = unpack_table(**pack_table(table, group, step))
    assert back.dtype == np.int8 and not back[group == 0].any()
    for k in (1, 2, 3):
        x, s = table[group == k].astype(np.float32), step[k - 1].astype(np.float32)
        assert np.array_equal(back[group == k], np.clip(np.rint(np.rint(x / s) * s), -127, 127))


def test_steps_of_one_lose_nothing(table):
    small = pack_table(table, np.ones(len(table)), np.ones((1, table.shape[1])))
    assert np.array_equal(unpack_table(**small), table)


def test_a_whole_table_is_read_as_it_is(table):
    parts = {"rows": table, "other": 1}
    assert read_table(parts, "rows") is table and parts == {"other": 1}


def test_a_cut_off_table_is_refused(table):
    small = pack_table(table, np.ones(len(table)), np.ones((1, table.shape[1])))
    with pytest.raises(ValueError):
        unpack_table(small["group"], small["step"], small["levels"][:-5])
    with pytest.raises(ValueError):
        unpack_table(small["group"] + 1, small["step"], small["levels"])


def test_whole_files_and_packed_ones_read_alike(tmp_path):
    """A file as training writes it still loads, and without its silent mixture it says the same."""
    r = np.random.default_rng(5)
    rows = np.clip(np.rint(r.normal(0, 9, (1 << word_model.BITS, KINDS + 3))), -127, 127).astype(np.int8)
    start = np.array([30, -99999, 20])      # the second mixture never answers
    rest = {"mix": r.integers(-200, 200, (3, KINDS)), "start": start, "times": 900, "scale": np.float32(9e4)}
    np.savez(tmp_path / "whole.npz", rows=rows, **rest)
    small = pack_table(rows[:, [*range(KINDS), KINDS, KINDS + 2]], np.ones(len(rows)), np.ones((1, KINDS + 2)))
    np.savez(tmp_path / "packed.npz", **{f"rows.{k}": v for k, v in small.items()}, live=np.array([0, 2], np.uint8), **rest)
    whole, packed = (word_model.WordModel(tmp_path / f"{n}.npz") for n in ("whole", "packed"))
    page = word_model.describe("Ms Oduya asked for order KT-20418 at 9 Harrow Lane.")
    assert packed.rows.shape[1] == KINDS + 2 and not whole.parts(page)[1][:, 1].any()
    for a, b in zip(whole.parts(page), packed.parts(page)):
        assert np.array_equal(a, b)


def test_the_tool_leaves_out_what_never_answers(tmp_path):
    r = np.random.default_rng(6)
    rows = np.clip(np.rint(r.normal(0, 9, (1 << word_model.BITS, KINDS + 3))), -127, 127).astype(np.int8)
    np.savez(tmp_path / "whole.npz", rows=rows, mix=np.full((3, KINDS), 900), start=np.zeros(3, int), times=900, scale=np.float32(9e4))
    count = np.ones(len(rows), np.int64)
    count[7] = 0
    before, after = pack_models.pack_words(tmp_path / "packed.npz", word_model.WordModel(tmp_path / "whole.npz"), count, np.array([0.5, 0, 0.5]), 3.0)
    packed = word_model.WordModel(tmp_path / "packed.npz")
    assert list(packed.live) == [0, 2] and np.array_equal(packed.rows, after) and not after[7].any()
    assert abs(before.astype(int) - after)[np.arange(len(rows)) != 7].max() <= 3


def test_rows_met_less_often_get_coarser_steps():
    count = np.array([0, 1, 100, 5000, 100000] + [100000] * 50)
    group = pack_models.groups(count)
    assert group[0] == 0 and list(group[1:5]) == sorted(group[1:5], reverse=True) and group[4] == 1
    assert (np.diff(pack_models.steps(np.ones(2)), axis=0) > 0).all()


def test_the_shipped_models_are_small_and_whole():
    files = {p.name: p.stat().st_size for p in word_model.FOLDER.glob("*.npz")}
    assert sum(files.values()) < 20e6, files
    page = PageReader(word_model.FOLDER / "page.npz")
    assert page.table.shape == (1 << 17, 96) and page.table.dtype == np.int8
    for name in ("weights", "half0", "half1"):
        model = word_model.WordModel(word_model.FOLDER / f"{name}.npz")
        assert model.rows.shape == (1 << word_model.BITS, KINDS + len(model.live)) and len(model.start) == len(model.mix) == 32
