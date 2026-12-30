"""Training must not be scored on examples it has seen."""

import pytest

np = pytest.importorskip("numpy")
pytest.importorskip("lightgbm")
pytest.importorskip("faker")

from tools.train_lgbm_ner import (  # noqa: E402
    SyntheticDataGenerator,
    choose_threshold,
    create_training_data,
    group_of,
    split_by_group,
)


def test_a_name_is_only_on_one_side_of_a_split():
    X, y, groups = create_training_data("PERSON", 300, 300, SyntheticDataGenerator(1))
    parts = split_by_group(groups, 1)
    assert len(X) == len(y) == len(groups) == sum(map(len, parts))
    seen = [set(groups[p]) for p in parts]
    assert all(not a & b for i, a in enumerate(seen) for b in seen[i + 1:])
    assert all(len(p) for p in parts)


def test_the_same_name_in_two_sentences_is_one_group():
    assert group_of("Call Maria Lopez.", [(5, 16, "PERSON")]) == group_of("MARIA LOPEZ left", [(0, 11, "PERSON")])


def test_the_threshold_with_the_best_balance_wins():
    assert choose_threshold(np.array([0.2, 0.45, 0.65, 0.9]), np.array([0, 0, 1, 1])) == 0.5
