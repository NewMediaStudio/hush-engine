from evaluation.limits_trial import WAYS, chosen


def showing(*counts, of=99):
    return [[i < c for i in range(of)] for c in counts]


def test_the_smallest_move_that_keeps_the_promise():
    # (documents + 1) / (99 + 1): 4 showing counts as 5%
    assert chosen(showing(9, 6, 4, 2), 0.05) == 2
    assert chosen(showing(9, 6, 5, 2), 0.05) == 3
    assert chosen(showing(9, 6, 5, 5), 0.05) is None


def test_a_move_counts_as_bad_as_the_worst_larger_one():
    # Hiding more can show something again, and then the smaller move promises nothing either
    assert chosen(showing(9, 2, 7, 2), 0.05) == 3


def test_ways_to_add_up_doubts():
    assert WAYS["highest"]([-3, -1]) == -1 and WAYS["highest"]([]) == -99
    assert WAYS["sum"]([0, 0]) == 1 and WAYS["sum"]([-9]) < WAYS["sum"]([-9, 2])
