# SPDX-License-Identifier: Apache-2.0
"""The dual (two copies, one an I/O die) region layout the mono kernels poll on."""

import pytest

from aklr.plugins.sglang.monokernels.common.plan import (
    NUMA_PAGE,
    NUMA_RUN,
    dual_fits,
    dual_layout,
    dual_word,
)


def test_a_region_takes_twice_its_bytes_rounded_to_runs():
    table, area = dual_layout([("a", 100), ("b", NUMA_RUN + 1)])
    assert table == (("a", 0, 0), ("b", 2 * NUMA_RUN, 0))
    assert area == 2 * NUMA_RUN + 4 * NUMA_RUN


def test_a_region_starts_from_the_area_and_never_crosses_a_page():
    big = NUMA_PAGE // 2 - NUMA_RUN  # two copies: a page less one pair of runs
    table, area = dual_layout([("a", big), ("b", big)], start=4 * NUMA_PAGE)
    assert [(name, at - 4 * NUMA_PAGE, page) for name, at, page in table] == [
        ("a", 0, 0),
        ("b", NUMA_PAGE, 1),
    ]
    assert area == NUMA_PAGE + 2 * big


def test_a_region_whose_copies_outgrow_a_page_does_not_fit():
    assert dual_fits(NUMA_PAGE // 2)
    assert not dual_fits(NUMA_PAGE // 2 + 1)


@pytest.mark.parametrize("word", [0, 1, 2047, 2048, 2049, 4095, 4096])
def test_copy_0_runs_lie_at_every_other_run(word):
    run = NUMA_RUN // 4
    assert dual_word(word) == (word // run) * 2 * run + word % run


def test_the_two_copies_of_a_word_are_one_run_apart():
    for word in (0, 5, 2047, 2048, 6000):
        assert dual_word(word) + NUMA_RUN // 4 - dual_word(word) == NUMA_RUN // 4
    # copy 0's words of one run stay contiguous: a vector access inside a run is whole
    assert [dual_word(w) for w in range(4)] == [0, 1, 2, 3]
