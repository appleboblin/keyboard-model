from __future__ import annotations

import itertools

import pytest

from keyboard_model.train import BatchPrefetcher


def test_batches_come_out_in_the_order_they_were_built():
    counter = itertools.count()
    prefetcher = BatchPrefetcher(lambda: next(counter))
    try:
        assert [prefetcher.next() for _ in range(20)] == list(range(20))
    finally:
        prefetcher.close()


def test_a_failure_while_building_reaches_the_training_loop():
    def broken():
        raise ValueError("bad example")

    prefetcher = BatchPrefetcher(broken)
    with pytest.raises(RuntimeError) as caught:
        prefetcher.next()
    assert isinstance(caught.value.__cause__, ValueError)
    prefetcher.close()
