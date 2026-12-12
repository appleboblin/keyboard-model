from __future__ import annotations

import itertools
import time

import pytest

from keyboard_model.train import BatchPrefetcher


def test_batches_come_out_in_the_order_they_were_built():
    counter = itertools.count()
    prefetcher = BatchPrefetcher(lambda: next(counter))
    try:
        assert [prefetcher.next() for _ in range(20)] == list(range(20))
    finally:
        prefetcher.close()


def test_a_failure_while_building_reaches_the_training_loop_as_itself():
    def broken():
        raise ValueError("bad example")

    prefetcher = BatchPrefetcher(broken)
    with pytest.raises(ValueError, match="bad example"):
        prefetcher.next()
    prefetcher.close(check=False)


def _fails_after_filling_the_queue():
    counter = itertools.count()

    def make():
        value = next(counter)
        if value >= 2:  # the queue holds 2, so this fails with it full
            raise ValueError("bad example")
        return value

    return make


def test_a_failure_the_loop_never_reached_still_fails_the_run():
    prefetcher = BatchPrefetcher(_fails_after_filling_the_queue())
    time.sleep(0.3)
    with pytest.raises(ValueError, match="bad example"):
        prefetcher.close()


def test_closing_never_leaves_the_thread_stuck():
    prefetcher = BatchPrefetcher(_fails_after_filling_the_queue())
    time.sleep(0.3)
    started = time.monotonic()
    prefetcher.close(check=False)
    assert time.monotonic() - started < 2
    assert not prefetcher._thread.is_alive()
