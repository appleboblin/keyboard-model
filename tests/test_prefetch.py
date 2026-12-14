from __future__ import annotations

import itertools
import time

import pytest

from keyboard_model.train import BatchPrefetcher, ProcessPrefetcher, fork_available

FORK_ONLY = pytest.mark.skipif(
    not fork_available(), reason="multiprocessing fork is not available"
)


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


@FORK_ONLY
def test_process_batches_come_out_in_the_order_they_were_built():
    counter = itertools.count()
    prefetcher = ProcessPrefetcher(lambda: next(counter))
    try:
        assert [prefetcher.next() for _ in range(20)] == list(range(20))
    finally:
        prefetcher.close()


@FORK_ONLY
def test_a_process_failure_reaches_the_training_loop():
    def broken():
        raise ValueError("bad example")

    prefetcher = ProcessPrefetcher(broken)
    with pytest.raises(RuntimeError, match="bad example"):
        prefetcher.next()
    prefetcher.close(check=False)


@FORK_ONLY
def test_a_process_failure_the_loop_never_reached_still_fails_the_run():
    prefetcher = ProcessPrefetcher(_fails_after_filling_the_queue())
    time.sleep(0.5)
    with pytest.raises(RuntimeError, match="bad example"):
        prefetcher.close()


@FORK_ONLY
def test_closing_a_process_prefetcher_never_leaves_it_stuck():
    prefetcher = ProcessPrefetcher(_fails_after_filling_the_queue())
    time.sleep(0.5)
    started = time.monotonic()
    prefetcher.close(check=False)
    assert time.monotonic() - started < 2
    assert not prefetcher._process.is_alive()
