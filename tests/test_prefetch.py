from __future__ import annotations

import itertools
import os
import signal
import subprocess
import sys
import textwrap
import time
from pathlib import Path

import pytest

from keyboard_model.train import BatchPrefetcher, ProcessPrefetcher, fork_available

ROOT = Path(__file__).resolve().parents[1]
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


def _prefetch_child_is_alive(pid: int) -> bool:
    """Whether the process is still there, ignoring a reaped zombie."""
    try:
        state = Path(f"/proc/{pid}/stat").read_text(encoding="ascii").split()[2]
    except FileNotFoundError:
        return False
    return state != "Z"


def _wait_until_gone(pid: int, seconds: float) -> bool:
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        if not _prefetch_child_is_alive(pid):
            return True
        time.sleep(0.05)
    return not _prefetch_child_is_alive(pid)


@FORK_ONLY
def test_sigterm_does_not_leave_the_prefetch_child_running():
    """A builder whose parent is killed must notice it has been orphaned.

    The child is started in a helper process with no signal handler: SIGTERM
    kills that process outright, so only the builder's own parent check can
    stop it.
    """
    script = textwrap.dedent(
        """
        import time

        from keyboard_model.train import ProcessPrefetcher

        def make():
            time.sleep(0.01)
            return 0

        prefetcher = ProcessPrefetcher(make)
        print(prefetcher._process.pid, flush=True)
        while True:
            time.sleep(1)
        """
    )
    environment = dict(os.environ)
    environment["PYTHONPATH"] = os.pathsep.join(
        [str(ROOT), environment.get("PYTHONPATH", "")]
    )
    parent = subprocess.Popen(
        [sys.executable, "-c", script],
        stdout=subprocess.PIPE,
        text=True,
        env=environment,
    )
    child: int | None = None
    try:
        assert parent.stdout is not None
        child = int(parent.stdout.readline())
        assert _prefetch_child_is_alive(child), "the builder did not start"
        parent.send_signal(signal.SIGTERM)
        parent.wait(timeout=5)
        if not _wait_until_gone(child, 5):
            pytest.fail("the prefetch child outlived the SIGTERMed parent")
    finally:
        if parent.poll() is None:
            parent.kill()
            parent.wait(timeout=5)
        assert parent.stdout is not None
        parent.stdout.close()
        if child is not None and _prefetch_child_is_alive(child):
            os.kill(child, signal.SIGKILL)
            _wait_until_gone(child, 2)
