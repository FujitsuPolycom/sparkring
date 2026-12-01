"""Tests for local process locks, typed LockBusy contention, and bounded timeout waiting."""
import threading
import time

import pytest

from runtime.common import process_lock


def test_lock_busy_subclasses_value_error_and_preserves_message(tmp_path):
    lock = tmp_path / "operation.lock"
    assert issubclass(process_lock.LockBusy, ValueError)
    with process_lock.hold(lock):
        with pytest.raises(process_lock.LockBusy, match="Another operation is active") as raised:
            with process_lock.hold(lock):
                pass
    assert isinstance(raised.value, ValueError)
    assert raised.value.path == lock


def test_timeout_zero_fails_immediately_with_lock_busy(tmp_path):
    lock = tmp_path / "operation.lock"
    with process_lock.hold(lock):
        started = time.monotonic()
        with pytest.raises(process_lock.LockBusy) as raised:
            with process_lock.hold(lock, timeout=0):
                pass
        assert time.monotonic() - started < 0.5
        assert raised.value.path == lock


def test_negative_timeout_raises_plain_value_error(tmp_path):
    lock = tmp_path / "operation.lock"
    with pytest.raises(ValueError, match="non-negative") as raised:
        with process_lock.hold(lock, timeout=-0.1):
            pass
    assert not isinstance(raised.value, process_lock.LockBusy)


def test_timeout_acquires_lock_once_holder_releases(tmp_path):
    lock = tmp_path / "recovery.lock"
    acquired = threading.Event()
    release = threading.Event()

    def holder():
        with process_lock.hold(lock):
            acquired.set()
            release.wait(timeout=5.0)

    thread = threading.Thread(target=holder, daemon=True)
    thread.start()
    try:
        assert acquired.wait(timeout=2.0)
        timer = threading.Timer(0.03, release.set)
        timer.start()
        try:
            started = time.monotonic()
            with process_lock.hold(lock, timeout=2.0):
                elapsed = time.monotonic() - started
            assert elapsed < 1.0
        finally:
            timer.cancel()
    finally:
        release.set()
        thread.join(timeout=2.0)


def test_timeout_raises_lock_busy_when_holder_does_not_release(tmp_path):
    lock = tmp_path / "recovery.lock"
    with process_lock.hold(lock):
        started = time.monotonic()
        with pytest.raises(process_lock.LockBusy) as raised:
            with process_lock.hold(lock, timeout=0.06):
                pass
        elapsed = time.monotonic() - started
    assert elapsed >= 0.05
    assert raised.value.path == lock


def test_symlink_lock_path_raises_plain_value_error_not_lock_busy(tmp_path):
    target = tmp_path / "real.lock"
    target.write_text("", encoding="utf-8")
    link = tmp_path / "link.lock"
    try:
        link.symlink_to(target)
    except OSError:
        pytest.skip("symlinks unavailable in this environment")
    with pytest.raises(ValueError, match="symlink") as raised:
        with process_lock.hold(link):
            pass
    assert not isinstance(raised.value, process_lock.LockBusy)
