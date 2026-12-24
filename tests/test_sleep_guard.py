"""sleep_guard is reference-counted so parallel jobs can't re-enable sleep early."""

from __future__ import annotations

import pytest

from backend import sleep_guard


@pytest.fixture(autouse=True)
def reset_and_record(monkeypatch):
    calls = []

    class FakeKernel:
        @staticmethod
        def SetThreadExecutionState(flags):
            calls.append(flags)

    class FakeWindll:
        kernel32 = FakeKernel

    monkeypatch.setattr(sleep_guard.ctypes, "windll", FakeWindll, raising=False)
    sleep_guard._active = 0
    yield calls
    sleep_guard._active = 0


def test_sleep_is_allowed_only_after_the_last_job_ends(reset_and_record):
    calls = reset_and_record
    sleep_guard.prevent_sleep()
    sleep_guard.prevent_sleep()
    sleep_guard.prevent_sleep()
    assert sleep_guard.active_count() == 3

    sleep_guard.allow_sleep()
    sleep_guard.allow_sleep()
    assert sleep_guard.active_count() == 1
    assert sleep_guard.ES_CONTINUOUS not in calls  # sleep never re-enabled yet

    sleep_guard.allow_sleep()
    assert sleep_guard.active_count() == 0
    assert calls[-1] == sleep_guard.ES_CONTINUOUS  # now it is


def test_extra_allow_does_not_go_negative(reset_and_record):
    sleep_guard.allow_sleep()
    assert sleep_guard.active_count() == 0
