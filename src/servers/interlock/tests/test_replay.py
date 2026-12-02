"""Semantics of the simulated interlock, checked against the recorded fixtures."""

import pytest

from servers.interlock.main import ScanStep, replay_scans


def test_idle_without_commands():
    result = replay_scans([ScanStep()])
    assert (result.state, result.motorRunning, result.alarm) == ("idle", False, False)


def test_start_then_stop():
    result = replay_scans([ScanStep(command="start"), ScanStep(command="stop")])
    assert (result.state, result.motorRunning, result.alarm) == ("idle", False, False)


def test_fault_latches_and_drops_start():
    """A start issued while latched must not be read as recovery."""
    result = replay_scans([
        ScanStep(command="start"),
        ScanStep(fault=True),
        ScanStep(command="start"),
    ])
    assert (result.state, result.motorRunning, result.alarm) == ("faulted", False, True)


def test_reset_then_start_recovers():
    result = replay_scans([
        ScanStep(command="start"),
        ScanStep(fault=True),
        ScanStep(command="reset"),
        ScanStep(command="start"),
    ])
    assert (result.state, result.motorRunning, result.alarm) == ("running", True, False)


def test_reset_with_fresh_fault_in_same_scan_stays_faulted():
    result = replay_scans([ScanStep(fault=True), ScanStep(command="reset", fault=True)])
    assert (result.state, result.motorRunning, result.alarm) == ("faulted", False, True)


def test_command_before_fault_in_same_scan():
    result = replay_scans([ScanStep(command="start", fault=True)])
    assert (result.state, result.motorRunning, result.alarm) == ("faulted", False, True)


def test_stop_does_not_clear_latch():
    result = replay_scans([ScanStep(fault=True), ScanStep(command="stop")])
    assert result.state == "faulted"


@pytest.mark.parametrize("steps", [[], [ScanStep()] * 65])
def test_rejects_empty_or_oversized_sequences(steps):
    with pytest.raises(ValueError):
        replay_scans(steps)
