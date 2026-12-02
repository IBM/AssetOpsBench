"""Deterministic motor-interlock replay for maintenance handoffs.

A packaged skid: a local interlock latches on fault and needs an explicit reset
before the drive can be energised again. A restart request issued while latched
is applied to a faulted controller and is dropped, so the command log is not
evidence that the motor is running.

The replay is a pure state machine over discrete scans. It has no device I/O,
no clock and no randomness: the same step list always produces the same frame.
"""

from __future__ import annotations

from typing import Literal, Optional

from mcp.server.fastmcp import FastMCP
from pydantic import BaseModel, Field

TICK_MS = 50
MAX_STEPS = 64

Command = Literal["start", "stop", "reset"]
State = Literal["idle", "running", "faulted"]

INSTRUCTIONS = (
    "Deterministic replay of a simulated motor interlock. Each scan is 50 ms. "
    "Commands are requests; only motorRunning and alarm are feedback. A latched "
    "fault drops start commands until an explicit reset clears it."
)

mcp = FastMCP("interlock", instructions=INSTRUCTIONS)


class ScanStep(BaseModel):
    """One scan of the recorded sequence.

    ``command`` is applied first, then ``fault`` latches in the same scan.
    """

    command: Optional[Command] = None
    fault: bool = False


class ReplayResult(BaseModel):
    """Final frame of the replay plus the number of scans executed."""

    state: State
    motorRunning: bool
    alarm: bool
    scans: int
    tickMs: int


def replay_scans(steps: list[ScanStep]) -> ReplayResult:
    """Replay the scans and return the final interlock state.

    Raises ``ValueError`` on an empty or over-long sequence rather than
    returning a silently truncated result.
    """

    if not steps:
        raise ValueError("steps must contain at least one scan")
    if len(steps) > MAX_STEPS:
        raise ValueError(f"steps must contain at most {MAX_STEPS} scans")

    state: State = "idle"
    for step in steps:
        # A latched fault ignores every command except an explicit reset.
        if step.command is not None and not (state == "faulted" and step.command != "reset"):
            if step.command == "start":
                state = "running"
            else:
                state = "idle"
        # The fault is applied after the command in the same scan.
        if step.fault:
            state = "faulted"

    return ReplayResult(
        state=state,
        motorRunning=state == "running",
        alarm=state == "faulted",
        scans=len(steps),
        tickMs=TICK_MS,
    )


@mcp.tool()
def replay(steps: list[ScanStep]) -> ReplayResult:
    """Replay a recorded scan sequence and return the final interlock state.

    Use this instead of inferring recovery from the last command: a start
    issued while the fault is latched never reaches the motor.
    """

    return replay_scans(steps)


def main() -> None:
    mcp.run()


if __name__ == "__main__":
    main()
