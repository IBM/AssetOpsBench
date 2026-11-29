"""Every surface with a clock reports the cycle of a clocked answer. The standing read of the controller trusts the time of the
board, which every answer of a clocked call sets through the envelope that the surface's parse returns, so a surface whose clocked
calls come back without the cycle would leave the board at an older time and let a read stand on a stale board.

The test enumerates every subclass of Surface, the surface module of the AssetOpsBench framework imported so that its class is
registered, and feeds each a clocked answer at two cycles. A surface class without an answer fixture here fails with its name, so a
new surface cannot enter without one.
"""
import json

from CausalDiagnosis.agents.Causal_Diagnosis_Agent.situation_board.board import Board
from CausalDiagnosis.agents.Causal_Diagnosis_Agent.tool_surfaces import (
    RigSurface,
    Surface,
)
from CausalDiagnosis.frameworks.AssetOpsBench.agents.causal_diagnosis_agent_surface import (
    AobSurface,
)

CYCLES = (3, 7)  # two cycles of one episode, the later after the earlier; any two distinct cycles off the board's default serve
KIND, TOOL = "diagnose", "submit_diagnosis"  # a clocked call whose answer body carries no cycle of its own
BODY = {"prediction_id": "p1"}  # a made-up answer body, the same at both cycles, so only the cycle differs between the two answers
COUNTERS = {"steps_left": 9, "budget_left": 90}  # made-up counters, the same at both cycles


def rig_answer(cycle):
    """The answer of the rig's action server at a cycle: the envelope with the clock, the counters and the result."""
    return json.dumps({"time": cycle, **COUNTERS, "open_work_orders": [], "episode_over": False, "notifications": [], "result": BODY})


def aob_answer(cycle):
    """The answer of a server of AssetOpsBench on a clocked row at a cycle: the body and the receipt line of the metering layer."""
    return json.dumps(BODY) + "\n" + json.dumps({**COUNTERS, "cycle": cycle, "notifications": []})


ANSWERS = {RigSurface: rig_answer, AobSurface: aob_answer}  # surface class -> its clocked answer at a cycle


def surface_classes():
    """Every subclass of Surface that is defined once the surface modules are imported, subclasses of subclasses included."""
    found, todo = [], list(Surface.__subclasses__())
    while todo:
        cls = todo.pop(0)
        if cls not in found:
            found.append(cls)
            todo.extend(cls.__subclasses__())
    return found


def name_of(cls):
    return f"{cls.__module__}.{cls.__qualname__}"


def cycle_problem(cls, answer):
    """Why a surface class does not report the cycle of its clocked answers, or None: parse of each answer must set the board's time
    to the answer's cycle, as the controller updates the board with every envelope, and the two cycles must read differently."""
    surface, board = cls(), Board()
    seen = []
    for cycle in CYCLES:
        data = surface.parse(KIND, TOOL, answer(cycle), board)
        if "refused" in data:
            return f"parse refused the clocked answer at cycle {cycle}: {data['refused']}"
        board.update_status(data)
        if board.time != cycle:
            return f"the board reads time {board.time} after the clocked answer at cycle {cycle}"
        seen.append(board.time)
    if len(set(seen)) != len(CYCLES):
        return f"answers at the cycles {CYCLES} read as the times {seen}"
    return None


def test_the_cycles_differ_from_each_other_and_from_the_time_of_a_new_board():
    assert len(set(CYCLES)) == len(CYCLES) and Board().time not in CYCLES


def test_the_enumeration_finds_every_surface_with_an_answer_fixture():
    """Each class with a fixture is found among the subclasses of Surface, so the import of the framework's surface module took."""
    classes = surface_classes()
    assert all(cls in classes for cls in ANSWERS), [name_of(cls) for cls in ANSWERS if cls not in classes]


def test_every_surface_reports_the_cycle_of_a_clocked_answer():
    problems = {}
    for cls in surface_classes():
        answer = ANSWERS.get(cls)
        if answer is None:
            problems[name_of(cls)] = "no clocked answer fixture in this test: add one to ANSWERS"
            continue
        problem = cycle_problem(cls, answer)
        if problem:
            problems[name_of(cls)] = problem
    assert not problems, "surfaces that do not report the cycle: " + "; ".join(f"{name}: {why}" for name, why in problems.items())
