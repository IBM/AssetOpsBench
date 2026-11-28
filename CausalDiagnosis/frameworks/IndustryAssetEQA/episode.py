"""A read-only evidence episode with one terminal answer submission and a step cap that the run declares.

Every call of a tool and every turn without a call takes one step of the cap, refused calls included, as the step cap of the
rig counts them; the step that reaches the cap ends the episode, and a call after the end is refused without a step. The state
lies in episode.json of the episode folder and is read, changed and written back under one lock, so the server process that
serves the calls and the driver that sends the step of a turn without a call (CausalDiagnosis/agents/utils/idle_hook.py) count
the same steps."""

import copy
import json
from pathlib import Path

from CausalDiagnosis.utils.atomic_writes_and_locks import locked, write_json_atomically

from .evaluation import check_answer


STATE_FILE = "episode.json"


def step_cap(value):
    """The step cap of a run: a positive integer that the run states, since no source gives one."""
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError("max_steps must be a positive integer stated by the run")
    return value


def read_state(folder):
    """The state of the episode of a folder: max_steps, steps, observed, end (None while open, else submitted or
    max_steps), answer and the record of every step."""
    return json.loads((Path(folder) / STATE_FILE).read_text(encoding="utf-8"))


def envelope(state, result=None, refused=None):
    """The answer of a call: the result, or the refusal without a result, with the steps left and whether the episode is
    over."""
    answer = {"result": result} if refused is None else {"refused": refused}
    return {**answer, "steps_left": state["max_steps"] - state["steps"], "episode_over": state["end"] is not None}


def _take_step(folder, entry, act):
    """One step under the lock: refused without a step after the end, else counted, acted, recorded and ended at the cap."""
    path = Path(folder) / STATE_FILE
    with locked(path):
        state = read_state(folder)
        if state["end"] is not None:
            return envelope(state, refused="the episode has ended")
        state["steps"] += 1
        result, refused = act(state)
        state["calls"].append({"step": state["steps"], **entry, **({"refused": refused} if refused is not None else {})})
        if state["end"] is None and state["steps"] >= state["max_steps"]:
            state["end"] = "max_steps"
        write_json_atomically(path, state, indent=2)
        return envelope(state, result, refused)


def no_call(folder):
    """The step of a turn without a call, which the driver binds as the idle hook's entry: True when the episode has ended,
    by this step or before it."""
    return _take_step(folder, {"event": "no_call"}, lambda state: (None, None))["episode_over"]


class QAEpisode:
    """Restrict observations and citations to the question's released fact."""

    def __init__(self, dataset, qa_id, folder, max_steps):
        self.task = dataset.task(qa_id)
        self._fact = dataset.public_fact(qa_id)
        self.folder = Path(folder)
        self.max_steps = step_cap(max_steps)
        if (self.folder / STATE_FILE).exists():
            raise ValueError("the episode folder already holds an episode")
        write_json_atomically(self.folder / STATE_FILE, {"max_steps": self.max_steps, "steps": 0, "observed": False,
                                                         "end": None, "answer": None, "calls": []}, indent=2)

    def state(self):
        return read_state(self.folder)

    def get_task(self):
        """Read the question and its response requirements."""
        return _take_step(self.folder, {"tool": "get_task", "args": {}}, lambda state: (copy.deepcopy(self.task), None))

    def read_fact(self):
        """Read measurements and source metadata for this question."""
        def act(state):
            state["observed"] = True
            return copy.deepcopy(self._fact), None
        return _take_step(self.folder, {"tool": "read_fact", "args": {}}, act)

    def refuse(self, tool, args, reason):
        """A call that the MCP package refused before its tool ran: counted and refused, as every refused call is."""
        return _take_step(self.folder, {"tool": tool, "args": copy.deepcopy(args)}, lambda state: (None, reason))

    def submit_answer(self, answer):
        """Commit a well-formed, grounded answer and end the episode."""
        entry = {"tool": "submit_answer", "args": {"answer": copy.deepcopy(answer)}}

        def act(state):
            if not state["observed"]:
                return None, "read_fact must be answered before submission"
            report = check_answer(answer, self._fact)
            entry["checks"] = report
            if report["structure_ok"] and report["provenance_ok"]:
                state["answer"], state["end"] = copy.deepcopy(answer), "submitted"
            return {"accepted": state["end"] == "submitted", "checks": report}, None
        return _take_step(self.folder, entry, act)
