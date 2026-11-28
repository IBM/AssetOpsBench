"""The no_call step in the instant clock mode. Every agent step takes one cycle there, a no_call step included, and the thinking
time of a step is not charged, so a work order closes at the end of a step and never inside the thinking of one. A no_call step
answers no agent, so the notices of its cycle stay pending for the next counted call, the rule that test_idle_no_call.py holds in
the generation_time mode."""
import pytest

from CausalDiagnosis.environment.Causal_Diagnosis_Environment.tests.conftest import events, order, read, submit_truth, wait
from CausalDiagnosis.environment.Causal_Diagnosis_Environment.tests.test_idle_no_call import _closes


def _no_call(env):
    return env.step({"type": "no_call"})[0]


def _read(env):
    return read(env)[0]


def _steps_up_to_the_close(make_env, step):
    """An order on the cooler in the instant mode, then step(env) until the log holds the close of the order: the environment, the
    answers of those steps and the close event, which the last step logs."""
    env = make_env(clock_mode="instant")
    env.reset(0)
    submit_truth(env)
    order(env, "cooler")
    start, answers = env.time, []
    while not events(env.log, "work_order_closed"):
        answers.append(step(env))
    assert [a["time"] for a in answers] == list(range(start + 1, start + 1 + len(answers))), "every step takes one cycle"
    return env, answers, events(env.log, "work_order_closed")[0]


@pytest.mark.parametrize("after", ["read", "wait"])
def test_the_notices_of_a_no_call_step_reach_the_next_call_in_the_instant_mode(make_env, after):
    """The no_call step that logs the close lists it with the cycle of the close and leaves it pending, so the next call, a read or
    a wait, carries it with that cycle, a wait ending by that notification, and the call after that does not carry it again."""
    env, answers, close = _steps_up_to_the_close(make_env, _no_call)
    carried = [(close["id"], close["t_end"])]
    assert _closes(answers[-1]) == carried
    answer = read(env)[0] if after == "read" else wait(env, 5)[0]
    assert _closes(answer) == carried, answer["notifications"]
    if after == "wait":
        assert answer["result"]["ended_by"] == "notification"
    assert _closes(read(env)[0]) == []
    assert len(events(env.log, "work_order_closed")) == 1


def test_every_no_call_step_in_a_row_lists_the_pending_notices_in_the_instant_mode(make_env):
    """No_call steps in a row: the step that logs the close and the step after it list the close with the cycle of the close, not
    the cycle of the later step, the next counted call carries it once, and the log holds the event once."""
    env, answers, close = _steps_up_to_the_close(make_env, _no_call)
    carried = [(close["id"], close["t_end"])]
    later = _no_call(env)
    assert later["time"] > close["t_end"]
    assert _closes(answers[-1]) == _closes(later) == carried
    assert _closes(read(env)[0]) == carried
    assert _closes(read(env)[0]) == []
    assert len(events(env.log, "work_order_closed")) == 1


def test_a_counted_call_hands_its_notices_over_once_in_the_instant_mode(make_env):
    """The control of the rule: the counted call that logs the close carries it with its cycle, no call before it does, and no
    call after it does."""
    env, answers, close = _steps_up_to_the_close(make_env, _read)
    assert [_closes(a) for a in answers] == [[]] * (len(answers) - 1) + [[(close["id"], close["t_end"])]]
    assert _closes(read(env)[0]) == []
    assert len(events(env.log, "work_order_closed")) == 1
