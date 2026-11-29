"""The cost of a step in the info dict of the Gymnasium wrapper: the prices that the step paid alone, the change in
env.prices_paid across the step. The downtime of the hidden condition, the failure penalties and the misdiagnosis price go
to the hidden ledger of the environment and never into that cost, so that a policy that sees info, or a reward shaped from
it, never trains on hidden state; the verdict of the terminal step still holds them. Every test plays the priced preset
with the default downtime rates, timed reads and a failure card on a development start that holds a component at its worst level, and
each asserts that the step it reads charged a hidden amount, so that a cost that held it would fail. Each then checks the
invariant of the step cost over every step it played: the cost of each step is the fall of the public budget counter across
the step, the costs sum to the prices paid, and the cost of the environment exceeds that sum by the downtime and the
penalties of the hidden ledger. No test states a value computed from the rig data."""
from dataclasses import replace
from pathlib import Path

import pytest

pytest.importorskip("gymnasium")

from CausalDiagnosis.datasets.hyd_1.hyd_1_tables import COMPONENTS, default_facts_path
from CausalDiagnosis.datasets.splits.development_split import development_starts
from CausalDiagnosis.environment.Causal_Diagnosis_Environment.environment_factory import make_env
from CausalDiagnosis.environment.Causal_Diagnosis_Environment.episode_config import default_downtime_rate
from CausalDiagnosis.environment.Causal_Diagnosis_Environment.gymnasium_wrapper import HydraulicRigGym
from CausalDiagnosis.environment.Causal_Diagnosis_Environment.layers.layer_5_deterioration_and_failure import worst_level
from CausalDiagnosis.environment.Causal_Diagnosis_Environment.tests.conftest import events
from CausalDiagnosis.environment.Causal_Diagnosis_Environment.tests.test_misdiagnosis import missed, preset

if not Path(default_facts_path()).exists():
    pytest.skip("no data file in this clone, as ASSETS_WITHOUT_DATA=1 states", allow_module_level=True)

FACTS = default_facts_path()
FAILURE = {"patience": 2, "strict": False, "penalty": 40}  # a failure card that a worst level reaches within a few cycles
READ = {"type": "read_sensors", "sensor_group": "tier1", "cycles": 3}
WAIT = {"type": "wait_for_notification", "timeout": 1}
FINISH = {"type": "finish", "summary": "done"}


@pytest.fixture(scope="module")
def config():
    """The priced preset with the default downtime rates, reads that take one cycle per cycle read, and the failure card, on
    the first development start that holds a component at its worst level, with the fault rule of that start's count of
    faulty components."""
    base = preset("priced")
    assert base.budget is not None  # the invariant reads the public budget counter, which a configuration without a budget never shows
    probe = make_env(base, FACTS)
    start = next(s for s in development_starts(probe.profile, set(probe.blocks))
                 if any(level == worst_level(base, c) for c, level in zip(COMPONENTS, s)))
    faulty = base.n_faulty(start)
    return replace(base, downtime_rate=default_downtime_rate(), durations=dict(base.durations, read_per_cycle=1), failure=dict(FAILURE),
                   fault_rule={"min_faulty": faulty, "max_faulty": faulty}, start={"combination": list(start), "entry_offset": 0})


@pytest.fixture
def gym(config):
    gym = HydraulicRigGym(config, FACTS, label_of=None)
    gym.reset(0)
    return gym


@pytest.fixture
def steps():
    """The record of every step that a test plays through played, which invariant reads."""
    return []


def played(gym, action, steps):
    """(info of the step, prices paid by it, everything the environment charged in it, of which the hidden ledger took). The
    step joins steps with its cost and the public budget counter of its answer, which invariant reads."""
    env = gym.env
    paid, charged, ledger = env.prices_paid, env.cost, dict(env.ledger)
    info = gym.step(action)[4]
    steps.append({"cost": info["cost"], "budget_left": gym.observation["budget_left"]})
    hidden = sum(env.ledger.values()) - sum(ledger.values())
    return info, env.prices_paid - paid, env.cost - charged, hidden


def invariant(gym, steps):
    """The cost of every step played since the reset against what the policy and the verifier read: each cost is the fall of the
    public budget counter from the answer before the step, config.budget before the first, to the answer of the step, and every
    step where it is not is listed; the costs sum to the prices paid; and the cost of the environment less that sum is the
    downtime and the penalties of the hidden ledger."""
    env = gym.env
    counters = [env.config.budget] + [step["budget_left"] for step in steps]
    wrong = [(n, step["cost"], counters[n - 1] - counters[n]) for n, step in enumerate(steps, 1)
             if step["cost"] != counters[n - 1] - counters[n]]
    assert wrong == [], "the steps (number, cost in info, fall of budget_left) whose cost is not the fall of the budget counter"
    total = sum(step["cost"] for step in steps)
    assert total == env.prices_paid
    assert env.cost - total == env.ledger["downtime"] + env.ledger["penalties"]


def test_a_read_reports_its_price_and_not_the_downtime_of_its_cycles(gym, steps):
    """A read of several cycles pays its price and lets the downtime of the hidden condition accrue; info holds the price
    alone. Control: info holding the environment's step cost, which adds the downtime."""
    info, paid, charged, hidden = played(gym, READ, steps)
    assert paid > 0 and hidden > 0 and charged == paid + hidden
    invariant(gym, steps)
    assert info["cost"] == paid


def test_a_wait_reports_no_downtime(gym, steps):
    """A wait pays no price while the downtime of the hidden condition accrues; info holds no cost. Control: info holding
    the environment's step cost."""
    info, paid, _charged, hidden = played(gym, WAIT, steps)
    assert paid == 0 and gym.env.ledger["downtime"] > 0 and hidden > 0
    invariant(gym, steps)
    assert info["cost"] == 0


def test_a_wrong_diagnosis_reports_no_misdiagnosis_price(gym, steps):
    """A diagnosis that misses the start charges the misdiagnosis price to the hidden ledger; info holds the prices of the
    step alone. Control: info holding the environment's step cost, which adds the price."""
    assert gym.config.prices["misdiagnosis"] > 0
    info, paid, _charged, hidden = played(gym, {"type": "submit_diagnosis", "diagnosis": missed(gym.env), "evidence_ids": []}, steps)
    assert len(events(gym.env.log, "misdiagnosis")) == 1 and hidden >= gym.config.prices["misdiagnosis"]
    invariant(gym, steps)
    assert info["cost"] == paid


def test_a_failure_reports_no_penalty(gym, steps):
    """The step in which a component at its worst level fails charges the penalty of the failure card to the hidden ledger;
    info holds the prices of the step alone. Control: info holding the environment's step cost, which adds the penalty."""
    penalties = gym.env.ledger["penalties"]
    for _ in range(gym.config.horizon):
        info, paid, _charged, _hidden = played(gym, WAIT, steps)
        if events(gym.env.log, "failure"):
            break
    assert events(gym.env.log, "failure") and gym.env.ledger["penalties"] - penalties >= FAILURE["penalty"]
    invariant(gym, steps)
    assert info["cost"] == paid == 0


def test_the_costs_of_the_steps_sum_to_the_prices_and_the_verdict_keeps_the_hidden_charges(gym, steps):
    """Over an episode of a read, waits, a wrong diagnosis and the finish, the costs that info reports sum to the prices
    paid, and the verdict of the terminal step holds the prices with the downtime and the penalties of the hidden ledger.
    Control: info holding the environment's step cost, whose sum is the verdict's cost."""
    actions = [READ, WAIT, WAIT, WAIT, {"type": "submit_diagnosis", "diagnosis": missed(gym.env), "evidence_ids": []}, FINISH]
    for action in actions:
        info = played(gym, action, steps)[0]
        if "verdict" in info:
            break
    costs = [step["cost"] for step in steps]
    env = gym.env
    assert "verdict" in info and env.ledger["downtime"] > 0 and env.ledger["penalties"] > 0
    invariant(gym, steps)
    assert sum(costs) == env.prices_paid
    assert info["verdict"]["cost"] == env.cost == env.prices_paid + env.ledger["downtime"] + env.ledger["penalties"]
    assert info["verdict"]["cost"] > sum(costs)
