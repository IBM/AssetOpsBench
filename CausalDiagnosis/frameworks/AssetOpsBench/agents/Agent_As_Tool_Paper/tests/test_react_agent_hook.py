"""The one method that runs a ReActXen sub-agent or step agent of a run (Runtime.run_react_agent): for an agent whose spec
declares no step limit of its own (sub_agent_registry.NO_STEP_CAP) the stop_when of the agent is the charge of its ReAct steps,
whose count holds for every round of the engine, and for every other agent it is Runtime.episode_ended itself. Both groups are
read from the registry. The engine is played by a stand-in of its step protocol: stop_when before every step and once after
each round, and the step counter set back to 1 at the start of each round."""
import itertools

from CausalDiagnosis.frameworks.AssetOpsBench.agents.Agent_As_Tool_Paper import agent_builders, react_tool_adapter, sub_agent_registry, sub_agent_runtime
from CausalDiagnosis.frameworks.AssetOpsBench.agents.Agent_As_Tool_Paper.tests.scripted_endpoint import REVIEW_OK, ScriptedEndpoint, finish, step
from CausalDiagnosis.frameworks.AssetOpsBench.agents.Agent_As_Tool_Paper.text_completion_route import CompletionRoute, activated

STEP_KINDS = (True, False)  # whether a step makes a counted call
SPECS = [spec for specs in sub_agent_registry.SURFACES.values() for spec in specs if spec.kind == "react"]
UNCAPPED = [spec for spec in SPECS if spec.max_steps == sub_agent_registry.NO_STEP_CAP]  # the agents without a step limit of their own
CAPPED = [spec for spec in SPECS if spec.max_steps != sub_agent_registry.NO_STEP_CAP]


class Route:
    stop_reason = None

    def stop(self, reason):
        self.stop_reason = self.stop_reason or reason

    def stopped(self):
        return self.stop_reason is not None


class Engine:
    """A stand-in of the step protocol of a ReActXen agent over its rounds, each a list of steps, each step whether it makes a
    counted call."""

    def __init__(self, stop_when, runtime, rounds):
        self.stop_when, self.runtime, self.rounds = stop_when, runtime, rounds
        self.step_n, self.charged_at_return, self.per_round_info = 1, None, []

    def run(self):
        for steps in self.rounds:
            self.step_n = 1
            for counted in steps:
                if self.stop_when():
                    return None
                if counted:
                    self.runtime.trajectory.append({"response": "answered", "server": "iot"})
                self.step_n += 1
            self.per_round_info.append({})
            self.stop_when()
        self.charged_at_return = self.runtime._no_calls
        return "returned"


def _runtime():
    entries = []
    runtime = sub_agent_runtime.Runtime(Route(), None, {"iot": []}, None, None, on_idle=lambda: entries.append(1) and False)
    return runtime, entries


def _round_plans(most_rounds=3, most_steps=2):
    """Every plan of one to most_rounds rounds whose rounds hold up to most_steps steps of either kind."""
    rounds = [list(steps) for length in range(most_steps + 1) for steps in itertools.product(STEP_KINDS, repeat=length)]
    return [list(plan) for count in range(1, most_rounds + 1) for plan in itertools.product(rounds, repeat=count)]


def _run(spec, rounds):
    runtime, entries = _runtime()
    built = {}

    def build(stop_when):
        built["agent"] = Engine(stop_when, runtime, rounds)
        return built["agent"]

    agent, result = runtime.run_react_agent(spec, build)
    assert agent is built["agent"]
    return runtime, entries, agent, result


def test_the_registry_holds_agents_with_and_without_a_step_limit_of_their_own():
    assert UNCAPPED and CAPPED  # so that no test below runs over an empty group


def test_the_charge_takes_one_no_call_step_for_each_step_without_a_counted_call_in_every_round():
    for spec in UNCAPPED:
        for rounds in _round_plans():
            _, entries, _, result = _run(spec, rounds)
            assert result == "returned"
            assert len(entries) == sum(not counted for steps in rounds for counted in steps), (spec.name, rounds)


def test_close_after_a_normal_return_charges_nothing_in_every_round():
    """The call after the last round charged the last step, so the close behind the run and a second close charge nothing."""
    for spec in UNCAPPED:
        for rounds in _round_plans():
            _, entries, agent, _ = _run(spec, rounds)
            assert len(entries) == agent.charged_at_return, (spec.name, rounds)
            agent.stop_when.close()
            assert len(entries) == agent.charged_at_return, (spec.name, rounds)


def test_the_stand_in_sees_at_every_round_what_the_engine_shows_its_stop_when():
    """The real engine over two rounds, the first ended by its step limit and the second by a Finish after the reflection between
    them: each call of stop_when sees a pair of the step counter and the number of completed rounds, and the stand-in, given the
    same steps, sees the same pairs, so that the protocol it plays is the engine's."""
    schema = {"properties": {"site_name": {"type": "string"}}, "required": ["site_name"]}
    tool = react_tool_adapter.mcp_tool("history", "Return the telemetry of a site.", schema, lambda arguments: "no rows")
    spec = sub_agent_registry.SubAgentSpec("IoTAgent", "", "", ("iot",), max_steps=2)
    script = [*step("I need the history.", "history", "site_name=MAIN"), *step("I need it again.", "history", "site_name=AUX"),
              "I should finish once I have the history.", *finish("The history holds no rows"), REVIEW_OK]
    seen, agents = [], []

    def stop_when():
        seen.append((agents[0].step_n, len(agents[0].per_round_info)))
        return False

    with ScriptedEndpoint(script) as ep, activated(CompletionRoute(ep.base_url, "local", "granite-stand-in")):
        agents.append(agent_builders.build_sub_agent(spec, "read the history of MAIN", [tool], "granite-stand-in", "", stop_when=stop_when))
        agents[0].num_reflect_iteration = 2
        agents[0].run()
    assert len(agents[0].per_round_info) == 2 and agents[0].answer
    engine_seen, seen[:] = list(seen), []
    agents[0] = Engine(stop_when, _runtime()[0], [[False] * spec.max_steps, [False]])
    agents[0].run()
    assert seen == engine_seen


def test_an_agent_with_a_step_limit_of_its_own_reads_episode_ended_and_is_charged_nothing_in_every_round():
    for spec in CAPPED:
        for rounds in _round_plans(most_rounds=2):
            runtime, entries, agent, result = _run(spec, rounds)
            assert agent.stop_when.__func__ is sub_agent_runtime.Runtime.episode_ended and agent.stop_when.__self__ is runtime
            assert result == "returned" and entries == [], (spec.name, rounds)


class EngineError(Exception):
    pass


class RaisingEngine(Engine):
    """The stand-in engine with one exit: it returns, or raises after `after` completed steps without a counted call, either
    inside the next step (before the step counter moves) or between the end of that step and the next call of stop_when, with
    an exception of the engine or with RunStopped once the route stopped."""

    def __init__(self, stop_when, runtime, after, exit):
        super().__init__(stop_when, runtime, [[False] * (after + 1)])
        self.after, self.exit = after, exit

    def run(self):
        self.step_n = 1
        for done in range(self.after + 1):
            if self.stop_when():
                return None
            if done == self.after and self.exit == "inside a step":
                raise EngineError("inside a step")
            self.step_n += 1
            if done == self.after - 1 and self.exit == "between two steps":
                raise EngineError("between two steps")
            if done == self.after - 1 and self.exit == "the episode ended":
                self.runtime.route.stop("episode_over")
                raise sub_agent_runtime.RunStopped("episode_over")
        self.stop_when()
        return "returned"


def _exit(spec, exit, after=2):
    runtime, entries = _runtime()
    agents = []

    def build(stop_when):
        agents.append(RaisingEngine(stop_when, runtime, after, exit))
        return agents[0]

    try:
        runtime.run_react_agent(spec, build)
        raised = None
    except (EngineError, sub_agent_runtime.RunStopped) as exc:
        raised = exc
    return entries, raised


def test_when_the_run_raises_between_two_steps_close_charges_the_step_the_agent_completed():
    for spec in UNCAPPED:
        entries, raised = _exit(spec, "between two steps")
        assert isinstance(raised, EngineError)
        assert len(entries) == 2, spec.name  # the step before it, charged at the next call, and the step completed before the error


def test_when_the_run_raises_inside_a_step_or_ends_the_episode_or_returns_close_charges_nothing():
    """The step that raised did not move the counter, a stopped route charges nothing, and a returned run was charged at the call
    after its round."""
    for spec in UNCAPPED:
        entries, raised = _exit(spec, "inside a step")
        assert isinstance(raised, EngineError) and len(entries) == 2, spec.name  # the two completed steps, charged before the step that raised
        entries, raised = _exit(spec, "the episode ended")
        assert isinstance(raised, sub_agent_runtime.RunStopped) and len(entries) == 1, spec.name  # the step completed after it is not charged
        entries, raised = _exit(spec, "returns")
        assert raised is None and len(entries) == 3, spec.name


def test_when_the_run_raises_and_the_no_call_entry_raises_inside_close_the_entry_leaves_with_the_first_as_its_context():
    def entry():
        raise RuntimeError("the no_call entry")

    for spec in UNCAPPED:
        runtime, _ = _runtime()
        runtime.on_idle = entry
        try:
            runtime.run_react_agent(spec, lambda stop_when: RaisingEngine(stop_when, runtime, 1, "between two steps"))
        except RuntimeError as exc:
            assert str(exc) == "the no_call entry" and isinstance(exc.__context__, EngineError)
        else:
            raise AssertionError("the exception of the no_call entry did not leave close")
