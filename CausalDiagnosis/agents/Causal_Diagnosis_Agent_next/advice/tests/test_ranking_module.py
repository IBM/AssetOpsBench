"""The tests of the ranking module that call it directly (CausalDiagnosis/docs/general-agent-tasks.md, task 8): a stub ctx whose
ask answers with a scripted ranking, a board and a ledger built here, on the table of the rig and on a table of the tiny asset
of CausalDiagnosis/datasets/tests/, whose tools carry other names and whose words are those of the tiny asset."""
import asyncio
import dataclasses
import json
import math
import re
from pathlib import Path

import pytest

from CausalDiagnosis.agents.utils.answer import answer
from CausalDiagnosis.agents.utils.declaration import Table, Vocabulary
from CausalDiagnosis.agents.Causal_Diagnosis_Agent_next.advice import ranking as ranking_module
from CausalDiagnosis.agents.Causal_Diagnosis_Agent_next.advice.ranking import RankingModule
from CausalDiagnosis.agents.Causal_Diagnosis_Agent_next.agent_options import SWITCHES, Options
from CausalDiagnosis.agents.Causal_Diagnosis_Agent_next.plan import rules
from CausalDiagnosis.agents.Causal_Diagnosis_Agent_next.plan.expectations import expectation_forms
from CausalDiagnosis.agents.Causal_Diagnosis_Agent_next.plan.plan_check import WalkState
from CausalDiagnosis.agents.Causal_Diagnosis_Agent_next.plan.plan_schema import Plan, Step
from CausalDiagnosis.agents.Causal_Diagnosis_Agent_next.plan.preparation import candidates_of, prepare_step
from CausalDiagnosis.agents.Causal_Diagnosis_Agent_next.plan.reply_schema import plan_schema_of
from CausalDiagnosis.agents.Causal_Diagnosis_Agent_next.prompt import assembler
from CausalDiagnosis.agents.Causal_Diagnosis_Agent_next.tests import fixture_declarations as fixtures
from CausalDiagnosis.utils.public_rules.plan_rules import Needs

PACKAGE = Path(__file__).resolve().parents[4]
PLAN_PAGE = PACKAGE / "docs" / "general-agent-plan.md"
TINY_FILE = PACKAGE / "datasets" / "tests" / "tiny_asset.json"
ASSETS = ("rig", "tiny")


@dataclasses.dataclass
class Asset:
    table: Table
    targets: tuple
    series: tuple

    def tool(self, kind=None, write=None, role=None, commits_by_candidate=False):
        for name, row in self.table.tools.items():
            if kind is not None and row.advice == kind:
                return name
            if write is not None and row.write == write and not row.commits and not row.ends:
                return name
            if role is not None and row.role == role:
                return name
            if commits_by_candidate and row.commits and row.candidate:
                return name
        raise LookupError((kind, write, role))

    def row(self, name):
        return self.table.tools[name]


def _rig():
    table = fixtures.rig_declaration().table(fixtures.listing("rig"))
    return Asset(table, table.tools["submit_diagnosis"].candidate, ("pressure", "temperature", "flow"))


def _tiny():
    """The rig's table with every tool renamed, the targets, the observation kinds and the words of the tiny asset."""
    tiny = json.loads(TINY_FILE.read_text(encoding="utf-8"))
    rig = fixtures.rig_declaration()
    table = rig.table(fixtures.listing("rig"))
    vocabulary = Vocabulary(noun=tiny["text"]["noun"], short_noun=tiny["text"]["short_noun"], example_field=next(iter(tiny["channels"])),
                            terms={"time_unit": "cycle", "time_limit": "horizon", "series": "observation kind",
                                   "target": "component", "repair": "repair", "value": "mean"})
    targets = tuple(tiny["components"])
    names = {name: f"tool_{index}" for index, name in enumerate(table.tools)}
    tools = {names[name]: dataclasses.replace(row, name=names[name], candidate=targets if row.candidate else ())
             for name, row in table.tools.items()}
    declaration = dataclasses.replace(rig, vocabulary=vocabulary)
    return Asset(Table(declaration, tools), targets, tuple(tiny["observation_kinds"]))


@pytest.fixture(params=ASSETS)
def asset(request):
    return _rig() if request.param == "rig" else _tiny()


class StubWalk:
    def __init__(self):
        self.repairs = None

    def needs(self, repairs):
        self.repairs = [(row.name, dict(args)) for row, args in repairs]
        return Needs(price=float(len(repairs)), time=0, calls=len(repairs))


class StubLedger:
    def __init__(self):
        self.time, self.closed, self.open = 0, [], {}
        self.walks = []

    def status(self):
        return {"time": self.time}

    def pending(self):
        return [{"key": key} for key in self.closed]

    def open_targets(self):
        return dict(self.open)

    def walk(self):
        self.walks.append(StubWalk())
        return self.walks[-1]


class StubBoard:
    def __init__(self, facts):
        self.facts, self.observations, self.notes = facts, [], []

    def add_note(self, text, tie=None, turn=None):
        self.notes.append((text, tie))


class StubContext:
    """The board, the ledger and ask: every ask answers the next scripted ranking, the last one again once the script is spent; a
    text answers as a refusal."""

    def __init__(self, *rankings, facts=None):
        self.board, self.ledger = StubBoard({"asset": "stand-in"} if facts is None else facts), StubLedger()
        self.rankings, self.asked = list(rankings), []

    async def ask(self, kind, inputs):
        self.asked.append((kind, dict(inputs)))
        script = self.rankings.pop(0) if len(self.rankings) > 1 else self.rankings[0]
        return answer(refused=script) if isinstance(script, str) else answer(result=script)


def ranking(asset, *candidates, read_first=False, **fields):
    """A ranking answer: each candidate (faulty targets, level, mass) at its rank in the order given."""
    rows = []
    for rank, (faulty, level, mass) in enumerate(candidates, 1):
        rows.append({"rank": rank, "combination": {t: (level if t in faulty else 0) for t in asset.targets}, "probability": mass,
                     "faults": [{"component": t, "level": level, "code": f"{t}_{level}"} for t in faulty],
                     "evidence_ids": [f"obs/{rank}/{asset.series[0]}"]})
    return {"candidates": rows, "read_first": read_first, "evidence_ids": ["obs/1/all"], **fields}


def module(asset, **options):
    tool = asset.tool(kind="ranking")
    return RankingModule({"ranking": (tool, {"kind": "ranking"})}, asset.table, Options(**options))


def run(coroutine):
    return asyncio.run(coroutine)


def observe_step(asset, **expect):
    return Step(asset.tool(role="observe"), {"sensor_group": asset.series[0], "cycles": 1}, expect, [])


def commit_step(asset, candidate, **expect):
    return Step(asset.tool(commits_by_candidate=True), {}, expect, [], candidate=candidate)


def state(asset, plan_candidates=()):
    plan = Plan(follow=None, why="", steps=[], candidates=list(plan_candidates), raw="{}")
    return WalkState(table=asset.table, board=None, walk=None, earlier=(), plan=plan)


def _plan_page_block():
    text = PLAN_PAGE.read_text(encoding="utf-8")
    start = text.index("**The ranking module**")
    return re.search(r"```text\n(.*?)\n```", text[start:], re.S).group(1)


# ----- the block, the forms and the rules of the check -----
def test_the_ranking_block_is_the_text_of_the_plan_page_on_the_rig_and_names_the_tools_and_words_of_the_table(asset):
    block, sentence = module(asset).blocks()
    tool, commit = asset.tool(kind="ranking"), asset.tool(commits_by_candidate=True)
    assert f"asks {tool} and" in block and f"A step of {commit} can expect" in block and tool in sentence
    if asset.table.declaration.vocabulary.short_noun == "rig":
        assert block == _plan_page_block()
    else:
        assert "restored bench" in block and "Per observation kind it gives" in block
        for word in ("rank_root_causes", "submit_diagnosis", " rig", "sensor group"):
            assert word not in block and word not in sentence
    assert "The table of candidate plans" not in module(asset, branches=False).blocks()[0]


def test_the_ranking_forms_are_those_of_an_observe_step_and_of_a_commit_write_and_read_through_the_readers(asset, monkeypatch):
    calls = []
    monkeypatch.setattr(ranking_module.readers, "read_count", lambda value, minimum, name: calls.append((value, minimum, name)) or (value, None))
    m = module(asset)
    observe, commit = asset.row(asset.tool(role="observe")), asset.row(asset.tool(commits_by_candidate=True))
    assert tuple(m.forms(observe)) == ("top_rank", "top_mass_at_least", "effective_at_most")
    assert tuple(m.forms(commit)) == ("top_rank",)
    others = [row for row in asset.table.tools.values() if row.role != "observe" and not (row.commits and row.candidate)]
    assert others and all(m.forms(row) == {} for row in others)
    assert m.forms(commit)["top_rank"](2) == (2, None) and calls == [(2, 1, "expect.top_rank")]


def _bounds(shape):
    """Numbers at and around every bound of a shape: one below, half below, the bound, half above and one above."""
    bounds = [shape[key] for key in ("minimum", "maximum") if key in shape]
    return sorted({bound + step for bound in bounds for step in (-1, -0.5, 0, 0.5, 1)})


def _within(value, shape):
    """Whether a finite number lies in a shape: integral where the shape is an integer, and inside its bounds."""
    if shape["type"] == "integer" and value != int(value):
        return False
    return shape.get("minimum", -math.inf) <= value <= shape.get("maximum", math.inf)


def test_the_ranking_forms_are_called_with_the_value_alone_and_read_exactly_the_values_of_their_shape(asset):
    """Every form is called with the value alone and carries its shape as a schema, with a shape text; its reader takes a
    number exactly where the shape holds it, and refuses a boolean, a missing value, a list, NaN and an infinity. The bounds are
    those of the plan page (section The plan): top_rank a count of at least 1, top_mass_at_least a number from 0 to 1,
    effective_at_most a number of at least 1. Controls: the low bound of effective_at_most at 0, which reads 0.5; a reader not
    bound to its shape; a form without its shape text."""
    m = module(asset)
    observe, commit = asset.row(asset.tool(role="observe")), asset.row(asset.tool(commits_by_candidate=True))
    def bounds(forms):
        return {key: {name: value for name, value in form.schema.items() if name != "description"} for key, form in forms.items()}
    shapes = bounds(m.forms(observe))
    assert shapes == {"top_rank": {"type": "integer", "minimum": 1}, "top_mass_at_least": {"type": "number", "minimum": 0, "maximum": 1},
                      "effective_at_most": {"type": "number", "minimum": 1}}
    assert bounds(m.forms(commit)) == {"top_rank": shapes["top_rank"]}
    for form in [*m.forms(observe).values(), *m.forms(commit).values()]:
        assert isinstance(form.schema.get("description"), str) and form.schema["description"].strip(), form.schema
        for value in _bounds(form.schema):
            read, reason = form(value)
            assert (reason is None) == _within(value, form.schema), (form.schema, value, reason)
            assert reason is not None or read == value
        for value in (True, None, [1], {}, math.nan, math.inf):
            assert form(value)[0] is None and form(value)[1], (form.schema, value)


def test_the_ranking_forms_reach_the_plan_schema_the_line_of_the_tool_and_the_check(asset):
    """The forms enter the forms of the table, from which the schema of a plan states the shape of every key, the line of the
    tool in the prompt prints it with its shape text, and the check reads a step's expectation, refusing a value outside the
    shape with the reason of its reader. Control: forms carrying no schema, which the schema of a plan refuses."""
    m = module(asset)
    forms = expectation_forms(asset.table, [m])
    variants = plan_schema_of(asset.table, forms, Options())["properties"]["steps"]["items"]["anyOf"]
    expect = {v["properties"]["tool"]["const"]: v["properties"]["expect"]["properties"] for v in variants}
    for tool in (asset.tool(role="observe"), asset.tool(commits_by_candidate=True)):
        own = m.forms(asset.row(tool))
        assert own and all(expect[tool][key][bound] == form.schema[bound]
                           for key, form in own.items() for bound in ("minimum", "maximum") if bound in form.schema)
        line = assembler._tool_line(asset.row(tool), asset.table, StubBoard(None), Options(), forms)
        assert "Other declared expectations: " + assembler._json({key: form.schema for key, form in own.items()}) in line
        assert all(form.schema["description"] in line for form in own.values())
    observe = asset.row(asset.tool(role="observe"))
    walk = WalkState(table=asset.table, board=None, walk=None, earlier=(), plan=Plan(None, "", [], [], "{}"), forms=forms)
    assert rules.expectation(observe_step(asset, top_rank=1, top_mass_at_least=0.5, effective_at_most=1), 1, walk) == []
    reason = m.forms(observe)["effective_at_most"](0.5)[1]
    assert reason and rules.expectation(observe_step(asset, effective_at_most=0.5), 1, walk) == [f"expect.effective_at_most {reason}"]


def test_a_commit_by_rank_takes_the_answer_and_the_cites_of_the_ranked_candidate_of_that_rank(asset):
    """The candidates take the first ranks in the order of the ranks, whatever the order of the answer, each in the form of a
    candidate of a plan: the arguments that state the answer read from its combination, its rank, its mass and its cites; the
    model's own candidates follow. A commit by rank then takes the arguments and the cites of that candidate. Control: the rows
    of the answer handed on as they are, from which a commit by rank takes no argument."""
    a, b = asset.targets[0], asset.targets[1]
    answer_rows = ranking(asset, ((a,), 1, 0.6), ((b,), 2, 0.4))
    answer_rows["candidates"].reverse()  # the answer lists rank 2 first
    m = module(asset)
    m.ranking = answer_rows
    names = asset.row(asset.tool(commits_by_candidate=True)).candidate
    by_rank = sorted(answer_rows["candidates"], key=lambda c: c["rank"])
    assert m.candidates() == [{"rank": c["rank"], "mass": c["probability"], **{name: c["combination"][name] for name in names},
                               "cites": c["evidence_ids"]} for c in by_rank]
    own = {**{name: 0 for name in names}, "cites": []}  # a combination that no ranked candidate holds
    candidates = candidates_of(Plan(None, "", [], [own], "{}"), StubBoard(None), [m])
    for rank, (want, cites) in enumerate([*((c["combination"], c["evidence_ids"]) for c in by_rank), (own, [])], 1):
        prepared, _notes = prepare_step(commit_step(asset, rank), asset.table, None, candidates)
        assert {name: prepared.args.get(name) for name in names} == {name: want[name] for name in names}
        assert prepared.evidence == cites


def test_the_ranking_rules_refuse_a_top_rank_outside_the_ranked_candidates_and_a_commit_by_a_ranked_candidate_before_any_ranking(asset):
    m = module(asset)
    assert m.step_problems(observe_step(asset, top_rank=1), 0, state(asset)) == [ranking_module.NO_RANKING]
    assert m.step_problems(commit_step(asset, 1), 0, state(asset)) == [ranking_module.COMMIT_BEFORE_RANKING.format(rank=1)]
    own = [{asset.targets[0]: 1, "cites": []}]
    assert m.step_problems(commit_step(asset, 1), 0, state(asset, own)) == []  # the model's own candidate of rank 1
    m.ranking = ranking(asset, ((asset.targets[0],), 1, 0.6), ((asset.targets[1],), 1, 0.4))
    assert m.step_problems(observe_step(asset, top_rank=2), 0, state(asset)) == []
    assert m.step_problems(observe_step(asset, top_rank=3), 0, state(asset)) == [ranking_module.OUTSIDE_RANKS.format(rank=3, count=2)]
    assert m.step_problems(commit_step(asset, 1), 0, state(asset)) == []


# ----- when it asks -----
def test_the_controller_ranks_before_the_first_planning_turn_and_the_model_reads_the_advised_head(asset):
    """The module part: the ranking is asked before the first planning turn once the facts are answered, before any observation,
    with the inputs that the row maps, and its candidates take the first ranks; a turn on which nothing moved asks nothing, and
    an observation, a closed repair or the clock each make the next turn ask again."""
    first = ranking(asset, ((asset.targets[1],), 1, 0.7), ((asset.targets[0],), 1, 0.3))
    ctx = StubContext(first)
    m = module(asset)
    ctx.board.facts = None
    run(m.before_turn(ctx))
    assert ctx.asked == [] and m.planned is None
    ctx.board.facts = {"asset": "stand-in"}
    run(m.before_turn(ctx))
    assert ctx.asked == [("ranking", {"detail": "compact"})] and m.planned is first
    top = first["candidates"][0]
    names = asset.row(asset.tool(commits_by_candidate=True)).candidate
    assert [c["rank"] for c in m.candidates()] == [1, 2] and m.candidates()[0] == {
        "rank": 1, "mass": top["probability"], **{name: top["combination"][name] for name in names}, "cites": top["evidence_ids"]}
    run(m.before_turn(ctx))
    assert len(ctx.asked) == 1
    moves = (lambda: ctx.board.observations.append({"id": "obs/1"}), lambda: ctx.ledger.closed.append("w1"),
             lambda: setattr(ctx.ledger, "time", 3))
    for count, move in enumerate(moves, 2):
        move()
        run(m.before_turn(ctx))
        assert len(ctx.asked) == count
    assert [a["moment"] for a in m.to_json()["asks"]] == ["turn"] * 4


def test_consecutive_read_steps_run_with_one_ranking_after_the_last(asset):
    """The module part: a batch of three observe steps makes one ranking after the last, and every step is judged on it."""
    a, b = asset.targets[0], asset.targets[1]
    before, after = ranking(asset, ((a,), 1, 0.5), ((b,), 1, 0.5)), ranking(asset, ((a,), 1, 0.9), ((b,), 1, 0.1))
    ctx = StubContext(before, after)
    m = module(asset)
    run(m.before_turn(ctx))
    steps = [observe_step(asset, top_rank=1), observe_step(asset), observe_step(asset, top_mass_at_least=0.8)]
    for _step in steps:
        ctx.board.observations.append({"id": "obs"})
    judgments = run(m.after_batch(steps, [answer(result={}), answer(result={}), answer(result={})], ctx))
    assert len(ctx.asked) == 2 and m.asks[-1]["moment"] == "batch"
    assert [None if j is None else j["ok"] for j in judgments] == [True, None, True]


def test_a_commit_write_of_a_batch_is_judged_before_it_is_made_and_not_again_after_its_answer(asset):
    """A commit by a ranked candidate is judged in before_step, before the write; after the batch that made it, only the observe
    steps are judged, so the commit gets None there even where the ranking after its answer moved the top. Control: after_batch
    judging the top_rank of every step whatever its row."""
    a, b = asset.targets[0], asset.targets[1]
    planned, moved = ranking(asset, ((a,), 1, 0.6), ((b,), 1, 0.4)), ranking(asset, ((b,), 1, 0.7), ((a,), 1, 0.3))
    ctx = StubContext(planned, moved)
    m = module(asset)
    run(m.before_turn(ctx))
    steps = [observe_step(asset, top_rank=2), commit_step(asset, 1, top_rank=1)]
    ctx.board.observations.append({"id": "obs"})
    judged = run(m.after_batch(steps, [answer(result={}), answer(result={})], ctx))
    assert judged[0]["ok"] and judged[1] is None


def test_the_forms_of_a_standing_observe_step_are_judged_on_the_ranking_held_and_asked_again_only_when_stale(asset):
    a, b = asset.targets[0], asset.targets[1]
    held = ranking(asset, ((a,), 1, 0.8), ((b,), 1, 0.2))
    ctx = StubContext(held, ranking(asset, ((b,), 1, 0.9), ((a,), 1, 0.1)))
    m = module(asset)
    run(m.before_turn(ctx))
    judged = run(m.after_batch([observe_step(asset, top_rank=1, top_mass_at_least=0.8)], [None], ctx))
    assert len(ctx.asked) == 1 and judged[0]["ok"] and judged[0]["observed"]["top_set"] == [a]
    ctx.ledger.time = 2  # the clock moved, so the held ranking is stale and the standing step asks once
    judged = run(m.after_batch([observe_step(asset, top_rank=1)], [None], ctx))
    assert len(ctx.asked) == 2 and m.asks[-1]["moment"] == "standing" and not judged[0]["ok"]
    assert judged[0]["reason"] == ranking_module.TOP_SET.format(top=b, rank=1, want=a)


# ----- the judgments -----
def test_a_read_is_judged_on_the_faulty_set_on_top_and_its_mass_summed_over_the_set(asset):
    """The set of the planned candidate against the set on top after the reading, its mass summed over every combination of
    the set: two combinations of one set outweigh a combination of another that leads on its own."""
    a, b = asset.targets[0], asset.targets[1]
    before = ranking(asset, ((a,), 1, 0.6), ((b,), 1, 0.4))
    after = ranking(asset, ((b,), 1, 0.45), ((a,), 1, 0.3), ((a,), 2, 0.25))
    ctx = StubContext(before, after)
    m = module(asset)
    run(m.before_turn(ctx))
    ctx.board.observations.append({"id": "obs"})
    step = observe_step(asset, top_rank=1, top_mass_at_least=0.55)
    judged = run(m.after_batch([step], [answer(result={})], ctx))[0]
    assert judged["ok"] and judged["observed"]["top_set"] == [a] and judged["observed"]["top_set_mass"] == pytest.approx(0.55)
    # where the answer carries the set masses, they decide
    m.ranking = {**after, "set_masses": [{"faulty_set": [b], "mass": 0.6}, {"faulty_set": [a], "mass": 0.4}]}
    judged = m._judge_observe(step, before)
    assert not judged["ok"] and judged["reason"] == ranking_module.TOP_SET.format(top=b, rank=1, want=a)
    m.ranking = {**after, "set_masses": [{"faulty_set": [a], "mass": 0.45}], "effective_hypotheses": 3.0}
    assert m._judge_observe(step, before)["reason"] == ranking_module.TOP_MASS.format(mass="0.450", floor="0.550")
    assert m._judge_observe(observe_step(asset, effective_at_most=2.0), before)["reason"].startswith(
        "after the observation the belief holds 3.000 effective hypotheses")


def test_a_diagnosis_below_rank_one_without_an_expectation_expects_the_candidate_on_top(asset):
    """The module part: a commit by rank 2 without an expectation is judged against rank 1 of the planned ranking, which the
    ranking asked before the write still holds on top; one whose top moved is a surprise."""
    a, b = asset.targets[0], asset.targets[1]
    planned = ranking(asset, ((a,), 1, 0.6), ((b,), 1, 0.4))
    ctx = StubContext(planned, planned, ranking(asset, ((b,), 1, 0.7), ((a,), 1, 0.3)))
    m = module(asset)
    commit = asset.row(asset.tool(commits_by_candidate=True))
    run(m.before_turn(ctx))
    ctx.board.observations.append({"id": "obs"})
    fills = run(m.before_step(commit_step(asset, 2), commit, ctx))
    assert m.asks[-1]["moment"] == "commit" and fills["judgment"]["ok"]
    ctx.ledger.time = 5
    fills = run(m.before_step(commit_step(asset, 2), commit, ctx))
    assert not fills["judgment"]["ok"] and fills["judgment"]["reason"] == ranking_module.TOP_COMMIT.format(top=b, rank=1, want=a)
    assert run(m.before_step(Step(asset.tool(role="observe"), {}, {}, []), asset.row(asset.tool(role="observe")), ctx)) == {}


def test_a_diagnosis_is_possible_when_every_ranking_failed(asset):
    """The module part: every ask is refused, so no ranking exists: the board holds the note of the failure, the module ranks
    no candidate and asks again at the next turn, and a commit by the model's own candidate of rank 1 meets no rule of it."""
    ctx = StubContext("the ranking failed")
    m = module(asset)
    run(m.before_turn(ctx))
    run(m.before_turn(ctx))
    assert len(ctx.asked) == 2 and m.candidates() == [] and m.ranking is None
    assert ctx.board.notes[0] == (ranking_module.FAILED_NOTE.format(reason="the ranking failed"), "ranking")
    own = [{asset.targets[0]: 1, "cites": []}]
    assert m.step_problems(commit_step(asset, 1), 0, state(asset, own)) == []
    commit = asset.row(asset.tool(commits_by_candidate=True))
    assert run(m.before_step(commit_step(asset, 1), commit, ctx)) == {"judgment": None}
    assert [f["reason"] for f in m.to_json()["failures"]] == ["the ranking failed"] * 3


# ----- the reads that the ranking names -----
def test_the_batch_rule_the_declaration_and_the_switches(asset):
    """The module part: the reads that the ranking names under each setting of the switch reads, the form of the ranking each
    asks for, and the switches that the module owns."""
    first, second, third = asset.series[0], asset.series[1], asset.series[-1]
    held = ranking(asset, ((asset.targets[0],), 1, 1.0), read_first=True, separating_test={"sensor_group": second, "cycles": 2},
                   read_batch=[{"sensor_group": third, "cycles": 1}, first],
                   elimination=[{"sensor_group": first, "ec2_per_cost": 0.01}, {"sensor_group": third, "ec2_per_cost": 0.03}])
    named = {}
    for reads in ("gain", "separating", "ec2"):
        m = module(asset, reads=reads)
        m.ranking = held
        named[reads] = (m.named_reads(), m.detail())
    assert named == {"gain": (("batch", [(third, 1), (first, 1)]), "compact"), "separating": (("separating", [(second, 2)]), "summary"),
                     "ec2": (("ec2", [(third, 1)]), "summary")}
    m = module(asset, reads="ec2")
    m.ranking = {**held, "elimination": [{"sensor_group": first, "ec2_per_cost": 0.0}], "read_batch": []}
    assert m.named_reads() == ("separating", [(second, 2)])
    m.ranking = {**held, "read_first": False}
    assert m.named_reads() is None
    assert {s.name for s in SWITCHES if s.owner == "ranking"} == set(RankingModule.switches)


def test_the_agent_reads_the_flag_under_its_new_name_alone(asset):
    old = "insufficient" + "_evidence"
    m = module(asset)
    m.ranking = ranking(asset, ((asset.targets[0],), 1, 1.0), read_first=True, separating_test={"sensor_group": asset.series[0], "cycles": 1})
    assert m.read_first() and m.named_reads() == ("separating", [(asset.series[0], 1)])
    m.ranking = {(old if key == "read_first" else key): value for key, value in m.ranking.items()}
    assert not m.read_first() and m.named_reads() is None


# ----- the board -----
def test_the_board_shows_the_advice_of_the_server_and_the_rank_call_asks_for_its_form(asset):
    advised = ranking(asset, ((asset.targets[0],), 1, 1.0), advice={"action": "read", "sensor_group": asset.series[1], "cycles": 5})
    ctx = StubContext(advised)
    m = module(asset)
    run(m.before_turn(ctx))
    shown = {s["heading"]: s["rows"] for s in m.sections(ctx.board)}
    assert shown["Advice"] == [f"Advice of the server: read {asset.series[1]} for 5"]
    assert f"Ranking ({asset.tool(kind='ranking')})" in shown and all(s["place"] == "advice" for s in m.sections(ctx.board))
    run(module(asset, reads="ec2").before_turn(ctx))
    assert ctx.asked[-1] == ("ranking", {"detail": "summary"})
    tool = asset.tool(kind="ranking")
    bare = dataclasses.replace(asset.table, tools={**asset.table.tools, tool: dataclasses.replace(asset.row(tool), call={})})
    run(RankingModule({"ranking": (tool, {})}, bare, Options()).before_turn(ctx))
    assert ctx.asked[-1] == ("ranking", {})  # a row whose call maps no detail gets no input


def test_the_candidate_plans_follow_the_switches_branches_and_single_hypothesis(asset):
    a, b = asset.targets[0], asset.targets[1]
    held = ranking(asset, ((a,), 1, 0.6), ((b,), 1, 0.4), branches=[
        {"ranks": [1], "faulty_set": [a], "repair_plan": {"plan_prediction_id": "pred/plan/1", "steps": [{"component": a}]}},
        {"ranks": [2], "faulty_set": [b], "repair_plan": {"plan_prediction_id": "pred/plan/2", "steps": [{"component": b}]}}])
    rows = {}
    for options in ({}, {"single_hypothesis": True}, {"branches": False}):
        m = module(asset, **options)
        m.ranking = held
        rows[tuple(options)] = {s["heading"]: s["rows"] for s in m.sections(None)}.get("Candidate plans")
    assert rows[()] == [f"ranks [1]: repair ({a}) warrant pred/plan/1", f"ranks [2]: repair ({b}) warrant pred/plan/2"]
    assert rows[("single_hypothesis",)] == rows[()][:1] and rows[("branches",)] is None


def test_the_ranking_adds_the_evidence_of_a_ranked_candidate_to_its_commit_and_knows_its_identifiers(asset):
    a, b = asset.targets[0], asset.targets[1]
    m = module(asset)
    plan = {"plan_prediction_id": "pred/plan/1", "steps": [{"component": a, "prediction_id": "pred/1"}]}
    m.ranking = ranking(asset, ((a,), 1, 0.6), ((b,), 1, 0.4), branches=[{"ranks": [1], "repair_plan": plan}])
    commit = asset.row(asset.tool(commits_by_candidate=True))
    assert m.evidence_for(commit_step(asset, 2), commit) == [f"obs/2/{asset.series[0]}"]
    assert m.evidence_for(commit_step(asset, 3), commit) == []  # a candidate of the model's own
    finish = asset.row(next(n for n, r in asset.table.tools.items() if r.ends))
    assert m.evidence_for(commit_step(asset, 1), finish) == []
    assert m.known_ids() == {"obs/1/all", f"obs/1/{asset.series[0]}", f"obs/2/{asset.series[0]}", "pred/plan/1", "pred/1"}


# ----- the reserve -----
def test_the_reserve_is_the_plan_of_the_first_candidate(asset):
    """The module part: the reserve is the repair plan of the branch of the first candidate, without the targets whose repair is
    open, handed to the walk as repair writes; without branches it is the faulty set of the first candidate, which the walk
    prices with its visit."""
    a, b = asset.targets[0], asset.targets[1]
    ledger = StubLedger()
    m = module(asset)
    m.ranking = ranking(asset, ((a, b), 1, 0.6), ((b,), 1, 0.4), branches=[
        {"ranks": [2], "repair_plan": {"steps": [{"component": b}]}},
        {"ranks": [1], "repair_plan": {"steps": [{"component": b}, {"component": a}]}}])
    repair = asset.tool(write="repair")
    target = asset.row(repair).target
    assert m.reserve(ledger) == Needs(price=2.0, time=0, calls=2)
    assert ledger.walks[-1].repairs == [(repair, {target: b}), (repair, {target: a})]
    ledger.open = {b: 7}
    assert m.reserve_targets(ledger) == [a]
    m.ranking = {key: value for key, value in m.ranking.items() if key != "branches"}
    ledger.open = {}
    assert m.reserve_targets(ledger) == sorted([a, b])
