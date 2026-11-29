"""The ranking module, of the advice kind ranking (CausalDiagnosis/docs/general-agent-plan.md, section Advice modules). It holds
everything that reads a ranking: when it asks the ranking, the candidates that take the first ranks, the forms it judges on an
observe step and on a commit write, what it prints on the board, the identifiers it adds to a write, its rules of the check, the
reserve for the repair and its switches. It asks for the tool of its kind through ctx.ask and hands named inputs; the key call
of the row of that tool says which argument takes which, so the module names no tool and no argument. It reads the fields of the
answer of its kind, as the backend interface of the diagnostics server names them.

Two parts are named placeholders that the ported advice lines fill: advice_lines, the lines of advice that the board prints, and
the rows of the schedule, which wait for the schedule of the candidate plans."""
from functools import partial

from CausalDiagnosis.agents.Causal_Diagnosis_Agent_next.agent_options import Options
from CausalDiagnosis.agents.Causal_Diagnosis_Agent_next.plan import readers
from CausalDiagnosis.agents.Causal_Diagnosis_Agent_next.plan.expectations import Form

KIND = "ranking"
OBSERVE_FORMS = ("top_rank", "top_mass_at_least", "effective_at_most")  # judged on a step of the role observe
COMMIT_FORMS = ("top_rank",)  # judged on a commit write with candidate arguments
DEFAULT_COMMIT_TOP_RANK = 1  # a commit by a ranked candidate without an expectation expects the candidate on top
# the shape of each expectation key as the plan page states it (section The plan, the forms): top_rank a count of at least 1,
# top_mass_at_least a number from 0 to 1, effective_at_most a number of at least 1; the reader of a key is bound to these bounds
SHAPES = {"top_rank": {"type": "integer", "minimum": 1},
          "top_mass_at_least": {"type": "number", "minimum": 0, "maximum": 1},
          "effective_at_most": {"type": "number", "minimum": 1}}
# the shape text of each key, which the line of a tool prints with its shape, per kind of step that states it
SHAPE_TEXTS = {"observe": {"top_rank": "rank in the current ranking, at least 1", "top_mass_at_least": "mass from 0 to 1",
                           "effective_at_most": "number of hypotheses, at least 1"},
               "commit": {"top_rank": "the rank of the candidate on top when the write is made, at least 1"}}
# the form of the ranking that a run asks for: compact where the reads follow the read batch of the server, else the long form,
# whose fields the other settings of the switch reads read
DETAIL = {"gain": "compact"}
LONG_DETAIL = "summary"
# the placeholders of this module, each the name of what fills it
PLACEHOLDERS = ("advice_lines", "schedule_rows")

BLOCK = (
    "Advice: the ranking. Before a planning turn in which the evidence or the clock moved, the controller asks {tool} and shows the "
    "answer as advice. The ranking lists the candidate answers now with their posterior mass, the effective number of hypotheses of "
    "the belief, and the decision fields of the server's rule: read_first, the separating test with its price and expected loss, "
    "and the expected loss of acting now. Per {series} it gives the information gain of one {unit} and that gain per unit cost, "
    "which ranks the reads, the server's read batch, and the lines of advice: the reads to take while the ranking says read first, "
    "the repair plan to act on and, after a refuted plan, the other plan."
)
BLOCK_PLANS = (
    " The table of candidate plans, when present, walks each ranked candidate forward: its confirm test, its repair plan with the "
    "warrant that every repair write of the plan cites, the {units} to a restored {short}, the predicted recovery if acted, and the "
    "expected loss and the cost both ways."
)
BLOCK_RANKS = (
    " The ranked candidates take the first ranks and yours follow them. It is advice: you decide every step, and the controller "
    "makes only those your plan names. You never write a probability of your own: every number of the ranking comes from the "
    "board. The advised reads are the read the server advises. The advised repair plan is the rank the server advises to commit, "
    "with one repair write for each of its faulty {targets}. A step of the role observe can expect {{\"top_rank\": <rank in the "
    "current ranking>, \"top_mass_at_least\": <mass>}}: after the observation, the set of faulty {targets} of the candidate at that "
    "rank should be the set on top of the new ranking, with at least that mass."
)
BLOCK_COMMIT = " A step of {commit} can expect {{\"top_rank\": <the rank of the candidate on top when the write is made>}}."
BLOCK_SCHEDULE = (
    " The schedule on the board, when one is shown, lists the reads that the server names and the reads that several candidate "
    "plans share, each once with the plans it serves, and after a refuted plan what each remaining plan still needs."
)
BOARD_SENTENCE = ("The advice of {tool} stands under Ranking: the ranked candidates with their mass, the decision fields, the gain "
                  "per {series}, the advice of the server and, when present, the candidate plans.")
FAILED_NOTE = "the ranking failed: {reason}"
NOT_READ = "the answer of the ranking could not be read"
OUTSIDE_RANKS = "expect.top_rank: rank {rank} is not a ranked candidate; the ranking holds {count}"
NO_RANKING = "expect.top_rank: no ranking is on the board"
COMMIT_BEFORE_RANKING = "candidate: rank {rank} is a ranked candidate, and no ranking is on the board yet"
TOP_SET = ("after the observation the faulty set on top is ({top}), not that of the planned rank {rank} ({want})")
TOP_MASS = "after the observation the mass of the set on top is {mass}, below the expected {floor}"
EFFECTIVE = ("after the observation the belief holds {effective} effective hypotheses, more than the {ceiling} expected, so the "
             "observation eliminated less than expected")
TOP_COMMIT = "the ranking's top is ({top}), not the planned candidate of rank {rank} ({want})"
UNKNOWN_RANK = "the planned ranking holds no candidate of rank {rank}"


def _fmt(value):
    return "unknown" if value is None else f"{float(value):.3f}"


def _plural(word):
    return word if word.endswith("s") else f"{word}s"


def faulty_set(candidate):
    """The sorted targets of the faults of a ranked candidate."""
    return sorted(str(fault.get("component")) for fault in candidate.get("faults") or [] if isinstance(fault, dict))


def _set_text(targets):
    return ", ".join(targets) or "none"


def _mass(value):
    return float(value) if isinstance(value, (int, float)) and not isinstance(value, bool) else None


def _form(key, text):
    """The form of an expectation key: the reader of its value, called with the value alone and bound to the bounds of its
    shape, and the shape with its shape text as its schema."""
    shape, name = SHAPES[key], f"expect.{key}"
    if shape["type"] == "integer":
        reader = partial(readers.read_count, minimum=shape["minimum"], name=name)
    else:
        reader = partial(readers.read_number, low=shape.get("minimum"), high=shape.get("maximum"), name=name)
    return Form(reader, {**shape, "description": text})


def _series_read(item):
    """(series, units) of an item of the read batch, an object with its series or a bare series name; None for anything else."""
    if isinstance(item, str):
        return (item, 1)
    if isinstance(item, dict) and item.get("sensor_group"):
        return (item["sensor_group"], int(item.get("cycles") or 1))
    return None


def advice_lines(module, board):
    """A placeholder: the lines of advice of the ranking, which the ported advice lines fill. Empty until then."""
    return []


def schedule_rows(module, board):
    """A placeholder: the rows of the schedule of the candidate plans, which wait for the schedule. Empty until then."""
    return []


class RankingModule:
    kinds = ("ranking",)
    switches = ("branches", "single_hypothesis", "reads")

    def __init__(self, tools, table, options):
        self.tool, self.record = tools[KIND]
        self.table = table
        self.row = table.tools[self.tool]
        self.options = options if options is not None else Options()
        self.ranking = None  # the result of the latest answer that could be read
        self.planned = None  # the ranking that the board showed when the last planning turn began
        self.basis = None  # the stamp of the episode at which the held ranking was asked
        self.closed = set()  # the keys of every closed repair seen
        self.asks = []  # {"moment", "stamp", "failed"} of every ask
        self.failures = []

    # ----- the prompt -----
    def blocks(self):
        """Its block of the system prompt and its sentence of BOARD, with the tool of the kind and the terms of the vocabulary."""
        vocabulary = self.table.declaration.vocabulary
        terms = vocabulary.terms or {}
        words = {"tool": self.tool, "series": terms.get("series", "series"), "unit": terms.get("time_unit", "unit"),
                 "units": _plural(terms.get("time_unit", "unit")), "short": vocabulary.short_noun or vocabulary.noun,
                 "targets": _plural(terms.get("target", "target"))}
        block = BLOCK.format(**words)
        if self.options.branches:
            block += BLOCK_PLANS.format(**words)
        block += BLOCK_RANKS.format(**words)
        commits = self._commit_tools()
        if commits:
            block += BLOCK_COMMIT.format(commit=" or ".join(commits))
        block += BLOCK_SCHEDULE
        return [block, BOARD_SENTENCE.format(**words)]

    def _commit_tools(self):
        return [name for name in self.table.commit_tools() if self.table.tools[name].candidate]

    # ----- the forms and the rules of the check -----
    def forms(self, row):
        """The expectation keys it judges for a step of this row, each with the reader of its value and its shape."""
        if row.role == "observe":
            return {key: _form(key, SHAPE_TEXTS["observe"][key]) for key in OBSERVE_FORMS}
        if row.commits and row.candidate:
            return {key: _form(key, SHAPE_TEXTS["commit"][key]) for key in COMMIT_FORMS}
        return {}

    def step_problems(self, step, index, state):
        """Its rules of the check: a top_rank outside the ranked candidates, and a commit by a ranked candidate before any
        ranking. A rank past the ranked candidates names a candidate of the model's own and is no ranked one."""
        problems = []
        ranked = self.ranked()
        rank = step.expect.get("top_rank") if isinstance(step.expect, dict) else None
        if isinstance(rank, int) and not isinstance(rank, bool):
            if not ranked:
                problems.append(NO_RANKING)
            elif not 1 <= rank <= len(ranked):
                problems.append(OUTSIDE_RANKS.format(rank=rank, count=len(ranked)))
        row = state.table.tools.get(step.tool) if state is not None else None
        if row is not None and row.commits and row.candidate and step.candidate is not None and self.ranking is None:
            own = len(getattr(state.plan, "candidates", None) or [])
            if step.candidate > own:
                problems.append(COMMIT_BEFORE_RANKING.format(rank=step.candidate))
        return problems

    # ----- the candidates and the identifiers -----
    def ranked(self):
        """The ranked candidates of the held ranking as the answer gives them, in the order of their ranks."""
        rows = [c for c in (self.ranking or {}).get("candidates") or [] if isinstance(c, dict)]
        return [dict(c) for c in sorted(rows, key=lambda c: c.get("rank") if isinstance(c.get("rank"), int) else len(rows) + 1)]

    def candidates(self):
        """The ranked candidates, which take the first ranks, each in the form of a candidate of a plan: the arguments that state
        the answer, read from its combination, its rank, its mass and the identifiers it cites."""
        names = list(dict.fromkeys(name for tool in self._commit_tools() for name in self.table.tools[tool].candidate))
        out = []
        for rank, candidate in enumerate(self.ranked(), 1):
            combination = candidate.get("combination") if isinstance(candidate.get("combination"), dict) else {}
            answer = {name: combination[name] for name in names if name in combination}
            # an argument that states the answer keeps its value over the rank and the mass; cites is the key of the plan's form
            out.append({"rank": rank, "mass": _mass(candidate.get("probability")), **answer,
                        "cites": [i for i in candidate.get("evidence_ids") or [] if isinstance(i, str)]})
        return out

    def known_ids(self):
        """The identifiers of the held ranking that a step may cite: its evidence identifiers, those of each candidate, and the
        prediction identifiers of the repair plans of its branches."""
        ranking = self.ranking or {}
        ids = set(i for i in ranking.get("evidence_ids") or [] if isinstance(i, str))
        for candidate in self.ranked():
            ids.update(i for i in candidate.get("evidence_ids") or [] if isinstance(i, str))
        for branch in self.branches():
            plan = branch.get("repair_plan")
            if isinstance(plan, dict):
                ids.update(i for i in [plan.get("plan_prediction_id")] if isinstance(i, str))
                steps = [s for s in plan.get("steps") or [] if isinstance(s, dict)]
                ids.update(s["prediction_id"] for s in steps if isinstance(s.get("prediction_id"), str))
        return ids

    def evidence_for(self, step, row):
        """The identifiers it adds to the evidence of a write that fills an argument from evidence: for a commit by a ranked
        candidate, the evidence of that candidate in the held ranking."""
        if "evidence" not in (row.fills or {}).values() or step.candidate is None:
            return []
        ranked = self.ranked()
        if not 1 <= step.candidate <= len(ranked):
            return []
        return [i for i in ranked[step.candidate - 1].get("evidence_ids") or [] if isinstance(i, str)]

    # ----- the fields of the ranking -----
    def branches(self):
        return [b for b in (self.ranking or {}).get("branches") or [] if isinstance(b, dict)]

    def branch(self, rank):
        """The branch of the candidate of this rank: a branch lists in ranks every candidate of its faulty set."""
        return next((b for b in self.branches() if rank in (b.get("ranks") or [b.get("rank")])), None)

    def read_first(self):
        """The flag of the ranking that says read first, read under its name alone."""
        return bool((self.ranking or {}).get("read_first"))

    def top_set(self, ranking=None):
        """(faulty set, mass) of the set that holds the most mass, the mass summed over every combination of the set: the set
        masses of the answer where it carries them, else the sum over the ranked candidates of the set."""
        ranking = self.ranking if ranking is None else ranking
        masses = [m for m in (ranking or {}).get("set_masses") or [] if isinstance(m, dict)]
        if masses:
            best = max(masses, key=lambda m: float(m.get("mass") or 0.0))
            return sorted(str(t) for t in best.get("faulty_set") or []), float(best.get("mass") or 0.0)
        sums = {}
        for candidate in (ranking or {}).get("candidates") or []:
            if isinstance(candidate, dict):
                key = tuple(faulty_set(candidate))
                sums[key] = sums.get(key, 0.0) + float(candidate.get("probability") or 0.0)
        if not sums:
            return None, None
        best = max(sums, key=lambda key: sums[key])
        return list(best), sums[best]

    def named_reads(self):
        """(source, [(series, units)]) of the reads that the ranking names while it says read first, or None while it does not:
        the read batch under gain, the read with the largest edge cut per unit cost under ec2, and the separating test under
        separating or whenever the setting names none, the source then separating."""
        if self.ranking is None or not self.read_first():
            return None
        reads = self.options.reads
        if reads == "gain":
            source, named = "batch", [r for r in map(_series_read, self.ranking.get("read_batch") or []) if r]
        elif reads == "ec2":
            rows = [e for e in self.ranking.get("elimination") or [] if isinstance(e, dict) and (e.get("ec2_per_cost") or 0) > 0]
            best = max(rows, key=lambda e: e["ec2_per_cost"]) if rows else None
            source, named = "ec2", [r for r in [_series_read(best)] if r] if best else []
        else:
            source, named = "separating", []
        if not named:
            test = self.ranking.get("separating_test")
            source, named = "separating", [r for r in [_series_read(test)] if r] if isinstance(test, dict) else []
        return source, named

    # ----- the reserve for the repair -----
    def reserve_targets(self, ledger):
        """The targets that the reserve repairs: the repair plan of the branch of the first candidate, or the faulty set of the
        first candidate where the ranking holds no branch, without the targets whose repair is open."""
        branch = self.branch(1)
        if branch is not None:
            plan = branch.get("repair_plan")
            steps = plan.get("steps") if isinstance(plan, dict) else plan
            targets = [s.get("component") for s in steps or [] if isinstance(s, dict)] or list(branch.get("faulty_set") or [])
        else:
            ranked = self.ranked()
            targets = faulty_set(ranked[0]) if ranked else []
        opened = set((ledger.open_targets() or {}).keys())
        return [t for t in targets if t not in opened]

    def reserve(self, ledger):
        """The Needs of the repair that a read leaves room for: the repair writes of the reserve targets on a walk of the
        ledger."""
        repair = next(iter(self.table.of_write("repair")), None)
        if repair is None:
            return None
        row = self.table.tools[repair]
        writes = [(row, {row.target: target}) for target in self.reserve_targets(ledger)]
        return ledger.walk().needs(writes)

    # ----- when it asks -----
    def _stamp(self, ctx):
        """What moves the ranking: the observations, the closed repairs and the clock."""
        for pending in ctx.ledger.pending() or []:
            key = pending.get("key") if isinstance(pending, dict) else None
            if key is not None:
                self.closed.add(str(key))
        return (len(ctx.board.observations or []), len(self.closed), (ctx.ledger.status() or {}).get("time"))

    def stale(self, ctx):
        """Whether the held ranking predates the observations, the closed repairs or the clock of the episode."""
        return self.ranking is None or self.basis != self._stamp(ctx)

    def _ready(self, ctx):
        """The ranking is asked once the facts are answered where the table holds a facts tool."""
        return self.table.facts_tool() is None or ctx.board.facts is not None

    def detail(self):
        return DETAIL.get(self.options.reads, LONG_DETAIL)

    async def _ask(self, ctx, moment):
        stamp = self._stamp(ctx)
        inputs = {"detail": self.detail()} if "detail" in (self.row.call or {}) else {}
        answer = await ctx.ask(KIND, inputs)
        result = answer.get("result") if isinstance(answer, dict) else None
        reason = answer.get("refused") if isinstance(answer, dict) else None
        if reason is None and not isinstance(result, dict):
            reason = NOT_READ
        if reason is None and isinstance(result.get("error"), str):
            reason = result["error"]
        self.asks.append({"moment": moment, "stamp": list(stamp), "failed": reason is not None})
        if reason is not None:
            self.failures.append({"moment": moment, "reason": str(reason)})
            ctx.board.add_note(FAILED_NOTE.format(reason=reason), tie=KIND)
            return None
        self.ranking, self.basis = result, stamp
        return result

    async def before_turn(self, ctx):
        """Before a planning turn: the ranking asked where it is stale, and the ranking that the plan is made on kept."""
        if self._ready(ctx) and self.stale(ctx):
            await self._ask(ctx, "turn")
        self.planned = self.ranking

    async def before_step(self, step, row, ctx):
        """Before a commit write: the ranking asked where it is stale, and the expectation of the write judged on it. Writes no
        fill; the judgment of a commit by a ranked candidate stands under judgment, None where nothing is judged."""
        if not row.commits:
            return {}
        if self._ready(ctx) and self.stale(ctx):
            await self._ask(ctx, "commit")
        return {"judgment": self._judge_commit(step, row)}

    async def after_batch(self, steps, answers, ctx):
        """Once after a batch: one ranking for the whole batch, then the judgment of the forms of every observe step on it. A
        standing observe step, which made no call, is judged on the held ranking, asked again only where it is stale. A commit
        write was judged before it was made and is not judged again."""
        before = self.planned if self.planned is not None else self.ranking
        made = any(a is not None for a in answers)
        if self._ready(ctx) and (made or self.stale(ctx)):
            await self._ask(ctx, "batch" if made else "standing")
        return [self._judge_observe(step, before) for step in steps]

    async def on_pending(self, pending, observation, ctx):
        """Before a closed repair is verified: the ranking asked where it is stale. The module gives no verdict."""
        if self._ready(ctx) and self.stale(ctx):
            await self._ask(ctx, "verification")
        return None

    # ----- the judgments -----
    def _judge_observe(self, step, before):
        row = self.table.tools.get(step.tool)
        expect = step.expect if isinstance(step.expect, dict) else {}
        keys = [k for k in OBSERVE_FORMS if k in expect]
        if row is None or row.role != "observe" or not keys or self.ranking is None:
            return None
        top, mass = self.top_set()
        effective = self.ranking.get("effective_hypotheses")
        observed = {"top_set": top, "top_set_mass": mass, "effective_hypotheses": effective}
        tolerance = self.options.expectation_tolerance
        if "top_rank" in expect:
            ranked = [c for c in (before or {}).get("candidates") or [] if isinstance(c, dict)]
            want = next((c for c in ranked if c.get("rank") == expect["top_rank"]), None)
            if want is None:
                return {"ok": False, "reason": UNKNOWN_RANK.format(rank=expect["top_rank"]), "observed": observed}
            if faulty_set(want) != top:
                return {"ok": False, "observed": observed,
                        "reason": TOP_SET.format(top=_set_text(top), rank=expect["top_rank"], want=_set_text(faulty_set(want)))}
        floor = expect.get("top_mass_at_least")
        if floor is not None and mass is not None and mass < floor - tolerance:
            return {"ok": False, "reason": TOP_MASS.format(mass=_fmt(mass), floor=_fmt(floor)), "observed": observed}
        ceiling = expect.get("effective_at_most")
        if ceiling is not None and effective is not None and effective > ceiling * (1 + tolerance):
            return {"ok": False, "reason": EFFECTIVE.format(effective=_fmt(effective), ceiling=_fmt(ceiling)), "observed": observed}
        return {"ok": True, "reason": None, "observed": observed}

    def _judge_commit(self, step, row):
        """A commit by a ranked candidate expects the candidate of rank top_rank of the planned ranking on top of the ranking
        when the write is made, rank 1 where the step names no expectation."""
        if not row.candidate or step.candidate is None or self.ranking is None:
            return None
        planned = [c for c in (self.planned or self.ranking).get("candidates") or [] if isinstance(c, dict)]
        if step.candidate > len(planned):
            return None  # a candidate of the model's own
        rank = (step.expect or {}).get("top_rank", DEFAULT_COMMIT_TOP_RANK)
        want = next((c for c in planned if c.get("rank") == rank), None)
        ranked = self.ranked()
        top = ranked[0] if ranked else None
        observed = {"top": None if top is None else top.get("combination"), "top_mass": None if top is None else top.get("probability")}
        if want is None:
            return {"ok": False, "reason": UNKNOWN_RANK.format(rank=rank), "observed": observed}
        if top is None or top.get("combination") != want.get("combination"):
            return {"ok": False, "observed": observed,
                    "reason": TOP_COMMIT.format(top=_set_text(faulty_set(top or {})), rank=rank, want=_set_text(faulty_set(want)))}
        return {"ok": True, "reason": None, "observed": observed}

    # ----- the board -----
    def sections(self, board):
        """What it prints on the board, each {"place", "heading", "rows"}: the ranking with its decision fields, the gain per
        series, the advice of the server and the lines of advice, the candidate plans and the schedule."""
        if self.ranking is None:
            return []
        ranking = self.ranking
        rows = [f"rank {c.get('rank')}: ({_set_text(faulty_set(c))}) mass {_fmt(c.get('probability'))}" for c in self.ranked()]
        if ranking.get("effective_hypotheses") is not None:
            rows.append(f"effective hypotheses {_fmt(ranking['effective_hypotheses'])}")
        rows.append(f"read_first {self.read_first()}")
        test = ranking.get("separating_test")
        if isinstance(test, dict) and _series_read(test):
            series, units = _series_read(test)
            rows.append(f"separating test {series} x{units}, price {_fmt(test.get('price'))}, expected loss {_fmt(test.get('expected_loss'))}")
        if ranking.get("expected_loss_act") is not None:
            rows.append(f"expected loss of acting now {_fmt(ranking['expected_loss_act'])}")
        sections = [{"place": "advice", "heading": f"Ranking ({self.tool})", "rows": rows}]
        gains = [f"{e.get('sensor_group')}: gain {_fmt(e.get('information_gain'))}, per unit cost {_fmt(e.get('ig_per_cost'))}"
                 for e in ranking.get("elimination") or [] if isinstance(e, dict)]
        batch = [r for r in map(_series_read, ranking.get("read_batch") or []) if r]
        if batch:
            gains.append("read batch " + ", ".join(f"{s} x{u}" for s, u in batch))
        if gains:
            sections.append({"place": "advice", "heading": "Gain per series", "rows": gains})
        advised = ranking.get("advice")
        lines = []
        if isinstance(advised, dict) and advised.get("action"):
            read = _series_read(advised)
            what = f"{advised['action']} {read[0]} for {read[1]}" if read and advised["action"] == "read" else str(advised["action"])
            lines.append(f"Advice of the server: {what}")
        lines += advice_lines(self, board)
        if lines:
            sections.append({"place": "advice", "heading": "Advice", "rows": lines})
        if self.options.branches and self.branches():
            branches = self.branches()[:1] if self.options.single_hypothesis else self.branches()
            plans = []
            for branch in branches:
                plan = branch.get("repair_plan")
                steps = plan.get("steps") if isinstance(plan, dict) else plan
                targets = [s.get("component") for s in steps or [] if isinstance(s, dict)] or list(branch.get("faulty_set") or [])
                prediction = plan.get("plan_prediction_id") if isinstance(plan, dict) else None
                plans.append(f"ranks {branch.get('ranks') or [branch.get('rank')]}: repair ({_set_text([str(t) for t in targets])})"
                             + (f" warrant {prediction}" if prediction else ""))
            sections.append({"place": "advice", "heading": "Candidate plans", "rows": plans})
        schedule = schedule_rows(self, board)
        if self.options.parallel and schedule:
            sections.append({"place": "advice", "heading": "Schedule", "rows": schedule})
        return sections

    def to_json(self):
        return {"kind": KIND, "tool": self.tool, "asks": [dict(a) for a in self.asks], "failures": [dict(f) for f in self.failures],
                "ranking": self.ranking, "switches": {name: getattr(self.options, name) for name in self.switches}}
