"""The rules of the check, one function per row of the table of the check of CausalDiagnosis/docs/general-agent-plan.md, in its
order, each rule(step, index, state) -> list[str] with state the WalkState of plan_check. A reason belongs to its step unless the
rule says it belongs to the whole plan. A rule whose key no row states, whose card the asset does not hold, or whose limit the
episode does not set gives no reason. Beside them, standing(step, index, state) says whether a step stands, which the check asks
for every step of its walk and the loop again before every call; a call with nothing new is one of its clauses, so no rule
function stands for it."""

from jsonschema import Draft202012Validator
from referencing import Registry
from referencing.exceptions import NoSuchResource

from . import messages
from .plan_schema import OWN_STEPS, Standing
from .preparation import MISSING, expand_step as _expand_step, fact_value as _fact_value
from .readers import copy_json as _copy_json, read_count as _read_count


def _no_remote_resource(uri):
    raise NoSuchResource(ref=uri)


def _row(step, state):
    return state.table.tools.get(step.tool)


def _seen(tool, state):
    return (any(previous.tool == tool for previous in state.earlier)
            or bool(state.board.holds_answer(tool, None))
            or tool == state.table.facts_tool() and state.board.facts is not None
            or state.commitment is not None and state.commitment.get("tool") == tool)


def _choices(source, state):
    return _fact_value(state.board.facts, source)


def _contains(values, value):
    if not isinstance(values, (dict, list, tuple)):
        return False
    return any(value == choice and isinstance(value, bool) == isinstance(choice, bool) for choice in values)


def standing(step, index, state):
    """The Standing of a step whose effect already stands on the board, so that it makes no call and does not stop the plan, or
    None. A step stands under one of five clauses: episode_answer (a call of the facts tool or of a knowledge tool whose answer for
    the same arguments the board holds or an earlier step of the plan makes), surface_answer (a call of a tool that a binding
    needs first, the facts tool aside, answered, where no time passes), nothing_new and state_holds (as StepCost.stands of the
    walk states them), and same_commitment (a commit write equal to the commitment that stands). A step that known_tool,
    arguments, expectation or candidate_rank refuses does not stand, and a repair write, a wait and the write that ends the
    episode never stand, since no clause covers them."""
    row = _row(step, state)
    if row is None or row.write == "repair" or row.waits or row.ends:
        return None
    if known_tool(step, index, state) or arguments(step, index, state) or expectation(step, index, state) or candidate_rank(step, index, state):
        return None
    call = f"{step.tool}({step.args})"
    if row.facts or row.role == "knowledge":
        calls = _expand_step(step, state.table, state.board.facts)
        if all(state.board.holds_answer(item.tool, item.args)
               or any(old.tool == item.tool and old.args == item.args for old in state.earlier) for item in calls):
            return Standing("episode_answer", messages.STANDS_EPISODE.format(call=call))
    binding = state.table.declaration.binding
    if binding is not None and state.ledger.status().get("time") is None and state.board.holds_answer(step.tool, step.args):
        needed = {name for tool in state.table.tools for name in binding.needs(tool)}
        if step.tool in needed and not row.facts:
            return Standing("surface_answer", messages.STANDS_SURFACE.format(call=call))
    if row.commits and state.commitment is not None:
        held = state.commitment
        own = {name: value for name, value in step.args.items() if name not in row.fills}
        previous = {name: value for name, value in held.get("args", {}).items() if name not in row.fills}
        if held.get("tool") == step.tool and previous == own:
            return Standing("same_commitment", messages.STANDS_COMMITMENT.format(commitment=held))
    cost = state.cost
    if cost.stands == "nothing_new" and row.role == "observe" and row.series:
        series = step.args.get(row.series)
        terms = state.table.declaration.vocabulary.terms
        template = (messages.STANDS_NOTHING_NEW if state.ledger.status().get("time") is None
                    else messages.STANDS_NOTHING_RECORDED)
        reason = template.format(name=series, time_unit=terms.get("time_unit", "unit"),
                                 series=terms.get("series", row.series))
        collapsed = [item["n"] for item in getattr(state.board, "collapsed_rows", ()) if item.get("series") == series]
        if collapsed and state.board.options.recall:
            reason += messages.STANDS_COLLAPSED.format(first=min(collapsed), last=max(collapsed), recall_step="recall")
        return Standing("nothing_new", reason)
    if cost.stands == "state_holds" and row.write == "state":
        return Standing("state_holds", messages.STANDS_STATE.format(
            state=state.table.declaration.vocabulary.terms.get("state", "state"), value=row.sets))
    return None


def known_tool(step, index, state):
    """Reads the table; refuses a step that names a tool outside the table."""
    return [] if (step.tool in state.table.tools and state.table.tools[step.tool].role != "advice") or step.tool in OWN_STEPS else [messages.KNOWN_TOOL.format(
        tool=step.tool, names=", ".join((*state.table.tools, *OWN_STEPS)))]


def arguments(step, index, state):
    """Reads the schema, the key values with the facts, the key minimum; refuses a step whose arguments its tool does not take."""
    row = _row(step, state)
    if row is None:
        return []
    schema = _copy_json(row.schema)
    properties = schema.get("properties", {})
    reasons = [f"{name} is no argument of {step.tool}" for name in step.args if name not in properties]
    deferred = state.board.facts is None
    skip = set(row.fills)
    if deferred:
        skip.update(row.omitted)
    if row.each and row.each not in step.args:
        skip.add(row.each)
    schema["required"] = [name for name in schema.get("required", ()) if name not in skip]
    try:
        validator = Draft202012Validator(schema, registry=Registry(retrieve=_no_remote_resource))
        for error in validator.iter_errors(step.args):
            name = ".".join(str(part) for part in error.path) or step.tool
            if error.validator == "required":
                missing = [key for key in error.validator_value if key not in error.instance]
                reasons.extend(f"{key} is a required argument of {step.tool}" for key in missing)
            elif error.validator == "type":
                reasons.append(f"{name} must be of type {error.validator_value}")
            else:
                reasons.append(f"{name} must satisfy the tool's {error.validator} constraint")
    except RecursionError:
        reasons.append(f"{step.tool} arguments exceed the schema validator's recursion limit")
    except Exception as error:
        reasons.append(f"{step.tool} schema could not be evaluated locally ({type(error).__name__})")
    for name, minimum in row.minimum.items():
        if name in step.args:
            _value, reason = _read_count(step.args[name], minimum, name)
            if reason:
                reasons.append(f"{name} {reason}")
    for name, source in row.values.items():
        if name not in step.args or state.board.facts is None and isinstance(source, str):
            continue
        values = _choices(source, state)
        if values is MISSING:
            reasons.append(f"public facts do not define the values of {step.tool}.{name}")
        elif not _contains(values, step.args[name]):
            reasons.append(f"{name} must be one of {values}")
    return list(dict.fromkeys(reasons))


def facts_first(step, index, state):
    """Reads the key facts, values and omitted where they need the facts, a need of the binding that is the facts tool, and the
    walk where the price or the time needs the facts; refuses a step, before the facts tool is answered, whose arguments or
    price need its answer, but for a knowledge read that stands after the facts tool in the same plan."""
    row = _row(step, state)
    if row is None or row.facts or state.board.facts is not None:
        return []
    facts = state.table.facts_tool()
    if row.role == "knowledge" and facts and _seen(facts, state):
        return []
    paths = [name for name, source in row.values.items() if isinstance(source, str)]
    paths += [name for name, source in row.omitted.items() if not source.startswith("fixed:")]
    binding = state.table.declaration.binding
    needs_facts = bool(binding is not None and facts in binding.needs(row.name))
    if paths or needs_facts or state.cost.needs_facts:
        if facts is None:
            return [f"no declared facts tool supplies the information required by {step.tool}"]
        return [messages.FACTS_FIRST.format(facts=facts, detail=", ".join(paths) if paths else "its price or time")]
    return []


def order(step, index, state):
    """Reads the key after, the needs of a binding other than the facts tool, and an argument of a key each that a step leaves out;
    refuses a step without the earlier step that its tool needs."""
    row = _row(step, state)
    if row is None:
        return []
    reasons = []
    for required in row.after:
        choices = (required,) if isinstance(required, str) else required
        if not any(_seen(tool, state) for tool in choices):
            reasons.append(messages.ORDER.format(needed=" or ".join(choices), tool=row.name))
    binding = state.table.declaration.binding
    if binding is not None:
        for tool in binding.needs(row.name):
            if tool != state.table.facts_tool() and not _seen(tool, state):
                reasons.append(messages.ORDER.format(needed=tool, tool=row.name))
    if row.each and row.each not in step.args and isinstance(row.values.get(row.each), str):
        tool = state.table.facts_tool()
        if tool and not _seen(tool, state):
            reasons.append(messages.ORDER.format(needed=tool, tool=row.name))
    return reasons


def single_commitment(step, index, state):
    """Reads the key commits and the commitment on the board and earlier in the plan; refuses a commitment that differs from the
    one that stands."""
    row = _row(step, state)
    if row is not None and row.commits and state.commitment is not None:
        previous = state.commitment
        own = {name: value for name, value in step.args.items() if name not in row.fills}
        held = {name: value for name, value in previous.get("args", {}).items() if name not in row.fills}
        if previous.get("tool") == step.tool and own == held:
            return []
        return [messages.SINGLE_COMMITMENT.format(commitment=state.commitment)]
    return []


def end_last(step, index, state):
    """Reads the key ends; refuses a step after the write that ends the episode."""
    row = _row(step, state)
    return [messages.END_LAST.format(tool=step.tool)] if row is not None and row.ends and index != len(state.plan.steps) else []


def open_repair(step, index, state):
    """Reads the write class repair with the key target, and the open targets of the ledger; refuses a repair write on a target
    whose repair is still open."""
    row = _row(step, state)
    if row is None or row.write != "repair" or not row.target or row.target not in step.args:
        return []
    targets = state.walk.open_targets()
    target = step.args[row.target]
    if target not in targets:
        return []
    terms = state.table.declaration.vocabulary.terms
    reason = messages.OPEN_REPAIR.format(repair=terms.get("repair", "repair"),
                                         target=terms.get("target", row.target), name=target)
    if targets[target] is not None:
        reason += messages.OPEN_REPAIR_UNTIL.format(time_unit=terms.get("time_unit", "time"), close=targets[target])
    return [reason]


def cites_observation(step, index, state):
    """Reads the key requires_observation; refuses a write that must cite an observation before any observation."""
    row = _row(step, state)
    return [messages.CITES_OBSERVATION.format(tool=step.tool)] if row is not None and row.requires_observation and not state.observed else []


def budget(step, index, state):
    """Reads the prices of the walk and the budget left; refuses a plan that the budget left cannot pay. Belongs to the whole plan."""
    left = state.ledger.status().get("budget_left")
    price = state.preview.totals()[0]
    return [f"end the plan before this step or make the steps up to it cheaper, since the plan's prices ({price:g}) exceed the budget left ({left:g}) and pass it at this step"] if left is not None and price > left else []


def candidate_rank(step, index, state):
    """Reads the candidates on the board and in the plan; refuses a follow or a candidate rank outside the candidates shown.
    Belongs to the whole plan for follow, the step for a rank."""
    rank = state.plan.follow if step is None else step.candidate
    if rank is None:
        return []
    value, reason = _read_count(rank, 1, "rank")
    label = "follow" if step is None else "candidate"
    if reason:
        return [f"{label}: {reason}"]
    count = len(state.candidates)
    if value > count:
        return [f"{label} {value} is not among the {count} candidates shown"]
    return []

def candidate_values(step, index, state):
    """Reads the key candidate; refuses a candidate with a value that the table or the facts tool does not list. Belongs to the
    whole plan."""
    rows = [row for row in state.table.tools.values() if row.commits and row.candidate]
    reasons = []
    for rank, candidate in enumerate(state.plan.candidates, 1):
        keys = set(candidate) - {"cites"}
        choices = [row for row in rows if keys <= set(row.candidate)]
        if not choices:
            reasons.append(f"candidate {rank}: an argument is no argument that states the answer")
            continue
        issues = []
        for row in choices:
            current = []
            for name in (key for key in row.candidate if key in keys):  # the declared order, never the order of a set
                if name in row.values:
                    source = row.values[name]
                    if state.board.facts is None and isinstance(source, str):
                        continue
                    values = _choices(source, state)
                    if values is MISSING or not _contains(values, candidate[name]):
                        current.append(f"candidate {rank}: {name} must be one of its declared values")
            if not current:
                issues = []
                break
            issues = current
        reasons.extend(issues)
    return reasons

def recall_rows(step, index, state):
    """Reads the collapsed rows of the board; refuses a recall of observations that the board did not collapse."""
    if step.tool != "recall":
        return []
    if not state.board.options.recall:
        return ["this run offers no recall step"]
    first, last = step.args["observations"]
    return [] if state.board.recallable(step.args.get("series"), first, last) else [
        f"no row of observations {first} to {last} was collapsed, so nothing comes back"]

def expectation(step, index, state):
    """Reads the forms of the tool's answer and the modules; refuses an expectation that the tool's forms and the modules do not
    judge."""
    forms = state.forms.get(step.tool, {})
    reasons = []
    for key, value in step.expect.items():
        if key not in forms:
            reasons.append(f"expect.{key} is no expectation of {step.tool}, and its expectations are {', '.join(forms)}")
        else:
            _value, reason = forms[key](value)
            if reason:
                reasons.append(f"expect.{key} {reason}")
    return reasons

def precondition(step, index, state):
    """Reads the card precondition, the state writes with the key sets and the state at the start; refuses a call while the state
    has a value that its tool does not allow."""
    return list(state.cost.reasons)

def end_guard(step, index, state):
    """Reads the keys ends and target, and Walk.end; refuses the write that ends the episode before the close of every repair and
    the observation that verifies the last one."""
    row = _row(step, state)
    return list(state.walk.end()) if row is not None and row.ends else []

def time_limit(step, index, state):
    """Reads the times of the walk and the time limit; refuses a plan that reaches the time limit before the write that ends the
    episode can run. Belongs to the whole plan."""
    status = state.ledger.status()
    initial, limit = status.get("time"), status.get("time_limit")
    if initial is None or limit is None:
        return []
    reached = initial + state.preview.totals()[1]
    end = state.table.end_tool() or "the ending write"
    unit = state.table.declaration.vocabulary.terms.get("time_unit", "time")
    return [f"end the plan before this step or shorten the steps up to it, since the plan reaches {unit} {reached} but the episode ends at {limit} before {end} can run, and this step reaches it"] if reached >= limit else []

def step_limit(step, index, state):
    """Reads the calls of the walk and the steps left; refuses a plan that needs more counted calls than the steps left. Belongs to
    the whole plan."""
    left = state.ledger.status().get("steps_left")
    calls = state.preview.totals()[2]
    return [f"end the plan before this step, since the plan needs {calls} counted calls but {left} steps are left, and this step passes them"] if left is not None and calls > left else []
