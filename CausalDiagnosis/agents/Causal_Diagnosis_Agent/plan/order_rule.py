"""The rule of a work order: an order names a component that the agent's own stated belief holds faulty now. The belief is the
commitment that stands and the candidate that the plan follows. The rule reads the board, the component, the followed candidate
and, for the plan check, the state of its walk, and nothing else: no hidden state, no price, no count and no name of an
asset. A component holds a standing order when an order of the agent's on it is open, or has closed while no refutation stands
(Board.standing_orders), the definition that the rule's own plan states too (rule_controller.py).

An order step on a component is warranted when one clause holds at the moment the step is reached:
- the commitment: the commitment that stands is a diagnosis that holds the component faulty, and the component holds no standing order;
- a newer belief: the commitment is a declaration, or a reading is newer than the diagnosis, and the candidate that the plan follows
  holds the component faulty in its combination now; a candidate of the model's own counts only when the model listed it after the
  latest reading.
Nothing else warrants an order. An order on a component whose order is open is refused as the environment would refuse it.

The plan check and the controller at the step both ask order_answer, so the two gates cannot drift apart. The plan check asks with the
state of its walk and leaves an order that a read of the plan precedes to the controller, since the belief after that read is not
known when the plan is made, while the walk counts that order by the answer on its own state; an order step of the plan counts as
placed for the steps after it. The controller asks on the board as it
is at the step, after ranking again where the answer reads the followed candidate and the ranking is not current. Every reason opens
with the change that the model can make, then names what the board holds."""
from dataclasses import dataclass, field, replace

from CausalDiagnosis.agents.utils import core_texts
from CausalDiagnosis.agents.Causal_Diagnosis_Agent.situation_board.board import KIND_WORDS
from .standing import standing_commitment


WARRANTED, DEFERRED, REFUSED = "warranted", "deferred", "refused"
OUTSIDE_DIAGNOSIS = ("leave this step out, since your diagnosis holds {component} at its healthy level and no reading is newer than the diagnosis; "
                     "the components it holds faulty that have no work order yet are {without}, and those with a work order of yours are {ordered}")
FOLLOWED_HOLDS_HEALTHY = ("leave this step out, or follow a candidate that holds {component} faulty, since the candidate you follow, rank {rank}, "
                          "holds it at its healthy level")
NO_FOLLOWED = "name the candidate you follow, since a work order outside your diagnosis needs a candidate that holds {component} faulty"
NO_FOLLOWED_DECLARED = ("name the candidate you follow, since a declaration names no faulty component and a work order needs a candidate that "
                        "holds {component} faulty")
LISTED_BEFORE = "list your candidates again after the latest reading, since the candidate you follow was listed before it"
CLOSED_ORDER = ("leave this step out, since your work order {order} on {component} has closed and no reading since its close holds {component} "
                "faulty again")
PLANNED_ORDER = "leave this step out, since step {step} of this plan already orders {component}"
STILL_UNORDERED = "; the components your diagnosis holds faulty that have no work order yet are {without}"


@dataclass(frozen=True)
class Answer:
    """warranted, deferred or refused, and the reason of a refusal; a deferred order carries the reason that the walk's own state gives
    it, or None where that state warrants it, by which the walk counts it."""
    verdict: str
    reason: str = None


@dataclass(frozen=True)
class Walk:
    """What the walk of the plan check knows before an order step: whether a read step that does not stand precedes it in the plan, the
    commitment that an earlier step of the plan makes (standing.Walked.commitment), the components that earlier order steps of the plan
    place, each with the number of its step, and whether the plan lists candidates of its own, which are then listed after the latest
    reading."""
    read_ahead: bool = False
    commitment: tuple = None
    planned: dict = field(default_factory=dict)
    listed_now: bool = False


def newer_reading(board):
    """Whether the board absorbed an observation after the commitment was written. A commitment whose count was never recorded has none."""
    seen = board.commitment_observations
    return seen is not None and board.observations > seen


def needs_belief(board, component, walk=None):
    """Whether the answer for an order on the component reads the followed candidate: the commitment does not warrant it, and it is a
    declaration or a reading is newer than the diagnosis."""
    stands = standing_commitment(board, walk)
    if stands is None or _committed_to(board, component, stands, walk):
        return False
    return stands[0] == "declare" or newer_reading(board)


def order_answer(board, component, followed, walk=None):
    """The answer for an order step on the component (warranted, deferred or refused with its reason) on the board and the candidate of
    the rank the plan follows (None where the plan follows none or the rank names no candidate), and for the plan check the state of its
    walk."""
    if walk is not None and walk.read_ahead:
        return Answer(DEFERRED, order_answer(board, component, followed, replace(walk, read_ahead=False)).reason)
    stands = standing_commitment(board, walk)
    if stands is None:  # an earlier step of the plan names no candidate and is refused on its own
        return Answer(DEFERRED)
    open_order = next((o for o in board.open_orders() if o["component"] == component), None)
    if open_order is not None:
        close = open_order.get("expected_close_t")
        until = "" if close is None else core_texts.OPEN_REPAIR_UNTIL.format(**KIND_WORDS, close=close)
        return Answer(REFUSED, core_texts.OPEN_REPAIR.format(**KIND_WORDS, name=component) + until)
    if _committed_to(board, component, stands, walk):
        return Answer(WARRANTED)
    placed, planned = board.standing_orders(), walk.planned if walk is not None else {}
    diagnosed = board.faulty_set(stands[1]) if stands[0] == "diagnose" else []
    without = [c for c in diagnosed if c not in placed and c not in planned]
    if needs_belief(board, component, walk):
        reason = _belief_reason(board, component, followed, stands[0], walk)
        if reason is None:
            return Answer(WARRANTED)
    elif component not in placed and component not in planned:
        return Answer(REFUSED, OUTSIDE_DIAGNOSIS.format(component=component, without=_names(without),
                                                        ordered=_names([c for c in diagnosed if c in placed or c in planned])))
    unordered = STILL_UNORDERED.format(without=_names(without)) if stands[0] == "diagnose" else ""
    if component in planned:
        return Answer(REFUSED, PLANNED_ORDER.format(step=planned[component], component=component) + unordered)
    if component in placed:
        return Answer(REFUSED, CLOSED_ORDER.format(order=placed[component], component=component) + unordered)
    return Answer(REFUSED, reason)


def _committed_to(board, component, stands, walk):
    """Clause A: the commitment is a diagnosis that holds the component faulty, and the component holds no standing order and no order
    of an earlier step of the plan."""
    planned = walk.planned if walk is not None else {}
    return (stands[0] == "diagnose" and component in board.faulty_set(stands[1]) and component not in board.standing_orders()
            and component not in planned)


def _belief_reason(board, component, followed, kind, walk):
    """Clause B: None where the followed candidate holds the component faulty now, else the reason. An order that an earlier step of the
    plan places repairs its component, as a closed order shrinks the combination of a candidate now."""
    if followed is None:
        return (NO_FOLLOWED_DECLARED if kind == "declare" else NO_FOLLOWED).format(component=component)
    listed_now = walk is not None and walk.listed_now
    if followed.get("own") and not listed_now and board.candidates_seen < board.observations:
        return LISTED_BEFORE
    faulty_now = board.faulty_set(followed.get("current_combination") or followed["combination"])
    if component in faulty_now and component not in (walk.planned if walk is not None else {}):
        return None
    return FOLLOWED_HOLDS_HEALTHY.format(component=component, rank=followed["rank"])


def _names(components):
    return ", ".join(components) or "none"
