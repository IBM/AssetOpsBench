from dataclasses import dataclass, field


EPISODE_KINDS = ("profile", "failure_modes", "fix_history")  # the reads of the opening whose answer holds for the whole episode
SURFACE_KINDS = ("time", "extent")  # the reads of the opening that a surface needs before a reading, whose answer moves only as cycles pass
OPENING_KINDS = (*EPISODE_KINDS, *SURFACE_KINDS)  # the free reads of the opening, planned by the model
COMMIT_KINDS = ("diagnose", "declare")  # the environment takes one commitment per episode
# the kinds whose handler hands the identifiers a step cites to its call; a step of another kind carries none, so the reader drops the key
EVIDENCE_KINDS = ("diagnose", "declare", "order")
# the words of the rule of the opening that the board, the plan check and the prompts share: what a plan made before the profile
# is read holds, in its order, and where every other step goes; the check also lets such a plan end with finish
OPENING_RULE = "a plan made before the profile is read holds only the reads of the opening"
OPENING_ORDER = "get_asset_profile first, then get_failure_modes and get_fix_history"
# the order where the row reads the failure modes of one component per call, whose names the profile gives
OPENING_ORDER_PER_COMPONENT = "get_asset_profile first, then get_fix_history; get_failure_modes, one step per component, follows the profile"
NEXT_REQUEST = "in the next request, once the profile is on the board"
KINDS = ("read", "diagnose", "declare", "order", "wait", "finish", *OPENING_KINDS, "recall")
OWN_STEPS = ("recall",)  # the steps of the controller that call no tool, as the general agent names them
# the one map between a step of the reply, which names a tool of the table, and the handler of the controller that runs it: the
# reader and the forms of the expectations read it, the generator of the schema does not
HANDLER_OF_TOOL = {"get_asset_profile": "profile", "get_failure_modes": "failure_modes", "get_fix_history": "fix_history",
                   "get_current_time": "time", "stream_extent": "extent", "read_sensors": "read", "submit_diagnosis": "diagnose",
                   "declare_insufficient_evidence": "declare", "create_work_order": "order", "wait_for_notification": "wait",
                   "summarize_changes_since": "changes", "finish": "finish", "recall": "recall"}
TOOL_OF_HANDLER = {handler: tool for tool, handler in HANDLER_OF_TOOL.items()}
ESTIMATE = "estimate"  # the prediction_id of an order that asks the controller to call estimate_intervention_effect first
LARGEST_INTEGER = 2 ** 53 - 1  # the largest integer on which every reader of a JSON number agrees exactly (RFC 8259, section 6)


class PlanError(ValueError):
    """A reply that holds no usable plan or differential; the message is quoted back to the model. It never leaves a boundary
    function of the reader."""


@dataclass(frozen=True)
class Refusal:
    """A reply that runs nothing, with its reason, which names for the model what to write, and the class name of the exception that
    the last guard of a boundary function caught, None for a reply refused for a reason of its own."""
    reason: str
    fault: str = None


@dataclass(frozen=True)
class Unusable:
    """The first step of a plan that the controller cannot use, by its number counted from 1 as the plan check numbers its steps,
    with its reasons, and the tools of it and of every step after it as the reply wrote them (the field keeps the freeze's name kinds);
    that step and the steps after it do not run."""
    step: int
    reasons: tuple
    kinds: tuple


@dataclass
class Step:
    """One step: a tool of the table or the own step recall, its arguments, its expectation and the identifiers it cites, which a step
    holds only where its row fills an argument from evidence. candidate is the rank of the candidate whose arguments a step of a commit
    write with candidate arguments takes, or None. kind is the handler of the controller that runs the step (HANDLER_OF_TOOL), the
    word the controller, the check and the board keep for it."""
    tool: str
    args: dict = field(default_factory=dict)
    expect: dict = field(default_factory=dict)
    evidence: list = field(default_factory=list)
    candidate: int = None

    @property
    def kind(self):
        return HANDLER_OF_TOOL.get(self.tool)

    def to_json(self):
        data = {"tool": self.tool, "args": dict(self.args), "expect": dict(self.expect), "evidence": list(self.evidence)}
        if self.candidate is not None:
            data["candidate"] = self.candidate
        return data


@dataclass
class Plan:
    """A plan: the rank of the candidate it follows or None, one line of why, its steps, the model's own candidates best first, each
    {argument that states the answer: value, ..., "cites": [identifier, ...]}, and the reply it was read from."""
    follow: int
    why: str
    steps: list
    candidates: list = field(default_factory=list)
    raw: str = ""
    notes: list = field(default_factory=list)  # the notes of the reader on the arguments that the controller writes, for the board

    def to_json(self):
        data = {"follow": self.follow, "why": self.why, "steps": [s.to_json() for s in self.steps]}
        if self.candidates:
            data["candidates"] = [dict(c) for c in self.candidates]
        return data


@dataclass(frozen=True)
class Parsed:
    """What the reader of a reply returns: the plan with its first step that cannot be used, if any, or the refusal. Exactly one of
    plan and refusal is set."""
    plan: Plan
    unusable: Unusable
    refusal: Refusal

    def __post_init__(self):
        if (self.plan is None) == (self.refusal is None):
            raise ValueError("exactly one of plan and refusal is set")


def internal_candidates(candidates, healthy=None):
    """The model's candidates of a plan in the form that the board, the check and the schedule keep: {"levels": {component: level},
    "failure_mode_ids": [...]}, the levels of the components that the candidate names off their healthy level (every written level
    where the healthy levels are not known yet), the cites as the failure mode identifiers."""
    out = []
    for candidate in candidates:
        levels = {c: v for c, v in candidate.items() if c != "cites" and (healthy is None or healthy.get(c) != v)}
        out.append({"levels": levels, "failure_mode_ids": list(candidate.get("cites") or [])})
    return out
