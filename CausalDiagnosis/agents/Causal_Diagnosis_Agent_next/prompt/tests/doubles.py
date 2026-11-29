"""Test doubles of the prompt tests: a ledger with the status and the limits of an episode, an advice module that gives a block, a
sentence of BOARD, an expectation form on the rows of one role and an identifier form, the public facts of an asset read from its
asset file, and a declaration of the tiny asset of CausalDiagnosis/datasets/tests/ in the shape of the rig's, with a listing whose
texts name nothing but the tiny asset's own words. The board is the board of working_memory/board.py. The rules of the kinds of
the fixture declarations are stubs of the freeze, so the ledger is the double here."""
import json
from dataclasses import replace
from functools import partial
from pathlib import Path
from types import SimpleNamespace

from CausalDiagnosis.agents.Causal_Diagnosis_Agent_next.agent_options import Options
from CausalDiagnosis.agents.Causal_Diagnosis_Agent_next.plan import readers
from CausalDiagnosis.agents.Causal_Diagnosis_Agent_next.plan.expectations import Form
from CausalDiagnosis.agents.Causal_Diagnosis_Agent_next.plan.plan_schema import Step
from CausalDiagnosis.agents.Causal_Diagnosis_Agent_next.tests import fixture_declarations as fixtures
from CausalDiagnosis.agents.Causal_Diagnosis_Agent_next.working_memory.board import Board
from CausalDiagnosis.agents.utils.declaration import Declaration, ToolRow, Vocabulary

ROOT = Path(__file__).resolve().parents[5]
DATASETS = ROOT / "CausalDiagnosis" / "datasets"
TINY_FILE = DATASETS / "tests" / "tiny_asset.json"
TASK = "Which level does each part hold?\n\nAn appended block of the episode: keep every read short."
# the limits of Ledger.status (utils/public_rules/plan_rules.py), in the order in which the ledger of recorded levels names them
LIMITS = ("time_limit", "budget_left", "steps_left")
STATUS = {"time": 3, "time_limit": 100, "budget_left": 50, "steps_left": 9}


class Ledger:
    """The public state of one episode as the board and the assembler read it: the status, and as its limits the names of the
    limits whose status is set; no normal range and no section of a kind."""

    def __init__(self, **status):
        self._status = {"time": None, "over": False, **{name: None for name in LIMITS}, **status}

    def status(self):
        return dict(self._status)

    def limits(self):
        return tuple(name for name in LIMITS if self._status.get(name) is not None)

    def record(self, row, args, answer):
        pass

    def ranges(self):
        return {}

    def sections(self, vocabulary):
        return []


class Module:
    """An advice module of one kind that gives one block of the system prompt, one sentence of BOARD, one expectation form on the
    rows of one role and one identifier form, and shows nothing on the board."""

    def __init__(self, kind="ranking", block="Advice: a block of the module.", sentence="The board also shows the advice.",
                 form="top_rank", role="observe", identifier=("adv/<n>", "an answer of the module")):
        self.kinds, self.switches = (kind,), ()
        self.block, self.sentence, self.form, self.role, self.identifier = block, sentence, form, role, identifier

    def blocks(self):
        return [self.block, self.sentence]

    def forms(self, row):
        reader = partial(readers.read_count, minimum=1, name="expect." + self.form)
        return {self.form: Form(reader, {"type": "integer", "minimum": 1})} if row.role == self.role else {}

    def identifier_forms(self):
        return [self.identifier]

    def candidates(self):
        return []

    def sections(self, board):
        return []

    def known_ids(self):
        return set()

    def to_json(self):
        return {"kinds": list(self.kinds)}


def record(memory, tool, args=None, result=None):
    """An answered call of the tool on the board, through the board's own record_call."""
    args = args or {}
    memory.record_call(Step(tool, args, {}, []), (memory.table.tools[tool].server, tool, args),
                       {"result": {} if result is None else result}, None)


def board(table, facts, options=None, modules=(), question=TASK, **status):
    """The board of an episode on the table, with the facts recorded as the answer of the facts tool where facts is not None and
    the table has a facts tool."""
    memory = Board(table, Ledger(**{**STATUS, **status}), question, options or Options())
    memory.set_modules(modules)
    tool = table.facts_tool()
    if tool and facts is not None:
        record(memory, tool, result=facts)
    return memory


def asset_data(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def registered_assets():
    """The asset files of the registered assets, read from the folders of the datasets."""
    return [asset_data(path) for path in sorted(DATASETS.glob("*/asset.json"))]


def asset_words(data):
    """The words of an asset that no text of another asset may hold: its nouns, its example channel, its id, its components, its
    sensor groups and its channels."""
    text = data.get("text") or {}
    nouns = {value for key, value in text.items() if key.endswith("noun") and isinstance(value, str)}
    example = {text["example_channel"]} if text.get("example_channel") else set()
    return nouns | example | {data["asset_id"], *data["components"], *data["observation_kinds"], *data["channels"]}


def facts_of(data):
    """The public facts that the facts tool of an asset of recorded levels would publish, in the paths that the rows read."""
    return {"components": list(data["components"]), "levels": dict(data["levels"]), "healthy": dict(data["healthy"]),
            "sensor_groups": {name: list(kind["channels"]) for name, kind in data["observation_kinds"].items()}}


def _schema(properties, required):
    return {"type": "object", "properties": properties, "required": list(required)}


def tiny_declaration(value="mean"):
    """The tiny asset in the shape of the rig on its own action server, with the diagnostics server: its rows hold the keys of the
    rig's rows, its listing names the tiny asset's components, and the descriptions of its tools are neutral texts; value is the
    term of the plain statistic that the asset serves."""
    data = asset_data(TINY_FILE)
    components = tuple(data["components"])
    text = {"type": "string"}
    listing = {"tiny_bench": [
        {"name": "get_asset_profile", "description": "The profile of the asset.", "inputSchema": _schema({}, [])},
        {"name": "read_sensors", "description": "Read one sensor group.",
         "inputSchema": _schema({"sensor_group": text, "cycles": {"type": "integer"}}, ["sensor_group", "cycles"])},
        {"name": "get_failure_modes", "description": "The failure modes of one component.", "inputSchema": _schema({"component": text}, ["component"])},
        {"name": "submit_diagnosis", "description": "Submit the diagnosis.",
         "inputSchema": _schema({**{c: {"type": "integer"} for c in components}, "evidence_ids": text}, [*components, "evidence_ids"])},
        {"name": "create_work_order", "description": "Repair one component.",
         "inputSchema": _schema({"component": text, "prediction_id": text, "evidence_ids": text}, ["component", "prediction_id", "evidence_ids"])},
        {"name": "finish", "description": "End the episode.", "inputSchema": _schema({"summary": text}, ["summary"])},
    ], fixtures.DIAGNOSTICS_SERVER: [
        {"name": "rank_root_causes", "description": "Rank the causes.", "inputSchema": _schema({}, [])},
    ]}
    server = "tiny_bench"
    keys = {
        "get_asset_profile": dict(role="task", facts=True),
        "read_sensors": dict(role="observe", values={"sensor_group": "sensor_groups"}, series="sensor_group", answer="records",
                             minimum={"cycles": 1}, omitted={"cycles": "fixed:1"}),
        "get_failure_modes": dict(role="knowledge", values={"component": "components"}, orients=True, each="component"),
        "submit_diagnosis": dict(role="task", write="answer", commits=True, candidate=components,
                                 values={c: f"levels.{c}" for c in components}, omitted={c: f"healthy.{c}" for c in components},
                                 fills={"evidence_ids": "evidence"}),
        "create_work_order": dict(role="act", write="repair", target="component", values={"component": "components"},
                                  after=("submit_diagnosis",), fills={"prediction_id": "warrant", "evidence_ids": "evidence"}),
        "finish": dict(role="task", write="answer", ends=True, fills={"summary": "closing_summary"}),
    }
    rows = {name: ToolRow(name=name, server=server, **row) for name, row in keys.items()}
    rows["rank_root_causes"] = ToolRow(name="rank_root_causes", server=fixtures.DIAGNOSTICS_SERVER, role="advice", advice="ranking")
    vocabulary = Vocabulary(noun=data["text"]["noun"], short_noun=data["text"]["short_noun"], example_field=data["text"]["example_channel"],
                            terms={**fixtures.RIG_VOCABULARY.terms, "value": value})
    declaration = Declaration(asset_id=data["asset_id"], kind="recorded_levels", surface=None, vocabulary=vocabulary, rows=rows,
                              listed_rows={}, server_roles={}, cards=(), advice={"rank_root_causes": fixtures._advice("ranking")},
                              events=fixtures.RIG_EVENTS, rules=fixtures.RecordedLevelsRules(), binding=None)
    return declaration, {s: [SimpleNamespace(**tool) for tool in tools] for s, tools in listing.items()}, facts_of(data)


def declarations():
    """name -> (declaration, listing, facts) of the fixture declarations of the freeze and of the tiny asset: the facts of the
    asset file of the declaration's asset where the table has a facts tool, else None."""
    facts = {data["asset_id"]: facts_of(data) for data in registered_assets()}
    out = {}
    for name, (declaration, listing) in fixtures.declarations().items():
        has_facts = declaration.table(listing).facts_tool() is not None
        out[name] = (declaration, listing, facts.get(declaration.asset_id) if has_facts else None)
    out["tiny"] = tiny_declaration()
    return out


def without_example(declaration):
    return replace(declaration, vocabulary=replace(declaration.vocabulary, example_field=None))
