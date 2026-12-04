"""No fixed text that a prompt of an agent design carries names a start of the test set of an asset.

A text names a combination of an asset when it names every component of the asset once, each followed by one of its levels, in one
run of such pairs that nothing but a comma, a semicolon or "and" separates, as "press 1, belt 9", "press=1, belt=9" and the
JSON object {"press": 1, "belt": 9} do on the made-up asset of the search test, a name being the component or its label column in the
data file, or when it holds one whole number per component in the order of the components, separated by commas, each a level of its
component (combinations_named). The fixed texts are rendered as a run renders them, from the profile of the asset, its default
configuration and every preset of configs/ that plays it, and from the example start and the development starts nearest it that
the driver records (agent_runs.diagnosis_example):

- the two paper-era ports with and without the CausalDiagnosis MCP, on the tool definitions that the servers of a row list: the
  supervisor's merged examples and tool descriptions, every sub-agent's own examples and tool descriptions, and the planner prompt
  with its list of agents and their tasks;
- the CausalDiagnosis agent: the system prompt under every switch of the prompt, the orientation, and the planning turn and the
  summary on the board of the opening, on the surface of the action server and on that of the AssetOpsBench rows (causal_surface);
- the tool descriptions of the action server and of the CausalDiagnosis MCP, and the briefings of the environment and of the
  AssetOpsBench rows at every guidance level.

They are rendered for every registered asset whose recordings are the data of this run and for the tiny asset of the asset tests on
its written recordings. No combination they name is a start of the test set (starts_of_test_set). The search is not blind: the
texts of a row without the CausalDiagnosis MCP name the example start, which the diagnosis example shows, and those of a row with it
also name the development starts that the ranking ranks after it. A control writes the ranking with candidates of the example
start's and the healthy levels alone, the example start with each of its first two faulty components at its healthy level, and
finds every start of the test set among them. A scripted episode of each port on a row with the CausalDiagnosis MCP shows that no
prompt sent to the model names one either, and the scenario texts of AssetOpsBench are read where the fetched file is.

Not fixed text, so not read here: what a model or a tool writes in an episode (a tool answer, the board of the CausalDiagnosis
agent, a task block that a training loop wrote), which the scripted episodes read where a prompt holds it. The general agent
(CausalDiagnosis/agents/Causal_Diagnosis_Agent_next) renders no text yet."""
import asyncio
import dataclasses
import json
import re
from itertools import product
from types import SimpleNamespace

import pytest

from CausalDiagnosis.agents.tests.test_agent_texts import NUMBER_RUN, registered_assets
from CausalDiagnosis.datasets.dataset_loader.profile_registry import get_profile
from CausalDiagnosis.datasets.splits.development_split import starts_of_test_set
from CausalDiagnosis.environment.Causal_Diagnosis_Environment.tests.conftest import world  # noqa: F401 - the recorded cycles, skipped in a clone that states that it holds no data
from CausalDiagnosis.utils.paths import ROOT

# the reads of CausalLoopOptions, which runner_setup sets from --causal-e10-reads and --causal-ec2-reads
READS = ("gain", "separating", "ec2")
# what may stand between two pairs of one combination: a comma or a semicolon, then "and"
SEPARATOR = re.compile(r"\s*(?:[,;]\s*)?(?:and\s+)?", re.IGNORECASE)


def _names(asset):
    """{name as a text writes it, in lower case: component}: each component and its label column in the data file."""
    labels = (asset.get("records") or {}).get("label_keys") or {}
    return {name.lower(): c for c in asset["components"] for name in (c, labels.get(c, c))}


def combinations_named(text, asset):
    """The combinations of the asset that a text names, each a tuple of levels in the order of the components."""
    components, levels, names = asset["components"], asset["levels"], _names(asset)
    name = "|".join(re.escape(n) for n in sorted(names, key=len, reverse=True))
    # a name, then words that name no component, then the first whole number, which no decimal part follows
    pair = re.compile(rf'(?<!\w)"?({name})"?(?:[^\w\n]{{1,4}}(?!(?:{name})(?!\w))[A-Za-z]+)*?[^\w\n]{{1,4}}(-?\d+)(?!\w)(?!\.\d)', re.IGNORECASE)
    found, run, end = set(), [], None

    def close(pairs):
        named = dict(pairs)
        if len(pairs) == len(components) == len(named) and all(named[c] in levels[c] for c in components):
            found.add(tuple(named[c] for c in components))

    for match in pair.finditer(text):
        if run and not SEPARATOR.fullmatch(text[end:match.start()]):
            close(run)
            run = []
        run.append((names[match.group(1).lower()], int(match.group(2))))
        end = match.end()
    close(run)
    if len(components) > 1:
        for match in NUMBER_RUN.finditer(text):
            values = tuple(int(v) for v in re.split(r"\s*,\s*", match.group(0)))
            if len(values) == len(components) and all(v in levels[c] for v, c in zip(values, components)):
                found.add(values)
    return found


def test_the_search_finds_a_combination_in_each_form_and_no_part_of_one():
    """Made-up assets: the named forms with and without quotes, label columns and "and", the run of numbers, and the near misses
    (a component missing, one named twice, a level of another component, a decimal, a sentence between two pairs)."""
    asset = {"components": ["press", "belt"], "levels": {"press": [0, 1, 2], "belt": [5, 9]}, "records": {"label_keys": {"belt": "Belt_Wear"}}}
    for text in ("press 1, belt 9", "press=1, belt=9", '{"press": 1, "belt": 9}', "press at level 1 and Belt_Wear 9", "1, 9"):
        assert combinations_named(text, asset) == {(1, 9)}, text
    for text in ("press 1", "press 1, press 2", "press 9, belt 9", "press 1, belt 9.5", "press 1. The belt is at 9", "9, 1", "1, 9, 1"):
        assert combinations_named(text, asset) == set(), text
    assert combinations_named("press 1, belt 9 with probability 0.6, then press 2, belt 5", asset) == {(1, 9), (2, 5)}
    assert combinations_named("1", {"components": ["press"], "levels": {"press": [1]}}) == set()  # one component has no run


def _played_assets(recorded):
    """(asset file, cycles, blocks) of every registered asset whose combinations hold the recorded ones of this run."""
    cycles, blocks = recorded
    played = [(a, cycles, blocks) for a in registered_assets(ROOT) if set(get_profile(a["asset_id"]).combinations()) >= set(blocks)]
    assert played, "no registered asset whose recordings are the data of this run"
    return played


@pytest.fixture(scope="module")
def assets(world, tmp_path_factory):
    """The registered assets of _played_assets, then the tiny asset of the asset tests on its written recordings, registered while
    the module runs."""
    from CausalDiagnosis.datasets.dataset_loader import recordings as records
    from CausalDiagnosis.datasets.dataset_loader.profile_data import AssetProfile
    from CausalDiagnosis.datasets.dataset_loader.profile_registry import register_profile, unregister_profile
    from CausalDiagnosis.datasets.tests.conftest import TINY_FILE, write_recordings

    tiny_file = json.loads(TINY_FILE.read_text(encoding="utf-8"))
    tiny = register_profile(AssetProfile.from_json(tiny_file, str(TINY_FILE)))
    try:
        cycles = records.load_cycles(write_recordings(tmp_path_factory.mktemp("tiny") / "tiny_cycles.jsonl", tiny), tiny)
        yield [*_played_assets(world), (tiny_file, cycles, records.build_blocks(cycles))]
    finally:
        unregister_profile(tiny.asset_id)


def _configs(asset_id):
    """The default configuration of the asset and every preset of configs/ that plays it, as the drivers compose them."""
    from CausalDiagnosis.experiments.run_verification.invariant_digests import preset, presets

    return [get_profile(asset_id).default_config(), *(c for c in map(preset, presets()) if c.asset_id == asset_id)]


async def _definitions(config):
    """The tool definitions that the servers of a row list for an episode of config, as the metering layer lists them
    (Meter.listed_tools) with every tool of a server, and the four tools of the CausalDiagnosis MCP with the descriptions that its
    server writes for the asset (descriptions, tool_words)."""
    from CausalDiagnosis.frameworks.AssetOpsBench.agents.Agent_As_Tool_Paper import in_context_examples as examples
    from CausalDiagnosis.frameworks.AssetOpsBench.agents.Agent_As_Tool_Paper.sub_agent_registry import CAUSAL_SERVER
    from CausalDiagnosis.frameworks.AssetOpsBench.tool_servers import metering_layer as layer
    from CausalDiagnosis.mcp_servers.Causal_Diagnosis_MCP.asset_view import tool_words
    from CausalDiagnosis.mcp_servers.Causal_Diagnosis_MCP.main import descriptions

    listed = {server: await module.mcp.list_tools() for server, module in layer.SERVERS.items()}
    task = layer.build_rig_server(layer.DEFINITIONS_ONLY, config.asset_id, record=False, config=config)
    listed[layer.TASK_SERVER] = [layer._with_levels(t) if t.name == layer.PROFILE_TOOL else t for t in await task.list_tools()]
    worded = descriptions(tool_words(config.asset_id))
    listed[CAUSAL_SERVER] = [SimpleNamespace(name=name, description=worded[name], inputSchema={}) for name in examples.CAUSAL_TOOLS]
    return listed, [worded["instructions"]]


def port_texts(config, record, question):
    """{False: texts, True: texts}: the fixed texts of both paper-era ports on the servers of a row without and with the
    CausalDiagnosis MCP, written as the runners write them (Runtime.prepare, build_supervisor, PlanExecutePaperRunner._agents), the
    descriptions of the servers' tools included."""
    from CausalDiagnosis.experiments.episode_runners.servers_of_a_run import SURFACES
    from CausalDiagnosis.frameworks.AssetOpsBench.agents.Agent_As_Tool_Paper import sub_agent_registry
    from CausalDiagnosis.frameworks.AssetOpsBench.agents.Agent_As_Tool_Paper.agent_builders import supervisor_tools
    from CausalDiagnosis.frameworks.AssetOpsBench.agents.ReActXen.utils.tool_description import get_tool_description
    from CausalDiagnosis.frameworks.AssetOpsBench.agents.Agent_As_Tool_Paper.sub_agent_runtime import Runtime
    from CausalDiagnosis.frameworks.AssetOpsBench.agents.Plan_Execute_Paper import workflow
    from CausalDiagnosis.frameworks.AssetOpsBench.agents.Plan_Execute_Paper.runner import plan_agent

    definitions, instructions = asyncio.run(_definitions(config))
    rows = SURFACES["aob"]["servers"]
    by_row = {}
    for servers in (rows, (*rows, sub_agent_registry.CAUSAL_SERVER)):
        texts = by_row[sub_agent_registry.with_mcp(servers)] = list(instructions) if sub_agent_registry.with_mcp(servers) else []
        specs = sub_agent_registry.registration(servers, "rig")
        runtime = Runtime(None, None, {s: definitions[s] for s in servers}, None, None, example_start=record["levels"],
                          example_asset=config.asset_id, example_ranked=record["ranked"])
        assert runtime.prepare(specs) is None
        texts += [sub_agent_registry.merged_examples(specs, runtime.mcp_row()), get_tool_description(supervisor_tools(specs, runtime))]
        react = [s for s in specs if s.kind == "react"]
        for spec in react:
            texts += [runtime.examples_of(spec), get_tool_description(runtime.tools_of(spec))]
        agents = [workflow.PlanAgent(*plan_agent(s), workflow.task_examples(runtime.examples_of(s)), None) for s in react]
        texts.append(workflow.planner_prompt(question, workflow.agent_descriptions(agents), None, None))
    return by_row


def causal_agent_texts(asset_id, question, profile, modes):
    """The system prompt of the CausalDiagnosis agent under every switch of the prompt, its orientation, and its planning turn and
    summary on the board of the opening (the profile and the failure modes), on the surface of the action server and on that of the
    AssetOpsBench rows, as the driver builds them (causal_surface). modes is the answer of get_failure_modes."""
    from CausalDiagnosis.agents.Causal_Diagnosis_Agent.agent_options import DEFAULT_PLAN_LENGTH
    from CausalDiagnosis.agents.Causal_Diagnosis_Agent.prompts import orientation_turn, planning_turn, summary_turn
    from CausalDiagnosis.agents.Causal_Diagnosis_Agent.situation_board import Board
    from CausalDiagnosis.experiments.episode_runners import run_episodes
    from CausalDiagnosis.frameworks.AssetOpsBench.tool_servers.digest_families import MEMORY_STORE

    texts = []
    for store in (None, MEMORY_STORE):
        surface = run_episodes.causal_surface(asset_id, store)
        for server, reads, parallel, recall in product((True, False), READS, (True, False), (True, False)):
            texts.append(orientation_turn(question, profile, modes["result"]["failure_modes"], DEFAULT_PLAN_LENGTH, surface=surface,
                                          server=server, reads=reads, parallel=parallel, recall=recall))  # it opens with the system prompt
        for server in (True, False):
            board = Board(evidence_form=surface.evidence_form, reads_take_time=surface.reads_take_time, noun=surface.noun, question=question,
                          server=server)
            board.set_profile(profile)
            board.set_failure_modes(modes["result"])
            board.update_status(modes)
            texts += [planning_turn(board, DEFAULT_PLAN_LENGTH, surface=surface), summary_turn(board, DEFAULT_PLAN_LENGTH, surface=surface)]
    return texts


def fixed_texts(asset, cycles, blocks):
    """(the record of the example start, every fixed text of the module docstring, {False: texts, True: texts} of the ports on a row
    without and with the CausalDiagnosis MCP) of an asset on its recordings."""
    from CausalDiagnosis.environment.Causal_Diagnosis_Environment.briefing import briefing
    from CausalDiagnosis.environment.Causal_Diagnosis_Environment.env import HydraulicRigEnv
    from CausalDiagnosis.frameworks.AssetOpsBench.agents import agent_runs
    from CausalDiagnosis.frameworks.AssetOpsBench.tool_servers.aob_briefing import briefing as rows_briefing
    from CausalDiagnosis.frameworks.AssetOpsBench.tool_servers.recorded_history_env import RecordedRigEnv
    from CausalDiagnosis.mcp_servers.Environment_Actions_MCP.main import descriptions

    asset_id = asset["asset_id"]
    configs = _configs(asset_id)
    record = agent_runs.diagnosis_example(configs[0], blocks)
    texts, by_row = list(descriptions(get_profile(asset_id)).values()), {False: [], True: []}
    for config in configs:
        env = HydraulicRigEnv(cycles, blocks, config)
        profile = env.reset(0)["result"]
        modes = env.step({"type": "get_failure_modes", "component": ""})[0]
        rows = RecordedRigEnv(cycles, blocks, config)
        rows.reset(0)
        questions = [briefing(profile, dataclasses.replace(config, guidance_level=level), env.readings_loop()) for level in (1, 2, 3)]
        row_questions = [rows_briefing(rows.public_profile(), dataclasses.replace(config, guidance_level=level), rows.readings_loop()) for level in (1, 2, 3)]
        texts += [*questions, *row_questions, *descriptions(get_profile(asset_id), config).values()]
        for with_mcp, row_texts in port_texts(config, record, row_questions[0]).items():
            by_row[with_mcp] += row_texts
        texts += causal_agent_texts(asset_id, questions[0], profile, modes)
    return record, [*texts, *by_row[False], *by_row[True]], by_row


def _named_in(texts, asset):
    return set().union(*(combinations_named(text, asset) for text in texts))


def _shown(record, asset):
    """The example start and the development starts ranked after it, as tuples in the order of the components."""
    return [tuple(combination[c] for c in asset["components"]) for combination in (record["levels"], *record["ranked"])]


def test_no_fixed_text_of_an_agent_design_names_a_start_of_the_test_set(assets):
    for asset, cycles, blocks in assets:
        record, texts, by_row = fixed_texts(asset, cycles, blocks)
        named = _named_in(texts, asset)
        test = set(starts_of_test_set(get_profile(asset["asset_id"]), set(blocks)))
        assert test and not named & test, (asset["asset_id"], sorted(named & test))
        start, *ranked = _shown(record, asset)
        # the examples show the made-up chiller's diagnosis and ranking: neither the example start nor a start ranked after it
        assert not {start, *ranked} & _named_in([*by_row[False], *by_row[True]], asset), (asset["asset_id"], sorted(named))
        # the search is not blind: it finds the example start in the form in which an example named it
        assert start in _named_in([", ".join(f"{c} {record['levels'][c]}" for c in asset["components"])], asset), asset["asset_id"]


def _start_and_healthy_candidates(row):
    """Candidates of the ranking example made of the example start's and the healthy levels alone: the example start, then the start
    with each of its first two faulty components at its healthy level."""
    start, healthy = dict(row.levels), dict(row.healthy)
    faulty = [c for c in row.components if start[c] != healthy[c]]
    return [start, *({**start, c: healthy[c]} for c in faulty[:2])]


def test_control_candidates_of_the_start_and_the_healthy_levels_alone_are_found_among_the_starts_of_the_test_set(assets, monkeypatch):
    """The search of the test above on the ranking example written for the asset (ranking_example), whose candidates are those of
    _start_and_healthy_candidates: every start of the test set among them is found, and on at least one asset there is one. No
    run shows that example, which stays the made-up chiller's, so the search reads it as written."""
    from CausalDiagnosis.frameworks.AssetOpsBench.agents.Agent_As_Tool_Paper import in_context_examples as examples

    monkeypatch.setattr(examples, "_candidates", _start_and_healthy_candidates)
    caught = {}
    for asset, cycles, blocks in assets:
        record, texts, _by_row = fixed_texts(asset, cycles, blocks)
        row = SimpleNamespace(levels=tuple(record["levels"].items()), healthy=tuple(get_profile(asset["asset_id"]).healthy.items()),
                              components=asset["components"])
        candidates = {tuple(c[k] for k in asset["components"]) for c in _start_and_healthy_candidates(row)}
        test = set(starts_of_test_set(get_profile(asset["asset_id"]), set(blocks)))
        caught[asset["asset_id"]] = candidates & test
        written = SimpleNamespace(**vars(row), sensor_groups=(("group", ("field",)),), statistics=("mean",), field="field", second_field="field")
        assert candidates & test <= _named_in([examples.ranking_example(written)], asset), asset["asset_id"]
        assert not candidates & test & _named_in(texts, asset), asset["asset_id"]
    assert any(caught.values()), caught


def _fewest_outside_cover(profile, recorded, most):
    """The first of the fewest recorded combinations, at most most of them, that the fault rule of the profile leaves out of the
    test set and that together hold every faulty level of its components, or None."""
    from itertools import combinations as subsets

    from CausalDiagnosis.datasets.splits.development_split import faulty_levels

    healthy, rule = [profile.healthy[c] for c in profile.components], profile.sampler["fault_rule"]
    needed = {(i, level) for i, c in enumerate(profile.components) for level in profile.levels[c] if level != healthy[i]}
    outside = [c for c in sorted(recorded) if faulty_levels(c, healthy)
               and not rule["min_faulty"] <= len(faulty_levels(c, healthy)) <= rule["max_faulty"]]
    covers = (cover for size in range(1, most + 1) for cover in subsets(outside, size))
    return next((cover for cover in covers if needed <= set().union(*(faulty_levels(c, healthy) for c in cover))), None)


def test_a_row_with_the_mcp_is_refused_by_name_where_the_example_start_has_too_few_other_development_starts(assets):
    """An asset whose recordings are cut to the combinations its fault rule allows and the fewest others that hold every faulty
    level, where those are at most as many as the ranking ranks after the example start: its development starts are those others,
    the driver records the fewer that there are besides the example start, a row with the CausalDiagnosis MCP is refused by name
    before any model call (Runtime.prepare), and a row without it, whose texts show no ranking, is not."""
    from CausalDiagnosis.datasets.splits.development_split import development_starts, faulty_levels
    from CausalDiagnosis.experiments.episode_runners.servers_of_a_run import SURFACES
    from CausalDiagnosis.frameworks.AssetOpsBench.agents import agent_runs
    from CausalDiagnosis.frameworks.AssetOpsBench.agents.Agent_As_Tool_Paper import in_context_examples as examples, sub_agent_registry
    from CausalDiagnosis.frameworks.AssetOpsBench.agents.Agent_As_Tool_Paper.sub_agent_runtime import Runtime

    checked = []
    for asset, _cycles, blocks in assets:
        profile = get_profile(asset["asset_id"])
        cover = _fewest_outside_cover(profile, set(blocks), examples.RANKED_AFTER_START)
        if cover is None:
            continue
        healthy, rule = [profile.healthy[c] for c in profile.components], profile.sampler["fault_rule"]
        kept = {k: v for k, v in blocks.items() if k in cover or rule["min_faulty"] <= len(faulty_levels(k, healthy)) <= rule["max_faulty"]}
        assert set(development_starts(profile, set(kept))) == set(cover)
        config = profile.default_config()
        record = agent_runs.diagnosis_example(config, kept)
        assert len(record["ranked"]) == len(cover) - 1 < examples.RANKED_AFTER_START
        definitions, _ = asyncio.run(_definitions(config))
        rows = SURFACES["aob"]["servers"]
        for servers in (rows, (*rows, sub_agent_registry.CAUSAL_SERVER)):
            runtime = Runtime(None, None, {s: definitions[s] for s in servers}, None, None, example_start=record["levels"],
                              example_asset=config.asset_id, example_ranked=record["ranked"])
            refusal = runtime.prepare(sub_agent_registry.registration(servers, "rig"))
            if sub_agent_registry.with_mcp(servers):
                assert isinstance(refusal, ValueError), refusal
                assert f"ranks {examples.RANKED_AFTER_START} development starts" in str(refusal) and f"of {config.asset_id} gives {len(record['ranked'])}" in str(refusal)
            else:
                assert refusal is None, refusal
        checked.append(config.asset_id)
    assert checked, "no asset whose fewest covering combinations outside the fault rule are this few"


@pytest.mark.parametrize("agent", ["agent_as_tool", "plan_execute"])
def test_no_prompt_of_a_scripted_episode_of_a_port_with_the_mcp_names_a_start_of_the_test_set(world, tmp_path, monkeypatch, agent):
    """One scripted episode of the port on a row with the CausalDiagnosis MCP through the driver, in which the supervisor or the
    plan asks every sub-agent once and the TaskAgent last, which ends the task: every prompt that reaches the model, on the asset
    of the base preset."""
    from CausalDiagnosis.experiments.episode_runners.run_configuration import load_config
    from CausalDiagnosis.experiments.episode_runners.servers_of_a_run import SURFACES
    from CausalDiagnosis.frameworks.AssetOpsBench.agents.Agent_As_Tool_Paper import sub_agent_registry
    from CausalDiagnosis.frameworks.AssetOpsBench.agents.Agent_As_Tool_Paper.tests.scripted_endpoint import REVIEW_OK, finish, step
    from CausalDiagnosis.frameworks.AssetOpsBench.agents.Plan_Execute_Paper.runner import plan_agent
    from CausalDiagnosis.frameworks.AssetOpsBench.agents.Plan_Execute_Paper.tests.test_plan_execute_paper import VALID, plan
    from CausalDiagnosis.frameworks.AssetOpsBench.agents.tests import test_agent_as_tool_driver as aat, test_plan_execute_driver as pe

    servers = (*SURFACES["aob"]["servers"], sub_agent_registry.CAUSAL_SERVER)
    specs = sorted((s for s in sub_agent_registry.registration(servers, "rig") if s.kind == "react"), key=lambda s: s.name == "TaskAgent")
    asked, last = specs[:-1], specs[-1]
    answered = [part for _ in asked for part in (*finish("Nothing to report"), REVIEW_OK)]
    if agent == "agent_as_tool":
        script = [part for s in asked for part in (*step(f"I need {s.name}.", s.name, "request=answer the question"), *finish("Nothing to report"), REVIEW_OK)]
        script += [*step(f"I need {last.name}.", last.name, "request=end the task"), *step("I need to end the task.", aat.END_TASK, "summary=no repair was made")]
        run_dir, rows, meta, ep = aat._play(tmp_path, monkeypatch, script, ["--config", "base"])
    else:
        script = [plan(*((f"Ask {s.name}.", plan_agent(s)[0], "None") for s in specs)), VALID, *answered,
                  *step("I need to end the task.", pe.END_TASK, "summary=no repair was made")]
        run_dir, rows, meta, ep = pe._play(tmp_path, monkeypatch, script, ["--config", "base"])
    record = meta[agent]["diagnosis_example"]
    asset_id = load_config("base")[1].asset_id
    asset = next(a for a in registered_assets(ROOT) if a["asset_id"] == asset_id)
    _cycles, blocks = world
    named = _named_in([body["prompt"] for body in ep.completions()], asset)
    test = set(starts_of_test_set(get_profile(asset["asset_id"]), set(blocks)))
    assert rows[0]["error"] == "" and rows[0]["end_reason"] == "finish" and len(ep.completions()) == len(script), rows[0]
    assert not named & test, sorted(named & test)
    assert not set(_shown(record, asset)) & named, (_shown(record, asset), sorted(named))


def test_no_scenario_text_of_assetopsbench_names_a_start_of_the_test_set(world):
    """The question of every anchored scenario, AssetOpsBench's text, where the fetched scenario file is present."""
    from CausalDiagnosis.experiments.episode_runners.run_configuration import scenario_set

    played = _played_assets(world)
    sets = [(asset, scenario_set(asset["asset_id"])) for asset, _cycles, _blocks in played]
    sets = [(asset, anchors) for asset, anchors in sets if anchors is not None]
    try:
        loaded = [(asset, anchors.load_scenarios()["scenarios"]) for asset, anchors in sets]
    except FileNotFoundError as missing:
        pytest.skip(f"no scenario file: {missing}")
    _cycles, blocks = world
    for asset, scenarios in loaded:
        test = set(starts_of_test_set(get_profile(asset["asset_id"]), set(blocks)))
        assert scenarios and not _named_in([s["text"] for s in scenarios], asset) & test, asset["asset_id"]
