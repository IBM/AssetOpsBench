import json
from CausalDiagnosis.experiments.episode_runners.servers_of_a_run import CAUSAL_SERVER, registered_servers, tool_surface
from CausalDiagnosis.utils.json_files import write_json
from CausalDiagnosis.utils import frameworks
from . import play_one_episode, harness_rule


def diagnostics_calls(records):
    """The attempted calls of the diagnostics server among the (server, tool) pairs of a trajectory, whatever their error, the one
    rule of causal_calls for the three runners: a failed call is an invocation, as the state file counts a refused
    one, and the steps of the execution efficiency add this count to the calls of the action or metered servers. A step that names the
    server and no tool, a reasoning step of Plan-Execute, is no call."""
    return sum(1 for server, tool in records if server == CAUSAL_SERVER and tool and str(tool).lower() not in ("none", "null"))


def causal_surface(asset_id, store=None):
    """The surface of the CausalDiagnosis agent on the servers of a row, the AssetOpsBench servers when the row has a store and
    else the action server of the asset: named by the short noun of the asset's text with its example channel and by the
    statistics the asset serves, the plain one first, so that the texts of the agent hold no word of another asset, and holding the
    engine's tool contract of the asset, from which the rows of the agent's table come, since the agent's package reads no contract.
    The driver and the digest script build the agent's texts with it. The agent's modules are imported here and in run_causal, not
    at the top, so that a run of another agent or of a reference policy loads no file of the causal agent."""
    from CausalDiagnosis.agents.Causal_Diagnosis_Agent.tool_surfaces import RigSurface
    from CausalDiagnosis.environment.Causal_Diagnosis_Environment import tool_contract

    profile = play_one_episode.get_profile(asset_id)
    kind = (store or {}).get("kind")
    surface = next((tool_surface(name).agent_surface for name, entry in frameworks.surfaces().items() if kind in entry["stores"]), RigSurface)
    built = surface(profile.text["short_noun"], profile.text.get("example_channel"), profile.statistics["served"])
    built.asset, built.contract = asset_id, tool_contract.load_contract(asset_id)
    return built


def widest_plan_schema(asset_id, server_set, store=None, plan_length=None):
    """The schema of a plan reply of the CausalDiagnosis agent on a server set of an asset in its widest form, which the opening check
    of a cluster job sends (opening_plan_schemas): generated as the controller generates it (controller.episode_plan_schema) on the
    surface of causal_surface, from the contracts of every server of the set with the diagnostics server, with the recall step and,
    where plan_length is given, at most that count of steps."""
    from CausalDiagnosis.agents.Causal_Diagnosis_Agent.agent_options import CausalLoopOptions
    from CausalDiagnosis.agents.Causal_Diagnosis_Agent.controller import episode_plan_schema

    options = CausalLoopOptions(plan_length=plan_length, recall=True)
    return episode_plan_schema(causal_surface(asset_id, store), None, registered_servers(server_set, True), options)[2]


def opening_plan_schemas(lines, extra=()):
    """The schemas of a plan reply that the opening check of a cluster job sends, one request bound to each
    (cluster_jobs/3_run/run_lines.sh): the widest schema (widest_plan_schema) of every distinct asset, server set and count of steps
    among the lines of the job, each line read as run_grid.sbatch passes it to the driver, its words with the agent plan_execute
    where it names none and then the words of GRID_EXTRA, the count of steps that of a line of the CausalDiagnosis agent and none for
    another agent. The schema that a row of the agent sends lies in one of them, in its values and in the fields and keywords that it
    writes, which cluster_jobs/tests/test_opening_reply_schema.py holds for every grid file."""
    from .command_line import build_parser, configure
    from .runner_setup import causal_options, default_servers, store_settings

    keys = {}
    for line in lines:
        if line.startswith("#") or not line.strip():  # the lines that run_grid.sbatch plays, as it reads the file
            continue
        words = line.split()
        a = build_parser().parse_args([*words, *([] if "--agent" in words else ["--agent", "plan_execute"]), *extra])
        config_name, config, _ = configure(a)
        a.servers = a.servers or default_servers(a.agent, config_name)
        plan_length = causal_options(a)["plan_length"] if a.agent == "causal" else None
        keys.setdefault((config.asset_id, a.servers, plan_length), store_settings(a))
    return [widest_plan_schema(asset_id, server_set, store, plan_length) for (asset_id, server_set, plan_length), store in keys.items()]


def run_causal(backend, launchers, question, options, surface=None):
    """One run of the CausalDiagnosis agent with the ablation switches of the run, on the surface that causal_surface builds for the
    row, the hydraulic rig's action server or the AssetOpsBench servers of --servers aob, which holds the engine's contract of the
    asset. The runner keeps what it recorded before a failure and reports the failure in its result, so a partial episode is still
    written and verified."""
    from CausalDiagnosis.agents.Causal_Diagnosis_Agent.agent_options import CausalLoopOptions
    from CausalDiagnosis.agents.Causal_Diagnosis_Agent.controller import CausalLoopRunner

    runner = CausalLoopRunner(llm=backend, server_paths=dict(launchers), options=CausalLoopOptions(**options), surface=surface)
    return harness_rule.run_limited(lambda: runner.run(question))


def render_plans(result):
    """The plans of a CausalDiagnosis run as text, for plan.txt and the audit report: every plan with its source, its steps
    with their status, and the surprise that ended it."""
    lines = [f"Differential: {json.dumps(result.differential)}", ""]
    for record in result.plans:
        plan = record["plan"]
        lines.append(f"Plan {record['index']} ({record['source']}, follow {plan.get('follow')}"
                     + (", after a surprise" if record["after_surprise"] else "") + f"): {plan.get('why', '')}")
        for n, step in enumerate(plan["steps"], 1):
            done = record["steps"][n - 1] if n <= len(record["steps"]) else None
            status = done["status"] if done else "not reached"
            note = f" {done['note']}" if done and done.get("note") else ""
            lines.append(f"  {n}. {step['tool']} {json.dumps(step['args'])} expect {json.dumps(step['expect'])} -> {status}{note}")
        for problems in record["check_problems"]:
            lines.append("  refused by the plan check: " + "; ".join(problems))
        for error in record["parse_errors"]:
            lines.append(f"  parse error: {error}")
        if record["surprise"]:
            lines.append(f"  surprise at step {record['surprise']['step']}: {record['surprise']['reason']}")
        lines.append("")
    return "\n".join(lines)


def record_causal(ep_dir, result, calls):
    """What a failure analysis of a CausalDiagnosis run needs besides the log: every model call, every plan with its
    expectations, its executed steps and the surprise that ended it, the differential, the closing answer and the trajectory
    of both servers, plus the row extras of scores.csv."""
    write_json(ep_dir / "llm_calls.json", calls)
    if result is not None:
        write_json(ep_dir / "plans.json", {"mode_of_first_plan": result.mode_of_first_plan, "differential": result.differential, "plans": result.plans,
                                           "surprises": result.surprises, "revisions": result.revisions, "fallbacks": result.fallbacks,
                                           "model_calls": result.model_calls, "end_reason": result.end_reason, "error": result.error,
                                           "server": result.server, "reader_faults": result.reader_faults,
                                           "replaced_characters": result.replaced_characters, "board": result.board})
        (ep_dir / "plan.txt").write_text(render_plans(result), encoding="utf-8")
        (ep_dir / "answer.txt").write_text(result.answer or "", encoding="utf-8")
        write_json(ep_dir / "trajectory.json", result.trajectory)
    trajectory = result.trajectory if result is not None else []
    return {
        "llm_calls": len(calls),
        "input_tokens": sum(c.get("input_tokens", 0) for c in calls),
        "output_tokens": sum(c.get("output_tokens", 0) for c in calls),
        "plans": len(result.plans) if result is not None else "",
        "surprises": len(result.surprises) if result is not None else "",
        "revisions": result.revisions if result is not None else "",
        "fallbacks": result.fallbacks if result is not None else "",
        "standing_steps": sum(1 for plan in result.plans for step in plan["steps"] if (step.get("observed") or {}).get("stands")) if result is not None else "",
        "first_plan_mode": (result.mode_of_first_plan or "") if result is not None else "",
        "causal_calls": diagnostics_calls((r["server"], r.get("tool")) for r in trajectory),
    }
