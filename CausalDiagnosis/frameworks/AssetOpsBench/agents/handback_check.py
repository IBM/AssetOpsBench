"""The hand-back check of the smoke run: on the run folders of IBM's two ports with the CausalDiagnosis MCP, whether every agent
without a step limit of its own hands control back. Only an end of the episode, its step cap, budget, horizon or wall limit, ends
such an agent, so a run of it that never hands control back ends the episode inside it. When the port returned, the record of that run then holds the review of a run that
the end of the episode stopped (STOPPED_REVIEW of the vendored ReActXen). When the wall limit or an error ended the port before it
returned, the record of the run in flight is missing, and the model calls of the episode tell instead: the episode ended inside
the agent's run when its last model call is one of the agent's.

usage: python -m CausalDiagnosis.frameworks.AssetOpsBench.agents.handback_check RUNS

For every run folder of RUNS whose run.json records such an agent, one line HANDBACK with the episodes in which every run of it
returned, those that ended inside a run of it and those in which it never ran, which are not exercised and
count as no pass, and one line HANDBACK_ENDED_INSIDE for each episode that ended inside its run. A run folder of any other agent is
passed over. The exit status is 1 when no run folder records such an agent, or when a run has an episode that ended inside its
run or none that handed back, else 0.
"""
import sys
from pathlib import Path

from CausalDiagnosis.experiments.episode_runners.run_episodes.harness_rule import HARNESS_FILE
from CausalDiagnosis.experiments.episode_runners.run_folder_layout import episode_dirs
from CausalDiagnosis.frameworks.AssetOpsBench.agents.Agent_As_Tool_Paper.sub_agent_runtime import STOPPED_REVIEW
from CausalDiagnosis.utils.json_files import read_json

# what each port records: the key of the step limits of its agents in its block of run.json (run_settings of
# Agent_As_Tool_Paper.supervisor_runner and of Plan_Execute_Paper.runner), null for an agent without one of its own, and the file
# and the list of an episode folder that hold one record for each run of an agent, with the status of its review in its metric
# (agent_runs.run_agent_as_tool and agent_runs.run_plan_execute_paper)
PORT_RECORDS = {"agent_as_tool": ("sub_agent_max_steps", "react_trajectory.json", "sub_agents"),
                "plan_execute": ("step_agent_max_steps_by_agent", "plan_execute_trajectory.json", "step_agents")}
STOPPED = STOPPED_REVIEW["status"]
# the ends of a runner in harness.json (harness_rule.runner_end_of) at which the port did not return, so its records may lack the
# run in flight
NOT_RETURNED = ("cancelled", "error")
HANDED_BACK, ENDED_INSIDE = "handed back", "ended inside"


def unlimited_agents(meta):
    """(port, agents) for a run of a port whose run.json records agents without a step limit of their own, the agents in name order
    under the names that the records of their runs carry: Agent-As-Tool keys its limits by the agent's name, and Plan-Execute by
    the name the planner knows, which is the agent's own for every agent outside AgentHive's (Plan_Execute_Paper.runner.plan_agent).
    (None, []) for every other run."""
    for port, (key, _file, _listed) in PORT_RECORDS.items():
        agents = sorted(name for name, cap in ((meta.get(port) or {}).get(key) or {}).items() if cap is None)
        if agents:
            return port, agents
    return None, []


def hand_back(records, agents):
    """How the runs of the agents end in an episode, read from the records of the runs of its agents: None when none of them ran,
    ENDED_INSIDE when the end of the episode stopped one of their runs, whose review is then STOPPED, and HANDED_BACK when every
    run of theirs returned, to the supervisor or to the next step of the plan."""
    ran = [record for record in records if record["agent"] in agents]
    if not ran:
        return None
    return ENDED_INSIDE if any(record["metric"].get("status") == STOPPED for record in ran) else HANDED_BACK


def cut_inside(calls, agents):
    """How the runs of the agents end in an episode whose port did not return, read from its model calls in order: None when
    none of them made one, ENDED_INSIDE when the last model call of the episode is one of theirs, and HANDED_BACK when another
    agent called the model after their last call."""
    named = [call.get("agent") for call in calls if call.get("agent")]
    if not set(named) & set(agents):
        return None
    return ENDED_INSIDE if named[-1] in agents else HANDED_BACK


def episode_end(ep_dir, agents, record_file, listed):
    """The end of the runs of the agents in one episode folder: from the model calls when harness.json shows that the port did not
    return, else from the records of the runs."""
    runner_end = ((read_json(ep_dir / HARNESS_FILE, {}) or {}).get("standing") or {}).get("runner_end")
    if runner_end in NOT_RETURNED:
        return cut_inside(read_json(ep_dir / "llm_calls.json", []) or [], agents)
    return hand_back((read_json(ep_dir / record_file, {}) or {}).get(listed) or [], agents)


def check(root):
    """The lines and the exit status of the module's docstring for the run folders of root."""
    judged = failed = 0
    for run in sorted(p for p in Path(root).iterdir() if (p / "run.json").exists()):
        port, agents = unlimited_agents(read_json(run / "run.json", {}) or {})
        if not agents:
            continue
        judged += 1
        _key, record_file, listed = PORT_RECORDS[port]
        ends = {ep_dir.name: episode_end(ep_dir, agents, record_file, listed) for ep_dir in episode_dirs(run)}
        counted = {end: sum(1 for value in ends.values() if value == end) for end in (HANDED_BACK, ENDED_INSIDE, None)}
        print(f"HANDBACK {run.name}: {', '.join(agents)} {HANDED_BACK} in {counted[HANDED_BACK]} episodes, {ENDED_INSIDE} in "
              f"{counted[ENDED_INSIDE]}, not exercised in {counted[None]}")
        for name, end in ends.items():
            if end == ENDED_INSIDE:
                print(f"HANDBACK_ENDED_INSIDE {run.name}/{name}: the episode ended inside the run of {', '.join(agents)}")
        failed += bool(counted[ENDED_INSIDE] or not counted[HANDED_BACK])
    if not judged:
        print(f"HANDBACK_NONE no run folder of {root} records an agent without a step limit of its own")
        return 1
    return 1 if failed else 0


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if len(argv) != 1:
        print("usage: python -m CausalDiagnosis.frameworks.AssetOpsBench.agents.handback_check RUNS", file=sys.stderr)
        return 2
    return check(Path(argv[0]))


if __name__ == "__main__":
    sys.exit(main())
