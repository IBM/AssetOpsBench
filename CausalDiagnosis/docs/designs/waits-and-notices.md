# Bounded waits, environment notices and the time tools on every clocked row

Status: settled, not built. Sections 4.1 to 4.13 are the whole design of one build, in the ten steps of section 7. No part is open: a ReAct step without a counted call takes a no_call step only for an agent without a step limit of its own, the CausalDiagnosisAgent of the rows with the CausalDiagnosis MCP, and every agent that the rows without the MCP register too takes the same no_call steps on both. The reference designs no longer change a step limit, the reply limit or that charge for those agents on the rows with the MCP, so the members of section 4.11 that carry them are checked against the code before the build.

Base: the main branch after the next release. Every path and name below was checked on the main branch as of this page, except these, which the next release brings: the test of the no_call step in the instant mode (`tests/test_idle_no_call_instant.py` of the environment), the reply kinds `ROOM_KINDS` of `text_completion_route.py`, the load check of the AssetOpsBench tool contract (`ENTRY_KEYS` and `row_problems` of `aob_tool_contract.py`), and the keys `minimum` and `omitted` of the wait row of the environment's tool contract. The next release also edits several other files of this change (the clock, the controller of the CausalDiagnosis agent, the tool contracts and the two reference designs). The design names functions and texts, not lines, so it holds across those edits.

## 1. Problem

Two rules of the environment's clock sit in the same code.

- A wait without a timeout runs to the horizon today. The rule of the environment is that every wait is bounded: a missing or empty timeout is refused, until the format error rule, built on top of this change, makes it a format error that ends the episode (section 4.7).
- A notice that arises in the step of a turn without a tool call (a `no_call` step) is held back for the next counted call today, so a wait right after it ends at once with zero cycles waited. The rule of the environment is that each turn stands alone: a notice is delivered in the turn in which it happens and is not carried to the next call, so a later wait runs its normal cycles and every call advances the clock as its mode says.

- The two time tools, `get_current_time` and `wait_for_notification`, are tools of the environment, yet a row without the CausalDiagnosis MCP does not list them, so an agent on such a row cannot read the clock or wait although the clock runs for it. The rule of the environment is that the environment's own action server serves them on every row with a clock, the three designs without the MCP included, and no new MCP server does. The repair manual `lookup_fix` and the change summary `summarize_changes_since` stay with the MCP, and the paper states that this side also holds them.

No agent design receives the notice of a turn without a tool call in that turn today, in any clock mode. The environment change alone would therefore lose the notice, so a delivery path lands in the same change. The delivery in the two reference designs, the time tools on the rows that could not wait before, and three small refactors of the same code (one object for the limits of a run, one method that runs a ReActXen agent, and the charge of a step when the engine fails between two steps) change the same functions, so they are designed once and built in one order (section 7).

## 2. Current behavior

### 2.1 The wait and its timeout

- `_wait_for_notification` in `CausalDiagnosis/environment/Causal_Diagnosis_Environment/env.py`: a timeout that is `None` or the empty text becomes the cycles left before the horizon. Any other value that `_count(timeout, 1)` does not read as an integer at or above 1 is refused with "timeout must be a positive integer, or empty for the cycles left before the horizon". Its docstring says "A missing or empty timeout waits up to the horizon."
- `_count` is the one reader of integer arguments. A read without `cycles` is already refused by it, so the wait is the one tool whose missing integer has a default.
- `_refuse` costs one step and, in the instant mode, one cycle.
- `wait_timeout` in `CausalDiagnosis/environment/Causal_Diagnosis_Environment/layers/layer_2_real_time.py`: the timeout is one cycle in the instant mode, "where a wait takes its cycle like every other call".
- `wait_for_next_notification` in `CausalDiagnosis/environment/Causal_Diagnosis_Environment/clock/time_tools.py`: the loop returns "notification" before any cycle runs when a notice is already pending.
- The advertised schema already lists `timeout` as required (`CausalDiagnosis/mcp_servers/Environment_Actions_MCP/main.py` marks every parameter required and drops its `None` default). The listed description still ends "the cycles left before the horizon when it is left empty".
- The wording of the default stands in `env.py`, `clock/time_tools.py` (header and description), `CausalDiagnosis/environment/Causal_Diagnosis_Environment/tool_contract.json` (the duration rule of the wait row), `briefing.py` (the wait entry), `CausalDiagnosis/frameworks/AssetOpsBench/tool_servers/aob_briefing.py`, `CausalDiagnosis/docs/environment.md` (the tool row, the refusal row and the log row), `CausalDiagnosis/docs/environment-actions-mcp.md`, the tests of `test_env.py`, and the two frozen listings of the general agent's tests.

### 2.2 Notices and the carry

- `NOTIFYING_EVENTS` of `env.py` are `work_order_executed`, `work_order_closed`, `failure` and `alarm`. `notifications()` returns the notifying log entries after `_notified`, then the messages of the step (the timeout of a wait), then the stop message when the episode is over. `_notification_pending` is what the wait loop asks.
- The carry, in `step()`:

```python
notifications = self.notifications()
if action.get("type") != NO_CALL_ACTION:
    # a no_call step answers no agent, so its notifications stay pending for the next counted call
    self._notified = len(self.log)
```

  The guard was added because a notice in a no_call step reached no agent.
- What the carry does: the answer of a no_call step lists its notices, every later no_call step lists them again, the next counted call lists them once more, and a wait that is this next call ends at once (waited 0, `ended_by` notification), in the instant mode too. `CausalDiagnosis/environment/Causal_Diagnosis_Environment/tests/test_idle_no_call.py` pins this.
- The texts that describe the rule say "since the previous call": `briefing.py`, `aob_briefing.py`, the description of `get_current_time` in `clock/time_tools.py`, `tool_contract.json`, `CausalDiagnosis/frameworks/AssetOpsBench/tool_servers/aob_tool_contract.json`, `clock/notifications.py`, the docstrings of `env.py`, `CausalDiagnosis/docs/environment.md` (the `notifications` row, which also states the carry), `CausalDiagnosis/docs/environment-actions-mcp.md`, `CausalDiagnosis/docs/README.md` and the description of `CausalDiagnosis/configs/layer_presets/real_time.json`.

### 2.3 The path of the answer of a no_call step

- `CausalDiagnosis/agents/utils/idle_hook.py`: `no_call()`, `iteration_end(acted)` and `aiteration_end(acted)` return only whether the episode ended.
- The rig rows: `no_call_entry` in `CausalDiagnosis/experiments/episode_runners/run_episodes/play_one_episode.py` sends the step, receives the envelope text and drops it.
- The AssetOpsBench rows: `Meter.no_call` in `CausalDiagnosis/frameworks/AssetOpsBench/tool_servers/metering_layer.py` steps the engine, `_close` builds the receipt with the cycle and the notifications, records it and returns the text that an agent would read, and `no_call` returns only the end flag.

So the answer of every no_call step exists and is recorded, and on both kinds of row the driver throws it away before any design sees it.

### 2.4 How each row reaches the environment's actions

Every row of record already connects to the environment's action server, and no row needs a new connection.
- Every run line of every grid file under `CausalDiagnosis/cluster_jobs/grids/` plays `--servers aob`, and none plays `--servers rig`.
- The surface `aob` registers the servers `iot`, `fmsr`, `wo` and `task` on every row and names `task` as the server of the environment's actions (`CausalDiagnosis/frameworks/AssetOpsBench/__init__.py`). The diagnostics server is added only when the configuration lists it (`registered_servers` of `CausalDiagnosis/experiments/episode_runners/servers_of_a_run.py`).
- The process of `task` is `EpisodeServer` of `CausalDiagnosis/frameworks/AssetOpsBench/tool_servers/server.py` over `Meter` of `metering_layer.py`. `Meter.listed_tools` takes the tool definitions of the rig's action server (`build_server` of `CausalDiagnosis/mcp_servers/Environment_Actions_MCP/main.py`, built with `DEFINITIONS_ONLY`) and keeps the names of `Meter.tools_of("task")`, which `meter_config` fills from `tools_for("task", config)` of `aob_tool_contract.py`.
- A call of a task tool goes through `Meter._call` and `Meter._task`: `action_of` of `main.py` builds the engine action, the session steps it, and the engine's own handler answers. A tool that the row does not list reaches the engine as the action `unlisted_tool`, which refuses it and counts one step.
- So the two time tools are tools of this server on every row. The one thing that hides them on a row without the MCP is the second step of `tools_for`: on the task server of a configuration without the diagnostics server it keeps only the names of `FRAMEWORK_LEVEL_ACTIONS`, the asset profile, the diagnosis, the declaration and finish.

What differs by design:

| Design | How it reaches the task server | Where it reads what the row lists |
| --- | --- | --- |
| Plan-and-Execute | `CausalDiagnosis/frameworks/AssetOpsBench/agents/Plan_Execute_Paper/runner.py` opens the sessions of the run's servers and gives their definitions to `Runtime`. Each step agent gets one tool per definition of the servers of its spec (`Runtime.tools_of`), and TaskAgent's server is `task` | the definitions of the opening listing. TaskAgent's own examples are one per tool it holds (`_per_tool` of `sub_agent_registry.py`). The planner knows TaskAgent by `plan_agent` of `runner.py`, which returns a fixed description (section 2.7) |
| Agents-as-Tools | `supervisor_runner.py` builds the same `Runtime`. The supervisor calls TaskAgent as a `SubAgentTool` (`agent_builders.py`), whose run is `Runtime.run_sub_agent` | the same definitions. The supervisor reads TaskAgent's description for the tools it holds (`description_for`, which calls `_task_description` of `sub_agent_registry.py`) |
| The CausalDiagnosis agent | `AobSurface` of `CausalDiagnosis/frameworks/AssetOpsBench/agents/causal_diagnosis_agent_surface.py` binds its steps of the kinds time and wait to `get_current_time` and `wait_for_notification` of the server `task` | the opening listing gives the tools it holds, and `serves` chooses the sentence of the wait or the text `WITHOUT_WAIT`, the opening read of the time, and the forward read where no wait is served |

The listing depends on the layer through the first step of `tools_for`, the layer rule `lists_tools` of `CausalDiagnosis/environment/Causal_Diagnosis_Environment/layers/__init__.py`: the tools of the real-time row are listed when the switch `time_tools` of big layer 2 is on (`layers/layer_2_real_time.py`). On every preset that the drivers load by name the switch is on exactly where a clock runs. The rig's own server set lists all of its actions on every row, whatever the switch says (`test_the_rig_action_server_lists_all_twelve_actions` of `CausalDiagnosis/frameworks/AssetOpsBench/tool_servers/tests/test_tool_levels.py`). No grid line plays it, and the two reference designs refuse it. The scripted agent and the MCP follower of the framework declaration read the same listing as the three designs.

### 2.5 The two time tools today

| Aspect | Where | What it says |
| --- | --- | --- |
| Definitions | `build_server` of `main.py` | `get_current_time()` and `wait_for_notification(timeout)`. `_advertised` lists every parameter as required and drops its default, so the listed schema of the wait is one required integer `timeout` |
| Handlers | `_get_current_time` and `_wait_for_notification` of `env.py` | the first returns `time`, `horizon`, `seconds_per_cycle` and `think_seconds_per_cycle`, with `seconds_per_token` in the token mode, `budget_left` with a budget and `day` with anchors. It moves no clock and logs the event `current_time`. The second is section 2.1 |
| Steps | `step()` of `env.py` | every action, these two included, counts one step of the step cap |
| On the task server | `metering_layer.py` | `get_current_time` gains `current_datetime`, the timestamp of the cycle. `_close` records the call and, on a row with receipts, ends the answer with the receipt line |
| Contract rows | `tool_contract.json` and `aob_tool_contract.json` | both are reads, free and not scored. On the task server both entries stand on the row `real_time` |
| Texts that follow the listing | `aob_briefing.py`, `_per_tool` and `_task_description` of `sub_agent_registry.py`, the surface of the CausalDiagnosis agent | each names a time tool only where the row lists it |
| A second copy | none | the CausalDiagnosis MCP lists no time tool, and its one mention of the two names reads whether the row lists them (`CausalDiagnosis/mcp_servers/Causal_Diagnosis_MCP/advice/troubleshooting_plans.py`). AssetOpsBench's own server `utilities`, which has two wall clock tools, is hidden on every row |

### 2.6 The charge of a ReAct step and the limits of a run

- `Runtime.step_charge(spec)` of `CausalDiagnosis/frameworks/AssetOpsBench/agents/Agent_As_Tool_Paper/sub_agent_runtime.py` returns a `ReactStepCharge` for an agent without a step limit of its own (`spec.max_steps` is `NO_STEP_CAP`) and `None` for every agent with one, on every run. Only the CausalDiagnosisAgent of the rows with the CausalDiagnosis MCP has no step limit of its own.
- The wiring of the charge is written twice, in `Runtime.run_sub_agent` and in `_agents` of the Plan-and-Execute runner, each with its own tests of whether a charge exists. In both, `charge.close()` follows `agent.run()` outside any `finally`. An agent with a step limit of its own gets `Runtime.episode_ended` as its `stop_when`, a callable that does not know its agent.
- `ReactStepCharge` starts its count at 1, as the engine counts steps, and at each call and at `close()` charges one no_call step for every step of its agent since the last charge that made no counted call.
- The limits that a run with the MCP changes are derived from the servers in several places: `with_mcp` of `sub_agent_registry.py`, `request_settings` and `Runtime` of `sub_agent_runtime.py`, `run_settings` and the reply room of the route in `supervisor_runner.py` and in the Plan-and-Execute runner, `build_supervisor` of `agent_builders.py`, `step_agent_options` of the runner, and the refusal of a served context below `SERVED_CONTEXT_MIN` in `CausalDiagnosis/frameworks/AssetOpsBench/agents/agent_runs.py`.
- `CLOCK_WITHOUT_WAIT` of `CausalDiagnosis/agents/Causal_Diagnosis_Agent/tool_surfaces.py` has no reader. The text of the path without a wait that the agent reads is `WITHOUT_WAIT` of the surface file.

### 2.7 Facts of the reading that shape the build

- The engine (`CausalDiagnosis/frameworks/AssetOpsBench/agents/ReActXen/agents/react/agents.py`) asks `stop_when` before every step and once after each round, after `per_round_info` has grown by one. Every way out of a step advances `step_n` by one at its end, and a step that raises advances nothing. So when a step raises, the call before it has charged every completed step, and the step that raised is not counted, with or without a `finally`. A `finally` around the run changes one case only: an exception between the end of a step and the next call of `stop_when` (the engine's loop check, the shortening of the scratchpad, the summary of the round).
- A new round resets `step_n` to 1, and the count of `ReactStepCharge` is never reset, so with more than one round the steps of a later round below the earlier count would not be charged. `REFLECTIONS` is 1, so no run is affected today.
- Every preset that the drivers load by name lists the diagnostics server, and the stored digests (`CausalDiagnosis/experiments/run_verification/invariant_digests.json`) are computed on those presets, so they hold the listings, the briefings and the scripted episodes of the level with the MCP alone. Their texts family hashes the listings, the briefings, the profiles and the texts of the CausalDiagnosis agent, and no prompt of the two reference designs.
- The Plan-and-Execute planner knows TaskAgent by its fixed description, which ends "Where the task has a clock it also reads the clock and waits for notifications, and where repair rules hold it looks up the repair manual." The supervisor of Agents-as-Tools reads the description for the tools TaskAgent holds instead. So the planner of a row is told of tools that TaskAgent may not hold there: the clock on a row without one, and the manual on every row that does not list it.
- Two tests pin the wiring of the hook. `test_a_step_agent_runs_with_the_settings_of_the_archived_wrapper` of `CausalDiagnosis/frameworks/AssetOpsBench/agents/Plan_Execute_Paper/tests/test_plan_execute_paper.py` asserts that the `stop_when` of a step agent with a step limit of its own is the method `Runtime.episode_ended` itself. `test_a_react_step_is_charged_once_however_often_its_agent_asks_to_stop` of `CausalDiagnosis/frameworks/AssetOpsBench/agents/Agent_As_Tool_Paper/tests/test_meta_agent.py` plays the charge on a stand-in agent that has a `step_n` and no `per_round_info`, and asserts that `step_charge(spec)` is `None` for an agent with a step limit of its own. `run_settings` is asserted by value in both files, and `request_settings` is compared by value in `CausalDiagnosis/experiments/episode_runners/tests/test_harness_rule.py` and `CausalDiagnosis/frameworks/AssetOpsBench/agents/Agent_As_Tool_Paper/tests/test_harness_records.py`, so both keep their signatures.
- What a call of a task tool that the row does not list is today depends on the caller. A direct client (the scripted agent, the MCP follower) is refused by the engine as `unlisted_tool` and takes one step. In the two reference designs the engine knows only the tools built from the listing, answers "Invalid Action detected" into the scratchpad itself, and nothing reaches the environment, so that ReAct step takes no step of the episode, except for an agent without a step limit of its own, whose charge takes a no_call step for it. In the CausalDiagnosis agent the plan check refuses a step of a kind the row does not serve (`CausalDiagnosis/agents/Causal_Diagnosis_Agent/plan/plan_check.py`), the steps before it run, the rest goes to the next planning turn with the reason, and a turn without a counted call takes its no_call step.

## 3. Where a notice of a turn without a call arises and who reads it

A turn is one model request of a design and what the design does with the reply, up to its next model request. The no_call step of a turn runs after the model's reply of that turn, so no design can show the notice of that step to its model inside the same request. "Delivered in that turn" therefore means: the design receives the answer of the no_call step when the step returns, and its model reads the notices at its next request, before it decides anything else. This is the delivery point of the agent loop of ARE (Meta's Agents Research Environments), which pulls its message queue before every step.

By clock mode:

| Clock mode | Cycles that a no_call step plays | Notices that can arise in it |
| --- | --- | --- |
| `declared` | none, the thinking is 0 | none, except the stop message at the step cap, which the hook's flag already carries |
| `generation_time` | the thinking cycles that the chess clock charges at the entry of the step | any of the four notifying events, and the stop message |
| `generated_tokens` | the thinking cycles of the tokens generated since the previous call | the same |
| `instant` | one cycle | the same |

Every site that takes a no_call step:

| Site | Code | Next model request |
| --- | --- | --- |
| A planning turn of the CausalDiagnosis agent without a counted call | the end of `_execute` in `CausalDiagnosis/agents/Causal_Diagnosis_Agent/controller.py` | its next planning turn |
| A planning round of Plan-and-Execute | the planning rounds of `CausalDiagnosis/frameworks/AssetOpsBench/agents/Plan_Execute_Paper/runner.py`; only a `failure` can arise, since the rounds come before the first counted call | the planner or reviewer of the next round, then the first step agent |
| The final pass of Plan-and-Execute | `runner.py` | none, the run ends |
| A ReAct step without a counted call of an agent without a step limit of its own (the CausalDiagnosisAgent of the rows with the CausalDiagnosis MCP), that is not the agent's last | `ReactStepCharge` in `CausalDiagnosis/frameworks/AssetOpsBench/agents/Agent_As_Tool_Paper/sub_agent_runtime.py` | the next step of the same agent |
| The last step (Finish) of such an agent | the call of `stop_when` after the round in ReActXen's `ReactReflectAgent.run`, with the caller's `close()` after `agent.run()` as the net | Agents-as-Tools: the next step of the supervisor; Plan-and-Execute: the next step agent, or the summarizer |
| A supervisor step whose subtree made no counted call | `supervisor_turn` of `sub_agent_runtime.py` | the next step of the supervisor |
| The harness's own no_call step at the finish or the cut | `no_call_at` of `play_one_episode.py` | none |
| The MCP follower and the reference policies | every step is a call | not concerned |
| The general agent | `CausalDiagnosis/agents/Causal_Diagnosis_Agent_next/controller.py` has no loop yet | a contract for its loop (4.6) |

Today no existing design receives the answer at any of these sites, in the three modes in which a no_call step plays cycles. The cause is one for all of them: the hook hands back a flag and the driver drops the answer.

On a row without the MCP the ReAct steps of a sub-agent or a step agent take no no_call step, since each has a step limit of its own, so the sites of such a row are the planning turn of the CausalDiagnosis agent, the planning rounds and the final pass of Plan-and-Execute, the supervisor step whose subtree made no counted call, and the harness's own step. Before the time tools reached those rows they could not wait, so the worst case of a lost notice, a wait that runs to its timeout for a close that already happened, could not arise there. With the time tools on every row with a clock it can, which is why the delivery is proved on all six rows (section 10).

## 4. The proposed design

One rule for the whole change: the time tools are tools of the environment and follow the clock layer on every row, and every step of the episode stands alone. Its answer lists the notices of its own cycles and nothing older, and the answer of a step without a tool call reaches the design that took it before that design's next model request. A wait is then an ordinary step: it needs a bound, it starts with nothing pending from an earlier step, and it runs its cycles. The rule holds on all six rows, the three designs with and without the MCP.

### 4.1 Environment: no notice is held across steps

In `step()` of `env.py` the guard and its comment are deleted:

```python
notifications = self.notifications()
self._notified = len(self.log)
```

What follows, by reading the code:
- The answer of every step, a no_call step included, lists the notifying events logged during that step, once. No later answer lists them again.
- When a step starts, the only notices that can be pending are those of its own thinking cycles, which `step()` plays before the action. They belong to that step.
- In the instant mode the thinking is 0, so nothing is pending when a wait starts. `wait_timeout` gives it one cycle, the loop runs that cycle, and the wait ends by a notification of that cycle or by its timeout. Every call but `get_current_time` then advances the clock by one cycle without exception, as the briefing and the `instant` line of the tool contract already say.
- `_notified` equals `len(self.log)` after every step, so the replay of the stored actions needs no rule of its own for it.

### 4.2 The hook gains an inbox for the answers of no_call steps

In `CausalDiagnosis/agents/utils/idle_hook.py`:
- `deliver(answer)`: the driver's entry calls it with the answer of the no_call step it just sent, as the text that the server of the row writes for an answer (the envelope JSON on the rig rows, the body and the receipt line on the AssetOpsBench rows).
- `take()`: returns the answers delivered since the last `take()`, oldest first, and empties the inbox. Outside an episode it returns an empty list.
- `bound(no_call)` starts an episode with an empty inbox and drops what is left when it exits.
- `no_call()`, `iteration_end(acted)` and `aiteration_end(acted)` keep their contract: True when the environment ended the episode.

The hook is already the one module-wide binding between the driver and every design, with one episode bound at a time, so the inbox follows the same rule and adds no second channel. The functions keep returning a flag because the test stand-ins and the callers read their result as a flag, and a returned answer object would be truthy at every one of them.

### 4.3 The driver's entries deliver the answer

- Rig rows, `no_call_entry`: keep the text that the call returns and hand it to `idle_hook.deliver` before returning the end flag.
- AssetOpsBench rows: `Meter` gains `no_call_step()`, which does what `no_call()` does today and returns the pair of the end flag and the text that `_close` built. `no_call()` returns the first item of that pair, so its callers (in `play_one_episode.py` and in `CausalDiagnosis/experiments/run_verification/replay_check/episode_replay.py`) and the tests of `CausalDiagnosis/frameworks/AssetOpsBench/tool_servers/tests/test_no_call_entry.py` keep their contract. The entry calls `no_call_step()` and delivers the text.
- `no_call_at`, the harness's own step at the finish or the cut, delivers nothing, since no model request follows it.

### 4.4 The CausalDiagnosis agent reads the answer into its board

After `aiteration_end(made_calls)` at the end of `_execute` the controller takes the inbox and, for each answer, parses it with the surface of the row (`parse` of `CausalDiagnosis/agents/Causal_Diagnosis_Agent/tool_surfaces.py` on the rig, the surface of `CausalDiagnosis/frameworks/AssetOpsBench/agents/causal_diagnosis_agent_surface.py` on the AssetOpsBench rows), then does what `_act` does with every answer in its last lines: `board.update_status(data)`, `board.add_notifications(data.get("notifications"))`, and the end reason when the answer shows the end of the episode. These lines move into one small method that both paths call, so an answer is read the same way whoever asked for it.

The next planning prompt then shows the new cycle, the steps left, the closed order and the timeline entry through the board sections that exist today. No prompt text of the agent changes. When a no_call step ends the episode, the board now holds the reason that the stop message carries (`_end_reason`), where today its end reason stays empty and the summary says "by the environment".

### 4.5 The two reference designs read the answer before their next ReAct step

One rule for the vendored ReActXen engine: at the call of `stop_when` that stands before a step of a ReActXen agent, the runtime takes the inbox and appends each answer, on one line, to the end of that agent's scratchpad. At the call after a round the answer stays in the inbox for the next agent that takes a step.

- The hook point exists. Every agent of the two designs is a `ReactReflectAgent`, and the engine asks its `stop_when` at two places: before each step, inside the loop of `ReactAgent.run` (`CausalDiagnosis/frameworks/AssetOpsBench/agents/ReActXen/agents/react/agents.py`), and once after each round, in `ReactReflectAgent.run`. `stop_when` is the fork's one additive switch in that file. The runtime owns the callables behind it, `episode_ended`, `supervisor_turn` and `ReactStepCharge.__call__` today, which section 4.12 makes one callable per agent.
- The two calls are told apart by the agent's `per_round_info`: the engine adds one entry to it between the loop and the call after the round, so that call is the one at which the list has grown since the hook's previous call. The state of the agent does not tell them apart, because the loop has exits that leave the agent neither finished nor halted (the engine's early stop for a repeated action, which both designs switch on, and its time limit).
- Order inside the callable: charge first, which may send a no_call step and fill the inbox; then, at a call before a step and when the episode is not over, deliver; then answer whether to stop. After such a call the engine always takes the step.
- How the callable reaches its agent: one method of the runtime builds and runs every ReActXen agent of a run and binds the agent to its callable before the run (section 4.12). For the supervisor the callable reads the runtime's supervisor, as `supervisor_turn` does today.
- The call after a round charges the last step and delivers nothing. The caller's own `close()`, which section 4.12 moves into a `finally`, stays as the net. The answer of a Finish step is not added to the scratchpad of an agent that is done, and it is not lost when a further round resets the scratchpad. Both designs run one round per agent today (`REFLECTIONS` is 1).
- The text is the answer on one line by `one_line` of `CausalDiagnosis/frameworks/AssetOpsBench/agents/Agent_As_Tool_Paper/react_tool_adapter.py`, the form in which every tool answer reaches a ReActXen agent, after one space.
- A sub-agent or a step agent with a step limit of its own gets `episode_ended` as its `stop_when` today, which does not know its agent. Section 4.12 gives every agent the callable of the runtime on every run, so that the runtime can reach the scratchpad on every run.

Where the text lands:

| Site | Where the model reads it |
| --- | --- |
| A step that is not the last | at the end of the observation of the step that was charged, where the receipt line of an environment tool's answer stands |
| A supervisor step | at the end of the supervisor's observation of that step |
| The Finish of a sub-agent (Agents-as-Tools) | at the end of the supervisor's observation of the sub-agent's reply, delivered when `supervisor_turn` is asked before the supervisor's next step |
| The Finish of a step agent (Plan-and-Execute) | at the head of the scratchpad of the next step agent, before its first step. When the summarizer is next, the run ends and nothing is delivered |
| A planning round (Plan-and-Execute) | at the head of the scratchpad of the first step agent. The planner and reviewer prompts are IBM's templates and take no added text |

Facts of the engine that this relies on, read and not run:
- The scratchpad is reset to the empty text when an agent starts.
- The engine itself appends feedback text to the scratchpad between two steps, so an append between steps is the engine's own practice. When such feedback follows the observation, the delivered text joins the feedback line.
- A Finish that succeeds writes no observation and ends the loop, so its no_call step is charged by the call after the round. This is why the Finish of an agent delivers to the next agent that takes a step.
- The engine's reviewer and its reflection read the scratchpad of their own agent. A line delivered before a step is part of that scratchpad, as the receipt of a tool answer is.
- `truncate_scratchpad` shortens only the lines that open with Observation. The delivered text is one line, so on an observation line it is shortened with that line, as a receipt is today.

What does not change: IBM's prompt templates, the engine's code, the JSON reply of a sub-agent, the trajectory records, and the step counts of every run that the engine does not end by an exception between two steps (section 4.12). The delivery point in these designs is the next ReAct step, the next model request that can call a tool. The one residual: the notice of a planning round, which can only be a `failure` of the non-strict failure rule, reaches the first step agent and not the planner of a later round. Under the strict rule the episode ends and the flag stops the run as today.

This gives every design the same delivery point, before its next model request. The main comparison of the paper is the three designs with and without the MCP, and a design that learns of a close one request later than another is compared on unequal information.

### 4.6 The general agent: one sentence of contract

The general agent has no loop yet. Its plan (`CausalDiagnosis/docs/general-agent-plan.md`, section Reading answers) already gives one shape for every answer, with `status` and `notifications`. The section The loop of that page gains one sentence: after the idle hook of a turn, the loop takes the inbox and reads each answer with the reader of answers into the status and the notifications, before it builds its next request. The `no_event` check of a step does not apply, since a turn without a call has no step of the plan.

### 4.7 Bounded waits

In `_wait_for_notification` the read and the refusal become:

```python
timeout = _count(action.get("timeout"), 1)
if timeout is None:
    return self._refuse(action, "timeout must be a positive integer", think)
```

- A missing, `None`, empty, zero, negative or non-integer timeout is refused with exactly "timeout must be a positive integer", the form of the read's refusal "cycles must be a positive integer". The refusal is one step, and one cycle in the instant mode, like every refusal.
- No cap: a timeout beyond the cycles left is cut by the horizon as today.
- The docstring loses "A missing or empty timeout waits up to the horizon."
- `CausalDiagnosis/mcp_servers/Environment_Actions_MCP/main.py` does not change: the schema already lists the parameter as required, and a value of `None` that still arrives is refused by the environment.
- The rule is fixed, not a switch. ARE's own tool is bounded too, but there an omitted timeout is a wait of zero; here the timeout has no default and is at least one cycle, and the header of `clock/time_tools.py` states both differences from ARE.
- The format error rule of the tool contracts ([format-errors.md](format-errors.md)) is built on top of this change. Once it is built, a wait without its timeout, or with a value that writes no integer, is a missing parameter, a format error, and ends the episode on all six rows, and a timeout below 1 stays a refusal. The description and every example of the wait state the timeout. Until that rule is built both are refusals with the one text.

### 4.8 Texts

Bounded waits, every sentence that states or implies an empty timeout:

| Place | Change |
| --- | --- |
| header of `clock/time_tools.py` (changes from ARE) | the timeout has no default and is at least one cycle, where ARE's defaults to 0 and takes 0 |
| listed description of the wait in `clock/time_tools.py` | the last sentence becomes "timeout is the largest number of cycles to wait, a positive integer." |
| `tool_contract.json`, the duration rule of the wait row | drop "the cycles left before the horizon when the timeout is empty," |
| the wait entry of `briefing.py` and of `aob_briefing.py` | "or for timeout cycles, the cycles left before the horizon when it is empty," becomes "or for timeout cycles, a positive integer," |
| `repair_step` of `briefing.py` | ", and wait for the notifications of their closes" becomes ", and wait for the notifications of their closes only if you will read after them" |
| `CausalDiagnosis/docs/environment.md` (tool row, refusal row, log row) and `CausalDiagnosis/docs/environment-actions-mcp.md` (tool row) | the parameter is a positive integer, the refusal row reads "timeout must be a positive integer" for a timeout that is missing, empty or no integer at or above 1, and the log row drops the empty case |

Notices, every sentence that says "since the previous call" of the notifications (section 2.2):
- "since the previous call" becomes "since the previous step", since a step is a counted call or the step of a turn without a call, the word the briefings already use for the step cap.
- `idle_turn_sentence` of `briefing.py`: the clause "still takes one step" gains "whose answer, with its notifications, reaches you before your next request".
- `CausalDiagnosis/docs/environment.md`, the `notifications` row: its last sentence (the carry) becomes: the answer of the `no_call` step lists the messages of its own cycles like the answer of a call, the driver hands that answer to the agent before its next model request, and no later answer lists them again.
- `clock/notifications.py`: the docstring says that every answer carries the messages of its own step and that the driver hands the answer of a step without a tool call to the agent before its next model request, which is ARE's pull at the start of a step for that case.
- The description of `CausalDiagnosis/configs/layer_presets/real_time.json` is reworded the same way, so no copy of the old sentence is left.

The time tools on every row with a clock (section 4.10), every sentence that gives the two tools to the level with the MCP: the text of the server `task` in `aob_tool_contract.json` (which also leaves the declaration out of the level without the MCP), the docstring of `tools_for`, the docstring of `_serves` in `aob_briefing.py`, the docstring of `_task_description`, the module docstring of `test_tool_levels.py`, the comment beside `TIME_TOOL, WAIT_TOOL` in `tool_surfaces.py` (section 4.13), and the sentences of `CausalDiagnosis/docs/environment.md`, `CausalDiagnosis/docs/environment-actions-mcp.md`, `CausalDiagnosis/docs/experiments.md`, `CausalDiagnosis/docs/README.md`, `CausalDiagnosis/docs/challenges.md`, `CausalDiagnosis/docs/general-agent-plan.md` and `CausalDiagnosis/environment/README.md` that do so. The registered sentence `tool_levels` of `CausalDiagnosis/experiments/table_definitions/registered_analysis.json` becomes: "Every row plays the framework's tools with get_asset_profile and the three answer tools, submit_diagnosis, declare_insufficient_evidence and finish, and with get_current_time and wait_for_notification where its layers run a clock. A row with the MCP adds lookup_fix where repair rules run on a clock, summarize_changes_since and the four tools of the MCP." No registered family or test changes with it.

The two briefing versions (`BRIEFING_VERSION` of `briefing.py` and of `aob_briefing.py`) each go to their next number, once for the whole change, since the briefing of the AssetOpsBench rows changes both by its text (the wait, the notices) and by the listing. The exact sentences are settled with the text tests. The sentences on thinking time and generated tokens keep "since the previous call", which is correct there. IBM's prompt templates, the vendored engine, the in-context examples and the two frozen listings of the general agent are not edited.

### 4.9 `layers/layer_2_real_time.py`: nothing changes

Its code and docstrings already state the rule that 4.1 makes true: `thinking`, `action_cycles` and `wait_timeout` say "a wait takes its cycle like every other call", and the module docstring names no carry.

### 4.10 The time tools on every clocked row

The environment's action server serves the two time tools on every row with a clock, the three designs without the MCP included. The change is one rule of the listing. It adds no server and no connection (section 2.4), and it changes who lists the two tools and nothing of what they are. With it the contrast of a design with and without the MCP no longer differs in the time tools. Other differences follow the MCP: the repair manual and the change summary stay with it, and for the two reference designs the limits of a run, among them the reply room, stay tied to it (section 4.11). The step limit of an agent, and with it whether its ReAct steps without a counted call are charged, follows the agent and not the row.

**The listing: each task tool declares its level.**
- Each entry of the table `task` of `aob_tool_contract.json` gains one key `level` with one of two values. `every_row`: served on every row whose layers list the tool. `with_mcp`: served only on a row that lists the diagnostics server. `get_asset_profile`, `submit_diagnosis`, `declare_insufficient_evidence`, `finish`, `get_current_time` and `wait_for_notification` say `every_row`. `lookup_fix` and `summarize_changes_since` say `with_mcp`.
- `tools_for` keeps its two steps. The layer rule first: the entries whose row `lists_tools` lists. Then, on the task server of a configuration without the diagnostics server, the entries whose level is `every_row`. The tuple `FRAMEWORK_LEVEL_ACTIONS` and its comment go, because the contract now holds what it held.
- The load check of the contract gains the key: `ENTRY_KEYS` of `aob_tool_contract.py` names `level`, and `row_problems` refuses, naming the tool, an entry of the task server that states no level or a level outside the two, and an entry of another server that states one. The two values are named once, as constants of that module, and the rule and the check read the constants.
- The switch stays. `time_tools` of big layer 2 stays the one condition, and a composition with the switch off lists the two tools on no row. "Every row with a clock" is, in code, every configuration whose layers list the tools of the real-time row, which is the same set on every preset (section 2.4).
- The path of the CausalDiagnosis agent without a wait stays. After the change it is reached through the switch alone: the forward read, the text `WITHOUT_WAIT` and the prompt pairs of the kind wait.
- The key reaches no text. The public tool table copies named keys of an entry (`_public_row`), the briefing reads the row, the action and the class of an entry, and the listed definitions come from the action server by name (`Meter.listed_tools`). With the MCP the listing is today's on every configuration, so no stored digest moves because of the key (section 2.7).

Why the declared level and not one more line in `tools_for` for the tools of the real-time row: the tuple is a second list of names beside the contract, and a rule on the row name would tie the level to the layer, which the repair manual shows to be a separate fact. With the declaration the side of each tool is one word of data. Undo: one line in `tools_for`, and no new key.

**What follows by data.** On a row without the MCP whose layers list the time tools, the briefing changes at each of its three guidance levels, and on no other row. On the full environment at level 3 it gains the clock sentence with the two tools, the line of `get_current_time`, the line of `wait_for_notification`, the receipt sentence with the timeout of a wait, and the repair step that waits for the notifications of the closes, in place of the sentences they replace. TaskAgent's description for the held tools gains "Where the task has a clock it also reads the clock and waits for notifications." and TaskAgent gains its two examples (`in_context_examples.py`). The CausalDiagnosis agent takes the texts of a row that serves the wait and the time. The listing of a run line changes only where the line plays a configuration without the diagnostics server whose layers list the time tools, and then by exactly the two names.

**The planner reads the description for the held tools.** `plan_agent` of the Plan-and-Execute runner gives the planner the description that the supervisor of Agents-as-Tools reads, `description_for` of TaskAgent's spec for the tools it holds on the row (`Runtime.tools_of`), in place of the fixed text. An agent that carries the paper's description is still known by AssetOpsBench's own text, and the names that the runner records do not change. The planner's text then equals today's fixed text exactly where TaskAgent holds every task tool, on a configuration with the diagnostics server whose layers list the tools of the real-time row and the repair manual. On every other configuration it loses the clauses of the tools that TaskAgent lacks: the clock clause on a configuration without a clock, with or without the MCP, and the manual clause wherever `lookup_fix` is not listed, every row without the MCP included. The assertion of `test_the_planner_knows_an_agent_by_the_archive_only_when_it_carries_the_papers_description` on TaskAgent's fixed text changes in the checks change of the listing step. No stored digest holds this text (section 2.7).

**The two tools on every row.** The table is the specification that the tests of section 8 pin on all six rows. Where it says "with this change", the bounded wait and the notices of this page change the tool.

| Aspect | `get_current_time` | `wait_for_notification` |
| --- | --- | --- |
| Name and source | ARE's System app, adapted in `clock/time_tools.py` | the same |
| Listed schema | no parameter | one parameter `timeout`, type integer, required, no default (`_advertised`). The schema does not change |
| Accepted values | none | an integer at or above 1, read by value as every count of the environment is (`_count`, so "3" is 3). With this change a missing, empty, zero, negative or non-integer timeout is refused with exactly "timeout must be a positive integer" (section 4.7). No upper bound: the horizon cuts a long wait |
| Result | `time`, `horizon`, `seconds_per_cycle`, `think_seconds_per_cycle`, with `seconds_per_token` in the generated_tokens mode, `budget_left` when the configuration has a budget, and `day` when it anchors a recorded scenario. On the task server also `current_datetime`, the timestamp of the cycle | `time`, `waited` (the cycles the wait ran) and `ended_by`, one of `notification`, `timeout` and `stopped` |
| Around the result | on the rig's server the envelope of every answer (`time`, `steps_left`, `open_work_orders`, `episode_over`, `notifications`). On the task server the result as JSON and, on a row with receipts, the receipt line | the same. A wait that reached its timeout adds the message `wait_timeout` to the notifications of its own answer |
| The clock | the action moves no cycle in any clock mode. The thinking cycles of the call are charged before it, as for every call, in the two thinking modes | runs one cycle at a time until a notification is pending, the timeout is reached or the clock can run no further. In the instant mode it takes one cycle like every other call. With this change nothing is pending from an earlier step when it starts |
| Step cap | one step | one step, a refused wait included |
| Price and score | free, not scored | free, not scored. The downtime of the cycles it runs accrues |
| In the two reference designs | a counted call, so a ReAct step that makes it takes no no_call step | the same |
| Log of the engine | the event `current_time` | the event `wait` with `timeout` and `ended_by`. A refused wait is a refusal entry with its reason |
| Record of the episode | on the task server one entry of `tool_calls` in the state file (server, tool, arguments, price 0, time, cycles, notifications, the receipt) and the text for the transcript. In the run folder the call in the trajectory of the design | the same, with `cycles` equal to `waited` plus the thinking cycles of the call |
| Description | the description of `get_current_time` in `clock/time_tools.py`. A row without the MCP lists no server outside the environment, so it reads the default text of the clock design (`CausalDiagnosis/docs/designs/tool-time-clock.md`). With this change "since the previous call" becomes "since the previous step" | the description of the wait in `clock/time_tools.py`. With this change its last sentence becomes "timeout is the largest number of cycles to wait, a positive integer." |

**One copy per row.** On the AssetOpsBench rows the two tools are listed by `task` and by no other registered server: `iot`, `fmsr` and `wo` have no tool of these names, the CausalDiagnosis MCP lists none, and `utilities` is not registered. On the rig's server set they are listed by `hydraulic_rig` alone. So a row with the MCP shows the same single copy as a row without it, the one of the task server. A property test of section 10 makes this a test.

**The contract of the wait.** On the base of the build the wait row of `tool_contract.json` holds the integer parameter `timeout`, its minimum of 1, and the value 1 that the plan reader of the CausalDiagnosis agent writes for an omitted timeout (edge case 6). This change keeps those keys and rewords the duration rule (section 4.8). The wait row gets no entry in a list of parameters that may be empty, since the timeout is required and has no default.

### 4.11 The limits of a run in one object

`sub_agent_registry.py` gains one frozen dataclass, `RunLimits`, built once from the servers of a run by one function, `limits_of(servers)`. It holds the one fact that every limit follows today, whether the servers list the CausalDiagnosis MCP, and gives each limit its own name:

| Member | Value | Replaces |
| --- | --- | --- |
| `form` | `MCP_FORM` or `PAPER_FORM` | the choice in the two `run_settings` |
| `reply_room` | whether the route asks for the room on the kinds of `ROOM_KINDS` | the `reply_room` that `supervisor_runner.py` and the runner derive from `with_mcp` |
| `recorded(temperature)` | the three blocks of `run.json` that the two `run_settings` and `request_settings` write alike: `form`, the decoding with `REPLY_ROOM` as `max_tokens` on a run with the MCP, and `no_call_steps` on such a run | the three copies in `supervisor_runner.py`, the runner and `sub_agent_runtime.py` |

Each runner builds the object once and passes it down: to `Runtime`, to `build_supervisor`, to `step_agent_options` and to the route. `Runtime` keeps `self.servers`, the tuple of the server names, set once in `__init__` from its definitions, and the cache of the `McpRow` uses a module sentinel in place of the one-item tuple, with `mcp_row()` kept as a method. The refusal of a served context below `SERVED_CONTEXT_MIN` reads the object too.

Why: one place states what a run with the MCP changes, and a later rule that separates one limit from the MCP changes one member. One such rule is settled: the step limit of an agent follows its spec and not the run, and so does whether its ReAct steps without a counted call are charged, since only an agent without a step limit of its own is charged. The object holds no member for either, and `Runtime.step_charge(spec)` reads the spec of the agent.

Rules for the builder, so that this step has an empty list of approved differences:
- The blocks of `run.json` keep their bytes and the order of their keys. Each `run_settings` composes its own block order from the parts of `recorded`, as today.
- `with_mcp`, which modules outside the two reference designs read, stays as a one-line reader of the object, and `step_charge(spec)`, which a test calls, stays as it is and reads the spec of the agent, so that no test of pinned behavior is edited in a refactor step. The builder lists their readers with `git grep` first. `with_mcp` also stays for `mcp_row`.
- No text that an agent reads and no recorded field changes.

### 4.12 One hook for every ReActXen agent of a run

The delivery of section 4.5 needs a hook per agent on every run, so that the runtime can reach the scratchpad of the agent that takes the next step. The two copies of the wiring (section 2.6) want one method, and the charge wants an object on every run, so that the call sites lose their tests of whether a charge exists. They are one piece of code and are built once.

- **One callable per agent, on every run.** In its final form every ReActXen agent of a run (the supervisor, each sub-agent, each step agent) gets one callable of the runtime as its `stop_when`, with and without the MCP. At each call it does three things in this order.
  - Charge. For a sub-agent or a step agent, the step rule of `ReactStepCharge` when the agent has no step limit of its own, and nothing otherwise. For the supervisor, the rule of `supervisor_turn` as it is today: the step before this call ends an iteration and is charged when its subtree took no step of the step cap. A charge may send a no_call step, whose answer the driver puts into the inbox (sections 4.2 and 4.3).
  - Deliver. Only at a call that stands before a step, and only while the episode is not over: take the inbox and append each answer, on one line by `one_line`, after one space, to the end of the scratchpad of this agent (section 4.5). At the call after a round nothing is delivered, and the answers stay in the inbox for the next agent that takes a step.
  - Answer. `Runtime.episode_ended()`.
- **The callable reaches the agents with a step limit of their own with the delivery.** A test pins the wiring of such an agent (section 2.7), and a refactor step edits no test. So in the refactor steps (steps 3 and 4 of section 7) an agent with a step limit of its own still gets `Runtime.episode_ended` itself, and one method decides it. The delivery (step 6) gives the callable to every agent, and its checks change replaces the identity assertion by the property that it stood for: for an agent with a step limit of its own and with an empty inbox the callable answers what `episode_ended` answers, sends no no_call step and leaves the scratchpad as it is.
- **The two calls are told apart by `per_round_info`.** The call after a round is the one at which the list has grown since the callable's previous call, so the callable keeps the length it saw. Only the delivery reads this, so it enters with step 6.
- **The count holds for every round.** The step rule restarts its count at 1 when the engine's `step_n` is below the count it holds. The engine lowers `step_n` in one place only, the reset at the start of a round, so this is exactly the first call before a step of a new round whose earlier round completed a step. The rule reads `step_n` alone, as `ReactStepCharge` does today, so the stand-in of the existing test plays it without an edit. The restart cannot fall on the call after a round, where `step_n` still holds the value of the round that ended, so the caller's `close()`, which follows that call, charges nothing twice. With one round nothing changes.
- **One method runs an agent.** `Runtime` gains `run_react_agent(build)`. It makes the `stop_when` of the agent, calls `build(stop_when)` to get the agent, binds the agent to it, runs the agent, and calls `close()` (behind the run in step 3, in a `finally` from step 4 on). It returns the agent and the result of its run. `run_sub_agent` and `_agents` of the Plan-and-Execute runner call it and keep everything else they do: the route's agent block, the request mark and the records they append.
- **`step_charge(spec)` keeps its contract.** It returns a `ReactStepCharge` for an agent without a step limit of its own and `None` for every agent with one, which a test asserts. After step 3 its one caller outside the tests is `run_react_agent`, which holds the one test of whether a charge exists that is left, and from step 6 on the callable holds it.
- **The format error rule observes the same callable.** The format error rule, built on top of this change, observes each step of the agents of the two reference designs on every run. It does so as the first act of this callable and adds no second hook.

**`close()` in a `finally`, and exactly what it changes.** `close()` charges and never delivers. By the facts of the engine in section 2.7:

| How `agent.run()` ends | Pending at `close()` | Charged by `close()` | The inbox |
| --- | --- | --- | --- |
| It returns (Finish, the agent's own step limit, a halt on the context, the early stop for a repeated action) | nothing, since the call after the round charged the last step | nothing, as today | the answer of the last charge waits for the next agent that takes a step |
| `RunStopped` (the episode ended at a tool call, the deadline, a cut from outside, the end "context"), a `BaseException` of `text_completion_route.py` | the steps since the last call, if any | nothing: `close()` charges only while the episode is not over, and after `RunStopped` the route is stopped | dropped when the episode's binding of the idle hook exits |
| An exception raised inside a step | nothing: the call before that step charged every completed step, and the step that raised did not advance `step_n` | nothing. The step that raised is not charged, as today | unchanged |
| An exception raised between the end of a step and the next call of `stop_when` | that one step, when it made no counted call | one no_call step, where today there is none | its answer goes to the inbox. In Agents-as-Tools `SubAgentTool._run` answers the failure and the supervisor's next step reads it. In Plan-and-Execute the run ends with the end "error" and nothing reads it |
| The driver's no_call entry itself raises inside `close()` | not applicable | the exception of the entry leaves `close()`, with the first exception as its context | unchanged |

The fourth row is the one change of a result in the refactors: an agent without a step limit of its own whose engine raises between two steps is charged the step it completed. In Agents-as-Tools the total of charged steps then usually stays the same, because the supervisor's own rule charges its step only when its subtree took none. `NO_CALL_RULE` of `sub_agent_registry.py` ("one for each ReAct step without a counted call of an agent without a step limit of its own") then holds for every completed step, and the docstring of `ReactStepCharge` says that a step that raised is no completed step. A step that raised is not charged, since its model request made no decision. Undo: the call moves back behind `agent.run()`.

### 4.13 The orphan constant

`CLOCK_WITHOUT_WAIT` is deleted from `tool_surfaces.py`, since nothing reads it (section 2.6). The comment beside `TIME_TOOL, WAIT_TOOL` in the same file, which says that the two tools are served on the level with the CausalDiagnosis MCP, is reworded in the texts step: the time tools of the task server, served wherever the clock layer lists them.

## 5. Design choices and their reasons

| Choice | Why |
| --- | --- |
| An empty or missing timeout is refused, as a fixed rule and not a switch, until the format error rule makes it a format error (section 4.7) | the advertised schema already marks the parameter required, the briefing already says a call with a missing argument is refused, and the read follows that rule for `cycles`; the wait was the one exception |
| No cap on the timeout | the horizon cuts a long wait as today |
| The refusal text is exactly "timeout must be a positive integer" | the form of the read's refusal |
| A notice is listed once, in the answer of the step that logged it, and reaches the design before its next model request | ARE's agent loop pulls its message queue before every step, shows the pulled messages as environment notifications, and the queue hands a message over once; ARE's pull does not depend on whether the previous step called a tool, which is the case this design adds |
| The hook gains an inbox, and its three functions keep returning the end flag | an additive change; every caller and test stand-in reads the result as a flag |
| The same delivery point for every design | the comparison of designs needs equal information at equal times |
| In the reference designs the text goes to the end of the scratchpad, on one line | the engine appends its own feedback there between steps, the port already puts every answer on one line, and `stop_when` is the fork's one additive switch in the vendored file |
| The delivery and the environment line land in one change, delivery first | with the environment line alone the agent never sees a close that falls inside a no_call step |
| The frozen listings of the general agent's tests are not regenerated | their retake is a task of its own |
| The label values are expected not to move | the labels are played by the greedy reference policy, every reference policy passes a timeout, and a policy is stepped directly, so it takes no no_call step; the differential check of section 10 confirms it |
| The time tools are listed by a level that each task tool declares in the contract | the rule reads the data that states the side of each tool, one word per tool, and the second list of names beside the contract goes |
| The two time tools keep their names, schemas, replies, clock, price and log | the change is who serves them; a second change of the tools in the same build would mix two causes on the rows that gain them |
| The repair manual and the change summary stay with the MCP | they belong to the diagnostic side, and the paper states that this side holds them |
| The planner of Plan-and-Execute reads TaskAgent's description for the tools it holds | the rule of the supervisor of Agents-as-Tools, so that no planner is told of a tool that its row does not hold |
| One callable per agent on every run, and one method that runs an agent | the delivery, the shared wiring and the charge change the same lines |
| The count of a step restarts when the engine's `step_n` falls below it, and reads nothing else | `step_n` falls only at the reset of a new round, the call after a round still sees the old value, and the stand-in of an existing test has no `per_round_info` |
| `close()` in a `finally` | a run whose engine raises between two steps is charged the step it completed, so the rule on no_call steps holds for every completed step; a step whose model request failed made no decision and is not charged |
| The charge of a ReAct step without a counted call follows the agent's step limit and not the run | an agent with a step limit of its own takes the same no_call steps on every row, and the step cap of the episode must end the run of the one agent that has none |
| Ten steps: refactors first, the listing before the delivery, the texts last | each step has its own approved differences, the delivery on a row without the MCP needs the wait, and no document is edited twice |
| The episode differential plays scripted replies on development starts | it needs no model and plays no start of the test split |

## 6. Edge cases

1. A notice in the thinking of the wait's own call. In the two thinking modes the thinking cycles of a call run before its action, so a notice of those cycles is pending when the wait starts and ends it at once with waited 0. It is the same step, so it stays. `CausalDiagnosis/environment/Causal_Diagnosis_Environment/tests/test_time_tools.py` pins it and stays. In the instant mode the thinking is 0 and the case cannot arise.
2. No_call steps in a row. Each answer lists its own notices only. The inbox keeps their order, and every design takes it after each step.
3. A no_call step that ends the episode (step cap, a horizon reached by its thinking, a strict failure). The flag stops the run as today. The answer with the stop message is delivered too, and no request follows it. In the CausalDiagnosis agent the shared method of 4.4 reads it, so the board holds the end and its reason together. In the reference designs it stays in the inbox.
4. A no_call step after the end. The meter answers it as the refusal "the episode is over". The delivered answer is that refusal, and a design reads no status from it.
5. A row without a clock. No notice can arise. The answer still holds the steps left, so the board of the CausalDiagnosis agent shows the right count after a turn without a call. On an AssetOpsBench row without a receipt the surface counts the step in its own call count, which the no_call step does not reach today; the build states whether a prompt of such a row changes.
6. The CausalDiagnosis agent's reader fills an omitted timeout before the call, where its tool contract declares a fixed value for an omitted argument. The environment never sees an empty timeout from that agent, and this does not conflict with the refusal.
7. The reference designs write the argument themselves. Their example passes a timeout, and the argument model that the port builds from the listed schema marks `timeout` a required integer, so an omitted timeout is refused by the port before the call. The environment's refusal is the check at the boundary for every caller that sends an action directly: a policy, the Gymnasium and OpenEnv wrappers, a client that ignores the schema. With the time tools on every row with a clock this holds on all six rows. Once the format error rule is built on top of this change, a wait without its timeout is a format error that ends the episode, on all six rows (section 4.7).
8. Tests and helpers that wait without a timeout (the `wait` helper of `CausalDiagnosis/environment/Causal_Diagnosis_Environment/tests/conftest.py`, waits in `test_time_tools.py` and `CausalDiagnosis/environment/Causal_Diagnosis_Environment/tests/test_gymnasium_wrapper.py`). They pass the cycles left before the horizon, read from the configuration, not a literal.
9. The reference policies and the policy that plays through the tools. Every policy passes a timeout, so nothing changes for them.
10. Recordings made under the carry. A development episode with a no_call step whose notice was carried replays to other answers under the new code. The episode list of the run identity moves, so such a run is not mixed with new ones.
11. A delivered line at the head of a scratchpad (Plan-and-Execute). It is not an observation line, so the engine cannot shorten it. It is one receipt line of the events of one step.
12. The engine's loop check and its exported trajectory. The loop check reads thoughts and actions, and the delivered text is in neither. The export reads an observation up to the next marker, so the text stays inside the observation it joined.
13. Threads. `aiteration_end` runs the entry in a thread, and the entry delivers before it returns, so the controller takes the inbox after the await. A reference design charges and takes in the same thread.
14. The Gymnasium and OpenEnv wrappers step actions directly and take no no_call step. Only the bounded wait reaches them: an action without a timeout is refused and costs a step.
15. The call of `stop_when` after a round, by every exit of the loop (Finish, the step cap, a halt on the context length, the early stop for a repeated action, the end of the episode), and a further round. Covered by the rule of 4.5: charge, deliver nothing, and the next agent that takes a step reads the answer. The test of the reference designs plays the Finish exit and the early stop, each with a last step that made no counted call, and asserts that the scratchpad of the agent that stopped holds no delivered line and that the next agent's request holds it once.
16. A wait that follows a delivered close. The agent has read the close before it plans, so it has no reason to wait for it. If it waits anyway, the wait runs to its next notification or its timeout, its normal cycles.
17. A clock with `time_tools` off. No row lists a time tool, with or without the MCP, and the CausalDiagnosis agent takes its path without a wait. No grid line plays it, and the tests of that path reach it through the switch.
18. A row without a clock (`base`, `healthy_control`, `priced`). The listings and the briefings are byte-equal at both levels: no time tool, and no notice can arise. The Plan-and-Execute planner's description of TaskAgent loses its clock clause (section 4.10).
19. A row without the MCP calls `lookup_fix` or `summarize_changes_since`. Not listed there, and handled as today, which differs by design (section 2.7): a direct client is refused and takes one step, the engine of a reference design answers "Invalid Action detected" itself and takes no step of the episode, and the plan check of the CausalDiagnosis agent refuses the step. The format error rule later judges the call of an unlisted tool by its own rule.
20. A timeout of 0 or below. Refused with the one text, one step. It stays a refusal under the format error rule, as a value out of range.
21. A wait whose own thinking cycles hold a notice. The wait ends at once with `waited` 0, because the notice belongs to the same step (edge case 1). With the time tools on the rows without the MCP this is the common form for an agent with a step limit of its own on every row of Plan-and-Execute or Agents-as-Tools, in a thinking mode, where the thinking of the ReAct steps since the last counted call is charged to the wait itself.
22. The token clock presets. The three rows without the MCP list the two tools there too, and `get_current_time` returns `seconds_per_token`.
23. An agent's own step limit on every row. A wait or a read of the time is one ReAct step of TaskAgent and counts against the step limit of the agent that makes it, on a row with the MCP as on a row without it. No limit changes.
24. A notice in a planning round of Plan-and-Execute without the MCP. Delivered to the head of the scratchpad of the first step agent (section 4.5). On a row without the MCP that agent may now be TaskAgent with a wait as its first step, and it reads the notice before it decides.
25. More than one reflection round. Not played today (`REFLECTIONS` is 1). The restart of the count keeps it right (section 4.12), and the delivery rule already covers a further round (edge case 15). A property test plays two and three rounds on a stand-in.
26. `Runtime` built with no definitions, as a stand-in of a test does. `self.servers` is the empty tuple, the limits are the paper's form, and the hook charges an agent without a step limit of its own and no other.
27. A sub-agent fails with an ordinary exception and the supervisor goes on. The failure is answered to the supervisor as today. What was delivered to the inbox before the failure is read by the supervisor at its next step, in order.
28. A task entry with a missing or unknown level, or an entry of `iot`, `fmsr` or `wo` that states one. The contract does not load, and the error names the tool.
29. A tool that says `every_row` on a configuration whose layers do not list its row. Not listed, since the layer rule is the first step of `tools_for` on both levels.
30. The frozen listings of the general agent (`CausalDiagnosis/agents/Causal_Diagnosis_Agent_next/tests/data/`). Not regenerated. If a test that reads them turns red in the listing step, the builder stops and reports.
31. Development runs recorded under the old levels or under the carry. The lists `episode`, `harness` and the three agent lists of the run identity move (section 11), so such a run is never pooled with a run after this change.
32. The MCP follower and the scripted agent. They read the listing of the row like the designs. The scripted wiring plan already holds a wait with a timeout (`CausalDiagnosis/frameworks/AssetOpsBench/tool_servers/digest_families.py`), which a row without the MCP now answers.
33. The description of `get_current_time` on a generation_time configuration that lists a server outside the environment (the clock design). A row without the MCP lists none and reads the default text. The test of the two descriptions gains the case of a row without the MCP.

## 7. Change list by file

### 7.1 The order of the build

One builder, ten steps, on a clone of the main branch after the next release (the base). Each step is one code change with its checks change cut before it, and each has its own list of approved differences (section 10.4), written before any comparison. Steps 1 to 3 are refactors and their list is empty: no existing test is edited, no text that an agent reads changes, and no recorded field changes. The new tests of steps 2 to 4 stand in new files, so that a command can tell an added test from an edited one (criterion 3).

| Step | What | Files and places | Approved differences |
| --- | --- | --- | --- |
| 0 | the old side | none. The builder checks the base (criterion 1), runs the folders of criterion 22 once, and writes the dumps of the old side for the differential tests of section 10.4 into its scratch folder | none |
| 1 | the orphan constant (4.13) | `tool_surfaces.py`: delete `CLOCK_WITHOUT_WAIT` | none |
| 2 | the limits of a run (4.11) | `sub_agent_registry.py` (`RunLimits`, `limits_of`); `sub_agent_runtime.py` (`self.servers`, the sentinel, `request_settings`); `supervisor_runner.py` and the Plan-and-Execute runner (`run_settings`, the route, the object built once); `agent_builders.py` (`build_supervisor`); `agent_runs.py` (the refusal of a served context) | none. The settings differential is empty |
| 3 | one method runs an agent, and the count of every round (4.12) | `sub_agent_runtime.py` (`run_react_agent` with the one decision of the hook, the restart of the count in `ReactStepCharge`, `run_sub_agent`); the Plan-and-Execute runner (`_agents`) | none. The `stop_when` of an agent with a step limit of its own stays `Runtime.episode_ended` itself, and that of an agent without one is the charge, as today. With one round the restart never fires |
| 4 | `close()` in a `finally` (4.12) | `sub_agent_runtime.py` (the `finally` of `run_react_agent`, the docstring of `ReactStepCharge`) | difference 5 |
| 5 | the time tools on every row with a clock (4.10) | `aob_tool_contract.json` (the key `level` on the task entries); `aob_tool_contract.py` (`tools_for`, the constants of the two levels, `ENTRY_KEYS`, `row_problems`, the tuple and its comment deleted); the Plan-and-Execute runner (`plan_agent` reads the description for the held tools); the checks change: `test_tool_levels.py`, `test_agent_levels.py`, `test_causal_diagnosis_agent.py`, `test_briefing_levels.py`, and the assertion of `test_plan_execute_paper.py` on the planner's text | difference 1. No file under `CausalDiagnosis/environment`, `CausalDiagnosis/datasets` or `CausalDiagnosis/mcp_servers` |
| 6 | the delivery (4.2 to 4.6) | `idle_hook.py` (`deliver`, `take`, `bound`); `play_one_episode.py` (`no_call_entry`); `metering_layer.py` (`Meter.no_call_step`, `no_call`); `controller.py` (the shared method of 4.4); `sub_agent_runtime.py` (the callable on every run with its delivery, `supervisor_turn`); the checks change: the identity assertion of `test_plan_execute_paper.py`, in the form of 4.12 | the model request after a turn without a tool call holds the answer of its no_call step, and every agent of both reference designs gets the callable as its `stop_when` on every run. With the carry still in place a notice is then read twice, a state that never leaves the builder's branch |
| 7 | the environment line (4.1) | `env.py` (`step()`, the unconditional assignment); the checks change of section 8 | difference 2 |
| 8 | bounded waits (4.7) | `env.py` (`_wait_for_notification`); the test helpers of edge case 8; the new tests of section 8 | difference 3 |
| 9 | texts and versions (4.8) | every place of sections 4.8 and 4.13 | difference 4 |
| 10 | the whole | none. The folders, the digests check, the label differential, the episode differential and the public rules (criteria 22 to 27) | differences 5 and 6 |

Steps 6 and 7 ship as one change, the delivery first, since with the environment line alone the agent never sees a close that falls inside a no_call step. The listing lands before both, so that the plays that prove the delivery on a row without the MCP can wait. The step numbers are the order of work, and how many commits they become is set at integration.

The next release edits `sub_agent_runtime.py`, `sub_agent_registry.py`, `supervisor_runner.py`, the Plan-and-Execute runner, `text_completion_route.py`, `env.py`, `clock/time_tools.py`, `play_one_episode.py`, the two contracts, `tool_surfaces.py`, `controller.py` and `board.py`, and all of them are in the base before this build starts. Small changes that land with this one and name the same files in other functions land first, and this build rebases on them. The format error rule is built on top of this change: it edits `tool_contract.json`, `env.py` and the two reference designs, and its observer of the two designs stands on the callable of section 4.12.

### 7.2 Files

| File | Place | Change |
| --- | --- | --- |
| `CausalDiagnosis/environment/Causal_Diagnosis_Environment/env.py` | `step()` | the unconditional assignment (4.1) |
| the same | `_wait_for_notification` | the refusal and the docstring (4.7) |
| the same | the docstrings of the module, of `envelope` and of `notifications()` | "since the previous step" |
| `CausalDiagnosis/environment/Causal_Diagnosis_Environment/clock/time_tools.py` | header, the wait description, the description of `get_current_time` | texts (4.8) |
| `CausalDiagnosis/environment/Causal_Diagnosis_Environment/clock/notifications.py` | docstring | text (4.8) |
| `CausalDiagnosis/environment/Causal_Diagnosis_Environment/briefing.py` | `BRIEFING_VERSION`, the sentence on notifications, `idle_turn_sentence`, `repair_step`, the wait entry | texts and version (4.8) |
| `CausalDiagnosis/environment/Causal_Diagnosis_Environment/tool_contract.json` | the notifications entry, the duration rule of the wait row | texts (4.8); the other keys of the row stay |
| `CausalDiagnosis/agents/utils/idle_hook.py` | new `deliver` and `take`, `bound` | the inbox (4.2) |
| `CausalDiagnosis/experiments/episode_runners/run_episodes/play_one_episode.py` | `no_call_entry` | deliver the answer (4.3) |
| `CausalDiagnosis/frameworks/AssetOpsBench/tool_servers/metering_layer.py` | `Meter.no_call`, new `no_call_step` | return the text beside the flag (4.3) |
| `CausalDiagnosis/frameworks/AssetOpsBench/tool_servers/aob_briefing.py` | `BRIEFING_VERSION`, the notification sentences, the wait entry, the docstring of `_serves` | texts and version (4.8) |
| `CausalDiagnosis/frameworks/AssetOpsBench/tool_servers/aob_tool_contract.json` | the task entries, the text of the server `task`, the notifications entry | the key `level` (4.10); texts (4.8) |
| `CausalDiagnosis/frameworks/AssetOpsBench/tool_servers/aob_tool_contract.py` | `tools_for`, `FRAMEWORK_LEVEL_ACTIONS`, `ENTRY_KEYS`, `row_problems` | the declared level and its load check (4.10) |
| `CausalDiagnosis/agents/Causal_Diagnosis_Agent/controller.py` | the end of `_execute`, the end of `_act` | take the inbox into the board through one shared method (4.4) |
| `CausalDiagnosis/agents/Causal_Diagnosis_Agent/situation_board/board.py` | docstring of `add_notifications` | "since the previous step" |
| `CausalDiagnosis/agents/Causal_Diagnosis_Agent/tool_surfaces.py` | `CLOCK_WITHOUT_WAIT`, the comment beside `TIME_TOOL, WAIT_TOOL` | the constant deleted (4.13); the comment reworded (4.8) |
| `CausalDiagnosis/frameworks/AssetOpsBench/agents/Agent_As_Tool_Paper/sub_agent_registry.py` | new `RunLimits` and `limits_of`; `with_mcp` as a reader of the limits; the docstring of `_task_description` | the limits (4.11); text (4.8) |
| `CausalDiagnosis/frameworks/AssetOpsBench/agents/Agent_As_Tool_Paper/sub_agent_runtime.py` | `Runtime.__init__`, `request_settings`, `episode_ended`, `supervisor_turn`, `step_charge`, `ReactStepCharge`, new `run_react_agent`, `run_sub_agent` | the limits (4.11); one callable per agent that charges, delivers and answers, and `close()` in a `finally` (4.12) |
| `CausalDiagnosis/frameworks/AssetOpsBench/agents/Agent_As_Tool_Paper/supervisor_runner.py` | `run_settings`, the route | the limits built once (4.11) |
| `CausalDiagnosis/frameworks/AssetOpsBench/agents/Agent_As_Tool_Paper/agent_builders.py` | `build_supervisor` | the limits (4.11) |
| `CausalDiagnosis/frameworks/AssetOpsBench/agents/agent_runs.py` | the refusal of a served context below `SERVED_CONTEXT_MIN` | reads the limits (4.11) |
| `CausalDiagnosis/frameworks/AssetOpsBench/agents/Plan_Execute_Paper/runner.py` | `run_settings`, `step_agent_options`, `_agents` and its `stop_when`, `plan_agent` | the limits (4.11); `run_react_agent` (4.12); the description for the held tools (4.10) |
| `CausalDiagnosis/configs/layer_presets/real_time.json` | the description | "since the previous step" |
| `CausalDiagnosis/experiments/table_definitions/registered_analysis.json` | `tool_levels` | the sentence of 4.8 |
| `CausalDiagnosis/docs/environment.md`, `CausalDiagnosis/docs/environment-actions-mcp.md`, `CausalDiagnosis/docs/README.md`, `CausalDiagnosis/docs/experiments.md`, `CausalDiagnosis/docs/challenges.md`, `CausalDiagnosis/environment/README.md` | the rows and sentences of 4.8 | texts |
| `CausalDiagnosis/docs/general-agent-plan.md` | section The loop, and its sentences on the level of the time tools | one sentence (4.6); texts (4.8) |
| `CausalDiagnosis/experiments/run_verification/invariant_digests.json` | the stored digests of the texts family | regenerated by its own command at integration, never by hand |

Not changed: `CausalDiagnosis/mcp_servers/Environment_Actions_MCP/main.py` and `episode_state.py`, `layers/`, the reference policies and `policy_through_tools.py`, the agent's `prompts.py` and the surface of the AssetOpsBench rows, IBM's prompt templates and examples, the vendored engine, the in-context examples, every file of `CausalDiagnosis/mcp_servers/Causal_Diagnosis_MCP/`, the grid files, the two frozen listings, and the stored tables (`labels.json`, `fixed_starts.json`, `models.json`, `grades.json`), which are written once at integration.

## 8. The tests

What is replaced, what stays, and what is new.

Edits of existing tests are a change of their own, apart from the code change, so that the old and the new assertion can be read side by side.

`CausalDiagnosis/environment/Causal_Diagnosis_Environment/tests/test_idle_no_call.py`:
- The module docstring: the answer of a no_call step lists the notices of its own cycles, and no later answer lists them again.
- The two hook tests, the two tests of the no_call step itself and the helpers stay.
- `test_the_notices_of_a_no_call_step_reach_the_next_call` is replaced by a test that the notices stay in the answer of their own step: the answer of the no_call step lists the close with its cycle, the next call, a read or a wait, lists no event that the no_call answer listed, and the wait runs (its `waited` is at least one cycle and equals the move of the clock).
- `test_every_no_call_step_in_a_row_lists_the_pending_notices_and_the_next_call_carries_them_once` is replaced: the second no_call step lists nothing that the first listed, the next read lists none of it either, and the log holds the event once.
- `test_a_counted_call_still_hands_its_notices_over_once` stays as the control.
- New: the inbox of the hook (`deliver` then `take` returns the answers in order and empties it, `take` outside an episode is empty, and `bound` drops what is left).

The test of the no_call step in the instant mode, which the next release adds, changes the same way: the no_call step that logs the close lists it, the next call lists no close, and a wait moves the clock by exactly one cycle.

Other tests that pin the carry:
- `CausalDiagnosis/agents/Causal_Diagnosis_Agent/tests/test_no_call_notices.py`: the close inside the idle turn's no_call step is on the board of the very next turn (the order closed, the timeline entry, `closed_t` equal to the cycle of the close), the next counted call carries no close, and the agent finishes. Both surfaces, with and without the MCP.
- `test_a_close_inside_the_thinking_of_the_finish_of_an_ibm_agent_reaches_its_next_call` in `CausalDiagnosis/frameworks/AssetOpsBench/agents/tests/test_plan_execute_driver.py`: on both rows the Finish of an agent with a step limit of its own takes no no_call step, so the thinking of that Finish is charged to the next counted call, which carries the close in its own receipt, and no later call carries it again. It plays no wait, and it covers the ReAct steps of a sub-agent or a step agent alone. For the planning rounds, the supervisor step and the wait, the rows without the MCP are rows under test (section 3), and the plays of section 10.5 cover them.
- `CausalDiagnosis/frameworks/AssetOpsBench/tool_servers/tests/test_briefing.py` pins the words "notifications since the previous call of" and follows 4.8.
- `CausalDiagnosis/environment/Causal_Diagnosis_Environment/tests/test_env.py` pins the old refusal text and follows 4.7.

Tests that pin the wiring or the old level, each edited in the checks change of its step:
- Step 5: the level tests of `test_tool_levels.py`, `test_agent_levels.py`, `test_causal_diagnosis_agent.py` and `test_briefing_levels.py`, which write the two levels out by hand, and the assertion of `test_the_planner_knows_an_agent_by_the_archive_only_when_it_carries_the_papers_description` on TaskAgent's fixed text.
- Step 6: the assertion of `test_a_step_agent_runs_with_the_settings_of_the_archived_wrapper` that the `stop_when` of a step agent with a step limit of its own is `Runtime.episode_ended` itself, replaced by the property of section 4.12.

The first step of the delivery runs the folders of criterion 22 with the environment line of 4.1 applied alone and sorts every failure into one of two kinds: a test that pins the carry, which joins this list with its new form, or anything else, which stops the work.

New tests:
- Bounded waits, in `test_time_tools.py`: a wait with a missing, `None`, empty, zero, negative, fractional, text and boolean timeout is refused with exactly "timeout must be a positive integer", takes one step, and moves the clock by one cycle in the instant mode and by none otherwise. A wait with a timeout beyond the cycles left ends at the horizon.
- The texts: over both tool contracts, the listed description of the wait and both briefings at every level of every preset, no text describes an empty timeout, and no text says "since the previous call" of the notifications.
- `Meter.no_call_step` returns the flag and the text that `_close` recorded for the transcript.
- The levels: each level serves its tools on every preset of every grid file, the contract refuses a missing or unknown level and a level on another server, and a driver test in `CausalDiagnosis/experiments/episode_runners/tests/test_run_episodes.py` plays a row without the MCP on the full environment that lists both time tools and answers a wait with a timeout.
- The hook: a test of the runtime whose case of an engine error between two steps is charged one no_call step, and whose other exits of the table of section 4.12 charge nothing.
- The property tests and the driver plays of section 10.

## 9. Done criteria

Every command runs in the builder's clone of the base, never in a shared working tree. Paths are relative to the root of the fork. BASE is the commit of the main branch after the next release, STEPn the commit of step n of section 7.1, and HEAD the last one. A new test is named by the builder and selected here by a `-k` word that its name must hold.

1. The base holds the next release. Command: `git grep -q ROOM_KINDS -- CausalDiagnosis/frameworks/AssetOpsBench/agents/Agent_As_Tool_Paper/text_completion_route.py && git grep -q ENTRY_KEYS -- CausalDiagnosis/frameworks/AssetOpsBench/tool_servers/aob_tool_contract.py && git ls-files CausalDiagnosis/environment | grep -q test_idle_no_call_instant.py && echo BASE_OK`. Expected: `BASE_OK`.
2. The orphan is gone. Command: `git grep -n CLOCK_WITHOUT_WAIT -- CausalDiagnosis ':!CausalDiagnosis/docs/designs'`. Expected: no output.
3. The refactor steps modify and delete no existing test. Command: `git diff --name-only --diff-filter=MDR BASE STEP4 | grep /tests/`. Expected: no output. The new tests of steps 2 to 4 stand in new files, which the filter leaves out.
4. The recorded settings keep their bytes. Command: the builder's dump of `run_settings` of both reference designs and of `request_settings`, for every registered surface, every server tuple and both kinds of temperature, at BASE and at STEP2, STEP3 and HEAD, compared as text with `diff`. Expected: no output.
5. One wiring of the hook, both reference designs green. Command: `git grep -n "\.step_charge()" -- CausalDiagnosis ':!*/tests/*' ':!CausalDiagnosis/docs/designs'` and `python -m pytest CausalDiagnosis/frameworks/AssetOpsBench/agents -q` at STEP3. Expected: one line, the call in `run_react_agent`, and green with the two tests of section 2.7 unedited. The deadline test of `test_plan_execute_paper.py` depends on the load of the machine on old and new code alike and is judged on an idle machine.
6. The count holds for every round, and `close()` charges nothing after a normal return. Command: `python -m pytest CausalDiagnosis/frameworks/AssetOpsBench/agents/Agent_As_Tool_Paper/tests -k every_round -q`. Expected: passes at STEP3, and fails with the restart of the count removed.
7. `close()` in a `finally` charges the step before an engine error between two steps, and nothing in the other exits. Command: the same folder with `-k run_raises`. Expected: passes at STEP4, and its case of an engine error between two steps fails at STEP3.
8. Each level serves its tools on every preset of every grid file, and the contract refuses a bad level. Command: `python -m pytest CausalDiagnosis/frameworks/AssetOpsBench/tool_servers/tests/test_tool_levels.py CausalDiagnosis/frameworks/AssetOpsBench/tool_servers/tests/test_aob_tool_contract.py -q`. Expected: passes at STEP5. On BASE with the checks change of step 5 the level tests fail on every preset whose `time_tools` is on and name those presets.
9. The listing and the texts change exactly as difference 1 says. Command: the text differential of section 10.4 at STEP5. Expected: differences only in the configurations without the diagnostics server whose `time_tools` is on, every changed run line of `grid_agents.txt` by exactly the two names, and the planner's description of TaskAgent wherever TaskAgent lacks a task tool.
10. No reader of the tuple and no text of the old level is left. Command: `git grep -n FRAMEWORK_LEVEL_ACTIONS -- CausalDiagnosis ':!CausalDiagnosis/docs/designs'` and `git grep -nE "time tools|serves no wait" -- CausalDiagnosis ':!*/tests/data/*' ':!CausalDiagnosis/docs/designs'` at HEAD. Expected: the first prints nothing. On the main branch as of this page the README of the maintenance loop folder of the debug tools also names the tuple; the next release removes that folder, and if the base still holds it the delivery names the line. Every line of the second stands in the delivery with one of two marks, still true or reworded.
11. The listing step can move no label, fit or grade. Command: `git diff --name-only STEP4 STEP5 -- CausalDiagnosis/environment CausalDiagnosis/datasets CausalDiagnosis/mcp_servers`. Expected: no output.
12. The texts follow the listing for every design. Command: `python -m pytest CausalDiagnosis/frameworks/AssetOpsBench/tool_servers/tests/test_briefing_levels.py CausalDiagnosis/agents/Causal_Diagnosis_Agent/tests/test_agent_levels.py CausalDiagnosis/frameworks/AssetOpsBench/agents/Plan_Execute_Paper/tests/test_plan_execute_paper.py -q`. Expected: passes, the planner's test in its new form included.
13. No tool is listed twice on a row. Command: `python -m pytest CausalDiagnosis/frameworks/AssetOpsBench/tool_servers/tests/test_tool_levels.py -k one_server -q`. Expected: passes.
14. Through the driver, a row without the MCP on the full environment lists both time tools and answers a wait with a timeout. Command: `python -m pytest CausalDiagnosis/experiments/episode_runners/tests/test_run_episodes.py -k time_tools_without_the_mcp -q`. Expected: passes at STEP5. On BASE the wait is refused as unlisted.
15. The registered sentence. Command: `python -c "import json; print(json.load(open('CausalDiagnosis/experiments/table_definitions/registered_analysis.json'))['tool_levels'])"`. Expected: the sentence of section 4.8.
16. Red baseline of the carry. Command: at STEP5 with the environment line of 4.1 alone, `python -m pytest CausalDiagnosis/environment/Causal_Diagnosis_Environment/tests/test_idle_no_call.py CausalDiagnosis/agents/Causal_Diagnosis_Agent/tests/test_no_call_notices.py CausalDiagnosis/frameworks/AssetOpsBench/agents/tests/test_plan_execute_driver.py` and the instant-mode test. Expected: every item that pins the carry fails, and every other failure of the folders of criterion 22 on that tree is listed with its kind. A failure that does not pin the carry stops the work.
17. Notices, environment. Command: the environment tests of criterion 16 and the property tests of section 10.3 for each notice once and one cycle per step, at STEP7. Expected: pass.
18. Notices, delivery, on six rows. Command: `python -m pytest CausalDiagnosis/agents/Causal_Diagnosis_Agent/tests/test_no_call_notices.py CausalDiagnosis/frameworks/AssetOpsBench/agents/tests/test_plan_execute_driver.py CausalDiagnosis/frameworks/AssetOpsBench/tool_servers/tests/test_no_call_entry.py` at STEP7. Expected: passes with the tests in their new form, the plays of section 10.5 for a row without the MCP included. The same tests fail on the tree that holds the environment line without the delivery.
19. Bounded waits. Command: `python -m pytest CausalDiagnosis/environment/Causal_Diagnosis_Environment/tests/test_time_tools.py CausalDiagnosis/environment/Causal_Diagnosis_Environment/tests/test_env.py` at STEP8. Expected: passes. The new refusal case fails on the `env.py` of STEP7, where a wait without a timeout runs to the horizon.
20. No text of the old rules is left. Command: `grep -rn --exclude-dir=designs "left before the horizon" CausalDiagnosis --include='*.py' --include='*.json' --include='*.md'`, and the same for "stay pending", "answers no agent" and "since the previous call". Expected: the first prints only the two frozen listings. "stay pending" and "answers no agent" print nothing. "since the previous call" prints only the frozen listings and the sentences on thinking time and generated tokens, each named in the delivery.
21. The reference policies are untouched. Command: `python -m pytest CausalDiagnosis/environment/Causal_Diagnosis_Environment/tests/test_policies.py CausalDiagnosis/environment/Causal_Diagnosis_Environment/tests/test_scripted_policies.py CausalDiagnosis/mcp_servers/Environment_Actions_MCP/tests`. Expected: passes with no edit of a policy.
22. The folders, once. Command: `python -m pytest CausalDiagnosis/environment/Causal_Diagnosis_Environment/tests CausalDiagnosis/frameworks/AssetOpsBench CausalDiagnosis/agents CausalDiagnosis/experiments/episode_runners/tests CausalDiagnosis/experiments/run_verification/tests` at HEAD. Expected: green, apart from the stored-digest test where the stored keys of the texts family are older than the code. Those keys are listed in the delivery, and the stored file is not edited.
23. The digests move in the texts family alone. Command: `python -m CausalDiagnosis.experiments.run_verification.invariant_digests --facts FACTS --label NAME --check CausalDiagnosis/experiments/run_verification/invariant_digests.json --expect-changed texts --detail DETAIL`, with `DETAIL` a folder outside the repository. Expected: changes in the texts family alone. The delivery lists every moved key: the wait entries, the notification sentences and the step of the briefing at level 3. None of them is caused by the listing step or by the planner's text (section 2.7). The configuration family does not move, since it hashes `to_json()` of each preset, which does not hold the description that step 9 rewords.
24. The labels keep their values. Command: `CausalDiagnosis/environment/reference_policies/diagnosability_label.py` writes the label table of each configuration of the recompute on BASE and on HEAD, each to its own scratch file outside the repository, and a read of the two files compares them. Expected: for every rules key the `labels` are equal and the `code` differs. The check prints equal, or the keys that differ, and no share or count.
25. Old against new on development starts. Command: the episode differential of section 10.4, played on the old and on the new tree, then its comparison. Expected: the comparison prints every difference with the number of the approved difference it falls under and ends with `UNAPPROVED 0`. Run old against old it prints no difference.
26. End to end and the replay. Command: the driver plays of section 10.5, and `python -m pytest CausalDiagnosis/experiments/run_verification/tests/test_replay_check.py`. Expected: the plays are green, and the replay check passes with one new case, a scripted run whose no_call step holds a close, certified by `certify` of the replay check as the other cases are.
27. Public rules. Command: `git diff --name-only BASE HEAD | grep -E "labels\.json|fixed_starts\.json|models\.json|grades\.json|invariant_digests\.json|INDEX\.json"`. Expected: no output. The verifier reads every added sentence of a document of the fork for a development measurement, a count from rig data, a name, a clock time or an internal id.

## 10. Verification design

### 10.1 Cheap checks, run first

The compile of every changed file, the lint of the fork, the tests of the files that a step changes, the searches of criteria 2, 5, 10 and 20, and criterion 1. The folders, the digests, the labels and the episode differential run once, at step 10.

### 10.2 Red controls

- The environment line alone: every test that pins the carry fails (criterion 16).
- The environment line and the hook, without the read into the board or the scratchpad: the new forms of `test_no_call_notices.py` and of the reference-design test fail, since the request after the turn without a call does not hold the close.
- The full change with the old `_wait_for_notification`: the new refusal case fails, and the wait runs to the horizon.
- Step 3 with the test of criterion 7: its case of an engine error between two steps fails, since no no_call step is charged.
- BASE with the checks change of step 5: the level tests fail on every preset whose `time_tools` is on, and the output names the presets.
- The episode differential run old against old prints no difference. Run once more with one planted change that no approved difference covers (the guard of the carry restored on the new side), it prints the planted difference under `UNAPPROVED`.
- Planted mutants, each a script in the delivery: the guard of the carry restored; the entry that does not deliver; the controller that does not take the inbox; the reference design that does not append; the empty branch of the wait restored; the level of `wait_for_notification` set to `with_mcp`; the callable given only to an agent without a step limit of its own; the restart of the count removed. Each fails at least one named test, the last three among them criteria 8 and 14, the case of criterion 18 on a row without the MCP, and criterion 6.

### 10.3 Property tests and their invariants

The first five run over seeded random action sequences (reads, waits with random positive timeouts, orders, no_call steps with random thinking cycles, `get_current_time`, refused actions), in the four clock modes, on a preset with the failure card and one without, and on a second asset, the tiny asset of `CausalDiagnosis/datasets/tests/test_tiny_asset.py`. The others run over the presets, the server sets and the stand-ins that each names. Each reads its presets from the grid files and its tool names from the contracts, so that no name or count of one dataset enters a test. Where a clock mode cannot be set on the tiny configuration, the property runs there on the modes it takes and the delivery says so.
- Each notice once, in the answer of its own step: the notifying events over all answers of an episode, in order, equal the notifying entries of the log, each once, and each stands in the first answer returned after it was logged. Fails on today's code.
- One cycle per step in the instant mode: every step but `get_current_time` moves the clock by exactly one cycle until the episode ends, waits, no_call steps and refusals included. Fails on today's code.
- Replay: an episode replayed from its stored actions gives the same answers, with no_call steps and waits in the sequence.
- The inbox: for any sequence of `deliver` and `take`, the takes joined in order equal the delivered answers, and a second `take` is empty.
- The bound: for any integer n at or above 1 the wait is accepted, waits at most n cycles and never passes the horizon. For any other value it is refused with the one text and takes one step.
- One copy: for each server set, each preset and both values of the switch, no tool name stands on two registered servers, and each tool of the real-time row stands on exactly one server where the layers list it and on none where they do not.
- The hook: on a stand-in agent that follows the engine's protocol (a call before every step, a call after each round once `per_round_info` has grown, `step_n` back at 1 in a new round), for random sequences of steps with and without a counted call, one to three rounds, and each exit of the table of section 4.12: every completed step without a counted call is charged exactly once for an agent without a step limit of its own and never for an agent with one. `close()` after a normal return charges nothing, and a second `close()` charges nothing. An answer is appended only at a call before a step, exactly once, to exactly one scratchpad, in the order of delivery. One test with the real engine and scripted replies, with two rounds, records the pairs of `step_n` and the length of `per_round_info` that each call of `stop_when` sees, and asserts that the stand-in produces the same pairs, so that the protocol is the engine's.
- The two levels: for every preset the task tools with the diagnostics server less those without it are exactly the listed entries whose level is `with_mcp`, and the tool table of the asset profile lists exactly what the row serves.
- The planner: for every preset and both levels, the planner's description of TaskAgent equals `description_for` of the tools TaskAgent holds, and it equals today's fixed text exactly where TaskAgent holds every task tool.
- The limits: for every registered surface, every server tuple that `registered_servers` gives under both values of the switch, and both kinds of temperature, `run_settings` of both reference designs and `request_settings` equal the dump of the old side as JSON text with the order of keys, and each member of the limits equals the function it replaces.

### 10.4 Differential tests, old against new on the same inputs

The approved differences, written before any comparison. A difference that none of them covers fails the criterion.

1. The level (step 5). On a configuration without the diagnostics server whose layers list the time tools, the task server lists `get_current_time` and `wait_for_notification` in addition. The briefing at each of its three levels, the tool table of the profile, TaskAgent's description for the held tools and its own examples, and the prompts of the CausalDiagnosis agent take the texts of a row that serves them. A call of either tool is answered and takes one step. What it was on the old side differs by design (section 2.7): a direct client was refused and took one step, the engine of a reference design answered "Invalid Action detected" itself with no step of the episode, and the plan check of the CausalDiagnosis agent refused the step. The CausalDiagnosis agent's own steps follow the listing too: it reads the time in its opening and waits to the close of a repair where it read forward. From the first of these events on, the episode of such a row is another episode, and the differential compares it no further. On every configuration, the Plan-and-Execute planner's description of TaskAgent is the description for the held tools, which differs from today's text wherever TaskAgent lacks a task tool (section 4.10). Every other listing and text of a configuration with the diagnostics server or with `time_tools` off is byte-equal.
2. The notices (steps 6 and 7). After a step without a tool call whose cycles logged a notifying event, the answer of the next counted call no longer lists that event, and a wait that is this call has `waited` above 0 where it had 0. The model request that follows the turn holds the answer of the step. When such a step ends the episode, the record of the CausalDiagnosis agent holds the end reason of the stop message (section 4.4).
3. The bounded wait (step 8). A wait with a missing, empty or `None` timeout is refused with "timeout must be a positive integer" and takes one step, where it ran to the next notification or the horizon. The refusal text of the other bad values loses its second half.
4. The texts (step 9). The description of the wait, the sentence on notifications in the description of `get_current_time`, the sentences of 4.8 in both briefings and both contracts, the two briefing versions, and every prompt that holds one of them.
5. The error path (step 4). The fourth row of the table of section 4.12. The differentials below play no engine error, so they show no instance of it.
6. The identity. The code lists and the briefing version that `run.json` records (section 11).

| Test | Inputs | Compared | Approved |
| --- | --- | --- | --- |
| settings | every registered surface, server tuple and kind of temperature | `run_settings` of both reference designs and `request_settings`, as JSON text | none |
| texts | every preset that composes, both values of the switch, the three guidance levels | `tools_for` of each server, the listed tool definitions, the briefing, the profile's tool table, TaskAgent's description for the held tools and its examples, the planner's description of TaskAgent, the texts of the surface of the CausalDiagnosis agent | difference 1 at step 5, differences 1 and 4 at HEAD |
| episodes | the three designs with and without the MCP, on every preset that a grid file names and whose configuration lists the time tools, each on development starts (`--starts development --start-cap` of the driver, so that no start is named in the harness and no start of the test split is played), with scripted model replies | per episode folder: `hidden/log.json` (events, steps, cycles, refusals), the tool calls of the state file (tool, arguments, time, cycles, refusal, notifications), the row of `scores.csv` (end reason, error, steps), and whether the recorded model request after a turn without a call holds the delivered answer | differences 1 to 4 and 6 |
| labels | the default configuration, and each further configuration of the recompute written out with its `to_json` | the label tables | the field `code` alone |
| digests | the stored digests against HEAD | the families | the texts family alone, and no key because of step 5 |

The episode differential in detail. Two scripts per design, written once from the reply builders that the driver tests already have (`_script` of `test_plan_execute_driver.py` for the two reference designs, the scripted backend of `test_no_call_notices.py` for the CausalDiagnosis agent). Script A: diagnose, order a repair, wait with a positive timeout, read, finish. It shows difference 1 on the rows without the MCP and equality on the rows with it, apart from the planner's description of TaskAgent. Script N is script A without the wait. On the two reference designs without the MCP it must give the same events and the same steps on both sides, with the recorded listing and the prompt texts as the only differences, which shows that the level changes nothing that an agent does not ask for. On the CausalDiagnosis agent's row without the MCP the comparison holds up to the opening, where the new side reads the time. For every row without the MCP the comparison names the first event that differs and its kind, and a first difference of any kind other than an event of a time tool, or the agent's read in place of a wait, is unapproved. Script B, on the token clock presets: the same with a long thought before a Finish, so that a close falls inside a step without a tool call (the construction of the carry test of the reference designs, with the durations read from the configuration). It shows difference 2. A wait without a timeout that a direct client sends (the scripted agent of the framework declaration) shows difference 3. For the three designs the play asserts what edge case 7 says: the reference designs refuse the call before it is sent, and the reader of the CausalDiagnosis agent sends 1. The old side is BASE with the harness alone. The harness lives in the builder's scratch folder and not in the fork, and the delivery holds it with its output, which is a development measurement and stays out of the fork. If a reply builder differs between the two trees, the harness carries its own copy, and the delivery says so.

### 10.5 End to end, on the path that ships

The driver (`CausalDiagnosis/experiments/episode_runners/run_episodes`) with scripted model replies, as the driver tests play it. The three designs, each with and without the MCP, on a token clock preset of the full environment, where a close falls inside a no_call step, and on a preset pinned to the instant mode. These plays are tests of the files of criteria 14 and 18, so those commands prove them. Read from each episode folder:
- `run.json`: the tool listing of the task server holds both time tools on all six rows.
- `hidden/log.json`: the close is logged once, inside a step without a tool call. The wait that follows is logged with a positive timeout and an `ended_by`.
- The tool calls: the entry of the step without a tool call holds the close, and no later counted call does. The wait has moved the clock by at least one cycle.
- The record of the model requests: the request after the turn without a call holds the close. On a row without the MCP this is the supervisor's next request (Agents-as-Tools), the first request of the first step agent after a planning round (Plan-and-Execute), and the next planning turn (the CausalDiagnosis agent).
- The row ends by finish with no error, and the replay check passes on the folder.

### 10.6 Left to integration

The full suite and the final check run once on the integrated tree of the release that holds this change. The labels are recomputed once for the whole group, and `invariant_digests.json` is regenerated by its own command. No cluster run belongs to this change.

## 11. What moves

| Thing | Moves | Why |
| --- | --- | --- |
| Model fits and grades of the CausalDiagnosis MCP | no | their code digest covers the files of `CausalDiagnosis/mcp_servers/Causal_Diagnosis_MCP`, none of which changes |
| Label code digest | yes | it covers the code under `CausalDiagnosis/environment`, and `env.py`, `clock/time_tools.py`, `clock/notifications.py` and `briefing.py` change. The listing step changes no file there, and `CausalDiagnosis/environment/README.md`, which step 9 rewords, is read by no digest |
| Label values | expected no | the labels are played by the greedy reference policy, every reference policy passes a timeout, and a policy is stepped directly, so it takes no no_call step. The label differential confirms it, and the tables are written again in one recompute because the digest moved |
| The check of the fixed starts | follows the labels | it runs once for the group |
| Run identity, the lists `episode` and `harness` | yes | the environment, the briefings, both tool contracts and the AssetOpsBench contract module, the meter, the description of the real-time preset, the hook and the driver change |
| Run identity, `agent:causal` | yes, and bound for the other designs | `tool_surfaces.py`, the controller and the board |
| Run identity, `agent:plan_execute` and `agent:agent_as_tool` | yes for their own design, bound for the others | `sub_agent_registry.py`, `sub_agent_runtime.py`, `supervisor_runner.py`, `agent_builders.py` and `agent_runs.py`, and the Plan-and-Execute runner in the first list alone |
| The list `analysis` | bound | `registered_analysis.json` |
| The tests and the documents | free | they are in no list of the run identity, or in the list of checks |
| The record of an episode of the CausalDiagnosis agent that ends in a no_call step | yes | the board holds the end and its reason, so the end reason and the fallback answer name it |
| Briefing versions | yes | each goes to its next number once, and every run records its version |
| The listing of the task server on a row without the MCP whose layers list the time tools | yes | it gains the two names, and `run.json` records it |
| The schema of the AssetOpsBench tool contract | yes | one key per task entry |
| The planner's description of TaskAgent | yes, wherever TaskAgent lacks a task tool | it is the description for the held tools |
| The prompts of the two reference designs on rows with a clock | yes | one receipt line per step without a counted call, the point of the change |
| Texts family of the invariant digests | yes | the listed tools of the action server (the wait's description, the sentence of `get_current_time`), the briefings of both surfaces at every level, and the agent texts that hold the question. Regenerated by its command |
| Configuration family of the invariant digests | no | it hashes `to_json()` of each preset, which does not hold the description that step 9 rewords |
| The advertised schema of the wait | no | the parameter was already required; only the description changes |
| The frozen listings | no | they stay one description behind until their retake |

The recompute of the labels with this change is needed for the digest alone. It runs once, after this change, and is expected to write the same label values.

The level without the MCP has no stored digest, since every digest preset lists the diagnostics server. A change of its own after this one adds the configurations without the diagnostics server to the families of the digests, since a change of a check is never part of the change it judges. Until then the tests of the two levels and the text differential of each change guard it.

Runs played on a release before this change differ from runs after it on every row. On such a release the rows without the MCP had no time tool on the configurations with a clock, a wait without a timeout ran to the next notification or the horizon, and the notices of a step without a tool call were carried to the next counted call. A report of such runs says so, and no number of them is pooled or compared with a number after this change. The identity check of the runs already refuses the pooling, so the sentence in the report is for the reader and not a new mechanism.

The paper's sentences on the level of the time tools, on the default of the timeout and on the carry follow this page when it is built.

## 12. Risks

1. A design that forgets to take the inbox loses the notice silently. The driver tests assert, for every design, that the request after a turn without a call holds the notice. The general agent gets the sentence of 4.6 and the same test when its loop lands.
2. The base moves under the design. Several names of this page arrive with the next release (the Base line at the top of this page), and the next release edits most files of section 7.2. Criterion 1 checks three facts of that release, and the builder's first act is to find each place of section 7 by name and to report a place that is gone.
3. Several writers for one function. `sub_agent_runtime.py` is changed by steps 2, 3, 4 and 6, and small changes that land first may touch it in other functions. This build rebases on them.
4. Tests of pinned behavior change on purpose. They are a change of their own, with the red controls.
5. No registered preset uses the instant mode. The end to end play uses a pinned preset, as the driver tests do, so the instant rule is proved by tests and not by a preset of record.
6. The engine was read, not run. The first thing written in step 3 is the test with the real engine and two rounds, and the first build act of the delivery for the reference designs is a test that prints the model request after a delivered line, before any other code of theirs changes.
7. A place that still says "since the previous call" of the notifications contradicts the rule. Criterion 20 catches it.
8. Development recordings made under the carry no longer replay to the same answers (edge case 10).
9. A refactor that changes a recorded byte. The blocks of `run.json` are compared as text with the order of keys, so a reordered key fails criterion 4.
10. The level without the MCP has no digest (section 11). A later change that breaks the listing of a row without the MCP is caught by the tests of the two levels and not by the digest file.
11. More prompts change on the rows without the MCP than the two tool lines. The briefing, TaskAgent's description and examples, the planner's description and the texts of the CausalDiagnosis agent all follow the listing. The text differential prints every one of them before the change ships, and the reviewer of the build reads the print.
12. A wait of an agent with a step limit of its own. On a Plan-and-Execute or Agents-as-Tools row, with or without the MCP, the agents other than the CausalDiagnosisAgent keep their step limits, and each wait is one of those steps. Whether those rows then spend their steps on waits is an outcome of the experiment and is not predicted here.
13. The format error rule lands on top. It turns a wait without a timeout into the end of the episode on six rows (section 4.7). Both rules agree on the contract of the wait (section 4.10), and the order is fixed: this change first, the format error rule on top.
14. The episode differential needs the development starts in the builder's clone. The driver computes them from the asset profile and the recordings. If a preset cannot be played in the clone, the builder says which and why, and the reviewer of the build judges whether the differential may run without it. It is not dropped silently.
