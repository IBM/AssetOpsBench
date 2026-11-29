# Format errors: one malformed call ends the episode

Status: settled, not built. Every part of this page is settled: the rule, the line between a format error and a rule refusal, the errors that a harness catches, the legal values of the two answer tools, the parameters that may be empty, and the control run. The two IBM designs do not list `summarize_changes_since` on the rows with the CausalDiagnosis MCP (`withheld_tools`), so the example of that tool in part B has no reader, while its description and its range refusal serve the `causal` agent. The page names functions and texts, not lines.

Base: the main branch as of this page. Every path and name below was checked on that tree, except the files and names that this design adds, the names of the published systems it cites, and the key check of the tool contract and the agent-side key for an omitted argument, which the alignment change of the agent adds in the next release. The change is built after the bounded wait of [waits-and-notices.md](waits-and-notices.md) and after the change that rebuilds the examples of the reference designs from development starts, in the release after the next. Section 9.1 gives the order.

## 1. Problem

(A) One format error ends the episode as a failure, as a rule of the environment. Today the environment refuses a malformed call, counts a step and goes on, and the verifier names a failure class only at the third refusal of any kind. The rule needs a line between a format error and a rule refusal that does not move with the state of the episode, one end reason, a verdict that is a failure whatever the state of the asset, and the same behavior on every row. The rule also covers the format errors that a harness catches before a call is sent, which each harness answers to the model today and which never reach the environment.

(B) On the rows with the CausalDiagnosis MCP the TaskAgent of the two reference designs is offered `summarize_changes_since` without an example, and its refusal names a bound that it does not state. A model that does not know the current cycle sends a cycle in the future and is refused.

(C) The descriptions of the two answer tools, `submit_diagnosis` and `declare_insufficient_evidence`, name no legal value and no place that lists them, and the sub-agent of a reference design that writes the call does not see the question that lists them. The descriptions must state where the legal values come from, by a rule that generalizes to any asset, on every row, and the refusals must state them too.

## 2. The settled answers this design applies

| Question | Answer | Applied in |
| --- | --- | --- |
| Where the line is | An unreadable call, an unlisted tool, a missing parameter and a value of the wrong type are format errors. A value out of range and a refusal that depends on the state only refuse | 4.1, 4.2 |
| The errors that a harness catches before a call | Every format error counts, including those that the wrappers of the reference designs catch, and one ends the episode | 4.11 |
| The failure class | One class, "format-error call", checked first in the order. The number of classes stays twelve | 4.8 |
| The correct parts before the end | They still count toward Top-1 and recovery, and the episode fails pass, success and reward | 4.7 |
| The legal values of the two answer tools | In the descriptions on every row, and in the refusals | Part C |
| A reply cut at the token cap | Not counted on its own. What the reader of the reply read decides | 4.11 |
| A parameter that the question says may be empty | It is not required in the listing and reads as empty when it is missing. This is one general rule, declared in the tool contract | 4.2, 7.3, 7.7 |
| A control run | The six rows again with the rule at the environment only and the harnesses not reporting, reported in the appendix, by a driver switch recorded in `run.json` | 4.13 |
| The reader of the reference designs | It stays as released, justified together with the control run | 4.12, 4.13 |
| The reader of the CausalDiagnosis agent | It reports format errors too | 4.11.4 |
| An argument that a step of the CausalDiagnosis agent leaves out and to which the declared reply form of the agent gives a value | Read with that value, a choice of the design, while the same omission in a call of a reference design ends the episode. A field that the form marks required and that is missing stays a format error | 4.11.4, 4.11.6 |
| Which replies are under the rule | Only a reply from which calls are read | 4.11.1 |
| Good steps before a malformed step in one plan | The good steps run, then the episode ends | 4.11.4 |
| The agents of the reference designs that never read the question | No change to their prompts. The paper names it as a limit | 4.10, 4.12 |
| `summarize_changes_since` | It stays listed from the base row on, gains an example and a description that states its range, and its refusal states the bound | Part B |

Two rules stand beside these. A wait without a positive integer timeout is refused, a fixed rule of [waits-and-notices.md](waits-and-notices.md), and under this design the refusal of a missing timeout becomes a format error (section 4.2, "The wait"). The two time tools are served by the environment on every row with a clock, while `lookup_fix` and `summarize_changes_since` stay on the rows with the CausalDiagnosis MCP.

## 3. Current behavior

### 3.1 The environment refuses and goes on

- The docstring of `CausalDiagnosis/environment/Causal_Diagnosis_Environment/env.py` says that a malformed or out-of-order action "is refused (logged, no charge, counts a step, the episode continues)".
- `step` counts the step, charges the thinking time, runs the handler, and ends the episode only by `failure`, `horizon` or `max_steps`, by `budget` inside `_charge`, and by `finish`. There are five end reasons.
- `_refuse` logs a refusal through `_log_refusal` and returns the reason. `_unknown` refuses an action whose type has no handler, with `unlisted_reason` for the action `UNLISTED_ACTION` that the metering layer sends.
- An integer argument is read by its value: `_as_integer` reads 3, 3.0, "3" and "3.0" as 3 and refuses a boolean, 2.5, "two", an empty string and null. `_count` adds a lower bound.
- Two arguments may be missing today: the timeout of a wait ("A missing or empty timeout waits up to the horizon", until the bounded wait lands) and the mode of an order.

The refusal sites of `env.py` mix three kinds of condition, often in one test and under one reason.

| Tool | What is tested today | Kind |
| --- | --- | --- |
| any | the type has no handler (an unknown name, the layer's `unlisted_tool`, the gym's `malformed`) | no tool of the listing |
| read_sensors | the group is no string, or names no sensor group | type, then value |
| read_sensors | cycles writes no integer, or an integer below 1, or above the horizon | type, then value |
| wait_for_notification | a timeout that is present writes no integer, or an integer below 1 | type, then value |
| summarize_changes_since | cycle writes no integer, or is below 0, or is above the current time | type, then value, then state |
| get_failure_modes, lookup_fix | the component is no string, or names no component | type, then value |
| the two answer tools | a diagnosis or a declaration exists already | state |
| submit_diagnosis | the diagnosis does not give every component exactly once | missing argument |
| submit_diagnosis | a level writes no integer, or an integer that is no level of the component | type, then value |
| the three writes | evidence_ids is no list of strings | type |
| declare_insufficient_evidence | the test is no mapping, the group is no string or no group, cycles writes no integer or is below 1 | type, then value |
| create_work_order | no diagnosis or declaration yet | state |
| create_work_order | the component names no component, prediction_id is no string, the mode is none of the two modes | value or type |
| create_work_order | the emergency mode is off in this episode, or an order on the component is open | state |
| finish | the summary is no string | type |
| read, order | the price is above the budget left | ends the episode today (`budget`) |
| any | the thinking time ran into the end before the action | the clock, no refusal of the call |

The recorded engine of the AssetOpsBench rows (`CausalDiagnosis/frameworks/AssetOpsBench/tool_servers/recorded_history_env.py`) adds refusals of the actions that the metering layer builds itself.

### 3.2 Three entries reach `env.step`, and each treats a bad call in its own way

- The Gymnasium wrapper: `parse_action` in `gymnasium_wrapper.py` turns text that is no JSON object into `{"type": "malformed", "text": ...}`, so that a policy that emits unparsable text loses a step and never raises into the trainer. `TRUNCATION_REASONS = ("horizon", "max_steps")`.
- The OpenEnv wrapper: `openenv_wrapper.py` validates a dict with `HydraulicRigAction.model_validate`, which raises into the caller for a dict without a tool name.
- The action server, `CausalDiagnosis/mcp_servers/Environment_Actions_MCP/main.py`: "The server itself checks nothing", an argument of the wrong type reaches `env.step` as sent and a missing one as None. `_as_sent` keeps the value as the client sent it, `_advertised` advertises every parameter as required, and `action_of` builds the engine action for the server and for the task path of the metering layer alike. A name that is no tool of the server has no path to `env.step`: the server registers its tools and no fallback, so FastMCP answers it.
- The metering layer of the AssetOpsBench rows, on which all six rows of the comparison run (`CausalDiagnosis/frameworks/AssetOpsBench/tool_servers/metering_layer.py`): a tool that the row does not list is sent as `unlisted_tool`, a refused step. A task tool goes through `action_of`. A call of a tool of the reference servers that FastMCP's argument model would refuse (`_validated` returns None) becomes a free read that returns the reference server's own error and logs no refusal. `_close` writes the refusal as `{"error": reason}` and appends the receipt line from the priced row on, and the base row has none.
- How an agent learns of the end from an answer: `ended` in `metering_receipts.py` reads a receipt with no step left or with the end event, the refusal after the end (it starts with `EPISODE_OVER`, `CausalDiagnosis/agents/utils/tool_answers.py`) or an accepted finish. On the base row an end by any other cause shows only at the next call.

### 3.3 The agent harnesses catch most malformed output before any call

- The port of the two reference designs gives every MCP tool an argument model built from the listed schema, so that ReActXen lists it as `name[arguments]` and checks the arguments before the call (`react_tool_adapter.py` in `CausalDiagnosis/frameworks/AssetOpsBench/agents/Agent_As_Tool_Paper/`). A refused argument becomes a one line observation (`OneLineRefusal`) and the ReAct loop goes on. The port also repairs some forms: a required text that the engine left empty becomes "", and a list becomes its items joined by commas.
- ReActXen itself answers an action it cannot decode, an incorrectly formatted action, a failed unpacking of the arguments and a tool it does not find, each with an observation, and goes on (`CausalDiagnosis/frameworks/AssetOpsBench/agents/ReActXen/agents/react/agents.py`).
- Plan-and-Execute asks for up to five plans and runs the last one when none is valid (`CausalDiagnosis/frameworks/AssetOpsBench/agents/Plan_Execute_Paper/workflow.py`). Its step agents are the same ReAct agents.
- The CausalDiagnosis agent binds every reply to a JSON schema (`controller.py`, `plan/reply_schema.py` with `"strict": True`), writes the tool arguments in code (`tool_surfaces.py`) and replans after a reply without a plan.
- A ReAct step without a counted call is charged as a `no_call` step (`ReactStepCharge` in `sub_agent_runtime.py`) for an agent without a step limit of its own, which on a run with the MCP is the CausalDiagnosisAgent that the ports add, so the retries of its harness already cost steps.
- The driver binds one entry of the episode around every runner, the `no_call` step of a turn without a call (`CausalDiagnosis/agents/utils/idle_hook.py`, bound in `CausalDiagnosis/experiments/episode_runners/run_episodes/play_one_episode.py`), and nothing else of what a harness catches reaches the environment. The engine keeps its own record of how each step ended and asks the port's hook (`stop_when`) before every step and after a round. The hook holds the agent only on a run with the MCP. The reader of the CausalDiagnosis agent takes a `no_call` step when a reply or its first step cannot be used and cuts a plan at a later one (`_cut_plan`), and its plan check refuses a step of a kind that the row does not serve (`plan/plan_check.py`).

### 3.4 The verifier

- `verifier/verdict.py` computes `passed`, `abstention_correct`, `success`, `refusals` (every refused entry), `end_reason` and `failure_class`.
- `verifier/failure_class.py` lists twelve classes with `repeated_malformed_call` in the tenth place, holds `REPEATED_REFUSALS = 3`, and gives the class to an episode with three or more refused entries of any kind. `verifier/__init__.py` exports the constant.
- `verifier/episode_reward.py`: `good` reads `pass` and the provenance check, and the outcome term reads `good` and `abstention_correct`.
- The result tables read the classes from the verifier (`CausalDiagnosis/evaluation/result_tables/tables_from_runs/agent_descriptive_tables.py`).

### 3.5 What the agent and the reader are told today

- `_limits_paragraph` of `CausalDiagnosis/environment/Causal_Diagnosis_Environment/briefing.py` lists the ends and closes with "A refused call costs nothing but counts as a step, and a call with a missing argument or an argument of the wrong type is refused." The AssetOpsBench briefing imports the same function.
- `CausalDiagnosis/docs/environment.md`, `CausalDiagnosis/docs/metrics.md` and `CausalDiagnosis/docs/environment-actions-mcp.md` state the same rule and the class. The paper states the old rule in a tool table caption and in the failure class table.

### 3.6 `summarize_changes_since` today

- The task server lists it from the base row on (`"row": "base"` in `aob_tool_contract.json`). A row without the MCP lists four task tools, so the tool is offered on the rows with the MCP alone.
- Its description is "The changes since a past cycle: ..." (`descriptions` in the action server's `main.py`) and its one parameter is `cycle`, an integer.
- One refusal gives one reason for three conditions, "cycle must be an integer between 0 and the current time", and does not say what the current time is.
- On a row without a clock no cycle runs, so the time is 0 for the whole episode and 0 is the only accepted value. The base row has no receipt line, so nothing shows the agent the time.
- `TASK_TOOLS` of `in_context_examples.py` holds no example for this tool, although the header of the module says "One example per tool of the task tools and of the CausalDiagnosis MCP". `_per_tool` of `sub_agent_registry.py` skips a listed tool without a key and raises nothing, and the test that should have caught it lists its calls by hand.

### 3.7 The two answer tools today

- One function words both tools on every row and on both surfaces: `descriptions(profile, config=None)` in the action server's `main.py`. `submit_diagnosis` reads "one condition level for each of the {count} components" and `declare_insufficient_evidence` reads "name the reading that would (a sensor group and a number of cycles)". Neither names a level, a group or the place that lists them. The task server lists the definitions of the same server, built with the configuration of the episode.
- Both tools are on every row, and no branch of `descriptions` reads `diagnostics_server`, so the two texts are equal byte for byte on the row with and the row without the MCP of one preset.
- The environment checks against the configuration of the episode: a level must be one of `config.levels[c]`, a group a key of `config.sensor_groups`, and the cycles a count of at least 1. A configuration takes both tables from the asset file (`CausalDiagnosis/datasets/dataset_loader/profile_data.py`) and validates them (`episode_config.py`).
- The question lists the levels of every component (`level_line` in `briefing.py`), the question of the AssetOpsBench rows names the sensor groups (`aob_briefing.py`), and `get_asset_profile` returns both tables. The two refusals do not state them: `DIAGNOSIS_LEVEL_REASON` is "a component's level must be one of its condition levels" and `SEPARATING_TEST_REASON` is "sensor_group must name a sensor group and cycles must be a positive integer".
- In both reference designs the model that writes the call is a ReAct sub-agent. Its tools are built from the listed definitions with their descriptions, and the engine prints each tool into the prompt as `name[arguments] : description` (`ReActXen/utils/tool_description.py`). The sub-agent receives the request of its caller, not the question, so the level line of the question is not in front of it.
- `evidence_ids`: the question says "a comma separated list of identifiers, possibly empty" (`briefing.py`, `aob_briefing.py`), the listing marks it required, and the environment refuses a missing one with `EVIDENCE_IDS_REASON`.

## 4. Design, part A: the rule

Sections 4.1 to 4.10 are the rule at the environment, section 4.11 is the rule at the readers that stand before it, section 4.12 is how the paper reports both, and section 4.13 is the control run.

### 4.1 The line between a format error and a rule refusal

A call is a **format error** when, read with nothing but the call and the tool listing of the episode, it is not a call of a listed tool that holds a value of the declared JSON type for every parameter that the listing marks required and for every other declared parameter that it sends. There are three cases:

- (kind 1) the action cannot be read as a call at all (text that is no JSON object, an object without a tool name);
- (kind 2) it names no tool that the row lists;
- (kind 3) a required parameter is missing, or a value that was sent does not write a value of its declared type.

A parameter is missing when the call does not hold its name or holds null for it. The listing marks every parameter required except those that the contract declares as possibly empty (section 4.2), and a missing one of those is read as its empty value and is no format error.

Every other refusal is a **rule refusal**, and the episode goes on as today: a well formed value outside a declared set or range (an unknown sensor group or component, a level that is no level of the component, cycles below 1 or above the horizon, a mode that is none of the two), and every refusal that depends on the state of the episode (a second write, an order before a write, an open order, the emergency mode off, a cycle above the current time). In the table of 3.1 the kinds "no tool of the listing", "missing argument" and "type" are format errors, and "value" and "state" are rule refusals. The budget refusal ends the episode with the reason `budget` as today.

Why this line:

- It is the definition "a reply or arguments that do not parse or do not fit the tool schema", applied to the schema that the servers advertise today, which holds names, JSON types and required flags and no value sets (`tool_contract.json`, `_advertised`).
- It is the wording the briefing already uses for the agent: "a call with a missing argument or an argument of the wrong type".
- A cycle above the current time, the standard example of a rule refusal, falls on the rule side.
- The line is read from declared quantities (the listing and the declared types), not from a typed list of reasons, so a tool or an asset added later is covered without an edit.
- The terms follow the literature. SchemaBench (Lu et al., 2025) separates a parser error from a validation error and names type errors among the data format errors, and the MCP specification of revision 2025-06-18 names "Unknown tools" and "Invalid arguments" as protocol errors.

What the sources do not support. None of the agent benchmarks cited here ends an episode at the first malformed call. The MCP revision of 2025-11-25 moves input validation errors to the tool execution errors, which a model is meant to correct. ARE and Gaia2 report the frequency of tool call errors as a statistic and end a scenario on completion, on a limit or on verification. BALROG answers an invalid action with feedback and a default action. SWE-agent requeries the model up to three times and then exits with `exit_format`, and WebArena stops after a configured number of consecutive parsing failures. The strict precedents come from games: PettingZoo's `TerminateIllegalWrapper` ends the game with the current player losing on an illegal action, and kaggle-environments marks an action that fails the declared action schema as `INVALID`. The strictness is therefore a declared rule of this environment, and the paper states it as one (section 4.12).

### 4.2 One definition, read by the environment's own readers

The environment holds the one definition, a pure function of the action and of the declared shape of the action's type. A value is an integer when `_as_integer` reads one, a string when it is a string, and a list of evidence identifiers when `_is_evidence` accepts it. Names that the tool does not declare are ignored, as today. The handlers keep every test they have, and the check only runs first.

**The parameters that may be empty.** A parameter that the task description says may be empty is not required in the listing and reads as empty when it is missing. The rule gets one declared source, because three places decide it today and disagree: the question says "possibly empty", the listing marks every parameter required, and the environment refuses a missing list. A tool entry of `tool_contract.json` may hold a list of those of its parameters that may be empty (working name `may_be_empty`, since the name `omitted` is taken by the agent side of the contract). An entry without the list declares none. Four readers follow the list, and nothing else decides:

1. The listing. `_advertised` marks required every parameter of a tool except the listed ones. It is the one place that writes `required`, and it serves both surfaces, since the task server of the six rows lists the definitions of the same `build_server`.
2. The format check. A listed parameter that is missing is no format error. A value that is sent for it is judged by its declared type like any other.
3. The reading. The environment reads a missing listed parameter as the empty value of its declared type, the empty list for a list of evidence identifiers and the empty string for a string, in one place between the check and the handler. Both servers and the Gymnasium and OpenEnv entries then read alike (section 4.9). The action is logged as it was sent.
4. The descriptions. One clause, written once, says of every listed parameter of a tool that it may be left out (section 7.7).

The port's argument model needs no edit: it is written from the listing and reads `required` from it. A parameter that is not required becomes a field that may be absent, an absent one reaches the server as no value, and `action_of` hands the environment null for it, which the reading takes as missing.

The declared pairs are those of which the question of an episode says that the parameter may be empty or left out.

| Tool and parameter | The words of the question | Surface | A missing value today | With the declaration |
| --- | --- | --- | --- | --- |
| `submit_diagnosis`, `evidence_ids` | "a comma separated list of identifiers, possibly empty" (both briefings) | both, so every row | refused with `EVIDENCE_IDS_REASON` | accepted as the empty list |
| `declare_insufficient_evidence`, `evidence_ids` | the same | both, so every row | refused | accepted as the empty list |
| `create_work_order`, `evidence_ids` | the same sentence of `briefing.py` | the rig's action server | refused | accepted as the empty list |
| `create_work_order`, `prediction_id` | "the identifier of a prediction of the diagnostics server, or empty" | the rig's action server | refused | accepted as the empty string |
| `create_work_order`, `mode` | "standard when empty or left out" | the rig's action server | accepted as the standard mode | the same, now declared |
| `get_failure_modes`, `component` | "or of all components for an empty string" | the rig's action server | refused, unknown component | accepted as the empty string, which lists all components |

A row of the comparison lists the task tools of its level: four on a row without the CausalDiagnosis MCP, the two time tools on every row with a clock, and `lookup_fix` and `summarize_changes_since` on the rows with the MCP alone. The two answer tools, which every row lists, are the only ones with a declared pair there. The order of those rows is the reference designs' `generate_work_order`, whose `aob_source.evidence_ids` and `aob_source.prediction_id` the metering layer already reads as empty when they are missing. So on the six rows the declaration changes the listing and the reading of `evidence_ids` of the two answer tools, and nothing else. The other four pairs are on the rig's action server. They are declared because the rule is general and the same contradiction stands there: under the format rule a missing `prediction_id` would end an episode whose question says that it may be empty.

**The wait.** The timeout of `wait_for_notification` is not declared. The bounded wait of [waits-and-notices.md](waits-and-notices.md) removes the words that say the timeout may be empty and owns the wait's row of the contract, its texts, its handler and its refusal. After that change no text says that the timeout may be empty, so by the same rule it stays required: a wait without a timeout, or with a value that writes no integer, is a format error (kind 3), and an integer below 1 is a value out of range and stays that design's rule refusal. The bounded wait is built first.

Why. The action server advertises the JSON type and forwards the value as the client sent it, because the ReAct engines write arguments as text, and the environment has read "3" as 3 from the start. A strict JSON type test would end an episode for the form of the transport and not for what the model wrote. The definition also gives the invariant that makes the change safe to verify: a call that the engine accepts today is accepted after the change, with the same answer and the same log entry (property 2). A declared list keeps every parameter name out of shared code, so another tool or asset with such a parameter needs one entry of data. The reading sits in the environment and not in a server, so that the Gymnasium and OpenEnv entries read a call as the servers do.

One parameter of the task server is not required today and stays outside the declaration: `response_format` of `get_asset_profile`, which the metering layer adds to the listing and reads itself, so it never reaches the environment.

### 4.3 The check runs in `env.step` before the handler

`step` charges the thinking time as today. If that alone ended the episode, nothing changes: the end reason is the clock's and the call is not judged. Otherwise the format check runs before the handler is chosen. A format error is logged as a refused entry in the form of today (`_refuse`), and the episode ends in the same step. The handlers are unchanged, so a rule refusal reads exactly as today.

Why. Today a state test can come first (the write lock precedes the type tests of a diagnosis), so the same malformed call would end one episode and not another. A check that takes no state as input cannot do that, and "format before state" becomes a property of the code and not of the order of twelve handlers.

### 4.4 The end

A sixth end reason, `format_error`, written by `_end` right after the refused entry. The step counts and costs nothing. The end notification carries the reason as for every end. A format error in the last step of the cap, or in a call that the budget would also refuse, ends with `format_error`, because the check runs first. No preset switches the rule: both engines (`HydraulicRigEnv` and `RecordedRigEnv`) share `step`, so all six rows get it.

A reason of its own lets every table and the viewer count the episodes that the rule ended without reading refusal texts, and keeps `failure`, the end of the failure card, apart from it.

### 4.5 The answer to the malformed call shows the end on every row

The reason that the agent reads starts with one fixed phrase that names the end, followed by what was wrong, for example "the episode ended on a format error: cycle must be an integer". `metering_receipts.ended` gains that phrase as a fourth way an answer shows the end, and the CausalDiagnosis controller reads `format_error` from it where no end notification arrives. On the rig's action server the envelope already says `episode_over` and carries the end notification. A report of section 4.11 is answered to the harness alone, and no model reads that answer.

On the base row the answer has no receipt line, so without the phrase the harness would learn of the end only from the refusal of its next call, after one more model call. The phrase is separate from `EPISODE_OVER` on purpose: that text marks a call after the end, which is no step, and the malformed call is a step.

### 4.6 Gymnasium and OpenEnv

The end by a format error is a termination: `terminated` true, `truncated` false. `TRUNCATION_REASONS` stays as it is. The OpenEnv wrapper turns a dict that is no `HydraulicRigAction` into the gym's malformed action, so it ends the episode and raises nothing into the trainer.

The wrapper's own rule is that a truncation is an end by a limit of the clock or of the step cap, not by the state of the rig, following Gymnasium's split between a terminal state of the task and a limit outside it. A format error is an outcome of the agent's own action, and for a learner the difference matters: a truncated episode may be bootstrapped, a terminated one may not.

### 4.7 The verdict: a failure whatever the state, with the facts kept

The verifier scores the episode in full, so it stays a scored episode. One gate in `verdict.py`: when the end reason is `format_error`, `pass`, `abstention_correct` and therefore `success` are false. The facts stay as computed (`diagnosis_all_correct`, `recovered`, `abstained`, the costs, the delays), so a table that reads a fact still counts such an episode: a correct diagnosis submitted before the error counts toward Top-1, and a recovered asset toward the recovered share. The reward module is not edited: its outcome term reads `pass` and `abstention_correct`, so it is 0 and the cost and delay terms stay, like any failure.

Without the gate the rule would not hold. An agent that diagnosed correctly, repaired the asset and then sent a finish without a summary would end by `format_error` with `passed` true. The episode stays in every denominator as a failure.

### 4.8 The failure class

`repeated_malformed_call` and `REPEATED_REFUSALS` go. One class `malformed_call` takes their place, with the condition "the episode ended by a format error", checked first in the order. The number of classes stays twelve. A run of rule refusals has no class of its own: the count `refusals` stays in the verdict and in the expense table, and the step cap of the asset bounds it.

Checked first, the class holds exactly when the end reason is `format_error`, an invariant that one test checks for any log, and the failure table then shows per row how many episodes the rule ended, so a reader can separate failures of form from failures of diagnosis.

### 4.9 The same rule at every entry

1. The Gymnasium and OpenEnv wrappers: section 4.6.
2. The action server: a call that names no tool of the server reaches `env.step` as the unlisted action, as the metering layer sends it, in place of FastMCP's own answer.
3. The metering layer: a tool that the row does not list stays the unlisted action, which now ends the episode. A call of a reference tool whose arguments FastMCP's argument model refuses (`_validated` returns None) becomes a malformed action of the engine, in place of today's free read. A call that the reference tool's own function answers with an error (an unknown site, another asset, a refused order) stays a free read, since it is that tool's rule refusal.
4. The task tools already reach the engine through `action_of` on both servers.
5. The reports of the harnesses (section 4.11) enter as the same malformed action, with the field that says where the step was caught.

All six rows of the comparison run through the metering layer, so the rule must sit there for every tool of the row and not only for the task tools. For a reference tool the declared schema is the argument model that FastMCP builds from the tool's own function, which is also what answers the call when the reference server runs alone.

### 4.10 What the agent is told

The limits paragraph of the briefing (`_limits_paragraph`) names the new end among the ends, in words that are true for every design and on every row: the episode ends as a failure at the first reply from which no well formed call of a listed tool can be read, which is a reply that cannot be read as a call, a tool that this episode does not list, a missing argument, or an argument of the wrong type. Its last sentence then covers the other refusals alone. The paragraph names no harness and no format, since each design reads the same sentence and writes its calls in its own form. The viewer gains the plain words of the reason (`END_WORDS` in `part_plain_words.py`). The three docs of 3.5 are brought in line.

The briefing does not reach every model call that writes a call. In the two reference designs the supervisor and the planner read the question, while the sub-agent or the step agent that writes the call sees the tool descriptions, the examples and the request it was handed. Such an agent can end the episode by a rule that no text it reads states. That follows from the reference designs, which pass no question down. This design changes none of their prompts, and the paper names it among its limits.

### 4.11 The readers between the model and the environment report what they catch

The definition of section 4.1 holds wherever a reply of the model is read for a call. The environment applies it to the calls it receives (sections 4.2 to 4.4 and 4.9). Where a harness reads the reply first, the harness reports the step that its own reader could not turn into a call, and the environment ends the episode on the report as it ends it on a malformed call that it receives. A reply is judged by what its reader read, never by its stop reason. An argument that the listing marks required and the reply leaves out is a missing argument, and a missing declared one is read as empty by every reader.

#### 4.11.1 The scope

The replies from which a harness reads calls: the action reply of a ReAct step (the supervisor of Agents-as-Tools, its sub-agents, the step agents of Plan-and-Execute) and the plan reply of the CausalDiagnosis agent, whose steps are its calls. A reply that is read for another purpose is outside the rule: a thought, a reflection, a review, a summary, the prose plan of Plan-and-Execute and the differential of the CausalDiagnosis agent. No call is read from these, and section 4.1 defines a format error of a call. The harness keeps its own handling of them: the plan reviewer of Plan-and-Execute is asked up to three times and a review that stays unreadable keeps the plan, and the reference reader of a plan takes whatever lines it finds. One reader failure of that harness is a run error and stays one: a plan whose dependency names a later step makes `plan_steps` raise outside the `try` of `make_plan`, and the run ends with the end `error`.

#### 4.11.2 The report and its way to the environment

The report is the malformed action of section 4.9, one action for every sender, with three fields that the sender fills: the kind (unreadable, unlisted tool, or arguments: kinds 1 to 3), where the step was caught (the layer or the harness), and what the reader read (the name and the reader's own words, kept for the log). The environment handles it as sections 4.3 and 4.4 say: one refused entry that holds the three fields, then the end with the reason `format_error`.

The driver already binds one entry of the episode around every runner, the `no_call` entry of a turn without a call (`idle_hook.py`, bound and built in `play_one_episode.py`). The report gets a second entry of the same kind beside it: on the AssetOpsBench rows through the meter of the task process, under the lock and with the store sync of `Meter.no_call`, and on the rig's own rows through `episode.call`. It is entered, stamped and charged by the clock as the `no_call` entry is, and it returns whether the episode ended. Outside a bound episode the entry does nothing, so the ports play AssetOpsBench's own scenarios (the surface `repro`) exactly as today.

#### 4.11.3 The two reference ports

ReActXen is not edited. Both ports run every ReAct agent through one `Runtime` and give it a `stop_when`, which the engine asks before every step and once after the round, before the review of the round. The engine itself records how each step ended: every agent of the ports is built with `log_structured_messages` on, and the record of a step holds a `state` and the action as read. The port gains one observer of steps on every run, at the supervisor, at each sub-agent and at each step agent (today the hook holds the agent only on a run with the MCP). At each ask the observer reads the record of the step that just ended and sends the report when the table below says so. The report ends the episode, the route stops, and the engine stops at that ask. Every model call of a port passes the check of the route (`text_completion_route.py`), which raises once the run is stopped, so no model call of the run follows a caught step, and Plan-and-Execute does not reach its summary.

| The engine's record of the step | What the port itself knows | Report |
| --- | --- | --- |
| `Invalid Action Decoding`, or `Invalid Action` with an empty action | nothing more is needed | unreadable (kind 1) |
| `Invalid Final Answer` | nothing more is needed | arguments (kind 3): a Finish without its answer |
| `Invalid Action` | the argument model of a tool refused the arguments in this step | arguments (kind 3) |
| `Invalid Action` | no tool was entered in this step, and the recorded action matches no tool of the agent under the engine's own comparison | unlisted tool (kind 2) |
| `Invalid Action` | no tool was entered in this step, and the action matches a tool | unreadable (kind 1): the argument text could not be unpacked or is no JSON object |
| `Invalid Action` | the recorded action holds one of the engine's own words (`ENGINE_WORDS` in `react_tool_adapter.py`), which the engine reads before it looks for a tool | none: a Self-Ask or an Agent-Ask whose answer was empty, and no call of a tool |
| `Invalid Action` | a tool was entered and took its arguments | none: the call was sent, and it raised or answered nothing |
| any other state | | none |

What the port knows comes from its own code. The one place where the argument model of a tool refuses (`OneLineRefusal._parse_input`) notes the refusal for the observer, and the same mixin notes that a tool was entered and that it took its arguments. The port's MCP tools and the supervisor's sub-agent tools carry the mixin already. The reference `JSONReader`, which the supervisor lists, gets it through a subclass in the port, with the reference file untouched. The port's argument model and its repairs of the engine's text forms stay as they are: a call that the port repairs and sends is the call that the reader read. The tools of the CausalDiagnosis MCP are tools of the row on the rows that list them, so a refused argument of such a tool is reported like any other.

#### 4.11.4 The CausalDiagnosis agent

Its reply is bound to a JSON schema written from a declared form: per kind of step and per field, the reader of the field and whether a reply must hold it (`plan/plan_schema.py`, `plan/reply_schema.py`). The reader's refusals divide by the declared form, as section 4.1 divides the refusals of the environment. A refusal of form is one of three:

- no JSON object decodes from the reply (kind 1);
- the kind of a step is no kind at all, or is a kind that the row does not serve, which the plan check refuses today (kind 2: the kind is the name under which this agent calls a tool, so a kind the row does not serve is what an unlisted tool is at the environment);
- a field that the form marks required is missing, or a value is not of the JSON type of its reader (kind 3).

Every other refusal is a refusal of rule and is handled as today: a value of the right type outside its range or set (a count below its least value, a blank text, a mode outside the listed modes, a probability outside its interval), more steps than the plan length, a finish that is not the last step, and every other reason of the plan check, among them a mode that the row does not serve. `PlanError` gains the kind of a refusal of form, set at every place in `plan/reply_parser.py` that raises it, `Refusal` and `Unusable` carry it, the plan check marks its one reason of form in the same way, and the controller sends the report when a refusal of form is among the reader's reasons for the reply. Where the reply or its first step is refused, the report takes the place of the `no_call` step of that turn. Where a later step is refused (`_cut_plan`), the steps before it run as the model wrote them, as today, and the report is sent when that turn ends, in place of the next planning turn, also when a surprise shortened the run of those steps. A reader that reads a reply without one of its optional fields refuses nothing, and nothing is reported.

#### 4.11.5 Order with the other steps

The report is sent before anything else is charged for the step: for an agent without a step limit of its own the observer runs before `ReactStepCharge` takes the `no_call` step of a step without a call, so an episode at its last step ends by `format_error` and not by the step cap. A step that the thinking clock ends before the report runs keeps the clock's reason (section 4.3).

#### 4.11.6 Two readers of arguments, one declaration

On the six rows an argument is read by the port's argument model, written from the listing of the row, or by the environment's check of section 4.2. Both follow the one declaration of section 4.2: `_advertised` writes the required flags of the listing from it, the port reads those flags, and the check reads the declaration itself. So the two readers agree on which argument may be missing, by construction and for every tool that is listed later. The wait is covered the same way once the bounded wait makes its timeout required. The CausalDiagnosis agent always sends the timeout of a wait and writes `evidence_ids` in code, and the reference `generate_work_order` has no `mode` parameter. One difference lies before the call and belongs to section 4.11.4: after the alignment change, the agent side of the contract gives the plan reader of the CausalDiagnosis agent a value for an argument that a step leaves out (for the wait the count 1), so a wait step without a count is read and not reported, while the same omission in a call of a reference design ends the episode. This is a choice of the design: the reply form of the CausalDiagnosis agent is declared, and the declared form decides what its reader refuses, so a value that the form gives an omitted argument is read and is no format error. The paper states it in the same words where it describes the reply form of the agent. Differential 2 of section 10 prints every value on which the two readers differ, and the list is read before the change ships. The values expected there are the repairs of the port alone.

Why section 4.11 takes this form:

- The report leaves the reference code and its behavior up to the caught step untouched: the engine answers the step as it always did, and the episode is over before that answer is used. Sending a refused call on to the environment instead (section 5) would run calls that the reference tools never ran.
- One action and one end reason for every sender keep sections 4.3 to 4.8 as they are: the verdict, the class and the tables read the end reason and need no case per sender.
- The same rule binds the CausalDiagnosis agent, whose reader also stands before the environment, so the comparison has one rule for three designs.
- The kinds are read from what each reader declares (the engine's record of a step, the argument model written from the listing, the form table of the plan), not from the wording of a feedback text, so another tool, asset or row needs no edit.

What the environment cannot check. A report is a statement of the harness. For the six rows the harnesses and the driver are part of this repository and the tests of section 10 bind them. An agent of a third party that connects over MCP is bound by sections 4.1 to 4.9 alone, and the paper says so (section 4.12).

### 4.12 How the paper reports the rule

1. The rule, stated once in the environment section as a declared rule of the environment: an episode ends as a failure at the first reply from which no well formed call of a listed tool can be read, with the three kinds of section 4.1. The same paragraph says where the rule is applied: by the environment to every call it receives, and, for an agent whose harness reads the reply before a call is sent, by the report of that harness, for all three designs alike.
2. Per row of the comparison, beside the success columns, the share of episodes that ended by a format error, split by where the step was caught (the environment, the harness) and by kind (unreadable, unlisted tool, arguments), read from the end reason and from the three fields of the refused entry, with the interval that the paper gives every rate.
3. The failure table with the class `malformed_call` checked first, so that every other class is read on the episodes that the rule did not end.
4. One sentence on what the fact columns hold for such an episode (section 4.7).
5. The limits. The rule is stricter than the practice of the agent benchmarks read, and the paragraph cites what section 4.1 cites. An end at a harness rests on a report of the driver that ran the agent, so an agent of a third party that connects over MCP is bound at the environment alone. In the two reference designs the agent that writes a call reads the tool descriptions and the examples and not the question that states the rule. The two reference designs write a call as free text and the CausalDiagnosis agent writes it under a schema bound reply, so the rule falls unequally on the designs, and the paper reports that as a property of the designs under a strict environment and not as a difference in diagnosis. The reader of the two reference designs is the one released with them, which the paper states together with the control run of point 6.
6. The control run (section 4.13). The same six rows are played on the same starts with the reports of the harnesses off and the rule holding at the environment alone, and the result is an appendix table that the paragraph of the rule cites. It shows the comparison without the part of the rule that rests on a harness. Leaving the reference reader as released is justified only together with this run, so the paper does not print the main table without it.

A reader of the main table must be able to tell a failure of form from a failure of diagnosis, per row and with numbers, and the split by place and kind gives that without a new metric.

### 4.13 The control run: the switch, its field of `run.json`, and the table it fills

Every name below is a working name that the builder may change in its one place.

#### 4.13.1 The switch

One flag of the driver's command line, `--no-harness-reports`, off by default (`command_line.py` of `CausalDiagnosis/experiments/episode_runners/run_episodes/`, beside `--no-diagnostics` and `--no-grade`). No preset, no field of the episode configuration and no option of an agent sets it. With the flag the driver binds no report entry around the runner, where it binds the `no_call` entry, and binds everything else as without it. Nothing else reads the flag. An unbound entry is the case that section 4.11.2 defines for a run outside an episode: the report entry answers that it is not bound, and each harness then takes the path of the base tree. The observer of the two ports sends nothing, the engine answers the caught step to the model as the reference code does, the run goes on, and on a row with the MCP `ReactStepCharge` takes the `no_call` step of a step without a call. The controller of the CausalDiagnosis agent takes the `no_call` step of a turn whose reply it could not use and plans again. So the control arm is today's behavior of each harness on top of the rule at the environment, and sections 4.1 to 4.10 hold in it unchanged.

#### 4.13.2 The field of `run.json`

One key at the top level, `harness_reports`, written by `run_meta` beside the other switches of the driver (as `grade_lookup` is written from `--no-grade`): true in a run of record, false in a control run. It is one key for the three agents, because the switch is the driver's. Five readers follow it:

1. Pooling. `pooling_rules.CONDITION_FIELDS` gains the key as a field that keeps rows apart, so a control run never pools with a run of record that shares its seeds (`condition_of` and its check). `episodes_of` of `episode_files.py` writes the field onto every episode as it writes the other conditions.
2. The main level. `episode_selection.MAIN_LEVELS` gains the key at the value of a run of record. `at_main_levels` then keeps a control run out of every hypothesis table and every table of pairs, as it keeps out the runs of En7 and En9, which play the preset of the main table too. In the tables that print one row per condition a control line is a row of its own with its value in the new column, like every other arm.
3. A `run.json` without the key. It was written before the rule existed and played neither arm. Its field reads as the value of a run of record, by the default in `episodes_of` and by an entry of `pooling_rules.ABSENT`, so stored run folders and the fixtures of the table tests load as they do today. The default claims nothing about the old run: results before and after the rule are not compared (risk 8), and all six rows are rerun on one tree.
4. The stored tables and the pages. The pages of the paper select their rows by the same main level: `result_sheet.py` calls `at_main_settings` on the rows of the table files that `write_pages` reads, and `at_main_settings` reads a field that a row lacks as the empty string. A table file written before this change has no column `harness_reports`, so on the new tree none of its rows would be at the main level. The tables are therefore written again by the aggregate on the new tree before any page is built from them, the stored ones of `CausalDiagnosis/results/tables` and the results index included. `result_sheet.py` needs no edit. A test that builds an episode or a row by hand without the new field and hands it to a selector of the main level goes to the checks patch.
5. The leaderboard. `leaderboard.classify` gives the slot of the main table to a run whose settings of `FACTORS` all stand at the level of its preset, and the page shows the latest run of a slot (`latest_per_slot`). The switch is no setting of `FACTORS`, so without a change a control run would take the slot of the run of record of its row. `classify` therefore leaves a control run out, as it leaves out the runs of the healthy control and of a trained agent, and the page names it among the runs left out (`left_out`) with the table that reports it. A row of `RUNS.csv` without the column reads as a run of record. A run in progress has no `run.json` yet, and `runs_in_progress` builds its row from the record of its ledger, so the builder checks that the driver writes the flag into that record, adds it if it does not, and reads it there.

#### 4.13.3 The lines

One line per row of `design.AGENT_ROWS` on `design.AGENTS_PRESET`, each the line of the main table with the flag: `run_line(design.AGENTS_PRESET, row, switch)` in `run_lines.py`. The companion is registered where the existing ones are: an entry `format_control` of `experiment_tables.COMPANIONS` with its words, and its switch in `run_lines.COMPANION_SWITCHES`. The lines form a part of their own, which `grid_files.files` appends after every existing part of `grid_agents.txt`, so that no earlier line of the grid changes its place. They play the starts, the replicates and the seeds of the main table lines, so each control episode pairs with the episode of record of the same row, start and seed.

#### 4.13.4 The table

One appendix table, `FORMAT_CONTROL`, declared in `table_declarations.py` as the healthy control is, and built from the runs of the six rows on `AGENTS_PRESET` in both arms. One row per row of the comparison. Its columns are, for the control arm, the registered episodes and the measures that `AGENTS` prints for a row; for each arm, the share of episodes that ended by `format_error`, which in the control arm are ends at the environment alone; and the paired difference of pass and of Top-1 between the arm of record and the control arm, matched on start, seed and replicate, with the interval that the paper gives every paired difference. It holds no test. `registered_analysis.json` gains three entries of kinds that exist: under `descriptive` the words of the table, with no test; under `companions` the lines; and under `tables` the name mapped to the descriptive entry, as the healthy control has them. The paper gets one appendix table beside the table of the healthy control, which the paragraph of the rule cites.

#### 4.13.5 A control run is a run of record

`start_check.registration` lists the reasons why a run is not of record, and the flag adds none: a control line is a line of the grid on a registered preset and start set. The code identity of a run does not depend on the flag. Both arms play one tree, one question and one listing, and differ in `harness_reports` alone.

#### 4.13.6 The question in the control arm

The limits paragraph of the briefing states the rule in the same words in both arms. In the control arm a harness does not report, so an agent is told of an end that its harness does not bring about, and only a malformed call that reaches the environment ends its episode. The text stays one text on purpose: a control run that changed the question as well would vary two things.

Why. Binding no entry is the least mechanism: section 4.11.2 already makes an unbound entry do nothing and property 13 tests that path, so the control arm adds no second path to any harness. A row field with a main level is how the grid already keeps an arm that plays the main preset out of the registered tests, so no selector is written for this run alone. A descriptive companion with paired differences and no test follows the healthy control and the table `SYSTEM_CONTRAST`.

## 5. The alternative that section 4.11 did not take

Under this alternative the port's tools stop raising on a refused argument model for a tool of the environment. They send the call as the model wrote it, and the environment judges it under sections 4.1 to 4.4. It gives one reader of arguments on every row. It was not taken for three reasons. It runs calls that the port refuses today. A repaired call is no longer the call the model wrote, so the repairs of text arguments would need a rule of their own. And the rule names the errors that the wrappers catch, which the report reads directly. The argument unpacking failure of ReActXen could not be sent this way in any case: the engine raises it in its own reader of the key=value form before it calls a tool, so the port never sees the call.

## 6. Design, part B: `summarize_changes_since` and the examples

### 6.1 The example and the description

The example of the tool in `TASK_TOOLS` and the sentence of its description that states the legal range are designed on [tool-use-audit.md](tool-use-audit.md), sections 4.1 and 4.2. The call is `cycle=0`, the start of the episode, the one value that every row accepts at every time. The observation holds the keys of the tool's answer with the values of the start of an episode, which is a true answer on a row with a clock and on a row without one. The example names no level, no combination and no component. On a row without a clock the description adds that no clock runs, so the current cycle stays 0.

### 6.2 The refusal states the bound

The range refusal of `summarize_changes_since` says the current cycle, for example "cycle must be between 0 and the current cycle, 0", as [tool-use-audit.md](tool-use-audit.md), section 4.4, designs it. The type half of the old reason becomes the format error of part A.

A refusal that a model can act on is the purpose of a tool execution error in the MCP revision of 2025-11-25: such errors "contain actionable feedback that language models can use to self-correct and retry with adjusted parameters". The current cycle is public on every row: the rig's envelope carries `time` in every answer, the receipt of the rows with a clock carries the cycle, and on a row without a clock it is 0 throughout. Under part A a future cycle stays a rule refusal and ends nothing.

### 6.3 The listing stays

`summarize_changes_since` stays listed from the base row on the rows with the CausalDiagnosis MCP. The rig's action server lists all twelve tools on every preset, and on a row without a clock the tool still reports the work orders that closed. With the example, the description and the refusal the model is told the one valid value there.

### 6.4 The example of `generate_work_order` shows `aob_source` as a JSON object

The one example of the tool in `in_context_examples.py`, which is written for this port, gains the argument `aob_source` written as a JSON object inside the key=value form of the other examples. The port already reads a text that is a JSON object as the object (`_object_from_text` in `react_tool_adapter.py`). The briefing asks for the object, and the example shows the call without it. Under section 4.11 a step that the port refuses ends the episode, so the texts that make a caught step less likely are part of this change.

### 6.5 Where part B lands

Every example lands with the change that rebuilds the examples of the reference designs from development starts, on its tree, as a patch of its own, so that the identity of the runs moves once. Property 8 of section 10 plays every example through every reader of its row, and that test is what approves the texts.

## 7. Design, part C: the two answer tools state their legal values

### 7.1 The description lists the legal values and names their source

`submit_diagnosis` gains one clause that lists, for each component in declared order, the levels that the episode accepts, and says that they are the condition levels of the asset profile. `declare_insufficient_evidence` gains one clause that lists the sensor groups that the episode accepts, says that they are the sensor groups of the asset profile, and says that the number of cycles is positive. Rendered for the bundled asset, as an illustration and not as a text to type: "one condition level for each of the four components, each one of the levels that the asset profile lists for it (cooler: 3, 20 or 100; valve: 73, 80, 90 or 100; pump: 0, 1 or 2; accumulator: 90, 100, 115 or 130)" and "name the reading that would (one of the sensor groups of the asset profile, tier1, tier2 or tier3, and a positive number of cycles)". The builder owns the exact wording.

Why the values and not the source alone. The sub-agent that writes the call holds this text, its examples and its caller's request, and not the question (3.7). Anthropic's guidance on writing tools for agents asks the author to make implicit context explicit and to describe the expected inputs clearly. The tree already does it for the components in three descriptions of the action server and for the sensor groups in `get_episode_evidence` of the CausalDiagnosis MCP.

### 7.2 The rule that writes the clause

The values come from the object that the environment checks. With the configuration of an episode the levels are `config.levels[c]` for each `c` of `config.components` and the groups are the keys of `config.sensor_groups`, both in declared order. Without a configuration, as for a listing before any episode, they are `profile.levels` and the keys of `profile.observation_kinds`, the tables from which a configuration is built, in the way the other clauses of `descriptions` stand without one. The word for the cycles is "positive", the word of the refusal, so no number is typed. Each list is written by `listed(..., "or")`, the helper that already writes the component names. The levels of one component are rendered by one function that the level line of the question also calls, so the question and the description cannot list different levels.

A value comes from its source. The source of "legal" is the check in `env.py`, which reads the configuration, and `EpisodeConfig` accepts tables that differ from the asset file's, so a text that read the asset file in every case could disagree with the check on such a configuration. The two assets of the tree, `CausalDiagnosis/datasets/hyd_1/asset.json` and `CausalDiagnosis/datasets/tests/tiny_asset.json`, share no component name and no group name, so the second proves the rule on another asset.

### 7.3 The schema changes in one place, the required flags of the declared parameters

No `enum` and no description per parameter is added, no property is added or removed, and no type changes. One thing changes in the listed input schemas: a tool that declares a parameter as possibly empty (section 4.2) no longer names it in `required`. On the six rows that is `evidence_ids` of the two answer tools, on every row, with and without the MCP. `tool_contract.json` gains the declaration of section 4.2 and keeps every other byte.

Part A draws the line of a format error at what the schema declares: names, types and required flags. A value set in the schema would move the line. The engine of both reference designs prints the argument names and the tool description and no property schema, so a model of those designs learns from the description alone that an argument may be left out, and the clause of section 7.7 goes with the flag.

### 7.4 The rows

One text on every row and on both surfaces, which is what the one function gives with no new branch. The two tools are the answer tools of the environment and every row lists them, while the MCP is what the comparison varies: a text of a shared tool that is clearer only on the rows with the MCP would add a difference between the two rows that the MCP does not cause. For each preset the two texts on the row without the MCP equal those on the row with it, and both hold the clause.

### 7.5 The two refusals

The answer to a diagnosis refused for a level names the component and its levels, and the answer to a declaration refused for the reading names the sensor groups, both from the rule of section 7.2. The log keeps today's constant reason. `_refuse` gains one optional argument, the text that the answer shows. The log entry still takes the constant under `reason`, and the envelope takes the constant followed by the values under `refused`. Both surfaces then show the values with no further change: the action server prints the envelope, and the metering layer passes the refusal of the step into its answer and into its call entry, as it does for an order at a wrong site. The constant stays in the log because one reader counts refused diagnoses by the whole reason (`harness_rule.py`).

Part A keeps the episode going after a rule refusal so that the agent can correct the call, and a refusal that names no value gives it nothing to correct with.

### 7.6 What part C leaves alone

The examples, the texts of the question, the description of `read_sensors` (which the AssetOpsBench rows do not list), and every text of a reference tool.

### 7.7 The clause for a parameter that may be empty

The description of every tool that declares a parameter as possibly empty (section 4.2) says so in one clause per parameter, written by one function from the declaration and the declared type of the parameter. For a string of identifiers the clause says how the parameter is written and that it is left out or sent as the empty string when there is nothing to name. Rendered for `evidence_ids`, as an illustration: "evidence_ids, a comma separated string of the identifiers behind the answer, which is left out or sent as an empty string when there is none". On the six rows the clause stands in the descriptions of `submit_diagnosis` and `declare_insufficient_evidence`, where it takes the place of the words "(possibly empty)" that only the first of the two holds today. On the rig's action server it also stands in `create_work_order` and `get_failure_modes`. Where a description says today in its own words what the empty value means (no prediction, all components), those words stay, and the clause adds that the parameter may be left out.

In the two reference designs the description is the one text that the model which writes the call reads. One function over the declaration keeps the two answer tools from drifting apart, as they have today.

## 8. Edge cases

The rule at the environment:

1. The thinking time ends the episode before the action runs. The end reason is the clock's (`horizon` or `failure`), the call is logged as today and is not judged, and the class `malformed_call` does not apply.
2. A format error in the last step of the cap, or in a call that the budget would refuse. The reason is `format_error`, since the check runs before the handler and before the cap test.
3. A call after the end, of any form. Unchanged: it is answered with `EPISODE_OVER`, is no step and is not judged.
4. A malformed finish on an episode that is otherwise a pass. It ends by `format_error` and fails by the gate of section 4.7. On a row without a clock the open visit settles as at every end. On a row with a clock the open orders are not run to their close, as at the step cap, since only an accepted finish does that.
5. A correct declaration followed by a format error. The declaration keeps its facts, and `abstention_correct` and the credit go by the gate.
6. A diagnosis with a mistyped level sent after a write. Today the write lock answers first. After the change it is a format error, by section 4.3.
7. A missing or empty mode of an order: accepted as the standard mode, now by the declaration of section 4.2. A wait without a timeout, with an empty one or with a value that writes no integer is a format error once the bounded wait has made the timeout required. A timeout of zero or below is that design's rule refusal and takes one step.
8. "3", 3.0 and "3.0" for an integer are accepted as today. A boolean, 2.5, "two", "" and null are format errors.
9. An argument name that the tool does not declare is ignored as today. On the servers this rests on FastMCP's argument model, which a red test confirms.
10. `evidence_ids` on a server is a string split at commas. A missing one, or null, is read as the empty list and accepted, as an empty string is. A value of another type fails the list test, a format error.
11. A step without a call (`no_call`) is no tool call and has a handler, so it is never a format error. A harness sends the malformed action, and not `no_call`, for a step that its reader refused for its form, and `no_call` for every other step without a call, as today.
12. The actions that the metering layer builds itself (`read_recorded`, `aob_read`). Their arguments come from the layer, after `_validated`, so their refusals stay rule refusals.
13. A call of the CausalDiagnosis MCP with a malformed argument. On the reference rows the port's argument model reads the call first, so it is reported like that of any tool of the row. A call that passes the port and that the MCP server answers with an error of its own is a refusal of that server and no step of the environment, charged as a `no_call` as today.
14. A call that a reference tool's own function answers with an error: a free read as today (section 4.9).
15. A non-dict action passed to `env.step` directly is still a `TypeError`: it is a bug of the caller, and every wrapper and server passes a dict.
16. An OpenEnv dict without a tool name is a format error (section 4.6). An object of another class is a bug of the caller and raises as today.
17. Stored logs and tables. An old log has no `format_error` end, so its verdict changes in one field only, the class of an episode with three or more refusals. Stored tables keep the old class column until they are written again.
18. The replay check. A stored episode that holds a type refusal followed by more steps cannot be replayed step for step on the new tree. The replay check refuses to compare across the change by the commit of the run record, and differential 1 lists the difference.
19. The reference policies never end by `format_error`, on any preset and development start, which a test asserts.
20. Training. The reward of such an episode is that of a failure with its cost and delay terms. The filters of the training data read `good`, which is false.
21. The viewer. `END_WORDS` holds one entry per reason and needs the new one.
22. The stub engine of the layer's tests (`engine_stub.py`) mirrors `_unknown` and must mirror the end.

The rule at the harnesses:

23. Several calls in one reply of a ReAct step (one Action and several inputs). The engine reads everything before the last label as the name and finds no tool, so the step is reported as an unlisted tool.
24. A reply cut at the cap is judged by what the reader read: a cut Finish with an answer is a Finish, a cut call whose rest still reads as a call is that call, and a rest that the reader cannot use is reported under its kind. The cut stays on record apart (`finish_reason`, `cut_replies`).
25. A Finish without an answer is reported (arguments). A Finish with an answer never is.
26. A bracketed list in the key=value form. The engine fails while it unpacks the text, no tool is entered, and the step is reported as unreadable.
27. A tool that raises after it took its arguments (the transport, the deadline, a failure of the reference function), or that answers nothing. The engine records the step as invalid, the port knows that the call was sent, and nothing is reported.
28. The engine's loop check overwrites the state of a step at the third identical action. A step that is reported is reported at the first ask after it, before a repetition can form, and property 11 pins it.
29. A step of a sub-agent is caught inside a call of the supervisor. The sub-agent stops at its ask, the supervisor's tool returns, and the supervisor stops at its own next ask. One report is sent: every later ask finds the episode over.
30. A run without a bound episode (the surface `repro`, a test of a port alone). No entry is bound, nothing is reported, and the engine answers the step as the reference code does.
31. A caught step that is the last step of a round is reported at the ask after the round, before the review of the round.
32. A report that arrives when the episode is already over is answered as a call after the end and is no step, as the `no_call` entry is.
33. A plan of the CausalDiagnosis agent in which a finish is followed by a step that does not parse holds a refusal of rule and one of form, and it is reported, since a refusal of form is among the reader's reasons. The same holds for a plan that the plan check refuses and whose reader also refused the form of a step.
34. A planning or review reply of Plan-and-Execute that cannot be read, and the differential of the CausalDiagnosis agent, are outside the rule (section 4.11.1).
35. A run error of a harness (a plan whose dependency names a later step, a crash) is no format error: the run ends with the end `error` as today.
36. An agent of a third party over MCP is bound by sections 4.1 to 4.9 alone.
37. The thinking clock ends the episode at the entry of a report. The end reason is the clock's, as in case 1.

The declaration and the control run:

38. A missing `prediction_id` of an order or a missing `component` of `get_failure_modes` on the rig's action server is read as the empty string. A value of another type is a format error.
39. A tool added later with a parameter that may be empty needs one entry of the declaration. The listing, the check, the reading and the clause follow, and properties 20 and 21 run over it without an edit.
40. An explicit empty value for a parameter that is not declared, such as an empty summary of a finish, is judged as today by the handler: the declaration says which parameter may be missing and changes no test of a value.
41. A tool whose parameters are all declared as possibly empty (`get_failure_modes` on the rig's action server) has an empty `required` list, and a call without arguments is the call with the empty string.
42. A reply of a reference design that writes `evidence_ids=` with nothing after it. The reference reader drops the name, the port's field may be absent, and the call is accepted with the empty list.
43. A control run: a caught step ends nothing, and the harness goes on as on the base tree. A malformed call that reaches the environment ends the episode in this arm too.
44. A development run started with the flag outside the grid holds `harness_reports` false, and the pooling rules keep it apart from every run of record.
45. A `run.json` written before the key existed reads as a run of record of its own tree.
46. A run of the reproduction surface or a test of a port alone, with or without the flag: no entry is bound in either case, so the flag changes nothing there.

The legal values:

47. A listing before any episode has no configuration. The values are the asset file's, which are those of a configuration on the default tables, so the two texts agree.
48. A configuration with its own levels or groups. The text follows the configuration, as the check does.
49. A component with two levels, the least that the validation allows, and an asset with one sensor group. `listed` writes "a or b" and a single name, and the clause must read right for one item.
50. Many components or levels. The text grows with the declaration and is not cut.
51. A group name that holds a comma or the word "or". The validation asks only for a non-empty string. The clause prints the name as declared. No asset in the tree has such a name, and part C adds no rule for it.
52. The text depends on the asset and the configuration alone. It is the same for every start and seed, so it can show no combination of any start.
53. A level sent as text ("100") or as 100.0 is read by its value and stays accepted. The clause lists the values and says nothing of their spelling.
54. A call of an answer tool without `evidence_ids` is accepted and stored with the empty list. The provenance check tests only the identifiers that were cited (`episode_checks.py` of the verifier), so such an answer is scored like one with an empty list.
55. Run records of an older tree. Their listing hashes differ from the new tree's, so the replay check holds for a record on its own tree alone, as after every change of a listed text.
56. A preset where levels change during the episode. The legal set does not change, so the text of part C stays true to the end.

## 9. Change list

Each step is three patches in this order: the new tests (red on the base), the code, and a checks patch of its own for every edit of an existing assertion. The code patch touches no test that exists on the base.

### 9.1 The build order

The whole design is one change of the run identity, built in the release after the next. Part B and part C change listings and texts, the declaration lands with the legal values, and the wait under the rule needs the bounded wait first. The format check reads the declaration and the shape of the wait, so the rule cannot run before them without ending episodes that the settled answers keep going. Until the change lands, runs play without the rule and with today's class of repeated malformed calls.

| Step | What is built | Parts | Starts after |
| --- | --- | --- | --- |
| 0 | The base: the builder's clone at the tree with the bounded wait and the rebuilt examples, its hash recorded. The baselines of the differentials are captured on it: the listings of every preset on both surfaces (differential 3), the questions (differential 4), the development logs and run folders of property 2 and differential 1, and the label tables of differential 6. | section 10 | the bounded wait, the time tools on every row with a clock, the rebuilt examples |
| 1 | The declaration and the pure module: `may_be_empty` in the contract with its accessor, and `call_format.py` with the declared shape of every action type, the check, and the reading of a missing declared parameter. No behavior changes yet. | 4.1, 4.2 | step 0 |
| 2 | The declaration at the listing and at the environment: `_advertised` writes `required` from the declaration, and `env.step` applies the reading. With it the texts that edit the same function: the legal values (section 7.1, section 7.2), the clause (section 7.7) and the two refusals (section 7.5). | 4.2, part C | step 1 |
| 3 | Part B: the example of `summarize_changes_since`, its description, its range refusal and the coverage test, and the example of `generate_work_order`. Then property 8: every example passes every reader of its row. | part B | step 2 |
| 4 | The rule at the environment: the check in `env.step` and the end, the verdict gate, the class, the sentence of the briefing, the two wrappers, the two servers, the phrase of the answer and its readers, the words of the viewer, the docs. | sections 4.3 to 4.10 | step 3 |
| 5 | The reports of the harnesses: the bound entry and its two surfaces, the observer of the two ports, the reader of the CausalDiagnosis agent, the counts by place and kind, the readers of the `no_call` entry. | 4.11 | step 4 |
| 6 | The control run: the flag, the key of `run.json`, pooling and the main level, the appended part of the grid, the table and its registered entries. | 4.13 | step 5 |
| 7 | The whole change on one tree: differentials 1 to 6, end-to-end runs 1 to 4, and the full suite once. | sections 10 and 11 | step 6 |
| After the release | The first development round with a served model: end-to-end run 5, a report and no gate. | section 10 | a served model |

Step 3 stands before steps 4 and 5 because under section 4.11 an example that fails a reader would teach a call that ends the episode. Step 2 stands before step 4 because the check reads the declaration. Step 5 builds on what the bounded wait leaves in the two ports: every ReAct agent of a run is asked before each step through one callable, and the observer of section 4.11.3 is added as the first act of that callable, before the charge of the step (section 4.11.5). No second hook is added. The builder takes the list of files that the next release changes from `git diff --stat` between this page's commit and its own base, and finds every place by symbol.

### 9.2 The files, by part

Paths are under `CausalDiagnosis`. A file marked new does not exist on the base.

The rule at the environment:

| File | Change |
| --- | --- |
| `environment/Causal_Diagnosis_Environment/call_format.py` (new) | The one definition of sections 4.1 and 4.2: the declared shape of every action type, the pure check, and the reading of a missing parameter that the contract declares as possibly empty. No state, no asset name, no parameter name. Step 1. |
| `environment/Causal_Diagnosis_Environment/tool_contract.json` | The declaration `may_be_empty` on the entries of the table of section 4.2. Nothing for the wait. Step 1. |
| `environment/Causal_Diagnosis_Environment/tool_contract.py` | The new key joins the key check of the contract, and one accessor returns the declared parameters of a tool. Step 1. |
| `mcp_servers/Environment_Actions_MCP/main.py` | Step 2: `_advertised` writes `required` from the declaration (section 7.3), and the module docstring and the docstring of `_advertised`, which say that every parameter is required, are brought in line. `evidence_list` and `action_of` stay. Step 4: a name that is no tool of the server reaches `env.step` (section 4.9). |
| `environment/Causal_Diagnosis_Environment/env.py` | Step 2: `step` applies the reading of a missing declared parameter before the handler, and the action is logged as sent. Step 4: `step` runs the check before the handler and ends the episode (section 4.3, section 4.4), `_unknown` ends it, the reason phrase and the malformed action are defined beside `UNLISTED_ACTION`, and the module docstring is brought in line. |
| `environment/Causal_Diagnosis_Environment/gymnasium_wrapper.py` | The docstring of `parse_action`. The flags need no edit. |
| `environment/Causal_Diagnosis_Environment/openenv_wrapper.py` | `step` turns a dict that is no action into the malformed action. |
| `environment/Causal_Diagnosis_Environment/verifier/verdict.py` | The gate of section 4.7. |
| `environment/Causal_Diagnosis_Environment/verifier/failure_class.py`, `verifier/__init__.py` | Section 4.8: the class, its place, the constant and its export removed. |
| `environment/Causal_Diagnosis_Environment/briefing.py` | The ends and the last sentence of `_limits_paragraph`. The AssetOpsBench briefing imports this function, so one edit covers both. |
| `frameworks/AssetOpsBench/tool_servers/metering_layer.py` | The call path sends the malformed action for a reference tool whose arguments `_validated` refuses (section 4.9). |
| `frameworks/AssetOpsBench/tool_servers/metering_receipts.py`, `agents/utils/tool_answers.py` | The phrase of section 4.5 and the fourth clause of `ended`. |
| `agents/Causal_Diagnosis_Agent/controller.py`, and the same reader in `agents/Causal_Diagnosis_Agent_next` if it has one | The end reason read from the phrase. |
| `episode_viewer/walkthrough/part_plain_words.py` | The plain words of the new reason. |
| `CausalDiagnosis/docs/environment.md`, `CausalDiagnosis/docs/metrics.md`, `CausalDiagnosis/docs/environment-actions-mcp.md` | The rule, the kind of every reason in the reason table, the class. |

Tests of the rule at the environment:

| File | Change |
| --- | --- |
| `environment/Causal_Diagnosis_Environment/tests/test_call_format.py` (new) | Properties 1, 5 and 21, and the definition of an integer, a string, an evidence list and a missing value. |
| `environment/Causal_Diagnosis_Environment/tests/test_format_error_end.py` (new) | Properties 2, 3, 4, 6 and 7, edge cases 1 to 8, 10, 15, 16 and 38 to 41, the briefing sentence, and the wait under the rule. |
| `frameworks/AssetOpsBench/tool_servers/tests/test_format_error_rows.py` (new) | Sections 4.5 and 4.9 on every ladder preset through the metering layer and the action server, edge cases 12 to 14. |
| `experiments/episode_runners/tests/` (one new test) | End-to-end run 2 through the driver with the scripted stand-ins of `test_port_rows.py`. |
| Checks patch | The existing assertions that pin today's refusals, reasons, classes and required lists in the tests of the environment, the verifier, the two wrappers, the action server, the task server, the transcript, the recorded engine, the engine stub and the meta agent, and the assertions of the bounded wait that pin a wait with a missing, null, empty, fractional, text or boolean timeout as a refusal of one step, which now expect the end by `format_error`. The builder's red run on the new tree gives the exact set, and a failing existing test outside it stops the work. |

The reports of the harnesses:

| File | Change |
| --- | --- |
| `environment/Causal_Diagnosis_Environment/env.py` | The malformed action carries the kind, the place and what was read, and the refused entry keeps the three (section 4.11.2). |
| `agents/utils/idle_hook.py` | The second bound entry, the report, beside `no_call`. When no entry is bound it answers so, and each caller takes the path of the base tree. This one answer serves a run outside an episode (section 4.11.2) and the control run (section 4.13.1). |
| `experiments/episode_runners/run_episodes/play_one_episode.py` | Builds the entry on both surfaces and binds it, with the stamped variant that `no_call_at` has. |
| `frameworks/AssetOpsBench/tool_servers/metering_layer.py` | The meter's entry for a report: under the lock, with the store sync, answered as a call after the end when the episode is over. |
| `frameworks/AssetOpsBench/agents/Agent_As_Tool_Paper/react_tool_adapter.py` | The mixin notes that a tool was entered, that it took its arguments, and that its argument model refused them. |
| `frameworks/AssetOpsBench/agents/Agent_As_Tool_Paper/agent_builders.py` | The reference `JSONReader` through a subclass that carries the mixin. |
| `frameworks/AssetOpsBench/agents/Agent_As_Tool_Paper/sub_agent_runtime.py` | The observer of steps on every run, at the supervisor and at each sub-agent, with the table of section 4.11.3, before the charge of a step. |
| `frameworks/AssetOpsBench/agents/Plan_Execute_Paper/runner.py` | The step agents get the observer on every run. |
| `agents/Causal_Diagnosis_Agent/plan/plan_schema.py`, `plan/reply_parser.py`, `plan/plan_check.py` | The kind of a refusal of form on `PlanError`, `Refusal` and `Unusable` (section 4.11.4). |
| `agents/Causal_Diagnosis_Agent/controller.py` | The report in place of the `no_call` step, or at the end of the turn of a cut plan. |
| `experiments/episode_runners/run_episodes/harness_rule.py` | The counts of an episode by place and kind, for section 4.12. |
| The readers that know the `no_call` entry by name: `experiments/run_verification/replay_check/episode_replay.py`, `experiments/episode_runners/run_episodes/episode_scoring.py`, `evaluation/metrics/mcp_metrics.py`, `episode_viewer/explorer/data.py`, `episode_viewer/walkthrough/episode_files.py`, `performance/stage_profile.py` | Each is read for how it treats an entry that is no tool of a server. The replay check feeds a stored report through the new entry as it feeds a stored `no_call`. |
| `CausalDiagnosis/docs/environment.md`, `CausalDiagnosis/docs/metrics.md`, and the notes of the two ports on what differs from the reference code | The rule at a harness. |

Tests of the reports: `frameworks/AssetOpsBench/agents/Agent_As_Tool_Paper/tests/test_format_error_reports.py` (new) holds properties 9, 10, 11 and 13 with the scripted endpoint, one case per row of the table of section 4.11.3, at the supervisor and at a sub-agent, with and without the MCP. One new test of `frameworks/AssetOpsBench/agents/Plan_Execute_Paper/tests` shows that a step agent reports and that a planning or review reply that cannot be read does not. `agents/Causal_Diagnosis_Agent/tests/test_reply_form.py` (new) holds property 12, generated from the form tables. The test of end-to-end run 2 covers the three agents through the driver. The checks patch holds the existing assertions that pin a retry after a caught step through the driver and those that pin the `no_call` step of a turn whose reply did not parse.

The control run:

| File | Change |
| --- | --- |
| `experiments/episode_runners/run_episodes/command_line.py` | The flag `--no-harness-reports`, off by default. |
| `experiments/episode_runners/run_episodes/play_one_episode.py` | With the flag no report entry is bound. The `no_call` entry is bound as always. |
| `experiments/episode_runners/run_episodes/run_record.py` | The key `harness_reports` at the top level of `run.json`, written by `run_meta`. |
| `evaluation/result_tables/pooling_rules.py` | The key in `CONDITION_FIELDS`, and its value of a run of record in `ABSENT`. |
| `evaluation/result_tables/tables_from_runs/episode_files.py` | `episodes_of` writes the field onto every episode, with the value of a run of record for a `run.json` without the key. |
| `evaluation/result_tables/tables_from_runs/episode_selection.py` | The key in `MAIN_LEVELS` at the value of a run of record. |
| `evaluation/result_tables/leaderboard.py` | `classify` gives a control run no slot, `left_out` names it with the table that reports it, and `runs_in_progress` reads the flag from the ledger record. |
| `evaluation/result_tables/paper_tables/result_sheet.py` | No edit. The builder runs it on tables written on the new tree (section 4.13.2). |
| `results/tables`, `results/INDEX.json` and the pages of `results` | Written again by their own commands on the tree of step 7, last. Every table with one row per condition gains the column. |
| `experiments/table_definitions/experiment_tables.py` | The entry `format_control` of `COMPANIONS` with its words. |
| `experiments/cluster_runs/run_lines.py` | The switch in `COMPANION_SWITCHES`, and one part of its own with one line per row of `design.AGENT_ROWS` on `design.AGENTS_PRESET`. |
| `experiments/cluster_runs/grid_files.py` | The part is appended after every existing part of `grid_agents.txt`, and the header of the file and its episode count name it. |
| `experiments/cluster_runs/pending_grid_lines.py` | The fields of a finished run of a line (`expected`) hold `harness_reports`, so that a run of the main table never stands for a control line, nor the reverse. |
| `cluster_jobs/grids/grid_agents.txt` | Written again by `python -m CausalDiagnosis.experiments.cluster_runs.grid_job_lists write`, never by hand. |
| `evaluation/result_tables/tables_from_runs/table_declarations.py`, `agent_descriptive_tables.py` | The table `FORMAT_CONTROL` and its builder (section 4.13.4). |
| `experiments/table_definitions/registered_analysis.json` | The three entries of section 4.13.4. The file is bound by the analysis list of the run identity, so its change lands with the identity change of this release. |
| `results/README.md` and the docs that list the columns of a row or the parts of the grid | The new column and the new part. |

Tests of the control run: the test of end-to-end run 2 extended with end-to-end run 3 and property 14; new tests beside `test_registered_analysis.py` and `test_registered_tables.py` and in `evaluation/result_tables` for property 22, on a fixture root with both arms, the pages and the leaderboard page included; new tests beside `test_grid_parts.py` and `test_pending_grid_lines.py` for property 23. The checks patch holds the assertions that pin the column list of a row, the number of lines or parts of `grid_agents.txt`, the registered entries, and the tests that hand a selector of the main level an episode or a row built by hand without the new field.

Part B and part C:

| File | Change |
| --- | --- |
| `frameworks/AssetOpsBench/agents/Agent_As_Tool_Paper/in_context_examples.py` | The example of `summarize_changes_since` in `TASK_TOOLS` and the `aob_source` object in the example of `generate_work_order`, on the tree of the rebuilt examples. |
| `mcp_servers/Environment_Actions_MCP/main.py` | `descriptions`: the range of `summarize_changes_since`, the two clauses of section 7.1, one small function that returns the levels and the groups from the configuration or the profile, and the one function of section 7.7. The header sentence that names where the legal values stand names the two descriptions as a third place. |
| `environment/Causal_Diagnosis_Environment/briefing.py` | The renderer of the levels of one component, called by `level_line` and by `descriptions`. The text of every question keeps its bytes (differential 4). |
| `environment/Causal_Diagnosis_Environment/env.py` | The range reason of `summarize_changes_since` with the current cycle, and the two answers of section 7.5 with the values while the log keeps the constants. |
| `CausalDiagnosis/docs/environment-actions-mcp.md`, `CausalDiagnosis/docs/README.md`, `CausalDiagnosis/docs/environment.md` | The rows of the two tools say that the description lists the legal values of the asset, the sentence that every parameter is required names the exception, and the two rows of the table of reasons. |
| `frameworks/AssetOpsBench/agents/Agent_As_Tool_Paper/tests/test_in_context_examples.py` | The coverage test and the test of property 8, red on the base. In the checks patch, the call list taken from the listing. |
| `mcp_servers/Environment_Actions_MCP/tests/test_server.py`, `frameworks/AssetOpsBench/tool_servers/tests/test_task_server.py` | Properties 15 to 20. |
| Checks patch | The assertions that compare an answer with a constant reason, the three assertions that hold every property of a tool required (in `test_server.py` and `CausalDiagnosis/datasets/tests/test_tiny_asset.py`), and every assertion that pins the refusal of a call without `evidence_ids`. |

The three recorded listings that the tests of the next agent read (`agents/Causal_Diagnosis_Agent_next/tests/data`) were taken once from the servers and are compared with no live listing, so they keep working with the old texts. No test pins a listing hash: each computes it from the live listing.

Not in this change: the paper, whose tool table caption, failure class table and result rows go to the paper with what sections 4.12 and 4.13 add; the stored tables, which keep the old class column until their own task writes them again; the row of the wait in `tool_contract.json`, which belongs to the bounded wait; and the alternative of section 5.

## 10. Verification design

No test start sets or tunes anything: every check plays development starts (the default of the gym) or the synthetic asset of the fixtures, and the design holds no threshold to tune. The rule's only number is "one".

Cheap checks first: `python -m compileall -q` on the changed files, then `python -c "from CausalDiagnosis.environment.Causal_Diagnosis_Environment import tool_contract as c; [c.load_contract(a) for a in (None, 'hyd_1')]"`, then the new tests of the step, then the suites of the changed packages.

End to end, on the path that ships:

- End-to-end run 1, the rule at the two servers. An episode on a development start is played through the action server as a process (the path of `policy_through_tools.py`) and through the metering layer with the reference servers and the task server (the path of `memory_engine_episode` in the layer's tests), on every preset of `layers.LADDER`. One malformed call of each kind is sent after two accepted calls: an unlisted tool, a missing argument, a mistyped argument, and for the layer a reference tool with arguments its model refuses. Expected in every case: the answer shows the end (section 4.5, the base row included), the next call is answered as a call after the end, and the stored verdict holds `end_reason = format_error`, `failure_class = malformed_call`, `pass = false`, `success = false`.
- End-to-end run 2, the three agents through the driver. `python -m CausalDiagnosis.experiments.episode_runners.run_episodes --config base --servers aob --agent AGENT --starts development --seeds 1` with the scripted stand-ins of the models that the port tests use (`ScriptedEndpoint` for the two reference designs and the chat stand-in for the CausalDiagnosis agent, as `test_port_rows.py` runs them), for the three agents with and without the MCP, on the base preset and on one preset with a clock. The scripted model writes two well formed steps, one malformed step and then a complete episode. Expected for each design: the episode ends at the malformed step, the stored log holds one refused entry with the place `harness` and the kind of the case and then the end entry with the reason `format_error`, the verdict holds the class `malformed_call`, and no model call of the run follows the malformed reply. The cases are one per row of the table of section 4.11.3 for the two reference designs (at the supervisor and at a sub-agent or a step agent), and for the CausalDiagnosis agent a reply that does not decode, a step of no kind, a step without a required field, and a plan with two good steps before a malformed one. For all three a well formed scripted episode gives a run folder equal to the base tree's except for the approved differences of differential 1.
- End-to-end run 3, the control run through the driver. The cases of end-to-end run 2 played with `--no-harness-reports`. Expected: `run.json` holds `harness_reports` false, the episode does not end at the malformed reply, the log holds no refused entry of the place `harness`, and the harness goes on as on the base tree. A scripted malformed call that reaches the environment ends the episode by `format_error` in this arm too. For a well formed scripted episode the run folder equals the folder of the same episode without the flag except for the key.
- End-to-end run 4, the prompt that the model receives. The scripted run of end-to-end run 2 for the two reference designs, with and without the MCP. Expected: the first prompt of the sub-agent that holds the task tools, as the scripted endpoint kept it, contains the clause of each of the two answer tools with the values of the asset of the run and the clause of section 7.7, on every row. A second scripted reply writes the diagnosis without `evidence_ids`, and the run folder holds an accepted diagnosis with an empty list.
- End-to-end run 5, the first measurement. Once a served model is up, the command of end-to-end run 2 on development starts for the six rows on the new tree, reported per row: the episodes that ended by `format_error` by place and by kind, the rule refusals by reason (the diagnoses refused for a level and the declarations refused for the reading among them), and the replies that were cut at the cap. It is a report and no gate, and it sets no value.

Property tests, each an invariant:

- Property 1, the verdict is a function of the call and the listing. The check takes no state, and for any generated action and any two points of a scripted episode the environment ends by `format_error` at both or at neither, unless the clock ended the episode first.
- Property 2, an accepted call stays accepted. For generated well typed actions and for the action sequences of development logs made for this test on the base tree (the reference policies and the scripted stand-ins on development starts), the answer and the log entry of each call accepted on the base are identical on the change.
- Property 3, the outcome. For any log whose end reason is `format_error`: `pass`, `success` and `abstention_correct` are false, the outcome term of the reward is 0, the class is `malformed_call`, and the class holds for no other end reason.
- Property 4, the log. An episode holds at most one format refusal, it is the last entry with a step, and the end entry follows it.
- Property 5, the shape follows the contract. For every tool of the contract of every registered asset, `action_of` with well typed arguments passes the check, and removing or mistyping any one parameter fails it, except a parameter that the contract declares as possibly empty: removing it passes and reads as its empty value, and mistyping it fails like any other.
- Property 6, the gym. `terminated` is true and `truncated` is false at such an end, and a step after it raises as today.
- Property 7, the rows. The same malformed action ends the episode on both engines and on every ladder preset.
- Property 8, the examples. The first call of every example that a row shows passes every reader of that row: written as the reply of the scripted endpoint, it is read by the engine as a valid action, the port's argument model takes it, the environment's check passes it, and the call is accepted on the development example start of that row (`example_start`).
- Property 9, one report and nothing after it. For any scripted sequence of replies, the first reply that the table of section 4.11.3 or the form of section 4.11.4 reports ends the episode: the log holds exactly one refused entry of the place `harness`, the end entry follows it, and the route records no model call of the run after that reply, of any agent.
- Property 10, no false report. For generated well formed replies (every listed tool with typed arguments generated from its listing, a Finish with an answer, a request to a sub-agent) nothing is reported and the run folder equals the base tree's. A tool that raises after it took its arguments, a tool that answers nothing, and a Self-Ask or an Agent-Ask whose answer is empty are not reported.
- Property 11, the order. On a row with the MCP a caught step at the last step of the cap ends the episode by `format_error` and not by `max_steps`. Three identical malformed replies end the episode at the first.
- Property 12, the form of the CausalDiagnosis agent, generated from the tables of `plan_schema.py`. A reply built to the form is never reported. Removing a field that the form marks required and whose absence the reader refuses, or writing a value of another JSON type, gives a refusal of form with the kind arguments. A kind that is no kind, and a kind that the row does not serve, give the kind unlisted tool, and a text from which no object decodes gives unreadable. A value of the right type outside its range gives a refusal of rule and no report.
- Property 13, outside an episode. With no entry bound, a port plays a scripted run with a malformed step exactly as the base tree does.
- Property 14, the control arm changes the reports and nothing else. For any scripted sequence of replies the run with the flag gives the same log as the run without it up to the first reply that a harness would report, and the same log to the end when there is no such reply.
- Property 15, the text lists what the environment accepts. For the bundled asset, the second asset of the fixtures and a configuration with a group table of its own: every level of `config.levels[c]` stands in the diagnosis text after the name of `c`, every key of `config.sensor_groups` stands in the declaration text, each is accepted by `env.step` in a fresh episode, and a value outside the table (an integer that is no level, a text that is no group, the empty text, the asset id, a channel name) is refused with the reason of its tool.
- Property 16, no literal of one asset. The two texts of the second asset hold none of the component names and group names of the bundled asset, and the reverse.
- Property 17, one renderer. For both assets the levels of each component read the same in the level line of the question and in the description.
- Property 18, no state. The two texts are equal for two starts and two seeds of one asset and preset.
- Property 19, the rows. For every preset of `layers.LADDER` the two texts on the row without the MCP equal those on the row with it.
- Property 20, the declaration, the listing and the clause. For both assets, both surfaces and every listed tool: `required` holds exactly the properties that the entry of the tool does not declare as possibly empty, in the order of the listing, and the description holds the clause of section 7.7 for exactly the declared parameters.
- Property 21, a missing declared parameter reads as its empty value. For every declared pair, at any point of a scripted episode, the call without the parameter, the call with null for it and the call with its empty value give the same answer, the same cost, the same end and the same log entry, apart from the `action` field of a refused entry, which holds the call as it was sent. Through a reference port the same holds for a reply that leaves the argument out and for a reply that writes its name with nothing after it.
- Property 22, the tables of the control run. On a fixture root that holds the six rows in both arms on shared seeds: the pooling check raises nothing; `FORMAT_CONTROL` holds one row per row of `design.AGENT_ROWS`; no cell of a hypothesis table or of a table of pairs differs from the tables of the same root without the control runs; in the tables that print one row per condition the only new rows are those whose `harness_reports` is false; a `run.json` without the key loads as a run of record; the pages built from the tables cite the same rows with and without the control runs; and the leaderboard page lists each of the six rows once, with its run of record, and names the control runs among the runs left out.
- Property 23, the grid. Every run line of the grid before the change stands at the same place after it, the appended part holds one line per row of `design.AGENT_ROWS` with the flag, and the fields that `pending_grid_lines.expected` gives a control line differ from those of the main line of the same row in `harness_reports` alone.

Differential tests, old against new on the same inputs:

- Differential 1, logs and run folders. The action sequences of the development logs of property 2 and the scripted episodes of end-to-end run 2 are played on both trees. Approved differences, and nothing else: (1) an episode with a format error ends at that step with the reason `format_error` and holds no later entry; (2) `repeated_malformed_call` no longer appears, and `malformed_call` appears exactly where the end reason is `format_error`; (3) the text of the limits paragraph of the briefing; (4) the description of `summarize_changes_since` and the text of its range refusal; (5) the new examples; (6) on the action server, a call of an unknown tool is a step that ends the episode in place of FastMCP's own error; (7) at the metering layer, a call of a reference tool that FastMCP's argument model refuses ends the episode in place of a free read; (8) an episode with a step that a harness reader refuses for its form ends at that step, with one refused entry of the place `harness` and no later entry; (9) `run.json` holds the key `harness_reports`; (10) a call without a parameter that the contract declares as possibly empty is accepted where the base refused it, and the listing no longer marks that parameter required; (11) a wait without its timeout, or with a value that writes no integer, ends the episode where the base refused it in one step.
- Differential 2, the judge of each tool against the port's argument model. The judge is the environment's check for a task tool and FastMCP's argument model of the tool for a reference tool (section 4.9). For every listed tool and for values generated per JSON type (integers, floats with and without a fraction, numeric and other strings, booleans, null, lists, mappings, a missing value), the two verdicts are tabulated. Approved: a value that the port repairs before sending. Every value on which the two differ is printed by the test and read before the change ships, in both directions.
- Differential 3, the listings. For every preset, with the MCP on and off, on both surfaces, the listed definitions of the base tree against those of the new tree. Approved differences: the descriptions of the two answer tools on every row, the description of `summarize_changes_since`, on the rig's action server the clause in the descriptions of `create_work_order` and `get_failure_modes`, and in the input schemas the declared names that left `required`. With those names put back, no schema differs.
- Differential 4, the questions. The text of the question of every preset on both surfaces is equal on both trees, apart from the limits paragraph of section 4.10.
- Differential 5, the refusals. On the logs of differential 1 the answers of the calls refused for a level or for a reading differ by the values that the answer now names, and every log entry is equal.
- Differential 6, the labels. For every asset and preset whose label table the suite computes, the table of the change equals the table of the base in every label, and only its code digest differs. The digest covers every Python file of the engine package (`code_digest` in `CausalDiagnosis/environment/reference_policies/diagnosability_label.py`), so the new module and the edit of `env.py` move it and the tables are computed again on first use, inside the recompute that this release already holds. No label is expected to move: no rollout of a reference policy sends a malformed call (edge case 19), and a call that the base accepts is accepted with the same answer (property 2). The builder checks whether the digest of the fitted models of the CausalDiagnosis MCP (`fit_models.py`) covers a file of this change.

## 11. Done criteria

Every command runs at the root of the builder's clone with the Python of the repository, written PY. The new test files do not exist before their builds, so their paths are written from the folder `CausalDiagnosis`, written CD. BASE is the commit of step 0, CODE the tree with the code patch, and CHECKS the tree with the checks patch.

| Step | Criteria that close it |
| --- | --- |
| 0, the base | 15 |
| 1, the declaration and the pure module | 16 |
| 2, the declaration at the listing and the texts of part C | 24 to 29 |
| 3, part B | 2, 6, 13 |
| 4, the rule at the environment | 1, 3, 10, 17 |
| 5, the reports of the harnesses | 11, 12, 14 |
| 6, the control run | 18, 19, 20, 21 |
| 7, the whole change | 4, 5, 7, 8, 9, 22 |
| The paper | 23 |

1. The new tests are red on the base and green on the change: `PY -m pytest CD/environment/Causal_Diagnosis_Environment/tests/test_call_format.py CD/environment/Causal_Diagnosis_Environment/tests/test_format_error_end.py CD/frameworks/AssetOpsBench/tool_servers/tests/test_format_error_rows.py -q` exits 1 on BASE with the new tests and 0 on the new tree.
2. The coverage test is red on the base for the one missing example and green after it: `PY -m pytest CausalDiagnosis/frameworks/AssetOpsBench/agents/Agent_As_Tool_Paper/tests/test_in_context_examples.py -q -k "listed and example"` exits 1 on BASE with `summarize_changes_since` in its output and no other tool named, and 0 on the new tree.
3. The old class is gone from code, tests and docs: `rg -n "repeated_malformed_call|REPEATED_REFUSALS" CausalDiagnosis --glob '!CausalDiagnosis/results/**' --glob '!CausalDiagnosis/docs/designs/**'` exits 1.
4. The suites of every changed package pass: `PY -m pytest CausalDiagnosis/environment CausalDiagnosis/mcp_servers/Environment_Actions_MCP CausalDiagnosis/frameworks/AssetOpsBench/tool_servers CausalDiagnosis/frameworks/AssetOpsBench/agents/Agent_As_Tool_Paper CausalDiagnosis/agents CausalDiagnosis/evaluation/metrics CausalDiagnosis/episode_viewer CausalDiagnosis/experiments/episode_runners -q` exits 0.
5. The code patch edits no existing test: `git diff --name-only --diff-filter=M BASE CODE -- '*/tests/*'` prints nothing, and `git diff --name-only CODE CHECKS` prints paths under `tests/` alone.
6. No test start in the checks: `rg -n "starts=.test|--starts.{1,4}test"` over the new and changed test files exits 1.
7. Differential 1 prints only approved differences and exits 0, and its report is kept.
8. End-to-end runs 1, 2 and 3 are logged with their run folders, and each folder's verdict holds the end reason and the class that the case expects.
9. Text: `rg -n "[\x{2013}\x{2014}]"` over every changed file exits 1.
10. The contract still loads for every registered asset and both servers still match it: the existing advertised schema tests of the two servers pass within criterion 4.
11. The tests of the harness layer are red on the base and green on the change: `PY -m pytest CD/frameworks/AssetOpsBench/agents/Agent_As_Tool_Paper/tests/test_format_error_reports.py CausalDiagnosis/frameworks/AssetOpsBench/agents/Plan_Execute_Paper/tests CD/agents/Causal_Diagnosis_Agent/tests/test_reply_form.py -q` exits 1 on BASE with the new tests and 0 on the new tree.
12. The reference code is untouched: `git diff --stat BASE CODE -- CausalDiagnosis/frameworks/AssetOpsBench/agents/ReActXen src/servers` prints nothing.
13. Every example call passes every reader of its row (property 8): `PY -m pytest CausalDiagnosis/frameworks/AssetOpsBench/agents/Agent_As_Tool_Paper/tests/test_in_context_examples.py -q -k "readers"` exits 0 on the new tree. On the base it exits 1 only if an example of today fails a reader, in which case its output names the example, and the example is settled before the change ships.
14. Through the driver, for each of the three agents, the run folder of the malformed case of end-to-end run 2 holds the end reason `format_error`, the class `malformed_call` and one refused entry with the place `harness` and the kind the case expects, and its `llm_calls.json` holds no call after the malformed reply.
15. The base holds the bounded wait before step 1 starts: no text that an agent reads says that the timeout of the wait may be empty. `rg -n "cycles left before the horizon when|empty for the cycles left|when the timeout is empty" CausalDiagnosis/environment CausalDiagnosis/frameworks/AssetOpsBench/tool_servers CausalDiagnosis/mcp_servers --glob '*.py' --glob '*.json' --glob '!**/tests/**'` exits 1. The hash of the base is in the builder's log.
16. The contract loads with the declaration, and the pure module is tested: the cheap check that loads the contract of every registered asset exits 0, and `PY -m pytest CD/environment/Causal_Diagnosis_Environment/tests/test_call_format.py -q` exits 0 on the new tree and does not exit 0 with the new tests on BASE.
17. The wait under the rule: `PY -m pytest CD/environment/Causal_Diagnosis_Environment/tests/test_format_error_end.py -q -k "wait"` runs at least two tests and exits 0. One plays a wait without its timeout, which ends the episode by `format_error`, and one a timeout of zero, which is refused while the episode goes on.
18. The control run through the driver (end-to-end run 3): `PY -m pytest CausalDiagnosis/experiments/episode_runners/tests -q -k "harness_reports"` runs at least one test per agent and exits 0. For each agent the run folder of the malformed case played with the flag holds `harness_reports` false in `run.json`, no refused entry of the place `harness`, and at least one model call after the malformed reply, and the run folder of the well formed case equals the folder without the flag except for that key.
19. The tables (property 22): `PY -m pytest CausalDiagnosis/evaluation/result_tables CausalDiagnosis/experiments/table_definitions -q -k "format_control"` runs at least one test and exits 0.
20. The grid (property 23). `PY -m CausalDiagnosis.experiments.cluster_runs.grid_job_lists` exits 0, so the stored grid files are those of the design. Every earlier run line keeps its place: with `G=CausalDiagnosis/cluster_jobs/grids/grid_agents.txt` and `N=$(git show BASE:$G | grep -vc '^#')`, the command `cmp <(git show BASE:$G | grep -v '^#') <(grep -v '^#' $G | head -n $N)` exits 0. `grep -c -- "--no-harness-reports" $G` prints the number of rows of `design.AGENT_ROWS`. BASE is the commit of step 0, never a tree with uncommitted grid lines.
21. A run of the main table never stands for a control line, nor the reverse: `PY -m pytest CausalDiagnosis/experiments/cluster_runs/tests/test_pending_grid_lines.py -q -k "harness_reports"` runs at least one test and exits 0.
22. The labels keep their values: differential 6 exits 0, and its report is kept.
23. The paper holds the appendix table of the control run, and the paragraph that states the rule refers to it, which a search of the paper source for the table's label and its references shows.

The criteria of step 2:

24. The new tests of part C fail on the base and pass on the change: `PY -m pytest CausalDiagnosis/mcp_servers/Environment_Actions_MCP/tests/test_server.py CausalDiagnosis/frameworks/AssetOpsBench/tool_servers/tests/test_task_server.py -q -k "legal_values"` exits 1 with the new tests on BASE and 0 on the new tree.
25. The suites of the changed packages pass, with the tests of both ports and of the replay check, and the code patch edits no existing test (criterion 5).
26. The rule holds on a second asset: `PY -m pytest CausalDiagnosis/mcp_servers/Environment_Actions_MCP/tests/test_server.py -q -k "legal_values and second_asset"` runs at least one test and exits 0.
27. Only the declared flags change in a schema: differential 3 prints only approved differences and exits 0, and its report is kept. With the declared names put back into `required`, every input schema of the new tree equals that of the base tree byte for byte, for every preset, with the MCP on and off, on both surfaces.
28. The questions keep their bytes: differential 4 exits 0.
29. The declaration is the one source (properties 20 and 21): `PY -m pytest CausalDiagnosis/mcp_servers/Environment_Actions_MCP/tests/test_server.py CD/environment/Causal_Diagnosis_Environment/tests/test_call_format.py -q -k "may_be_empty"` runs at least one test per declared pair and exits 0 on the new tree, and exits 1 with the new tests on BASE. End-to-end run 4 is logged with its run folders.

## 12. Risks

1. The rule is stricter than the practice of every agent benchmark read (section 4.1). A reviewer can ask why one slip of form decides an episode. The paper states it as a declared rule, and the failure table shows per row how many episodes it ended.
2. The rule can end many episodes of the reference designs on a small served model before a diagnosis is scored. A table of six rows in which two designs fail on form says little about diagnosis. Section 4.12 answers with the split by place and kind and with the control run of section 4.13. A stronger served model is the other lever.
3. The rule falls unequally by design. The reference designs write a call as free text, and the CausalDiagnosis agent writes it under a schema bound reply. A reviewer can read the comparison as unfair, and as a measure of the format reliability of a small model. The paper states the rule as a declared rule, applies it to the reader of the CausalDiagnosis agent too (section 4.11.4), and reports the unequal effect as a property of the designs.
4. A consumer of the end reasons or of the class names that the sweep of section 9.2 missed would show as a missing word in the viewer or a missing column in a table.
5. Many existing assertions pin today's reasons, so the checks patch is large, and a wrong edit there would weaken the judge. It is a patch of its own, read line by line against section 9.2.
6. The two readers of arguments can differ on a value (section 4.11.6): a value that the port passes and the environment ends on would end a reference episode for a reason the model cannot see. Differential 2 lists every such value before the change ships. On which argument may be missing the two cannot differ, since both follow the one declaration.
7. Stored runs with a type refusal cannot be replayed on the new tree (edge case 18).
8. The briefing changes for every agent on every row, so results before and after the change are not comparable. All six rows are rerun on one tree.
9. Sending an unknown tool name of the action server through `env.step` may need a hook that FastMCP does not offer cleanly. The builder then reports it, and the choice falls between a wrapper at the transcript layer and leaving that surface as it is.
10. A report is a statement of a harness, which the environment cannot check. The tests of section 10 bind the three harnesses of this repository, and an agent of a third party is bound at the environment alone.
11. The observer reads the engine's own record of a step. A later version of the engine that renames a state would silence a report. Every row of the table of section 4.11.3 is a test case of end-to-end run 2 and property 9, so such a change fails a test, and the vendored engine is pinned to one commit.
12. The cap of a reply now decides format ends, since a step that follows a cut reply is judged like any other. The reply limits of [reply-limits-reference-designs.md](reply-limits-reference-designs.md) and this rule are read against each other before either ships.
13. The agents that write the calls in the two reference designs do not read the briefing (section 4.10), so they can end an episode by a rule that no text they read states. No prompt changes, and the paper names it among its limits.
14. This change is cut on top of the bounded wait. Built in the other order, the timeout of the wait would have to stand in the declaration of section 4.2 until the bounded wait removes the words of the question. Criterion 15 checks the order.
15. The declaration of section 4.2 reaches four pairs on the rig's action server beyond the two answer tools, and one reader of the agent side derives from the required flags: the default of `candidate` in `CausalDiagnosis/agents/utils/declaration.py`. No row of the comparison plays that server. The builder runs the tests of the agent's declaration on the new listing in step 2, and the four pairs can be removed from the declaration without touching the rest.
16. The question of a control run states an end that its harness does not bring about (section 4.13.6). A reader of the appendix is told that the two arms share one text.
17. The new field `harness_reports` adds a column to every table that prints the condition of a row, which edits stored column lists in a checks patch and changes the form of the stored tables when they are next written, so the stored tables are written again before any page is built (section 4.13.2).
18. The control run costs one line per row of the comparison on the test set. Without it the choice to keep the reference reader as released has no ground, so it is not dropped to save runs.
19. Two texts of the two answer tools change in the prompts of the reference rows without the MCP, and the prompts grow with the declared tables of the asset. The identity of every run moves with them, so the change lands in one release before the runs of record.
20. An answer without evidence is accepted where it was refused, on every row. The environment accepts an explicit empty list today and the provenance check tests only cited identifiers, so no rule of the score changes.
21. No effect of the texts of parts B and C on the calls of a served model is measured yet. End-to-end run 5 reports it, and the design promises nothing.
