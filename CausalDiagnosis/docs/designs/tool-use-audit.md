# Tool use of the agent designs: examples and tool descriptions

Status: settled, not built. The example, the description and the range refusal of `summarize_changes_since` (sections 4.1, 4.2 and 4.4) are designed here in full, in the form that the format error rule also specifies for them. The two IBM designs do not list `summarize_changes_since` on the rows with the CausalDiagnosis MCP (`withheld_tools`), so the example of section 4.1, which only their TaskAgent would show, has no reader, while sections 4.2 and 4.4 serve the `causal` agent. The rule that the descriptions and the refusals of `submit_diagnosis` and `declare_insufficient_evidence` list their legal values (section 4.3) is settled, and its file-level design is part of the format error rule, on [format-errors.md](format-errors.md) (part C).

Base: the main branch as of this page. Every path and name below was checked on that tree.

## 1. Problem

The tool use of the environment, the CausalDiagnosis MCP and the three agent designs was read against Anthropic's guidance on advanced tool use, arranged in six parts: tool search, deferred loading of tool definitions, calling tools from code with results filtered before the model, parallel calls, tool use examples, and starting from the largest bottleneck. The model of every row is Granite 3.3 8B Instruct served by SGLang, so any of these ideas has to be built on the side of the harness, and the rows without the CausalDiagnosis MCP keep IBM's designs as built.

Four of the six parts are already met by the structure of the designs and need no change (section 3). One part, the examples, has a gap in a text of this project: the task tool `summarize_changes_since` has no example, although the example file states one example per task tool, and its served description does not state the legal range of its argument. The descriptions of two other task tools do not name their legal values either.

Sources:
- Anthropic, "Introducing advanced tool use on the Claude Developer Platform", https://www.anthropic.com/engineering/advanced-tool-use . The post names three features (Tool Search Tool, Programmatic Tool Calling, Tool Use Examples) and the advice "Start with your biggest bottleneck". Its conditions for tool search are "Tool definitions consuming >10K tokens" and "10+ tools available", and its advice for examples is "Keep it concise: 1-5 examples per tool" and "only add examples where correct usage isn't obvious from schema".
- Anthropic, "Writing effective tools for AI agents", https://www.anthropic.com/engineering/writing-tools-for-agents . It recommends a `response_format` parameter that lets the agent choose concise or detailed answers, and error responses that "clearly communicate specific and actionable improvements".
- Model Context Protocol specification 2025-06-18, Tools, https://modelcontextprotocol.io/specification/2025-06-18/server/tools . A tool carries `inputSchema`, and a tool execution error is an answer with `isError: true`.

## 2. Current behavior

- The CausalDiagnosis agent sends no tool definition to its model and receives no raw tool answer. A request is the system prompt and one turn (`CausalDiagnosis/agents/Causal_Diagnosis_Agent/prompts.py`). The model returns a JSON plan bound to a schema where the backend takes one (`CausalDiagnosis/agents/Causal_Diagnosis_Agent/plan/reply_schema.py`). The controller binds each step to a tool, calls it, reads the diagnostics tools at level raw and prints the board (`CausalDiagnosis/agents/Causal_Diagnosis_Agent/controller.py`, `CausalDiagnosis/agents/Causal_Diagnosis_Agent/tool_surfaces.py`). The system prompt names only what a row serves.
- The two reimplemented IBM designs (`CausalDiagnosis/frameworks/AssetOpsBench/agents/Plan_Execute_Paper/` and `CausalDiagnosis/frameworks/AssetOpsBench/agents/Agent_As_Tool_Paper/`) run one sub-agent per server. A sub-agent sees its own server's tools as text lines of name, arguments and description (`CausalDiagnosis/frameworks/AssetOpsBench/agents/ReActXen/utils/tool_description.py`), so the argument types and any enumeration of the listed schema do not reach its model. The supervisor and the planner see one line per sub-agent and the examples. Every tool answer enters the ReAct scratchpad as one line.
- The servers list tools by row. On a row without the CausalDiagnosis MCP the task server lists `FRAMEWORK_LEVEL_ACTIONS` alone (`get_asset_profile`, `submit_diagnosis`, `declare_insufficient_evidence`, `finish`); on a row with it the clock tools, `summarize_changes_since` and `lookup_fix` join by layer (`tools_for` in `CausalDiagnosis/frameworks/AssetOpsBench/tool_servers/aob_tool_contract.py`). Hidden tools and servers are never listed.
- The CausalDiagnosis MCP has four read-only tools with the answer levels `headline`, `concise` (the default), `detailed` and `raw` (`LEVELS` in `CausalDiagnosis/mcp_servers/utils/response_levels.py`). This is the `response_format` pattern of the second source. `get_asset_profile` has the same levels.
- The examples of both IBM designs live in `CausalDiagnosis/frameworks/AssetOpsBench/agents/Agent_As_Tool_Paper/in_context_examples.py`. Its header states "One example per tool of the task tools and of the CausalDiagnosis MCP". The table `TASK_TOOLS` has no key for `summarize_changes_since`, and an example is shown only for a listed tool (`_per_tool` in `CausalDiagnosis/frameworks/AssetOpsBench/agents/Agent_As_Tool_Paper/sub_agent_registry.py`). So the TaskAgent of a row with the MCP lists `summarize_changes_since` and shows no example of it.
- Two tests pin this state in `CausalDiagnosis/frameworks/AssetOpsBench/agents/Agent_As_Tool_Paper/tests/test_in_context_examples.py`: `test_every_task_tool_example_shows_only_keys_of_the_task_servers_answer` asserts that the keys of `TASK_TOOLS` equal the tools it calls, and `test_every_call_that_a_rig_example_shows_is_accepted_by_the_servers_of_a_rig_row` names the task tools it replays. Neither holds `summarize_changes_since`, and no comment says that the omission is meant.
- The environment accepts `summarize_changes_since` with a `cycle` from 0 to the current time and refuses any other value with "cycle must be an integer between 0 and the current time" (`summarize_changes_since` in `CausalDiagnosis/environment/Causal_Diagnosis_Environment/env.py`). The range stands in `CausalDiagnosis/docs/environment.md` and in the refusal. The served description says only "The changes since a past cycle" (`descriptions` in `CausalDiagnosis/mcp_servers/Environment_Actions_MCP/main.py`). A model that reads the description has no way to learn the range before a refusal, and a value above the current cycle is refused.
- The served descriptions of `submit_diagnosis` and `declare_insufficient_evidence` (same function) do not name their legal values, the condition levels of each component and the sensor groups of the asset. Each row shows an example with legal values.
- The run tables hold per episode, among the bookkeeping cells of `BOOKKEEPING_COLUMNS` in `CausalDiagnosis/experiments/episode_runners/run_folder_layout.py`, `tool_calls`, `refusals`, `causal_calls`, `llm_calls`, `input_tokens`, `output_tokens`, `cut_replies` and `diagnosis_refusals`, the refused diagnoses counted by reason. They hold no count by tool, no reason of any other refusal and no size of an answer.

## 3. The six parts

### 3.1 Tool search: no change

No request carries the whole tool surface of a row. The CausalDiagnosis agent sends no definition, and a sub-agent of an IBM design sees the tools of one server. The only sub-agents at or above the ten-tool condition of the first source are those of IBM's iot and wo servers, which stay as built. A tool search would not change the choice of the supervisor either, which picks among a few agent lines. Tool search returns as a question when a dataset brings a listing whose tool lines pass the size condition of the first source, or when a per-tool count shows calls to the wrong tool.

### 3.2 Deferred loading: no change

The designs already defer in three ways: one sub-agent per server in the IBM designs, a listing that grows by layer (`tools_for`), and a system prompt of the CausalDiagnosis agent that names only what the row serves, with the diagnostics tools called by the controller and never printed to the model. Hiding rarely used tools of IBM's servers would change the rows that stay as built.

### 3.3 Calling tools from code, results filtered before the model: no change

The controller of the CausalDiagnosis agent is that code, fixed and deterministic: the model plans, the controller calls, reads raw answers and prints the board. For any other caller the answer levels filter on the server. Two alternatives are not taken:
- A repeated call answered with a marker and a headline but no body. Plan-and-Execute runs each step in a new sub-agent whose scratchpad does not hold the earlier answer, ReActXen cuts a scratchpad that overflows, and each turn of the environment stands alone. It would also change the task server on every row.
- A model that writes code calling the tools in a sandbox, which is Programmatic Tool Calling proper. For this project that is a fourth agent design with a sandbox and new failure classes, and it would be a row of its own.

### 3.4 Parallel calls: no change

The gain the first source names is fewer inference passes. The CausalDiagnosis agent already plans several steps per pass and plays consecutive reads as one batch with one ranking after the last. Calls to the environment cannot run concurrently: the generation-time clock charges each counted call by its entry time (`CausalDiagnosis/environment/Causal_Diagnosis_Environment/clock/thinking_clock.py`), and the replay writes the transcript in call order. Concurrent calls to the diagnostics server are not worth their cost, since once the design of [tool-time-clock.md](tool-time-clock.md) is built the clock does not charge the time of a call to a server outside the environment.

### 3.5 Examples: the gap, designed in section 4

The example file states one example per task tool, and `summarize_changes_since` has none. The served description of the same tool does not state its legal range. Its refusal names the range but not the current cycle, so a model that reads it still does not know which value is legal. The descriptions of `submit_diagnosis` and `declare_insufficient_evidence` do not name their legal values, and neither do their refusals (`DIAGNOSIS_LEVEL_REASON` and `SEPARATING_TEST_REASON` in `CausalDiagnosis/environment/Causal_Diagnosis_Environment/env.py`). None of these refusals yet gives the specific and actionable feedback that the second source asks of an error response.

Three further gaps are held and not designed here: the words "one name per call" of the evidence tool, which its documentation page states and its served description lacks; two levels of tool lines (name and arguments always, the description on request) for the general agent; and the examples of IBM's own tools on IBM's servers, which stay as built.

### 3.6 The largest bottleneck: a measurement, not designed here

The run tables do not count calls, refusals, repeats or answer sizes by tool, the refused diagnoses aside (section 2). Which of the three bottlenecks of the first source is the largest on the current tree is therefore unknown until such a count is read from the runs. A per-tool count is not part of this design.

## 4. Design

### 4.1 One example for `summarize_changes_since`

The change comes in two steps, the checks first, as a change of their own.

Step 1, the checks. The list of calls of `test_every_task_tool_example_shows_only_keys_of_the_task_servers_answer` and the list of task tools that `test_every_call_that_a_rig_example_shows_is_accepted_by_the_servers_of_a_rig_row` replays gain `summarize_changes_since` with `cycle` 0. Alone this step is red, since the keys of `TASK_TOOLS` then differ from the answered tools; that is its control.

Step 2, the example. `TASK_TOOLS` gains the key `summarize_changes_since` in the form of its siblings (Question, Thought, Action, Action Input, Observation, Thought, Finish), placed in the order of the task server's listing, after `wait_for_notification`. Four constraints fix it:
- The call is `cycle=0`, the start of the episode, the one value that every row accepts at every time.
- The first Thought states the range in one clause: the cycle is a cycle of this episode, from 0 to the current cycle.
- The observation holds the keys of the tool's answer and no others, `since`, `time`, `cycles_elapsed`, `alarms` and `work_orders_closed`, with the values of the start of an episode: time 0, no cycle elapsed and two empty lists. This is a true answer on a row with a clock and on a row without one. The Finish line says what the answer shows.
- The example names no level, no combination and no component, so it cannot show a combination of the test split.

It needs no rewrite for the asset: `on_mcp_row` rewrites the made-up sites and identifiers and the texts of `ROW_TEXTS` and `ROW_EXAMPLES` and leaves a bare field name as it is. A builder who wants recorded values takes them from `example_start` in `CausalDiagnosis/datasets/splits/development_split.py` and from no other start. An observation with an alarm at a later cycle would show a moving clock on the rows that have none, and the file would need a second variant chosen by the listing. With this entry the header sentence of the file becomes true, and nothing else of the file changes.

A property test makes the header's rule a check: for every preset, with the diagnostics server on and off, every tool that the TaskAgent and the CausalDiagnosisAgent list appears on an Action line of that agent's examples, and no example of theirs shows a tool that the row does not list. A tool that a row offers and that has no example then fails the test. The IoT and WO agents are outside it, since their example counts follow IBM's paper and the port.

### 4.2 The description of `summarize_changes_since` states its legal value

The served description in `descriptions` of `CausalDiagnosis/mcp_servers/Environment_Actions_MCP/main.py` states the legal value in general form: an integer from 0 to the current cycle of the episode, as the clock of the episode reports it, not a typed number. The sentence holds no number literal: the upper end is the current cycle and the lower end is the first cycle. In an episode without a clock the description adds that no clock runs, so the current cycle stays 0. The clause follows the configuration, as the time clauses of the descriptions already do, and names no row. A test asserts that the description names the range in the same words as the refusal of section 4.4 and the documentation page, so the three texts cannot drift apart.

### 4.3 The legal values of `submit_diagnosis` and `declare_insufficient_evidence`

The descriptions of both tools list the legal values on every row: the condition levels of each component for `submit_diagnosis` and the sensor groups for `declare_insufficient_evidence`. The values are generated from the declaration of the asset and the configuration of the episode, so no literal of one asset enters shared code. The refusals of both tools list the same values. This holds on the rows without the CausalDiagnosis MCP too, since both tools are listed there. The file-level change list, the tests and the effect on the digests of the tool contract are part of the format error rule ([format-errors.md](format-errors.md), part C).

### 4.4 The refusal of `summarize_changes_since` states the bound

The range refusal of `summarize_changes_since` in `env.py` states the current cycle as well as the range, for example "cycle must be between 0 and the current cycle, 0" at the start of an episode. The current cycle is public on every row: the envelope of every answer of the rig's action server carries `time`, the receipt of a row with a clock carries the cycle, and on a row without a clock the cycle is 0 throughout. A value that writes no integer is no longer this refusal: the format error rule ([format-errors.md](format-errors.md)) makes it a format error.

## 5. Edge cases

- A row without the CausalDiagnosis MCP: `summarize_changes_since` is not listed there, so no example is shown and every text of the row keeps its bytes under 4.1. The differential check of section 8 proves it. Section 4.3 does change the descriptions on these rows, as it states.
- Plan-and-Execute: the planner reads the question lines of each agent's examples (`task_examples` in `CausalDiagnosis/frameworks/AssetOpsBench/agents/Plan_Execute_Paper/workflow.py`), so its prompt on a row with the MCP gains one question. This is an approved difference.
- The supervisor of Agents-as-Tools: its merged examples come from `TASK_SUPERVISOR` and `CAUSAL_SUPERVISOR` and do not change.
- The value of the example: a cycle above 0 would be refused at the start of an episode, so the example shows 0, and its observation shows the start of the episode, since a later time would show a moving clock on the rows that have none.
- Copying by rote: a small model may repeat the example's call. A call with cycle 0 is legal and free at any time, so a copy costs one model pass and no refusal.
- The identity of a run: it follows the file lists of `lists_of` in `CausalDiagnosis/experiments/run_verification/run_identity_file_lists.py` and not the bytes of a prompt, so every run of both IBM designs moves, also on the rows whose prompts stay equal. The change therefore lands before the runs of record, and together with the other planned edits of the example file so that the identity moves once.

## 6. Change list

Section 4.1, in two changes:
- Step 1, checks only: `CausalDiagnosis/frameworks/AssetOpsBench/agents/Agent_As_Tool_Paper/tests/test_in_context_examples.py`, the list of calls of `test_every_task_tool_example_shows_only_keys_of_the_task_servers_answer` and the list of replayed task tools of `test_every_call_that_a_rig_example_shows_is_accepted_by_the_servers_of_a_rig_row`.
- Step 2: `CausalDiagnosis/frameworks/AssetOpsBench/agents/Agent_As_Tool_Paper/in_context_examples.py`, one entry of `TASK_TOOLS`; in the same test file one new property test (section 4.1).

Section 4.2: `descriptions` in `CausalDiagnosis/mcp_servers/Environment_Actions_MCP/main.py`, one sentence with its clause for an episode without a clock, and one test beside the tests of that server.

Section 4.4: the range refusal of `summarize_changes_since` in `CausalDiagnosis/environment/Causal_Diagnosis_Environment/env.py`. The cases of `CausalDiagnosis/environment/Causal_Diagnosis_Environment/tests/test_env.py` that pin the old text change in a change of their own, before the code change, and the documentation page `CausalDiagnosis/docs/environment.md` states the same words. Because `env.py` changes, the code digest of the labels moves, and the label tables are written again in the recompute of the change that holds it.

What moves: the identity of every run of both IBM designs, with and without the MCP. The prompts move on the rows with the MCP alone. The served description moves on every row that lists the tool, so the digest family of the tool listings moves at the gate and its new value is recorded with the change. The refusal of section 4.4 moves the code digest of the labels with `env.py`. No label value, grade or fixed start moves.

Section 4.3: with the format error rule, on [format-errors.md](format-errors.md).

## 7. Done criteria

1. Step 1 alone is red and step 2 makes it green: on the tree with step 1 alone, `test_every_task_tool_example_shows_only_keys_of_the_task_servers_answer` fails; with step 2 it turns green.
2. The property test of section 4.1 fails on the base tree for `summarize_changes_since` on every row with the MCP and turns green after step 2.
3. Every Action Input of an example written for the port is accepted by the listed input schema of its tool, and for a task tool by the argument rule of the environment at the state the example shows.
4. The differential check of section 8 shows only the approved differences.
5. The description test of section 4.2 is green, the description holds no number literal, and on a configuration without a clock it holds the clause that the current cycle stays 0.
6. The refusal of section 4.4 names the current cycle: a test refuses a cycle above the current one at the start of an episode and at a later cycle, and the reason holds the current cycle each time.
7. The tests of both IBM designs pass: `CausalDiagnosis/frameworks/AssetOpsBench/agents/Agent_As_Tool_Paper/tests` and `CausalDiagnosis/frameworks/AssetOpsBench/agents/Plan_Execute_Paper/tests`, and so do the tests of the environment, `CausalDiagnosis/environment/Causal_Diagnosis_Environment/tests`.

## 8. Verification design

End to end on the path that ships: the prompts are built by the functions the runners call, `registration` and `own_examples` of `sub_agent_registry.py` for Agents-as-Tools, and `plan_agent` of `CausalDiagnosis/frameworks/AssetOpsBench/agents/Plan_Execute_Paper/runner.py` with `task_examples` for Plan-and-Execute.

Property tests, each an invariant and none a copied output: the coverage rule of section 4.1; every example call is accepted (criterion 3); the description, the refusal and the documentation page state the same range (section 4.2); for every cycle of an episode and every value above it, the refusal names the cycle at which it was sent (section 4.4).

Differential test, old against new on the same inputs: every text and listing that the runners build, hashed for every preset with the diagnostics server on and off, on the base and on the changed tree. Approved differences: the TaskAgent examples and the Plan-and-Execute planner and reviewer prompts on the rows with the MCP (the last two hold the question lines of those examples), the description of `summarize_changes_since` on every row that lists it, and the text of its range refusal. Every other text is equal: every text of the rows without the MCP, the tool lines and examples of the IoT, WO, FMSR and CausalDiagnosis agents, the supervisor's agent lines and merged examples, and the system prompt of the CausalDiagnosis agent.

Cheap checks first: lint, the two test folders of the IBM designs, then the differential check. The proof with a served model is the next run on the integrated tree: the calls and refusals of `summarize_changes_since` read from its records. No rate is set as a pass mark.

## 9. Not in this design

- A per-tool count of calls, refusals, repeats and answer sizes (section 3.6).
- The held gaps of section 3.5.
- Tool search, model-written code and concurrent calls (sections 3.1 to 3.4), each with the reason given there.
