# Reply limits of the two reference designs on the rows with the CausalDiagnosis MCP

Status: superseded. Every call of both reference designs asks for IBM's limit of 500 new tokens on every row, the rows with the CausalDiagnosis MCP included, so the room of the action reply of section 4.1 is not built and nothing of sections 6 and 8 follows. The names of the kinds of section 4.2 are built: the route records the planner call as `planner` and the summarizer call as `summary` (`call_kind` in `text_completion_route.py`). The page stays as the record of the design. Its paths and names are those of the commit that held it, and some no longer exist.

Base: the main branch as of this page. Every path and name below was checked on that tree. Paths of the two designs are written in full once: `CausalDiagnosis/frameworks/AssetOpsBench/agents/Agent_As_Tool_Paper/` (Agents-as-Tools), `CausalDiagnosis/frameworks/AssetOpsBench/agents/Plan_Execute_Paper/` (Plan-and-Execute) and the vendored `CausalDiagnosis/frameworks/AssetOpsBench/agents/ReActXen/`.

## 1. Problem

On the rows with the CausalDiagnosis MCP the two reference designs ask for the whole room of the served context on every request, where IBM's published code asks for at most 500 new tokens. Three calls of Plan-and-Execute, the planner, the plan reviewer and the summarizer, send no stop sequence that their prompt shows, so in IBM's design the limit of 500 is what ends their replies, besides the end token. With the room and no limit, nothing but the end token ends such a reply, and a reply that runs on holds its episode until the wall limit. The same holds for the review call of ReActXen whenever its marker does not appear. The design restores IBM's limit wherever it is how IBM's design ends a reply and keeps the room on the one reply from which the environment reads a call.

## 2. Current behavior

### 2.1 The request

- Both designs send raw text completions through one route, `CompletionRoute` in `Agent_As_Tool_Paper/text_completion_route.py`. `PAPER_DECODING` holds the paper's decoding with `max_tokens` 500. On a route with `reply_room` the method `generate` replaces the `max_tokens` of every call by `room_of(prompt)`: the served context less the tokenize count of the prompt less `ENGINE_MARGIN` (`CausalDiagnosis/utils/model_reply_room.py`). `reply_room` is on exactly on the rows with the MCP (`runner.py` of Plan-and-Execute and `supervisor_runner.py` of Agents-as-Tools, through `with_mcp` of `sub_agent_registry.py`).
- Every call of the vendored agents goes through `watsonx_llm` in `ReActXen/utils/model_inference.py`, whose default `max_tokens` is 500 and which forwards the caller's values. No call of the two designs passes a `max_tokens` of its own, so the caller's value is always 500.
- The CausalDiagnosis agent uses the chat route of `CausalDiagnosis/utils/llm_backends.py` and sends neither a limit nor a stop list. Its replies end on the end token of the chat template.

### 2.2 What ends each reply, by call kind

The route names the kind of a call by its stop list (`KINDS` in `text_completion_route.py`) and records it with the name of the calling agent. The planner call has no stop list and is recorded as `other`, and the summarizer shares the reviewer's list and is recorded as `review`.

| Kind | Call site | Stop list | Does the prompt show that stop | What ends the reply in IBM's code |
| --- | --- | --- | --- | --- |
| planner (Plan-and-Execute) | the call under the agent name `PLANNER` in `Plan_Execute_Paper/workflow.py` | none | no stop exists | the limit of 500, or the end token |
| plan reviewer (Plan-and-Execute) | the review of a plan in `workflow.py` | `END_OF_RESPONSE` | no, the prompts of Plan-and-Execute hold the marker nowhere | the limit of 500, or the end token |
| summarizer (Plan-and-Execute) | `summarize` in `workflow.py` | `END_OF_RESPONSE` | no | the limit of 500, or the end token |
| review (ReActXen reviewer, both designs) | `ReActXen/agents/reviewer_agent/agent.py` | the marker "(END OF RESPONSE)" | yes, `reviewer_prompt.py` | the marker, the limit, or the end token |
| thought | ReActXen's ReAct agent | Action, Observation, Question | yes, the ReAct examples | the stop, the limit, or the end token |
| action | ReActXen's ReAct agent | Observation, Thought, Question | yes, the ReAct examples | the stop, the limit, or the end token |
| self-ask, probe, reflection | ReActXen's ReAct agent | their own lists of `KINDS` | yes | the stop, the limit, or the end token |

The three Plan-and-Execute rows match IBM's published code of the paper (the `archive/legacy-tmp` branch of AssetOpsBench): the marker stands only in the two stop arguments and in no prompt, the planner call has no stop, and no `max_tokens` is set anywhere, so the default limit of `watsonx_llm` is the only thing besides the end token that ends a plan, a plan review and a summary.

Two readers decide what a long or a cut reply does:
- `plan_steps` in `workflow.py` reads every `#Task<n>:` line of the plan. Text after the plan that repeats the form becomes further steps. A last step without an `#Agent` line is dropped, and a last step whose `#Agent` line was cut runs on the first agent of the list, since the cut name matches no agent.
- `summarize` in `workflow.py` asks again, up to three calls, whenever the text holds the phrase of `NO_ANSWER`.

### 2.3 What already bounds and reports a reply that does not end

- The wall limit of the episode, `EPISODE_WALL_LIMIT_S` in `CausalDiagnosis/environment/Causal_Diagnosis_Environment/briefing.py`, enforced for every agent and stated in both briefings (`WALL_END_SENTENCE`).
- `cut_end` in `CausalDiagnosis/experiments/episode_runners/wall_cut.py`: an end at the wall while a model request is open is the end `wall`, the agent's own time.
- The per-row tables sum `cut_replies` and `wall_limit` (`FUNNEL_SUMMED` in `CausalDiagnosis/evaluation/result_tables/tables_from_runs/agent_descriptive_tables.py`, `cut_replies` in `CausalDiagnosis/experiments/episode_runners/run_episodes/harness_rule.py`), and every call record holds its kind, its `max_tokens` and how it ended.

## 3. Approaches compared

1. **No limit at all.** Every request keeps the room, the review included, and the wall limit cuts what does not end. The request limits of the three designs are then equal in the literal sense and not in effect: the CausalDiagnosis agent ends on the end token of its chat template, while three Plan-and-Execute calls are raw completions with no stop that their prompt shows, so the removal of IBM's limit, not IBM's design, lets them run to the wall. Not taken.
2. **A bound from declared quantities.** Where the clock charges thinking by generated tokens, a reply longer than the thinking time the episode has left cannot change the episode, which gives a bound from the horizon, the current cycle and the declared `think_seconds_per_cycle` and `seconds_per_token` of the asset, the same for every agent. It exists only where thinking moves the clock (`THINKING_MODES` and `has_clock` in `CausalDiagnosis/environment/Causal_Diagnosis_Environment/layers/layer_2_real_time.py`), and the agent table runs on the preset `base` (`AGENTS_PRESET` in `CausalDiagnosis/experiments/table_definitions/experiment_tables.py`), which has no clock. Correct, and no answer to the problem. It can be added later on its own for the presets with a clock.
3. **A measured limit per call kind**, taken from the longest replies that ended on their own on the development starts. Its statistic does not measure the end of an answer, since a reply can run on after its answer before a stop appears, and the planner's first request is the same in every episode of a row, because the task message cannot depend on the hidden start, so a rank over starts ranks copies of one reply. Not taken.
4. **Remove the cause (the design).** IBM's limit stays wherever it is how IBM's design ends a reply, and the room stays on the one reply from which calls are read. Two other ways to remove the cause are not taken: a stop that IBM never sent (the planner's form has no end marker, so it fixes one kind of three and adds a hand-written string per prompt), and a change of the chat template or of the sampling (it changes every call of both designs, or adds a typed number to the paper's greedy decoding).

## 4. Design

### 4.1 The rule

On a route with `reply_room`, a request asks for the room only when its kind is `action`. Every other request keeps the `max_tokens` its caller passes, which is IBM's 500, so it is byte for byte the request of the same call on a row without the MCP. This covers the planner and the summarizer too.

Why:
- For the planner, the plan reviewer and the summarizer the limit is how IBM's design ends the reply (section 2.2). A reference design runs as its code runs.
- The purpose of the room, that no harness limit cuts what a reference design sends on to the environment, is met by the action reply alone: it is the tool call or the answer that leaves the agent, and the environment reads calls from this reply and from no other reply of the two designs. The room and the reading of calls therefore share one boundary, and a limit can never be the reason a call is unreadable.
- The action request has a stop that its prompt shows.

The kinds that ask for the room are one tuple named once in the route, with its reason in a comment. Today it holds `action` alone. Each later change of the rule is then one name.

### 4.2 The names of the kinds

The route reads the kind of a call from the agent name it already records and the stop list together: `planner` for the call under the agent name `PLANNER` with no stop list, `summary` for the call under `SUMMARIZER` with the list of `END_OF_RESPONSE`, `review` for the plan reviewer and the ReActXen reviewer, and the names of `KINDS` otherwise. Under 4.1 the names do not decide the request, since only `action` asks for the room. They are needed for the records and for the check of section 8, where the planner and the summarizer are read apart from the reviewer although the summarizer sends the reviewer's stop list.

The two new names are not part of the first build. They are added by a later change of its own. Until it lands the planner call is recorded as `other` and the summarizer call as `review`, as today, and the rule of 4.1 holds without them, since neither of these kinds is `action`.

### 4.3 The request of a call that keeps IBM's limit

Such a call does not ask `room_of` and sends the caller's value unchanged, the same code path as on a row without the MCP.

### 4.4 A reply that still does not end

Nothing new is built. An action reply of a reference design, or any reply of the CausalDiagnosis agent, that does not end is cut by the wall limit of the episode. The episode ends as `wall`, the time is the agent's, and the per-row tables already sum `wall_limit` and `cut_replies` (section 2.3).

### 4.5 No measurement, no table, no new command

No measured limit, no table of limits, no rank rule, no rule of the start check and no subcommand. The only number in the rule is IBM's 500, already in the tree as the caller's value.

### 4.6 The records

`run.json` keeps `decoding.max_tokens` as one string that states the rule: the paper's 500, and on an action call the served context less the tokenize count of the prompt less 2 (the string `REPLY_ROOM` of the route, reworded). The decoding block keeps its keys, since tests compare it by dictionary equality and by key set. Each call record keeps its own `max_tokens`, kind and stop reason, as today.

### 4.7 The CausalDiagnosis agent

Unchanged. It sends no limit and no stop list. The cause of section 1 does not exist on the chat route. Approach 2 is the only rule that would treat all three designs alike, and it does not bind on the agent table.

### 4.8 The documentation

The sentences that state the room for every request change to the rule of 4.1, each page in its own words. The rule in one paragraph:

> On the rows with the CausalDiagnosis MCP, the two reference designs keep the decoding of their paper, at most 500 new tokens per reply, on every call except the action call of their ReAct agents. An action reply is the tool call or the answer that leaves the agent. It ends on the stop sequence of the ReAct format and may fill the served context, as every reply of the CausalDiagnosis agent may. The planner, the plan reviewer and the summarizer of Plan-and-Execute send no stop sequence that their prompts show, so in the published design the limit is what ends their replies, and the benchmark keeps it. A reply that outlasts the wall limit of the episode counts as the agent's own time on every row.

## 5. Edge cases

1. A plan cut at 500. `plan_steps` reads the whole steps. A step cut before its `#Agent` line is dropped, and a step cut inside its agent name runs on the first agent of the list. This is IBM's reader on IBM's limit and happens the same way on the row without the MCP. Where the cut falls on the current prompts is the check of section 8.
2. A review cut inside its JSON object. The plan reviewer is asked again, up to three times, and then the plan of the round is kept. A review is not a reply from which calls are read, so no episode ends for the cut. The same holds on the row without the MCP.
3. A summary cut at 500. The cut text is the run's answer, written to `answer.txt` (`CausalDiagnosis/experiments/episode_runners/run_episodes/agent_runs.py`).
4. The summarizer's retry. Text that runs on into the phrase of `NO_ANSWER` triggers a second and a third call. With IBM's limit each call ends within 500 tokens.
5. An action reply that does not end. The wall limit ends the episode as `wall` (4.4). It is counted per row.
6. An action reply that runs on after its call. It runs until one of its three stops appears, and the reader takes what it reads. The limit plays no part in this case.
7. No room left. `room_of` ends the run with the end `context` when the prompt leaves no room. Unchanged, and it now applies to action calls only.
8. A prompt that leaves less than 500 tokens on a call that keeps IBM's limit. The request is the one of a row without the MCP, so whatever happens there happens here: IBM's agents shorten their scratchpad before a call, and the engine treats a request that does not fit the same way on both kinds of row.
9. A served context below the minimum of the rows with the MCP: refused before the run as today (`SERVED_CONTEXT_MIN` in `sub_agent_registry.py`).
10. A new call kind in a later version of a design, or a call the route cannot name: it keeps IBM's limit, because the room is given by name to one kind. The default is the bounded one.
11. Rows without the MCP: no request changes (criterion 4).
12. The token clock: a reply that keeps IBM's limit charges at most 500 tokens of thinking, as on the row without the MCP. An action reply charges what it generated, as today.
13. Sampling runs and trained variants: the rule has no number that depends on the model or the temperature, so they use it as it is.
14. Another asset or another served model: nothing in the rule names an asset, a count or a threshold. The 500 is the caller's value and travels with IBM's code.
15. Runs played before the change: the change moves the code identity of both designs, so their episodes do not pool with those played after it.

## 6. Change list

- `CausalDiagnosis/frameworks/AssetOpsBench/agents/Agent_As_Tool_Paper/text_completion_route.py`: the tuple of the kinds that ask for the room, named once with its reason; `generate` asks `room_of` only for such a call on a route with `reply_room`; the string `REPLY_ROOM` states the rule (4.6); the comment at `PAPER_DECODING` and the module docstring follow.
- `CausalDiagnosis/frameworks/AssetOpsBench/agents/Agent_As_Tool_Paper/sub_agent_registry.py`: the comment that says every request asks for the room, and the docstring of `with_mcp`.
- `CausalDiagnosis/frameworks/AssetOpsBench/agents/Agent_As_Tool_Paper/sub_agent_runtime.py` (`request_settings`) and `CausalDiagnosis/frameworks/AssetOpsBench/agents/Agent_As_Tool_Paper/supervisor_runner.py` (`run_settings`): the docstrings that name the room of each request as `max_tokens`.
- `CausalDiagnosis/frameworks/AssetOpsBench/agents/Plan_Execute_Paper/runner.py`: the module docstring, which says that no request caps its reply.
- `CausalDiagnosis/frameworks/AssetOpsBench/agents/Plan_Execute_Paper/workflow.py`: no change expected; the agent names the route needs exist.
- Tests: new tests for criteria 2 and 3. Every edit of an existing test is a change of its own, made before the code change: the `max_tokens` assertions of `CausalDiagnosis/frameworks/AssetOpsBench/agents/Agent_As_Tool_Paper/tests/test_meta_agent.py` (with the docstring of `test_the_settings_name_the_step_limit_of_every_sub_agent`, and `test_a_prompt_that_leaves_no_room_ends_the_run_as_context_without_a_request`, which sends an action, since a thought now keeps the 500), `CausalDiagnosis/frameworks/AssetOpsBench/agents/Plan_Execute_Paper/tests/test_plan_execute_paper.py` (its docstring that says every request asks for the room too), `CausalDiagnosis/frameworks/AssetOpsBench/agents/tests/test_agent_as_tool_driver.py` and `CausalDiagnosis/frameworks/AssetOpsBench/agents/tests/test_plan_execute_driver.py`, and `test_on_a_run_with_the_mcp_every_request_asks_for_the_room_the_served_context_leaves_its_prompt` of `test_meta_agent.py`, renamed for the rule of 4.1 and listed by that name in `CausalDiagnosis/docs/challenges.md`. The docstring of `test_the_settings_blocks_have_the_same_keys_for_the_three_agents_and_are_the_values_of_their_accessors` in `CausalDiagnosis/experiments/episode_runners/tests/test_harness_rule.py`, which names the room of each request, follows the rule, and no assertion of that file changes.
- `CausalDiagnosis/docs/experiments.md` (the rows of `agent_as_tool` and `plan_execute`, the paragraph on the rows with the MCP and the row of `run.json`), `CausalDiagnosis/docs/challenges.md` (the row of the released Agent-As-Tool) and `CausalDiagnosis/frameworks/AssetOpsBench/reproduction/README.md`: the sentence on the room becomes the rule of 4.1.

Not changed by the first build: `CausalDiagnosis/utils/llm_backends.py`, `CausalDiagnosis/utils/model_reply_room.py`, the identity lists, the start check, the cluster jobs. No new file except tests.

Later, each as a change of its own:
- `text_completion_route.py`: the kind is read from the agent name and the stop list (4.2), with its parts of criteria 2 and 3 and of the verification of section 8.
- `CausalDiagnosis/utils/model_reply_room.py`: its docstring, which says that no client of this project caps a reply, states the rule of 4.1. The file is shared by every agent, so this edit moves the code identity of every agent, and it lands with a group of changes that moves them anyway.

## 7. Done criteria

1. One definition of the kinds that ask for the room: one assignment in the route file, and no table of limits in the tree.
2. Request bodies: a new test sends one call of every kind (the names of `KINDS`, and `planner` and `summary` once the later change of 4.2 names them) through a route with `reply_room` and through one without. For every kind but `action` the two bodies are equal. For `action` the `max_tokens` equals the served context less the tokenize count less 2.
3. Through the driver: one scripted episode of each design with the MCP (`Agent_As_Tool_Paper/tests/scripted_endpoint.py`), played by the driver that ships. Every recorded `max_tokens` is the caller's 500 unless the kind is `action`. After the later change of 4.2, every recorded call also has a kind other than `other`.
4. Rows without the MCP: every recorded request carries 500 before and after the change.
5. `run.json`: the decoding block has the same keys as before, `decoding.max_tokens` is one string that names the kind, and `CausalDiagnosis/experiments/episode_runners/tests/test_harness_rule.py` passes with no assertion edited.
6. Documentation and comments: a search for "asks for the room", "every request asks" and "room that the served" over `CausalDiagnosis/docs` without `CausalDiagnosis/docs/designs` and over `CausalDiagnosis/frameworks` finds only lines that state the rule of 4.1.
7. The tests of the two design folders, of `CausalDiagnosis/experiments/episode_runners` and of `CausalDiagnosis/agents` are green.

## 8. Verification design

End to end on the path that ships: criterion 3 plays one scripted episode per design with the MCP through the driver and reads the call records the driver wrote. The build plays no episode on a served model.

Property tests, with their invariants:
- For any prompt, any kind and any caller value, the `max_tokens` of the request is either the caller's value or `room_of(prompt)`, and it is the room exactly when the route has `reply_room` and the kind is `action`.
- On a route without `reply_room` the body does not depend on the kind.
- After the later change of 4.2, the kind of a call is a function of the agent name and the stop list alone, defined for every pair the two designs send, and no pair of a scripted episode maps to `other`.
- `room_of` is unchanged: served context less tokenize count less the margin, and no room ends the run with `context`.
- With an endpoint that honors `max_tokens`, no recorded reply of a kind other than `action` is longer than the caller's value.

Differential test, the main branch against the change on the same scripted episodes. Approved differences, and no other:
- On rows with the MCP, a request of every kind but `action` carries the caller's 500 where it carried the room.
- With the later change of 4.2 alone: the recorded kind of the planner call is `planner` where it was `other`, and the summarizer's is `summary` where it was `review`.
- The string `decoding.max_tokens` of `run.json` on rows with the MCP.
- The code identity of both designs.
Rows without the MCP show no difference.

Cheap checks first: lint of the route file, criteria 1 and 6, then the route tests, then the driver tests.

Owed after the build, on the first runs of the integrated tree with a served model, and outside the verdict of the build: the Plan-and-Execute episodes with the MCP are read for where the limit cuts a plan, and in particular whether a plan is cut before or inside its step that orders a repair. If it is, the planner's limit returns as a decision of its own. No number is set from those runs.

## 9. Risks

1. A plan cut at the limit can lose or misroute its step that orders a repair (edge case 1). Plan-and-Execute then cannot complete the repair, on the row with the MCP and on the row without it alike. The check of section 8 reads this on the current prompts.
2. A summary cut inside its answer leaves a shortened answer in `answer.txt`.
3. An action call can still run to the wall limit. Its claim to the room rests on the stop its prompt shows.
4. The choice of the kind that keeps the room is a design choice, even though no number is.
5. Identity: the change moves the code identity of both designs, so their episodes played before it do not pool with those after it. The later correction of the docstring of `model_reply_room.py` moves the identity of every agent.
6. A reader may ask why the CausalDiagnosis agent has no limit while the reference designs keep 500 on their internal text. The answer is the paragraph of 4.8: each design keeps the decoding it was published with, and nothing the environment reads is cut for either.
