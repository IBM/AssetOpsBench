# Time inside calls to tools outside the environment leaves the thinking clock

Status: settled, not built on this commit. This page is the whole design.

Base: the main branch as of this page. Every path and name below was checked on that tree.

## 1. The rule

In the clock mode that charges the agent's thinking by wall time (`generation_time`), the wall time spent inside calls to tools outside the environment, the tools of the CausalDiagnosis MCP among them, no longer counts as thinking, on every row and for every agent design, by one rule. Model generation inside such a call stays charged.

Two reasons. The CausalDiagnosis MCP pads every rebuild of its belief to the time of its slowest build, so that call time reveals nothing; charged as thinking, that padded time would charge the rows with the MCP alone and confound the contrast with and without the MCP. And the thinking charge should be the model's own time, as the `generated_tokens` mode already is, independent of the load of the machine.

## 2. The clock today, which the change extends

- Only `generation_time` charges wall seconds (`charges_wall_seconds` in `CausalDiagnosis/environment/Causal_Diagnosis_Environment/clock/wall_clock.py`). `generated_tokens` charges tokens; `declared` and `instant` charge no thinking.
- The chess clock (`CausalDiagnosis/environment/Causal_Diagnosis_Environment/clock/thinking_clock.py`; `catch_up` and `accrued_thinking` in `CausalDiagnosis/mcp_servers/Environment_Actions_MCP/episode_state.py`). A counted call k, one that reaches the environment's step, enters its service at e_k and is charged theta_k = |[u, e_k] \ B|, with u the cursor and B the union of the credited segments on record: the first start of each server (credited for the processor time of its main thread) and every failed model attempt with its wait (`model_failures.jsonl`, written by the benchmark's model client in the agent's process, `CausalDiagnosis/utils/model_failures.py`). The cursor then moves by the processor time of the service alone.
- Everything else between two counted calls is charged, the calls of the CausalDiagnosis MCP included. The MCP's own instructions say so (`CausalDiagnosis/mcp_servers/Causal_Diagnosis_MCP/main.py`), and so do `CausalDiagnosis/docs/causal-diagnosis-mcp.md` and `CausalDiagnosis/docs/README.md`.
- A stepped call line of the transcript names the byte offset of the failure ledger that its clock read (`failures_read`), and the replay check feeds the recorded ledger up to that offset before it replays the call (`CausalDiagnosis/experiments/run_verification/replay_check/episode_replay.py`).

The arithmetic already takes a union and floors at zero (`merged` and `uncovered` of `thinking_clock.py`). The design adds one kind of credited segment and the plumbing that brings it to the clock. `thinking_clock.py` needs no code change, only its docstring.

## 3. Which calls are inside the environment

**The rule.** A tool call is inside the environment when the server that serves it is an action server of the run's server set: a server that steps the episode's engine through its state file. These are the rig's action server on the rig set, and the servers that a declared tool surface lists with the episode's state file on the AssetOpsBench rows. In code, the action servers are what `registered_servers` of `CausalDiagnosis/experiments/episode_runners/servers_of_a_run.py` returns for the server set with nothing added. Every server that the driver starts for the run beyond its action servers stands outside the environment, and every call to it is an outside call. Today the one outside server is the CausalDiagnosis MCP. The rule reads the server set as the driver composes it, since the rig set is no declared surface.

**Why the server's role and not "the call took a step".** The transport cannot see whether a call stepped until the answer comes back, and the clock needs a record at the moment of sending, for a call that spans an environment call. While an episode runs the two readings agree: every call to an action server steps, a refused or unlisted call included, and a call after the end charges nothing under either. So the rows without the MCP keep identical charges. The rule needs no list of names: a new server that a run adds beyond its action servers is outside without being named, and the rule reads servers, not agent designs.

The rule rests on one invariant of the action servers: every call of an action server takes a step while the episode is open. A run check names a call line of an action server that did not step while the episode was open (run check 4 of section 8).

**Siblings.** `Runtime.answered` of `CausalDiagnosis/frameworks/AssetOpsBench/agents/Agent_As_Tool_Paper/sub_agent_runtime.py` counts the counted calls of a run by the server's name, every call but those of the CausalDiagnosis MCP, and it decides the no_call steps. It is changed to read the same set of action servers, with a test that both definitions agree on every registered server set. Whether the change leaves the count of every run as it is today, on server sets beyond the registered ones included, is judged when the build is verified, and this page makes no claim on it. The clause of the clock text (section 7) is keyed on `EpisodeConfig.diagnostics_server`, while the transport binds on the run's servers; the driver builds the run's servers from that same field, so the two agree by construction, and a test asserts that the clause stands exactly where the driver binds an outside server.

## 4. Where the time is measured and how the environment receives it

**Measurement point.** `EpisodeSessions.call` in `CausalDiagnosis/agents/utils/mcp_sessions.py`, the benchmark's one tool transport. Every design that a table reads passes through it: the CausalDiagnosis agent's controller, both AssetOpsBench ports through the shared runtime, the MCP follower and the reference policy episodes. IBM's vendored code stays byte-equal.

Two more callers must meet this point:

- The scripted wiring check (`CausalDiagnosis/frameworks/AssetOpsBench/agents/scripted_wiring_check.py`, a policy without a model) plays IBM's released Plan-Execute runner, whose executor opens one client and one server process per call in one function, `_call_tool`. A wrapper of `_call_tool`, set at run time from `scripted_wiring_check.py`, writes the same lines with IBM's bytes unchanged, as `mcp_sessions.py` already wraps the process start of the MCP client. The wrapper is inert without a binding. Since `_call_tool` spawns, initializes and calls in one function, each span holds a server start. The check plays no grid line and no table reads it.
- The general agent (`CausalDiagnosis/agents/Causal_Diagnosis_Agent_next`) sends its tool calls through `EpisodeSessions.call`, with a test of its entry once it lands.

**Readings.** s = `time.monotonic()` immediately before the call goes to `session.call_tool`, after the three refusals that send nothing (no server of that name, sessions closed, deadline passed); r = `time.monotonic()` in the `finally` of the same method, which runs for an answer, an answer marked as an error, a transport error, a cancellation and the deadline. The close line carries the outcome (answered, answered as an error, transport error, cancelled, deadline). Both readings are on the host's monotonic clock, which the clock already compares across processes.

**Channel.** A ledger `outside_calls.jsonl` in the episode folder, beside `model_failures.jsonl` and `generated_tokens.jsonl`, appended under its file lock by a new module `outside_calls.py` under `CausalDiagnosis/utils`, the sibling of `model_failures.py`. It holds three kinds of lines:

- an outside call: `{"kind": "call", "id", "pid", "server", "tool", "open": s}` when the call is sent and `{"kind": "call", "id", "close": r, "outcome"}` when the transport hands the result back;
- a model request of the benchmark's model client: `{"kind": "request", "id", "open": a}` written before the request is sent and `{"kind": "request", "id", "close": b}` in the `finally` (section 5);
- the opening of an outside server: `{"kind": "opening", "id", "pid", "server", "open"}` when the transport starts its process and the matching close after its listing. An opening is credited like a call.

The driver names the outside servers for the episode as it names the folder of the token ledger, and only where `charges_wall_seconds(config)` holds and the run has an outside server; the transport and the model client write nothing otherwise. The file comes into being with its first line, so a row without an outside server has none. The servers read it in `catch_up` from a byte offset, as they read the failure ledger; a stepped call line names the offset its clock read (`outside_read` beside `failures_read`), and the replay check feeds the recorded ledger up to that offset before the call.

**Binding.** A module global and no `ContextVar`, by the precedent of the two bindings of an episode that the agent's process already holds, the folder of the token ledger (`CausalDiagnosis/environment/Causal_Diagnosis_Environment/clock/token_clock.py`) and the deadline (`CausalDiagnosis/utils/model_request_retry.py`), under the rule that one process plays one episode at a time. The docstring of `outside_calls.py` states this reason.

**Trust.** The ledger is written in the agent's own process, by the benchmark's transport and model client, the class of record that the failure ledger and the token count already belong to. The server-written call lines of the transcript bound the number of spans of each outside process (run checks 2 and 3); they carry no clock reading, so the length of a span rests on that trust class alone.

**No agent can read it.** No tool serves a file of the episode folder, the CausalDiagnosis MCP reads the released evidence and its own predictions, and no answer, receipt, notification or board line carries a duration. The ledger stays out of `transcript.jsonl`, which server code alone writes, and sits in the root of the episode folder beside its two siblings, not in the hidden part, because the replay check feeds it and a published run keeps no hidden part.

**Not on the server side.** The server's call wrapper (`transcribed` in `CausalDiagnosis/mcp_servers/utils/transcript_hooks.py`) sees every call from any client, but it misses the transport and the client's parsing of a large answer, keeps crediting a call that the agent gave up while the server works on, cannot close a call whose server died, and would change the outside server's transcript lines in every clock mode.

## 5. The exact charge

All on the monotonic clock of the host, all on record at the entry e_k of counted call k. u_{k-1} is the cursor after call k-1, moved by the unchanged rule. S_k is the union of the credited first starts and F_k the union of the failed model attempts with their waits, as today. O_k is the union of the outside spans: every closed span [s_j, r_j], and every open span as [s_j, e_k]. M_k is the union of the agent's model requests: every closed request [a_i, b_i], and every open request as [a_i, e_k].

B_k = S_k ∪ F_k ∪ (O_k \ M_k), and theta_k = |[u_{k-1}, e_k] \ B_k|, zero when e_k <= u_{k-1}.

The order of the set operations matters. The request intervals leave the outside spans only, and the union with the starts and the failed attempts comes after: a failed attempt is a model request too, so subtracting M_k from the whole union would start charging failed attempts on the rows with the MCP. In words: the wall time between two environment calls, less the existing credits and less the time inside outside calls in which no model request of the agent is open, never below zero. The identity of the clock (the charges sum to the time from the handover to the last cursor less the measure of the credited time) holds.

**Why the request lines are written when they happen.** A span that is open at e_k is credited up to e_k. If model intervals were written only on the close line of the span, the model time inside it would never be charged, since by the time the close line lands the cursor has passed e_k. The benchmark's model client already marks each request open and closed (`_phase` of `model_request_retry.py`); under the binding it also writes the open line before the request is sent and the close line in the `finally`. Every request in flight at e_k is therefore on record and charged up to e_k. The price is that the time to write the line counts as request time, an overcharge bounded by one locked append. A close line that comes late makes a request look open up to e_k, which charges more, never less. Every model call of the designs passes `_phase("request")`. The judge calls the model after the episode, when no binding is on.

| Case | What the clock does | Reason |
| --- | --- | --- |
| an outside call between two counted calls | its whole span leaves the charge | the span lies in B |
| parallel or overlapping outside calls | their union is credited once | the segments are merged before the measure |
| an outside call that overlaps a server start or a failed model attempt | the union, never twice | the same |
| an outside call that spans an environment call | credited up to e_k while open, less the requests on record; once closed, the part after the cursor is credited at the next counted call | the open line is on record before e_k, and every charge starts at the cursor |
| a model request inside an open span at e_k, closed or still open | charged at k up to e_k; a request still open goes on being charged at the next call | its open line was written before it was sent |
| a call still open at the harness finish or at a cut at the wall limit | credited up to the reading of `accrued_thinking` at the finish stamp (`finish_stamp` of `harness_rule.py`) | the stamp is where the driver charges |
| a give-up by the transport (the deadline, a cancellation, a timeout of a design's own) | the span ends at the give-up | the `finally` of `EpisodeSessions.call` |
| an answer marked as an error | an outside call like any other | the agent waited for it |
| a call refused before sending | no span | nothing was sent |
| an outside server that dies inside a call | the transport raises at once, and the span closes with the outcome transport error | the `finally` |
| the agent's process dies with a call open | the open span is credited up to every later reading | no agent thinks after its process is gone |

All three designs and the follower are sequential at this point: no model request is open while one of their tool calls is in flight. So subtracting the requests changes no charge today, and it decides what a later design that generates while a tool runs gets: that time stays charged.

**The opening of an outside server.** The span from the spawn of the outside server to the end of its listing is credited whole, measured by the same transport. The start credit of an action server stays by processor time.

**The wall limit does not move.** The wall limit of an episode stays the wall budget of the agent with its tools, as for failed model attempts today. The deadline is read again at every expiry; an open outside span that moved the deadline would push back the deadline of its own call as fast as time passes, so a call that never answers would never be given up.

**The padding of the MCP stays in this change.** After the change no text that a model reads carries the duration of an outside call on any clocked row, so the padding defends against a reader of wall time that no design has today and costs wall time alone. Its removal, with its margin, is a later change of its own, together with a check that no text an agent reads carries the time of an outside call.

## 6. What stays the same

- `declared`, `instant` and `generated_tokens`: the driver names no outside server, the transport and the model client write nothing, `catch_up` reads no ledger (the read is gated on `charges_wall_seconds`), and the clock text gains no clause. Every charge stays the same.
- `generation_time` runs whose configuration lists no outside server, the three rows without the MCP among them: no ledger file, no new state key and no new line field (the state keys come in by `setdefault` with the first ledger line, and `outside_read` is written only once the file exists). A `generation_time` run of the rig set whose configuration lists the diagnostics server but opens the rig's action server alone, such as a reference policy, takes no span and holds no ledger.
- In both groups the files of the episode folder, the header and the cells of `scores.csv` and the clock block of run.json keep their bytes. The credit is kept in `episode.json` alone (state keys for the outside seconds, the outside cursor, and the open spans and requests, none of them inside the credited seconds of today), and `clock_cells` and `clock_totals` stay as they are. run.json changes where it records the code, as for every code change.
- `STATE_FORMAT` stays. The new keys are optional and absence means no credit, so an older state file reads as before.
- Invariant digests: no family plays an outside call through the transport. Three kinds of key move: the digest of the fitted models with their code field (the MCP package changes, so the models are fitted again); every key that digests the profile or the released evidence of a `generation_time` preset whose configuration lists the diagnostics server (the clause of section 7); and every key that digests a tool listing of such a preset, or a prompt built from one (the reworded description of section 7). The build takes the exact list from `--check --detail`, expects it to name only keys of these three kinds, and expects every other key unchanged. The rules keys of the labels and the grades never take the clause, since both are computed on a declared clock.
- Unchanged everywhere: the briefing; every tool description outside the `generation_time` rows with an outside server; the contract's clock text outside those rows; receipts, notifications, the board, the answers of the CausalDiagnosis MCP, the configuration bytes, the episode plan and seeds, the token clock, and the wall limit.

## 7. Texts

**The instructions of the CausalDiagnosis MCP** keep their text up to "these tools never change the {noun} and move no clock themselves." and replace the last sentence by: "Where the clock of the episode counts the seconds between two calls of the action servers, it leaves out the seconds in which the agent waits for a call to these tools." The text is served in every clock mode, and the new sentence holds in each, since its clause names the mode it speaks of. The package docstring of `CausalDiagnosis/mcp_servers/Causal_Diagnosis_MCP/tools/__init__.py` states the rule in one sentence.

**The contract's clock text.** On a `generation_time` configuration that lists an outside server alone, `clock_block` of `CausalDiagnosis/environment/Causal_Diagnosis_Environment/env.py` adds one clause to the `generation_time` entry of the clock modes, after "of every failed attempt of a model request": ", and on this row also of the time in which the agent waits for a call of the diagnostics server with no model request of its own open". `clock_block` already replaces the token mode's text, so no other configuration changes. The clock of the texts an agent reads stays the clock as built.

**The description of `get_current_time`** (`CausalDiagnosis/environment/Causal_Diagnosis_Environment/clock/time_tools.py`). On a `generation_time` configuration that lists an outside server alone, its sentence becomes "In the generation_time clock mode the seconds between your calls, not counting the time you wait for a call of the diagnostics server, and in the generated_tokens clock mode the seconds_per_token of every token you generate between them, add up, and every full think_seconds_per_cycle of them moves the clock one cycle before your next call runs.", the rest of the description unchanged. The server's build chooses it from the configuration it is handed, as the description of `wait_for_notification` already varies with the asset. Without the reword, an agent that reads "your calls" as the counted calls alone would be told that waiting for the MCP moves the clock, an error on the rows with the MCP alone.

**Docstrings and pages.** The docstring of `thinking_clock.py` names the three kinds of credit. The docstring of `thinking_cycles` in `CausalDiagnosis/evaluation/result_tables/tables_from_runs/episode_fields.py` says "from the wall time between calls less its credits". The docstring of `suspect` in `CausalDiagnosis/experiments/cluster_runs/run_health_checks.py` adds the outside calls. The walkthrough sentence of `CausalDiagnosis/episode_viewer/walkthrough/part_hidden.py` says "of the S seconds charged between the calls". The pages `CausalDiagnosis/docs/README.md`, `CausalDiagnosis/docs/causal-diagnosis-mcp.md`, `CausalDiagnosis/docs/metrics.md` (the definition of the thinking time, its formula and the sanity relations), `CausalDiagnosis/docs/environment.md` (the chess clock and the `generation_time` row), `CausalDiagnosis/docs/environment-actions-mcp.md` (the ledger and `outside_read`), `CausalDiagnosis/docs/experiments.md` (the thinking table, the run checks) and `CausalDiagnosis/docs/challenges.md` state the new rule.

**Reports.** The table `THINKING` (`table_declarations.py`) gains one column, the outside seconds credited, read from `episode.json`, and its rest column reads serving and the harness (`thinking_split`). The explorer's `clock_of` (`CausalDiagnosis/episode_viewer/explorer/data.py`) reads the outside seconds, and the sentence of the thinking chip adds "and N s waiting for tools outside the environment did not count" on a row that has them. The performance profile keeps its fields, since a new field there would change the header of its export in every mode.

## 8. Run checks

1. A process named outside that wrote a stepped call line is refused by name.
2. An outside process whose call lines in the transcript outnumber its spans is named as a warning, the mark of a design with a transport of its own, whose outside time then stays charged.
3. An outside process whose answered spans outnumber its call lines is refused by name, since every answered call of a server process gets one server-written line.
4. A call line of an action server that did not step while the episode was open is named.
5. On a row with request lines, fewer request openings than model calls in `llm_calls.json` is named.

## 9. Change list by file

New: `outside_calls.py` under `CausalDiagnosis/utils`. Changed:

| File | Change |
| --- | --- |
| `CausalDiagnosis/agents/utils/mcp_sessions.py` | the readings and the lines of section 4 |
| `CausalDiagnosis/utils/model_request_retry.py` | the request lines under the binding |
| `CausalDiagnosis/mcp_servers/Environment_Actions_MCP/episode_state.py` | the ledger read in `catch_up`, the charge of section 5, `outside_read` |
| `CausalDiagnosis/experiments/episode_runners/run_episodes/play_one_episode.py` | the binding of the outside servers |
| `CausalDiagnosis/experiments/run_verification/replay_check/episode_replay.py` | feeds the ledger up to `outside_read` |
| `CausalDiagnosis/experiments/run_verification/invariant_digests.py` | the volatile keys of the ledger |
| `CausalDiagnosis/evaluation/result_tables/tables_from_runs/episode_fields.py` and `table_declarations.py` | the column of the outside seconds, the rest column |
| `CausalDiagnosis/experiments/cluster_runs/run_health_checks.py` | the five run checks of section 8 |
| `CausalDiagnosis/frameworks/AssetOpsBench/agents/scripted_wiring_check.py` | the wrapper of `_call_tool` |
| `CausalDiagnosis/frameworks/AssetOpsBench/agents/Agent_As_Tool_Paper/sub_agent_runtime.py` | `Runtime.answered` reads the action servers of the run |
| `CausalDiagnosis/episode_viewer/explorer/static/app.js`, `CausalDiagnosis/episode_viewer/explorer/data.py`, `CausalDiagnosis/episode_viewer/walkthrough/part_hidden.py` | the clock sentences |
| `CausalDiagnosis/mcp_servers/Causal_Diagnosis_MCP/main.py` and `tools/__init__.py` | the instructions and the docstring |
| `CausalDiagnosis/environment/Causal_Diagnosis_Environment/clock/thinking_clock.py` | docstring |
| `CausalDiagnosis/environment/Causal_Diagnosis_Environment/env.py` and `tool_contract.json` | the clause of the clock text |
| `CausalDiagnosis/mcp_servers/Environment_Actions_MCP/main.py` and `clock/time_tools.py` | the conditional description of `get_current_time` |
| the docs pages of section 7 | the rule |

Not changed: `CausalDiagnosis/performance/stage_profile.py`, whose profile keeps the outside seconds in its rest, as its stage of the diagnostics client already shows.

The MCP package changes, so its code digest moves and the models and grades are fitted again. `thinking_clock.py` and `env.py` are under `CausalDiagnosis/environment`, so the label code digest moves and the label tables are computed again; the label values do not move. The agent identity of every design moves, since `mcp_sessions.py` is in the run identity lists.

The two frozen tool listings of the general agent's tests (`CausalDiagnosis/agents/Causal_Diagnosis_Agent_next/tests/data/listing_aob_real_time.json` and `listing_rig.json`) hold today's description of `get_current_time` on a `generation_time` preset with the diagnostics server. No test compares them with a live server. The build retakes them from the built servers or marks them as listings of the tree before this change.

## 10. Tests with red controls

Every red control fails on the tree before the change and is green on the built one. All recorded readings are synthetic, in the style of `CausalDiagnosis/mcp_servers/Environment_Actions_MCP/tests/test_chess_clock.py`.

1. A planted outside span [H+2, H+9] between two counted calls lowers the next charge by exactly 7 s. Red: the planted ledger is ignored.
2. A slow model step still charges. (a) A counted call 30 s after the cursor with no outside span is charged 30 s, on both trees. (b) A closed span [H+2, H+9] with a request [H+4, H+6] gives 30 - 7 + 2. (c) The spanning case: a span open since H+2, a closed request [H+3, H+4] and a request open since H+6, counted call at H+8: O \ M = [H+2, H+3] ∪ [H+4, H+6], so the charge is 8 - 3 = 5 s. Red: the old tree charges 30 s in (b) and 8 s in (c); a clock that read request intervals only from the close line of the span charges 2 s in (c), and a model client that withholds its request lines until the close charges 3 s.
3. Parallel and overlapping calls: spans [2, 6] and [4, 8] credit 6 s once. Red: the sum.
4. A call that spans a counted call: open at H+2, counted call at H+5 charged 2 s; closed at H+9, the next counted call charged without [cursor, H+9].
5. An open span without an end: `accrued_thinking` at H+20 with a span open since H+15 gives 15 s and writes nothing.
6. The identity on random plays, extended with open and closed outside spans and requests.
7. What stays the same: the same ledger under `generated_tokens` changes no charge; under `declared`, `instant` and `generated_tokens`, and on a `generation_time` run whose configuration lists no outside server, on either surface, the driver binds nothing and the folder holds no ledger, no new state key and no `outside_read` field; a rig-set policy run whose configuration lists the diagnostics server leaves no ledger; the header of `scores.csv` and the clock block of run.json equal the base; `invariant_digests --check` names only the three kinds of key of section 6. Control: the same span under `generation_time` changes the charge.
8. The transport, with real stdio servers: a call to a named outside server writes one open and one close line with its outcome; an error answer, a server killed inside the call, a give-up at the deadline and a cancellation each close the span with their outcome; a call to an action server and a call refused before sending write nothing.
9. Through the driver that ships, every design: `play_one_episode.py` with real server processes on a `generation_time` preset with the MCP, once for the CausalDiagnosis agent (scripted backend), Plan-Execute and Agent-As-Tool (the scripted completion endpoint of `CausalDiagnosis/frameworks/AssetOpsBench/agents/Agent_As_Tool_Paper/tests/scripted_endpoint.py`, with scripts that route a step or a sub-agent to the MCP) and the follower, and once on the row without the MCP. (i) Every stored thinking charge equals an independent recomputation from `transcript.jsonl`, `model_failures.jsonl` and `outside_calls.jsonl`. (ii) The seconds credited to each outside call are above zero and at most the duration that the design's trajectory records around the same call. (iii) The row without the MCP has no ledger and the old formula recomputes its charges. (iv) Run check 5 names nothing. (v) On the row with the MCP the clause of section 7 stands in the profile answer and in the released evidence, and the reworded description in the task server's listing; on the row without the MCP neither stands. Control: a scripted model request that sleeps is charged its time on both trees.
10. Replay: the replay check replays a `generation_time` episode with outside spans and requests, thinking charges equal. Red: a replay that does not feed the ledger reports the mismatch.
11. The five run checks of section 8, one planted case each.
12. The timing tests of the MCP's padding run unchanged.
13. The opening of an outside server is credited whole and leaves run checks 2 and 3 unchanged; the start credit of an action server stays by processor time.
14. Roles and no names: a made-up surface with made-up servers and a made-up extra server, through `registered_servers`: the extra server is outside, the surface's servers are inside, and no name of today's servers enters the rule. On every registered server set and clock mode, the clause and the reworded description stand exactly where the driver binds an outside server.
15. The wall limit unmoved: `WallLimit.deadline()` is the same with and without outside spans on record.
16. The instructions of the MCP: `test_the_instructions_do_not_say_that_a_call_takes_no_time` of `CausalDiagnosis/mcp_servers/Causal_Diagnosis_MCP/tests/test_server.py` asserts the new sentence, refuses the old one and keeps its refusal of "takes no time".
17. The clock sentences of the explorer and the walkthrough (`CausalDiagnosis/episode_viewer/tests/test_explorer.py`, `CausalDiagnosis/episode_viewer/tests/test_walkthrough.py`): the outside seconds on a row that has them and the old sentence on a row that has none; "seconds charged between the calls" in the walkthrough.
18. The scripted wiring check: a `generation_time` run writes a span for each of its calls of the diagnostics server, each span holding the start of its server process; no line without the binding.
19. The contract's clock text: `test_the_clock_states_the_counted_call_the_handover_and_the_credits` of `CausalDiagnosis/environment/Causal_Diagnosis_Environment/tests/test_time_tools.py`, extended on both surfaces: the clause on a `generation_time` configuration with an outside server, and today's bytes on every other configuration.
20. The description of `get_current_time`: `test_the_clock_and_the_time_tool_say_that_the_seconds_of_thinking_add_up`, extended: the reworded description on a `generation_time` configuration with an outside server, still holding "add up", `think_seconds_per_cycle` and both mode names, and today's text on every other configuration; on such a run the listing hash of run.json, the hash of the transcript's list line of the task server and the replay check agree.

Tests 16, 17, 19 and 20 change existing test files; the others are new. The existing clock tests (`test_chess_clock.py`, the generation_time tests of the action server, the metering layer, the token clock, the resume and harness rule tests, the replay check and the invariant digests) run as regression.

## 11. Build order

1. A clone of the base; every red control of section 10 fails where it applies.
2. The ledger module, the transport and the request lines of the model client, with test 8.
3. The clock in `episode_state.py` and the driver binding, with tests 1 to 7, 13 to 15 and 9.
4. Replay, digests, the run checks, the reports and the explorer (tests 10, 11, 17).
5. Texts (tests 16, 19, 20), the docstrings and the docs pages; the models refitted and the grades and labels recomputed before the regression folders run.
6. The wrapper of the scripted wiring check (test 18).
7. The regression folders green.

## 12. Residual charges that stay

No text should say that the confound is removed. These stay:

- The outside calls, the padding among them, use part of the wall budget of an episode on the rows with the MCP alone; the cut share per row reports it.
- The harness code around an outside call (parsing its answer after the transport returns, the board's update, the next prompt) stays charged. On the rows with the MCP the answers are longer, so this time and the prefill of the longer prompts are larger. The prefill is model time and charged.
- The agent's own code that runs while it waits inside an outside span is credited; in the three designs that code is the transport waiting for the answer.
- The length of a span rests on the trust class of the agent-process records; the server's call lines check the count of spans, not their length.
- The writes of the ledger itself on the rows with an outside server: every model request takes two locked appends, and the close line of each outside call is written after its end reading. That time is charged on those rows alone, bounded by one line write each.
