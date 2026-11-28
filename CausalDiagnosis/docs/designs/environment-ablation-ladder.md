# The layered ablation of the environment, the time reminder, and the two clocks

Status: settled, not built. The budget of section 4.10 follows a rule of the design of the environment constants that is settled and not built either. The time tools on every row with a clock are a settled rule of this page; how the listing is built for them is designed with the bounded waits ([waits-and-notices.md](waits-and-notices.md), section 4.10). On the rows with the CausalDiagnosis MCP the two IBM designs do not list `summarize_changes_since` (`withheld_tools`), so the change summary of sections 4.1 and 4.3 stays on those rows for the `causal` agent alone. The page names functions and texts, not lines.

Base: the main branch as of this page. Every path and name below was checked on that tree, except the names that this design adds (`time_reminder`, the arm preset, the item presets and the table of the item ladder) and the inbox of a step without a tool call (`deliver` and `take` of the idle hook), which the bounded waits and notices design adds. The build follows that design and the agent switch registry of [program-plans-and-ladder.md](program-plans-and-ladder.md).

## 1. Problem

The ablation of the environment adds its five big layers one at a time: priced reads and writes, the real-time clock, the advanced real-time clock, the repair rules, and deterioration with failure. Each big layer turns on several mechanisms at once, so a step of the ladder cannot say which mechanism moved an outcome. The rows without the CausalDiagnosis MCP play only the base layer, the full environment and a few arms, so the table of the ladder has three columns where the comparison has six. Time is shown to each design in a different place, and two clocks drive the environment, while only the big rungs have a twin under the second clock. This page designs the ladder of items inside every big layer, the six rows on every rung, the time reminder as one arm, the record of the second clock, and the agent side of the ladder, as one plan in which no line is counted twice.

## 2. The settled answers this design applies

| Question | Answer | Applied in |
| --- | --- | --- |
| The time reminder | Off in every registered preset. One arm plays it on, with the line at the end of every model request of every design | 4.2 |
| What the line states | The cycles left before the horizon and the steps left. No smaller ladder of its parts | 4.2 |
| Who plays the arm | The six rows on the full environment, and the comparisons of the registered families `h1_top` and `h2_prime` are read again on it as a robustness check | 4.2 |
| The big layers | The five big layers stay, with item ladders inside | 4.3 |
| The order of the items | The order rule of 4.3, with a guard for a free read under a money unit. Labels and grades of existing configurations stay byte for byte | 4.3 |
| The share of the test set | Every item rung plays the full test set. The first read is a cut look at the share 0.05 of the grid, then raised to a whole share | 4.4 |
| Who plays the ladder | All six rows play every rung | 4.4 |
| Tests on the item steps | Tests are registered only at the big layers. The item steps report their effect and interval, and the table checks that the item steps of a layer add up to the layer | 4.5 |
| The two clocks | Every wall-clock episode records what the token clock would have charged. Twin lines under the token clock stand on the big rungs only, for all six rows | 4.6 |
| The agent ladder | The three rungs of the agent study that add two parts at once are split | 4.7 |
| The revise-once switch and the line without the declaration tool | Each played by the six rows | 4.7 |
| A limit and an open work order | A limit of the environment is a deadline, a limit of the harness settles, stated in the paper and the docs | 4.8 |
| The table of record | It stands in the body of the paper in place of the current ladder table, which moves to the appendix. The table of the five layer tests keeps its pooled column and its Holm decisions | 4.9 |
| The time tools | Served by the environment on every row with a clock, for the three designs without the MCP too | 4.1 |
| The repair manual and the change summary | `lookup_fix` and `summarize_changes_since` stay on the rows with the MCP. The paper states that the MCP side holds them too | 4.1, 4.3 |

Fixed rules that are no item and no line: every wait is bounded, a timeout below 1 is refused, and a wait without its timeout is a format error that ends the episode ([waits-and-notices.md](waits-and-notices.md)); a step without a tool call delivers its notices before the next model request (the same page); one format error ends the episode ([format-errors.md](format-errors.md)); the reply limits of the reference designs ([reply-limits-reference-designs.md](reply-limits-reference-designs.md)); and the credit of the time of outside tool calls ([tool-time-clock.md](tool-time-clock.md)).

## 3. Current behavior

### 3.1 Two tool levels, set in one function

- Every AssetOpsBench row registers four servers, iot, fmsr, wo and task. The task server is the rig's action server under another name: its entries are filled from the rig's contract and its tool definitions are built from the rig's action server.
- What a row lists of the task server is set by `tools_for` in `CausalDiagnosis/frameworks/AssetOpsBench/tool_servers/aob_tool_contract.py`. A task tool is listed when its contract row is on (`layers.lists_tools`, where the row real_time lists its tools when `config.time_tools` is true), and on a row without the MCP only the four names of `FRAMEWORK_LEVEL_ACTIONS` are kept: get_asset_profile, submit_diagnosis, declare_insufficient_evidence and finish.
- `aob_tool_contract.json` states the two levels in words and gives every task tool its row: get_current_time and wait_for_notification on real_time, lookup_fix on repair_rules, summarize_changes_since on base.
- The readers of `tools_for` are the metering layer, the tool surface, the briefing and the tool table of the asset profile. A call of a tool that the row does not list is refused and counts as a step.
- `test_tool_levels.py` writes the two levels out by hand and pins the grid files and presets, and `registered_analysis.json` states the levels in a hand-written sentence (`tool_levels`).

### 3.2 Every text an agent reads follows the listing

- The briefing of the AssetOpsBench rows asks `tools_for` for every time sentence (`_serves`, `_cycles_run`, `_time_sentence`, the task lines, the receipt sentence and the procedure of the highest instruction level).
- Both reference ports build TaskAgent from the tools it holds: its description names the clock only when both time tools are held, and it shows one example per tool it holds (`_per_tool` of `sub_agent_registry.py`). The supervisor's examples name no time tool.
- The CausalDiagnosis agent reads the listing through `Surface.serves` (`causal_diagnosis_agent_surface.py`): the wait sentence or the text for a row that serves no wait, the opening read of the time, the kinds a row does not serve (`tool_surfaces.py`), and the prompt pairs applied on such a row (`prompts.py`).

### 3.3 Who plays what today

- `LADDER_ROWS = MCP_ROWS` in `CausalDiagnosis/experiments/table_definitions/experiment_tables.py`: the ladder is played by the three designs with the MCP. The arms of the layers and En6 are placed on the full environment for the three designs without it (`ABLATION_PLACES`, `ARM_PRESETS`). `played_cells` knows the main table, the ladder for the rows with the MCP, and the full environment for all six.
- In `grid_agents.txt` the four middle big rungs are played by the rows with the MCP alone, deterioration by all six, deterioration_failure_off by the three rows without the MCP, and the token twins of the clocked big rungs by the rows with the MCP, with the token twin of the full environment played by all six.
- The leaderboard refuses a row without the CausalDiagnosis MCP on a middle rung outside the place of a supporting ablation (`leaderboard.py`).
- No layer module declares its items.

### 3.4 Time shown to a model

- No switch `time_reminder` exists, and no envelope or receipt holds `cycles_left`. Every receipt of the metering layer holds `steps_left`, and on a row with a clock the `cycle` too (`_close` of `metering_layer.py`), and the status of the action server holds it as well. The horizon stands in the question (`_limits_paragraph` of `briefing.py`).
- What each model call holds differs by design. The planning turn of the CausalDiagnosis agent shows the cycle, the horizon, the cycles left and the steps left on its board. A step agent of Plan-and-Execute and a sub-agent of Agents-as-Tools hold the steps left and the cycle in their own receipts, and not the horizon, since they read their step text and not the question. The planner, the reviewer and the summarizer of Plan-and-Execute and the supervisor of Agents-as-Tools hold the horizon from the question and no receipt.
- All three runners open their tool sessions through one module, `CausalDiagnosis/agents/utils/mcp_sessions.py`.

### 3.5 The share of the test set and the two clocks

- A share below one replicate of the test set is a cut look: replicate 1 on the first start combinations of a seeded coverage order (`DEFAULT_FRACTION` and `FRACTION_RULE` in `start_state_seeds.py`). Its runs carry `--fraction` and stand in rows of their own, and a read at a cut prints estimates without interval or standard error. A whole share r/5 reads the replicates 1 to r and prints intervals, and the registered tests run only at the fraction of record, `counting.fraction_of_record` of `registered_analysis.json` (`CausalDiagnosis/docs/experiments.md`).
- Both thinking modes turn their seconds into cycles by one rule (`think_cycles` in `clock/wall_clock.py`). A call is charged either the seconds of the chess clock or the tokens generated since the previous call times `seconds_per_token` (`step` of `CausalDiagnosis/mcp_servers/Environment_Actions_MCP/episode_state.py`). The ledger of generated tokens exists only in the `generated_tokens` mode (`clock/token_clock.py`, opened in `play_one_episode.py`).

### 3.6 The registered analysis

- `registered_analysis.json` holds primary groups with one Holm over the sum of their families, secondary families with a Holm inside the family, of which `layers` is one (one test per big layer, pooled over the three rows with the MCP), supporting ablations, which keep a Holm of their own over the tests they hold and decide nothing, and descriptive tables with no test, among them `policy_layers` and `switches`. Holm runs over the registered size of a family, and the floor rule marks a test uninformative and keeps it in its family.
- The interval is the percentile bootstrap that resamples whole start combinations, and the test is the two-sided sign-flip test over whole start combinations.

## 4. Design

### 4.1 The time tools on every row with a clock

The two time tools, `get_current_time` and `wait_for_notification`, are served by the environment itself, through its action server, on every row with a clock, the three designs without the MCP included. No new MCP server is added. `lookup_fix` and `summarize_changes_since` stay on the rows with the MCP. The listing follows a level declared per task tool in the tool contract, so the tuple `FRAMEWORK_LEVEL_ACTIONS` and its readers go, and every text of section 3.2 follows the listing by data. The file-level design is written with the bounded waits ([waits-and-notices.md](waits-and-notices.md), section 4.10).

What this changes on the ladder:

- From the rung of the real-time clock upward, the rows without the MCP list the two time tools, and their briefing, TaskAgent's description and its examples, and the prompts of the CausalDiagnosis agent follow the listing. On the base layer and the priced layer no row lists a time tool, as today.
- Item 2.1 therefore gives every row the two time tools, the cycle and the notices of the step in every receipt, and the clock sentence.
- The gap between a row with the MCP and the same row without it is no longer the diagnostic tools alone: it also holds `lookup_fix` from the repair rules on, and `summarize_changes_since` from the base layer on. The paper states that the MCP side holds both. For the two reference designs the limits of a run follow the MCP too, among them the step limits and the reply room, and so does the charge of a ReAct step without a counted call, which stays tied to the MCP until the open part of [waits-and-notices.md](waits-and-notices.md) (section 4.11) is settled.
- On a row without the MCP a call of `lookup_fix` stays a call of an unlisted tool, which under the format error rule ends the episode. The briefing of such a row names the tool nowhere, since the texts follow the listing.
- The CausalDiagnosis agent without the MCP on a row with a clock now reads the time in its opening and waits to a close, as it does with the MCP. This is a change of behavior that the rule intends.

### 4.2 The time reminder

**The switch.** A new small switch `time_reminder` of big layer 2, off in every registered preset, refused by the loader on a row without a clock (base, priced). It is a switch of the environment and stands in no agent registry.

**The line.** The same bytes for every design: `Time: cycle t of H, N cycles left before the horizon. S steps left.` The clock mode changes nothing in the line, since the clock sentence of the briefing already says what moves the clock. The line never holds:

- the failure countdown, since the streak and the failing component are hidden and a countdown would leak both. On the deterioration presets the binding deadline is often the hidden failure, so the line names the horizon explicitly and the failure rule stays in the question;
- the wall seconds left before the wall limit of the harness, which move with the machine and are no deadline of the environment;
- anything of the hidden ledger.

**Where the countdown comes from.** One tracker per episode keeps the latest countdown from two sources: the receipt or envelope of every answered tool call, read where the calls of every runner pass (the session block of `mcp_sessions.py`), and the answer of a step without a tool call, read by the driver's entry at the moment it delivers that answer to the inbox of the design (the bounded waits and notices design). The tracker never takes from the inbox, which the design that owns it empties. While the switch is on, the envelope of the rig's action server and the receipt line of the metering layer also state `cycles_left`, so an agent that is none of the three designs receives the countdown too. The first request of an episode reads cycle 0 and the horizon from the profile. The line states the clock after the latest counted call or step without a call; the thinking of the request being written is not yet charged.

**Where the line goes.** At the end of the newest observation of a request (the tool answer of a leaf, the sub-agent or step answer of a supervisor or summarizer), or at the end of the task text of a request that holds no observation. A completion cue that a template writes after the observation, such as "Thought:", stays last. The lines of earlier turns stay in place, so the request grows append-only and the shared prefix of consecutive requests stays intact. Where the notices of a step without a tool call are appended to the end of a scratchpad, the notices come first and the line after them, since the line states the clock that those notices led to. The line is never written into a system prompt or the head of a request.

**What the line adds, call by call.**

| Model call | Holds today | The line adds |
| --- | --- | --- |
| The CausalDiagnosis agent, every planning turn | the cycle, the horizon, the cycles left and the steps left, on its board | nothing new, one repeated line |
| A step agent of Plan-and-Execute, a sub-agent of Agents-as-Tools | the steps left and the cycle, in its own receipts | the horizon and the cycles left, and the steps left once more in a fixed place |
| The planner, the reviewer and the summarizer of Plan-and-Execute, the supervisor of Agents-as-Tools | the horizon, from the question | the cycle, the cycles left and the steps left |

So the arm measures one countdown at the end of every request of every design, against the countdown where the harness of each design happens to put it today, and with the time tools on every row with a clock, against the countdown available on request. The parts of the line cannot be told apart, so the paper names both numbers and attributes an effect to neither. A table that needs no episode makes the contrast readable: for each design, the share of the model requests of its reference line that already hold the steps left, the cycle and the horizon, counted from the recorded requests.

**The briefing.** While the switch is on, the reminder has one sentence at the lowest instruction level, where both briefings hold the sentences on the readings and on time, and the higher levels add nothing, since each level holds the text of the levels below it and the numbers of the reminder stand in the line itself. The arm plays the middle level, as the full environment does, so its requests hold the sentence. The lines of En7, the ablation of the instruction levels, never play the arm.

**Bytes while off.** The configuration leaves the field out of `to_json` while it is off, as it leaves out `seconds_per_token` while it is null. The sentence of the briefing, the receipt key and the line appear only while it is on, so every existing preset keeps its configuration, briefing, receipts and requests.

**The arm.** One preset, working name `deterioration_time_reminder`: the full environment with the switch on, played by the six rows and paired against the line of each row on `deterioration` on the same seeds. Per row: the measures of section 4.5 and the waits per episode, and the paired differences of pass and Top-1 with exact sign-flip p values and a Holm of their own over the six pass differences, deciding nothing, the rule of the supporting ablations. Robustness: the comparisons of `h1_top` and `h2_prime` read again on the arm's runs, under a Holm of their own, deciding nothing.

### 4.3 The layer map

**Three kinds of item.** A cumulative item is a switch that is on in the full environment. The ladder adds the cumulative items one at a time in a fixed order. A toggle is a setting that the full environment does not use (a switch off, a mode, a rate, a price table), measured as one change from the top, as the arms of `ARM_PRESETS` already are. A fixed item is not varied.

**The big rungs stay.** The six presets of `LADDER` stay as the checkpoints, with their names, tables and the registered family `layers`. Item rungs are inserted between two big rungs, and the last item of a layer is the big rung itself, byte for byte.

**What an item step measures.** The effect of the item given every item below it on the ladder and none above it, the cumulative form the ladder already has. It depends on the order, so the toggles from the top stay beside it as the other direction, and the difference between the two readings of one switch is its interaction with the layers above it. A full decomposition over every order would need a cell for every subset of the items and is not proposed. The first item of a layer also carries what the layer adds to the surface: the receipt line at item 1.1, the time tools and the cycle in every receipt at item 2.1, `lookup_fix` at item 4.1 on the rows with the MCP.

**The order rule, for any asset.**

1. Every prefix composes under the loader, which carries the needs of the switches, the unit rule and the clock rule.
2. Switches that act only together form one item: a switch with the switch of the same layer that it needs, the switches that price one action, and a switch whose effect needs another switch of the same layer.
3. Otherwise the items follow the order in which the layer module declares its switches.
4. A switch whose off and on values are equal is no item.
5. Every prefix also plays: the reference policies run on it without error on development starts, and every consumer of the configuration (the grade of the MCP, the labels, the tables) accepts it.

The loader checks rules 1, 3 and 4. The groupings of rule 2 are choices that no `needs` entry declares, so each layer module declares its items in a tuple of its own (working name `ITEMS`), which a test checks against rules 1, 4 and 5. A new asset gets its ladder from its own layer modules with no other change.

**The guard for a free read.** On item 1.1 orders are priced and reads are free under a money cost unit. The greedy reference policy ranks a read by its information gain over its price, the diagnosability grade of the MCP divides by the read price in the same way, and the per-cost measure of ELIM has the price as its denominator, so all three would divide by zero there. The guard: in the greedy reference policy (`greedy_policy.py`), the grade and the read choice of the MCP (`offline/diagnosability_grade.py`) and the per-cost measure of ELIM, a free read with a positive information gain ranks first, and every existing rules key keeps byte-equal labels and grades.

**The items.** Every rung below composes on the base tree. The id of an item is the number of its big layer, a dot, and its position among the items of the layer, as in item 3.2, the second item of big layer 3. It is derived and never typed.

| Big layer | Item | Switches | Agent sees | Kind | Rung preset |
| --- | --- | --- | --- | --- | --- |
| rung 0, base | none | the hidden fault, AssetOpsBench's servers, the task tools, the verifier | the base question | fixed | `base` |
| | declaration tool off | a small switch of the base layer that takes declare_insufficient_evidence off the listing | the briefing and the schema without the declaration | toggle, new | one preset, read with the revise-once switch on (section 4.7) |
| rung 1, priced reads and writes | 1.1 order prices | `part_prices`, `repair_charge` (one item: they price one action) | the receipt line with price and steps_left; the order prices | cumulative | new |
| | 1.2 read prices | `read_prices` | read prices by group | cumulative | new |
| | 1.3 budget stop | `budget` | the budget and its stop | cumulative | new |
| | 1.4 misdiagnosis charge | `misdiagnosis` | the sentence on the charge | cumulative | `priced` (equal) |
| | L1 arm, En6 | misdiagnosis at the budget; the price table `full_tier_high` | | toggles (exist) | `deterioration_misdiagnosis_budget`; flag `--prices` |
| rung 2, real-time clock | 2.1 the thinking clock | `clock_mode` generation_time with `time_tools` (one item) | the two time tools on every row (section 4.1), the cycle and the notices of the step in every receipt, the clock sentence | cumulative | `real_time` (equal) |
| | time reminder | `time_reminder` (section 4.2) | the line at the end of every request | toggle, new | `deterioration_time_reminder` |
| | L2 arms | thinking off; the thinking price at half and at twice | | toggles (exist) | three presets |
| | token clock | `clock_mode` generated_tokens | | a second condition of the big rungs from rung 2 on (section 4.6) | the token presets |
| rung 3, advanced real-time clock | 3.1 read duration | `read_per_cycle` | a read lasts its cycles | cumulative | new |
| | 3.2 lead time | `lead_time` | an order waits its lead time | cumulative | new |
| | 3.3 repair downtime | `repair_downtime` | a repair stops the rig | cumulative | new |
| | 3.4 production loss | `downtime_rate` | the downtime rates | cumulative | `advanced_real_time` (equal) |
| | L3 arm | the three durations off | | toggle (exists) | `deterioration_durations_off` |
| rung 4, repair rules | 4.1 dependencies | `dependencies` with `priority` (one item: the loader refuses the first without the second) | the dependency sentence; with the MCP also `lookup_fix` | cumulative | new |
| | 4.2 visit charge | `visit` | the visit charge | cumulative | new |
| | 4.3 emergency order | `emergency` (needs `lead_time` of rung 3, on below) | the emergency mode | cumulative | new |
| | 4.4 maintenance history | `fix_history` | past orders in the wo reads | cumulative | `repair_rules` (equal) |
| | revise once | after a repair the agent may revise its diagnosis once, for components not yet repaired; the misdiagnosis price is charged at the first write only | one sentence and, for the CausalDiagnosis agent, one board line | toggle, new, off by default | one preset (section 4.7) |
| rung 5, deterioration and failure | 5.1 random hazard | `deterioration` | the hazard sentence | cumulative | `deterioration_failure_off` (exists, equal) |
| | 5.2 failure card | `failure` | the failure rule | cumulative | `deterioration` (equal) |
| | L5 arms | deterioration off; fixed schedule; failure off | | toggles (exist) | three presets |

Fixed, no item: `think_seconds_per_cycle` and `collateral`, whose off and on values are equal, and every base field. The order of rung 1 follows from the rule: `read_prices` is declared first but cannot compose alone, since the unit rule refuses a money cost with free orders, so the order prices move ahead of it. In rungs 2 to 5 the declared order already composes. Refused by the check: read prices alone, the misdiagnosis charge alone, dependencies without priorities, and the emergency order without lead times.

One cell is read twice and is the same number: for the last item of the last layer, the item step 5.2 and the toggle "failure off" from the top compare the same two presets. For every other switch the two readings differ by the layers between, which is the interaction.

**Instruction levels on the ladder.** Every rung is played at the middle instruction level, the value of every ladder preset. Each level holds the text of the levels below it. The lowest level states the asset, the goal with the horizon and, where the episode has one, the budget, the rules of the answer, the sentences on the scoring of a diagnosis, on the readings and on time, and one sentence per deterioration rule and per repair rule that the episode turns on. The middle level adds the numbers and further rules, among them those of the prices, the budget stop, the misdiagnosis charge, the thinking clock, the read duration, the lead time, the repair downtime, the production loss, the failure card, and the diagnosis or declaration that an order needs before it. The briefing of a rung therefore holds the text of both levels for every rule that the rung turned on, and the column "Agent sees" names what an item adds. Some parameters stand in no briefing and are returned by `get_asset_profile`, among them the rates of the random hazard, the dependencies with the priorities, and the probabilities of the maintenance history. The ablation of the instruction levels (En7) compares how much the briefing states, the rules and their numbers at the middle level and a procedure at the highest, on the base layer, and has no line on an item rung.

### 4.4 Who plays the ladder, and at which share

**Rows.** All six rows play every rung, the big rungs and the item rungs. With six rows on every rung both readings of a switch, the item step and the toggle from the top, exist for the rows without the MCP too.

**Two sets of rows, kept apart in code.** The rows that play the ladder become the six (`LADDER_ROWS` and `played_cells`). The rows that the registered family `layers` pools stay the three with the MCP, under a name of their own. The leaderboard's refusal of a row without the MCP on a middle rung goes, since the ladder is now the place of such a row. `deterioration_failure_off` has two places for the rows without the MCP, the arm of layer 5 and the item rung 5.1, and is one line.

**Replicates and the first read.** Every line plays the registered test set, replicates 1 to 5. The first read is a cut look at the share 0.05 of the grid (section 3.5), then the share is raised to a whole share. Three properties of a cut look follow from the code:

1. It prints estimates without interval or standard error and runs no registered test, so the table shows its intervals from the first whole share on and runs its registered tests at the fraction of record.
2. Its runs stand in rows of their own, so the raise plays replicate 1 whole and does not reuse the episodes of the cut look.
3. A paired step needs both rungs at the same share and from the same commit, and the item build edits files of the run identity, so the first read of the ladder plays every cell of the table on the commit of the item build, the existing lines included.

### 4.5 Seeds, pairing, measures and the reading of the item steps

**Pairing.** Every line plays the registered test set. A seed draws the same hidden initial state under every rung, and the hazard draws and the maintenance history are drawn apart from it, so the steps of rungs 4 and 5 are paired with common random numbers. A pair is one start combination and replicate.

**Notation.** Layer k declares m_k items, and m is their sum over the layers. Y_p(r, k.j) is the outcome of row r on rung k.j for pair p, where rung k.0 is the big rung of layer k-1 and rung k.m_k is the big rung of layer k.

- The item step d(r, k, j) is the mean over the pairs of Y_p(r, k.j) minus Y_p(r, k.(j-1)).
- The identity: the sum of d(r, k, j) over the items j of layer k equals the layer step D(r, k), for every row and on every pair, because the rungs are cumulative and the last item is the big rung. The table asserts it.
- The pooled step is the mean of the item steps of the three rows with the MCP, as the family `layers` pools.

**Tests.** A test is registered where a registered hypothesis names the difference: one test per big layer, the family `layers`, as today. What lies inside a layer is described: each item step with the registered interval, the identity above, and the floor marker. The floor marker is set per cell of the six-column table from the pass rate of that row on the rung below, and for the pooled whole-layer row as the family `layers` sets it. The registered file gains one descriptive entry for the item steps, beside `policy_layers` and `switches`, which are read the same way. This gives how a tested layer effect divides among its items, with no claim that a single item was tested.

**Measures.** Pass first, as in the family `layers`, then Top-1, the cost over the oracle, success, reward, the time to repair, the production loss, and the shares of episodes ended by the horizon, the step cap and a failure.

**Manipulation checks.** Each rung's `run.json` equals its preset's composition, and two adjacent rungs differ exactly in the paths of the item's switches. Each item prints its exercise rate on its rung: budget stops (item 1.3), misdiagnosis charges (item 1.4), reads that lasted cycles (item 3.1), orders that waited a lead time (item 3.2), repair stops (item 3.3), production loss charged (item 3.4), ineffective orders (item 4.1), visit charges (item 4.2), emergency orders (item 4.3), history read (item 4.4), hazard drops (item 5.1) and failures (item 5.2). In the arm of the reminder every model request holds the line at the end of its newest observation or task text, with the lines of earlier turns in place, and off the arm no request holds it (from `llm_calls.json`).

**Before the runs.** On development starts only: each new preset is played once by the scripted agent and the five reference policies, to prove that its switch acts and that the oracle stays the ceiling. No model outcome is read and nothing is tuned on it.

### 4.6 The two clocks

One run cannot show the outcome under the other clock. The charged cycles are an input of the environment: they move the deterioration, the failures and every deadline, so a different charge at one call changes every later answer, and the clock sentence of the briefing and the answer of `get_current_time` name the mode. One run can record what the other clock would have charged at every call.

**The second charge.** In the `generation_time` mode the driver opens the ledger of generated tokens too (today only the token mode opens it, in `play_one_episode.py`). At each counted call `step` of `episode_state.py` also takes the tokens generated since the previous call, turns them into seconds with the `seconds_per_token` that the asset file declares for its clock, and into cycles by the same rule `think_cycles` with a carried rest of its own, and keeps the tokens, the seconds and the cycles in the state under keys of their own. The rate is read from the asset file and is not written into the configuration, which holds no rate outside the token mode so that the configuration of another mode keeps its bytes (`token_rate` of `layers/layer_2_real_time.py`). Nothing of it reaches `env.step`, a receipt, a briefing or a transcript line, so every charge and every byte an agent reads stay as they are. One direction only: a wall-clock run records the token charge, since the token mode keeps no ledger of outside calls.

The tables then print for every rung and row, with no episode more: the mean cycles charged per episode by the wall clock, the mean cycles the token clock would have charged, the share of counted calls at which the two differ, and the share of episodes in which they are equal at every call. For an episode of the last kind the environment would have given every call the same answer under the token clock. That share describes how far the two clocks are apart on the hardware of the run. It is no outcome under the token clock.

**Twin lines.** The token twins stand on the big rungs from the real-time clock upward, for all six rows: the existing twins are completed by the three rows without the MCP on `real_time`, `advanced_real_time` and `repair_rules`, so that every big rung from layer 2 has a twin in all six columns. No item rung has a token twin. Every item step and layer step is then read under the wall clock for six rows, every layer step from layer 2 also under the token clock for six rows, and on every rung the second charge gives how far the two charges are apart. The item steps under the token clock are not observed.

### 4.7 The agent side, and the two new toggles

**The agent ladder.** The agent study of [program-plans-and-ladder.md](program-plans-and-ladder.md), section 5.6, generates its ladder from an ordered tuple of groups of parts. That section holds the split ladder, in which every rung adds one part: the predictions come before the checks of the expected reading, the candidate plans before the lines of advice, and the verification of a repair before replanning, so that each of these parts has a step of its own. Where the switch records declare a needs relation, it decides the order inside a split pair. A test proves that every prefix of the tuple is a valid set of options. No other registry, table or flag is designed here. Program plans and the tools kept within an episode are rows of that study and join with their builds. The verification rung measures what the verification of a repair adds only once the verification tells right predictions from wrong ones.

**Parallel exploration.** One line of the agent side: the CausalDiagnosis agent with the MCP on the full environment, with the switches of the parallel exploration design at today's values. Its switches become records of the same registry.

**The revise-once switch and the line without the declaration tool.** Two toggles, off in every registered preset, so no registered row changes a byte. Each has one preset, played by the six rows: the revise-once switch on the full environment, and the declaration tool off read on a preset with the revise-once switch on.

### 4.8 The rule for open work orders at a cutoff

Nothing changes in code. The paper and the docs state the rule: a limit of the environment, which is the horizon, the step limit, or the budget, is a deadline, and a work order that has not closed by then counts as not repaired. A limit of the harness, which is the step limit of a runner or the wall-clock limit, is not a deadline of the environment. The harness then finishes the episode for the agent, and the clock runs to the close of the last open work order. The end by a format error is an end of the environment and acts as a deadline: on a row with a clock the open orders are not run to their close, since only an accepted finish does that ([format-errors.md](format-errors.md)).

### 4.9 Presentation

- The table of record: one table, a band per big layer, six design columns, cumulative "+ item" rows with the change against the previous row and its 95 percent interval, and a closing whole-layer row. It stands in the body of the paper in place of the current ladder table, which moves to the appendix. The table of the five layer tests keeps the pooled difference with its interval and the Holm decision of each layer. The caption states that the item rows carry no test, and that for the designs without the MCP item 4.1 adds the dependency rule without the repair manual.
- The companion figure: two panels, without and with the MCP, one line per design over the big and item rungs, the five layers shaded.
- The table of the reference policies by layer gains the item rows of the five policies, a new appendix table holds the reminder with its robustness block, and the table of ablations gains the item steps and the reminder.

### 4.10 The budget of the environment and the arm of the price table

The design of the environment constants settles the budget by a rule that is not built at the base commit: the price of every live reading of a start at the default prices, plus the price of restoring every component once with one visit (the reserve), plus an allowance for repeat repairs from the declared hazard, computed in code from the declared quantities of the asset. The rule reads the default prices and the hazard of the asset file, so a price table does not move the budget. Until the rule lands, the budget stays the value of the asset file. What the new budget changes here:

- No line is added or removed. Item 1.3 stops at the new budget, and the misdiagnosis price of the arm L1 reads it by data (`"misdiagnosis": "budget"`).
- Every priced table of labels and grades is computed again once, in the change that moves the budget. The rules keys of the new item rungs are computed at the budget that stands when the item build lands, and the byte equality of the guard of section 4.3 is checked between two builds at one budget.
- The arm of the price table, the three designs without the MCP on the full environment under `configs/prices/full_tier_high.json`, which prices one cycle of the full sensor group at ten times the default. The price stays as the file declares it. How many cycles of the full group the budget pays beside the reserve under that table depends on the declared quantities of the asset, so a fall of pass on the arm can come from the price or from the budget stop. The share of episodes that end at the budget stop is printed beside the table of the arm.

## 5. Edge cases

The time tools on every row with a clock:

1. A clock with `time_tools` off: no row lists a time tool, with or without the MCP. No grid line plays it.
2. `time_tools` on without a clock composes (row priced): the task server lists the wait, and the briefing says that no cycle runs except during the wait. After the change the rows without the MCP list it as well. No preset plays it.
3. base, priced and healthy_control are unchanged for every row: the layer rule lists no time tool there.
4. The token-clock presets: the three rows without the MCP gain the two tools on `deterioration_token_clock`, and `get_current_time` names `seconds_per_token` in that mode, as for the rows with the MCP.
5. The reworded description of `get_current_time` of [tool-time-clock.md](tool-time-clock.md) applies only to `generation_time` configurations that list an outside server. A row without the MCP lists none and reads the default description, which is right, since no outside call can be credited there.
6. A wait without a timeout is refused by the bounded wait, and once the format error rule lands it ends the episode. The time tools widen the rows on which a wait can be called to six. The CausalDiagnosis agent always sends the timeout ([format-errors.md](format-errors.md)), so the four rows of the reference designs can make this error.
7. The examples of Agents-as-Tools: the supervisor keeps its examples. TaskAgent's own examples grow by two on a clocked row without the MCP.
8. The rig's server set and the training grids are unchanged: the rig's action server lists all twelve actions whatever the level, and no line of the training grids changes.

The time reminder:

9. The switch on a row without a clock is refused by the loader.
10. A request without an observation of its own (the planner, the reviewer, the summarizer, the supervisor) takes the line at the end of its task text or of the newest answer it holds, in the arm only.
11. On the full environment the binding deadline is often the hidden failure and not the horizon. The line names the horizon, and the failure rule stays in the question.
12. The CausalDiagnosis agent shows the same countdown on its board, so its two arms differ by one repeated line, a control of its own kind.

The ladder:

13. Item 1.1, free reads under a money unit: the guard of 4.3.
14. At a cut look every cell prints its estimate alone, by the rule of the cut look.
15. A line that misses a planned run is incomplete. Its cells say so, and a registered test that reads it enters Holm with a p value of one.
16. Item 4.1 adds for the three columns without the MCP the dependency rule without its manual.
17. A rung of the agent study whose switch is not built yet joins the study with its build.
18. The line of the parallel exploration is written when its switches have names in the registry.

The second charge:

19. A model call whose server reports no token count adds nothing to the ledger, so the second charge undercounts it. The episode record keeps the number of such calls.
20. The declared and instant modes charge no thinking and record no second charge.
21. A failed model attempt is credited by the chess clock and adds no token, in both charges alike.
22. An asset whose file declares no `seconds_per_token` records no second charge, as the token mode itself is refused on such an asset.

## 6. Change list

Paths are under `CausalDiagnosis`. Each part is its own patch, with the edits of existing assertions in a checks patch of its own, cut before the code patch.

**The time tools on every row with a clock.** Designed with the bounded waits ([waits-and-notices.md](waits-and-notices.md), section 4.10): `aob_tool_contract.json` (a declared level per task entry), `aob_tool_contract.py` (`tools_for` reads it, `FRAMEWORK_LEVEL_ACTIONS` goes), the docstrings of `_serves`, of `tool_surfaces.py` and of `sub_agent_registry.py`, the sentence `tool_levels` of `registered_analysis.json`, `test_tool_levels.py` and the digest file it regenerates, and the sentences on the two levels in the docs.

**The time reminder.**

| File | Change |
| --- | --- |
| `environment/Causal_Diagnosis_Environment/layers/layer_2_real_time.py`, `episode_config.py` | The switch and the field, left out of `to_json` while off, refused on a row without a clock. |
| `environment/Causal_Diagnosis_Environment/env.py`, the rig's action server, the gym and OpenEnv observation, `frameworks/AssetOpsBench/tool_servers/metering_layer.py` | `cycles_left` in the envelope and the receipt while on. |
| a small module under `agents/utils/` | The tracker and the one renderer of the line, fed at the session block of `mcp_sessions.py` and at the driver's entry for a step without a tool call (`play_one_episode.py`). |
| the request builders of Plan-and-Execute (`workflow.py`, `runner.py`), of Agents-as-Tools (`agent_builders.py`, `sub_agent_runtime.py`, `react_tool_adapter.py`) and of the CausalDiagnosis agent (`prompts.py`) | The line at the end of every request while on. The prompt templates, examples and limits of the reference designs stay. |
| `briefing.py`, `aob_briefing.py`, the clock block of `tool_contract.json`, the docs | One sentence at the lowest instruction level while on. |
| `configs/ablation_variants/` | The arm preset. |

**The item ladder.**

| File | Change |
| --- | --- |
| `environment/Causal_Diagnosis_Environment/layers/` (every layer module) | The tuple of items of each layer, and a loader check of rules 1 to 4 of the order rule. |
| `environment/reference_policies/greedy_policy.py`, `mcp_servers/Causal_Diagnosis_MCP/offline/diagnosability_grade.py`, the read choice of the MCP, the per-cost measure of ELIM | The guard for a free read, with a test that every existing rules key keeps byte-equal labels and grades. |
| the item presets | Written by a script and pinned by a test against the composition of the declared prefixes. |
| `experiments/table_definitions/experiment_tables.py` | The item ladder and its names, the six rows of the ladder and the three pooled rows of the family `layers` under a name of their own, the places of the items and of the arm, `played_cells`. |
| `evaluation/result_tables/leaderboard.py` and its test | The refusal of a row without the MCP on a middle rung goes. |
| `experiments/cluster_runs/run_lines.py`, `grid_job_lists.py`, `pending_grid_lines.py`, `cluster_jobs/grids/grid_agents.txt` | The new lines as parts appended after every existing line, so that no earlier line moves. The grid file is written by `grid_job_lists write`. |
| `experiments/table_definitions/registered_analysis.json` | The descriptive entry of the item steps, the arm with its own Holm, the robustness block. |
| `evaluation/result_tables/tables_from_runs/`, `paper_tables/` | The item table with its identity check, the item rows of the reference policies, the reminder table, exercise rates and manipulation checks, the appendix tables and the figure data. |
| `experiments/episode_runners/tests/test_run_reference_policies.py` | The item rungs join the rows that the oracle ceiling test plays (`CEILING_ROWS`). |
| `CausalDiagnosis/docs/environment.md`, `CausalDiagnosis/docs/experiments.md` | An item table per layer with the order rule, the presets, tables and grid. |
| checks patch | `test_tool_levels.py` and every other pinned count of presets or lines. |

**The agent ladder.** One edit of the ordered tuple of groups in `experiment_tables.py` and three rows of the study table, after the builds of the switch registry and the study of [program-plans-and-ladder.md](program-plans-and-ladder.md).

**The second charge.** `play_one_episode.py` (the ledger opened in both thinking modes), `episode_state.py` (`step` and the state keys), the clock totals of the episode record, the THINKING table of `tables_from_runs/` (four columns) and its registered description, and the twin lines of section 4.6 on the existing token presets.

**The paper.** The sentences on the two tool levels and on the MCP side; the rule of section 4.8; the experiment on the layers with the table of record in the body, the current ladder table in the appendix and the table of the layer tests reduced; the table of the reference policies by layer, the table of ablations and the new table of the reminder; the caption of the table of record.

**Not changed.** The prompt templates, examples, limits and reply caps of the reference designs; the registered families and their sizes; the main table; the presets of the big rungs and the arm presets.

## 7. Done criteria

Every command runs at the root of the builder's clone with the Python of the repository. Test names that do not exist yet are working names for tests the build writes, and each such test is red on the base with the checks patch alone, which is its control.

| # | Criterion | Command | Expected |
| --- | --- | --- | --- |
| 1 | each level serves its tools on every preset of every grid file | `python -m pytest CausalDiagnosis/frameworks/AssetOpsBench/tool_servers/tests/test_tool_levels.py -q` | passes; red on the base with the checks patch |
| 2 | the listing changes exactly as section 4.1 says | the listing of every run line of every grid file dumped on the base and on the build, then compared | the changed lines are lines without the MCP on presets with a clock, each longer by exactly `get_current_time` and `wait_for_notification` |
| 3 | no label, model or grade table moves with the time tools | `code_digest(asset)` of `diagnosability_label.py` and `code_digest()` of `fit_models.py` printed on the base and on the build | equal |
| 4 | the tuple has no reader left | `git grep -n FRAMEWORK_LEVEL_ACTIONS -- CausalDiagnosis ':!CausalDiagnosis/docs/designs'` | as the first command of criterion 10 of [waits-and-notices.md](waits-and-notices.md): no output, and if the base still holds the folder that the criterion names, its line is named in the delivery |
| 5 | the texts follow the listing for every design | `python -m pytest CausalDiagnosis/frameworks/AssetOpsBench/tool_servers/tests/test_briefing_levels.py CausalDiagnosis/agents/Causal_Diagnosis_Agent/tests/test_agent_levels.py -q` | passes |
| 6 | through the driver, a row without the MCP on the full environment lists both time tools and a wait with a timeout is answered | a new test in `test_run_episodes.py` in the form of the scripted wiring test of the base row, with `--no-diagnostics` on a preset with a clock and no served model | passes |
| 7 | with the switch off no byte changes | `python -m pytest CausalDiagnosis/experiments/run_verification/tests/test_invariant_digests.py -q` and `git diff --stat BASE -- CausalDiagnosis/experiments/run_verification/invariant_digests.json` on the reminder patch | passes; no output |
| 8 | the loader refuses the switch on a row without a clock | `python -m pytest CausalDiagnosis/environment -k time_reminder -q` | passes |
| 9 | with the switch on, every model request of every design ends with the line, or with the line and then the template's completion cue | `python -m pytest CausalDiagnosis -k reminder_line_ends_every_request -q`, each design behind the stand-in endpoint of the suite with fixed replies, on a development start | passes |
| 10 | every item preset equals the composition of its declared prefix, two adjacent rungs differ exactly in the paths of the item's switches, and the last item of each layer equals its big rung | `python -m pytest CausalDiagnosis/environment -k item_ladder -q` | passes |
| 11 | with the guard, the labels and grades of every existing rules key are equal | `labels.json` and `grades.json` computed with `python -m CausalDiagnosis.experiments.cluster_runs.precompute_grid_tables` on the base and on the build, and compared key by key | no key differs |
| 12 | the oracle is the ceiling on every item rung | `python -m pytest CausalDiagnosis/experiments/episode_runners/tests/test_run_reference_policies.py -k oracle_earns_at_least -q` with the item rungs in `CEILING_ROWS` | passes |
| 13 | the grid is the design's, and no earlier line moved | `python -m CausalDiagnosis.experiments.cluster_runs.grid_job_lists`; the run lines of the base grid file equal the first run lines of the new one | exit 0; equal |
| 14 | the item steps of a layer add up to its step for every row, the table has six columns, and a cut read prints no interval | `python -m pytest CausalDiagnosis/evaluation/result_tables -k item -q` | passes |
| 15 | the leaderboard places a row without the MCP on a middle rung | `python -m pytest CausalDiagnosis/evaluation/result_tables/tests/test_leaderboard.py -q` | passes |
| 16 | every rung of the ladder of the study adds one part, and every prefix is a valid set of options | the tests of the study of [program-plans-and-ladder.md](program-plans-and-ladder.md) | passes, with the ladder check on the split tuple |
| 17 | the docs state the rule of section 4.8 | `git grep -n "is a deadline" -- CausalDiagnosis/docs/environment.md` | the first sentence of the rule |
| 18 | the second charge changes no byte an agent reads and no charge | the digest test of criterion 7, and a replay of one episode of fixed replies with and without the ledger | equal verdicts, receipts and transcripts |
| 19 | the second charge is the token clock's | one episode of fixed replies and given token counts played in the `generation_time` mode and again in the `generated_tokens` mode | the cycles of the second charge equal the cycles charged in the second play at every call up to the first call at which the two modes charge differently |

## 8. Verification design

**Cheap checks first.** The lint, the tests of the changed files, the composition of every rung, and the listing dump of criterion 2.

**End to end, on the path that ships.**

1. The driver without a served model, on a development start, through `python -m CausalDiagnosis.experiments.episode_runners.run_episodes` with the arguments of a grid line: one episode per level on `deterioration` (criterion 6), one per design on the arm preset behind the stand-in endpoint of the suite, and one on each new item preset. Read from the run folder: `tool_listings` of `run.json`, the receipts, and for the arm the recorded requests.
2. The first read of the grid at the share 0.05, a cut look, on one commit, read with `python -m CausalDiagnosis tables all --fraction 0.05`. It proves that every new line plays and that the table fills every cell. It prints no interval, decides nothing, and no number of it sets a constant or enters a text.

**Property tests.**

| # | Invariant |
| --- | --- |
| 1 | for every preset of every grid file: the task tools without the MCP are a subset of those with it, and the difference is exactly the listed entries whose declared level is with the MCP |
| 2 | for every preset and level: a time tool is named in the briefing, in TaskAgent's description and in the prompt of the CausalDiagnosis agent if and only if the row lists it |
| 3 | the reminder, round trip: for fixed replies, removing from every request of an episode of the arm the line, the key `cycles_left` of every receipt and envelope, and the sentence of the briefing gives the requests off the arm byte for byte |
| 4 | the reminder, order: along an episode the cycles left and the steps left stated by the line never increase, and each line states the clock of the latest answer before its request |
| 5 | the ladder: every prefix of every layer's items composes, adjacent rungs differ exactly in the item's switch paths, the last item equals the big rung, and the same holds on a synthetic layer declaration that is no asset of the tree |
| 6 | the identity: on any fixture of runs the item steps of a layer add up to the layer step, per pair and per row |
| 7 | pairing: a seed draws the same hidden initial state under every rung |
| 8 | the second charge: its cycles over an episode equal the token seconds of the episode over `think_seconds_per_cycle` rounded down once, the rule of `think_cycles` |
| 9 | the agent ladder: rung i is the corner with the first i groups on, and the steps of the rungs add up to the loss of the corner |

**Differential tests, old against new on the same inputs.**

| # | Old against new | Approved differences, and nothing else |
| --- | --- | --- |
| 1 | `tools_for` on every run line of every grid file | on a line without the MCP whose configuration lists the time tools, the two names join |
| 2 | the briefing for every preset, level and instruction level | on those rows: the line of the two time tools, the clock sentence with them, the wait in the receipt sentence and in the repair step of the highest level |
| 3 | the prompts and tool text of the CausalDiagnosis agent for every preset and level | on those rows: the texts of a row that serves the wait and the time |
| 4 | TaskAgent's description and own examples for every preset and level | on those rows: the clock sentence and two examples; the supervisor's examples equal |
| 5 | one episode of fixed replies per preset and level, replayed | on those rows a call of a time tool is answered where it was refused as unlisted; every other verdict equal |
| 6 | the reminder off against the base | none |
| 7 | the grid file | new lines after the last old line |
| 8 | labels and grades with the guard | none for the existing rules keys |
| 9 | an episode with and without the ledger of the second charge | new keys in the state file and the episode record |

## 9. Risks

1. Which digest entries move with the time tools on every row is read from the code and was not run.
2. The CausalDiagnosis agent without the MCP changes its behavior on every preset with a clock: it reads the time in its opening and waits to a close, so its step counts move against the step cap.
3. A cut look carries no interval. It must not be read as a result, and no number of it enters a public text.
4. The first read needs every cell of the table on one commit, not only the new lines.
5. The oracle may need a fix on a rung where the repair rules join one at a time, and the advice of the MCP and the label and grade tables of the new rules keys are untried on the item rungs.
6. With the wait on six rows, a wait without its timeout ends the episode of a reference design without the MCP too once the format error rule is built. How often a reference design writes such a wait is not known.
7. The second charge relies on every model backend reporting its generated tokens (edge case 19).
8. This design and the bounded waits and notices edit the same contract files and briefings, so they are built in one order.
9. The line of the parallel exploration, the revise-once switch and the declaration tool off depend on designs and builds outside this page.
10. The budget rule of 4.10 changes the budget of an asset once it lands, and that change recomputes every priced table of labels and grades once.
