# Work package: the item ladder of the environment ablation

## Goal and why

The environment is the base layer and five big layers above it, and the ladder of the environment table adds one big layer per rung. A step of that ladder measures a whole layer, and a layer holds several rules at once. Big layer 1 alone turns on the order prices, the read prices, the budget and the misdiagnosis price. This package builds the item ladder. Between two big rungs it adds one rung per item of the layer, where an item is one small switch or a group of small switches that act only together, so that one table reads what each item adds for each of the six rows of the study.

The six big rungs, their presets and the registered tests on them stay as they are. The item rungs stand between them, and the last item of a layer is the big rung itself.

The work comes back in stages. Stage 1 declares the items and derives the rungs. It starts from the commit id that the maintainers send for it. Stage 2 builds everything that plays and reads the rungs. It starts on a later head of `main` that the maintainers name, because its files are changed by updates that are not on `main` yet.

## The design this package implements

This section states the design that the package builds. The whole design stands in `CausalDiagnosis/docs/designs/environment-ablation-ladder.md`. Read it first. Where the page and this section differ, the page holds. Report the difference.

Read first the section Layers of `CausalDiagnosis/docs/environment.md`, the module docstring of `CausalDiagnosis/environment/Causal_Diagnosis_Environment/layers/__init__.py`, and the sections of `CausalDiagnosis/docs/experiments.md` on the ladder, the supporting ablations and the registered analysis.

### Three kinds of small item

- A cumulative item is a small switch, or a group of them, that is on in the full environment, the preset `deterioration`. The item ladder adds the cumulative items one at a time in a fixed order.
- A toggle is a setting that the full environment does not use: a switch off, a mode, a rate, a price table. It is measured as one change from the top. The arm presets of `ARM_PRESETS` in `CausalDiagnosis/experiments/table_definitions/experiment_tables.py` are toggles that exist, and this package does not change them. The toggles that the design adds, the time reminder, the revise-once switch and the line without the declaration tool, are no part of this package.
- A fixed item is not varied.

### What an item step measures

The step of an item is the effect of the item given every item below it on the ladder and none above it. It depends on the order of the items. The toggles from the top therefore stay beside the ladder as the other direction, and for one switch the two readings differ by the layers between them. For the last item of the last layer the two readings compare the same two presets and are one number.

The first item of a layer also carries what the layer adds to the surface that an agent reads: the receipt line with the first price, the two time tools and the cycle in every receipt with the clock, the dependency sentence with the first repair rule, and with it `lookup_fix` on the rows with the CausalDiagnosis MCP. Its step measures the mechanism together with its text, as the step of every big rung does.

### The order rule, for any asset

1. Every prefix of the items of a layer composes over the big rung below it under `layers.compose`, which carries the needs of the switches, the unit rule and the clock rule.
2. Switches that act only together form one item: a switch together with the switch of the same layer that it needs, the switches that price one action, and a switch whose effect needs another switch of the same layer. No `needs` entry declares these groups, so each layer module declares them.
3. Otherwise the items follow the order in which the layer module declares its switches.
4. A group whose switches all have equal off and on values for the asset is no item of that asset.
5. Every prefix also plays: the reference policies run on it without error on development starts, and every reader of the configuration accepts it, among them the grade of the CausalDiagnosis MCP, the label tables and the result tables.

A new asset gets its ladder from the declarations of the layer modules and its own asset file, with no other change. No code and no test types a count of items, a name of an asset or a name of a rung that can be derived.

### The items of the layers in the tree

The id of an item is the number of its big layer, a dot, and its position among the items of the layer. It is derived and never typed.

| Big layer | Item | Switches | Why a group, or what else holds | Its rung |
| --- | --- | --- | --- | --- |
| 1, priced reads and writes | 1.1 order prices | `part_prices`, `repair_charge` | one item, since the two price one action. The cost unit turns from calls to money here | new |
| | 1.2 read prices | `read_prices` | | new |
| | 1.3 budget stop | `budget` | | new |
| | 1.4 misdiagnosis charge | `misdiagnosis` | | equals the preset `priced` |
| 2, real-time clock | 2.1 the thinking clock | `clock_mode`, `time_tools` | one item, since the time tools without the clock serve a row whose receipts carry no cycle | equals the preset `real_time` |
| 3, advanced real-time clock | 3.1 read duration | `read_per_cycle` | | new |
| | 3.2 lead time | `lead_time` | | new |
| | 3.3 repair downtime | `repair_downtime` | | new |
| | 3.4 production loss | `downtime_rate` | | equals the preset `advanced_real_time` |
| 4, repair rules | 4.1 dependencies | `dependencies`, `priority` | one item, since the loader refuses the first without the second | new |
| | 4.2 visit charge | `visit` | | new |
| | 4.3 emergency order | `emergency` | it needs `lead_time` of big layer 3, which is on below | new |
| | 4.4 maintenance history | `fix_history` | | equals the preset `repair_rules` |
| 5, deterioration and failure | 5.1 random hazard | `deterioration` | | equals the preset `deterioration_failure_off`, which exists |
| | 5.2 failure card | `failure` | | equals the preset `deterioration` |

Two switches are no item on the asset of the tree by rule 4: `think_seconds_per_cycle`, whose off and on values are the asset's value, and `collateral`, which the asset file sets to its off value. The order is the declared order of rule 3 in every layer but big layer 1. There the read prices are declared first and do not compose alone, since the unit rule refuses a cost in money while a work order is free, so the order prices come first.

Every rung plays at the middle instruction level, the value of every preset of the ladder, so the briefing of a rung holds the text of the lowest and of the middle level for every rule that the rung turned on. Some parameters stand in no briefing and are returned by `get_asset_profile`, among them the rates of the random hazard, the dependencies with the priorities, and the probabilities of the maintenance history.

### Rows

All six rows of `AGENT_ROWS` play every rung, the three agent designs each without and with the CausalDiagnosis MCP. The registered family `layers` keeps pooling the three rows with the CausalDiagnosis MCP, so the code holds two sets of rows under two names: the rows that play the ladder, and the rows that the family pools.

### Tool levels

This package changes no tool listing. What a row lists comes from the tool contract and from `layers.lists_tools`. On the head from which stage 2 is cut, the two time tools `get_current_time` and `wait_for_notification` are listed on every row whose layers run a clock, with or without the CausalDiagnosis MCP. The repair manual `lookup_fix` and `summarize_changes_since` are listed on the rows with the CausalDiagnosis MCP alone. For the three rows without it, item 4.1 therefore adds the dependency rule without its manual. The table marks that row for those three columns, and the docs say so.

### How the item steps are read

- A pair is one start combination and replicate. The step of item j of layer k for a row is the mean over the pairs of the outcome on rung k.j less the outcome on rung k.(j-1). Rung k.0 is the big rung of layer k-1, and the rung of the last item is the big rung of layer k.
- The item steps of a layer add up to the step of the layer, for every row and on every pair. The table asserts this identity.
- The pooled step is the mean of the item steps of the pooled rows, as the family `layers` pools.
- An item step carries no test. A test is registered where a registered hypothesis names the difference, and the hypotheses of the layer study name the big layers: the family `layers` with one test per big rung after the first, which is not changed. An item step is printed with the registered interval of `registered_analysis.json` and with the floor marker.
- The floor marker of a cell is set from the pass rate of that row on the rung below. The pooled row of a whole layer keeps the marker that the family `layers` sets.
- The measures are pass first, as in the family `layers`, then Top-1, the cost over the oracle's cost, success, the reward, the time to repair, the production loss, and the shares of episodes ended by the horizon, by the step cap and by a failure.
- Each item also prints its exercise rate on its own rung, the share of episodes in which the rule of the item acted, for example reads that lasted cycles for item 3.1 or visit charges for item 4.2. The table reads these from the episode records.
- The first read of the item rungs is a cut look at the share 0.05 of the grid, and the share is then raised to a whole share. A cut look, a share below one replicate of the test set, prints estimates without interval or standard error. A whole share prints the intervals, and the registered tests run only at the fraction of record of `registered_analysis.json`, so a whole share below it prints intervals and runs no registered test. The item table follows these rules as every table does.

### The table of record

One table with a band per big layer and six columns, one per row. Each band opens with the configuration that the layer starts from, then one row per item with the change against the row above it and its interval, and closes with a row for the whole layer. The table of the five layer tests, the registered family `layers`, keeps the pooled difference with its interval and the Holm decision of each layer. A companion table gives the item rows for the reference policies, which need no model.

### The second charge of the clock

Only one clock can drive the environment in an episode. A run on a preset whose clock charges the wall seconds between two calls can still record what the clock of generated tokens would have charged at each call. This is the second charge. It reaches no receipt, no briefing, no transcript line and no call of the environment, so every charge and every byte that an agent reads stay as they are. It is recorded in one direction only: a run under the wall clock records the token charge.

The token twins stay on the big rungs. No item rung gets a token twin. A twin that holds lines for the three rows with the CausalDiagnosis MCP alone gains the lines of the three rows without it, so that every big rung with a clock has a twin for all six rows.


## Stages

| Stage | What it builds | Starts from | Files |
| --- | --- | --- | --- |
| 1 | the item declarations of every layer module, the checks of the order rule, the function that derives the rungs, and their property tests | the commit id that the maintainers send for it, BASE1 | the package `layers` and one new test file |
| 2 | everything that plays and reads the rungs: the guard for free reads, the item presets, the six rows on the ladder, the run lines and the grid, the registered description, the tables, the reference policies on every rung, the docs, and the second charge of the clock | the commit id that the maintainers send | named by what they do in "Files" |

Stage 1 changes nothing that plays: no preset, no run line and no table. Stage 2 is written in full below so that it can be planned and questioned now. Do not start it early. Its files are changed by updates that are not on `main` yet, and a branch that is cut before them would be redone.

## What waits, and how to see that it is there

| Part | Built by | Why the ladder needs it | How to see it on a head |
| --- | --- | --- | --- |
| The two time tools listed on every row whose layers run a clock | another package | the three rows without the CausalDiagnosis MCP list them on every rung with a clock, so a line of those rows on such a rung is played only on a head that holds them | the first command of the start check of stage 2 prints both names |
| The table of the sources of the training numbers and the check of the code identity of a trained variant | another package | it edits `CausalDiagnosis/docs/experiments.md` and `CausalDiagnosis/experiments/episode_runners/run_episodes/start_check.py`, which stage 2 edits after it, on top of its change | the maintainers send BASE2 once the table and the check are merged |
| The files of stage 2 at rest | the maintainers | several updates change the same files | the maintainers send the commit id |
| The time reminder: a small switch of the real-time clock that closes every model request with the cycles and the steps left, its run lines and its table | a later package | it reads the delivery of notices, which another package builds first | nothing to check. Build no part of it in this package |

## Base

**The public history of `main` was rewritten once and force pushed. A clone or a branch made before that rewrite does not share its history with the new `main`.** To tell which one you have, run this from the root of the repository. The second command asks whether the head of the rewritten `main` is in your history. It prints NEW_BASE on a clone or a branch of the new history, also one that is behind `main`, and OLD_BASE on one made before the rewrite:

```bash
git fetch origin
git merge-base --is-ancestor 3cd42280f8a3209cea3488d38bfa4149d309fa0a HEAD && echo NEW_BASE || echo OLD_BASE
```

**On OLD_BASE, clone the repository again, or move your work with `git rebase --onto origin/main <your old base> <your branch>`, where `<your old base>` is the commit of the old `main` that your branch started from. Do not merge the old history into the new one.**

After that one rewrite `main` only moves forward, so a later update of `main` needs an ordinary `git rebase origin/main` and nothing more.

**Stage 1** starts from the commit id that the maintainers send for it, BASE1, and from no other head. This command, run from the root of the repository, prints BASE_OK on a commit that holds the code update after the rewrite:

```bash
test -d CausalDiagnosis/docs/designs && (cd CausalDiagnosis \
  && test -f utils/outside_calls.py \
  && test -f experiments/run_verification/replay_check/content_match.py \
  && test -d frameworks/IndustryAssetEQA \
  && test ! -e debug) && echo BASE_OK
```

Write BASE1 and the output of this command on it into the delivery. If the command prints nothing, BASE1 does not hold that update. Go on only if the maintainers said so when they sent BASE1. Otherwise start no work, and send them BASE1 and what the two checks above printed. Read this package and the pages it names, and cut the branch from BASE1.

**Stage 2** starts from the commit id that the maintainers send, BASE2, and from no other head. Before the first edit, run the start check on it:

```bash
python -c "
import json
from CausalDiagnosis.utils.paths import preset_path
from CausalDiagnosis.environment.Causal_Diagnosis_Environment.layers import compose
from CausalDiagnosis.frameworks.AssetOpsBench.tool_servers.aob_tool_contract import TASK_SERVER, tools_for
spec = json.loads(preset_path('deterioration').read_text(encoding='utf-8'))
print(*tools_for(TASK_SERVER, compose({**spec, 'diagnostics_server': False})))"
python -m pytest CausalDiagnosis/environment -k item_ladder -q
```

The first command prints the task tools that a row without the CausalDiagnosis MCP lists on the full environment, and the line holds `get_current_time` and `wait_for_notification`. The second passes, which shows that stage 1 is on that head. If one of the two does not hold, stop and tell the maintainers. If a name that the first command imports has moved, call the function that lists the task tools of a configuration in its place and say so.

"Files" names the files of stage 2 by what they do, with the place of each on BASE1. Updates between BASE1 and BASE2 may move or rename some of them. Before the first edit, find each one on BASE2 by the function or the constant that the table names (`git grep -n`), and put a table into the delivery: what the file does, its place on BASE1, its place on BASE2. Where a function is gone or does something else, stop and ask.

## Branches

- Stage 1: `hpml/item-ladder-declarations`, cut from BASE1.
- Stage 2: `hpml/item-ladder-rungs`, cut from BASE2.

On the branch of stage 1 the code and the new tests go into one commit. On the branch of stage 2 every step is one commit with its new tests, in the order of the steps, and the tests pass on every commit, so that a step can be merged without the steps after it. On both branches every edit of a test that exists on the base goes into a commit of its own beside the step that needs it, and a file that a command writes goes into a commit that holds nothing else and names the command.

## Inputs

No served model and no cluster in either stage. The data is what the Quick start of `CausalDiagnosis/docs/README.md` builds. Put the virtual environment of the repository first on the path once per shell, with `export PATH=$PWD/.venv/bin:$PATH` at the root of the main checkout, and run every command from the root of the tree that it checks.

In the commands below `BASE` stands for BASE1 or BASE2, and `OUT` is a folder outside the repository. Several checks compare the base with the branch. For those, check the base out beside the branch with `git worktree add <a folder outside the repository> BASE`, and run the command once at the root of each tree in the same shell. Python imports the package of the folder it is started in.

A fresh worktree holds no data file, since git ignores it. Name the data file of the main checkout once per shell, at the root of the main checkout, so that both trees read the same file:

```bash
eval "$(python -c "
from CausalDiagnosis.datasets.dataset_loader import recordings
from CausalDiagnosis.datasets.dataset_loader.profile_registry import get_profile
from CausalDiagnosis.environment.Causal_Diagnosis_Environment.episode_config import DEFAULT_ASSET
profile = get_profile(DEFAULT_ASSET)
path = recordings.default_facts_path(profile)
print('export FACTS=' + str(path))
print('export ' + profile.records['data_env'] + '=' + str(path))")"
test -f "$FACTS" && echo DATA_FILE_THERE
```

The label tables, the grade tables and the fitted models are generated files that git ignores. A check that computes one writes it into `OUT` where the command takes a path. None is ever committed.

Before the first command that runs a test, and again after every move of the branch onto a later commit, fit the models in the checkout that runs it, with `PYTHONPATH=src python -m CausalDiagnosis mcp_servers fit-models`. The command reads the data file that the shell names and writes `CausalDiagnosis/mcp_servers/Causal_Diagnosis_MCP/offline/models.json`, which git ignores, so a new checkout holds none, a copied one can be of an older format, and several test folders read the file without building it. Its `format` equals `MODELS_FORMAT` of `fit_models.py`, 9 when this page was written. Write the md5 of the file into the delivery. The fit is no edit of a stored table.

## Files

### Stage 1

| Owns | Also edits |
| --- | --- |
| `layer_1_priced.py`, `layer_2_real_time.py`, `layer_3_advanced_real_time.py`, `layer_4_repair_rules.py` and `layer_5_deterioration_and_failure.py` under `CausalDiagnosis/environment/Causal_Diagnosis_Environment/layers/` (one `ITEMS` tuple each); `__init__.py` of that package, or a new module of the package whose names `__init__.py` passes on (the checks and the derivation); the new file `test_item_ladder.py` under `CausalDiagnosis/environment/Causal_Diagnosis_Environment/tests/` | nothing |

What the stage adds:

- `ITEMS` in each layer module above the base: a tuple of groups in ladder order, each group a tuple of names of the `SWITCHES` of the module. Every switch of the module stands in exactly one group, also a switch that is no item on the asset of the tree, so that rule 4 decides per asset and a new asset needs no edit. A comment beside each group of more than one switch says why its switches act only together.
- `item_problems(asset_id)`: every breach of rules 1 to 4 for the asset, as a list of sentences in the manner of `problems`. It is empty for the asset of the tree.
- `item_rungs(asset_id)`: the item rungs of the asset in ladder order, derived from `LADDER`, `ITEMS` and the profile of the asset. Each rung gives its big layer, its position among the items of the layer, the switches of the item, and the composition that `compose` takes, with the big layers below under `layers` and the switches of the items so far under `switches`. For an asset that breaks a rule it raises with the sentences of `item_problems`.
- The rule itself is one function over declarations (the groups, the switches with their off and on values, and whether a set of switches composes), which the two functions above call and which the tests also call on a made-up declaration.

`item_problems` and `item_rungs` are working names. Keep them unless the tree already has a better word, and say so in the delivery, since the commands below call them.

`layer_0_base.py`, `small_switch.py` and `tests/test_layers.py` are not files of this stage. No switch gains or loses a name, a path, a value or a need.

### Stage 2

| Step | What it does | Where it stands on BASE1 |
| --- | --- | --- |
| 1. The guard for free reads | Wherever a read is ranked by its gain over its price, a free read with a positive gain ranks ahead of every priced read. Wherever a measure divides by what the reads cost, a cost of zero gives no division. With every price above zero each reader behaves as on the base | the rate of a sensor group in `GreedyPolicy`, `CausalDiagnosis/environment/reference_policies/greedy_policy.py`; the gains of `rollout` in `CausalDiagnosis/mcp_servers/Causal_Diagnosis_MCP/offline/diagnosability_grade.py`; the read choice of the CausalDiagnosis MCP, `CausalDiagnosis/mcp_servers/Causal_Diagnosis_MCP/advice/read_choice.py`; `episode_measures` in `CausalDiagnosis/evaluation/metrics/realized_read_elimination.py`. Search for every other division by a price or a cost of a read, and list what the search found |
| 2. The item presets | One preset file per item rung whose composition equals no preset of the tree, written from `item_rungs` by a command with a check mode and a write mode, never by hand. A rung that equals a preset of the tree takes that preset and gets no file. One function derives the name of a preset from the big layer and the switches of its item | new files in a folder of their own under `CausalDiagnosis/configs/`, which `preset_files` of `CausalDiagnosis/utils/paths.py` lists once they are there; the command in a folder that a list of `CausalDiagnosis/experiments/run_verification/run_identity_file_lists.py` holds |
| 3. The rows and the places | The ladder is played by the six rows of `AGENT_ROWS`. The rows that the family `layers` pools keep a name of their own, and every reader of `LADDER_ROWS` gets the one of the two that it means. The item rungs join the design in ladder order, derived from `item_rungs`, with their names and their places, so that `played_cells`, the presets of the start check and the presets on which a model row runs hold them. A preset that is a toggle from the top and an item rung at once has both places. The result tables place a row without the CausalDiagnosis MCP on every rung of the ladder | `LADDER_ROWS`, `ABLATION_PLACES` and `played_cells` in `CausalDiagnosis/experiments/table_definitions/experiment_tables.py`; `table_presets` in `CausalDiagnosis/experiments/episode_runners/run_episodes/start_check.py`; `ROW_PRESETS` in `CausalDiagnosis/experiments/episode_runners/run_configuration.py`; `placed` and the reason `WITHOUT_MCP_BESIDE_LAYER_0` in `CausalDiagnosis/evaluation/result_tables/leaderboard.py` |
| 4. The run lines and the grid | Every cell of the table of record, a preset of the ladder and a row, has exactly one run line. A cell that has a line on BASE2 keeps it where it is. A cell without one gets a line in a part that is appended after every part of BASE2, so that no earlier line moves. By the same rule every token twin of `TOKEN_PRESETS` has a line for each of the six rows. No item rung gets a token twin. The command writes the grid file | `PARTS` and the rule beside `APPENDED_ABLATIONS` in `CausalDiagnosis/experiments/cluster_runs/run_lines.py`; `python -m CausalDiagnosis.experiments.cluster_runs.grid_job_lists write`; `CausalDiagnosis/cluster_jobs/grids/grid_agents.txt` |
| 5. The registered description | One entry under `descriptive` of the registered analysis for the item steps, in the words of "How the item steps are read": each step with the registered interval, the identity, the floor marker, and no test. One entry of the same kind for the item steps of the reference policies. Both tables are named under `tables`. No family, no level, no test and no interval changes | `CausalDiagnosis/experiments/table_definitions/registered_analysis.json`, beside the entries `policy_layers` and `switches`, which are read the same way |
| 6. The tables | The table of record and its companion for the reference policies, from the run folders: six columns, a band per big layer, the item steps with their intervals, the row of the whole layer, the identity asserted per row and per pair, the floor marker per cell, the measures, the exercise rates. The check that the configuration of every run equals the composition of its preset. The rendering of both tables and the data of their figure | new tables declared in `table_declarations.py` under `CausalDiagnosis/evaluation/result_tables/tables_from_runs/`, beside `LAYERS_pairs` and `POLICY_LAYERS`, and computed beside `layer_tables.py`; `CausalDiagnosis/evaluation/result_tables/paper_tables/` |
| 7. The reference policies | The reference policies play every item rung, and the test that the oracle earns at least every reference policy runs on every item rung as it runs on the big rungs | `CEILING_ROWS` in `CausalDiagnosis/experiments/episode_runners/tests/test_run_reference_policies.py`; `CausalDiagnosis/experiments/episode_runners/run_reference_policies.py` |
| 8. The tables of the new rules keys | The label table and the grade table of every new rules key compute on first use and by the tables command, with no edit of a stored file | `python -m CausalDiagnosis.experiments.cluster_runs.precompute_grid_tables` |
| 9. The docs | The item table of every layer and the order rule in the page of the environment. The presets, the tables, the parts of the grid and the reading of the item steps in the page of the experiments, with the sentence on the three columns without the CausalDiagnosis MCP at item 4.1 | `CausalDiagnosis/docs/environment.md`, `CausalDiagnosis/docs/experiments.md` |
| 10. The second charge | As "The second charge of the clock" says. The driver opens the ledger of generated tokens on a preset whose clock charges the wall seconds too. At each counted call the step of the action server also takes the tokens generated since the call before, turns them into seconds with the rate that the asset file declares for its token clock, and into cycles by the rule of `think_cycles` with a carried rest of its own. It keeps the tokens, the seconds and the cycles in the state under keys of their own. The rate is read from the asset file and is not written into the configuration. The episode record carries the totals, and the table of the thinking time prints four more columns: the mean cycles that the wall clock charged per episode, the mean cycles that the token clock would have charged, the share of counted calls at which the two differ, and the share of episodes in which they are equal at every call | `EpisodeRunner.start` in `CausalDiagnosis/experiments/episode_runners/run_episodes/play_one_episode.py`; `step` in `CausalDiagnosis/mcp_servers/Environment_Actions_MCP/episode_state.py`; `token_clock.py` and `think_cycles` of `wall_clock.py` under `CausalDiagnosis/environment/Causal_Diagnosis_Environment/clock/`; `token_rate` in `CausalDiagnosis/environment/Causal_Diagnosis_Environment/layers/layer_2_real_time.py`; `table_thinking` and the table `THINKING`; the entry `thinking` under `descriptive` of the registered analysis |

Three points are settled with the maintainers during the work, each before the step that depends on it:

- The names of the item presets, before step 3. A preset name enters every run folder and cannot change once a run of record exists. Send the list that the function of step 2 derives and wait for the answer.
- The order among several free reads, in the pull request of step 1. The design fixes that a free read with a positive gain ranks ahead of every priced read. It does not fix the order among several free reads. Order them by their gain, keep for equal gains the order that the reader already uses for equal rates, and name this as a choice to confirm.
- What counts as an item having acted, in the pull request of step 6. It is declared in one place, keyed by the switches of the item, so that a new item needs one new entry and no other edit of the tables. For the items of the tree: budget stops for 1.3, misdiagnosis charges for 1.4, reads that lasted cycles for 3.1, orders that waited a lead time for 3.2, repair stops for 3.3, production loss charged for 3.4, orders without effect for 4.1, visit charges for 4.2, emergency orders for 4.3, reads of the history for 4.4, hazard drops for 5.1, failures for 5.2. For an item that this list does not name, propose the event.

A new source file must lie in a list of `run_identity_file_lists.py`. Put a new module into a folder that a list already holds. The command of "What each stage moves" prints the list of every changed file. A file for which it prints no list needs an entry in that module, in a commit of its own, named in the delivery.

## Do not touch

- In stage 1, every file outside the package `layers` and the one new test file.
- Stored tables and stored digests: `labels.json`, `models.json`, `grades.json`, `fixed_starts.json`, `CausalDiagnosis/results/INDEX.json` and `CausalDiagnosis/experiments/run_verification/invariant_digests.json`. The label of record of the digests is written after a merge by the job that `CausalDiagnosis/cluster_jobs/README.md` names, in a clone of the merged commit. This package shows that no stored digest moves with a copy outside the repository.
- The presets of the tree: the six of the big rungs, those of `ARM_PRESETS`, the token twins and every other one. No byte of a preset file that exists on the base changes.
- The registered families with their sizes, the level, the test and the intervals of the registered analysis. Stage 2 adds entries under `descriptive` and `tables` and rewords the entry `thinking`, and nothing else.
- Every run line of BASE2. None is removed, reworded or moved. No grid file is edited by hand, and no grid file other than `grid_agents.txt` changes.
- The tool contract, the tool listings, the briefings, the prompts, the request builders and the limits of every agent design. What a row lists is no file of this package.
- The two time tools, the wait and the delivery of notices: the files under `CausalDiagnosis/environment/Causal_Diagnosis_Environment/clock/` other than by the reads that step 10 needs, the metering layer, the idle hook and the sessions. Another package builds them.
- The time reminder, in any form.
- The paper, and every page under `CausalDiagnosis/docs/` other than the two of step 9. A sentence that another page needs goes into the delivery, and the maintainers add it.
- No cluster run and no run with a served model is part of this package.


## Acceptance, stage 1

**Check 1. The tests of the stage.**

```bash
python -m pytest CausalDiagnosis/environment -k item_ladder -q
python -m pytest CausalDiagnosis/environment/Causal_Diagnosis_Environment/tests/test_layers.py -q
```

Both pass. The first selects tests, and a run that selects none has not passed. The second file is not edited.

**Check 2. The properties of the order rule, each with its control.** The tests assert relations and derive every count and every id. They run on every registered asset, whose ids they read from the registry, and on a made-up declaration that is no layer and no asset of the tree. The delivery holds a table with one row per test: the test, the planted change that is its control, and the output of the test under that control, which fails.

| Property | Control |
| --- | --- |
| Every switch of a layer module stands in exactly one group of its `ITEMS` | a group that leaves a switch out, and a switch in two groups |
| Rule 1: every prefix of the items of a layer composes over the big rung below it | a made-up layer whose second group needs its third |
| Rung zero of a layer is the big rung below it, and the rung of its last item is its own big rung, each compared as a whole configuration | an `ITEMS` without its last group |
| Two adjacent rungs differ in at least one path of the switches of the item, and in no field outside those paths | a group that also sets a switch of another item |
| Rule 3: the items follow the order in which the module declares its switches, unless that order has a prefix that `compose` refuses, and then the test prints the refusal | two groups swapped in a layer whose declared order composes |
| Rule 4: a group is an item of an asset exactly when one of its switches has different off and on values for that asset | a made-up profile that gives such a switch a second value, which adds an item, and one that takes the second value away |
| A rung that equals a preset of the tree is found by comparing its composition with every file of `preset_files`, never by a name | a made-up preset folder with one more equal preset |
| `item_rungs` refuses an asset that breaks a rule, with the sentences of `item_problems` | a made-up declaration whose first prefix does not compose |

**Check 3. The ladder of the tree, printed.**

```bash
python -c "
from CausalDiagnosis.environment.Causal_Diagnosis_Environment import layers
from CausalDiagnosis.environment.Causal_Diagnosis_Environment.episode_config import DEFAULT_ASSET
print(layers.item_problems(DEFAULT_ASSET))
for rung in layers.item_rungs(DEFAULT_ASSET):
    print(rung)"
```

It prints an empty list and then one line per item rung. The lines give the items, the switches and the order of the table "The items of the layers in the tree", with no line for the two switches that are no item. If the output and the table differ, report the difference. Do not bend the code to the table.

**Check 4. Nothing else changed.**

```bash
git diff --name-only BASE1..HEAD
git diff --numstat BASE1..HEAD -- CausalDiagnosis/environment/Causal_Diagnosis_Environment/layers
```

The first prints files of the package `layers` and the one new test file. The second shows no deleted line in a file that exists on BASE1.

**Check 5. No configuration moves.** Run this once at the root of the worktree of BASE1, into `$OUT/presets_base.txt`, and once on the branch, into `$OUT/presets_head.txt`:

```bash
python -c "
import hashlib, json
from CausalDiagnosis.experiments.episode_runners.run_configuration import load_config
from CausalDiagnosis.utils.paths import preset_files
for name in sorted(preset_files()):
    print(name, hashlib.sha256(json.dumps(load_config(name)[1].to_json(), sort_keys=True).encode()).hexdigest())" > $OUT/presets_head.txt
diff $OUT/presets_base.txt $OUT/presets_head.txt && echo PRESETS_EQUAL
```

It prints PRESETS_EQUAL: every preset of the tree composes to the same configuration, and no preset was added.

**Check 6. No digest moves.** The first command runs at the root of the worktree of BASE1, the second on the branch:

```bash
python -m CausalDiagnosis.experiments.run_verification.invariant_digests --facts $FACTS --label base --write $OUT/digests.json
python -m CausalDiagnosis.experiments.run_verification.invariant_digests --facts $FACTS --label base --check $OUT/digests.json
```

The last line of the second command ends with `0 changed, 0 missing, 0 new against base`. The digests are written into `OUT` under a working label, and the tracked digest file is not written. If the machine cannot play a family, name the families that ran with `--families` in both commands and say which were left out.

**Check 7. The labels keep their values.** The first command runs at the root of the worktree of BASE1, the second and the third on the branch:

```bash
python -m CausalDiagnosis.environment.reference_policies.diagnosability_label --out $OUT/labels_base.json
python -m CausalDiagnosis.environment.reference_policies.diagnosability_label --out $OUT/labels_head.json
python -c "
import json, sys
a, b = (json.load(open(p))['tables'] for p in sys.argv[1:3])
rest = lambda table: {k: v for k, v in table.items() if k != 'code'}
equal = sorted(key for key in a if key in b and rest(a[key]) == rest(b[key]))
moved = sorted(key for key in equal if a[key]['code'] != b[key]['code'])
print('TABLES', len(a), 'IN_BOTH_AND_EQUAL', len(equal), 'CODE_MOVED', len(moved))
sys.exit(len(equal) != len(a))" $OUT/labels_base.json $OUT/labels_head.json
```

The third prints `TABLES`, `IN_BOTH_AND_EQUAL` and `CODE_MOVED` with one count above zero three times, and exits with 0. Approved difference: the field `code` of a table, which names the code that wrote it. Machine time: one label table on each side.

## Acceptance, stage 2

One check per step, under the number of the step, and one for the whole. Every new test has its control shown, as in check 2 of stage 1. A test that fails on BASE2 only because its subject does not exist yet has no control yet.

**Step 1. The guard.**

- The rung with free reads plays. A test finds, by a search over `item_rungs` and not by an id, every rung on which a read is free while the cost is counted in money, and plays the greedy reference policy and the grade of the CausalDiagnosis MCP on it. Control: on BASE2 with the test alone it fails with a division by zero.
- Property, on generated gains and prices: with every price above zero, each reader chooses what the code of BASE2 chooses on the same input. A free read with a positive gain is chosen ahead of every priced read. A free read without gain is not bought.
- The stored tables keep their values. Compute the tables of every line of the grid once at the root of the worktree of BASE2, into `_base` files, and once on the commit of this step, into `_head` files:

```bash
python -m CausalDiagnosis.experiments.cluster_runs.precompute_grid_tables --grid CausalDiagnosis/cluster_jobs/grids/grid_agents.txt --labels $OUT/labels_head.json --grades $OUT/grades_head.json
```

  Then run the third command of check 7 of stage 1 on the two label files and again on the two grade files. Each prints equal counts for `TABLES` and `IN_BOTH_AND_EQUAL` and exits with 0. Approved difference: the field `code`. This is the heavy check of the stage. Its machine time is that of the tables job of `CausalDiagnosis/cluster_jobs/README.md`, on each side.

**Step 2. The presets.**

```bash
python -m pytest CausalDiagnosis/environment -k item_ladder -q
```

It passes, now with a test that every item preset file equals the composition of its rung and that the file names are those that the naming function derives. The command of this step in its check mode exits with 0, and its write mode leaves `git status --porcelain` empty. Control: one changed byte in a preset file fails the check mode and the test. Then repeat check 5 of stage 1 against BASE2 with `comm -23 $OUT/presets_base.txt $OUT/presets_head.txt` in place of `diff`. It prints nothing: every preset of BASE2 composes as before, and the new lines are the item presets.

**Step 3. The rows and the places.**

```bash
python -m pytest CausalDiagnosis/evaluation/result_tables/tests/test_leaderboard.py -q
git grep -n "LADDER_ROWS" -- CausalDiagnosis
python -c "
from CausalDiagnosis.experiments.table_definitions.experiment_tables import played_cells
for cell in sorted(map(str, played_cells())):
    print(cell)" > $OUT/cells_head.txt
```

The first passes with a new test: a run of a row without the CausalDiagnosis MCP on a rung between the base and the full environment, big or item, is placed, where BASE2 leaves it out with a reason. For the second, the delivery lists every line with the set of rows that it reads after the change and why. The third runs on BASE2 and on the branch, and `comm -23 $OUT/cells_base.txt $OUT/cells_head.txt` prints nothing. A property test shows that the cells hold every preset of the ladder, big rungs and item rungs, with each of the six rows. Every count or list of presets that a test of BASE2 pins and that the new files move is edited in the commit of test edits, and the delivery lists each one with its old and its new source.

**Step 4. The run lines and the grid.**

```bash
F=CausalDiagnosis/cluster_jobs/grids/grid_agents.txt
python -m CausalDiagnosis.experiments.cluster_runs.grid_job_lists && echo GRID_CURRENT
diff <(git show BASE2:$F | grep -E '^--config') <(grep -E '^--config' $F | head -n "$(git show BASE2:$F | grep -cE '^--config')") && echo NO_EARLIER_LINE_MOVED
git diff --name-only BASE2..HEAD -- CausalDiagnosis/cluster_jobs/grids
```

It prints GRID_CURRENT, then NO_EARLIER_LINE_MOVED, then the path of `grid_agents.txt` alone. A property test shows that every cell of the table of record has exactly one line, that every token twin has a line for each of the six rows, and that no item preset has a token twin. Where the derivation of the tree would drop or move a line of BASE2, stop and report it.

**Step 5. The registered description.**

```bash
python -c "
import json, subprocess, sys
f = 'CausalDiagnosis/experiments/table_definitions/registered_analysis.json'
old = json.loads(subprocess.run(['git', 'show', sys.argv[1] + ':' + f], capture_output=True, text=True, check=True).stdout)
new = json.load(open(f))
differ = lambda a, b: sorted(k for k in set(a) | set(b) if a.get(k) != b.get(k))
print('TOP', differ(old, new))
for key in differ(old, new):
    if isinstance(old.get(key), dict) and isinstance(new.get(key), dict):
        print(key, 'ADDED', sorted(set(new[key]) - set(old[key])), 'CHANGED', sorted(k for k in old[key] if k in new[key] and old[key][k] != new[key][k]), 'REMOVED', sorted(set(old[key]) - set(new[key])))" BASE2
```

The first line names `descriptive` and `tables` and nothing else. Each of the two prints the new entries under ADDED and nothing under CHANGED and REMOVED. After step 10 the entry `thinking` stands under CHANGED of `descriptive`. The edit of the file is a commit that holds nothing else.

**Step 6. The tables.**

```bash
python -m pytest CausalDiagnosis/evaluation/result_tables -k item -q
```

It passes, on run folders that the tests make up, with these tests:

- The identity: the item steps of a layer add up to the step of the layer, per pair and per row. Control: a fixture in which one rung lacks a pair is refused by name and not summed.
- The table has one column per row of `AGENT_ROWS` and one band per big layer, and the pooled step is the mean over the rows that the family `layers` pools.
- At a cut look the table prints no interval. At a whole share below the fraction of record it prints the intervals and runs no test of the family `layers`, and at the fraction of record it runs them.
- The floor marker of a cell comes from the pass rate of that row on the rung below.
- The exercise rate of an item is read from the episode records of its own rung.
- The same table code gives a table with the right rows for a made-up ladder with another number of items, so that no count and no name of an item stands in the code of the tables.
- The configuration that a run folder records equals the composition of its preset, and a run folder where it does not is refused by name.

**Step 7. The reference policies.**

```bash
python -m pytest CausalDiagnosis/experiments/episode_runners/tests/test_run_reference_policies.py -q
```

It passes with the item rungs among the rows of the ceiling test, derived from `item_rungs`. If the oracle is not the ceiling on a rung, report the rung and the seeds. A fix of the oracle is a commit of its own with its own test.

**Step 8. The tables of the new rules keys.** The command of step 1, run on the branch with its grid file of this stage and then once more with `--check`, prints `TABLES_READY`. `git status --porcelain` shows no table file.

**Step 9. The docs.** Every test of the tree that reads the two pages passes. The item table of the page of the environment is the output of check 3 of stage 1 in words, and the page of the experiments names every new preset, table and part of the grid.

**Step 10. The second charge.**

- No byte that an agent reads and no charge changes. One episode of fixed replies is played through the driver, behind the stand-in endpoint that `CausalDiagnosis/experiments/episode_runners/tests/test_run_episodes.py` uses, on a preset whose clock charges the wall seconds, once on the commit before this step and once on it. The verdict, every receipt and the transcript are equal. Approved differences: the ledger of generated tokens in the episode folder, the new keys of the state file, the new totals of the episode record.
- A replay of the state file gives the same environment with and without the new keys.
- The second charge is the charge of the token clock. A test plays one episode of fixed replies with given token counts on a preset of the wall clock and again on its token twin. The cycles of the second charge equal the cycles that the second play charges, at every call up to the first call at which the two plays differ.
- Property: over an episode, the cycles of the second charge equal the token seconds of the episode over `think_seconds_per_cycle`, rounded down once, which is the rule of `think_cycles`.
- One direction only: a run under the token clock records what it records on the commit before this step.
- The table of the thinking time prints the four columns from made-up run folders, and the test of its rendering moves in the commit of test edits.

**The whole of stage 2, on the path that ships.** Through the driver, with no served model, in the form of `test_scripted_plan_runs_the_base_row_through_the_assetopsbench_servers` of `CausalDiagnosis/experiments/episode_runners/tests/test_run_episodes.py`: one episode on every item preset, on a development start, for a row with and a row without the CausalDiagnosis MCP. From each run folder, the configuration of `run.json` equals the composition of the preset, and `tool_listings` holds the two time tools exactly on the presets whose layers run a clock. If the scripted plan cannot play a preset, say which one and why, and play that preset with a reference policy through `run_reference_policies.py`.

## Acceptance, both stages

**What each stage moves, named.**

```bash
git diff --name-only BASE..HEAD | python -c "
import sys
from CausalDiagnosis.experiments.run_verification.run_identity_file_lists import LIST_ROLES, lists_of
for path in sys.stdin.read().split():
    print(path, *(name + ':' + LIST_ROLES.get(name, 'agent list') for name in lists_of(path)))"
```

It prints every changed file with its list and the role of the list. A list of the role `identity` enters the code identity of a run. Stage 1 prints `episode:identity` for the files of the package `layers` and `checks:free` for the test file. So stage 1 moves the code identity of every run once, and with it the code digest of the label tables, which covers the engine package. Every label table is computed again on first use, with the values that check 7 shows. The fitted models and the grade tables stay, since their code digest covers the package of the CausalDiagnosis MCP alone. Stage 2 moves the code identity of every run again, and step 1 moves the code digest of the label tables, of the fitted models and of the grade tables, with the values that its check shows. The delivery of each stage says so in one paragraph, because the maintainers place its merge beside a recompute of the tables.

**No stored digest moves.** Check 6 of stage 1, run against the base of the stage on the last commit of the stage. For stage 2 the line of counts holds `0 changed, 0 missing` and a count of new digests, and every line that starts with `new` names an item preset.

**Shared code names no dataset and types no count.**

```bash
for a in $(python -c "from CausalDiagnosis.datasets.dataset_loader import dataset_packages as p; print(*p.asset_ids())"); do git diff BASE..HEAD | grep -nE "^\+.*\b$a\b"; done
```

It prints nothing. No test asserts a count of items, of rungs, of presets or of lines as a literal, and no code names an item, a rung or a preset that `item_rungs` can give.

**No measurement, no split.** This package plays no episode with a served model. Every command that plays an episode names `--starts development`, and its output stays out of the repository and out of the pull request.

**Nothing private and no result in the branch.**

```bash
git diff --name-only BASE..HEAD | grep -E "(^|/)(runs|runs_synced|hidden)/|scores\.csv|trajectory\.json|oracle\.json|labels\.json|fixed_starts\.json|models\.json|grades\.json|invariant_digests\.json|INDEX\.json"
git diff BASE..HEAD | grep -nE "^\+.*(/(Users|home|gpfs|scratch)/|job [0-9]{5,})"
```

Both print nothing.

## How to hand back

Each stage comes back as one pull request from its branch against `main` of the fork, and stage 1 comes back before stage 2 begins. Never push to `main`, and open no pull request against the upstream repository. The pull request says what was built, shows every check above with its command and its output, names the head commit and the tree hash that the output was taken on (`git rev-parse HEAD` and `git rev-parse 'HEAD^{tree}'`), names the control of each test and what the stage moves, lists every place where the work left this package and why, and lists what is open. A reviewer who did not write the change reads it against this package. The maintainers merge what is needed, correct and new. A step may be merged without the steps after it, so the tests of a commit pass on that commit.

A check that still fails after three rounds of fixes stops the work and goes to the maintainers with its output. A test that fails only sometimes is not rerun until it passes, padded with a sleep, or skipped.

## Effort estimate

First estimates, in hours of building without checking and integration, none with a measured basis. Stage 1: about 3. Stage 2, steps 1 to 9: about 22 in sum (the guard 2, the presets 1.5, the rows, the places and the grid 5, the registered description 1, the tables 6, the reference policies 3, the tables of the new rules keys 1 beside their machine time, the docs 2.5), with 3 to 6 more if the oracle needs a fix on a rung where the repair rules join one at a time. Step 10: about 6.5. The checks that compute tables on both sides take machine time beyond these numbers.
