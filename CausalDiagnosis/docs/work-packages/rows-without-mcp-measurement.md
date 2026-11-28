# Work package: how far the rows without the CausalDiagnosis MCP get, measured on development starts

## Goal and why

The six rows of the study are three agent designs, each with and without the CausalDiagnosis MCP. This package asks one thing of the three rows without it on the full environment: how far does each design get, read from where its episodes stop and how they end. Nothing is built and nothing is tuned. The measurement is taken twice with the same commands. Round 1 runs first, on the commit that the maintainers send for it, a tree where these rows list no time tool. Round 2 runs later, on the commit that the maintainers name, where the two time tools are listed on every row with a clock. Each round is read on its own, between its three rows. The code of the two commits differs in more than the time tools, and the map from a seed to a start can be among the differences, so a difference between the rounds can have more than one cause.

## The design this package implements

None. It is a measurement on run lines that the grid of the main study already holds, read through columns that every run folder already writes. No new metric and no new score.

## Base

**The public history of `main` was rewritten once and force pushed. A clone or a branch made before that rewrite does not share its history with the new `main`.** To tell which one you have, run this from the root of the repository. The second command asks whether the head of the rewritten `main` is in your history. It prints NEW_BASE on a clone or a branch of the new history, also one that is behind `main`, and OLD_BASE on one made before the rewrite:

```bash
git fetch origin
git merge-base --is-ancestor 3cd42280f8a3209cea3488d38bfa4149d309fa0a HEAD && echo NEW_BASE || echo OLD_BASE
```

**On OLD_BASE, clone the repository again, or move your work with `git rebase --onto origin/main <your old base> <your branch>`, where `<your old base>` is the commit of the old `main` that your branch started from. Do not merge the old history into the new one.**

After that one rewrite `main` only moves forward. Round 1 runs on the commit id that the maintainers send for it, and round 2 on the commit that they name later. This command, run from the root of the repository, prints BASE_OK on a commit that holds the code update after the rewrite:

```bash
test -d CausalDiagnosis/docs/designs && (cd CausalDiagnosis \
  && test -f utils/outside_calls.py \
  && test -f experiments/run_verification/replay_check/content_match.py \
  && test -d frameworks/IndustryAssetEQA \
  && test ! -e debug) && echo BASE_OK
```

Write the commit id of each round and the output of this command on it into the delivery note. No branch is cut and nothing is committed. If the command prints nothing on the commit of a round, stop before the first job of that round, and send the maintainers the commit id and what the two checks above printed.

## Inputs

| Data | Model server | Cluster |
| --- | --- | --- |
| the environment and the data file of the rig, as `CausalDiagnosis/cluster_jobs/README.md` sets them up on the cluster | one served agent model, as the section "Serving a model" of that page describes, the same model and the same serving settings in both rounds | your own account, with the settings file of the section "Before the first job" |

## What is measured

The three run lines without the CausalDiagnosis MCP that the grid of the main study holds on the preset `deterioration`, one per agent design, are played on the development starts. Nothing is tuned between the rounds, and no code is changed for the measurement.

## Commands

On the cluster, in a clone of the tree of the round, with `H` and `env.sh` set as the section "Before the first job" of `CausalDiagnosis/cluster_jobs/README.md` says. Run the setup job of that section once in each clone before its run: the opening check of a job compares the digests that the node computes with the label that the setup job of the same clone wrote under your own folder, outside the repository. Leave `HYD_FACTS_PATH` unset in the shell that submits, in both rounds: the export list begins with `ALL`, which hands the variable to the jobs, and a run then reads the data file that it names in place of the one that the setup built.

```bash
grep -E -- "^--config deterioration --servers aob --store couchdb --agent (plan_execute|agent_as_tool|causal) --no-diagnostics$" \
  $H/grids/grid_agents.txt > $H/grids/local_without_mcp.txt
test "$(grep -c . $H/grids/local_without_mcp.txt)" = 3 && echo THREE_LINES
E=ALL,RUN_AFTER_SERVE=$H/3_run/run_lines.sh,GRID_FILE=local_without_mcp.txt
E=$E,GRID_STARTS=development,GRID_SEEDS=1,GRID_PARALLEL=1
bash $H/submit.sh serve_model.sbatch --export=$E
bash $H/4_after_run/job_record.sh <folder that CD_RUN_LINES_DONE names>
```

The first command must leave three lines. If the grid file of your tree words these lines differently, copy the three lines of the preset `deterioration` that carry `--no-diagnostics` and no other option after it, and say so in the note. git ignores `local_*.txt`, so the file is never committed. The job plays every development start once in each of the three lines, one seed a start (`GRID_SEEDS=1`), and both rounds are submitted with this option. If the maintainers ask for the registered share instead, add `GRID_EXTRA=--start-cap=N` to both rounds, where N is the count that `python -m CausalDiagnosis.experiments.cluster_runs.cluster_run_checks cap` prints, and submit the tables job of that launch first, as the cluster page does for a launch with a start cap, `bash $H/submit.sh precompute_tables.sbatch --export=ALL,GRID_FILE=local_without_mcp.txt,GRID_STARTS=development,GRID_EXTRA=--start-cap=N`. It computes a table only when the launch needs one that the setup job did not compute.

These lines are on the wall clock, so their episodes play one at a time, and a serving job ends at its time limit. If the limit ends the job before its log holds `CD_RUN_LINES_DONE`, submit the same line again with `,GRID_PENDING=1` after the export list, until a log holds it. Such a job takes up a cut run after its last finished episode and moves the folder of the run into its own grid folder, while a run that had ended stays in the grid folder of its job, so `job_record.sh` and the checks below read the grid folder of every job of the round.

## Acceptance

**Check 1. Every run played development starts.** For the run folder of each round:

```bash
python -c "import glob, json, sys; bad = [p for p in glob.glob(sys.argv[1] + '/**/run.json', recursive=True) if json.load(open(p)).get('starts') != 'development']; print(bad or 'ALL_DEVELOPMENT')" <run folder of the job>
```

It prints ALL_DEVELOPMENT. A run that prints anything else is left out and named.

**Check 2. The settings of each round are stated.** The delivery note of each round states, from its `run.json` files, the model, the serving file values, the configuration, the code identity and the number of episodes of each line.

**Check 3. What "how far" means: columns that every run folder already writes.** From `scores.csv` of each run, per agent design and per round, report: the counts of each value of `end_reason`, `finish_by`, `runner_end` and `failure_class`; the number of episodes with `wall_limit` 1 and with a nonempty `error`; the median and the range of `steps`, `time_used`, `tool_calls` and `refusals`; and the number of episodes with `recovered` true. For round 2 add, from the tool calls of the episode folders, the number of episodes that called `wait_for_notification` at least once and the number of those calls that were refused.

**Check 4. The health of the runs.** The checks that `CausalDiagnosis/cluster_jobs/README.md` names for a development row pass for every job of both rounds, `OPENING_DIGESTS_OK` and the opening call, and the last log of each round holds `CD_RUN_LINES_DONE`. A round whose last log holds no `CD_RUN_LINES_DONE` did not finish: it is continued as the section Commands says, or rerun after its cause is found, and it is not read before.

**Check 5. The result stays private.** The numbers, the run folders and the logs go to the maintainers directly, as a note and a path on the cluster. They enter no commit, no pull request text, no issue and no public page. The same holds for any observation about single episodes.

**Check 6. Nothing changed in the clone.**

```bash
git status --porcelain
```

It prints nothing in each clone after its round.

## How to hand back

Send the maintainers one delivery note per round, as a file outside the repository: the commit id of the round, the job ids, the path of the run folders on the cluster, the output of checks 1, 2, 4 and 6, the table of check 3, anything that went differently from this package and why, and every question that came up. A job that fails three times for the same cause stops the work and goes to the maintainers with its log. A failed job is not rerun until it passes without its cause being found.

## Effort estimate

Per round, one cluster job of three run lines on the development starts, or a few when its time limit ends the first, and about two hours to read the columns and write the note. The wall time depends on the queue and on the served model. The estimate rests on no measurement.
