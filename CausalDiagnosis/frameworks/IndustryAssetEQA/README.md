# Maintenance QA adapter

This adapter reads the descriptive questions of IndustryAssetEQA and their episode
facts. It publishes measurements through a read-only tool and accepts a structured
answer with episode-local provenance. JSONL facts and the upstream SQLite facts
table are supported. Unknown fields, labels, failure metadata, reference answers
and reference citations are excluded from public records by field allowlists.
Identifiers retain their upstream spelling and may encode source metadata.

The adapter connects through the framework command registry. The hydraulic episode
driver and the existing causal agent are unchanged. The general declaration and
agent integration described in `CausalDiagnosis/docs/general-agent-plan.md` remains
separate work. This package declares no playable asset, tool surface or agent in
that driver. Counterfactual questions, historical queries, FMEA lookup, risk models,
dataset splits and reasoning entailment scoring are outside this initial adapter.
The `run` command adds a JSON tool-loop baseline with the shared MCP sessions.
It is separate from the causal agent and its planned general replacement.

## Source and download

The publisher's five raw CSV files are available from
[Microsoft SQL workshops](https://github.com/microsoft/sqlworkshops/tree/master/SQLServerAndAzureMachineLearning/ML%20Services%20for%20SQL%20Server/data).
The machine table of this source contains the original fleet, rather than the
larger release discussed in `CausalDiagnosis/datasets/README.md`. Raw telemetry is
input to a build, not a ready-made QA benchmark. No redistribution right is inferred
from the availability of a download.

Run commands from the repository root in the Python environment of the repository.
The download command needs the Python standard library alone:

```powershell
python -m CausalDiagnosis industryasseteqa qa download --out CausalDiagnosis/frameworks/IndustryAssetEQA/data/pdm/raw
```

The command resolves the publisher's branch to a commit before downloading all
files from that commit. It checks CSV columns and records source URLs, commit,
content hashes, row counts and machine counts in `source.json`. `CHECKSUMS.txt`
identifies the retrieved bytes; these are not independently supplied reference
checksums. Existing output files are refused. An interrupted download can leave an
empty destination, which may be reused if no output file exists.

The local layout is:

```text
data/pdm/
    raw/
        PdM_telemetry.csv
        PdM_errors.csv
        PdM_failures.csv
        PdM_maint.csv
        PdM_machines.csv
        source.json
        CHECKSUMS.txt
    prepared/
        facts.jsonl
        qa_descriptive.jsonl
        build.json
        upstream/
```

`CausalDiagnosis/.gitignore` excludes `data/`, including generated facts, questions,
upstream code copies and check reports. No dataset records are committed.

## Build facts and descriptive questions

The publication implementation is available at
[IndustryAssetEQA](https://github.com/IBM/AssetOpsBench/tree/IndustryAssetEQA/IndustryAssetEQA).
The build uses the `origin/IndustryAssetEQA` ref already present in the local Git
repository. It resolves that ref to a commit, extracts `ts_fact_extractor.py` and
`qa_builder_ts.py` into the ignored data folder, and runs those scripts unchanged.
It neither checks out the branch nor imports its top-level `src` package into this
framework. The build needs the upstream dependencies `pandas`, `numpy` and
`joblib`, which the repository environment provides. The extractor's default
window and sampling settings are retained, so the build is a regenerated QA set,
not a claim to reproduce the exact publication split or artifact.

```powershell
python -m CausalDiagnosis industryasseteqa qa build --raw CausalDiagnosis/frameworks/IndustryAssetEQA/data/pdm/raw --out CausalDiagnosis/frameworks/IndustryAssetEQA/data/pdm/prepared
```

The destination must be new. `build.json` records raw source identity, the upstream
code revision and hashes, completion status and output hashes. A failed build
retains its incomplete destination for inspection. It must not be treated as a
completed release. Existing upstream facts and descriptive QA can instead be
provided directly to the commands below without rebuilding.

## Inspect the public evidence

Choose a `qa_id` from the prepared question file and replace `QUESTION_ID`:

```powershell
python -m CausalDiagnosis industryasseteqa qa inspect --facts CausalDiagnosis/frameworks/IndustryAssetEQA/data/pdm/prepared/facts.jsonl --qa CausalDiagnosis/frameworks/IndustryAssetEQA/data/pdm/prepared/qa_descriptive.jsonl --qa-id QUESTION_ID
```

Replace `--facts PATH` with `--db PATH` to use an existing SQLite store. Database
access is read-only and refuses a missing database instead of creating one. Input
loading refuses duplicate IDs, missing fact references, duplicate feature names
and unsupported task types. Task fields and fact features are copied before
release, so callers cannot modify the private records.

## Tools and submission

The server requires the repository's MCP dependency. Each process is bound to one
question, with a new transcript folder:

```powershell
python -m CausalDiagnosis industryasseteqa qa serve --facts CausalDiagnosis/frameworks/IndustryAssetEQA/data/pdm/prepared/facts.jsonl --qa CausalDiagnosis/frameworks/IndustryAssetEQA/data/pdm/prepared/qa_descriptive.jsonl --qa-id QUESTION_ID --episode-dir CausalDiagnosis/results/runs/maintenance_qa/QUESTION_ID --max-steps MAX_STEPS
```

| Tool | Role | Effect |
| --- | --- | --- |
| `get_task` | task read | Returns the question and the response requirements |
| `read_fact` | observe | Releases measurements and source metadata for this question |
| `submit_answer` | answer write | Accepts an answer after observation if structure and citations pass, then ends the episode |

Submission requires `direct_answer` and `reasoning_answer` as nonempty strings,
`confidence` as a finite number from zero to one, and `provenance` containing the
current `fact_id` and a nonempty list of released feature names. Optional `file`
and `row` must match the released source metadata. A refused answer leaves the
episode open for correction. Tools cannot access another question's evidence.

The episode has the step cap that `--max-steps` states, with no default. Every
tool call takes one step, refused ones included, and so does a turn without a
call. The step that reaches the cap ends the episode, and a call after the end is
refused without a step. Every answer gives `steps_left` and `episode_over`, and
`episode.json` in the episode folder records the cap, every step and the end.
Every listing and call uses the shared transcript wrapper. These transcripts are
tool records, not complete driver run folders with a ledger and run identity.

## Check saved answers

Predictions use the upstream envelope `{"qa_id": "...", "answer": {...}}`.

```powershell
python -m CausalDiagnosis industryasseteqa qa check --facts CausalDiagnosis/frameworks/IndustryAssetEQA/data/pdm/prepared/facts.jsonl --qa CausalDiagnosis/frameworks/IndustryAssetEQA/data/pdm/prepared/qa_descriptive.jsonl --predictions CausalDiagnosis/frameworks/IndustryAssetEQA/data/pdm/predictions.jsonl --out CausalDiagnosis/frameworks/IndustryAssetEQA/data/pdm/checks.json
```

The check reports structure, episode-local provenance and a separate numeric
direct-answer match. The numeric metric applies only where the reference direct
answer contains exactly one number. A prediction must also contain exactly one
number, equal to the displayed reference value as a decimal, with no added
tolerance. Equivalent spellings are accepted. Multiple candidate numbers are
refused. This metric checks the reported value, not reasoning entailment or the
publication's full evaluator. Missing and errored answers remain in each applicable
denominator. Duplicate and unknown prediction IDs are refused. The output file
must not already exist.

## Run the tool-loop baseline

The runtime uses Linux, as do the shared transcript's `fcntl` locks and the
Insomnia serving jobs. Windows can download and inspect inputs; execute the MCP
path under Linux or WSL. The repository environment must provide `mcp` and
`openai` at the versions of `uv.lock`.

```bash
python -m CausalDiagnosis industryasseteqa qa run \
  --facts "$QA_FACTS" --qa "$QA_QUESTIONS" --qa-id "$QA_ID" \
  --model "$SERVED_NAME" --base-url "$BASE_URL" \
  --max-steps "$QA_MAX_STEPS" --out "$QA_OUT"
```

The caller selects questions and the step cap of the environment explicitly. `API_KEY`
contains the endpoint key; `--api-key-env` selects a different variable. No secret
is included in the run settings. The model receives public task fields, listed
tool schemas and tool answers. Each chat reply names one tool and its arguments
as JSON. No native function-call parser is required at the serving endpoint.
The loop checks the listing and argument shape before dispatch, and the MCP
server checks the actual schema. A malformed reply receives feedback and takes
one step of the step cap through the idle hook that every design calls. The loop
holds no limit of its own. A rejected submission leaves the episode open. The end
at the step cap, a model error and a transport failure never count as submission.

The new output folder holds `run.json`, `scores.csv` and an episode folder for each
selected question. An episode contains the public `task.json`, model requests and
replies with tool calls in `result.json`, `prediction.json`, server transcript and
server stderr. Checkpoints preserve requests and calls made before failure.
Input hashes, execution code hashes and runtime versions are recorded. This is a
development run format, without the hydraulic run ledger, registered comparison
tables or replay certification. A completed execution does not imply a correct
answer. Reference answers are consulted only by the separate post-run evaluator.

See [the cluster entry](cluster/README.md) for the shared serving job.

## Offline controls

The tests generate artificial records and need no dataset, model or MCP process:

```powershell
python -m unittest discover -s CausalDiagnosis/frameworks/IndustryAssetEQA/tests -p test_qa.py -v
```

Controls change a valid citation to an unknown feature or another fact, remove an
observation before submission, repeat a terminal write, change source metadata,
duplicate identifiers, remove predictions and plant private fields. The download
control substitutes an in-memory publisher response and checks that every file
uses the resolved commit. A real download, full data build, MCP transport and
model rollout require separate checks. The Linux integration suite starts real
MCP processes and a local artificial chat endpoint without a model service:

```bash
python -m unittest discover -s CausalDiagnosis/frameworks/IndustryAssetEQA/tests -p 'test_*.py' -v
```
