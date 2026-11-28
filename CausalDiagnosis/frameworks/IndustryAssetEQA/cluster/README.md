# Development QA on Insomnia

Follow `CausalDiagnosis/cluster_jobs/README.md` to obtain a cluster clone, its
environment and `env.sh`. Account, partition and scratch paths belong to that
local settings file. This entry submits no job and changes no shared model files.

The hydraulic serving record is
`CausalDiagnosis/experiments/table_definitions/serving_of_record.json`. Its agent
is `ibm-granite/granite-3.3-8b-instruct` in BF16 with SGLang. The weights commit
and engine version come from that record. The existing
`CausalDiagnosis/cluster_jobs/2_serve_model/serve_model.sbatch` requests one H100,
sixteen CPU cores and 96 GB of host memory. Reusing that request and model keeps
the initial QA pilot close to the hydraulic serving configuration. Availability
and account access must be checked on the cluster. A different card requires its
own serving check and is not certified by these settings.

No judge is needed for the initial structure, provenance and numeric checks.
Leave `CO_SERVE_JUDGE` empty for this entry. The driver uses ordinary chat replies
containing JSON tool steps, so it needs no Granite native tool-call parser.
This baseline is separate from the causal planning agent used by the hydraulic
experiments; matching its model alone does not make the agents equivalent.

## Inputs and selection

Copy the prepared facts, questions and build record to a private scratch data
folder. Transfer data separately from the code upload; the code upload excludes
framework-local data and dependency environments. Do not copy the Windows runtime
onto Linux. The cluster environment is built from the repository lock file.

Select development question IDs before the pilot and store one ID per line in a
local file on the cluster.
No train, development or test partition is inferred by this driver. The prepared
data alone does not define a held-out evaluation.

## Serving job entry

In the cluster login shell, set the paths and the step cap of each episode:

```bash
export QA_FACTS=/absolute/scratch/path/facts.jsonl
export QA_QUESTIONS=/absolute/scratch/path/qa_descriptive.jsonl
export QA_IDS_FILE=/absolute/scratch/path/development_ids.txt
export QA_OUT=/absolute/scratch/path/new_run
# Set QA_MAX_STEPS to the chosen step cap before submission.
: "${QA_MAX_STEPS:?set the step cap of each episode}"
export QA_MAX_STEPS
H=$FORK/CausalDiagnosis/cluster_jobs
ENTRY=$FORK/CausalDiagnosis/frameworks/IndustryAssetEQA/cluster/run_qa.sh
bash "$H/submit.sh" serve_model.sbatch \
  --export=ALL,RUN_KIND=development,CO_SERVE_JUDGE=,RUN_AFTER_SERVE="$ENTRY"
```

The serving job supplies `BASE_URL`, `API_KEY` and the configured model name to
the entry. The model is not downloaded by the QA script. Standard cluster setup
and serving checks still apply. The entry activates the clone's environment and
ends with the QA driver's exit status. Incomplete runs return a failure status
and retain partial records. Choose a new output directory for another attempt.

Inspect `run.json`, `scores.csv`, each episode's `result.json` and the MCP stderr
before scheduling a larger run. Structure and provenance passing do not establish
numeric correctness, and numeric matching does not establish reasoning quality.
