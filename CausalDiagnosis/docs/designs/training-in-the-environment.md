# Training in the environment: the recipe and its sources, one code identity per table, and the stages of the runs

Status: settled, not built. The two methods, the training table and its stages, the update recipe, the check of the code identity and the trial on the development split are settled. One value stays open: whether the trainer keeps its maximum length of 32,768 tokens is settled once the trial measures the prompt lengths of its calls (section 3.4). The page names functions and texts, not lines.

Base: the main branch as of this page. Every path and name below was checked on that tree, except the files and names that this design adds and those of the published code it cites. Section 5 says on which commits the trial and the runs of record play.

## 1. Problem

The environment is meant to train an agent, and the paper compares a prompted agent with a trained one on the same test episodes. The code of the training path exists, but three things that a run needs do not: a public source for each number of the training configuration, one run of the path from start to end on the cluster, and a rule that says on which commit the runs of record play. This design sources every number, adds one check that ties an evaluation run to the code its adapter was trained on, and orders the runs in stages so that each stage is cheap to stop and leaves a complete result.

Fixed points. The project claims no new learning algorithm, reward design or curriculum. Training shows that the environment is trainable and sets a prompted agent against a trained one. Every training number gets a public recipe as its source, and every other number is stated as a choice of this project. The base model and the serving are the same for every variant.

## 2. Current behavior

### 2.1 What exists

| Part | Where | What it does today |
| --- | --- | --- |
| Registered numbers | `CausalDiagnosis/configs/training/hyd_1/rft.json`, read by `numbers` in `CausalDiagnosis/experiments/table_definitions/training_variants/registered_numbers.py` and by `held_out_folds.py` beside it | One file per asset with the numbers of sampling, the gate, GEPA, LoRA and the trainer |
| Splits | `folds.json` and `folds_development.json` beside `rft.json`, written by `CausalDiagnosis/experiments/table_definitions/write_training_split.py` under the rule of `CausalDiagnosis/datasets/splits/train_test_folds.py` | K = 2 folds from seed 0, for the registered split and for the development split of a trial |
| Sampling | the driver `CausalDiagnosis/experiments/episode_runners/run_episodes/` with `--starts training --training-sample k --training-fold f`, the lines of `CausalDiagnosis/cluster_jobs/grids/grid_training_sampling.txt` | One run plays every training initial state of one fold once at the sampling temperature, in the mode `training`, which no result table reads |
| Data | `CausalDiagnosis/training/rejection_sampling_examples.py` (`build`, `check_identity`, `check_training_starts`, `call_examples`, `control_draw`) | Checks that every seed is a training start, refuses sampling runs that differ in asset, split, configuration, code identity, model, tool servers, MCP switch, store, temperature or stamp, leaves out the episodes that met a fault of the held-out fold, keeps the good episodes (`good` in `CausalDiagnosis/environment/Causal_Diagnosis_Environment/verifier/episode_reward.py`), draws a control of the same size without reading a verdict, writes both example files and a manifest with the gate, and prints the `GATE` and `LEFT OUT` lines |
| Gate | `gate_of` in `registered_numbers.py` | An adapter trains when the kept episodes reach `kept_per_training_state` times the training initial states of the model. Below it one more round of the same size, then no adapter |
| Trainer | `CausalDiagnosis/training/train_lora.py`, job `CausalDiagnosis/cluster_jobs/3_run/train_lora.sbatch` | Tokenizes each example as the server tokenized the request and stops when a prompt token count differs from the server's (`encode`, `prepare`), pins the date of the chat template (`pinned_clock`, `check_pin`), leaves out and counts the examples above `max_length`, trains with the loss on the reply alone, resumes only from checkpoints of the same inputs (`checkpoint_to_resume`), and writes the adapter with `training_manifest.json`. A smoke mode makes one optimizer step on made-up examples (`smoke_examples`) |
| Training environment | `CausalDiagnosis/cluster_jobs/0_setup/setup_train_env.sbatch` and `requirements-train.txt` beside it | A virtual environment of its own with torch 2.14.1, transformers 5.19.0, trl 1.16.0, peft 0.21.2, accelerate 1.15.0 and datasets 5.1.0 |
| GEPA loop | `CausalDiagnosis/training/gepa_prompt_optimization/` (`online_loop.py`, `feedback_card.py`, `run_loop.py`, `block_export.py`), job `CausalDiagnosis/cluster_jobs/3_run/run_gepa_online.sh` | The online loop over one block of text appended to the task message, with the verifier's feedback card or the score alone, resume, and the export of the final block |
| Variants | `variant_names.py` in `training_variants/` | `as_released`, `gepa`, `gepa_score_only`, `ft`, `ft_gepa`, `ft_unfiltered` |
| Checks before an evaluation run | `adapter_of` and `block_of` in `CausalDiagnosis/experiments/table_definitions/training_variants/adapter_and_block_records.py`; `stamped_inputs`, `registration` and `refuse_registered_training` in `CausalDiagnosis/experiments/episode_runners/run_episodes/start_check.py` | The fold convention, asset, split, agent, arm and fold of the adapter, the hash of the data manifest, the gate, a server started after the training ended, and for a block its record and the adapter weights its loop played on. A run on an adapter or a block built from stamped runs is stamped development |
| Serving | `CausalDiagnosis/cluster_jobs/2_serve_model/serve_model.sbatch` with `SERVE_ADAPTERS=1` (`CausalDiagnosis/cluster_jobs/env.example.sh`) | One SGLang server holds the base model and every adapter under the training folder |
| Evaluation grid | `CausalDiagnosis/cluster_jobs/grids/grid_training_evaluation.txt` | One line without training per agent, and one line per fold for each trained variant and agent, all on `--config deterioration --servers aob --store couchdb` |
| Cluster order | `CausalDiagnosis/cluster_jobs/README.md`, the trial of the training path and the order of record | The command of every step |
| Tests | `CausalDiagnosis/training/tests/`, `CausalDiagnosis/experiments/table_definitions/tests/test_training_variants.py`, `test_write_training_split.py` beside it, `CausalDiagnosis/environment/Causal_Diagnosis_Environment/tests/test_training_states.py` | Unit tests of the builder, of the trainer with a stand-in of the trainer class, of the loop, the card, the variants, the split and the training starts |
| Gym interface | `gymnasium_wrapper.py` and `openenv_wrapper.py` in `CausalDiagnosis/environment/Causal_Diagnosis_Environment/` | reset, step and the verifier's reward on the terminal step |

No run of the training path on the cluster is recorded for this tree. Part C of this design is that run.

### 2.2 Findings of the reading

1. No number of `rft.json` names a source. The file and the table of numbers in `CausalDiagnosis/docs/experiments.md`, section "Training in the environment", state values alone.
2. An evaluation run does not compare the code its adapter's data was sampled on with its own code. The data manifest records `code_identity` (`build` in `rejection_sampling_examples.py`). `adapter_of`, `block_of` and the reasons of `registration` read no such field, and the record that `export` in `block_export.py` writes holds none. The training folder defaults to one folder for every tree (`HYD_TRAINING` in `env.example.sh`), while the runs land per tree.
3. No run of the path from start to end exists on this tree.
4. `max_length` is 32,768 tokens, and the served context is 131,072 (`CONTEXT_LENGTH` in `env.example.sh`). Longer examples are left out, and their share is unknown.
5. The experiments page says that Plan-Execute calls the model on the chat route. `CausalDiagnosis/frameworks/AssetOpsBench/__init__.py` declares `"route": "completion"` for both AssetOpsBench designs, and the data builder reads that declaration (`ROUTES`). The code is the behavior, and the page follows it (section 8).
6. No learning run goes through reset and step, and none can on the preset of the training table. Both methods play their episodes through the tool servers, and both wrappers refuse a configuration whose clock charges thinking time, since an episode played in the process of its caller does not measure it (`HydraulicRigGym.__init__` raises on `THINKING_MODES`). The training table plays such a preset.
7. The card that the reflection model of GEPA reads carries the verifier's verdict under the names of the measures (`feedback_card`, and the score alone in `online_loop.py`). The card stays as it is: the verdict is the signal of the method, and no text that the agent reads changes.

One point that looks like a gap and is not. `train_lora.py` passes the registered warmup 0.03 as `warmup_steps`. At the pinned release of `transformers` a value below 1 is read as a share of the training steps (`TrainingArguments`, `math.ceil(num_training_steps * self.warmup_steps)`), so the behavior is the warmup ratio that the docs state.

## 3. Design

The methods stay what the docs and the paper describe. The design adds the source of every number, the update recipe of its source, one rule on commits with its check, and stages with a measured gate between them.

### 3.1 What is trained

- Weights. One LoRA adapter of the agent model per agent design, arm and fold: the three designs with the CausalDiagnosis MCP (Plan-Execute, Agent-As-Tool and the CausalDiagnosis agent), two arms (filtered and unfiltered) and two folds. The base model is `ibm-granite/granite-3.3-8b-instruct` in BF16 (`MODEL` and `AGENT_DTYPE` in `env.example.sh`), and its weights stay frozen.
- Text. One block of instruction per agent, fold and loop, appended to the task message: for each agent and fold one loop under the verifier's card and one under the score alone on the base weights, and one under the verifier's card on the filtered adapter.
- Not trained: the environment, the fitted models of the diagnostics server, the judge and every prompt of an agent.
- The signal. Rejection sampling fine-tuning keeps an episode that the verifier passed and whose cited evidence the released record holds (`good`). GEPA scores an episode by the verifier's reward with the declaration credit set to zero. Both read the environment's own verdict, and no reward is designed for training. The methods keep the names of their papers: rejection sampling fine-tuning, which its source also calls filtered behavior cloning (SWE-Gym, section 4.1), and reflective prompt evolution (GEPA).

### 3.2 The splits and the test rows

- Runs of record use the registered split, `folds.json`. The single faults of the test combinations are dealt into two folds. The model that holds out fold h trains on the start combinations with no fault of fold h and none that a repair reaches, at the initial states of those combinations that no replicate of the test set plays, five per combination.
- The trial uses the development split, `folds_development.json`, the same rule dealt over the recorded combinations outside the test set, with `--training-split development` on every line and a training folder of its own. No run of the registered split reads a file of the trial (`check_split` in `adapter_and_block_records.py`).
- The test rows are the test combinations of the registered split in five replicates. The line without training plays all of them on the server that holds the adapters. Each trained variant has one line per fold, and the model of a fold plays the combinations that its fold holds out in the same five replicates, so the two lines of a variant cover the same pairs of start and replicate once.

### 3.3 Sampling

For each agent and fold, `samples_per_state` sampling runs, 17, play the training initial states of the fold's model once each, at the sampling temperature 0.7 in place of the agent's temperature of zero, on the preset of the training table with the MCP on. The preset charges the wall seconds of thinking, so a run of record plays one episode at a time with the cache of the model server emptied before each. The episodes enter no result table. One round is sampled. A fold whose first round keeps fewer episodes than the gate gets one more round of the same size, and after that no adapter.

The control arm trains on as many episodes as the filter kept, drawn uniformly without replacement under seed 0 from every sampled episode that holds a usable call, without reading a verdict (`control_draw`).

### 3.4 The update

Every usable model call of a kept episode is one example, the prompt as the agent sent it and the reply as the completion (`call_examples`). The trainer fits a LoRA adapter of rank 64 with alpha 64 and dropout 0.05 on the query, key, value, output, gate, up and down projections, for 5 epochs at a learning rate of 5e-4 with a cosine schedule after a warmup over 3 percent of the steps, 8 examples per optimizer step, no weight decay, gradient clipping at 1.0, BF16 and seed 0, with the loss on the reply tokens alone and the examples above 32,768 tokens left out.

`rft.json` holds rank 16, alpha 32, 2 epochs, a learning rate of 1e-4 and 16 examples per optimizer step today. A change of its own sets the five values of this section and no other key, and part A changes no value. The registered number of the batch is the effective batch, `per_device_batch` times `gradient_accumulation`, and its split between the two keys is set by the memory of the card at the trial. The sampling stage of the trial does not read these keys, and its training stage plays on a commit that holds them.

The maximum length is the one open value. The first sampling stage of the trial reports the prompt length of every call. If no call is longer than 32,768 tokens, the value never binds and keeps its source. If some are, the value is settled with the measured lengths before any training of record.

### 3.5 The source of every number

Sources were searched in this order: the three papers that the methods rest on (SWE-Gym for rejection sampling fine-tuning, GEPA, LoRA), the code that those papers name (Unsloth, torchtune, the gepa package), then the defaults of the pinned training libraries. A page that only happens to share a number is no source. Section 12 lists the sources.

Verdicts. SOURCE: the method's paper or the code it names states this value for this role. OTHER ROLE: the method's paper states this value, for another model or step. DEFAULT: the default of the pinned library or of the method's code. OWN: no source read gives it, so it is a choice of this project.

| Key of `rft.json` | Value | Verdict | Source or closest published value |
| --- | --- | --- | --- |
| `name`, `about` | texts | not a number | The name and the description of the file. |
| `samples_per_state` | 17 | OWN | SWE-Gym samples 6 trajectories per instance at temperature 0.5 for on-policy data (section 4.2) and 30 rollouts per task at temperature 1.0 in iterative rejection sampling (section 4.3). No source gives 17. |
| `sampling_temperature` | 0.7 | OWN | 0.5 and 1.0 in the two passages above, zero elsewhere (SWE-Gym, section 4.2). No source gives 0.7. |
| `rounds` | 1 | OWN | The main result of SWE-Gym fine-tunes once on the successful trajectories (section 4.2), and its iterative variant runs two iterations (section 4.3). The builder refuses any other value (`build`). |
| `filter` | good | not a number | The method keeps success trajectories (SWE-Gym, section 4.1). The predicate is the environment's own, `good`. |
| `minimum.kept_per_training_state` | 1 | OWN | A gate of this project. No source has one. |
| `minimum.extension_rounds` | 1 | OWN | The same. |
| `control_seed` | 0 | OWN | A declared seed. |
| `folds.file`, `folds.development_file` | file names | not a number | K = 2 and seed 0 stand inside the files, see the second table. |
| `gepa.max_episodes` | 240 | OWN | GEPA reports budgets per benchmark, for example the rollouts at which it matches the best validation score of its baseline. None is a rule that gives 240. |
| `gepa.block` | 3 | SOURCE | "All GEPA optimization runs use a minibatch size of 3" (GEPA, appendix G.4). The package default is the same (`gepa/api.py`). |
| `gepa.window` | 2 | OWN | The online loop is written in the module because the package works on a fixed validation set. The window has no counterpart there. |
| `gepa.children` | 1 | SOURCE | Algorithm 1 of GEPA proposes one new candidate per iteration. |
| `gepa.gepa_seed` | 0 | DEFAULT | `seed: int = 0` in the package (`gepa/api.py`). |
| `gepa.card` | verifier | not a number | The arm that the loops of record play by default. |
| `gepa.proposal_attempts` | 2 | OWN | Operational. It cannot change a score unless the reflection endpoint errs. |
| `gepa.unanswered_proposals` | 2 | OWN | Operational. The reason stands beside `UNANSWERED_PROPOSALS_KEY` in `registered_numbers.py`. |
| `lora.r` | 64 | SOURCE | The LoRA setting of the policy in SWE-Gym: "LoRA rank to 64" (appendix B.3). |
| `lora.alpha` | 64 | SOURCE | Alpha equals the rank, by the rule of the LoRA paper, which sets alpha to the first rank it tries and does not tune it (LoRA, section 4.1). |
| `lora.dropout` | 0.05 | OWN | SWE-Gym states none. Unsloth and PEFT default to 0. |
| `lora.target_modules` | q, k, v, o, gate, up, down projections | SOURCE | The same seven names in the same order in Unsloth (`unsloth-cli.py`). |
| `training.epochs` | 5 | SOURCE | SWE-Gym, appendix B.3. |
| `training.learning_rate` | 5e-4 | SOURCE | SWE-Gym, appendix B.3. |
| `training.lr_scheduler` | cosine | OWN | SWE-Gym states none. Unsloth and `transformers` default to linear. The LoRA configuration of torchtune for the model family of SWE-Gym uses a cosine schedule with warmup (`recipes/configs/qwen2_5/7B_lora_single_device.yaml`), a path SWE-Gym did not use for its adapters. |
| `training.warmup` | 0.03 | OWN | Unsloth defaults to 5 steps, `transformers` to none. |
| `training.weight_decay` | 0.0 | DEFAULT | `transformers` 5.19.0 (`TrainingArguments`). Unsloth defaults to 0.01. |
| `training.max_grad_norm` | 1.0 | DEFAULT | `transformers` 5.19.0 (`TrainingArguments`). |
| `training.per_device_batch`, `training.gradient_accumulation` | effective batch 8 | SOURCE | SWE-Gym, appendix B.3: "batch size to 8". The registered number is the product of the two keys, and section 3.4 says how the split is set. |
| `training.max_length` | 32,768 | OTHER ROLE | "max context length of 32768" is the setting of the full fine-tuning in SWE-Gym (appendix B.2), while its LoRA setting, which the rows above cite, is trained "with a context window of 10240" (appendix B.3). Its verifier training keeps only trajectories within 32k tokens (SWE-Gym, section 5.1.1). The base model of SWE-Gym has a context of 32k tokens, and the served context here is 131,072 (section 2.2). |
| `training.seed` | 0 | OWN | A declared seed. The library default is 42. |
| `training.precision` | bf16 | DEFAULT | `trl` 1.16.0 (`SFTConfig`), and the dtype of the checkpoint. |
| `training.gradient_checkpointing` | true | DEFAULT | `trl` 1.16.0 (`SFTConfig`). |
| `training.attention` | sdpa | OWN | An implementation setting of the model load. No recipe names one. |
| `training.save_steps` | 50 | OWN | Operational. It sets where a requeued job resumes and no weight. The library default is 500. |
| `training.logging_steps` | 10 | DEFAULT | `trl` 1.16.0 (`SFTConfig`). |

The setting of appendix B.3 was published for a 32B model on another agent scaffold with a context window of 10,240 tokens. It is the one published LoRA setting of a policy in the method's source, and it is taken as published, except its context window (`training.max_length` above).

Numbers of the recipe that stand outside `rft.json`:

| Number | Where | Verdict | Note |
| --- | --- | --- | --- |
| K = 2 folds, seed 0 | `folds.json`, `folds_development.json` | OWN | The fold rule takes any K up to the number of single faults. |
| Five initial states per training combination | `CausalDiagnosis/environment/Causal_Diagnosis_Environment/start_state_seeds.py` | OWN | The states of a combination that no replicate of the test set plays. |
| LoRA bias none | `train_lora.py` | DEFAULT | `peft` 0.21.2 (`LoraConfig`). |
| Loss on the reply alone | `train_lora.py` | OWN | An option of the pinned trainer (`completion_only_loss` of `SFTConfig`). SWE-Gym does not state its loss mask. |
| Two checkpoints kept | `train_lora.py` | OWN | Operational (`save_total_limit`). |
| Declaration credit of the stream, zero | the GEPA step of the section "Training in the environment" of `CausalDiagnosis/docs/experiments.md` | OWN | So that no candidate climbs by declaring. |

### 3.6 The variants of the training table

Six variants per agent design, each recorded as `training_variant` in `run.json`.

| Variant | Label in the tables | Weights | Block | What it needs |
| --- | --- | --- | --- | --- |
| `as_released` | no training | base | none | nothing |
| `gepa` | GEPA | base | final block of the loop under the verifier's card | one loop per fold |
| `gepa_score_only` | GEPA on the score alone | base | final block of the loop under the score alone | one loop per fold |
| `ft` | fine-tuning | filtered adapter of the fold | none | sampling, data, one adapter per fold |
| `ft_gepa` | fine-tuning + GEPA | filtered adapter of the fold | final block of the loop run on that adapter | the adapter, then one loop per fold |
| `ft_unfiltered` | fine-tuning on unfiltered trajectories | control adapter of the fold | none | the same sampling runs, one adapter per fold |

Five comparisons per agent design: GEPA against no training, GEPA against GEPA on the score alone, fine-tuning against no training, fine-tuning + GEPA against no training, and fine-tuning against fine-tuning on unfiltered trajectories. The second and the fifth are the controls: a gain over the score-only card is due to the feedback text, and a gain over the unfiltered adapter is due to the verdict and not to exposure to the task. The five comparisons of the three designs on Top-1 and on pass form one family of tests under Holm.

What stays the same across the six variants: the base model and its precision, the server (SGLang with every adapter loaded), the preset, the tool servers, the clock, the test starts and the agent code. A variant changes the adapter named in the request, the block appended to the task message, or both. A quantized base, another model size and another serving engine are no variants of this table.

### 3.7 How a trained agent is evaluated against the prompted one

1. One serving job holds the base model and all adapters of the table. Every line of the part `training` plays on it, the lines without training included, so both rows of every comparison share one serving setup.
2. The line without training plays every test episode. The two lines of a trained variant play the same pairs of start and replicate, each pair by the model whose fold holds the start out (section 3.2).
3. Every line plays at the agent's own temperature, under the wall clock with one episode in flight and the cache emptied before each episode, as every row of record does.
4. Before its first episode a run of a trained variant checks its adapter and its block against their records (section 2.1), and with the check of section 3.8 against its own code.
5. The differences are paired by start and offset over the pooled test episodes, with Holm over the family of section 3.6. The strata of one and two faults and the folds are printed beside them and decide nothing.
6. A fold without an adapter writes marker runs, and the tables read the runs without training of that fold in their place. The paper marks such a cell.
7. The judge scores the evaluation episodes after the grid, in a job of its own. The verifier's outcome decides the tables, since the reflection model of GEPA is the judge model, and the judge's score is printed beside it.

### 3.8 One code identity for one training table

The rule. For each agent, the sampling runs, the loops and the evaluation lines of one training table carry one code identity. The code identity of a run is the hash that `run.json` records over the files that can change an episode or its score for that agent: the lists whose role is identity and the agent's own files (`LIST_ROLES` and `lists_of` in `CausalDiagnosis/experiments/run_verification/run_identity_file_lists.py`, and `CausalDiagnosis/experiments/run_verification/run_ledger/code_identity.py`). A commit that changes documents or checks alone leaves it unchanged. A change of a text that a model reads, of the tool contract or of the behavior of a tool between the sampling and the evaluation would test an adapter on prompts it was not trained on, and the comparison with the line without training would mix two effects.

What enforces it today, and what is added. The data builder already refuses sampling runs of different code identities (`check_identity`), the adapter is tied to its data manifest by a hash, and a block is tied to the adapter weights of its loop (`adapter_of`, `block_of`). The link from an evaluation run back to the code of the sampling runs is missing (section 2.2, finding 2). The addition uses the mechanism that the start check already has. `registration` lists the reasons why a run is not of record, and one of them is a trained variant that plays an adapter or a block built from runs stamped development (`stamped_inputs`). One more reason joins it: the code identity that the data manifest of the adapter records, or the one that the record of the block carries from the run of its loop, is missing or is not the run's own. A run with a reason is stamped development and enters no table, and a job submitted as a job of record stops on it. The export of a block writes the code identity of its loop into its record, which holds none today.

One path refuses and does not only stamp: a sampling run and a loop of GEPA on the registered split are refused when the start check gives any reason (`refuse_registered_training`, called from `run_online` in `run_loop.py`), so a loop on an adapter of another code identity does not start.

Where the change lands. Two of the files it edits, `start_check.py` and `adapter_and_block_records.py`, belong to the harness list, whose role is identity. The change therefore moves the code identity of every run of every row once. It is merged with a group of changes that moves the identity anyway, and never between two runs that have to share an identity. The sampling lines of the trial play on one commit, since the data step refuses sampling runs of two code identities. The trial is no training table: its training and evaluation play on a later commit on purpose, so that its trained lines show the reason of this section (section 3.9). `rft.json` lies in the training list, whose role is free, so a change of its values moves no run identity, and the record of the trainer carries the hash of the file (`source_record`). Beside the check, the cluster page says in one sentence that a training table of record keeps a training folder of its own per tree, as the runs do, since a later data step writes over the files of an earlier one.

### 3.9 The stages

Each stage ends with something complete, and the step from one stage to the next is released after its report is read. No stage sets a number of the recipe from what it measures, except the open value of section 3.4 and the split of the batch.

| Stage | Split | What plays | What it yields |
| --- | --- | --- | --- |
| trial 0 | none | The training environment and the smoke job of the trainer | The pinned environment loads on the card, and the trainer's arguments as the pinned release resolved them |
| trial 1 | development | One sampling line of the CausalDiagnosis agent on one fold | The episodes of a line, the seconds per episode under the declared load, the share of kept episodes, the calls dropped by reason, and the prompt lengths against `max_length` |
| trial 2 | development | The other sampling lines of that agent and fold, the data, both adapters, and the evaluation lines `as_released`, `ft` and `ft_unfiltered` of the trial in one replicate | The gate decision, the first adapters, and the proof that the token check, the serving of adapters and the checks before a run pass on real data |
| trial 3 | development | One loop of GEPA on the base weights under the verifier's card for that agent and fold, its export, and the evaluation line `gepa` | A finished loop with its block and record, with a second card for the reflection model |
| record 1 | registered | The CausalDiagnosis agent: its sampling lines of both folds, the data, the adapters of both arms and folds, and the lines `as_released`, `ft` and `ft_unfiltered` | Fine-tuning against no training and against its control for one agent design |
| record 2 | registered | The same agent: its three loops per fold, their export, and the lines `gepa`, `gepa_score_only` and `ft_gepa` | The five comparisons for one agent design |
| record 3 | registered | Both AssetOpsBench designs: all of record 1 and record 2 for each | The registered table and its family of tests |

The stages split over two commits. The sampling lines of trial 1 and trial 2 play on the first commit of section 5, every sampling line on that one commit, a second round included, also when it plays after the later commit lands. The rest of the trial plays on a later commit that holds the values of section 3.4 and the check of section 3.8: the smoke job of trial 0, the data jobs, the training jobs and the evaluation lines of trial 2, and trial 3. So trial 0 plays after the sampling lines, and its report is read before the data and training jobs of trial 2 are released. The data job compares the sampling runs with each other and not with its own tree (`check_identity`), so the manifest it writes on the later commit holds the code identity of the sampling runs. The lines `ft` and `ft_unfiltered` of trial 2 therefore play a code identity other than that of their adapters' data, and the start check gives them the reason of section 3.8, so the trial also runs that check from end to end (criterion 17).

The CausalDiagnosis agent comes first because it is the design that the project builds, and its order rule decides whether the filter keeps anything at all.

## 4. Settled questions this design applies

| Question | Answer | Where |
| --- | --- | --- |
| On which commit the runs of record play | On the commit after which no planned change moves the code identity of the three trained rows. The trial plays earlier, and its measurements size the record | 3.9, 5 |
| The scope and the order of the table | The registered table, played in the stages record 1 to record 3, each ending with complete comparisons for the agents it covers | 3.9 |
| Which methods stand for training | The two published methods, rejection sampling fine-tuning and GEPA. No policy gradient run | 3.1 |
| The numbers without a source, or apart from their source | The update recipe follows the published LoRA setting of the policy in SWE-Gym, except its context window (`training.max_length`). The two sampling numbers stay choices of this project and are stated as such | 3.4, 3.5 |
| LoRA alpha | Equal to the rank, by the rule of the LoRA paper | 3.5 |
| The maximum length | Settled after the trial measures the prompt lengths (open) | 3.4 |
| The code identity of a trained variant | Checked before a run (section 3.8) | 3.8 |
| The commits of the trial | Two: the sampling lines on one commit, then the smoke job, the data jobs, the training, the evaluation and trial 3 on a commit that holds the values of section 3.4 and the check of section 3.8, whose reason the trained lines then show | 3.9, 5 |
| The card of the reflection model | Unchanged | 2.2 |
| A block that names a training combination, which is a test combination of the other fold | Covered by the cross-fitting: the model of a fold never plays a combination its training saw, and the guard on fixed example texts does not apply to a trained block | 3.2 |
| The route of Plan-Execute on the experiments page | The page follows the code | 8 |

## 5. What the training path depends on

The sampling lines of the trial play on the first commit of the main branch that holds the order rule of the CausalDiagnosis agent ([work-order-rule.md](work-order-rule.md)), since that rule decides whether the filter keeps anything for that agent, and the rest of the trial, its smoke job and data jobs included, on the first commit that also holds the values of section 3.4 and the check of section 3.8. The reply limits of the reference designs ([reply-limits-reference-designs.md](reply-limits-reference-designs.md)) decide which calls of the two other designs end cut and so become no example, and the clock decides when an episode ends; the trial reads whatever the commit of its first stage holds.

The runs of record play on the commit after which no planned change moves the code identity of the three trained rows. The designs of this folder that change a text, a tool or a rule that these rows read come before it, among them the bounded waits and the time tools ([waits-and-notices.md](waits-and-notices.md)), the end of an episode on a format error ([format-errors.md](format-errors.md)), the example and the descriptions of the tool audit ([tool-use-audit.md](tool-use-audit.md)) and the item ladder of the environment ([environment-ablation-ladder.md](environment-ablation-ladder.md)). The adapters of the trial carry the code identity of their sampling runs, and its blocks that of their loops. They stay results of a trial and enter no table.

What depends on no commit: the sources of section 3.5, which are read from papers and code. The check of section 3.8 is merged with the next group of changes that moves the code identity, since it moves the identity of every row itself.

## 6. Cost

No run of this tree has measured the seconds of an episode on the cluster, so the design gives counts as formulas and ceilings, and no estimate.

The rule of the tree for the hours of a job: the episodes of the cut times the seconds of one episode, over 3,600 times the runs in flight, with the seconds read from the `CALL_LATENCY` lines of a trial run (`CausalDiagnosis/cluster_jobs/README.md`). Every episode of the training path plays on a preset with the wall clock, at one run in flight on one card. The ceiling of an episode is the wall limit `EPISODE_WALL_LIMIT_S` of the runner, 1,800 s, half a GPU hour.

| Stage | Episodes | Other jobs |
| --- | --- | --- |
| trial 0 | none | The build of the training environment on a compute node and one smoke job on one card |
| trial 1 | the training initial states of one fold of the development split | none |
| trial 2 | `samples_per_state` minus one further sampling lines of that size, then one replicate of the three evaluation lines | One CPU job for the data, and one training job per arm on one card each |
| trial 3 | at most `gepa.max_episodes` in the loop, then one replicate of the line `gepa` | A second card holds the reflection model while the loop plays |
| record 1 | `samples_per_state` times the training initial states of a fold, for each of the two folds, then the three evaluation lines | One CPU job for the data per fold, and one training job per arm and fold |
| record 2 | at most `gepa.max_episodes` per loop, three loops per fold, then the three evaluation lines | The card of the reflection model during the loops |
| record 3 | record 1 and record 2 for each of the two AssetOpsBench designs | The training jobs of record 1 and the loops of record 2, for each design |

An evaluation line without training plays every test episode, and the two lines of a trained variant together play the same number. A second round of sampling adds `samples_per_state` times the training initial states of the fold for each agent and fold that needs one. An episode that the infrastructure broke is played once more. The judge pass over the evaluation episodes needs a card of its own.

How far the ceiling is from an estimate. An episode under the wall clock ends when its charged thinking passes the horizon, so most episodes end before the wall limit, while the time of tool calls is not charged and adds to the wall time of an episode. The first sampling stage of the trial replaces any assumption with a measurement, and the stages after it are sized from its `CALL_LATENCY` lines by the rule above. The jobs of the tree ask for one card for at most the job limit of the cluster, a training job resumes after a requeue, and a run continues from its last finished episode in the next job.

## 7. Edge cases

Cases 1 to 17 and 19 to 24 hold on this tree and are listed so that a run plan can rely on them. Cases 18 and 25 follow from section 3.8.

| # | Case | What happens | Where |
| --- | --- | --- | --- |
| 1 | The first round keeps fewer episodes than the minimum | The data step prints `second round due`. The lines of the second round come from the part `second_round` of the grid lists, the data step runs again on both rounds, and the control draws from both | `build` and `main` in `rejection_sampling_examples.py`, `CausalDiagnosis/experiments/cluster_runs/grid_job_lists.py` |
| 2 | Still below the minimum after the second round | No adapter. The trainer refuses the data. The lines of `ft`, `ft_gepa` and `ft_unfiltered` of that fold write marker runs that play no episode, the tables read the runs without training of that fold, and the loop on the adapter is not run | `check_gate` in `train_lora.py`, `adapter_of`, `block_of` |
| 3 | Runs of a second round are given although the first round reached the minimum | The data step refuses them | `build` |
| 4 | One fold of an agent trains and the other does not | The gate of each fold is read alone. The pooled difference of the variant reads the adapter in one fold and the runs without training in the other, and the table marks the cell | the section "Training in the environment" of `CausalDiagnosis/docs/experiments.md` |
| 5 | Deterioration puts a single fault of the held-out fold into a sampled episode | The episode leaves the data before the filter and before the draw of the control, whatever its outcome, and the `LEFT OUT` line counts it | `build`, `main` |
| 6 | A model call that raised, an empty reply, a reply cut at the token cap | No example, counted by reason in both arms. An episode without a usable call is neither kept nor in the pool of the control | `call_examples`, `DROPPED` |
| 7 | An example longer than `max_length` | Left out and counted, never cut. A file whose every example is longer stops the trainer | `prepare` in `train_lora.py` |
| 8 | The trainer encodes a prompt to another token count than the server counted | The job stops and names the call | `encode`, `prepare` |
| 9 | The chat template prints the date | The date is pinned to the day of the sampling run, and a pin that does not reach the template stops the job | `pinned_clock`, `check_pin` |
| 10 | A training job is requeued | It resumes from the last checkpoint when the record of its inputs is the same, stops otherwise, and moves or deletes nothing | `checkpoint_to_resume`, `train_lora.sbatch` |
| 11 | The sampling runs of one agent and fold differ in asset, split, configuration, code identity, model, tool servers, MCP switch, store, sampling temperature or stamp | The data step refuses them and names the field and two runs | `check_identity`, `IDENTITY` |
| 12 | A seed outside the training initial states of the fold | The data step refuses the episode | `check_training_starts` |
| 13 | The server started before the training job of its adapter ended | The run is refused, since the server holds other weights under that name | `check_served_after_training` |
| 14 | An adapter folder beside a gate that says no adapter, or data that waits for its second round | The run is refused | `adapter_of` |
| 15 | A record of another split, asset or fold convention | Refused, so no file of the trial enters a run of the registered split | `check_fold_convention`, `check_split`, `check_asset` |
| 16 | A sampling run or a loop on the registered split that is not of record | Refused before its run folder exists. The registered training starts lie on test combinations of the other fold and are played on a clean pushed commit alone | `refuse_registered_training` |
| 17 | More than one run in flight on the preset of the training table | The run is not of record | `registration` |
| 18 | The data of an adapter, or the loop of a block, was played on another code identity than the evaluation run | One more reason of the start check, beside the stamp of an adapter or a block. The run is stamped development, and a job submitted as a job of record stops | section 3.8, `registration` |
| 19 | The reflection model answers no proposal of a loop | The loop fails after the registered number of unanswered proposals in a row, and the export refuses a loop without an answered proposal | `UNANSWERED_PROPOSALS_KEY`, `export` in `block_export.py` |
| 20 | A second loop would replace a different block | The export refuses | `export` |
| 21 | A job reaches its time limit | A run continues from its last finished episode in the next job, and a loop job requeues and takes up every loop where it stopped | `CausalDiagnosis/cluster_jobs/README.md` |
| 22 | A block grows until the prompt leaves no room in the context | The episode ends by the context, as any other episode whose prompt is too long | the driver |
| 23 | The reflection model is the judge model | The verifier's outcome decides the table, and the judge's score is printed beside it | section 3.7 |
| 24 | A policy is to be trained through reset and step on the preset of the training table | Not possible by design: both wrappers refuse a configuration whose clock charges thinking time, since they run in the process of their caller | `HydraulicRigGym.__init__`, `THINKING_MODES` |
| 25 | A loop of GEPA on the registered split is to play an adapter of another code identity | The loop is refused before its run folder exists, since a loop on the registered split starts only without a reason | section 3.8, `refuse_registered_training`, `run_online` |

## 8. Change list by file

Parts A and B are built and checked in that order, and part C plays in the stages of section 3.9. Paths are relative to the root of the repository.

| Part | File | Change |
| --- | --- | --- |
| A | `CausalDiagnosis/docs/experiments.md`, the table of numbers of the section "Training in the environment" | Each key of `rft.json` gets its verdict and its source or closest published value, the content of section 3.5, and each number outside the file gets a row. The values of the update follow section 3.4. The sentence of the data step on the route of Plan-Execute follows the code (section 2.2, finding 5) |
| A | `CausalDiagnosis/configs/training/hyd_1/rft.json` | Unchanged. The five values of section 3.4 land in a change of their own: `lora.r` 64, `lora.alpha` 64, `training.epochs` 5, `training.learning_rate` 5e-4, and `per_device_batch` times `gradient_accumulation` equal to 8, with the split set at the trial. No other key changes |
| A | `CausalDiagnosis/training/README.md` | One paragraph that names the three sources and points to the table |
| A | `CausalDiagnosis/training/tests/`, one new test | Fails when a leaf key of the registered file of an asset has no row in the table, with the keys read from the file |
| B | `CausalDiagnosis/training/gepa_prompt_optimization/block_export.py` | `export` writes into the record of a block the code identity of the run of its loop, read from `run.json` of that run |
| B | `CausalDiagnosis/experiments/table_definitions/training_variants/adapter_and_block_records.py` | The record that `adapter_of` returns carries the `code_identity` of the data manifest, for a trained fold and for a marker. The record that `block_of` returns carries the code identity of its export record |
| B | `CausalDiagnosis/experiments/episode_runners/run_episodes/start_check.py` | One more reason in `registration`, beside the stamp: a trained variant plays an adapter or a block whose code identity is not the run's own. A record without the field gives the reason too |
| B | `CausalDiagnosis/experiments/table_definitions/tests/test_training_variants.py` | New tests of the reason. An existing test that has to change goes into a commit of its own. `CausalDiagnosis/experiments/episode_runners/tests/test_run_episodes.py` runs and is not edited |
| B | `CausalDiagnosis/docs/experiments.md`, `CausalDiagnosis/cluster_jobs/README.md` | One sentence each: what the reason compares, and that a training table of record keeps a training folder of its own per tree, since a later data step writes over the files of an earlier one |
| C | no file of the repository | The trial writes under the runs root and a training folder of its own on the cluster. Its report stays outside the repository |

The paper gains a table of the recipe with its sources in its appendix, with the paper's own changes.

## 9. Done criteria, as commands

Every command runs from the root of a clone of the base commit, named BASE below, never in a shared working tree, with the Python of the repository first on the path as the Quick start of the repository sets it. The cluster commands are those of `CausalDiagnosis/cluster_jobs/README.md`, the section on the trial of the training path, with `H` set as that page sets it. `<fold>` is the first fold of the development split.

Part A, the sources and the recipe.

1. Every leaf key of the registered file of every asset stands in a row of the table that also holds its verdict. This command prints `MISSING []` and exits 0. On BASE it lists every key.

```bash
python3 - <<'PY'
import glob, json, sys
VERDICTS = ("SOURCE", "OTHER ROLE", "DEFAULT", "OWN", "not a number")
def leaves(d, p=""):
    for k, v in d.items():
        if isinstance(v, dict):
            yield from leaves(v, p + k + ".")
        else:
            yield p + k
doc = open("CausalDiagnosis/docs/experiments.md", encoding="utf-8").read()
rows = [line for line in doc.splitlines() if line.startswith("|") and any(v in line for v in VERDICTS)]
missing = sorted({k for path in glob.glob("CausalDiagnosis/configs/training/*/rft.json")
                  for k in leaves(json.load(open(path, encoding="utf-8")))
                  if not any("`" + k + "`" in row for row in rows)})
print("MISSING", missing)
sys.exit(1 if missing else 0)
PY
```

2. Part A changes no registered value: `git diff --exit-code BASE -- CausalDiagnosis/configs/training` exits 0. The change of section 3.4 that sets the values is judged by this command, run against its own base. It prints, for every asset, the changed keys among `lora.r`, `lora.alpha`, `training.epochs`, `training.learning_rate`, `training.per_device_batch` and `training.gradient_accumulation` alone, with the values of section 3.4 and an effective batch of 8.

```bash
python3 - <<'PY'
import glob, json, subprocess
def leaves(d, p=""):
    for k, v in d.items():
        yield from (leaves(v, p + k + ".") if isinstance(v, dict) else [(p + k, v)])
for path in glob.glob("CausalDiagnosis/configs/training/*/rft.json"):
    old = dict(leaves(json.loads(subprocess.run(["git", "show", "BASE:" + path], capture_output=True, text=True, check=True).stdout)))
    new = dict(leaves(json.load(open(path, encoding="utf-8"))))
    changed = {k: new.get(k) for k in old.keys() | new.keys() if old.get(k) != new.get(k)}
    print(path, changed, "effective batch", new["training.per_device_batch"] * new["training.gradient_accumulation"])
PY
```

3. `python -m pytest CausalDiagnosis/training/tests -q` exits 0, and the new test fails when a row of the table is removed.
4. `git diff BASE..HEAD -- CausalDiagnosis/docs CausalDiagnosis/training/README.md | grep -n -E "/(Users|home)/|[0-9]{2}:[0-9]{2}Z"` prints nothing. The changed pages name no person and hold no measured number.

Part B, the code identity of a trained variant.

5. `python -m pytest CausalDiagnosis/experiments/table_definitions/tests/test_training_variants.py CausalDiagnosis/experiments/episode_runners/tests/test_run_episodes.py CausalDiagnosis/training/tests -q` exits 0. No test of `test_run_episodes.py` changes: `git diff --exit-code BASE -- CausalDiagnosis/experiments/episode_runners/tests/test_run_episodes.py` exits 0.
6. The new tests fail without the change. Restore the three code files from BASE with `git restore --source BASE -- <the three files>`, run the pytest command of criterion 5, see the new tests fail and no other, and put the change back with `git restore --source HEAD -- <the three files>`.
7. No grid line moved: `python -m CausalDiagnosis.experiments.cluster_runs.grid_job_lists` exits 0 and `git diff --exit-code BASE -- CausalDiagnosis/cluster_jobs/grids` exits 0.
8. Property 2 of section 10 passes, and it reads the variants from `training_variants` and names none.
9. The differential of section 10 prints only the approved differences.
10. The full suite passes once on the head of the branch, by the test command of the Quick start, on a tree named by its hash.
11. The text of the new reason holds the words `code identity`. A new test asserts it on a run whose adapter's data carries another identity, and fails when the words are removed from the text.

Part C, the trial on the cluster.

12. `bash $H/0_setup/setup.sh status` prints `SETUP_OK` on the clone of each of the two commits that the trial plays, and every sampling line of the trial plays on one commit.
13. Trial 0: `grep -c -E "^SMOKE the trainer's arguments|^CD_TRAIN_DONE smoke" <log of the smoke job>` prints 2.
14. Trial 1: the run folder of the line holds a `run.json` with its end, and `grep CALL_LATENCY <log of the job>` prints one line for the run.
15. Trial 2: the data job plays on the later commit of section 3.9, and `grep -E "^(GATE|LEFT OUT) causal f<fold>" <log of the data job>` prints two lines, and the `GATE` line ends in `trained`, `second round due` or `no adapter`.
16. Trial 2, when the gate says trained: `grep -c "^CD_TRAIN_DONE causal" <the two training logs>` prints a count of 1 for each of the two logs, and `test -s $HYD_TRAINING/adapters/rft_causal_f<fold>/training_manifest.json` passes, as does the same test for `rft_causal_unfiltered_f<fold>`.
17. Trial 2: the evaluation run of `ft` ends on a code identity other than the one its adapter's data was sampled on, and its start check gives it the reason of section 3.8, so the trial runs that check from end to end. This prints the name of the adapter, `False`, and a list that holds that reason, whose text names the code identity:

```bash
python3 -c "import json,sys; r=json.load(open(sys.argv[1])); d=json.load(open(sys.argv[2])); print(r['adapter']['name'], d['code_identity']==r['code']['identity'], [s for s in r.get('stamp_reasons', []) if 'code identity' in s])" <run folder of the ft line>/run.json $HYD_TRAINING/data/causal_f<fold>/manifest.json
```

18. Trial 3: `test -s $HYD_TRAINING/blocks/gepa_causal_f<fold>.txt && test -s $HYD_TRAINING/blocks/gepa_causal_f<fold>.json` passes, and the evaluation run of `gepa` ends.
19. One report per stage, a file outside the repository: the commit, the job ids, the card, the episodes played, the seconds per episode from the `CALL_LATENCY` lines, the kept and sampled episodes from the `GATE` line, the dropped calls by reason from the data manifest, the largest prompt token count of a call, and from each training manifest the examples, the examples over the maximum length, the optimizer steps and the start and end of the job.

The stages record 1 to record 3 get their criteria with the change that releases them. They rest on the checks that a run of record already passes: `record-check` of `run_ledger` says that the run is of record, every sampling line and loop of the registered split refuses a run that is not of record (`refuse_registered_training`), and `verify_results_folder.py` rebuilds the training table from the synced runs.

## 10. Verification design

**The end-to-end run on the path that ships.** Part C is that run: the jobs of `CausalDiagnosis/cluster_jobs/` submitted through their submission script, the same scripts, grid parts and checks that the runs of record use, on the development split with a training folder of its own. It passes through every joint of the path once: the pinned training environment on the card, a sampling run under the declared load, the data step with its gate, the trainer with its token check against the server's counts, the serving of adapters beside the base model, the checks before a run of a trained variant, a loop with a second card for the reflection model, the export of a block, and an evaluation run on an adapter and on a block. A unit test with a stand-in trainer proves none of these joints.

**Property tests, with their invariants.** Each reads its inputs from the registered files and from a second asset, the tiny asset of the dataset tests, so that no count of one asset enters a test.

1. The sources cover the file. For the registered file of an asset, and for a copy with one more key, the table has a row for every leaf key of the first and misses the added key of the second. New.
2. The reason follows the identities. For any two identity strings, the start check gives the new reason exactly when the identity of the adapter's data or of the block's loop is missing or differs from the run's own. A run of `as_released` never gets it, and a marker fold is compared as a trained fold is. New.
3. The same test rows. For every agent and trained variant, the pairs of start and replicate that its fold lines play equal the pairs of the line without training, each once (`test_a_trained_run_plays_the_test_episodes_of_the_fold_its_model_holds_out_and_the_untrained_run_all_of_them` in `test_training_variants.py`). On this tree.
4. Held-out folds. No training initial state of the model of a fold holds a fault of that fold or one that a repair reaches, and no training start equals a test start with its offset (the tests of the split and of the training starts). On this tree.
5. The control reads no verdict (`test_the_control_draws_as_many_episodes_without_reading_a_verdict` in `test_rejection_sampling_examples.py`). On this tree.
6. The gate. An adapter trains exactly when the kept episodes reach `kept_per_training_state` times the training initial states, and a second round is due exactly when they do not and a round is left (`gate_of`, `test_the_gate_counts_kept_episodes_against_the_training_states_and_asks_for_one_more_round`). On this tree.

**Differential tests, old against new on the same inputs.** The old side is BASE and the new side the head of part B. Inputs: every line of the two training grids against a fixture training folder whose records carry the run's own identity, and one fixture loop for the export. Approved differences, written before the comparison:

1. the record of an adapter and of a block carries one more field, the code identity, and `run.json` of a trained variant carries it inside those records;
2. a trained variant on a fixture of another identity, or without the field, gets one more reason and is stamped development;
3. the experiments page holds the sources of the numbers and one sentence on the reason, and the cluster page one sentence;
4. the code identity of every run differs between BASE and the new tree, because two of the changed files belong to the harness list, so every stored digest that pins it is computed again once.

Everything else is equal: the grid files byte for byte, the registered files, the example files and the manifest that the data step writes from the same runs, the arguments of the trainer that the smoke run prints, and the reasons of every run without a trained variant.

**Cheap checks, in this order.** `python -m py_compile` on the changed files, the JSON of the registered files parsed, the tests of the changed folders (criterion 5), the command of criterion 1, and only then a sampling line. The smoke job of trial 0 comes before the first data or training job (section 3.9). The full suite runs once on the head of the branch.

**What the change does not edit.** The grid files, the registered files, the registered analysis, the stored tables and the tests that exist on BASE. A test of BASE that has to change is edited in a commit of its own.

## 11. Risks

| # | Risk | Evidence | What the design does |
| --- | --- | --- | --- |
| 1 | The filter keeps too little. The gate needs a kept share of one episode in `samples_per_state` for an agent and fold, and half that share after the second round | No run of this tree has measured a pass rate on the training starts, and the order rule of the CausalDiagnosis agent decides what it can keep | Trial 1 and trial 2 measure the kept share on development before any registered sampling. The registered gate and the marked cells are the answer when a fold stays below it. The stages put the agent that the project builds first |
| 2 | The trial does not reach its own gate, so the adapter half of the path stays unproven before record 1 | The development starts are the recorded combinations outside the test set, which differ from the registered training starts, so the kept share of the trial is no estimate of the registered share | The trial is read as a proof of the path and not as an estimate. When its gate fails after its second round, the report says so, and record 1 becomes the first proof of the adapter half or a trial on other starts is played |
| 3 | Examples above 32,768 tokens are left out, and they come from the longest episodes | Section 2.2, finding 4 | Trial 1 reports the prompt lengths of every call, and the open value of section 3.4 is settled from them |
| 4 | Fine-tuning on the agent's own passing episodes gives little or no gain | Its source reports gains of a few points over two iterations and names the method among the reasons for the limited gain of its larger model (SWE-Gym, section 4.3) | The table reports what it finds. The control separates a gain of the filter from exposure, so a null result is still readable. No number of the recipe is tuned on a result |
| 5 | The two AssetOpsBench designs yield few examples | A reply cut at the cap is no example (`DROPPED`), and under the design of [reply-limits-reference-designs.md](reply-limits-reference-designs.md) the reference designs keep, on the rows with the MCP, the limit of 500 new tokens of their source on every call but the action reply | Record 3 comes last. A fold below the gate is a marked cell, which the paper defines |
| 6 | The cost. Every episode plays alone under the wall clock, and the loops and the judge need a second card | Section 6 | Stages with a measured gate between them |
| 7 | An adapter of one code identity is evaluated on another | Section 2.2, finding 2 | Part B |
| 8 | The card of the reflection model names the measures | Section 2.2, finding 7 | The card is the verifier's verdict by design, and no text that the agent reads changes |
| 9 | The cluster: the job limit, preemption and two kinds of card | The jobs of `CausalDiagnosis/cluster_jobs/` | Every step resumes (cases 10 and 21 of section 7), and a run of record pins its card |
| 10 | The new field inside the adapter and block records breaks a reader of `run.json` | The table of what each agent trained on and `verify_results_folder.py` read those records | Criterion 10, the full suite, and the differential of section 10 |

## 12. Sources

- SWE-Gym: J. Pan et al., "Training Software Engineering Agents and Verifiers with SWE-Gym", ICML 2025, arXiv:2412.21139. Sections 4.1 to 4.3 and 5.1.1, appendices B.2 and B.3.
- GEPA: L. A. Agrawal et al., "GEPA: Reflective Prompt Evolution Can Outperform Reinforcement Learning", ICLR 2026, arXiv:2507.19457. Algorithm 1 and appendix G.4.
- LoRA: E. J. Hu et al., "LoRA: Low-Rank Adaptation of Large Language Models", ICLR 2022, arXiv:2106.09685. Section 4.1.
- The pinned libraries, at the versions of `requirements-train.txt`: `transformers` 5.19.0 (`TrainingArguments`), `trl` 1.16.0 (`SFTConfig`) and `peft` 0.21.2 (`LoraConfig`).
- The code that the papers name, read at its main branch since no file of the repository pins it: Unsloth (`unsloth-cli.py`), torchtune (`recipes/configs/qwen2_5/7B_lora_single_device.yaml`) and the gepa package (`gepa/api.py`).
