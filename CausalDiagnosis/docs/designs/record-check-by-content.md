# The record check by content

Status: settled, not built on this commit. This page is the whole design.

Base: the main branch as of this page. Every path and name below was checked on that tree.

## 1. Problem

A run is of record today when the commit it recorded stands on a branch of origin, and its replay certificate must be written on a clone of that very commit. A rewrite of the public history changes every commit id, so after a rewrite no run can be certified and no recorded commit can be found, although the code that played the run may be unchanged byte for byte. The record of a run already holds the content that matters: the SHA-256 of every file of the run identity lists. The check reads that content instead of the commit id.

## 2. The current rule

### 2.1 At the start of a run, by commit id, in a tree that names its own commit

All in `CausalDiagnosis/experiments/run_verification/run_ledger/code_identity.py`:

1. The tree is a repository at its own root (`git_state`).
2. Nothing under a code root differs from the commit, and no file is in no list (`tree_record_reasons`, `tree_files`).
3. Every loaded file is tracked (`untracked_loaded`, asked by `CausalDiagnosis/experiments/episode_runners/run_episodes/start_check.py` and again at the end by `run_record.py`).
4. The commit stands on a branch of origin: `git branch -r --contains HEAD` is not empty, any remote branch, with the remote refs as last fetched.

The run then records `code = {commit, dirty, files, identity, ...}` (`code_record`). `files` holds the full SHA-256 of every listed file per list, and `identity` is the SHA-256 over the sorted (list, path, digest) triples of the lists of role identity for the agent (`identity_of`). The record check of a tree prints `RECORD <commit>` (`record-check` of `run_ledger/command_line.py`), which `CausalDiagnosis/cluster_jobs/functions.sh` reads, and the folder of the runs of record is named by the first digits of the commit. A clone on the cluster is made from the full id of a pushed commit (`CausalDiagnosis/cluster_jobs/0_setup/clone_commit.sh`).

### 2.2 After the run: the part a history rewrite breaks

| Site | Behavior today |
| --- | --- |
| `certify` (`CausalDiagnosis/experiments/run_verification/replay_check/certificate.py`) | the commit of the tree must equal `code.commit` of run.json, else NOT_HERE. After a rewrite no clone can stand at the old id, so such a run can never be certified |
| `certify`, the tree itself | `git_state([])` asks `git status` only when paths are given, so a dirty clone at the right commit certifies, and no file list is compared |
| the certificate's name and binding | named `replay_<first digits of the commit>.json`; records `run_identity`, `run_commit`, `checked_identity`, `checked_commit` |
| `certified()` | looks the certificate up by the run's commit, requires `checked_commit` to equal it and `run_identity` to equal `code.identity`; never reads `checked_identity`, on the ground that a clone of the run's commit holds the run's files by construction. No program calls it yet |
| the pushed commit, after the fact | `on_origin` is written by `run_record.py`, and no check reads it |
| the wording of the rule | `CausalDiagnosis/docs/experiments.md`, the docstring of `replay_check/__init__.py`, `verify_results_folder.py` and `CausalDiagnosis/cluster_jobs/README.md`: "the commit that the run records is its record", "on a clone of the run's own commit" |

Tests that pin this behavior: the record-check tests of `CausalDiagnosis/experiments/run_verification/tests/test_run_ledger.py`; the commit helpers, the tree-copy certificate case, the certify-on-a-clone cases and the `certified` case of `test_replay_check.py`; the certificate case of `test_verify_results_folder.py`.

### 2.3 What already compares by content, and stays

The group key of the tables (`CausalDiagnosis/evaluation/result_tables/pooling_rules.py`), the pending lines of a grid, the changed files of a replay, the refusal to take up a run in the ledger, the code of the tables in `INDEX.json` (`index_file.py`), the identity of a judge record (which hashes the judge's code and not the commit), and the matcher of an upload (`upload_manifest.py`, which already hashes blob contents).

### 2.4 Where a commit id is only recorded or shown, and stays

`INDEX.json` (`record.commits` and `inputs.commit`), the page heads and the selector `--commit` of `pooling_rules.py` (it compares a prefix with the recorded string and keeps whole groups, so two runs of one content and two ids stay together), the roots that are not of record, the run review pack, the tracking export and the episode judge.

## 3. The design

### 3.1 Terms

- Identity record of a run: the set R of triples (list, path, SHA-256) over the lists of role identity for the run's agent, as `code.files` of run.json holds them; `code.identity` is its hash.
- A commit C holds the identity content of a run when the triples of C's tree, under the list rules the run played with, equal R: every recorded file is there with the recorded digest, and C holds no further file of an identity list.
- Branch of record: the default branch of origin (`refs/remotes/origin/HEAD`).

### 3.2 The two rules

**The record check.** A run is of record when its start check registered it (unchanged) and the branch of record holds a commit that holds its identity content. The recorded commit id is a fact of the run, where that content stood when the run played, and is not compared.

**The certificate.** A certificate is written by a clean tree on the branch of record whose own identity for the run's agent equals the run's identity, and it binds that identity and the platform. `checked_commit` and `run_commit` stay in the certificate as recorded facts. `certified()` requires `checked_identity` = `run_identity` = `code.identity` and no longer compares commit ids.

Verdicts have three values: MATCH, NO_MATCH, CANNOT_TELL. The invariant: the check may refuse a run it could have accepted, and then says why and what decides it, but it never accepts a run whose identity content the branch of record does not hold.

### 3.3 What stays by id, and two repairs of the start check

The start check runs in a tree that names its own commit, so at that moment "by id" and "by content" are the same statement, and rules 1 and 2 stay. Two repairs make the later content check sound:

- **Rule 3 widens** from the loaded files to every file of every list of role identity, the union over every declared agent: each must be the file that HEAD holds at its path, byte for byte (the SHA-256 of the file equals that of the blob; one `git ls-tree` and one `git cat-file --batch` per start). Today `git status` cannot see an ignored file that sits in an identity folder (the root `.gitignore` ignores names such as `local_settings.py`, `lib/`, `*.log`), `tree_files()` hashes it into the identity, and no commit holds it. By id such a run passes; by content it could never match, even at its own commit. The same holds for a checkout whose bytes differ from the blobs through a line-ending conversion. With the wider rule 3 the record of a registered run equals its commit on every compared file by construction. The bound and free lists stay under rules 2 and 3 as they are, so a stray ignored file in a bound folder, such as a job log under `CausalDiagnosis/cluster_jobs`, stamps no run.
- **Rule 4 names the branch of record** instead of any remote branch. A side branch can be deleted, and one ref for the start and for the later check keeps a registered run from failing later. A run started from a clone of a commit that only a side branch holds carries the stamp development.

### 3.4 What the record gains

Three keys under `code` of run.json, so that the check reads the record and not the list rules of whichever tree runs it:

| Key | Content | Why |
| --- | --- | --- |
| `identity_lists` | the names of the lists of role identity for the run's agent | which lists of `files` form R; otherwise the checker would take them from its own `LIST_ROLES`, which may have moved |
| `roots` | `CODE_ROOTS` as the run had them | which paths of a commit count at all |
| `left_out` | the tracked paths under the roots that no list holds, paths only | tells a file that the run's rules left out from a file that the run's tree did not have |

A record without these keys (every run.json written so far) is read with the checker's roles and roots, after the self-check that the triples it derives hash to `code.identity`; where that fails, the verdict is CANNOT_TELL. Without `left_out` the set E of section 3.5 also holds the files that the rules left out, so such a record is judged through the list rules, which a clean clone of the candidate always has.

### 3.5 The search and the verdict

Input: a run.json, a repository, a ref (the branch of record). Output: a verdict, the commits that match (best first), and for NO_MATCH the nearest commit with the identity files that differ.

1. Preconditions, each a CANNOT_TELL with its reason: the folder is no repository at its own root; the ref does not resolve; the record holds no `code.files`; the self-check of section 3.4 fails.
2. Condition (a), from the record alone: the commits reachable from the ref (every ancestor, merges included) that hold every path of R with the recorded digest. One `git cat-file --batch-check` process answers `<commit>:<path>` for the commits still standing, first on one recorded path over all commits, then on every recorded path over the survivors; each distinct blob id is hashed once through one `git cat-file --batch`. The search reads the trees, the batch-check pass and the blob hashes itself, through a number of git processes that does not grow with the history (criterion 8); `blob_hashes` of `upload_manifest.py` cannot serve, since it cannot read the line of a missing object. When no commit passes: NO_MATCH, and only then the full pass over every commit and path runs to name the nearest commit and the files that differ.
3. Condition (b), no extra identity file. For a commit that passes (a), E is its set of tracked paths under the recorded roots that the record names neither in `files` (any list) nor in `left_out`.
   - E is empty: MATCH. No list rule of the checker was used. This is the case of the run's own commit and of any rewrite that changes contents and no path.
   - E is not empty and the checker's own harness list equals the record's harness list: the list rules are the run's (every module that decides a list lies in harness, the declaration of every framework included, which is read as text and never imported), so E is classified with `lists_of()`; a path of E in a recorded identity list refutes the commit, otherwise MATCH.
   - E is not empty and the harness lists differ: the commit is a candidate, CANNOT_TELL, with the remedy named: the same command from a clean clone of that candidate, where the harness list equals the record's by condition (a).
   An empty E is exact: every tracked path of the commit under the roots is then a path the run recorded or left out; a list is a function of the path alone once the modules that decide it are fixed, and condition (a) fixes them, since they are identity files; so the commit's identity files are the recorded ones and nothing else.
4. Overall: MATCH when a commit matches; else CANNOT_TELL when a candidate stands; else NO_MATCH.
5. Order of several matches: the recorded commit first when it is among them; then the fewest differing files over all recorded lists, bound and free included; then the oldest. So the run's own commit is named whenever it still exists.

A blob that the repository lacks (a partial clone, lazy fetch off) makes the commits that need it CANNOT_TELL, never NO_MATCH. In a shallow repository a MATCH stands, while NO_MATCH is reported as CANNOT_TELL, since the cut history may hold the commit.

### 3.6 Where the rule is asked

| Place | What it does |
| --- | --- |
| `replay_check match RUN_FOLDER [--ref REF]` | prints `CONTENT_MATCH <commit>` per match, or `CONTENT_NO_MATCH` with `NEAREST <commit>` and one `DIFFERS <path>` per file, or `CONTENT_UNKNOWN` with `CANDIDATE <commit>` and `REASON` lines; exit 0, 1, 3. It names the commit to clone for a certificate |
| `replay_check certify` | the certificate rule: the tree passes the tree rules of the start check (a repository at its own root, clean, every file in a list, HEAD on the branch of record) and its identity equals the run's; else NOT_HERE with the reasons and, for an identity that differs, the identity files that differ |
| `verify_results_folder.py --record` | a fifth check beside runs, ledger, replay and tables: the record check for every run of record of the index, one line per run in VERIFY.md (names and commits, no value); NO_MATCH and CANNOT_TELL both count as differences |
| `publish_check.py` | the record check gates it too, so a run folder of record goes to the branch of the runs only with MATCH |
| the table tools (`pooling_rules.py`, `index_file.py`, `tables_from_runs`, `leaderboard.py`) | unchanged and free of git: they read run.json alone |

### 3.7 Which runs the rule serves

Runs whose identity files stand on a commit that also holds the new check. A certificate is written by the code of the certifying commit, and that commit holds the run's identity files, so a run played before the change can be certified by content only where a commit pairs its identity files with the new replay check (section 5 keeps the checker side out of the identity lists for that reason); elsewhere it keeps the rule of its own tree, by id. For every later rewrite the rewritten commits carry the new code. The replay code itself lies in the list analysis, which is bound and not identity, so a matched commit may hold a later replay check than the run's commit; the certificate names such files under changed, and its ledger event hashes the code that wrote it.

### 3.8 The label of record of the invariant digests

`CausalDiagnosis/experiments/run_verification/invariant_digests.py` reads a label of record of its digest file, which names a commit and is checked only for the form of the id. The golden digest tests of the datasets package, in `test_digests.py`, compare only with such a label and skip because none exists. This change deletes that unused label of record with its tests and the file `test_digests.py` whole, rewords the sentences that name the golden tests, and removes the option `SUITE_DIGESTS` of `CausalDiagnosis/cluster_jobs/1_checks/run_suite.sbatch` with its test expectation, which the deletion leaves without a use. The digests themselves and every other use of `invariant_digests.py` stay.

## 4. Edge cases

| Case | By id today | By content |
| --- | --- | --- |
| A rewrite changes only commit ids (messages, authors, dates) or only files outside the identity lists (tests, documents, rendering, results, files outside the roots) | the id is gone: no clone, no certificate | MATCH on the rewritten counterpart |
| A rewrite changes or removes an identity file in every commit that held the recorded version | as above | NO_MATCH; the report names the nearest commit and the file. The run is no longer of record and its rows are played again, the rule the docs already state for a fault fixed later |
| A rewrite renames or moves an identity file | as above | NO_MATCH: the path is part of the triple, and imports follow paths. No rename detection |
| A rewrite adds a file to an identity folder (a split, a new module found by a folder scan) | as above | the recorded files all match and the new file is in E; with the run's list rules at hand it refutes the commit, otherwise CANNOT_TELL with the candidate named |
| The run played on a commit that was never pushed | rule 4 gives a reason at the start, and the run carries the stamp development | unchanged; no later push lifts the stamp |
| The commit stood on a branch of origin that is not the default one, or was deleted since | meets rule 4 | the start check refuses it; a run registered before the change gets NO_MATCH until the default branch holds the content |
| Several commits match (commits that touch no identity file share one identity) | not applicable | the rule is existential; the order of section 3.5, step 5, names one deterministically, the run's own commit first when it exists |
| The run's tree was dirty | reasons at the start, stamp development | unchanged. A dirty run whose bytes happen to equal a later pushed commit stays development: the stamp decides, and the content check never registers a run after the fact |
| The certifying tree is dirty | certifies | NOT_HERE |
| An ignored, untracked file sits in an identity list at run time | meets rules 2 and 3 unless it was loaded | the widened rule 3 gives a reason at the start, so the run carries the stamp development; a record written before the change gets NO_MATCH with that path as the differing file |
| Shallow clone | not applicable | MATCH stands; a missing match is CANNOT_TELL |
| Partial clone without the needed blobs | not applicable | CANNOT_TELL for the commits that need the blob; the tool fetches nothing |
| No repository (an upload on the cluster), the ref missing, `origin/HEAD` unset | certify: NOT_HERE | CANNOT_TELL with the reason; certify stays NOT_HERE |
| The local remote refs are stale | rule 4 holds on the stale ref | the check answers for the ref as the repository holds it and prints the id of its head; the caller fetches first. Jobs do not fetch |
| The list rules changed between the run and the checker | not applicable | no effect when E is empty; otherwise CANNOT_TELL with the remedy of section 3.5. Never a wrong MATCH, since the checker's rules are used only when its harness list equals the record's |
| A long history | not applicable | lookups are at most commits plus survivors times recorded files on the passing path, and commits times recorded files on the failing path; a constant number of git processes; no cap on the commits read |
| A run.json without `code.files`, or an upload (commit null) | legacy or development kind | CANNOT_TELL; such a run is not of record under either rule |
| A copy scored again under its own scope (`rescore_under_verifier_scope.py` keeps the run's commit and lists, replaces the scoring list by the present tree's, and computes the identity again) | passes, and nothing checks the scoring files | the copy's own triples are checked, so one commit must hold the run's other identity lists together with the copy's scoring list. A rescoring runs in a clone whose harness, episode and agent files are the run's |
| Only the mode of a file changes | another commit id | MATCH: the digest covers the bytes |
| A symlink or a submodule under the roots, or a line-ending conversion on checkout | not applicable | the widened rule 3 guards the premise that checkout bytes equal blob bytes, at the start of a run and in the certifying tree |
| The same run checked from two trees with different list rules | not applicable | the same verdict, or CANNOT_TELL in one of them; never MATCH in one and NO_MATCH in the other |
| Two agents | the commit covers all | each run is checked on the lists of its own agent, so a rewrite inside the package of one agent leaves the runs of the others MATCH |

## 5. Change list by file

All under `CausalDiagnosis/experiments/run_verification` unless stated.

| File | Change |
| --- | --- |
| `replay_check/content_match.py`, new | `identity_record(meta)` (R with the self-check of section 3.4); `commits_holding(record, root, ref)` (section 3.5), one small function per step; it reads trees, the batch-check output and blobs itself through a constant number of `git cat-file` processes. It lies in the list analysis by the folder rule of `run_identity_file_lists.py`, a bound list, so the checker can change later without moving an identity |
| `run_ledger/code_identity.py` (harness) | `code_record()` adds `identity_lists`, `roots` and `left_out`; `tree_record_reasons()` asks rule 4 of the branch of record and adds the widened rule 3; one function for the branch of record (`origin/HEAD`, a reason when origin names none) |
| `replay_check/command_line.py` | the command `match RUN_FOLDER [--ref REF]`. `run_ledger record-check` of a tree and its output `RECORD <commit>`, which `functions.sh` reads, stay |
| `replay_check/certificate.py` | `certify()` applies the tree rules and the identity equality of section 3.2, the event text names the identity, and its code list gains `content_match.py`; `certified()` reads every `replay_*.json` of the folder that the ledger records, accepts one that meets every condition, requires `checked_identity` = `run_identity` = `code.identity`, and drops the conditions on commit ids and the sentence that rests on them. The name stays `replay_<digits of the commit it was written at>.json` and the format stays: no key changes meaning, and a certificate in a run folder is never renamed or rewritten, since the ledger hashes it |
| `replay_check/__init__.py`, `verify_results_folder.py` | the docstring and the help of `--certify`; `check_record()` and the option `--record` with its row and lines in VERIFY.md |
| `publish_check.py` | the record check gates a run folder of record |
| `invariant_digests.py`, `test_digests.py` of the datasets package (deleted whole), `CausalDiagnosis/cluster_jobs/1_checks/run_suite.sbatch` | the unused label of record, the golden tests and the option that runs them are deleted (section 3.8) |
| `CausalDiagnosis/experiments/episode_runners/run_episodes/start_check.py` | a comment; no logic change |
| `CausalDiagnosis/docs/experiments.md` | the identity that a run records is its record, and the commit names where it stood; rules 3 and 4; the new keys of run.json; at the start the commit pins the identity and bound lists, after the run the record check compares the identity lists by content; the rows of the test table |
| `CausalDiagnosis/cluster_jobs/README.md` | the rule; the command that runs the digest tests goes; one sentence: `replay_check match` names the commit to clone for a certificate. `clone_commit.sh` and `functions.sh` are unchanged |
| `CausalDiagnosis/results/INDEX.json` | written again, since the files above are in the list analysis, whose digests it pins |
| tests | section 7, and the changed expectations of section 2.2, which go into a patch of their own, each listed with the rule it follows. To check: the key lists of the tracking export test and the digest families that hash run.json |

Not changed: `pooling_rules.py`, `index_file.py`, `tables_from_runs`, `leaderboard.py`, `check_grid_complete.py`, `pending_grid_lines.py`, `rescore_under_verifier_scope.py`, the cluster scripts other than `run_suite.sbatch`.

Two sides, on purpose. The checker side (`content_match.py`, `certificate.py`, `command_line.py` of the replay check, `verify_results_folder.py`, `invariant_digests.py`) lies in the list analysis, which is bound: it moves no identity, only the analysis digests that `INDEX.json` pins. `publish_check.py` lies in the free list checks and moves neither. The record side is one harness file, `code_identity.py`, so the three keys and the two start-check repairs move every identity once. They land as two commits, checker first, so that the first commit holds the identity files of the head before it together with the new check, which section 3.7 needs for a run played on that head.

## 6. Done criteria

1. By content equals by id wherever the commit still exists: property test 1 over its seeds, with the seed list in the report.
2. No wrong MATCH: test 2 against the independent oracle; the planted wrong accept (the search without condition (b)) fails test 2.
3. The old and the new rule differ only in the approved classes of section 7.3: test 7, with every class observed at least once and no other difference.
4. A history rewrite that changes no identity file leaves a run certifiable, on the code that ships: in a scratch repository whose main holds the built tree as commit K, a scripted run is played at K. A rewrite of K (the message reworded, one free file edited) becomes the main of the scratch origin: `replay_check match` prints `CONTENT_MATCH` with the rewritten commit, certify in a clean clone of that commit exits 0, and `certified()` returns None. A second rewrite of K that also edits one episode file gives `CONTENT_NO_MATCH` with `DIFFERS` naming it, and certify NOT_HERE.
5. Three-valued verdicts: test 5; a shallow clone, a missing blob, no repository, a missing ref and changed list rules each give CANNOT_TELL with their reason, exit 3, and none gives MATCH.
6. Certificates in run folders are untouched: a certificate written before the change (a fixture kept as bytes) still passes the ledger check and `certified()` when its two identities agree; no file of a run folder is renamed.
7. The table tools stay free of git: a test imports `pooling_rules`, `index_file`, `tables_from_runs` and `leaderboard` in a fresh interpreter and finds neither `content_match` nor a git call among what they load; their tests are green unchanged.
8. Cost does not grow with a cap or a fitted limit: the number of git processes of one search is the same on a history of 20 and of 400 commits, and the lookups stay within the bound of section 4; seconds are reported, not asserted.
9. The two reversed behaviors are stated and tested, not silently re-expected: tests 3 and 4.
10. Every sentence of section 2.2 that states the old rule is rewritten, checked line by line; the doc tests and the public wording check are green.
11. Nothing else moves: the suites of `CausalDiagnosis/experiments/run_verification`, `CausalDiagnosis/experiments/episode_runners`, `CausalDiagnosis/evaluation/result_tables`, `CausalDiagnosis/cluster_jobs` and `CausalDiagnosis/experiments/table_definitions` are green, with the changed expectations listed one by one; the digest check names the families that moved, expected: those that hash run.json or the edited modules.

## 7. Tests

No property-testing library is in the lock, and `uv.lock` is itself a harness file, so a new dependency would move every identity. The property tests use `random.Random(seed)` and pytest parameters; a failing case prints its seed and its list of operations.

### 7.1 The generator

A small repository under `tmp_path` with files in every kind of place: two identity lists shared by all agents (harness, episode), scoring, the lists of two agents, a bound list (cluster), free lists (checks, documents, rendering), a left-out path (under `results/`), a path outside the roots, and an ignored path inside an identity folder. A seeded sequence of commits, each one operation: edit, add, delete or rename a file of a chosen kind, change a mode, revert an earlier commit (so that one content recurs under two ids), a merge. Then a seeded rewrite of a suffix of the history into a second ref: reword only; edit or delete a free file through a range; edit or delete an identity file through a range; add a file to an identity folder; squash two commits. Old and new commits share one object store.

### 7.2 Tests (`test_content_match.py`, new, in `CausalDiagnosis/experiments/run_verification/tests`)

1. Property, by content equals by id whenever the commit still exists: for every seed, every commit C reachable from the ref and every agent, with the record that `code_record()` gives on a clean checkout of C, by id passes, the search gives MATCH, and C is among the matches and named first. Also on the rewritten ref for every commit that the rewrite kept.
2. Property, no wrong MATCH and no wrong NO_MATCH: for every record and every commit of the ref, the search's answer equals an oracle that takes another path: the commit exported to a folder (`git archive`), then `tree_files()` and `identity_of()` on that folder, compared with `code.identity`. Red controls: one byte changed in an identity file of the matched commit turns MATCH into NO_MATCH naming that file; the same byte in a free file leaves MATCH; the search without condition (b) fails on the seeds that add an identity file.
3. Reversal one: a tree whose episode file differs from the run's record by a comment line: certify returns NOT_HERE and names the file, although the run names the tree's commit (today a certificate is expected). The same comment line in a rendering file certifies, and the certificate names that file under changed.
4. Reversal two: a clean clone certifies; the same clone with one modified identity file, and with one untracked file in an identity folder, returns NOT_HERE with the reason of the tree rules.
5. Three verdicts: a shallow clone (depth 1) of a history whose match lies below the cut gives CANNOT_TELL, and with the match at the tip MATCH. A repository with one needed blob removed from a copy of the object store gives CANNOT_TELL. No repository, a missing ref, an unset `origin/HEAD`: CANNOT_TELL, exit 3. A record whose triples do not hash to its identity: CANNOT_TELL.
6. The list rules of the checker: the same record and repository checked with the checker's harness list made to differ: every answer that was MATCH with an empty E stays MATCH, every answer that needed the rules becomes CANNOT_TELL and names the candidate, and none flips between MATCH and NO_MATCH. And the ground of the harness comparison: in a fresh interpreter every module that `tree_files()` and `lists_of()` load lies in harness, and so does the declaration file of every framework, which is read as text and so never shows among the loaded modules.
7. Differential, old rule against new rule (section 7.3).
8. Cost (criterion 8).
9. The start check: an ignored file planted in an identity folder of any declared agent gives a reason by name, and the same file in a bound folder gives none; a tree whose file differs from the blob of HEAD while `git status` is clean (a planted checkout filter) gives a reason. A commit on a side branch of origin alone gives a reason, on the default branch none. `code_record()` holds `identity_lists`, `roots` and `left_out`, and the triples of the named lists hash to `identity`.
10. `certified()`: accepts a certificate written at another commit than the run's when the identities agree; refuses one whose `checked_identity` differs although the commit ids agree; reads a certificate under its old name; its reasons for platform, episodes, listings, scores and store are unchanged.
11. `verify_results_folder --record`: a results folder whose runs match prints the row identical; a run with a changed identity file and a run with a candidate only are each named as a difference; without `--record` the report is byte for byte as before.

### 7.3 The differential test and its approved differences

The old rule is kept in the test as a reference of a few lines (the recorded commit is an ancestor of the ref; certify by id equality; certified by `checked_commit`), so the comparison does not depend on the removed code. For every pair of a run record and a repository state both verdicts are computed, and each difference must fall in one class below. A difference in no class fails the test, and on the generated histories every class must occur at least once, so the test cannot pass on nothing.

| Old | New | When |
| --- | --- | --- |
| fail (the id is gone) | MATCH | a rewrite changed no identity file of the run; the purpose of the change |
| NOT_HERE | certificate | certify on a clean clone of another commit that holds the identity content |
| pass | NO_MATCH | the commit exists, and the record holds an ignored file in an identity list; closed for new runs by the widened rule 3 |
| certificate | NOT_HERE | the certifying tree is dirty |
| certificate, certified | NOT_HERE, refused | the tree's identity files differ from the run's record while the ids agree |
| pass | NO_MATCH | the commit stands on a side branch of origin only |
| pass (nothing checked) | NO_MATCH | a copy scored again whose scoring list stands on no commit that also holds the run's other identity lists |
| fail | NO_MATCH | the id is gone and an identity file changed; the same verdict in other words, listed so that the report shows these rows too |

Inputs: the generated histories, and every folder below `results/` that holds a `ledger.json`, at any depth. The test prints how many it read and names every input of `INDEX.json` whose folder the tree does not hold, instead of passing silently on none. A maintainer can run the same comparison on a repository that holds an old and a rewritten history in one object store, with the expected class of each commit computed from the paths that differ between the two.

## 8. Order of the build

Checker side (analysis, no identity moves), one commit:

1. `content_match.py` with tests 1, 2, 5, 6 and 8 on generated histories, reading records with and without the three keys.
2. `certify` and `certified` with tests 3, 4 and 10, and the rewritten tests of `test_replay_check.py`; the fixture of an earlier certificate still verifies.
3. The command `match`, `verify_results_folder --record` and `publish_check`, with test 11; VERIFY.md without `--record` is unchanged byte for byte, and the identity of a scripted run equals the one before the commit.

Record side (harness), a second commit:

4. The three keys and the two start-check repairs, with test 9; the identity of a scripted run moves through `code_identity.py` alone.

Then:

5. The differential test 7, and criterion 4 end to end in its scratch repository.
6. Docs, `INDEX.json` written again, the deletion of section 3.8, and the suites of criterion 11.

## 9. Not included

- The selector `--commit` of the table tools, the commit strings in `INDEX.json` and in the page heads, and the folder names of the runs on the cluster: they read or show the recorded id and compare nothing against git. After a rewrite a page of record shows the id a run recorded, beside the group hash, which is the content.
