"""The record check by content (replay_check/content_match.py) on generated histories: a scratch repository whose files stand in
every kind of place of the list rules, a seeded sequence of commits (an edit, an addition, a deletion, a rename, a change of mode,
a revert to an earlier tree, a merge of a side branch) and a seeded rewrite of a suffix of it into a second ref in the same object
store (only the messages reworded, a free file or an identity file edited through a range, a file added to an identity folder, two
commits squashed). The record of a run at a commit is what code_record() gives on a clean checkout of it. The properties: by content
equals by id wherever the commit stands on the ref, and the search agrees, commit by commit, with an oracle that exports each
commit with git archive and hashes the export with tree_files() and identity_of(). A failing case names its seed. No property
testing library is in the lock, which is a harness file, so the seeds come from random.Random."""
import hashlib
import io
import itertools
import json
import os
import random
import shutil
import subprocess
import sys
import tarfile
import time
from pathlib import Path

import pytest

from CausalDiagnosis.experiments.run_verification import run_ledger as ledger
from CausalDiagnosis.experiments.run_verification.replay_check import command_line, content_match
from CausalDiagnosis.experiments.run_verification.run_identity_file_lists import CODE_ROOTS, LIST_ROLES, role_of
from CausalDiagnosis.utils.json_files import write_json
from CausalDiagnosis.experiments.run_verification.tests.test_replay_check import scripted  # noqa: F401  the scripted runs of the session

SEEDS = tuple(range(len(("reword", "free", "identity", "add_identity", "squash"))))  # one seed per rewrite
AGENTS = ("causal", "causal_next", "oracle")  # two agents with a list of their own, and one without
# a place of every kind under the real list rules, as a path pattern, with the lists that tree_files() puts its files in
PLACES = {
    "harness": ("CausalDiagnosis/experiments/episode_runners/run_episodes/gen_{}.py", ("harness",)),
    "episode": ("CausalDiagnosis/environment/gen_{}.py", ("episode",)),
    "scoring": ("src/evaluation/gen_{}.py", ("scoring",)),
    "causal": ("CausalDiagnosis/agents/Causal_Diagnosis_Agent/gen_{}.py", ("agent:causal",)),
    "causal_next": ("CausalDiagnosis/agents/Causal_Diagnosis_Agent_next/gen_{}.py", ("agent:causal_next",)),
    "cluster": ("CausalDiagnosis/cluster_jobs/gen_{}.sh", ("cluster",)),
    "checks": ("CausalDiagnosis/experiments/tests/test_gen_{}.py", ("checks",)),
    "documents": ("CausalDiagnosis/utils/gen_{}.md", ("documents",)),
    "rendering": ("CausalDiagnosis/episode_viewer/explorer/gen_{}.js", ("rendering",)),
    "results": ("CausalDiagnosis/results/gen_{}.csv", ()),  # under a root, left out by the rules
    "data": ("CausalDiagnosis/datasets/gen_set/data/gen_{}.csv", ()),  # inside an identity folder, skipped by an upload
    "outside": ("docs/gen_{}.txt", None),  # outside every root
}
IDENTITY = ("harness", "episode", "scoring", "causal", "causal_next")  # identity for at least one agent
FREE = ("checks", "documents", "rendering")
IGNORED = "CausalDiagnosis/environment/local_gen.py"  # inside an identity folder, ignored by the .gitignore of every history
REWRITES = ("reword", "free", "identity", "add_identity", "squash")
STAMP = 1700000000  # the committer time of the first generated commit


# ----- the generator -----
def git_env():
    """The environment of a git process of the tests: no setting of the machine, no repository named from outside."""
    env = {key: value for key, value in os.environ.items() if not key.startswith("GIT_")}
    return {**env, "GIT_CONFIG_GLOBAL": os.devnull, "GIT_CONFIG_NOSYSTEM": "1", "GIT_AUTHOR_NAME": "gen",
            "GIT_AUTHOR_EMAIL": "gen@example.org", "GIT_COMMITTER_NAME": "gen", "GIT_COMMITTER_EMAIL": "gen@example.org"}


def git(root, *args, data=None):
    return subprocess.run(["git", *args], cwd=root, env=git_env(), input=data, capture_output=True, check=True).stdout


def _text(rng):
    return "".join(f"line {rng.randrange(10**6)}\n" for _ in range(rng.randrange(1, 4)))


class Model:
    """The files of the next commit, {path: (mode, text)}, with the counter that names new files."""

    def __init__(self, rng):
        self.rng, self.count, self.files = rng, itertools.count(), {".gitignore": ("100644", "local_gen.py\n")}

    def add(self, kind):
        self.files[PLACES[kind][0].format(next(self.count))] = ("100644", _text(self.rng))

    def of_kind(self, kind):
        stem = PLACES[kind][0].split("{}")[0]
        return sorted(path for path in self.files if path.startswith(stem))

    def change(self, operation, kind):
        paths = self.of_kind(kind)
        if operation == "add" or not paths:
            return self.add(kind)
        path = self.rng.choice(paths)
        mode, text = self.files[path]
        if operation == "edit":
            self.files[path] = (mode, text + _text(self.rng))
        elif operation == "delete" and len(paths) > 1:
            del self.files[path]
        elif operation == "rename":
            self.files[PLACES[kind][0].format(next(self.count))] = self.files.pop(path)
        elif operation == "mode":
            self.files[path] = ("100755" if mode == "100644" else "100644", text)


def history(seed, length=10, rewrite=None):
    """The commits of a seeded history as fast-import specs: {"ref", "mark", "parents", "message", "files"}, the main line first,
    a side commit of each merge, and the rewritten suffix under refs/heads/rewritten with the operation of the rewrite."""
    rng = random.Random(seed)
    model = Model(rng)
    for kind in PLACES:
        model.add(kind)
        model.add(kind)
    marks = itertools.count(1)
    main, side, snapshots = [], [], []

    def commit(ref, parents, message, files):
        spec = {"ref": ref, "mark": next(marks), "parents": parents, "message": message, "files": dict(files)}
        (main if ref == "refs/heads/main" else side).append(spec)
        return spec

    commit("refs/heads/main", [], "base", model.files)
    snapshots.append(dict(model.files))
    for step in range(length - 1):
        operation = rng.choice(("edit", "edit", "add", "delete", "rename", "mode", "revert", "merge"))
        tip = main[-1]["mark"]
        if operation == "revert" and len(snapshots) > 1:
            model.files = dict(rng.choice(snapshots[:-1]))
            commit("refs/heads/main", [tip], f"{step} revert", model.files)
        elif operation == "merge":
            base = rng.choice(main)
            free = sorted(path for kind in FREE for path in base["files"] if path.startswith(PLACES[kind][0].split("{}")[0]))
            changed = {**base["files"], free[0]: ("100644", base["files"][free[0]][1] + "side\n")}
            other = commit("refs/heads/side", [base["mark"]], f"{step} side", changed)
            if free[0] in model.files:
                model.files[free[0]] = changed[free[0]]
            commit("refs/heads/main", [tip, other["mark"]], f"{step} merge", model.files)
        else:
            model.change(operation if operation != "revert" else "edit", rng.choice(tuple(PLACES)))
            commit("refs/heads/main", [tip], f"{step} {operation}", model.files)
        snapshots.append(dict(model.files))
    tip = main[-1]
    harness = sorted(path for path in tip["files"] if path.startswith(PLACES["harness"][0].split("{}")[0]))[0]
    commit("refs/heads/only_side", [tip["mark"]], "a branch that main never takes", {**tip["files"], harness: ("100644", "harness of a side branch\n")})
    rewrite = rewrite or REWRITES[seed % len(REWRITES)]
    return main, side, _rewritten(rng, main, marks, rewrite), rewrite


def _rewritten(rng, main, marks, rewrite):
    """The suffix of the main line from a seeded fork point, rewritten under refs/heads/rewritten as one line."""
    fork = rng.randrange(1, len(main) - 1)
    start, end = fork, rng.randrange(fork, len(main))
    kind = rng.choice(FREE if rewrite == "free" else IDENTITY)
    out, parent, added = [], main[fork - 1]["mark"], f"{PLACES[kind][0].format('added')}"
    deleting = rng.random() < 0.5
    for place in range(fork, len(main)):
        if rewrite == "squash" and place == fork and place + 1 < len(main):
            continue  # the first commit of the suffix is squashed into the next
        files = dict(main[place]["files"])
        if start <= place <= end and rewrite in ("free", "identity"):
            paths = sorted(path for path in files if path.startswith(PLACES[kind][0].split("{}")[0]))
            if paths and deleting and len(paths) > 1:
                del files[paths[0]]
            elif paths:
                files[paths[0]] = (files[paths[0]][0], files[paths[0]][1] + "rewritten\n")
        if start <= place <= end and rewrite == "add_identity":
            files[added] = ("100644", "added by the rewrite\n")
        spec = {"ref": "refs/heads/rewritten", "mark": next(marks), "parents": [parent], "message": f"{main[place]['message']} reworded",
                "files": files}
        out.append(spec)
        parent = spec["mark"]
    return out


def fast_import(repo, commits):
    """The commits written into the repository by one git fast-import process; {mark: commit id}."""
    chunks = []
    for c in sorted(commits, key=lambda c: c["mark"]):  # a mark is declared before a later commit names it
        message = c["message"].encode()
        chunks.append(f"commit {c['ref']}\nmark :{c['mark']}\ncommitter gen <gen@example.org> {STAMP + c['mark']} +0000\n"
                      f"data {len(message)}\n".encode() + message + b"\n")
        chunks += [f"{'from' if n == 0 else 'merge'} :{parent}\n".encode() for n, parent in enumerate(c["parents"])]
        chunks.append(b"deleteall\n")
        for path, (mode, text) in sorted(c["files"].items()):
            data = text.encode()
            chunks.append(f"M {mode} inline {path}\ndata {len(data)}\n".encode() + data + b"\n")
        chunks.append(b"\n")
    marks = Path(repo) / ".git" / "gen_marks"
    git(repo, "fast-import", "--quiet", f"--export-marks={marks}", data=b"".join(chunks))
    return {int(mark[1:]): commit for mark, commit in (line.split() for line in marks.read_text().splitlines())}


class Repository:
    """A generated history in a scratch repository with a worktree for the checkouts of its commits."""

    def __init__(self, folder, seed, length=10, rewrite=None):
        self.root, self.seed = Path(folder) / "repository", seed
        self.root.mkdir(parents=True)
        git(self.root, "init", "-q", "-b", "main")
        self.main, self.side, self.rewritten, self.rewrite = history(seed, length, rewrite)
        self.ids = fast_import(self.root, self.main + self.side + self.rewritten)
        # the refs of an origin whose default branch is main, as a clone holds them, for the tree rules of a checkout
        for branch in ("main", "only_side"):
            git(self.root, "update-ref", f"refs/remotes/origin/{branch}", f"refs/heads/{branch}")
        git(self.root, "symbolic-ref", "refs/remotes/origin/HEAD", "refs/remotes/origin/main")
        self.worktree = Path(folder) / "checkout"
        git(self.root, "worktree", "add", "-q", "--detach", str(self.worktree), self.ids[self.main[0]["mark"]])
        self._records, self._exports = {}, {}

    def commits(self, ref):
        return git(self.root, "rev-list", ref).decode().split()

    def record(self, commit, agent, plant=None):
        """run.json of a run of agent played on a clean checkout of commit (with the file plant written into it first)."""
        key = (commit, agent, plant)
        if key not in self._records:
            git(self.worktree, "checkout", "-q", "--detach", commit)
            if plant:
                (self.worktree / plant).write_text("an ignored file\n", encoding="utf-8")
            try:
                self._records[key] = {"agent": agent, "code": ledger.code_record(agent, self.worktree)}
            finally:
                if plant:
                    (self.worktree / plant).unlink()
        return self._records[key]

    def oracle_identity(self, commit, agent):
        """identity_of() over tree_files() of the commit exported with git archive, a path that does not read the search."""
        if commit not in self._exports:
            folder = self.root.parent / "exports" / commit
            folder.mkdir(parents=True)
            with tarfile.open(fileobj=io.BytesIO(git(self.root, "archive", "--format=tar", commit))) as archive:
                archive.extractall(folder, filter="data")
            self._exports[commit] = ledger.code_identity.tree_files(folder)
        return ledger.identity_of(self._exports[commit], agent)


def with_keys(meta, root):
    """run.json with the three keys of code that the record check reads, computed here from the run's commit in the repository at
    root: the lists of role identity, the roots and the tracked paths under the roots that no list of code.files names."""
    code = meta["code"]
    tracked = git(root, "ls-tree", "-r", "-z", "--name-only", code["commit"]).decode().split("\0")
    named = {path for listed in code["files"].values() for path in listed}
    under = [path for path in tracked if any(path.startswith(top) if top.endswith("/") else path == top for top in CODE_ROOTS)]
    return {**meta, "code": {**code, "identity_lists": ledger.identity_lists(meta["agent"]), "roots": list(CODE_ROOTS),
                             "left_out": sorted(path for path in under if path not in named)}}


def without_keys(meta):
    return {**meta, "code": {key: value for key, value in meta["code"].items() if key not in ("identity_lists", "roots", "left_out")}}


_MADE = {}


@pytest.fixture
def repository(tmp_path_factory):
    """repository(seed, length, rewrite): the generated history of the seed, made once per session and only read afterward."""
    def made(seed, length=10, rewrite=None):
        key = (seed, length, rewrite)
        if key not in _MADE:
            _MADE[key] = Repository(tmp_path_factory.mktemp(f"history_{seed}_{length}_{rewrite}"), seed, length, rewrite)
        return _MADE[key]
    return made


def by_id(repo, meta, ref):
    """The rule by commit id that the start check and the certificate enforce: the run's commit stands on the ref and its
    tree did not differ from it."""
    commit = meta["code"]["commit"]
    on_ref = subprocess.run(["git", "merge-base", "--is-ancestor", commit, ref], cwd=repo.root, env=git_env()).returncode == 0
    return on_ref and meta["code"]["dirty"] == []


# ----- the generator itself -----
def test_the_generator_places_every_kind_in_its_list_and_role(repository):
    """Every place of the generator lies in the list its name gives under the list rules of this tree, an identity kind is
    identity for an agent and the free kinds for none, and every rewrite and every operation occurs over the seeds."""
    for kind, (pattern, lists) in PLACES.items():
        path = pattern.format(0)
        inside = any(path.startswith(top) if top.endswith("/") else path == top for top in CODE_ROOTS)
        assert (ledger.code_identity.file_lists(path) if inside else None) == lists, kind
    assert all(any(role_of(PLACES[kind][1][0], agent) == "identity" for agent in AGENTS) for kind in IDENTITY)
    assert all(role_of(PLACES[kind][1][0], agent) == LIST_ROLES[PLACES[kind][1][0]] == "free" for kind in FREE for agent in AGENTS)
    assert ledger.code_identity.file_lists(IGNORED) == ("episode",)
    assert {repository(seed).rewrite for seed in SEEDS} == set(REWRITES)
    messages = " ".join(c["message"] for seed in SEEDS for c in repository(seed).main)
    assert all(word in messages for word in ("edit", "add", "delete", "rename", "mode", "revert", "merge"))


# ----- T1: by content equals by id wherever the commit stands on the ref -----
@pytest.mark.parametrize("seed", SEEDS)
def test_by_content_equals_by_id_wherever_the_commit_stands_on_the_ref(repository, seed):
    """For every commit that a ref reaches and every agent, the run of a clean checkout passes by id, and the search finds its
    content with the commit itself named first, on the main line and on the rewritten line for the commits that the rewrite kept;
    a record with the three keys needs no list rule, one without them needs the rules of the run."""
    repo = repository(seed)
    for ref in ("refs/heads/main", "refs/heads/rewritten"):
        for commit in repo.commits(ref):
            for agent in AGENTS:
                meta = repo.record(commit, agent)
                assert by_id(repo, meta, ref), (seed, ref, commit, agent)
                keyed = content_match.commits_holding(with_keys(meta, repo.root), repo.root, ref)
                bare = content_match.commits_holding(without_keys(meta), repo.root, ref, checker_files=meta["code"]["files"])
                for result in (keyed, bare):
                    assert result["verdict"] == content_match.MATCH and result["matches"][0] == commit, (seed, ref, commit, agent, result)


# ----- T2: the search against the oracle -----
def disagreements(repo, rules_equal=True):
    """Every (record, ref, commit) at which the search and the oracle differ: with the run's list rules the matches must equal the
    commits whose export has the run's identity; with other rules a match must be one, every one must be a match or a candidate,
    and NO_MATCH must leave none."""
    wrong = []
    records = [(commit, agent) for ref in ("refs/heads/main", "refs/heads/rewritten") for commit in repo.commits(ref) for agent in AGENTS]
    for commit, agent in sorted(set(records)):
        meta = without_keys(repo.record(commit, agent))
        for ref in ("refs/heads/main", "refs/heads/rewritten"):
            truth = {c for c in repo.commits(ref) if repo.oracle_identity(c, agent) == meta["code"]["identity"]}
            result = content_match.commits_holding(meta, repo.root, ref, checker_files=meta["code"]["files"] if rules_equal else {})
            found, candidates = set(result["matches"]), set(result["candidates"])
            if rules_equal and (found != truth or (result["verdict"] == content_match.NO_MATCH) != (not truth)):
                wrong.append((commit, agent, ref, sorted(found ^ truth)))
            if not rules_equal and (not found <= truth or not truth <= found | candidates
                                    or (result["verdict"] == content_match.NO_MATCH and truth)):
                wrong.append((commit, agent, ref, sorted(found - truth), sorted(truth - found - candidates)))
    return wrong


@pytest.mark.parametrize("seed", SEEDS)
def test_the_search_agrees_with_the_oracle_on_every_commit(repository, seed):
    """No wrong MATCH and no wrong NO_MATCH: commit by commit the search agrees with the export of the commit, with the run's list
    rules exactly, and with other rules wherever it decides."""
    repo = repository(seed)
    assert disagreements(repo, rules_equal=True) == [], seed
    assert disagreements(repo, rules_equal=False) == [], seed


def test_the_search_without_condition_b_fails_the_oracle_on_the_seeds_that_add_an_identity_file(repository, monkeypatch):
    """The red control of the oracle: the search with condition (b) taken out, which reads every commit that holds the recorded
    identity files as a match, disagrees with the oracle on a history whose rewrite adds a file to an identity folder."""
    repo = repository(2, rewrite="add_identity")
    assert disagreements(repo) == []
    monkeypatch.setattr(content_match, "unnamed_paths", lambda paths, record: [])
    assert disagreements(repo) != []


def _single_commit(folder, files):
    """A repository with one commit of files {path: text}; its id."""
    folder.mkdir(parents=True)
    git(folder, "init", "-q", "-b", "main")
    for path, text in files.items():
        (folder / path).parent.mkdir(parents=True, exist_ok=True)
        (folder / path).write_text(text, encoding="utf-8")
    git(folder, "add", "-A")
    git(folder, "commit", "-q", "-m", "one")
    return git(folder, "rev-parse", "HEAD").decode().strip()


def test_one_changed_byte_in_an_identity_file_turns_a_match_into_no_match_and_in_a_free_file_leaves_it(tmp_path):
    """The red control of one commit: the run of a commit matches it; a commit whose identity file differs in one byte is no
    match and is named nearest with that file alone, while a commit whose free file differs in one byte still matches."""
    files = {PLACES[kind][0].format(0): f"{kind} text\n" for kind in (*IDENTITY, *FREE)}
    commit = _single_commit(tmp_path / "run", files)
    meta = {"agent": "causal", "code": ledger.code_record("causal", tmp_path / "run")}
    assert content_match.commits_holding(meta, tmp_path / "run", "HEAD")["matches"] == [commit]
    for kind, verdict in (("episode", content_match.NO_MATCH), ("documents", content_match.MATCH)):
        path = PLACES[kind][0].format(0)
        other = _single_commit(tmp_path / kind, {**files, path: files[path].replace("text", "texT")})
        result = content_match.commits_holding(meta, tmp_path / kind, "HEAD")
        assert result["verdict"] == verdict, (kind, result)
        assert (result["nearest"], result["differs"]) == ((other, [path]) if verdict == content_match.NO_MATCH else (None, []))


# ----- T5: three verdicts -----
def test_a_repository_that_cannot_answer_gives_cannot_tell_and_never_match(tmp_path, monkeypatch, capsys):
    """A shallow clone whose cut lies above the match, a repository without a blob that a commit needs, a folder with no
    repository, a ref that names no commit, an origin without a default branch and a record that does not hash to its identity
    each give CANNOT_TELL with its reason; a shallow clone still matches at its tip. The command exits 3 and names the reasons."""
    files = {PLACES[kind][0].format(0): f"{kind} text\n" for kind in (*IDENTITY, *FREE)}
    full = tmp_path / "full"
    first = _single_commit(full, files)
    meta = {"agent": "causal", "code": ledger.code_record("causal", full)}
    (full / PLACES["episode"][0].format(0)).write_text("episode text changed\n", encoding="utf-8")
    git(full, "commit", "-qam", "two")  # the identity files of the first commit stand on it alone
    tip = {"agent": "causal", "code": ledger.code_record("causal", full)}
    shallow = tmp_path / "shallow"
    git(tmp_path, "clone", "-q", "--depth", "1", f"file://{full}", str(shallow))
    cases = {"shallow": content_match.commits_holding(meta, shallow, "HEAD")}
    assert content_match.commits_holding(tip, shallow, "HEAD")["verdict"] == content_match.MATCH
    assert content_match.commits_holding(meta, full, "HEAD")["matches"] == [first]
    lacking = Path(shutil.copytree(full, tmp_path / "lacking"))
    blob = git(lacking, "rev-parse", f"{first}:{PLACES['episode'][0].format(0)}").decode().strip()
    (lacking / ".git" / "objects" / blob[:2] / blob[2:]).unlink()
    cases["lacking"] = content_match.commits_holding(meta, lacking, "HEAD")
    (tmp_path / "plain").mkdir()
    cases["plain"] = content_match.commits_holding(meta, tmp_path / "plain", "HEAD")
    cases["ref"] = content_match.commits_holding(meta, full, "refs/heads/no_such_branch")
    cases["origin"] = content_match.commits_holding(meta, full)
    cases["identity"] = content_match.commits_holding({**meta, "code": {**meta["code"], "identity": "0" * 64}}, full, "HEAD")
    reasons = {"shallow": "the repository is shallow", "lacking": "the repository lacks 1 objects",
               "plain": "no git repository at its own root", "ref": "the ref refs/heads/no_such_branch names no commit",
               "origin": f"the ref {content_match.BRANCH_OF_RECORD} names no commit",
               "identity": "do not hash to its code.identity"}
    for name, result in cases.items():
        assert result["verdict"] == content_match.CANNOT_TELL and not result["matches"], (name, result)
        assert any(reasons[name] in reason for reason in result["reasons"]), (name, result["reasons"])
    run = tmp_path / "run_folder"
    run.mkdir()
    write_json(run / "run.json", meta)
    monkeypatch.setattr(ledger.run_data, "ROOT", tmp_path / "plain")
    assert command_line.main(["match", str(run), "--ref", "HEAD"]) == 3
    assert capsys.readouterr().out.splitlines() == ["REF HEAD none", "CONTENT_UNKNOWN", "REASON the folder is no git repository at its own root"]
    monkeypatch.setattr(ledger.run_data, "ROOT", full)
    assert command_line.main(["match", str(run), "--ref", "HEAD"]) == 0
    assert capsys.readouterr().out.splitlines()[1:] == [f"CONTENT_MATCH {first}"]


def test_a_record_of_a_tree_without_code_matches_the_commits_that_hold_none_and_a_record_without_code_files_cannot_tell(tmp_path):
    """A tree with no file under the code roots records code.files as {}, an identity content that holds no file, so a commit
    that holds no file under the roots matches it and a commit with an identity file does not; a run.json without code.files, or
    with null there as a ledger written after the run holds, names no identity content and gives CANNOT_TELL."""
    repo = tmp_path / "repo"
    first = _single_commit(repo, {PLACES["outside"][0].format(0): "outside text\n"})
    meta = {"agent": "causal", "code": ledger.code_record("causal", repo)}
    assert meta["code"]["files"] == {}
    path = repo / PLACES["episode"][0].format(0)
    path.parent.mkdir(parents=True)
    path.write_text("episode text\n", encoding="utf-8")
    git(repo, "add", "-A")
    git(repo, "commit", "-q", "-m", "two")
    result = content_match.commits_holding(meta, repo, "HEAD")
    assert (result["verdict"], result["matches"]) == (content_match.MATCH, [first]), result
    for code in ({key: value for key, value in meta["code"].items() if key != "files"}, {**meta["code"], "files": None}):
        result = content_match.commits_holding({**meta, "code": code}, repo, "HEAD")
        assert result["verdict"] == content_match.CANNOT_TELL and not result["matches"], result
        assert result["reasons"] == ["its run.json records no code.files, so it names no identity content"], result


# ----- T6: the list rules of the checker -----
@pytest.mark.parametrize("seed", SEEDS)
def test_other_list_rules_turn_answers_that_need_them_into_candidates_and_flip_none(repository, seed):
    """The same record and repository checked with a harness list of this tree that differs from the run's: an answer that
    needed no list rule stays, one that needed the rules becomes CANNOT_TELL and names its candidates, and none flips between
    MATCH and NO_MATCH."""
    repo = repository(seed)
    for commit in repo.commits("refs/heads/rewritten"):
        for agent in AGENTS:
            meta = without_keys(repo.record(commit, agent))
            for ref in ("refs/heads/main", "refs/heads/rewritten"):
                same = content_match.commits_holding(meta, repo.root, ref, checker_files=meta["code"]["files"])
                other = content_match.commits_holding(meta, repo.root, ref, checker_files={"harness": {"made/up.py": "0" * 64}})
                assert {same["verdict"], other["verdict"]} != {content_match.MATCH, content_match.NO_MATCH}, (seed, commit, agent, ref)
                assert set(other["matches"]) <= set(same["matches"]) <= set(other["matches"]) | set(other["candidates"])
                if other["verdict"] == content_match.CANNOT_TELL:
                    assert other["candidates"] and all(c[:12] in " ".join(other["reasons"]) for c in other["candidates"])


def framework_declarations():
    """{path: [loads, lists]} of the declaration file of every framework: loads tells whether a run of the episode driver may load
    the declaration, read from what it declares and never from the name of its folder (it assigns a field of utils/frameworks.py
    other than COMMANDS, which the command line alone reads, and LISTS, or its LISTS name a list whose files enter the identity of
    a run, code_identity.compared_lists), and lists are the lists in which tree_files() puts the file."""
    from CausalDiagnosis.experiments.run_verification.run_identity_file_lists import FRAMEWORK_ROOT
    from CausalDiagnosis.utils import frameworks

    run_fields = [field for field in frameworks.KNOWN_FIELDS if field not in (frameworks.COMMAND_FIELD, frameworks.LIST_FIELD)]
    identity = set(ledger.code_identity.compared_lists())
    places = {}
    for name in frameworks.frameworks():
        loads = any(frameworks.declaration(name).get(field) for field in run_fields) or bool(identity & set(frameworks.lists(name)))
        path = f"{FRAMEWORK_ROOT}{name}/{frameworks.DECLARATION}"
        places[path] = [loads, list(ledger.code_identity.file_lists(path))]
    return places


def misplaced(declarations):
    """The declarations of framework_declarations() whose place disagrees with whether a run may load them: one that a run may load
    and that lies outside the harness list, and one that no run loads and that lies in it."""
    return {path: place for path, place in declarations.items() if place[0] != (place[1] == ["harness"])}


def test_the_code_that_decides_a_list_lies_in_the_harness_list():
    """The ground of the comparison of harness lists: the functions that put a path in a list (tree_files, lists_of, excluded,
    skipped, role_of, identity_lists) and every function, class and constant they reach are defined in modules of the harness list,
    and so is the declaration file of every framework that a run may load (framework_declarations), which utils/frameworks.py
    reads as text and never imports, while a declaration that no run loads lies outside it, so that an edit of a file that no run
    loads moves no run identity. Other modules that the import of the ledger loads, such as those of the list episode, decide no
    list."""
    import ast
    import inspect
    import types

    from CausalDiagnosis.experiments.run_verification import run_identity_file_lists, upload_manifest

    root = ledger.run_data.ROOT.resolve()

    def in_tree(module):
        return module is not None and Path(getattr(module, "__file__", None) or "/").resolve().is_relative_to(root)

    seen, modules, used = set(), set(), set()
    todo = [ledger.code_identity.tree_files, run_identity_file_lists.lists_of, run_identity_file_lists.excluded, upload_manifest.skipped,
            run_identity_file_lists.role_of, ledger.code_identity.identity_lists, run_identity_file_lists._declared_lists]
    while todo:  # every function of the tree that one of them names, and the modules that define them
        function = todo.pop()
        if function in seen:
            continue
        seen.add(function)
        modules.add(sys.modules[function.__module__])
        codes = [function.__code__, *(const for const in function.__code__.co_consts if isinstance(const, types.CodeType))]
        names = {name for code in codes for name in code.co_names}
        used |= names
        for name in names:
            value = function.__globals__.get(name)
            module = value if isinstance(value, types.ModuleType) else sys.modules.get(getattr(value, "__module__", None) or "")
            if in_tree(module):
                modules.add(module)
                if inspect.isfunction(value):
                    todo.append(value)
                elif value is module:  # module.name: the functions of the module that the code names
                    todo += [obj for obj in (getattr(module, other, None) for other in names) if inspect.isfunction(obj) and obj.__module__ == module.__name__]
    for module in list(modules):  # and the modules of the tree from which they import a name that they read, a constant among them
        for node in ast.parse(Path(module.__file__).read_text(encoding="utf-8")).body:
            if (isinstance(node, ast.ImportFrom) and node.module and in_tree(sys.modules.get(node.module))
                    and any((alias.asname or alias.name) in used for alias in node.names)):
                modules.add(sys.modules[node.module])
    paths = sorted(Path(m.__file__).resolve().relative_to(root).as_posix() for m in modules if in_tree(m))
    declarations = framework_declarations()
    assert any(loads for loads, _ in declarations.values()) and "CausalDiagnosis/experiments/table_definitions/experiment_tables.py" in paths, paths
    file_lists = ledger.code_identity.file_lists
    assert {path: file_lists(path) for path in paths if file_lists(path) != ("harness",)} == {}
    assert misplaced(declarations) == {}


def test_a_run_loads_a_declaration_by_what_it_declares_and_never_by_the_name_of_its_folder(tmp_path):
    """Planted declarations, read in a fresh interpreter whose registry reads a folder of them, since the lists of the declarations
    are read when their module is imported: under the folder name of each framework of the tree, a judge and a list of role bound,
    which a run may load and which lies outside the harness list; the declaration of each framework of the tree under another
    folder name, with the verdict and the lists it has under its own; a judge that lists its declaration in the harness list;
    commands with an episode list, which a run may load; commands with a list of role bound, which no run loads. A second read
    plants a core rule that puts every declaration in the harness list, which misplaces exactly those that no run loads. A rule
    that reads the folder name, the fields alone or the lists alone, or a check of one direction alone, fails here."""
    from CausalDiagnosis.experiments.run_verification.run_identity_file_lists import FRAMEWORK_ROOT
    from CausalDiagnosis.utils import frameworks
    from CausalDiagnosis.utils.paths import ROOT

    probe = ("import json, sys\n"
             "from pathlib import Path\n"
             "from CausalDiagnosis.utils import frameworks\n"
             "frameworks.FRAMEWORKS = Path(sys.argv[1])\n"
             "from CausalDiagnosis.experiments.run_verification import run_identity_file_lists\n"
             "run_identity_file_lists.CODE_LISTS['harness'] += tuple(sys.argv[2:])\n"
             "from CausalDiagnosis.experiments.run_verification.tests.test_content_match import framework_declarations\n"
             "print(json.dumps(framework_declarations()))\n")
    names = frameworks.frameworks()
    planted = {"PlantedHarness": 'JUDGES = {"planted_harness": {"protocols": ("single",)}}\nLISTS = {"harness": ("__init__.py",)}\n',
               "PlantedEpisode": 'COMMANDS = {"ask": "planted.ask"}\nLISTS = {"episode": ("questions/",)}\n',
               "PlantedCommands": 'COMMANDS = {"ask": "planted.ask"}\nLISTS = {"cluster": ("cluster/",)}\n',
               **{name: f'JUDGES = {{"planted_{name.lower()}": {{"protocols": ("single",)}}}}\nLISTS = {{"cluster": ("cluster/",)}}\n'
                  for name in names}}
    folder = tmp_path / "frameworks"
    for name, text in planted.items():
        (folder / name).mkdir(parents=True)
        (folder / name / frameworks.DECLARATION).write_text(text, encoding="utf-8")
    for name in names:
        (folder / f"Planted{name}").symlink_to(frameworks.framework_dir(name), target_is_directory=True)

    def read(*harness_rules):
        run = subprocess.run([sys.executable, "-B", "-c", probe, str(folder), *harness_rules], cwd=ROOT, capture_output=True, text=True,
                             check=False, env={**os.environ, "PYTHONPATH": f"{ROOT}:{ROOT / 'src'}"})
        assert run.returncode == 0, run.stderr[-2000:]
        return json.loads(run.stdout.strip().splitlines()[-1])

    def path(name):
        return f"{FRAMEWORK_ROOT}{name}/{frameworks.DECLARATION}"

    own = framework_declarations()
    expected = {path("PlantedHarness"): [True, ["harness"]], path("PlantedEpisode"): [True, ["framework"]],
                path("PlantedCommands"): [False, ["framework"]], **{path(name): [True, ["framework"]] for name in names},
                **{path(f"Planted{name}"): own[path(name)] for name in names}}
    got = read()
    assert got == expected
    assert misplaced(got) == {**{path(name): [True, ["framework"]] for name in ("PlantedEpisode", *names)},
                              **{path(f"Planted{name}"): own[path(name)] for name in names if path(name) in misplaced(own)}}
    everywhere = read(f"{FRAMEWORK_ROOT}*/{frameworks.DECLARATION}")
    assert misplaced(everywhere) == {path: [False, ["harness"]] for path, (loads, _) in expected.items() if not loads}


# ----- T8: cost -----
def test_the_number_of_git_processes_does_not_grow_with_the_history_and_the_lookups_stay_in_their_bound(repository, monkeypatch):
    """One search on a history of 20 commits and one on 400 start the same number of git processes; the files looked up for
    condition (a) stay within commits plus survivors times recorded files on a passing search and commits times recorded files on
    a failing one. The seconds are reported, never asserted."""
    counts, lookups, inside = {}, {"n": 0}, {"a": False}
    real_run, real_popen, real_same, real_holds = subprocess.run, subprocess.Popen, content_match.same_file, content_match.holds_identity

    def counted(function):
        def call(*args, **kwargs):
            counts["n"] += 1
            return function(*args, **kwargs)
        return call

    def same(*args):
        lookups["n"] += inside["a"]
        return real_same(*args)

    def holds(*args):
        inside["a"] = True
        try:
            return real_holds(*args)
        finally:
            inside["a"] = False

    measured = {}
    for length in (20, 400):
        repo = repository(100, length, "identity")
        main = repo.commits("refs/heads/main")
        rewritten = repo.commits("refs/heads/rewritten")
        newest = without_keys(repo.record(main[0], "causal"))
        recorded = len(content_match.identity_record(newest)[0]["identity"])
        first = next(iter(content_match.identity_record(newest)[0]["identity"]))
        for ref, commits in (("refs/heads/main", main), ("refs/heads/rewritten", rewritten)):
            counts["n"] = lookups["n"] = 0
            with monkeypatch.context() as patched:
                patched.setattr(content_match.subprocess, "run", counted(real_run))
                patched.setattr(content_match.subprocess, "Popen", counted(real_popen))
                patched.setattr(content_match, "same_file", same)
                patched.setattr(content_match, "holds_identity", holds)
                began = time.perf_counter()
                result = content_match.commits_holding(newest, repo.root, ref, checker_files=newest["code"]["files"])
                seconds = time.perf_counter() - began
            survivors = sum(1 for c in commits if _holds_file(repo, c, first, newest))
            bound = len(commits) + survivors * recorded if result["verdict"] == content_match.MATCH else len(commits) * recorded
            assert lookups["n"] <= bound, (length, ref, lookups["n"], bound)
            measured[(length, ref)] = (counts["n"], result["verdict"], round(seconds, 3))
    print("git processes, verdict and seconds per history and ref:", measured)
    assert measured[(20, "refs/heads/main")][0] == measured[(400, "refs/heads/main")][0]
    assert measured[(20, "refs/heads/rewritten")][0] == measured[(400, "refs/heads/rewritten")][0]


def _holds_file(repo, commit, path, meta):
    """Whether a commit holds the recorded file at path with its digest, read with git show."""
    shown = subprocess.run(["git", "show", f"{commit}:{path}"], cwd=repo.root, env=git_env(), capture_output=True)
    return shown.returncode == 0 and hashlib.sha256(shown.stdout).hexdigest() == content_match.identity_record(meta)[0]["identity"][path]


# ----- the certificate: the gate of a tree (T4) -----
def clone_of(repo_root, folder):
    """A clone of a generated repository, as a job makes one: origin names the repository and its default branch."""
    git(folder.parent, "clone", "-q", f"file://{repo_root}", str(folder))
    return folder


def test_a_clean_clone_may_certify_and_a_changed_identity_file_or_an_untracked_file_in_an_identity_folder_may_not(tmp_path):
    """certify_reasons: a clean clone whose identity equals the run's passes; the same clone with one identity file changed,
    and with one untracked file in an identity folder, each give the reason of the tree rules and the identity files that differ;
    a clean clone of another commit whose identity files are the run's passes, while the commit ids differ."""
    from CausalDiagnosis.experiments.run_verification.replay_check import certificate

    files = {PLACES[kind][0].format(0): f"{kind} text\n" for kind in (*IDENTITY, *FREE)}
    first = _single_commit(tmp_path / "origin", files)
    clone = clone_of(tmp_path / "origin", tmp_path / "clone")
    meta = {"agent": "causal", "code": ledger.code_record("causal", clone)}
    assert meta["code"]["commit"] == first and certificate.certify_reasons(meta, clone) == []
    path = PLACES["episode"][0].format(0)
    (clone / path).write_text("episode text changed\n", encoding="utf-8")
    reasons = certificate.certify_reasons(meta, clone)
    assert reasons[0].startswith("1 paths differ from the commit") and reasons[-1].endswith(f"differs from the run's in 1 files: {path}"), reasons
    git(clone, "checkout", "-q", "--", path)
    stray = PLACES["episode"][0].format("stray")
    (clone / stray).write_text("stray\n", encoding="utf-8")
    reasons = certificate.certify_reasons(meta, clone)
    assert reasons[0].startswith("1 paths differ from the commit") and reasons[-1].endswith(f"differs from the run's in 1 files: {stray}"), reasons
    (clone / stray).unlink()
    (tmp_path / "origin" / PLACES["documents"][0].format(0)).write_text("documents text changed\n", encoding="utf-8")
    git(tmp_path / "origin", "commit", "-qam", "a free file changes")
    later = clone_of(tmp_path / "origin", tmp_path / "later")
    assert ledger.code_identity.git_state([], later)[0] != first and certificate.certify_reasons(meta, later) == []


# ----- certified (T10, C6) -----
# a certificate as the certificate format 1 holds it, written for a run of two episodes; its keys keep their meaning
FORMAT_1 = ('{"format": 1, "run": "static_scripted_20261103-120000", "run_identity": "IDENTITY", "run_commit": "RUN_COMMIT", '
            '"checked_identity": "IDENTITY", "checked_commit": "CHECKED_COMMIT", "agent": "causal", "agent_files_equal": true, '
            '"changed": {}, "loaded_changed": {}, "store": {"run": null, "replay": null}, "platform": {"python": "3.12.0"}, '
            '"data_equal": true, "data_differences": [], "listings_equal": true, "scores_equal": true, "scoring_problems": [], '
            '"table_problems": [], "lines": 4, "serving_card": {"agent": null, "judge": null}, '
            '"episodes": ["seed000000", "seed000001"], "transcripts": {}, "date": "2026-11-20"}')


def certified_run(tmp_path, certificates):
    """A finished synthetic run of two episodes whose run.json names an identity, a commit and a platform, with the certificates
    {commit at which it was written: text} written after it and recorded by its ledger; (run folder, run.json)."""
    from CausalDiagnosis.experiments.run_verification.replay_check import certificate
    from CausalDiagnosis.experiments.run_verification.tests.test_run_ledger import _synthetic_run

    tmp_path.mkdir(parents=True, exist_ok=True)
    run_dir, _facts = _synthetic_run(tmp_path)
    meta = {"agent": "causal", "code": {"commit": "c" * 40, "identity": "a" * 64}, "platform": {"python": "3.12.0"}}
    write_json(run_dir / "run.json", meta)
    ledger.finish(run_dir)
    before = ledger.snapshot(run_dir)
    for commit, text in certificates.items():
        (run_dir / certificate.certificate_name(commit)).write_text(text, encoding="utf-8")
    ledger.record_changes(run_dir, before, "test", "certificates written")
    return run_dir, meta


def _format_1(commit, **fields):
    """The text of a certificate of format 1 written at commit for the run of certified_run, with the fields given."""
    text = FORMAT_1.replace("RUN_COMMIT", "c" * 40).replace("CHECKED_COMMIT", commit).replace("IDENTITY", "a" * 64)
    return text if not fields else json.dumps({**json.loads(text), **fields})


def test_certified_binds_the_identity_and_reads_a_certificate_of_another_commit_or_of_the_format_it_always_had(tmp_path):
    """certified() accepts a certificate of the format it always had under its name of the run's commit, and one written at
    another commit when its identities equal the run's; it refuses a certificate whose checked identity differs although the
    commits are the run's, one that the ledger does not record, and names its reason for another platform, a missing episode,
    other listings, other scores and another store kind as before. Of several certificates one that meets every condition stands."""
    from CausalDiagnosis.experiments.run_verification.replay_check import certificate
    from CausalDiagnosis.experiments.run_verification import verify_results_folder as verify_results

    run, meta = certified_run(tmp_path / "own", {"c" * 40: _format_1("c" * 40)})
    assert verify_results.check_ledger(run) == ("checked", []) and certificate.certified(run, meta) is None
    run, meta = certified_run(tmp_path / "other", {"d" * 40: _format_1("d" * 40)})
    assert certificate.certified(run, meta) is None
    run, meta = certified_run(tmp_path / "checked", {"c" * 40: _format_1("c" * 40, checked_identity="b" * 64)})
    assert certificate.certified(run, meta) == "its replay certificate names another identity of the run or of the tree that wrote it"
    reasons = {"its replay certificate was written on another platform than its run.json records": {"platform": {"python": "0.0.0"}},
               "its replay certificate does not name every episode of the run": {"episodes": ["seed000000"]},
               "its replay certificate names other tool listings or other data": {"listings_equal": False},
               "its replay certificate shows other scores than the run holds": {"scores_equal": False},
               "its replay certificate was written on another store kind than the run's": {"store": {"run": "couchdb", "replay": "memory"}}}
    for n, (reason, fields) in enumerate(reasons.items()):
        run, meta = certified_run(tmp_path / f"reason{n}", {"d" * 40: _format_1("d" * 40, **fields)})
        assert certificate.certified(run, meta) == reason
    run, meta = certified_run(tmp_path / "two", {"d" * 40: _format_1("d" * 40, scores_equal=False), "e" * 40: _format_1("e" * 40)})
    assert certificate.certified(run, meta) is None
    run, meta = certified_run(tmp_path / "unrecorded", {})
    (run / certificate.certificate_name("f" * 40)).write_text(_format_1("f" * 40), encoding="utf-8")
    assert certificate.certified(run, meta) == "its ledger does not record its replay certificate"
    assert certificate.certified(run, {**meta, "code": {"commit": "c" * 40}}) == "its run.json names no identity, so no certificate can be bound to it"


# ----- the record check of verify_results_folder.py and of publish_check.py (T11) -----
def test_the_record_check_of_a_run_names_its_commit_its_nearest_commit_or_its_candidate(tmp_path, monkeypatch):
    """check_record on run folders against the default branch of origin of the tree of the code: a run whose identity content
    stands on it names the commit; a run with an identity file that no commit holds names the nearest commit and the file as a
    difference; a run whose own commit needs list rules that the tree does not share names the candidate as a difference; a run
    that is not of record is not asked. publish_check refuses the folders whose record check differs."""
    from CausalDiagnosis.experiments.run_verification import publish_check
    from CausalDiagnosis.experiments.run_verification import verify_results_folder as verify_results

    files = {PLACES[kind][0].format(0): f"{kind} text\n" for kind in (*IDENTITY, *FREE, "results")}
    first = _single_commit(tmp_path / "origin", files)
    old_clone = clone_of(tmp_path / "origin", tmp_path / "old")
    old = {"agent": "causal", "code": ledger.code_record("causal", old_clone)}
    harness = PLACES["harness"][0].format(0)
    (tmp_path / "origin" / harness).write_text("harness text changed\n", encoding="utf-8")
    git(tmp_path / "origin", "commit", "-qam", "the harness changes")
    clone = clone_of(tmp_path / "origin", tmp_path / "clone")
    second = ledger.code_identity.git_state([], clone)[0]
    keyed = with_keys({"agent": "causal", "code": ledger.code_record("causal", clone)}, clone)
    (clone / PLACES["episode"][0].format(0)).write_text("episode text of no commit\n", encoding="utf-8")
    dirty = {"agent": "causal", "code": ledger.code_record("causal", clone)}
    git(clone, "checkout", "-q", "--", PLACES["episode"][0].format(0))
    monkeypatch.setattr(ledger.run_data, "ROOT", clone)
    runs = {}
    for name, meta in (("matching", keyed), ("changed", dirty), ("candidate", without_keys(old)), ("legacy", {"agent": "causal"})):
        runs[name] = tmp_path / "runs" / name
        runs[name].mkdir(parents=True)
        write_json(runs[name] / "run.json", meta)
    assert verify_results.check_record(runs["matching"]) == (f"content match {second[:12]}", [])
    state, problems = verify_results.check_record(runs["changed"])
    assert state == f"no content match, nearest {second[:12]}" and problems == [
        f"changed: no commit of {content_match.BRANCH_OF_RECORD} holds its identity content, and the nearest, {second[:12]}, differs in "
        f"{PLACES['episode'][0].format(0)}"]
    state, (problem,) = verify_results.check_record(runs["candidate"])
    assert state == "cannot tell" and problem.startswith("candidate: the record check cannot tell: ") and first[:12] in problem
    assert verify_results.check_record(runs["legacy"]) == ("not of record", [])
    monkeypatch.setattr(publish_check, "gitleaks_problems", lambda folder, config: [])  # the secret scan has tests of its own
    for name, expected in (("matching", []), ("changed", problems), ("candidate", [problem]), ("legacy", [])):
        assert publish_check.check([runs[name]], tmp_path / "branch" / name)[0] == expected, name


def test_the_report_holds_the_record_check_only_when_it_is_asked(tmp_path, monkeypatch):
    """verify with record=True adds the row record and one line per run with its state, and a difference of the record check
    makes the run's result differ; without it the sections, the rows and the text hold no record check."""
    from CausalDiagnosis.experiments.run_verification import verify_results_folder as verify_results
    from CausalDiagnosis.experiments.run_verification.tests.test_verify_results_folder import _results

    runs, results = _results(tmp_path)
    plain_runs, plain = verify_results.verify(results, [runs])
    text = verify_results.report(results, plain_runs, plain)
    assert list(plain) == ["runs", "ledger", "replay", "tables"] and "| record |" not in text and "Record check" not in text
    names = sorted(plain_runs)
    states = {names[0]: ("content match 0123456789ab", []), names[1]: ("cannot tell", [f"{names[1]}: the record check cannot tell: a reason"])}
    monkeypatch.setattr(verify_results, "check_record", lambda run_dir: states.get(run_dir.name, ("not of record", [])))
    asked_runs, asked = verify_results.verify(results, [runs], record=True)
    assert list(asked) == ["runs", "ledger", "replay", "record", "tables"] and asked["record"][1] == states[names[1]][1]
    lines = verify_results.report(results, asked_runs, asked).splitlines()
    assert f"| `{names[0]}` | content match 0123456789ab |" in lines and f"| `{names[1]}` | cannot tell |" in lines
    assert any(line.startswith(f"| `{names[1]}` |") and line.endswith("| differences below |") for line in lines)
    assert verify_results.report(results, plain_runs, plain) == text


# ----- the table tools stay free of git (C7) -----
def test_the_table_tools_load_no_record_check_and_build_their_tables_without_git(tmp_path, monkeypatch):
    """The table tools read run.json alone: in a fresh interpreter pooling_rules, index_file, tables_from_runs and leaderboard load
    no module of the record check, and the tables, the index and the leaderboard of synthetic runs are built while every git
    process is refused."""
    from CausalDiagnosis.evaluation.result_tables import leaderboard, tables_from_runs
    from CausalDiagnosis.evaluation.result_tables.tests.test_leaderboard import CUTOFF, _runs
    from CausalDiagnosis.experiments.run_verification.tests.test_run_ledger import _meta

    probe = ("import sys; from CausalDiagnosis.evaluation.result_tables import pooling_rules, index_file, tables_from_runs, leaderboard; "
             "print(sorted(name for name in sys.modules if 'replay_check' in name))")
    done = subprocess.run([sys.executable, "-c", probe], capture_output=True, text=True, cwd=ledger.run_data.ROOT, timeout=300)
    assert done.returncode == 0 and done.stdout.strip() == "[]", done.stdout + done.stderr
    real = subprocess.Popen

    def no_git(args, *rest, **kwargs):
        assert Path(str(args[0] if isinstance(args, (list, tuple)) else args).split()[0]).name != "git", f"a table tool started git: {args}"
        return real(args, *rest, **kwargs)

    runs, results = _runs(tmp_path / "runs"), tmp_path / "results"
    (tmp_path / "facts.jsonl").write_text("{}\n", encoding="utf-8")
    for run_dir in sorted(p for p in runs.iterdir() if (p / "run.json").exists()):  # the ledgers, which record the commit through git
        ledger.start(run_dir, {**_meta(tmp_path / "facts.jsonl"), "label": run_dir.name}, ["--seeds", "4"])
        ledger.finish(run_dir)
    monkeypatch.setattr(subprocess, "Popen", no_git)
    tables_from_runs.aggregate(runs, results / "tables", resamples=50, fraction="1")
    leaderboard.main(["--aggregate", str(results / "tables"), "--out", str(results / "LEADERBOARD.md"), "--since", CUTOFF, "--runs", str(runs)])
    assert (results / "INDEX.json").is_file() and (results / "LEADERBOARD.md").is_file()


# ----- the start check of a run of record (T9) -----
def test_the_start_check_compares_every_identity_file_with_its_blob(tmp_path):
    """The widened rule 3: an ignored file inside a folder of an identity list gives a reason by name, the same file inside a folder
    of a bound list gives none, and a checkout whose bytes a filter rewrote while git status shows nothing gives a reason."""
    files = {**{PLACES[kind][0].format(0): f"{kind} text\n" for kind in (*IDENTITY, *FREE, "cluster")}, ".gitignore": "local_gen.py\n"}
    first = _single_commit(tmp_path / "origin", files)
    clone = clone_of(tmp_path / "origin", tmp_path / "clone")
    reasons = ledger.code_identity.tree_record_reasons
    assert reasons(clone) == []
    for folder, named in (("CausalDiagnosis/environment", True), ("CausalDiagnosis/cluster_jobs", False)):
        planted = clone / folder / "local_gen.py"
        planted.write_text("an ignored file\n", encoding="utf-8")
        assert git(clone, "status", "--porcelain") == b""
        assert reasons(clone) == ([f"1 files of the lists of role identity differ from the commit {first[:12]} where git status shows no "
                                   f"change, as an ignored file does, first {folder}/local_gen.py"] if named else []), folder
        planted.unlink()
    git(clone, "config", "filter.flip.smudge", "sed s/text/TEXT/")
    git(clone, "config", "filter.flip.clean", "sed s/TEXT/text/")
    (clone / ".git" / "info" / "attributes").write_text("*.py filter=flip\n", encoding="utf-8")
    path = PLACES["episode"][0].format(0)
    (clone / path).unlink()
    git(clone, "checkout", "--", path)
    assert (clone / path).read_text(encoding="utf-8") == "episode TEXT\n" and git(clone, "status", "--porcelain") == b""
    assert [reason for reason in reasons(clone) if reason.endswith(f"first {path}")], reasons(clone)


def test_the_start_check_asks_for_the_default_branch_of_origin(tmp_path):
    """Rule 4: a commit on a side branch of origin alone gives a reason, a commit of the default branch none, and an origin that
    names no default branch gives its own reason."""
    files = {PLACES[kind][0].format(0): f"{kind} text\n" for kind in (*IDENTITY, *FREE)}
    first = _single_commit(tmp_path / "origin", files)
    git(tmp_path / "origin", "checkout", "-q", "-b", "side")
    (tmp_path / "origin" / PLACES["harness"][0].format(0)).write_text("harness of a side branch\n", encoding="utf-8")
    git(tmp_path / "origin", "commit", "-qam", "a side branch")
    side = git(tmp_path / "origin", "rev-parse", "HEAD").decode().strip()
    git(tmp_path / "origin", "checkout", "-q", "main")
    clone = clone_of(tmp_path / "origin", tmp_path / "clone")
    reasons = ledger.code_identity.tree_record_reasons
    assert reasons(clone) == []
    git(clone, "checkout", "-q", "--detach", side)
    assert ledger.code_identity.git_lines(clone, "branch", "-r", "--contains", "HEAD") == ["  origin/side"]
    assert reasons(clone) == [f"the commit {side[:12]} does not stand on the default branch of origin, so no one else finds it there"]
    git(clone, "checkout", "-q", "--detach", first)
    git(clone, "remote", "set-head", "origin", "-d")
    assert reasons(clone) == [f"origin names no default branch (refs/remotes/origin/HEAD), so the commit {first[:12]} stands on no branch of record"]


@pytest.mark.parametrize("seed", SEEDS)
def test_code_record_holds_the_lists_the_roots_and_the_paths_left_out(repository, seed):
    """code_record() writes the names of the lists of role identity, whose triples hash to the identity, the code roots and the
    tracked paths under the roots that the rules leave out of every list, equal on every clean checkout to what with_keys computes
    from the commit."""
    repo = repository(seed)
    for commit in repo.commits("refs/heads/main"):
        for agent in AGENTS:
            meta = repo.record(commit, agent)
            code, keyed = meta["code"], with_keys(meta, repo.root)["code"]
            assert ledger.code_identity.identity_hash(code["files"], code["identity_lists"]) == code["identity"]
            assert [code[key] for key in ("identity_lists", "roots", "left_out")] == [keyed[key] for key in ("identity_lists", "roots", "left_out")]


# ----- T7: the old rule against the new rule -----
D1, D2, D3, D4, D5, D6, D7, SAME = "D1", "D2", "D3", "D4", "D5", "D6", "D7", "same verdict, other words"
UNAPPROVED = "unapproved"
GATE_DIRECTION = {D2: (False, True), D4: (True, False), D5: (True, False)}  # (old certify, new certify) of each class of the tree gate


def old_record(repo, meta, refs):
    """The rule by commit id that the record check replaces: the run's commit stands on one of the refs, as git branch -r --contains
    asked of any branch of origin."""
    return any(subprocess.run(["git", "merge-base", "--is-ancestor", meta["code"]["commit"], ref], cwd=repo.root, env=git_env()).returncode == 0
               for ref in refs)


def record_class(old, new, cause=None):
    """The class of a difference between the old rule (pass or not) and the verdict of the search, None for no difference."""
    if (old, new) == (True, content_match.MATCH):
        return None
    return {(False, content_match.MATCH): D1, (False, content_match.NO_MATCH): SAME, (True, content_match.NO_MATCH): cause}.get((old, new)) or UNAPPROVED


def held_anywhere(repo, ref, meta):
    """Whether the export of a commit of ref has the identity of the record, the oracle of the expected class."""
    return any(repo.oracle_identity(c, meta["agent"]) == meta["code"]["identity"] for c in repo.commits(ref))


def rescored(repo, meta, other):
    """A copy of a run scored again under the scoring list of another commit, as rescore_under_verifier_scope.py writes its code."""
    files = {**meta["code"]["files"], "scoring": repo.record(other, meta["agent"])["code"]["files"].get("scoring", {})}
    code = {**meta["code"], "files": files, "identity": ledger.identity_of(files, meta["agent"])}
    return {**meta, "code": code}


def edited(meta):
    """A copy of a run whose first episode file has bytes that no commit holds, as the record of a run whose commit a rewrite
    replaced and whose episode file the rewrite changed (E2, E3) has them: the old rule fails on the id and the search finds no
    commit with the content."""
    files = {**meta["code"]["files"]}
    path = sorted(files["episode"])[0]
    files["episode"] = {**files["episode"], path: hashlib.sha256(b"an episode file that no commit holds\n").hexdigest()}
    return {**meta, "code": {**meta["code"], "files": files, "identity": ledger.identity_of(files, meta["agent"])}}


def certify_pairs(repo):
    """(old certify, new certify, expected class) of the tree gate on checkouts of the main line for the agent causal: the old rule
    compares the commit of the tree with the run's, the new one asks certify_reasons."""
    from CausalDiagnosis.experiments.run_verification.replay_check import certificate

    main = repo.commits("refs/heads/main")
    pairs = []

    def gate(meta, commit, edit=None):
        git(repo.worktree, "checkout", "-q", "--detach", commit)
        if edit:
            (repo.worktree / edit).write_text("a change after the checkout\n", encoding="utf-8")
        try:
            return ledger.code_identity.git_state([], repo.worktree)[0] == meta["code"]["commit"], certificate.certify_reasons(meta, repo.worktree) == []
        finally:
            if edit:
                git(repo.worktree, "checkout", "-q", "--", edit)

    for run_commit in main[::3]:
        meta = repo.record(run_commit, "causal")
        identity = meta["code"]["identity"]
        pairs.append((*gate(meta, run_commit), None))
        free = next(path for path in sorted(meta["code"]["files"].get("documents", {})))
        pairs.append((*gate(meta, run_commit, free), D4))
        for tree_commit in main:
            if tree_commit != run_commit:
                same = repo.oracle_identity(tree_commit, "causal") == identity
                old, new = gate(meta, tree_commit)
                pairs.append((old, new, D2 if same else None))
                if not same:
                    claimed = {**meta, "code": {**meta["code"], "commit": tree_commit}}  # the commit written into run.json
                    pairs.append((*gate(claimed, tree_commit), D5))
    return pairs


@pytest.mark.parametrize("seed", SEEDS)
def test_the_old_and_the_new_rule_differ_only_in_the_approved_classes(repository, seed, tmp_path):
    """Section 7.3 of the design on the generated histories: for every pair of a record and a state of the repository the verdict
    by commit id and the verdict by content are computed, and every difference falls in its approved class, whose expectation comes
    from the pair itself (the oracle of the exports, the planted file, the side branch, the copies, the tree that differs). The
    classes that occur are collected for the test that asks every class to occur."""
    repo = repository(seed)
    found, wrong = [], []

    def by_content(meta, ref=content_match.BRANCH_OF_RECORD):
        """The verdict of the search under the run's own list rules, as the check from a clean clone of the run's commit reads them:
        the harness list of this tree is not the generated one, and under it a commit with a path that the record does not name
        stays a candidate."""
        return content_match.commits_holding(meta, repo.root, ref, checker_files=meta["code"]["files"])["verdict"]

    def check(old, new, expected, what):
        """A record pair has a verdict of the search as new, a pair of the tree gate a boolean; the measured class must be the expected."""
        if isinstance(new, str):
            measured = record_class(old, new, expected)
        else:
            measured = None if old == new else expected if GATE_DIRECTION.get(expected) == (old, new) else UNAPPROVED
        found.append(measured)
        if measured != expected:
            wrong.append((what, old, new, expected, measured))

    main = repo.commits("refs/heads/main")
    for commit in main:
        for agent in AGENTS:
            meta = repo.record(commit, agent)
            for ref in ("refs/heads/main", "refs/heads/rewritten"):
                old = old_record(repo, meta, [ref])
                new = by_content(meta, ref)
                check(old, new, None if old else D1 if held_anywhere(repo, ref, meta) else SAME, (commit, agent, ref))
        planted = repo.record(commit, "causal", plant=IGNORED)
        check(old_record(repo, planted, ["refs/heads/main"]), by_content(planted, "refs/heads/main"), D3,
              (commit, "planted"))
        for other in main[::3]:  # a third of the scoring lists, which keeps the test short and still meets copies of both classes
            copy = rescored(repo, repo.record(commit, "causal"), other)
            if copy["code"]["identity"] != repo.record(commit, "causal")["code"]["identity"]:
                expected = None if held_anywhere(repo, "refs/heads/main", copy) else D7
                check(old_record(repo, copy, ["refs/heads/main"]), by_content(copy, "refs/heads/main"),
                      expected, (commit, other, "rescored"))
    side = repo.commits("refs/heads/only_side")[0]
    for agent in AGENTS:
        meta = repo.record(side, agent)
        expected = None if held_anywhere(repo, "refs/heads/main", meta) else D6
        check(old_record(repo, meta, ["refs/heads/main", "refs/heads/only_side"]), by_content(meta),
              expected, (side, agent, "side branch"))
    kept = set(repo.commits("refs/heads/rewritten"))
    gone = next(commit for commit in main if commit not in kept)  # the rewrite replaces every commit from its fork point on
    changed = edited(repo.record(gone, "causal"))
    check(old_record(repo, changed, ["refs/heads/rewritten"]), by_content(changed, "refs/heads/rewritten"), SAME, (gone, "edited"))
    for old, new, expected in certify_pairs(repo):
        check(old, new, expected, "certify")
    _CLASSES.setdefault(seed, set()).update(found)
    assert wrong == [], (seed, wrong[:5])


_CLASSES = {}


def test_every_class_of_the_approved_differences_occurs_on_the_generated_histories(repository, tmp_path):
    """The differential test cannot pass on nothing: over the seeds, every class of section 7.3 occurs at least once, and no pair
    falls outside the classes. The certified() side of D2 and D5 is built on run folders (certified_run)."""
    from CausalDiagnosis.experiments.run_verification.replay_check import certificate

    for seed in SEEDS:
        if seed not in _CLASSES:
            test_the_old_and_the_new_rule_differ_only_in_the_approved_classes(repository, seed, tmp_path / str(seed))
    run, meta = certified_run(tmp_path / "d2", {"d" * 40: _format_1("d" * 40)})
    old = read_certificate(run, meta)
    assert (old, certificate.certified(run, meta) is None) == (False, True)  # D2 on the certified side
    run, meta = certified_run(tmp_path / "d5", {"c" * 40: _format_1("c" * 40, checked_identity="b" * 64)})
    assert (read_certificate(run, meta), certificate.certified(run, meta) is None) == (True, False)  # D5 on the certified side
    seen = set().union(*_CLASSES.values())
    assert {D1, D2, D3, D4, D5, D6, D7, SAME} <= seen and UNAPPROVED not in seen, seen


def read_certificate(run_dir, meta):
    """The rule by commit id of certified() that the new rule replaces: the certificate named by the run's commit was written at that
    commit for the run's identity."""
    from CausalDiagnosis.experiments.run_verification.replay_check import certificate

    path = run_dir / certificate.certificate_name(meta["code"]["commit"])
    data = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
    return data.get("checked_commit") == meta["code"]["commit"] and data.get("run_identity") == meta["code"]["identity"]


def test_the_old_and_the_new_rule_on_every_run_folder_under_results(capsys):
    """Input 2 of section 7.3: every folder below results/ that holds a ledger, at any depth, by the rule by commit id (the commit
    stands on a branch of origin) and by content; a difference must be one whose class the record alone names (D1, or the same
    verdict in other words). The count of folders read and the inputs of INDEX.json that the tree does not hold are printed."""
    results = ledger.run_data.ROOT / "CausalDiagnosis" / "results"
    folders = sorted(path.parent for path in results.rglob(ledger.LEDGER))
    inputs = [entry["run"] for entry in json.loads((results / "INDEX.json").read_text(encoding="utf-8")).get("inputs", [])]
    absent = [name for name in inputs if name not in {folder.name for folder in folders}]
    wrong = []
    for folder in folders:
        meta = json.loads((folder / "run.json").read_text(encoding="utf-8")) if (folder / "run.json").is_file() else {}
        commit = (meta.get("code") or {}).get("commit")
        old = bool(commit and ledger.code_identity.git_lines(ledger.run_data.ROOT, "branch", "-r", "--contains", commit))
        new = content_match.commits_holding(meta)["verdict"]
        if record_class(old, new) not in (None, D1, SAME):
            wrong.append((folder.name, old, new))
    print(f"read {len(folders)} run folders with a ledger under results/; INDEX.json names {len(inputs)} inputs, of which the tree "
          f"holds no folder of {len(absent)}: {absent}")
    assert wrong == []


# ----- C4: a rewrite of the history on the code that ships -----
def test_a_rewrite_that_keeps_the_identity_files_keeps_a_run_certifiable_and_one_that_changes_one_does_not(scripted, tmp_path):
    """End to end through the commands: the tree under test committed in a scratch repository with an origin, a scripted run that
    names that commit, then the commit rewritten (the message reworded, one free file edited) on the default branch of the origin,
    then rewritten again (one episode file edited as well). After the first rewrite replay_check match prints CONTENT_MATCH with the
    new commit, --certify on the clean tree at it exits 0 and certified() reads the run as replayed; after the second match prints
    CONTENT_NO_MATCH with DIFFERS naming the episode file and --certify exits NOT_HERE."""
    from CausalDiagnosis.experiments.run_verification import replay_check
    from CausalDiagnosis.experiments.run_verification.tests.test_replay_check import _copy, _set_commit, _tree_copy, _tree_env

    free, episode = "CausalDiagnosis/cluster_jobs/README.md", "CausalDiagnosis/mcp_servers/Environment_Actions_MCP/main.py"
    heading = "\n## What this tree is\n"
    tree = _tree_copy(tmp_path / "k", free, heading, heading)  # the tree under test as it is
    origin = tmp_path / "origin.git"

    def run_git(*args):
        return subprocess.run(["git", "-c", "user.name=test", "-c", "user.email=test@example.org", *args], cwd=tree, check=True,
                              capture_output=True, text=True, timeout=300).stdout.strip()

    def command(*args):
        return subprocess.run([sys.executable, "-m", *args], cwd=tree, env=_tree_env(tree), capture_output=True, text=True, timeout=900)

    def rewrite(path, old, new, message):
        text = (tree / path).read_text(encoding="utf-8")
        (tree / path).write_text(text.replace(old, new, 1), encoding="utf-8")
        run_git("commit", "-q", "--amend", "-am", message)
        run_git("push", "-q", "--force", "origin", "HEAD:refs/heads/main")
        run_git("fetch", "-q", "origin")
        return run_git("rev-parse", "HEAD")

    run_git("init", "-q")
    run_git("add", "-A")
    run_git("commit", "-q", "-m", "K")
    subprocess.run(["git", "init", "-q", "--bare", str(origin)], check=True, capture_output=True)
    for args in (("remote", "add", "origin", str(origin)), ("push", "-q", "origin", "HEAD:refs/heads/main"), ("fetch", "-q", "origin"),
                 ("remote", "set-head", "origin", "main")):
        run_git(*args)
    k = run_git("rev-parse", "HEAD")
    run = _copy(scripted("rig"), tmp_path / "runs")
    _set_commit(run, k)
    k1 = rewrite(free, heading, heading + "\n", "K, reworded")
    match = ("CausalDiagnosis.experiments.run_verification.replay_check", "match", str(run))
    done = command(*match)
    assert done.returncode == 0 and f"CONTENT_MATCH {k1}" in done.stdout.splitlines() and k not in done.stdout, done.stdout + done.stderr
    done = command("CausalDiagnosis.experiments.run_verification.verify_results_folder", "--certify", str(run))
    assert done.returncode == 0, done.stdout + done.stderr
    assert replay_check.certified(run, json.loads((run / "run.json").read_text(encoding="utf-8"))) is None
    rewrite(episode, "\ndef build_server(", "\n# a comment line that changes no behavior\ndef build_server(", "K, reworded again")
    done = command(*match)
    assert done.returncode == 1 and "CONTENT_NO_MATCH" in done.stdout and f"DIFFERS {episode}" in done.stdout.splitlines(), done.stdout + done.stderr
    done = command("CausalDiagnosis.experiments.run_verification.verify_results_folder", "--certify", str(run))
    assert done.returncode == replay_check.NOT_HERE and f"differs from the run's in 1 files: {episode}" in done.stdout, done.stdout + done.stderr
