import os
import subprocess
import sys
from pathlib import Path
from CausalDiagnosis.experiments.run_verification.public_record import public_value
from CausalDiagnosis.experiments.run_verification.run_identity_file_lists import AGENT_LIST, AGENT_LISTS, CODE_LISTS, CODE_ROOTS, excluded, lists_of, role_of
from . import hashing, serving_endpoints, run_data


UPLOAD_MANIFEST = "UPLOAD_MANIFEST.txt"  # written into the fork's copy on the cluster by CausalDiagnosis/cluster_jobs/0_setup/upload_fork.sh, absent in a clone
BRANCH_OF_RECORD = "refs/remotes/origin/HEAD"  # the default branch of origin, on which a commit of record stands


def _root(root):
    """The root that a function of this module reads: the one given, else run_data.ROOT as it stands at the call, so that a caller
    that points run_data.ROOT at another tree reads that tree through every function here."""
    return run_data.ROOT if root is None else root


def git_state(paths, root=None):
    """(commit, the given paths that differ from it) of the fork, or (None, None) when the fork is not a repository of its
    own, as on the cluster, whose copy is an upload without .git inside a folder that may lie in another repository."""
    root = _root(root)

    def git(*args):
        return subprocess.run(["git", *args], cwd=root, capture_output=True, text=True, check=True).stdout

    try:
        if Path(git("rev-parse", "--show-toplevel").strip()).resolve() != Path(root).resolve():
            return None, None
        commit = git("rev-parse", "HEAD").strip()
        status = git("status", "--porcelain", "--", *paths) if paths else ""
    except (OSError, subprocess.CalledProcessError):
        return None, None
    return commit, sorted(line[3:] for line in status.splitlines())


def recorded_code(meta):
    """{path: SHA-256} of the code run.json recorded: the lists of code.files of the rig driver, or the SHA-256 prefixes of
    code.sha256 that a run before the lists recorded, or those under fork of the AssetOpsBench reproduction."""
    code = meta.get("code") or {}
    if code.get("files"):
        return {path: digest for listed in code["files"].values() for path, digest in listed.items()}
    return code.get("sha256") or (meta.get("fork") or {}).get("code_sha256") or {}


def file_lists(relative):
    """The lists in which tree_files() puts a path relative to the fork root: none for a path that an upload skips or that a rule of
    design.EXCLUDED takes out, else every list of design.lists_of, or the empty name for a path of no list."""
    from CausalDiagnosis.experiments.run_verification.upload_manifest import skipped  # here, since upload_manifest imports this module

    return () if skipped(relative) or excluded(relative) else (lists_of(relative) or ("",))


def in_code_roots(relative):
    """Whether tree_files() reads a path: below a folder of design.CODE_ROOTS or a file of it."""
    return any(relative.startswith(top) if top.endswith("/") else relative == top for top in CODE_ROOTS)


def tree_files(root=None):
    """{list name: {path: full SHA-256}} of every file of a tree under design.CODE_ROOTS that an upload ships and that no rule of
    design.EXCLUDED takes out, each file under every list of design.lists_of. A file of no list stands under the empty name, so
    that a check can name it."""
    root = Path(_root(root))
    lists = {}
    for top in CODE_ROOTS:
        base = root / top.rstrip("/")
        paths = [base] if base.is_file() else sorted(p for p in base.rglob("*") if p.is_file()) if base.is_dir() else []
        for path in paths:
            relative = path.relative_to(root).as_posix()
            for name in file_lists(relative):
                lists.setdefault(name, {})[relative] = hashing.sha256_of(path)
    return {name: dict(sorted(files.items())) for name, files in sorted(lists.items())}


def identity_lists(agent):
    """The lists whose files enter the identity of a run of an agent, those of role identity for it."""
    names = (*CODE_LISTS, "upstream", *(f"{AGENT_LIST}{name}" for name in AGENT_LISTS))
    return [name for name in names if role_of(name, agent) == "identity"]


def compared_lists():
    """The lists whose files the start check compares with the blobs of the commit (rule 3): every list that is of role identity for
    some agent, so that the check needs no agent and covers the identity of every run of the tree."""
    return list(dict.fromkeys(name for agent in (None, *AGENT_LISTS) for name in identity_lists(agent)))


def identity_hash(files, names):
    """The SHA-256 over the sorted (list, path, hash) triples of the named lists of files."""
    return hashing.canonical_sha256(sorted([name, path, digest] for name in names for path, digest in (files.get(name) or {}).items()))


def identity_of(files, agent):
    """The identity hash of a run of an agent: the SHA-256 over the sorted (list, path, hash) triples of its lists of role identity."""
    return identity_hash(files, identity_lists(agent))


def commit_blobs(root):
    """{path: blob id} of every file of the commit of a repository (upload_manifest.commit_files)."""
    from CausalDiagnosis.experiments.run_verification.upload_manifest import commit_files  # here, since upload_manifest imports this module

    return commit_files(root, "HEAD")


def left_out(root):
    """The paths of the commit under the code roots that the rules leave out of every list (file_lists), paths only, so that a later
    check tells a file that the run's rules left out from a file that the run's tree did not hold."""
    return sorted(path for path in commit_blobs(root) if in_code_roots(path) and not file_lists(path))


def code_record(agent, root=None):
    """The value of run.json code: the commit and every path under the roots that differs from it, untracked files included,
    both None without a repository of its own, the full SHA-256 of every file per list, the identity of the agent with the names of
    the lists it covers, the code roots and the paths of the commit that the rules leave out (None without a repository), which
    the record check reads in place of the list rules of a later tree, and the hash of the upload manifest with the listed files
    that differ from it, for a tree without a commit."""
    root = _root(root)
    files = tree_files(root)
    commit, dirty = git_state([top.rstrip("/") for top in CODE_ROOTS], root)
    manifest = Path(root) / UPLOAD_MANIFEST
    uploaded = hashing.read_manifest(manifest) if manifest.is_file() else None
    flat = {path: digest for name, listed in files.items() if name for path, digest in listed.items()}
    return {"commit": commit, "dirty": dirty, "files": files, "identity": identity_of(files, agent),
            "identity_lists": identity_lists(agent), "roots": list(CODE_ROOTS), "left_out": None if commit is None else left_out(root),
            "upload_manifest_sha256": hashing.sha256_of(manifest),
            "differs_from_upload": None if uploaded is None else sorted(p for p, h in flat.items() if uploaded.get(p) != h)}


def git_lines(root, *args):
    """The output lines of a git command in root, None when git fails."""
    try:
        return subprocess.run(["git", *args], cwd=root, capture_output=True, text=True, check=True).stdout.splitlines()
    except (OSError, subprocess.CalledProcessError):
        return None


def differ_from_commit(files, names, root, shown=()):
    """The files of the named lists whose bytes differ from the blob of the commit at their path or that the commit does not hold,
    beyond the paths that git status shows: an ignored file inside a folder of such a list, which git status never names, or a
    checkout whose bytes a filter or a line ending rule changed. One git ls-tree and one git cat-file --batch read the commit."""
    from CausalDiagnosis.experiments.run_verification.upload_manifest import blob_hashes  # here, since upload_manifest imports this module

    shown = set(shown)
    compared = {path: digest for name in names for path, digest in (files.get(name) or {}).items() if path not in shown}
    held = commit_blobs(root)
    wanted = sorted({held[path] for path in compared if path in held})
    hashes = blob_hashes(root, wanted) if wanted else {}
    return sorted(path for path, digest in compared.items() if path not in held or hashes[held[path]] != digest)


def branch_reason(root, commit):
    """Rule 4: the reason that the commit does not stand on the default branch of origin (BRANCH_OF_RECORD), None when it does."""
    if git_lines(root, "rev-parse", "--verify", "--quiet", f"{BRANCH_OF_RECORD}^{{commit}}") is None:
        return f"origin names no default branch ({BRANCH_OF_RECORD}), so the commit {commit[:12]} stands on no branch of record"
    try:
        on_branch = subprocess.run(["git", "merge-base", "--is-ancestor", "HEAD", BRANCH_OF_RECORD], cwd=root, capture_output=True).returncode == 0
    except OSError:
        on_branch = False
    return None if on_branch else f"the commit {commit[:12]} does not stand on the default branch of origin, so no one else finds it there"


def tree_record_reasons(root=None):
    """Rules 1 to 4 of the start check of a run of record that the tree alone decides (CausalDiagnosis/docs/experiments.md): the tree
    is a repository at its own root, nothing under the code roots differs from its commit and no file lies in no list, every file
    of a list of role identity for some agent equals the blob of the commit byte for byte (the part of rule 3 that needs no loaded
    file), and the commit stands on the default branch of origin, so that others can check it out. A tree that
    CausalDiagnosis/cluster_jobs/0_setup/upload_fork.sh copied has no repository and gives development runs."""
    root = _root(root)
    commit, dirty = git_state([top.rstrip("/") for top in CODE_ROOTS], root)
    if commit is None:
        return ["the tree is no git repository at its own root, as an upload of CausalDiagnosis/cluster_jobs/0_setup/upload_fork.sh is not"]
    reasons = [f"{len(dirty)} paths differ from the commit {commit[:12]}, first {dirty[0]}"] if dirty else []
    files = tree_files(root)
    if unlisted := files.get(""):
        reasons.append(f"{len(unlisted)} files lie in no list of design.py, first {next(iter(unlisted))}")
    if differ := differ_from_commit(files, compared_lists(), root, dirty):
        reasons.append(f"{len(differ)} files of the lists of role identity differ from the commit {commit[:12]} where git status shows "
                       f"no change, as an ignored file does, first {differ[0]}")
    if reason := branch_reason(root, commit):
        reasons.append(reason)
    return reasons


def untracked_loaded(paths, root=None):
    """Rule 3: the paths among paths that git does not track at HEAD, as an ignored file that a process imports."""
    root = _root(root)
    tracked = set(git_lines(root, "ls-files", "--", *paths) or []) if paths else set()
    return [path for path in paths if path not in tracked]


def data_reasons(facts_path, asset_id=None):
    """Rule 5 for the data: the data file of the run is the release file of the asset and equals its pin in CHECKSUMS.txt."""
    from CausalDiagnosis.datasets.dataset_loader import recordings as records
    from CausalDiagnosis.datasets.dataset_loader.profile_registry import get_profile
    from CausalDiagnosis.environment.Causal_Diagnosis_Environment.episode_config import DEFAULT_ASSET

    profile = get_profile(asset_id or DEFAULT_ASSET)
    release = records.release_path(profile)
    if facts_path is not None and Path(facts_path).resolve() != release.resolve():
        return [f"the data file {public_value(str(facts_path))} is not the release file {release.name} that CHECKSUMS.txt pins"]
    try:
        records.check_data(profile)
    except records.DataFileError as e:
        return [str(e)]
    return []


def tables_reasons(asset_id=None, root=None):
    """Rule 5 for the generated tables of the given tree, by default that of run_data.ROOT as it stands at the call: the check of
    precompute_grid_tables.py finds every table of the asset written by the code of this tree. It runs in its own process, which
    reads the tables and writes none, as a module of the package from the root of the tree with the root and its src on the import
    path, as the jobs run it, so a shell without PYTHONPATH gets the outcome of the check. A check that fails otherwise than on a
    missing table is named with its status and the last line of its error output."""
    root = _root(root)
    path = [str(root), str(Path(root) / "src"), *([os.environ["PYTHONPATH"]] if os.environ.get("PYTHONPATH") else [])]
    command = [sys.executable, "-m", "CausalDiagnosis.experiments.cluster_runs.precompute_grid_tables", "--check", *(["--asset", asset_id] if asset_id else [])]
    done = subprocess.run(command, cwd=root, env={**os.environ, "PYTHONPATH": os.pathsep.join(path)}, capture_output=True, text=True)
    if done.returncode == 0:
        return []
    missing = [line for line in done.stdout.splitlines() if line.startswith("TABLES_MISSING")]
    last = (done.stderr.strip().splitlines() or ["no error output"])[-1]
    return missing or [f"the tables check of precompute_grid_tables.py ended with status {done.returncode}: {last}"]


def open_reasons():
    """Rule 6: no open value of the registered analysis file, and a serving file of record that is complete."""
    from CausalDiagnosis.experiments.table_definitions import registered_analysis as registered  # here: the analysis list enters a process that asks for it

    reasons = [f"the registered analysis file holds the open value {name}" for name in registered.missing()]
    try:
        serving_endpoints.serving_of_record()
    except serving_endpoints.OpenServingFile as e:
        reasons.append(str(e))
    return reasons


def record_reasons(facts_path=None, asset_id=None, root=None, tables=True):
    """The reasons of rules 1, 2, 4, 5 and 6 and of rule 3 for the files of the lists of role identity, which need no run line and no
    endpoint; [] for a tree that can play runs of record."""
    return [*tree_record_reasons(root), *data_reasons(facts_path, asset_id), *(tables_reasons(asset_id, root) if tables else []), *open_reasons()]


def code_files(meta):
    """The commit and the paths that differ from it, or on the cluster the upload manifest's hash and the paths whose file
    no longer equals the manifest's (a file copied over the upload), and the full SHA-256 of every file whose prefix
    run.json keeps, so the ledger hashes exactly the files the run recorded."""
    paths = sorted(recorded_code(meta))
    commit, dirty = git_state(paths, run_data.ROOT)
    files = {path: hashing.sha256_of(run_data.ROOT / path) for path in paths}
    manifest = run_data.ROOT / UPLOAD_MANIFEST
    uploaded = hashing.read_manifest(manifest) if manifest.is_file() else None
    return {"commit": commit, "dirty": dirty, "upload_manifest_sha256": hashing.sha256_of(manifest),
            "differs_from_upload": None if uploaded is None else sorted(p for p, h in files.items() if uploaded.get(p) != h),
            "files": files}
