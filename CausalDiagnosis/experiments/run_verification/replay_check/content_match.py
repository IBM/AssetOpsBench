"""The record check by content (CausalDiagnosis/docs/experiments.md): whether a commit that a ref reaches holds the identity content
of a run, every file of the lists of role identity for the run's agent at the SHA-256 that run.json code.files records, and no
further file of those lists. The commit that run.json records names where that content stood when the run played and is not
compared, so any commit of the ref that holds the same identity files serves the run as its own commit does.

The search reads the record of the run, not the list rules of the tree that runs it, as far as the record allows. A commit holds
the content when it holds every recorded identity file with its digest (condition a) and every other path of it under the recorded
roots is one that run.json names in a list of code.files or in code.left_out (condition b). A commit with further paths is decided
by the list rules of this tree only when its harness list, which holds every module that decides a list, equals the run's; else it
is a candidate, which the same check run from a clean clone of it decides. The verdict is MATCH when a commit matches; CANNOT_TELL
when a candidate stands or the repository cannot answer (no repository at its own root, a ref that names no commit, a record whose
identity files do not hash to its identity, an object that the repository lacks, a shallow history below whose cut a match may
lie); and NO_MATCH otherwise, with the nearest commit and the identity files that differ there. The check may refuse a run that it
could have accepted, and then says why, but it never accepts a run whose identity content the ref does not hold.

The trees and blobs are read through one git cat-file --batch process, each object once, so the number of git processes does not
grow with the history, and no object is fetched: a partial clone without an object that a commit needs gives CANNOT_TELL.

usage:
  python -m CausalDiagnosis.experiments.run_verification.replay_check match RUN_FOLDER [--ref REF]
"""
import hashlib
import os
import subprocess
from pathlib import Path

from CausalDiagnosis.experiments.run_verification import run_ledger as ledger
from CausalDiagnosis.experiments.run_verification.run_identity_file_lists import CODE_ROOTS

MATCH, NO_MATCH, CANNOT_TELL = "MATCH", "NO_MATCH", "CANNOT_TELL"
EXIT = {MATCH: 0, NO_MATCH: 1, CANNOT_TELL: 3}
BRANCH_OF_RECORD = ledger.code_identity.BRANCH_OF_RECORD  # the default branch of origin
# every git process of the search only reads: it takes no lock, and in a partial clone it fetches no object it lacks
GIT_ENV = {"GIT_OPTIONAL_LOCKS": "0", "GIT_NO_LAZY_FETCH": "1"}
TREE, FILE_MODES = "40000", ("100644", "100755")  # the tree entries of a folder and of a file, a link or a submodule being neither
ABSENT = ("absent", None)  # the entry of a path that a tree does not hold


# ----- the record -----
def identity_record(meta):
    """(record, None) of a run.json, or (None, the reason it names no identity content). The record holds the identity files
    {path: SHA-256} of the lists of role identity (code.identity_lists, else those of this tree for the run's agent), every path that
    code.files names in any list, the roots (code.roots, else CODE_ROOTS of this tree), the paths left out (code.left_out, None
    when run.json records none), the run's harness list and its commit. The identity files must hash to code.identity
    (code_identity.identity_hash), so a record is never read with other lists than the ones its identity covers."""
    code = meta.get("code") or {}
    files = code.get("files")
    if files is None:  # a tree with no file under the roots records {}, an identity content that holds no file
        return None, "its run.json records no code.files, so it names no identity content"
    names = code["identity_lists"] if "identity_lists" in code else ledger.identity_lists(meta.get("agent"))
    if ledger.code_identity.identity_hash(files, names) != code.get("identity"):
        return None, "the files of its lists of role identity do not hash to its code.identity"
    triples = sorted([name, path, digest] for name in names for path, digest in (files.get(name) or {}).items())
    return {"lists": list(names), "identity": {path: digest for _name, path, digest in triples},
            "named": {path: digest for listed in files.values() for path, digest in listed.items()},
            "roots": tuple(code.get("roots") or CODE_ROOTS), "left_out": code.get("left_out"),
            "harness": files.get("harness") or {}, "commit": code.get("commit")}, None


# ----- the repository -----
def _git(root, *args):
    return subprocess.run(["git", *args], cwd=root, env={**os.environ, **GIT_ENV}, capture_output=True, text=True, check=True).stdout


def _answer(root, *args):
    """The output of a git command without its final line break, None when git fails."""
    try:
        return _git(root, *args).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def own_repository(root):
    """Whether root is the top of a git repository, as a clone is and an upload inside another folder is not."""
    top = _answer(root, "rev-parse", "--show-toplevel")
    return top is not None and Path(top).resolve() == Path(root).resolve()


def commits_of(root, head):
    """[(commit, tree)] of every commit that head reaches, merges and their parents included, children before parents."""
    words = _git(root, "rev-list", "--topo-order", "--format=%T", head).split()
    return [(words[at + 1], words[at + 2]) for at in range(0, len(words), 3)]  # each commit prints "commit <id>" and its tree


class Objects:
    """The trees and the blobs of a repository, read through one git cat-file --batch process, each object once: a tree as
    {name: (mode, id)}, a blob as the SHA-256 of its bytes, None for an object that the repository lacks."""

    def __init__(self, root):
        self.process = subprocess.Popen(["git", "cat-file", "--batch"], cwd=root, env={**os.environ, **GIT_ENV},
                                        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
        self.trees, self.blobs, self.missing = {}, {}, set()

    def _read(self, oid):
        self.process.stdin.write(f"{oid}\n".encode())
        self.process.stdin.flush()
        header = self.process.stdout.readline().split()
        if len(header) != 3:  # "<id> missing"
            self.missing.add(oid)
            return None
        body = self.process.stdout.read(int(header[2]))
        self.process.stdout.read(1)  # the line break after the object
        return body

    def tree(self, oid):
        if oid not in self.trees:
            body = self._read(oid)
            self.trees[oid] = None if body is None else _tree_entries(body, len(oid) // 2)
        return self.trees[oid]

    def blob_sha256(self, oid):
        if oid not in self.blobs:
            body = self._read(oid)
            self.blobs[oid] = None if body is None else hashlib.sha256(body).hexdigest()
        return self.blobs[oid]

    def close(self):
        self.process.stdin.close()
        self.process.wait()


def _tree_entries(body, width):
    """{name: (mode, id)} of the bytes of a tree object, whose entries read "<mode> <name>\\0<id of width bytes>"."""
    entries, at = {}, 0
    while at < len(body):
        space = body.index(b" ", at)
        end = body.index(b"\0", space)
        entries[body[space + 1:end].decode("utf-8", "surrogateescape")] = (body[at:space].decode(), body[end + 1:end + 1 + width].hex())
        at = end + 1 + width
    return entries


def entry_of(objects, tree, path):
    """(mode, id) of a path in a tree, ABSENT when the tree does not hold it, None when the repository lacks a tree on the way."""
    *folders, name = path.split("/")
    for folder in folders:
        entries = objects.tree(tree)
        if entries is None:
            return None
        mode, tree = entries.get(folder, ABSENT)
        if mode != TREE:
            return ABSENT
    entries = objects.tree(tree)
    return None if entries is None else entries.get(name, ABSENT)


def same_file(objects, tree, path, digest):
    """Whether the file of a tree at path has the SHA-256 digest, None when the repository lacks an object to tell."""
    entry = entry_of(objects, tree, path)
    if entry is None:
        return None
    if entry[0] not in FILE_MODES:
        return False
    found = objects.blob_sha256(entry[1])
    return None if found is None else found == digest


def files_under(objects, tree, roots):
    """Every path of a tree under the roots, a root that is a file taken as itself, as tree_files() reads them; None when the
    repository lacks a tree to tell."""
    paths = []
    for top in roots:
        top = top.rstrip("/")
        entry = entry_of(objects, tree, top)
        if entry is None:
            return None
        if entry[0] == TREE:
            listed = _walk(objects, entry[1], top)
            if listed is None:
                return None
            paths += listed
        elif entry is not ABSENT:
            paths.append(top)
    return paths


def _walk(objects, tree, prefix):
    entries = objects.tree(tree)
    if entries is None:
        return None
    paths = []
    for name, (mode, oid) in sorted(entries.items()):
        if mode != TREE:
            paths.append(f"{prefix}/{name}")
            continue
        listed = _walk(objects, oid, f"{prefix}/{name}")
        if listed is None:
            return None
        paths += listed
    return paths


# ----- the search -----
def holds_identity(objects, tree, identity):
    """Condition (a): True when a tree holds every recorded identity file with its digest, False at the first that it holds
    otherwise or not at all, None when the repository lacks an object to tell and no file differs."""
    unknown = False
    for path, digest in identity.items():
        same = same_file(objects, tree, path, digest)
        if same is False:
            return False
        unknown = unknown or same is None
    return None if unknown else True


def unnamed_paths(paths, record):
    """The paths of a tree under the roots that the record names neither in a list nor as left out (the set E of condition b)."""
    left_out = set(record["left_out"] or ())
    return [path for path in paths if path not in record["named"] and path not in left_out]


def identity_paths(paths, record):
    """The paths that the list rules of this tree put in a recorded identity list."""
    return [path for path in paths if set(ledger.code_identity.file_lists(path)) & set(record["lists"])]


def differing_files(objects, tree, files, extra=()):
    """The recorded files that a tree holds otherwise, not at all or beyond what an object of the repository tells, with the
    further paths given."""
    return sorted({*(path for path, digest in files.items() if same_file(objects, tree, path, digest) is not True), *extra})


def commits_holding(meta, root=None, ref=BRANCH_OF_RECORD, checker_files=None):
    """The record check of a run.json against the commits that ref reaches in the repository at root (default: the tree of this
    code): {"verdict", "ref", "head", "matches" (best first), "candidates", "nearest", "differs", "reasons"}. Several matches
    are ordered by the run's own commit first, then by the fewest files that differ from the record over every recorded list and
    the paths the record does not name, then the oldest. checker_files is the tree_files() of the tree whose list rules
    classify the paths of condition (b), default this tree."""
    root = Path(ledger.run_data.ROOT if root is None else root)
    out = {"verdict": CANNOT_TELL, "ref": ref, "head": None, "matches": [], "candidates": [], "nearest": None, "differs": [], "reasons": []}
    record, reason = identity_record(meta)
    if record is None:
        return {**out, "reasons": [reason]}
    if not own_repository(root):
        return {**out, "reasons": ["the folder is no git repository at its own root"]}
    out["head"] = head = _answer(root, "rev-parse", "--verify", "--quiet", "--end-of-options", f"{ref}^{{commit}}")
    if not head:
        return {**out, "head": None, "reasons": [f"the ref {ref} names no commit in this repository"]}
    commits = commits_of(root, head)
    age = {commit: place for place, (commit, _tree) in enumerate(reversed(commits))}  # 0 for the oldest
    shallow = _answer(root, "rev-parse", "--is-shallow-repository") == "true"
    objects = Objects(root)
    try:
        return {**out, **_verdict(objects, commits, age, record, shallow, checker_files)}
    finally:
        objects.close()


def _verdict(objects, commits, age, record, shallow, checker_files):
    held = {commit: holds_identity(objects, tree, record["identity"]) for commit, tree in commits}
    unknown = [commit for commit, _tree in commits if held[commit] is None]
    matches, candidates, refuted, extras = [], [], {}, {}
    rules_equal = None  # computed once, when a commit needs the list rules
    for commit, tree in commits:
        if not held[commit]:
            continue
        paths = files_under(objects, tree, record["roots"])
        if paths is None:
            unknown.append(commit)
            continue
        extras[commit] = unnamed_paths(paths, record)
        if not extras[commit]:
            matches.append(commit)
            continue
        if rules_equal is None:
            rules_equal = (ledger.tree_files() if checker_files is None else checker_files).get("harness", {}) == record["harness"]
        if not rules_equal:
            candidates.append(commit)
        elif identity := identity_paths(extras[commit], record):
            refuted[commit] = identity
        else:
            matches.append(commit)
    tree_of = dict(commits)
    if matches:
        def rank(commit):
            return commit != record["commit"], len(differing_files(objects, tree_of[commit], record["named"], extras[commit])), age[commit]
        return {"verdict": MATCH, "matches": sorted(matches, key=rank)}
    if candidates or unknown or shallow:
        reasons = [f"the commit {commit[:12]} holds every recorded identity file and {len(extras[commit])} paths that the run's "
                   f"record does not name, which only the list rules of the run decide, and the harness list of this tree differs "
                   f"from the run's: run the check from a clean clone of that commit" for commit in candidates]
        if unknown:
            reasons.append(f"the repository lacks {len(objects.missing)} objects that {len(unknown)} commits need, and the check "
                           f"fetches none")
        if shallow:
            reasons.append("the repository is shallow, so the history below its cut may hold a commit with the content")
        return {"verdict": CANNOT_TELL, "candidates": candidates, "reasons": reasons}
    differs = {commit: differing_files(objects, tree, record["identity"], refuted.get(commit, ())) for commit, tree in commits}
    nearest = min(differs, key=lambda commit: (commit != record["commit"], len(differs[commit]), age[commit]))
    return {"verdict": NO_MATCH, "nearest": nearest, "differs": differs[nearest]}


def report_lines(result):
    """The lines that the command match prints for a result of commits_holding."""
    lines = [f"REF {result['ref']} {result['head'] or 'none'}"]
    if result["verdict"] == MATCH:
        return lines + [f"CONTENT_MATCH {commit}" for commit in result["matches"]]
    if result["verdict"] == NO_MATCH:
        return lines + ["CONTENT_NO_MATCH", f"NEAREST {result['nearest']}", *(f"DIFFERS {path}" for path in result["differs"])]
    return lines + ["CONTENT_UNKNOWN", *(f"CANDIDATE {commit}" for commit in result["candidates"]),
                    *(f"REASON {reason}" for reason in result["reasons"])]
