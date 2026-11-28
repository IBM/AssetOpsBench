from pathlib import Path
from . import content_match, run_record_checks, run_replay


HERE = Path(__file__).resolve().parent
from CausalDiagnosis.experiments.run_verification import run_ledger as ledger  # noqa: E402
from CausalDiagnosis.experiments.episode_runners.run_folder_layout import episode_dirs  # noqa: E402
from CausalDiagnosis.experiments.episode_runners.servers_of_a_run import ROOT  # noqa: E402
from CausalDiagnosis.utils.json_files import read_json, write_json  # noqa: E402


CERTIFICATE_FORMAT = 1
TOOL = "replay_check.py"
# the code that writes a certificate into a run folder, hashed into the event of the run's ledger
CODE = ("CausalDiagnosis/experiments/run_verification/replay_check/__init__.py", "CausalDiagnosis/experiments/run_verification/replay_check/run_record_checks.py", "CausalDiagnosis/experiments/run_verification/replay_check/episode_replay.py", "CausalDiagnosis/experiments/run_verification/replay_check/run_replay.py", "CausalDiagnosis/experiments/run_verification/replay_check/content_match.py", "CausalDiagnosis/experiments/run_verification/replay_check/certificate.py", "CausalDiagnosis/experiments/run_verification/replay_check/command_line.py", "CausalDiagnosis/experiments/run_verification/replay_check/__main__.py", "CausalDiagnosis/experiments/run_verification/verify_results_folder.py")
ADVISORY = 3  # the exit status of a replay that passed and counts nowhere, since it ran on another store kind or platform
# the exit status of a replay that passed on a tree that may not write the run's certificate (certify_reasons), such as an upload:
# no difference of the run, and apart from the 2 and 4 with which the CPU job stops before its command
NOT_HERE = 5


# ----- the certificate -----
def certificate_name(commit):
    """The certificate's file name, keyed by the first 12 hex digits of the commit of the tree that wrote it."""
    return f"replay_{commit[:12]}.json"


def certify_reasons(meta, root=ROOT):
    """The reasons that the tree at root may not write the certificate of a run, [] when it may: the tree rules of the start check
    (ledger.tree_record_reasons: a repository at its own root, nothing under the code roots that differs from its commit, no file
    in no list, the commit on the branch of origin that the rules name), and the identity of the tree for the run's agent equal to
    the run's code.identity, else the identity files that differ. The commit of the tree is not compared with the run's: any
    clean tree that holds the run's identity files answers the replay as a clone of the run's own commit does."""
    reasons = ledger.code_identity.tree_record_reasons(root)
    files, agent = ledger.code_identity.tree_files(root), meta.get("agent")
    if ledger.identity_of(files, agent) == (meta.get("code") or {}).get("identity"):
        return reasons
    record, reason = content_match.identity_record(meta)
    if record is None:
        return [*reasons, reason]
    here = {path: digest for name in record["lists"] for path, digest in (files.get(name) or {}).items()}
    differ = sorted(path for path in {*here, *record["identity"]} if here.get(path) != record["identity"].get(path))
    return [*reasons, f"the identity of the tree for the agent {agent} differs from the run's in {len(differ)} files: "
                      f"{', '.join(differ[:5])}{', ...' if len(differ) > 5 else ''}"]


def certify(run_dir, root=ROOT):
    """(exit status, the replay, the path of the certificate or None). The tree at root must pass certify_reasons: the certificate
    binds the run's identity and the platform of the replay. A run that replays with no
    problem and no advisory reason gets the certificate named by the commit of the tree, written into its folder inside ledger.snapshot and
    ledger.record_changes, as rescore_under_verifier_scope.py records its copy, so the ledger check accepts the file. So does a run whose only
    problems are generated tables (table_problems), which the certificate names in data_differences: every value of such a table
    that an episode or the verifier reads shows in an answer, in a file the episode left or in a score cell, and the replay compared
    all of them. Every certificate names the GPU card of the run's model and judge endpoints as run.json records them
    (serving_card). The status is 0 with the certificate, 1 with a difference or a run that cannot be replayed, ADVISORY when the
    replay passed and counts nowhere, and NOT_HERE when the replay passed on a tree that certify_reasons refuses, where no
    certificate can be written."""
    run_dir = Path(run_dir)
    meta = read_json(run_dir / "run.json", {}) or {}
    result = run_replay.replay_run(run_dir, root=root)
    beyond_tables = [problem for problem in result["problems"] if problem not in result["table_problems"]]
    if result["state"] != "replayed" or beyond_tables:
        return 1, result, None
    if result["advisory"]:
        return ADVISORY, result, None
    if not (run_dir / ledger.LEDGER).exists():
        result["problems"].append(f"{run_dir.name}: the run has no ledger, which would record the certificate")
        return 1, result, None
    reasons = certify_reasons(meta, root)
    if reasons:
        result["problems"].append(f"{run_dir.name}: cannot certify here, since {'; '.join(reasons)}; certify in a clean clone of a "
                                  f"commit that replay_check match names for the run")
        return NOT_HERE, result, None
    agent, code, commit = meta.get("agent"), meta.get("code") or {}, ledger.code_identity.git_state([], root)[0]
    certificate = {"format": CERTIFICATE_FORMAT, "run": run_dir.name, "run_identity": code.get("identity"),
                   "run_commit": code.get("commit"), "checked_identity": ledger.identity_of(ledger.code_identity.tree_files(root), agent),
                   "checked_commit": commit, "agent": agent, "agent_files_equal": result["agent_files_equal"],
                   "changed": result["changed"], "loaded_changed": result["loaded_changed"], "store": result["store"],
                   "platform": result["platform"], "data_equal": result["data_equal"], "data_differences": result["data_differences"],
                   "listings_equal": result["listings_equal"], "scores_equal": not result["scoring_problems"],
                   "scoring_problems": result["scoring_problems"], "table_problems": result["table_problems"], "lines": result["lines"],
                   "serving_card": {role: ledger.card_of((meta.get("serving") or {}).get(role)) for role in ("agent", "judge")},
                   "episodes": sorted(result["transcripts"]), "transcripts": result["transcripts"], "date": ledger.now()}
    path = run_dir / certificate_name(commit)
    before = ledger.snapshot(run_dir)
    write_json(path, certificate)
    ledger.record_changes(run_dir, before, TOOL, f"replay certificate of every episode on a clean tree at commit {commit[:12]} that holds "
                                                f"the run's identity {certificate['checked_identity'][:12]}", CODE)
    return 0, result, path


def recorded_by_ledger(run_dir, name, digest):
    """Whether the last event of the run's ledger that names the file gives it this hash."""
    last = None
    for event in (ledger.load(run_dir) or {}).get("events", []):
        if name in event.get("files", {}):
            last = event["files"][name]["new"]
    return digest is not None and last == digest


def certified(run_dir, meta):
    """The reason a finished run does not stand as replayed by a certificate, or None. Each condition is read from the files, and
    a certificate is trusted for the replay alone: any replay certificate of the run folder that meets every condition stands,
    recorded by the run's ledger, written for the run's identity by a tree of that identity (run_identity and checked_identity
    equal to code.identity) on the platform that run.json recorded, naming every episode, equal listings, the recordings and the
    scenario records of the run (RECORDED_DATA) equal, equal scores and the store kind of the run on both sides. A generated table
    that the certificate names may differ: the replay compared every answer, every file and every score cell that a value of the
    table reaches. The commits that a certificate records are facts of where it was written and are not compared: the tree that
    wrote it passed the tree rules of the start check with the run's identity (certify_reasons)."""
    run_dir = Path(run_dir)
    identity = (meta.get("code") or {}).get("identity")
    if not identity:
        return "its run.json names no identity, so no certificate can be bound to it"
    paths = sorted(run_dir.glob(certificate_name("*")))
    if not paths:
        return "its folder holds no replay certificate"
    reasons = [certificate_reason(run_dir, path, meta, identity) for path in paths]
    if None in reasons:
        return None
    return reasons[0] if len(reasons) == 1 else "; ".join(f"{path.name}: {reason}" for path, reason in zip(paths, reasons))


def certificate_reason(run_dir, path, meta, identity):
    """The reason one certificate of a run folder does not stand for the run (certified), or None."""
    certificate = read_json(path)
    if not recorded_by_ledger(run_dir, path.name, ledger.sha256_of(path)):
        return "its ledger does not record its replay certificate"
    if certificate.get("run_identity") != identity or certificate.get("checked_identity") != identity:
        return "its replay certificate names another identity of the run or of the tree that wrote it"
    if certificate.get("platform") != meta.get("platform"):
        return "its replay certificate was written on another platform than its run.json records"
    if sorted(certificate.get("episodes") or []) != [ep_dir.name for ep_dir in episode_dirs(run_dir)]:
        return "its replay certificate does not name every episode of the run"
    if not certificate.get("listings_equal") or any(name in run_record_checks.RECORDED_DATA for name in certificate.get("data_differences") or ()):
        return "its replay certificate names other tool listings or other data"
    if certificate.get("scores_equal") is not True:
        return "its replay certificate shows other scores than the run holds"
    kind = run_record_checks.store_kind(meta)
    if (certificate.get("store") or {}).get("run") != kind or (certificate.get("store") or {}).get("replay") != kind:
        return "its replay certificate was written on another store kind than the run's"
    return None
