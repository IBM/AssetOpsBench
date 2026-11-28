import argparse
from pathlib import Path
from . import certificate, content_match
from CausalDiagnosis.utils.json_files import read_json


# ----- the command line -----
def main(argv=None):
    ap = argparse.ArgumentParser(description="the replay check of a finished run and its certificate")
    commands = ap.add_subparsers(dest="command", required=True)
    certify_parser = commands.add_parser("certify", help="replay a run folder on a clean tree that holds its identity, a clone of a "
                                                         "commit that match names, and write its certificate when the replay passes "
                                                         "and counts")
    certify_parser.add_argument("run", type=Path)
    match_parser = commands.add_parser("match", help="name the commits of a ref of this tree's repository that hold the identity "
                                                     "content of a run, the commits to clone for its certificate: exit 0 with a "
                                                     "match, 1 with none, 3 when the repository cannot tell")
    match_parser.add_argument("run", type=Path)
    match_parser.add_argument("--ref", default=content_match.BRANCH_OF_RECORD, help="the ref whose commits are read (default: the "
                                                                                    "default branch of origin)")
    a = ap.parse_args(argv)
    if a.command == "match":
        result = content_match.commits_holding(read_json(a.run / "run.json", {}) or {}, ref=a.ref)
        for line in content_match.report_lines(result):
            print(line)
        return content_match.EXIT[result["verdict"]]
    status, result, path = certificate.certify(a.run)
    for line in (result["problems"] + [f"advisory: {reason}" for reason in result["advisory"]]
                 + [f"warning: {warning}" for warning in result.get("warnings", [])]):
        print(line)
    print(f"{a.run.name}: {result['state']}, {result['episodes']} episodes, {result['lines']} transcript lines compared, "
          + (f"certificate {path.name}" if path else "no certificate"))
    return status
