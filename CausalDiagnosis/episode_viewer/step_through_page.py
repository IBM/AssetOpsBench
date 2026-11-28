"""The step-through page of one episode: the episode explorer's page of that episode as one HTML file (explorer/cli.py export),
which moves through the tool calls with Previous and Next, the arrow keys and the address #step-N, and shows them one card per
call on its Steps tab.

    PATH=$PWD/.venv/bin:$PATH python -m CausalDiagnosis episode_viewer step-through-page <episode folder> [--out file.html]

The page holds its style, script and data inline and names no network address. It is written to --out or to standard output,
never into the run folder, whose files the run ledger hashes, and never inside the fork. It holds the hidden side of the
episode behind the toggle of the ground truth, which is off when the page opens, so the page is for people and never for an
agent.
"""
import argparse
import sys
import tempfile
from pathlib import Path

from CausalDiagnosis.episode_viewer.explorer.cli import export
from CausalDiagnosis.experiments.episode_runners.run_folder_layout import refuse_page_output


def main(argv=None):
    ap = argparse.ArgumentParser(description="Write the step-through page of one episode folder as one HTML file.")
    ap.add_argument("episode", help="an episode folder of a run, such as <run folder>/seed000015")
    ap.add_argument("--out", help="the HTML file to write, standard output when absent")
    args = ap.parse_args(argv)
    if args.out:
        refuse_page_output(args.out, args.episode)
        print(export(args.episode, args.out, hidden=True))
        return
    with tempfile.TemporaryDirectory(prefix="step_through_") as tmp:
        sys.stdout.write(export(args.episode, Path(tmp) / "page.html", hidden=True).read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
