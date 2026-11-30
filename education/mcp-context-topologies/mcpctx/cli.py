"""Command-line entry points.

``mcpctx-report`` is the thirty-second check that an install works. It prints
the same table the notebooks build, so a reader can confirm the package is
alive before opening Jupyter:

    $ mcpctx-report
    backend: heuristic/chars-per-token=3.6
    corpus : 85 tools across 6 servers, 20,284 tokens (10.1% of a 200K window)

    topology    standing   ctx%     avg   top-1   top-5  unrecoverable
    flat          20,284  10.1%  20,284     70%   90.0%              0
    subagent         627   0.3%   5,614     62%   85.0%              5
    gateway          307   0.2%   1,767     70%   90.0%              0

``mcpctx-extract`` wraps the corpus extractor so learners can point it at their
own MCP servers without cloning the repository.
"""

from __future__ import annotations

import argparse
import sys

from .corpus import context_share, default_corpus_path, load_corpus
from .tasks import TASKS, counts
from .tokens import backend
from .topologies import build_all


def report_main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="mcpctx-report",
        description="Print the three-topology comparison for a tool corpus.",
    )
    ap.add_argument("--corpus", default=None,
                    help="path to a tool_corpus.json (default: the shipped one)")
    ap.add_argument("-k", type=int, default=5, help="gateway shortlist size")
    args = ap.parse_args(argv)

    corpus = load_corpus(args.corpus)
    print(f"backend: {backend()}")
    print(f"corpus : {corpus.n_tools} tools across {len(corpus.servers)} servers, "
          f"{corpus.tokens:,} tokens ({context_share(corpus.tokens):.1f}% of a 200K window)")
    print(f"source : {args.corpus or default_corpus_path()}")
    print(f"tasks  : {len(TASKS)} labeled ({counts()})")
    print()

    hdr = (f"{'topology':10}{'standing':>10}{'ctx%':>7}{'avg':>8}"
           f"{'top-1':>8}{'top-5':>8}{'unrecoverable':>15}")
    print(hdr)
    print("-" * len(hdr))
    for name, top in build_all(corpus, k=args.k).items():
        rs = top.run(TASKS)
        print(f"{name:10}{top.standing_tokens():>10,}"
              f"{context_share(top.standing_tokens()):>6.1f}%"
              f"{sum(r.prompt_tokens for r in rs) / len(rs):>8,.0f}"
              f"{sum(r.correct for r in rs) / len(rs):>8.0%}"
              f"{sum(r.in_topk for r in rs) / len(rs):>8.1%}"
              f"{sum(not r.recoverable for r in rs):>15}")
    print()
    print("Token columns are computed from the schemas. Accuracy is estimated with "
          "an offline\nselector whose limits notebook 02 states; its 95% bootstrap "
          "intervals overlap.")
    return 0


def extract_main(argv: list[str] | None = None) -> int:
    """Delegate to scripts/extract_corpus.py when running from a checkout."""
    try:
        from pathlib import Path
        import runpy

        script = Path(__file__).resolve().parents[1] / "scripts" / "extract_corpus.py"
        if not script.exists():
            print("mcpctx-extract needs the repository checkout, which contains "
                  "scripts/extract_corpus.py.\nClone it from "
                  "https://github.com/IBM/AssetOpsBench/tree/mcp-context-topologies/education/mcp-context-topologies",
                  file=sys.stderr)
            return 1
        sys.argv = ["extract_corpus.py"] + list(argv or sys.argv[1:])
        runpy.run_path(str(script), run_name="__main__")
        return 0
    except SystemExit as exc:  # argparse inside the script
        return int(exc.code or 0)


if __name__ == "__main__":
    raise SystemExit(report_main())
