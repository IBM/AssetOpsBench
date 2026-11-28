# Work packages

Each page in this folder is a package of work that can be taken up from the page alone: its goal, the design it builds or the measurement it takes, the base it starts from, the files it may touch, the commands, the acceptance checks and how the work comes back. Paths and names on a page are those of the base that the page names. A designed change is described on its page under [designs](../designs/README.md), and where a package and its design page differ, the design page holds.

| Package | What it asks for | Design it implements | Base it starts from | How the work comes back |
| --- | --- | --- | --- | --- |
| [rows-without-mcp-measurement.md](rows-without-mcp-measurement.md) | how far the three rows without the CausalDiagnosis MCP get on the full environment, measured on development starts in two rounds with the same commands | none, a measurement on run lines that the grid already holds | round 1 on the commit that the maintainers send for it, round 2 on a later commit that they name | a note per round to the maintainers, outside the repository |
| [environment-item-ladder.md](environment-item-ladder.md) | the item ladder of the environment ablation: stage 1 declares the items and derives the rungs, stage 2 plays and reads them | [environment-ablation-ladder.md](../designs/environment-ablation-ladder.md) | each stage on the commit that the maintainers send for it | one pull request per stage against `main` of the fork |

Each package starts from a commit that the maintainers send, and each page says how to tell and move a clone made before the one rewrite of the history of `main`. The output of a run of episodes, its numbers, run folders and logs, enters no commit, pull request or issue.
