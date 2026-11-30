# Where Did My Context Go?

### Tool-routing topologies for MCP-based coding agents

Teaching materials submitted to the **NeurIPS 2026 Education Track**.

**Repository:** https://github.com/IBM/AssetOpsBench/tree/mcp-context-topologies/education/mcp-context-topologies

Dhaval Patel (IBM T.J. Watson Research Center), Chathurangi Shyalika (University
of South Carolina), Shuxin Lin (IBM T.J. Watson Research Center), Miaomiao Feng
(Rensselaer Polytechnic Institute)

At our KDD 2026 tutorial on building industrial agents with the Model Context
Protocol, a participant asked: *"Is MCP dead?"* This resource answers that with a
measurement rather than an opinion, and uses the answer to teach three ways of
putting tools in front of a generalist coding agent.

The short version: connecting six ordinary MCP servers exposes 85 tools whose
schemas occupy **20,284 tokens, about 10% of a 200K context window, before the
user types anything**. The critics measured something real. But MCP moved to
neutral governance under the Linux Foundation, shipped a major spec revision, and
absorbed its supposed rival, all in the same period. **MCP is not dead. Flat tool
exposure is.** Learning to tell those two claims apart is the point.

---

## Quick start

Everything runs offline. No API key, no network, no database, no MCP server to
start: the 85 tool schemas ship inside the package as JSON.

```bash
git clone --branch mcp-context-topologies https://github.com/IBM/AssetOpsBench.git
cd AssetOpsBench/education/mcp-context-topologies
pip install -e ".[notebooks]"
mcpctx-report
```

`mcpctx-report` prints the three-topology comparison in about a second. If you
see the table below, the install works and every notebook will run.

```
topology    standing   ctx%     avg   top-1   top-5  unrecoverable
flat          20,284  10.1%  20,284     70%   90.0%              0
subagent         627   0.3%   5,614     62%   85.0%              5
gateway          307   0.2%   1,767     70%   90.0%              0
```

Then open the notebooks:

```bash
jupyter lab notebooks/
```

### Run in Colab, nothing to install

Each notebook installs the package itself on first run, so a Colab link is all
a learner needs:

| | Notebook | Colab |
|---|---|---|
| 01 | Measuring the tool tax | [Open](https://colab.research.google.com/github/IBM/AssetOpsBench/blob/mcp-context-topologies/education/mcp-context-topologies/notebooks/01_measuring_the_tool_tax.ipynb) |
| 02 | The baseline, measured fairly | [Open](https://colab.research.google.com/github/IBM/AssetOpsBench/blob/mcp-context-topologies/education/mcp-context-topologies/notebooks/02_baseline_flat_exposure.ipynb) |
| 03 | One sub-agent per server | [Open](https://colab.research.google.com/github/IBM/AssetOpsBench/blob/mcp-context-topologies/education/mcp-context-topologies/notebooks/03_subagent_per_server.ipynb) |
| 04 | The MCP gateway | [Open](https://colab.research.google.com/github/IBM/AssetOpsBench/blob/mcp-context-topologies/education/mcp-context-topologies/notebooks/04_mcp_gateway_routing.ipynb) |
| 05 | Choosing a topology | [Open](https://colab.research.google.com/github/IBM/AssetOpsBench/blob/mcp-context-topologies/education/mcp-context-topologies/notebooks/05_choosing_a_topology.ipynb) |

### Where the code lives

| What | Where |
|---|---|
| The package | `mcpctx/` |
| The 85-tool corpus | `mcpctx/data/tool_corpus.json` |
| Corpus extractor | `scripts/extract_corpus.py`, or `mcpctx-extract` |
| Notebooks | `notebooks/` |
| Slides and instructor notes | `slides/` |
| PDF renderings | `pdf/` |

The package imports with no third-party dependencies at all. `numpy` and
`matplotlib` are needed only by the plots in notebook 05, and come in through
the `[notebooks]` extra.

---

## The five notebooks (~2.5 hours)

| | Notebook | What you do |
|---|---|---|
| 01 | **Measuring the tool tax** | Price the deployment. Find the confusable clusters that aggregation creates. |
| 02 | **The baseline, measured fairly** | Build the harness, state the selector's limits, find read-intent-to-write-tool confusions. |
| 03 | **One sub-agent per server** | Build the obvious fix and catch it turning recoverable errors into silent ones. |
| 04 | **The MCP gateway** | Build progressive disclosure. Tune the retriever. Find a case where rephrasing made retrieval *worse*. |
| 05 | **Choosing a topology** | Bootstrap the intervals, derive a decision rule, enumerate what could invalidate all of it. |

Twenty-five graded exercises, several open-ended.

## What is measured

| Topology | Standing tokens | % of 200K | Tokens/task | Top-1 | Top-5 | Unrecoverable |
|---|---:|---:|---:|---:|---:|---:|
| Flat | 20,284 | 10.1% | 20,284 | 70% | 90.0% | 0 |
| Sub-agent per server | 627 | 0.3% | 5,614 | 62% | 85.0% | **5** |
| Gateway | 307 | 0.2% | 1,767 | 70% | 90.0% | 0 |

Token columns are **deterministic functions of the schemas** (exact BPE if you
install `tiktoken`, a stated estimator otherwise). Accuracy is **estimated** with
a stated offline selector, and its 95% bootstrap intervals overlap. The materials treat
that overlap as the finding rather than hiding it: the gateway's case rests on
cost and safety, both measured with certainty, not on a noisy accuracy delta.

## The three ideas worth keeping

1. **Tool-selection difficulty is a property of the assembled system.** Six
   well-designed servers produce six different tools that a user would describe
   as "list the sensors." No server author erred. The ambiguity was created by
   aggregation and cannot be fixed by editing any component.

2. **Classify failures by recoverability, not frequency.** Sub-agent routing
   fails silently and permanently on five tasks, two of them *easy* ones that
   both other topologies answer at rank 1. One is caused by two entirely accurate
   server cards sharing the word "asset." Aggregate metrics hide this completely.

3. **Deferring a decision often beats making it smarter.** The gateway does not
   out-think the sub-agent router. It waits until it holds the information the
   decision requires.

---

## Contents

```
pyproject.toml          pip install -e ".[notebooks]"
mcpctx/                 the package (corpus, retrieval, topologies, tokens, cli)
mcpctx/data/            the 85-tool MCP corpus, with provenance
notebooks/              five notebooks, shipped executed; _src/ holds the sources
slides/slides.html      50-slide deck, self-contained, speaker notes ('p' to toggle)
slides/lecture_notes.md instructor notes: timings, misconceptions, Q&A, rubric
pdf/                    PDF renderings of every notebook, the deck and the notes
paper/                  the two-page NeurIPS proposal and its source
scripts/                corpus extractor, notebook builder, PDF builder
figures/                generated by notebook 05
```

### Teaching from this

The deck and notes are built for a **90-minute lecture** or a **3-hour hands-on
session**; `slides/lecture_notes.md` has both timings and a cut list. Open
`slides/slides.html` in any browser, no server needed. Press `p` for speaker
notes, arrow keys or space to navigate.

### Using your own servers

```bash
mcpctx-extract --mode import \
    --package-root /path/to/AssetOpsBench/src --out my_corpus.json
# or, for any MCP server you can launch:
mcpctx-extract --mode stdio \
    --server myserver="python -m myserver" --out my_corpus.json
```

Then pass the path to `load_corpus()` and re-run every measurement on your own
deployment.

### Rebuilding

```bash
python scripts/build_notebooks.py                    # .nbpy sources -> .ipynb
cd notebooks && jupyter nbconvert --to notebook --execute --inplace 0*.ipynb
python scripts/build_pdfs.py                         # -> pdf/
cd paper && pdflatex main.tex
```

`scripts/build_pdfs.py` renders the executed notebooks, the deck (one slide per
page) and the instructor notes to PDF via headless Chromium, then concatenates
them behind a cover page.

---

## A note on honesty

Several claims here are weaker than they could have been made to look, on
purpose, and the notebooks say so where it matters:

- BM25 stands in for a language model offline. It does **not** suffer the
  attention dilution a real model does over 85 schemas, so our numbers
  **understate** the gateway's advantage. Every result is a floor.
- Flat and gateway score identically on accuracy because both rank over the same
  index with the same scorer. That is an artifact of the instrument, not a result.
- Rephrasing a failed query recovered three cases and **broke one that was
  already working**. Dropping that case would have made a tidier story.
- The server titles and one-line descriptions are ours, not upstream. They are
  part of what the sub-agent orchestrator routes on, so notebook 03's exercise 1
  has you rewrite them and watch the failure count move.
- We could find no controlled study varying MCP *server* count against
  coding-agent success. Notebook 05 asks learners to design it.

---

## Attribution and related work

Tool schemas extracted from [IBM/AssetOpsBench](https://github.com/IBM/AssetOpsBench).
All teaching materials in this repository are original and were created for the
NeurIPS 2026 Education Track.

Two of the three topologies compared here are not hypothetical: the AssetOpsBench
framework already ships a plan-execute runner over MCP and ReAct orchestrators
that delegate by agent-as-tool. This resource measures its own defaults.

- Patel, D. et al. *AssetOpsBench: A Real-World Evaluation Benchmark for
  AI-Driven Task Automation in Industrial Asset Management.* KDD 2026;
  arXiv:2506.03828, 2025
- Patel, D., Shyalika, C., Lin, S., Biswas, P. *Building Reliable Industrial
  Agents with MCP: A Hands-on AssetOpsBench Tutorial.* KDD 2026 tutorial, Jeju,
  11 August 2026 - where the "Is MCP dead?" question was asked
- Li, Y. et al. *PHMForge: Evaluating LLM Agents on Industrial Prognostics
  through MCP-Native, Algorithm-Grounded Tools.* arXiv:2604.01532, 2026 -
  finds agent failures concentrated in orchestration and tool sequencing rather
  than domain reasoning
- Ganapavarapu, G., Patel, D. *MCP-Cosmos: World Model-Augmented Agents for
  Complex Task Execution in MCP Environments.* arXiv:2605.09131, 2026 - the
  direction past routing: simulate consequences instead of selecting better

**License:** Apache-2.0 (code), CC-BY-4.0 (text, slides, notebooks).
