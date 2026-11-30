# OpenReview form fields

NeurIPS 2026 Education Track, camera-ready. Paste each block into the matching
field. Every block is regenerated from the .txt file beside this one, so those
files are the source of truth.


---

## TL;DR  (35 words)

Six MCP servers cost 20,284 tokens of tool schemas before the user types anything. Learners measure that cost and compare the three ways of routing tools: load everything, split by server, or fetch on demand.


---

## The Concept  (200 words)

A participant at our KDD 2026 tutorial asked whether the Model Context Protocol (MCP) is dead. The question was fair. Through 2025 and 2026, widely read posts argued that MCP wastes context and that agents should write code instead of calling tools.

Every MCP tool carries a JSON schema, and the client sends them all to the model on every turn. Six AssetOpsBench servers expose 85 tools whose schemas occupy 20,284 tokens, 10% of a 200K window, before the user types. Anthropic reports selection getting worse past 30 to 50 tools; GitHub measured a 2 to 5 point drop in resolution rate at 40 tools versus a curated 13.

The critics measured a real problem, then drew the wrong conclusion. Meanwhile the Linux Foundation's Agentic AI Foundation took over MCP, the protocol shipped a stateless revision, and rival A2A joined as a complementary layer. MCP is not dead. Flat tool exposure is.

Learners build three designs and measure them on 40 tasks: load every schema, split by server, or fetch on demand. Two findings hold up. Combining servers creates the ambiguity, so no single author can fix it. How often a design fails matters less than whether the agent recovers.


---

## Leveling and Prerequisite Knowledge  (199 words)

Advanced undergraduate and graduate, and directly usable by practising engineers. Not suitable pre-university.

Required: Python, and the idea that an LLM can call a tool described to it in JSON. That is the whole list. Not required: prior MCP experience, reinforcement learning, deep learning theory, or mathematics beyond counting and a bootstrap resample, explained where first used.

Deliberately excluded: model internals, attention, and training. The model is treated as a black box that selects among tool descriptions, because the concept lives at the system level, above the model. This is what keeps the prerequisite list short.

Split by level: notebooks 01 and 02 are within reach of a strong first-year undergraduate and already deliver the central insight, that ambiguity is created by aggregating well-designed components. Notebooks 03 to 05 assume comfort with evaluation design, including confidence intervals, retrieval metrics, and reasoning about threats to validity, placing them at advanced undergraduate or graduate level. The capstone, designing a controlled experiment the literature is missing, is graduate work.

Everything runs offline from a shipped JSON corpus, with no API key, network, or MCP server to start, so a session works on a student laptop or in a classroom with poor connectivity.


---

## Learning Objectives and Outcomes  (199 words)

By the end, a learner can:

Remember and understand: state why tool definitions consume context on every turn, and explain why aggregating independently well-designed MCP servers creates ambiguity that no single server author can fix.

Apply: measure the standing context cost of any MCP deployment, naming the tokenizer and separating computed quantities from estimated ones; implement all three routing topologies against a shared interface.

Analyse: distinguish recoverable from unrecoverable routing failures, and argue why a low error rate on state-changing tools is worse than a higher rate on read-only ones; identify which parts of a result are artifacts of the instrument rather than findings.

Evaluate: assess a tool retriever with a chance-corrected metric that prevents larger shortlists from flattering themselves; bootstrap confidence intervals and judge when an accuracy difference is too noisy to carry an argument; choose a topology for a stated deployment, name the evidence that would change that choice, and recognise when the correct answer is to build no routing at all.

Create: extract a corpus from their own MCP servers, reproduce every measurement on it, and write a defensible recommendation for their team. The capstone asks learners to design the controlled experiment the literature is missing.


---

## Teaching Materials Summary  (190 words)

All artifacts are original, created for this track, and run offline.

Five Jupyter notebooks (about 2.5 hours), shipped executed, rendered to PDF, and each opening in Colab with one click: (1) price the deployment and uncover its confusable tool clusters; (2) build the harness, state the offline selector's limits, and surface read-intent-to-write-tool confusions; (3) build sub-agent routing and catch it converting recoverable errors into silent ones; (4) build the gateway, tune the retriever, and report a case where rephrasing made retrieval worse; (5) bootstrap intervals, derive a decision rule, enumerate six threats to validity.

Twenty-five graded exercises, several open-ended, including a capstone asking learners to design a controlled experiment the literature is missing.

A 50-slide lecture deck as one self-contained HTML file, with speaker notes and inline-SVG diagrams, plus a PDF rendering.

Instructor notes of about 5,000 words: objectives mapped to notebooks, 90-minute and 3-hour timing plans, per-section misconceptions, twelve anticipated questions with answers, and a grading rubric.

A pip-installable package (mcpctx) carrying the 85-tool corpus as package data, plus the extractor. The mcpctx-report command prints the comparison table in a second, which verifies any install.

Everything is at https://github.com/IBM/AssetOpsBench/tree/mcp-context-topologies/education/mcp-context-topologies


---

## Materials link

https://github.com/IBM/AssetOpsBench/tree/mcp-context-topologies/education/mcp-context-topologies

## PDF to upload

`paper/main.pdf` (2 pages, NeurIPS 2026 Education Track style, no Type 3 fonts).
Teaching materials as a single PDF: `pdf/teaching_materials.pdf` (105 pages).
