# Instructor notes

## Where Did My Context Go? Tool-Routing Topologies for MCP-Based Agents

NeurIPS 2026 Education Track. Companion to `slides/slides.html` (50 slides) and the
five notebooks in `notebooks/`.

---

## 1. What this session is, and what it is not

The session teaches measurement through an architecture question. It compares
three ways to expose MCP tools to a generalist coding agent: flat exposure, one
sub-agent per server, and a gateway with dynamic tool routing. Learners practise
pricing a design decision and separating the numbers they computed from the
numbers they estimated.

Everything in the deck is reproducible offline. The corpus is 85 MCP tool schemas
extracted verbatim from six AssetOpsBench servers and shipped as JSON. No network,
no API key, no running MCP server, no database. One optional cell in notebook 05
calls a real model, and nothing else depends on it.

Learners will not leave knowing how to author an MCP server, so say that in the
first two minutes. The session is not a benchmark paper either. Forty tasks with
one annotator cannot settle an accuracy question, and the lecture says so rather
than hoping nobody notices.

---

## 2. Prerequisites, stated honestly

Required: Python at the level of reading a dataclass and a comprehension, and the
idea of LLM tool calling, that a model is shown tool names, descriptions and JSON
schemas and emits a structured call. The lecture depends on that one mechanism and
nothing more.

Not required, and worth announcing: no reinforcement learning, nothing here is
trained; no deep mathematics, the heaviest formula is BM25 and you can follow every
conclusion without reading it; no prior MCP experience; and no knowledge of
industrial maintenance, since the domain vocabulary is scenery and the slides
define the terms that matter.

Learners who have connected two or more MCP servers to a client recognise the
problem immediately, and that is the only background that really helps. Ask for a
show of hands at the start. If it is under a quarter of the room, spend an
extra two minutes on slide 6 making the setup concrete.

---

## 3. Learning objectives

Written as outcomes you could actually assess. Each maps to one notebook.

**Notebook 01, measuring the tool tax.** Learners will be able to:

1. Compute the standing token cost of an arbitrary set of MCP tool schemas and
   express it as a percentage of a named context window.
2. Name the tokenizer backend behind any token figure they report, and explain why
   a reader cannot reproduce a figure whose method nobody stated.
3. Identify which server dominates a corpus's cost and propose the smallest
   intervention that would cut it, before proposing an architectural change.
4. Point at one cluster in the corpus and explain why connecting independently
   well-designed servers creates an ambiguity that no single server author can
   remove.
5. Place a given deployment relative to the published thresholds (roughly 30 to 50
   tools; GitHub's curated 13 versus full 40).

**Notebook 02, the baseline measured fairly.** Learners will be able to:

6. Build an evaluation harness with an explicitly stated selector, and justify the
   proxy by naming where it holds and where it breaks.
7. Report accuracy broken out by a stratification that isolates a named cause of
   failure, rather than a single aggregate.
8. Sort observed failures by whether the agent can recover and by what the wrong
   tool does, then argue why a low error rate on state-changing tools is worse
   than a high one on read-only tools.
9. Write acceptance criteria for a replacement architecture before building it.

**Notebook 03, one sub-agent per server.** Learners will be able to:

10. Compute the standing cost of hierarchical server routing and state the saving
    against flat exposure.
11. Detect unrecoverable failures in a routing architecture and explain the
    mechanism, which is that the orchestrator picks a server from compressed card
    text and cannot revisit the choice.
12. Quantify the compression ratio between a server card and its expanded schemas,
    and connect that ratio to routing error.
13. Enumerate the effects their simulation does not model and state the direction
    of bias each one introduces.

**Notebook 04, the MCP gateway.** Learners will be able to:

14. Describe the three meta-tools of a gateway and show its standing cost is
    constant in the number of connected servers.
15. Tune a retriever's shortlist size and explain the recall against token
    trade-off, including why raw hit@k rewards larger shortlists for free.
16. Distinguish an artifact of their measurement instrument from a property of the
    architecture, using the flat and gateway accuracy tie as the worked example.
17. Name the three costs a gateway adds: latency, a component to keep synchronized,
    and a trust chokepoint.

**Notebook 05, choosing a topology.** Learners will be able to:

18. Produce a side-by-side comparison with bootstrap confidence intervals, and say
    which of their numbers are computed under a named token backend and which are
    sampled.
19. Apply a decision rule keyed to deployment properties, including recognising the
    case where the correct answer is to build nothing.
20. Enumerate threats to validity with an effect direction and a remedy for each.
21. Explain to a colleague in five minutes, without slides, why connecting a
    well-designed MCP server can make their agent worse.

---

## 4. Timing

### 90-minute lecture (no hands-on)

| time | slides | content |
|---|---|---|
| 0:00 to 0:05 | 1 to 4 | The question, the thesis, the roadmap |
| 0:05 to 0:25 | 5 to 14 | Part 1: measure. Includes pause-and-predict 1 |
| 0:25 to 0:42 | 15 to 22 | Part 2: the baseline, measured fairly |
| 0:42 to 0:57 | 23 to 31 | Part 3: sub-agent per server. Pause-and-predict 2 |
| 0:57 to 1:17 | 32 to 41 | Part 4: the gateway. Pause-and-predict 3 |
| 1:17 to 1:30 | 42 to 50 | Part 5: choose, takeaways, where this goes next, references |

Budget two minutes per content slide and thirty seconds per divider. The three
predict slides need about ninety seconds each including taking answers. Do not cut
them for time. They are the only points where the audience commits to a position it
can be wrong about, and the reveal lands harder when the room has guessed wrong.

### 3-hour workshop (lecture plus hands-on)

| time | content |
|---|---|
| 0:00 to 0:10 | Slides 1 to 4, plus environment check |
| 0:10 to 0:30 | Part 1 lecture, slides 5 to 14 |
| 0:30 to 0:50 | Hands-on notebook 01, exercises 1 and 4 |
| 0:50 to 1:05 | Part 2 lecture, slides 15 to 22 |
| 1:05 to 1:25 | Hands-on notebook 02, exercises 2 and 4 |
| 1:25 to 1:35 | Break |
| 1:35 to 1:50 | Part 3 lecture, slides 23 to 31 |
| 1:50 to 2:10 | Hands-on notebook 03, exercise 1 or 2 |
| 2:10 to 2:30 | Part 4 lecture, slides 32 to 41 |
| 2:30 to 2:50 | Hands-on notebook 04, exercise 1 or 3 |
| 2:50 to 3:00 | Part 5, capstone briefing, close |

The three-hour version is not the 90-minute version with more talking. It is the
same lecture with four hands-on blocks inserted, and shorter lecture segments,
because the exercises carry material the slides otherwise have to assert.

### Cut list for the short version

If you fall behind, cut in this order. Each item survives elsewhere in the deck.

1. **Slide 43**, the three-panel bar chart. It restates slide 36 in pictures.
2. **Slide 38**, the k sweep. Keep the chance-correction caveat if you can. The
   tuning curve is a notebook exercise, not a lecture necessity.
3. **Slide 10**, calibration against the Anthropic and Cloudflare figures. Useful
   for credibility, not load-bearing.
4. **Slide 41**, the three costs a gateway adds. Compress to one spoken sentence
   over slide 40: latency, an index to keep in sync, a trust chokepoint.
5. **Slide 20**, what flat exposure buys and what it costs. Say the two sentences
   over slide 19.
6. **Slide 4**, what you leave with. The takeaways slide covers it.
7. **Slide 48**, the MCP-Cosmos world-model direction. It is a coda rather than an
   argument, and it costs nothing to replace with one spoken sentence between the
   takeaways and the references.

Do not cut: the predict slides, slide 12 (why connecting servers creates
ambiguity), slide 29 (task 2), slide 37 (the accuracy artifact), slide 44
(confidence intervals). Those four carry the
argument, and slides 37 and 44 are why this belongs at a research venue rather
than in a vendor deck.

---

## 5. Section-by-section teaching guide

Each section below gives what to say, the misconception to pre-empt, and the
question to put to the room.

### Part 1: measure it first (slides 5 to 14)

**What to say.** Open by refusing to answer "is MCP dead?" and asking instead what
would have to be true for the answer to be yes. Then count. Eighty-five tools,
20,284 tokens, 10.1 percent of a 200K window, paid every turn. Name the tokenizer in
the same breath as the number, every time, so the habit transfers. Show that one
server, `tsfm`, is 54 percent of the bill, and that the cheapest fix is often
disconnecting it rather than building anything. Only then introduce the problem
tokens do not show: six tools that all mean "list the sensors", across three
servers, none of whose authors did anything wrong.

Say on slide 6 where the corpus comes from and, more importantly, that this is not
a hypothetical comparison. The 85 tools are extracted from the six MCP servers in
AssetOpsBench (arXiv:2506.03828, KDD 2026 Datasets and Benchmarks Track), and that
same framework already ships two of the three topologies the lecture compares: a
plan-execute runner over MCP, and ReAct orchestrators, the Claude Agent and OpenAI
Agent runners, that delegate through agent-as-tool. Say this out loud in part 1 and
again on slide 23, because it changes how the criticism in part 3 is heard. We
measure our own production defaults here.

Keep the attribution precise if someone asks. The two shipped patterns belong to
the AssetOpsBench *framework*. The "is MCP dead?" question on slide 2 came from the
floor at the KDD 2026 hands-on tutorial, whose published outline covers MCP
architecture, industrial MCP servers, a grounded work-order agent built with
Stirrup, and evaluation with a leaderboard. Do not claim the tutorial syllabus
covers agent-as-tool or plan-execute by name; it does not.

**The misconception to pre-empt.** That tool bloat is a token problem, and a large
enough context window makes it disappear. The confusable-cluster material exists to
break that belief, and slide 11 asks the framing question. Suppose context were
free. Would flat exposure then be fine? No, because a bigger window does nothing
about six tools that mean the same thing. A learner who leaves believing a
10M-token window solves this has taken in only the token half.

**The question to ask.** After slide 6: "How many MCP servers are connected to your
editor right now?" After slide 11, read the six sensor tool names aloud and ask
which one answers "what sensors are on Chiller 6?" You will get genuine
disagreement from experienced engineers who can see all six names and descriptions
at once. The audience produces that disagreement itself, which convinces a room
better than any accuracy number we could quote.

### Part 2: the baseline, measured fairly (slides 15 to 22)

**What to say.** Spend the first two slides arguing *for* flat exposure. It hides
nothing, the correct answer is always in the pool, and no upstream decision can
exclude it. Then introduce BM25 and be scrupulous: it is a proxy for the model's
attention, it shares the failure mode we are teaching, it has no world knowledge,
and crucially it is not hurt by irrelevant tools the way a model is. That last
property means every number in this lecture understates flat exposure's
disadvantage. Finish by writing the acceptance criteria on the board, before
anyone in the room has a favourite.

**The misconception to pre-empt.** That an aggregate accuracy number summarises an
agent's tool-selection behaviour. Tasks 29 and 31 break it. Both name the same
technician in the same vocabulary, one asks for a read and one for a write, and
the baseline confuses them in both directions. This happens twice in forty tasks.
Task 16 asks to *find* a model and selects `tsfm.update_model`, and task 29 asks
what a technician is assigned to and selects `wo.assign_technician`. Two
read-only requests, two
state-changing tools. Repeat the 2 percent versus 20 percent formulation on slide 21.

The supporting evidence on slide 22 is worth stating carefully, because it is the
closest thing the lecture has to independent confirmation of its central claim.
PHMForge (arXiv:2604.01532) evaluates LLM agents over 39 MCP-native prognostics
tools across 99 expert-authored scenarios and 8 asset categories. Its best
configuration reaches 80.8 percent pass@1, and the failures concentrate in
orchestration and tool sequencing rather than in domain reasoning. A different
corpus and a different task set produced the lecture's thesis again. Agents break
at the routing layer and not in the domain reasoning. Keep a second
PHMForge result in your pocket for the gateway section, because someone always
asks whether retrieval could replace the tools outright: swapping direct tool
execution for text-RAG over the same material collapsed remaining-useful-life
performance from 100 percent to 20 percent on battery diagnostics. Retrieval
finds a tool and does not replace calling one, and the gateway works because it
keeps those two steps separate.

**The question to ask.** "You are told a router has 95 percent accuracy. What one
follow-up question decides whether you would ship it?" Steer toward: which 5
percent, and what do those tools do.

### Part 3: one sub-agent per server (slides 23 to 31)

**What to say.** Be sincere about the appeal. Context isolation is real, the saving
is roughly 97 percent on standing cost (627 tokens against 20,284), and the design
maps onto how the servers are already organised. Slide 23 now says the sincerity
out loud: this topology is the agent-as-tool delegation the AssetOpsBench framework
(arXiv:2506.03828) already runs in production through its Claude Agent and OpenAI
Agent ReAct orchestrators. The section that follows breaks the authors' own
default. Name that, because the room hears a criticism of your own shipped system
differently from one aimed at a competitor's. Then run it and reveal the fourth
column: five of forty tasks routed to a server that does not contain the answer,
failing silently, with no error and no empty result.

Land on **task 2**, "List every asset registered at site MAIN." An easy task. Flat
answers it correctly at rank 1; so does the gateway. The orchestrator routes it to
`utilities` because that server's card honestly mentions "asset classes" and the
request says "asset", and the sub-agent it spawns has never heard of
`iot.asset_ids`. Nobody wrote a bad description: the utilities card is accurate, the
iot card is accurate, and the request is clear. The routing layer manufactured a
failure out of three correct things. One task carries the argument here, and it
carries it better than any example that depends on bad writing, because no edit
fixes it.

State the general finding precisely, because the sloppy version is easy to say and
wrong. On four of the five failures, both other topologies answer correctly at rank
1. On task 8 none of the three gets rank 1, but flat and the gateway both surface
the gold tool in their top 5, so both can recover; the sub-agent cannot. Sub-agent
routing loses a little accuracy and every chance to correct the mistake.

Close with the compression table. The `tsfm` card compresses 41 tools by 51 times,
so the orchestrator decides from a summary that cannot hold what the decision
needs.

**The misconception to pre-empt.** That better card text would fix it. It would
not. A card that fits in a sentence cannot hold the distinctions the choice turns
on, which is a limit on information rather than on writing. Exercise 1 in notebook
03 makes learners enrich the cards until the unrecoverable failures disappear, at
which point they notice they have rebuilt flat exposure with extra steps. Learners
feel the trade-off there instead of taking our word for it, so mention the exercise
even if you are not running the hands-on version.

Two challenges to expect on the compression table, both worth welcoming.

*"Your worst ratio is `tsfm`, but three of the five failures routed to `utilities`,
which has the best ratio at 8x."* Correct, and it sharpens the claim. The defect is
not that a card is too short to describe its own server. A card is a summary, so
it can match a request its server cannot serve, and the orchestrator cannot tell
the difference before it chooses. Even `utilities`, whose card compresses least,
drew three of the five failures.

*"Then isn't the whole result just an artifact of how you wrote six sentences?"* In
a sense yes, and that is the finding rather than a hole in it. See the last question
in section 6, which is the one to reach for here.

**The question to ask.** Before revealing the five failures: "Where would you expect
them to be concentrated?" Almost everyone says the hard tier. Not one of the five
is hard and three are easy, which inverts the prediction exactly. Card text
generates these failures and tool ambiguity does not, so the difficulty tiers,
built to probe tool ambiguity, carry no signal about them. Name that hazard for
the room. A stratification can miss the real cause of failure, and evaluation
designs run into this everywhere.

### Part 4: the gateway (slides 32 to 41)

**What to say.** The gateway avoids both costs rather than splitting them. The
agent never sees domain tools at startup. It sees `search_tools`, `describe_tool`
and `call_tool`, and it fetches the rest on demand. Standing cost is 307 tokens
and does not grow when you connect more servers, which neither alternative can
say. Then run the comparison and refuse to celebrate the accuracy tie. Both
topologies rank over the same index with the same scorer, so of course they
agree. What the harness cannot model is attention dilution, the effect
GitHub measured at 2 to 5 points and Anthropic measured much larger, with Opus 4
going from 49 to 74 percent once tools loaded on demand. Equal accuracy at one
eleventh the cost sets a floor on the gateway's benefit.

**The misconception to pre-empt.** That the gateway removes the risk. It relocates
it. The retriever is now on the critical path, and within a single call a retrieval
miss is as fatal as a mis-routed sub-agent. A gateway miss still leaves the whole
catalog reachable. The agent can search again, and rephrasing turns three of the
gateway's four misses into hits. Show the fourth rephrasing, which took a query
that had already hit and broke it. The agent can retry and may still fail, and
sub-agent routing cannot retry at all.

**The question to ask.** "At what value of k does the gateway become flat
exposure?" The answer, k equals 85, is on the slide, and it shows that the two
designs sit at opposite ends of one dial rather than being rival philosophies.
Follow
up with: "So why does hit@85 equal 100 percent not impress you?" That gets you to
chance correction without lecturing about it.

### Part 5: choose and defend (slides 42 to 50)

**What to say.** Put all three side by side, then undercut the accuracy comparison
with bootstrap intervals that overlap heavily. Say plainly that forty tasks cannot
separate these architectures on accuracy, and that quoting a bare percentage
difference here is overclaiming. Then explain why the argument holds anyway. The
gateway's case rests on standing cost, 66x lower and a deterministic function of
the schemas under a stated token backend, and on unrecoverable failures, zero
against five by construction. Finish with the decision rule and the row that says
do nothing.

**The misconception to pre-empt.** That the gateway is the answer. It is the answer
for *this* deployment. Below roughly 15 tools the correct choice is flat exposure
and no infrastructure at all, and a team with no capacity to run a retrieval index
should choose sub-agent routing despite its failure mode, with writes gated behind
explicit confirmation. A team with no capacity to run an index cannot follow
advice that assumes one.

Slide 48 sits after the takeaways as a coda rather than a fourth recommendation.
All three topologies choose a tool, and they differ only in when the agent commits
to what it can see. Choosing has a ceiling, because the right tool can still
perform the wrong action. MCP-Cosmos (arXiv:2605.09131)
augments MCP agents with a generative world model so candidate action sequences can
be simulated before any of them execute, with a Bring Your Own World Model strategy
that makes the simulator pluggable and an Execution Quality metric that scores what
the agent did rather than only whether the final answer matched. Present it as an
open direction and nothing more. We did not measure it on this corpus, a world
model can itself be wrong, and a simulator that errs in the same direction as the
agent helps nobody. If you are short on time this is the first slide to cut.

**The question to ask.** "What would you change on Monday?" Take three answers. The
common ones, disconnect the heavy server, turn on read-only mode, and count your
tokens before arguing about architecture, are all correct, and hearing them from
the audience closes the loop better than a summary slide.

---

## 6. Questions you will be asked

**Is MCP dead?**
No, and the question conflates two claims. Flat tool exposure is what stopped
scaling, and that is what the critics measured. The protocol moved to neutral
governance under the Agentic AI Foundation in December 2025, shipped a stateless
revision in July 2026, and absorbed a routing layer rather than being replaced by
one. Tool search, Code Mode and dynamic tool selection are all built on MCP. The
interesting version of the question asks what the critics measured and whether
their conclusion follows. Their measurement held up. Their conclusion did not
follow from it.

**Why not just use CLI tools instead of MCP?**
For a single machine you control, often you should, and this is the strongest form
of the criticism. The CLI argument wins when the agent has shell access, the tools
are installed, and discovery is cheap because `--help` exists. It loses on three
things. Discovery does not compose. No uniform way exists to enumerate what a
machine can do, so you describe the CLI surface in the prompt and pay the same tax
under a different name. MCP carries typed schemas and annotations such
as `readOnlyHint` and `destructiveHint`, which is what makes the blast-radius
analysis in part 2 possible at all. And remote, multi-tenant services are not CLIs.
The honest answer is that these topologies apply to any tool-exposure mechanism. If
you expose 85 CLI commands flatly, you have the same problem with worse types.

**Why BM25 and not embeddings?**
Because you can see why BM25 failed. Every decision decomposes into per-term
contributions you can print, which is how slide 39 can say precisely that the user
wrote "channels" and the schema wrote "fields". An embedding retriever would score
a few points better on this corpus and teach less. In production, use embeddings or
hybrid retrieval. The second reason is that BM25 shares the failure mode we are
teaching: when many tools use the same vocabulary, lexical overlap stops
discriminating, a mechanical analogue of what happens to a model's attention. We
chose this proxy for its failure mode rather than for its quality.

**Isn't the gateway just RAG for tools?**
Structurally, yes, and that is a useful thing to notice rather than a debunking.
The retrieval machinery is the same, and the RAG-MCP and ScaleMCP papers make the
analogy explicit. Two things differ. The corpus is small and under version control:
85 documents that change when someone deploys a server, not millions that change
when the world does, which makes synchronization a deployment problem rather than a
data-engineering one. And a miss in document RAG degrades an answer, while a miss in
tool RAG selects a different action, possibly a state-changing one. That
asymmetry is why recovery matters more here than it does in document retrieval.

**Does this apply to non-coding agents?**
The token arithmetic applies to anything that puts tool definitions in a context
window, which is every current tool-calling agent. The confusable-cluster result
applies to any system that aggregates independently authored capability providers:
plugin marketplaces, enterprise API catalogues, multi-vendor agent frameworks. What
we have not shown is that the numbers transfer. This is one corpus in one domain,
and slide 46 lists that as a threat to validity. Expect the same shape in your own
deployment, then measure the magnitude again.

**Doesn't a bigger context window solve this?**
It solves the token half and not the selection half. That is exactly what slide 11
is for. GitHub's result is the cleanest evidence: their measurement varied tool
count with everything else held fixed, and going from 13 to 40 tools cost 2 to 5
points of resolution rate on models with large windows. The mechanism is attention
dilution and instruction-following degradation, not running out of room. A bigger
window also hides the cost, because nothing forces you to notice it any more.

**Doesn't prompt caching make the standing cost free?**
It makes it cheap, not free, and the qualifier matters in three ways. Cached tokens
are still billed, typically at a reduced rate, and they still occupy the window, so
the crowding effect is untouched. Caches invalidate when the tool set changes,
which is exactly when a team is iterating. And caching does nothing at all for
selection accuracy, which is the half of the problem that survives infinite
context. Caching is a real optimisation and it is orthogonal to everything in this
lecture. If someone asks this, they have understood the token argument well, so
push them onto the selection argument.

**Why not code execution, as in Code Mode?**
Often you should, and it is the strongest alternative to the gateway. Anthropic's
write-up takes a Drive to Salesforce workflow from 150,000 tokens to 2,000, and
Cloudflare collapses 2,500 endpoints from 1.17 million tokens to about a thousand,
both by having the model write code against an API rather than reading tool
definitions. Code Mode shares the important thing with the gateway. Neither one
loads definitions up front. It needs a sandbox and a runtime, its errors
surface as exceptions rather than as bad tool choices, which is often better, and it
moves the security question from tool metadata to arbitrary code. It is a legitimate
fourth topology, and the honest reason it is not in this lecture is that we did not
measure it on this corpus. Say that rather than inventing a reason.

**Is this just your own benchmark marking its own homework?**
Partly, and the honest answer separates the parts. The corpus is ours: 85 schemas
extracted from the six AssetOpsBench MCP servers, and two of the three topologies
compared are patterns the AssetOpsBench framework already ships, so we are grading
our own defaults rather than a competitor's. Say that first, before anyone has to
dig it out of a footnote.

What that does not contaminate is the mechanism. The failure modes reported here
are mechanical properties of the schemas, not judgments anyone made. Standing cost
is a deterministic function of the schema text under a named tokenizer, and it
reproduces exactly on any machine. The five unrecoverable failures are structural:
a sub-agent either can or cannot see the gold tool, and that is fixed by the routing
decision, not by an opinion about whether an answer was good. The confusable
clusters are visible by inspection, and slide 11 hands the audience six real tool
names and lets them disagree about which one applies, which is a demonstration the
room performs rather than a number we assert. None of these require you to trust
our annotation.

The external literature reports the same effects independently and on corpora we
did not build. GitHub measured 2 to 5 points of resolution rate lost going from 13
tools to 40. Anthropic reports selection degrading above 30 to 50 tools and Opus 4
going from 49 to 74 percent with on-demand tool loading. LiveMCPBench, MCP-Universe
and MCP-Bench all measure selection failure at scale on other tool sets. Our own
PHMForge result belongs in the same list only with the caveat that it is also ours:
it finds failures concentrating in orchestration rather than domain reasoning, on a
different corpus and task set, which is corroboration within the group rather than
from outside it. Say so.

And the whole thing is falsifiable by the learner in an afternoon. Notebook 05's
capstone is exactly this: point `scripts/extract_corpus.py` at MCP servers you use,
re-run notebooks 01 and 04, and see whether the shape holds on a corpus we have
never seen. If the sub-agent topology has zero unrecoverable failures on your
servers, that is a real result and the notebook will print it. You can re-run this
against your own servers with the shipped extractor, which is more than most
benchmarks let you do. What we do ask you not to believe
is the accuracy comparison, and slide 44 says why: forty tasks with one annotator
cannot separate these architectures on accuracy, and we do not claim they can.

**Forty tasks is not many. Why should I believe any of this?**
You should not believe the accuracy comparison, and slide 44 says so with intervals
that overlap heavily. Believe the part that is computed rather than sampled.
Standing cost is a deterministic function of a known set of schemas under a named
token backend, so it reproduces exactly on any machine running the same backend: the
3.6-chars-per-token estimator by default, exact BPE if `tiktoken` is installed.
Swapping the backend moves the absolute counts a few percent and leaves the ratios
between topologies alone. The unrecoverable failure count is structural: a sub-agent
either can or cannot see the gold tool, and that is fixed by the routing decision,
not by a noisy metric. We make the headline claims about cost and safety because
forty tasks support those two and cannot support an accuracy ranking.

**Who owns the gateway, and doesn't it become a single point of failure?**
Yes, and it is worse than availability. Every call now flows through one component
that indexes tool descriptions, which are attacker-controlled text. Tool poisoning,
malicious instructions hidden in tool metadata, is a live finding against most major
clients, and the MCP security survey maps the threat surface across the server
lifecycle. Exercise 4 in notebook 04 has learners build a tool stuffed to be
retrieved for everything, measure the degradation, then propose two defenses and say
which they would ship. Treat the gateway as security-relevant infrastructure.

**Do the three round trips make the gateway slower in practice?**
Yes, on short tasks, and that is a real reason to choose differently. For a single
question answered and exited, you pay three round trips to save 18,000 tokens you
would have paid once. The advantage grows with conversation length, because standing
cost is what gets re-sent every turn. Notebook 04 has the overhead-by-task-length
table.

**Why did your own corpus descriptions change the results, and doesn't that make the
finding fragile?**
Yes, and be direct about this rather than defensive, because it is the most
interesting question in the set. An early version of this corpus described the
`utilities` server as "Time, units, and small helper conversions", which did not
describe its actual tools: reference catalogs of sensor types, asset classes and
failure modes. Correcting that one sentence to be accurate changed the sub-agent
topology's unrecoverable failure count from four to five, moved its top-1 from 65 to
62 percent, and swapped which tasks failed. Flat exposure and the gateway did not
move at all, because neither routes on server cards.

That asymmetry is itself the finding. The sub-agent topology's accuracy depends on
a one-line summary somebody wrote by hand, so an edit that touches no code, no
schema and no tool can change it. Flat exposure and the gateway rank over the tool
schemas themselves, so the same edit is invisible to them. No test covers that
prose and no reviewer owns it, yet the architecture's safety rests on it, which is
what the recovery argument is about. Note the direction the correction moved
things. A *more* honest description made the topology *worse*, because an accurate
card attracts requests the server cannot serve.

The learners exploit this directly. Exercise 1 in notebook 03 has them rewrite the
cards to drive the unrecoverable failures to zero, and they can. Ask what that
costs. By the time the cards carry enough detail to route reliably, they have grown
into the tool schemas, and the topology is flat exposure with an extra round
trip. If someone pushes further and asks whether you tuned the corpus to get
this result, the honest answer is that the correction was made because the old
description was wrong, the numbers were re-run afterwards rather than before, and
the direction it moved was against the argument's convenience, not for it.

---

## 7. When the live-LLM cell fails, or there is no API key

Notebook 05, step 5, is the only cell that needs an API key, and it fails
gracefully: `llm_selector_factory()` returns `None` if `anthropic` is missing or
`ANTHROPIC_API_KEY` is unset, and the cell prints what the comparison would have
tested instead of raising.

Plan for it failing. In a room of thirty, some will have no key, some a key with no
credit, and at least one a proxy that blocks the API. Do not make the session depend
on any of them succeeding.

If you are demonstrating live and the call fails:

1. Say what the cell would have shown: flat exposure asks the model to choose among
   85 tools, the gateway among five retrieved candidates, and BM25 is indifferent to
   that difference where a model is not.
2. Substitute the published numbers from slide 37. Anthropic reports Opus 4 going
   from 49 to 74 percent with tool search enabled and definition tokens cut by more
   than 85 percent; GitHub reports 2 to 5 points of resolution rate. Those are the
   effect sizes the live cell probes.
3. Make the teaching point. The cell checks the one assumption the analysis rests
   on, and we built every other result to run without it. We chose that on
   purpose.

If you want the comparison to work reliably, run it yourself beforehand on the eight
hard tasks, save the output, and label it as a pre-recorded run. Passing a cached
result off as live is exactly what this lecture spends ninety minutes arguing
against.

Two failures that look like key problems but are not. A rate limit raises rather
than returning `None`, so wrap a live demonstration in a try block. And the model
sometimes returns tool names with bullets or trailing punctuation; the notebook's
parser strips those, but a different model may format differently and silently fall
back to the candidate list. If accuracy comes back suspiciously equal to the BM25
baseline, suspect the parser before you believe the result.

---

## 8. Assessment: capstone rubric

The capstone is notebook 05, exercise 1: point `scripts/extract_corpus.py` at MCP
servers the learner actually uses, reproduce the notebook 01 cost table and the
notebook 05 comparison, and write a one-page recommendation to their team. Allow 45
minutes, or set it as homework.

Score out of 20, four criteria at five points each.

**Measurement (5).**
5: reports standing cost, per-task cost and context share for a real corpus, names
the tokenizer backend, and states corpus size and provenance.
3: correct numbers, but tokenizer not named or share reported without saying share
of what.
1: numbers copied from the lecture corpus rather than measured.

**Diagnosis (5).**
5: identifies where cost concentrates, checks whether the boring fix (disconnect a
server, enable read-only mode) would suffice, and finds a confusable cluster in
their own corpus with an explanation of why no server author caused it.
3: identifies concentration but proposes an architecture without testing the cheap
fix first.
1: asserts a gateway is needed without evidence from their own deployment.

**Recommendation (5).**
5: picks one topology and ties the choice to named deployment properties (tool
count, server count, conversation length, write tools, capacity to run an index),
and states the cost of getting there.
3: reasons that are generic rather than specific to the deployment.
1: picks the topology the lecture picked, with no deployment-specific reasoning.

**Intellectual honesty (5).** This is the criterion that distinguishes a good
submission, so weight your feedback here.
5: states what evidence would change the recommendation, distinguishes computed
numbers from estimated ones, and names at least one threat to validity in their own
measurement with a direction of bias.
3: acknowledges uncertainty in general terms without saying which numbers are
uncertain or in which direction.
1: presents estimates as measurements, or presents an accuracy difference without
an interval.

A submission that correctly recommends flat exposure for a small deployment should
score full marks. Say so in the brief, or you will get gateways recommended for
eight-tool agents.

---

## 9. Common pitfalls in the hands-on portion

**Token counts differ between learners.** Expected, and a teaching opportunity.
Learners with `tiktoken` get exact BPE counts; those without get the 3.6
characters-per-token heuristic. Totals differ by a few percent; ratios do not. Put
both on the board and ask which conclusion moved. None will.

**Someone edits the corpus and breaks the task labels.** The 40 tasks reference gold
tools by qualified name. A learner who drops the `tsfm` server for the cheapest-win
exercise leaves every `tsfm` task with an unreachable gold tool, and accuracy
collapses confusingly. Warn before exercise 4 in notebook 01 and tell them to filter
`TASKS` to the servers that remain.

**Working directory.** Every notebook starts with
`sys.path.insert(0, str(Path.cwd().parent))`, so opening them from the repository
root rather than from `notebooks/` gives an import error on the first cell. This is
the most common setup failure by a wide margin.

**`baseline.json` is written by notebook 02 and read by notebook 03.** Skipping
notebook 02 hits a missing-file branch. The code handles it, but the comparison
against the acceptance criteria is then vacuous.

**Tuning on the test set.** In exercise 2 of notebook 04, learners sweep BM25's `k1`
and `b` and report the best hit@5, almost always without noticing they have tuned on
their evaluation set. Do not correct this in advance. Let them do it, then ask what
they should have done and what it would have cost with only 40 tasks. The answer
is that a held-out split of 40 items tells you almost nothing and the real fix is
more data, and that answer is worth more than the tuning result.

**Matplotlib in headless environments.** Notebook 05 sets `matplotlib.use("Agg")`
before importing pyplot. If pyplot was already imported in that kernel the backend
switch is a no-op and the figure may not render. Restarting the kernel fixes it.

**The room gets stuck on the domain.** Someone will ask what BPFO means. It is a
bearing fault frequency, and all the lecture needs is that computing it is
unambiguous and exactly one tool does it. Answer in one sentence and move on.

**Time.** Every hands-on block runs long. The exercises are written to be
open-ended on purpose, and learners will keep going. Give a two-minute warning, and
have one designated "if you only do one thing" exercise per block: notebook 01
exercise 4, notebook 02 exercise 2, notebook 03 exercise 1, notebook 04 exercise 1.

---

## 10. Materials checklist

- `slides/slides.html`, single file, any browser, no network. Arrow keys or space to
  advance, `p` toggles presenter notes, `f` toggles fullscreen.
- `notebooks/` with the five notebooks and `assets/tool_corpus.json`.
- `mcpctx/` installed or importable from the repository root.
- Optional: `tiktoken` for exact token counts, `anthropic` plus an API key for the
  one live cell in notebook 05.
- A whiteboard. Three teaching moves in this guide depend on writing audience
  predictions where the room can see them.

---

## 11. Further reading, our own work

The submission is single-blind, so these are cited by name. Slide 49 lists them in
their own column, ahead of the external references, and you should say out loud
that the first column is ours rather than let anyone discover it afterwards. Each
one supplies a specific thing to the lecture, so introduce them by what they do
rather than as a reading list.

1. Patel, D. et al. AssetOpsBench: Benchmarking AI Agents for Industrial Asset
   Operations. KDD 2026 (Datasets & Benchmarks Track); arXiv:2506.03828.

   Where the 85-tool corpus comes from, and the reason the comparison is not
   hypothetical. The framework already ships two of the three topologies in this
   deck: a plan-execute runner over MCP, and ReAct orchestrators (Claude Agent,
   OpenAI Agent) that delegate through agent-as-tool. Cited on slides 6 and 23.

2. Patel, D., Shyalika, C., Lin, S., Biswas, P. Building Reliable Industrial Agents
   with MCP: A Hands-on AssetOpsBench Tutorial for AI-Driven Operations. KDD 2026
   hands-on tutorial, Jeju, Korea, 11 August 2026.

   Where "is MCP dead?" was asked from the floor, which is where slide 2 starts.
   Attribute the question to the tutorial and the two shipped patterns to the
   framework above. The tutorial's published outline covers MCP architecture,
   industrial MCP servers, a grounded work-order agent built with Stirrup, and
   evaluation with a leaderboard. It does not list agent-as-tool or plan-execute by
   name, so do not say that it does.

3. Li, Y., Feng, T., Chen, Y., Tsai, C-Y., Sun, Y., Das, A., El Maghraoui, K., Lin, S.,
   Patel, D. PHMForge: Evaluating LLM Agents on Industrial Prognostics through
   MCP-Native, Algorithm-Grounded Tools. arXiv:2604.01532, 2026.

   Supporting evidence for the central thesis, on a different corpus. 39 MCP-native
   prognostics tools, 99 expert-authored scenarios, 8 asset categories; best
   configuration 80.8 percent pass@1, with failures concentrating in orchestration
   and tool sequencing rather than domain reasoning. Also the source of the
   cautionary result about how you expose tools. Replacing direct tool execution
   with text-RAG collapsed RUL performance from 100 percent to 20 percent on
   battery diagnostics. Cited on slide 22.

4. Ganapavarapu, G., Patel, D. MCP-Cosmos: World Model-Augmented Agents for Complex
   Task Execution in MCP Environments. arXiv:2605.09131, 2026.

   The forward-looking one, and slide 48. Augments MCP agents with generative world
   models so candidate action sequences can be simulated before execution, with a
   Bring Your Own World Model strategy and an Execution Quality metric. Present it
   as a direction beyond the three topologies, not as a solved alternative to them.

When a learner asks how much of this is self-citation, say this. The corpus and
two of the three topologies are ours, the failure modes are mechanical properties
of the schemas rather than judgments, and GitHub, Anthropic, LiveMCPBench,
MCP-Universe and MCP-Bench report the same effects independently. See the
question "Is this just your own benchmark marking its own homework?" in section 6.
