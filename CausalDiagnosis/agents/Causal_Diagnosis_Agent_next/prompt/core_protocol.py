"""The core texts of the prompt as named constants (CausalDiagnosis/docs/general-agent-plan.md, section The prompt): the blocks
ROLE, the head of TOOLS, EXPECTATIONS, EVIDENCE, CANDIDATES, BOARD, PLAN with RECALL and BATCH, the head of RULES and LOOP, and the
texts of the four turns, each a constant whose slots are nouns of the vocabulary, names of tools, names of limits or a clause
that the assembler renders. The texts that the present agent prints as well (ROLE, EXPECTATIONS, LOOP, STANDING, PLANNING,
NOTHING_NEW, BOARD_HELD_RECORD, the list of what the board keeps in EARLIER and the headings and lines of the steps that did not run
or made no call) are imported from agents/utils/core_texts.py; the module writes the others."""

from CausalDiagnosis.agents.utils import core_texts

ROLE = core_texts.ROLE
EXPECTATIONS = core_texts.EXPECTATIONS
LOOP = core_texts.LOOP
STOOD_HEADING = core_texts.STOOD_HEADING
STOOD_LINE = core_texts.STOOD_LINE
STOOD_END = core_texts.STOOD_CLOSING
NOT_RUN_HEADING = core_texts.NOT_RUN_HEADING
NOT_RUN_END = core_texts.NOT_RUN_CLOSING
STANDING = core_texts.LOOP_STANDING
PLANNING = core_texts.OBJECTIVE
NOTHING_NEW = core_texts.READ_STANDS
BOARD_HELD_RECORD = core_texts.BOARD_HELD_RECORD

TOOLS = "The tools. Each line below is one tool that a step of your plan can call, with its arguments. Every tool has a role: {roles}. {writes}An argument that the controller writes is marked so, and you leave it out."
EVENTS = ' Any step may also state {{"no_event": [<names>]}}, with names among {names}: a notification of one of these events during the step is a surprise.'
EVIDENCE = "Evidence. Every answer puts rows on the board, and every row has an identifier.{carried} Cite only identifiers that appear on the board; the controller drops any other and says so.{identifiers}"
EVIDENCE_CARRIED = ' A step of {tools} carries "evidence", a list of the identifiers from the board that justify it, the few that moved you, and no other step carries it.'
CANDIDATES = 'Candidates and your answer. A candidate is one possible answer to the task: a value for each argument that states the answer, {candidate_arguments}. List your candidates best first under "candidates", and name the one your plan follows by its rank under "follow". The board keeps your latest list. {commitment}'
NO_CANDIDATES = "Your answer. No tool in this table declares candidate arguments. Give each step its own required arguments. {commitment}"
BOARD = "The board. It shows, in this order: {parts}; and the status, with every limit that is left. Rows that you have planned on may collapse into one summary row, and a collapsed row stays citable by its identifier.\nThe status also states which answers the board holds for the whole episode and which calls were made more than once with the same arguments.{held_record}"
PLAN = 'The plan. Return\n{{"why": "<one line>", "follow": {follow}, "candidates": {candidate_list}, "steps": [{{"tool": "<a tool>", "args": {{...}}{expect}}}, ...]}}\nwith at least one entry under "steps"{count}. A step is one call of one tool with the arguments of its line. "candidates" is optional. The why line names the identifiers that moved you.'
RECALL = 'One more step calls no tool: {{"tool": "recall", "args": {{"observations": [<first>, <last>]{series}}}}}, with no expectation. It costs nothing: the controller puts the full rows of those observations, which the board collapsed into a summary row, back on the next board, once. A plan of recalls alone makes no call and still takes one step.{series_note}'
BATCH = "Consecutive steps of the role observe run as one batch: the controller makes the calls one after the other and checks every expectation after the last, so a batch pays for all of its calls before it sees any of them."
RULES = "The controller refuses, whatever you write, only what the {short_noun} or the plan itself would fail:\n{rules}."
LOOP_NO_EXPECTATIONS = "The controller runs your steps and calls you again when a call is refused, with the refusal written on the board, and when the steps of your plan have run. The steps before the first step that cannot be used run as written; that step and the steps after it do not run and come back with their reasons. A reply that does not parse, a plan whose first step cannot be used, a plan whose {plan_head} the controller refuses, and a plan that {limits} cannot pay run nothing. A turn that calls no tool of the {short_noun} still takes one step."
STANDING_NO_EXPECTATIONS = "A step whose effect already stands on the board makes no call and does not stop the plan: its status in your last plan is standing, the steps after it run, and the next request names it with what the board already holds, so leave such a step out."
BATCH_NO_EXPECTATIONS = "Consecutive steps of the role observe run as one batch: the controller makes the calls one after the other, stopping after a refused call."
OPENING = "Before {facts_tool} is answered this plan holds only the opening reads, and the next request asks for the rest."
OPENING_BOARD = "No answer of {facts_tool} yet, so the board holds nothing about the {short_noun}. A plan made before {facts_tool} is answered holds only the opening reads: {opening}. Plan every other step in the next request, once its answer is on the board."
OPENING_CANDIDATES = "Candidates written before the facts were answered were not kept; list them again from the current board."
ORIENTATION = 'No observation has been made yet. Write the differential: for every cause that could explain the task, what you expect to observe if it holds and the identifiers behind it. Set no probability. Return {{"differential": [{{"component": "<a cause, in the words of the tools and the board>", "expected_symptoms": "<one line>", "failure_mode_ids": ["<identifier>", ...]}}, ...]}} and nothing after it.'
RETRY = "### Previous reply needs correction\n{reason}\nReturn the JSON object only."
EARLIER = core_texts.EARLIER_TURNS_KEEPS + " Summarize the earlier turns in plain prose. Keep the identifiers behind the claims and distinguish accepted results from refused calls."
LEFT_OUT = "The oldest replaceable entries were left out of this request to fit the context; summarize only what is shown."
CLOSING = "Write the closing summary of the episode in a few sentences of plain prose: your answer and the evidence behind it, each write and what it returned, what each verification said, and the state of the {short_noun} as the answers show it. Claim only what an answer on the board supports. Return plain text, no JSON."
OUTSIDE = 'expect {{"outside": [<fields>]}}: a listed field that the answer serves inside its normal range is a surprise; a name stands for the field of that name or for every field whose name begins with it and an underscore{example}, and a field that the answer did not serve is not judged'
WORD = 'expect {{"word": <one of its words>}}: holds when the answer holds exactly that one of its words'


def blocks(table, options):
    """Return the core text blocks for the current switch settings."""
    output = [("ROLE", ROLE)]
    if options.expectations:
        output.append(("EXPECTATIONS", EXPECTATIONS))
    output.extend((("EVIDENCE", EVIDENCE), ("CANDIDATES", CANDIDATES if any(row.candidate for row in table.tools.values()) else NO_CANDIDATES),
                   ("BOARD", BOARD), ("PLAN", PLAN)))
    if options.recall:
        output.append(("RECALL", RECALL))
    if options.parallel and table.of_role("observe"):
        output.append(("BATCH", BATCH if options.expectations else BATCH_NO_EXPECTATIONS))
    output.extend((("RULES", RULES), ("LOOP", LOOP if options.expectations else LOOP_NO_EXPECTATIONS),
                   ("STANDING", STANDING if options.expectations else STANDING_NO_EXPECTATIONS)))
    return output

