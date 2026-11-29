"""The tests of the prompt (CausalDiagnosis/docs/general-agent-tasks.md, Task 6): the core texts as the plan page writes them, the
rendered clauses, the four turns, the variants of the switches, the sections of the steps that did not run and of the standing
steps, identifier_forms, the prompts of the fixture declarations kept as files, and the tests of the map under prompt. The board
is the board of working_memory/board.py, over the ledger double of doubles.py; the turns are those of kept_prompts.py.

Each test names its control in its docstring: the change that makes it fail. A control that a test can run itself is run by a
test of its own whose name says what it plants."""
import dataclasses
import json
import re

import pytest

from CausalDiagnosis.agents.Causal_Diagnosis_Agent_next.agent_options import Options
from CausalDiagnosis.agents.Causal_Diagnosis_Agent_next.plan import messages
from CausalDiagnosis.agents.Causal_Diagnosis_Agent_next.plan.preparation import MISSING, fact_value
from CausalDiagnosis.agents.Causal_Diagnosis_Agent_next.prompt import assembler
from CausalDiagnosis.agents.Causal_Diagnosis_Agent_next.prompt import core_protocol as core
from CausalDiagnosis.agents.Causal_Diagnosis_Agent_next.prompt.tests import doubles, kept_prompts
from CausalDiagnosis.agents.Causal_Diagnosis_Agent_next.working_memory.board import identifiers_in
from CausalDiagnosis.agents.utils import core_texts

PLAN_PAGE = doubles.ROOT / "CausalDiagnosis" / "docs" / "general-agent-plan.md"
NAMES = tuple(doubles.declarations())
SLOT = re.compile(r"\{[a-z_ ]+\}")
# the declaration whose table holds every part that a text of the plan page is printed for: facts and knowledge tools, events,
# evidence fills, candidates, a series and the terms time_unit and series
FULL = "rig"


def _table(name, binding=True):
    declaration, listing, facts = doubles.declarations()[name]
    return (declaration.table(listing) if binding else declaration.listed(listing)), facts


def _board(table, facts, options=None, modules=(), **status):
    return doubles.board(table, facts, options, modules, **status)


def _blocks(table, board, options=None, modules=()):
    return list(assembler.rendered_blocks(table, board, options or Options(), modules))


def _tool_lines(table, board, options=None, modules=()):
    """tool name -> its line in TOOLS."""
    lines = dict(_blocks(table, board, options, modules))["TOOLS"].split("\n")[1:]
    return {line[2:].split(" (", 1)[0]: line for line in lines}


def _rows(table):
    return [row for row in table.tools.values() if row.role != "advice"]


def _template(text):
    """The pattern of a text whose slots each stand for any run of characters within one line."""
    return re.compile(r"[^\n]*?".join(map(re.escape, SLOT.split(text))))


def _page_section():
    text = PLAN_PAGE.read_text(encoding="utf-8")
    return text.split("\n## The prompt\n", 1)[1].split("\n## ", 1)[0]


def _page_texts():
    """Every line of the text blocks of the section The prompt of the plan page."""
    blocks = re.findall(r"```text\n(.*?)\n```", _page_section(), re.DOTALL)
    return [line for block in blocks for line in block.split("\n")]


def _page_quotes(marker):
    """The quoted texts of the line of the section The prompt that begins with marker, in their order."""
    line = next(line for line in _page_section().split("\n") if line.startswith(marker))
    return re.findall(r'"([^"]*)"', line)


def _without(text, part, joiner):
    """text with part and the joiner that joins it to its neighbor taken out."""
    assert part in text, part
    return text.replace(joiner + part, "", 1) if joiner + part in text else text.replace(part + joiner, "", 1)


def _pattern(words):
    return re.compile(r"(?<!\w)(?:" + "|".join(map(re.escape, sorted(words, key=len, reverse=True))) + r")(?!\w)", re.IGNORECASE)


def _own_words(name):
    """The words that a declaration holds itself: its asset's words where it is a registered or the tiny asset, its vocabulary,
    the names of its tools and arguments, the words of its rows, and the texts of its listing."""
    declaration, listing, _facts = doubles.declarations()[name]
    words = set()
    for data in [*doubles.registered_assets(), doubles.asset_data(doubles.TINY_FILE)]:
        if data["asset_id"] == declaration.asset_id:
            words |= doubles.asset_words(data)
    vocabulary = declaration.vocabulary
    held = [vocabulary.noun, vocabulary.short_noun, vocabulary.example_field or "", *map(str, vocabulary.terms.values())]
    for tools in listing.values():
        for tool in tools:
            held += [tool.name, tool.description, *((tool.inputSchema or {}).get("properties") or {})]
    for row in declaration.rows.values():
        held += [*row.words, str(row.sets or ""), *map(str, row.values.values())]
    text = " ".join(held)
    return {word for word in _banned_of(name, everyone=True) if _pattern([word]).search(text)} | words


def _banned_of(name, everyone=False):
    declaration = doubles.declarations()[name][0]
    return set().union(*(doubles.asset_words(data) for data in doubles.registered_assets()
                         if everyone or data["asset_id"] != declaration.asset_id))


def _banned(name):
    """The words of every registered asset but the declaration's own that the declaration does not hold itself."""
    return _banned_of(name) - _own_words(name)


def _hits(name, texts):
    banned = _banned(name)
    if not banned:
        return []
    pattern = _pattern(banned)
    return sorted({m.group(0) for text in texts for m in pattern.finditer(text)})


# ----- the core texts -----

def test_the_core_constants_hold_the_words_of_the_plan_page():
    """Every line of the texts that the section The prompt of the plan page writes stands word for word, its slots filled, in the
    turns of the declaration whose table holds every part that a text is printed for. Control: one word of a constant changed
    (test_a_changed_word_of_a_core_constant_is_found)."""
    printed = "\n".join(kept_prompts.turns(FULL).values())
    missing = [line for line in _page_texts() if not _template(line).search(printed)]
    assert _page_texts() and not missing, missing


def test_a_changed_word_of_a_core_constant_is_found(monkeypatch):
    """The control of the test of the core constants, run: a word of BATCH changed."""
    monkeypatch.setattr(core, "BATCH", core.BATCH.replace("one batch", "a batch"))
    with pytest.raises(AssertionError):
        test_the_core_constants_hold_the_words_of_the_plan_page()


def test_the_texts_that_the_present_agent_prints_as_well_are_those_of_core_texts():
    """The constants that core_protocol takes from agents/utils/core_texts.py are those objects, and the shared texts that it
    writes again inside constants of its own stand word for word, their slots filled, in the system prompt of the declaration
    that prints them all. Control: one word of the copy of BOARD in core_protocol changed."""
    taken = {"ROLE": "ROLE", "EXPECTATIONS": "EXPECTATIONS", "LOOP": "LOOP", "STANDING": "LOOP_STANDING", "PLANNING": "OBJECTIVE",
             "NOTHING_NEW": "READ_STANDS", "BOARD_HELD_RECORD": "BOARD_HELD_RECORD", "STOOD_HEADING": "STOOD_HEADING",
             "STOOD_LINE": "STOOD_LINE", "STOOD_END": "STOOD_CLOSING", "NOT_RUN_HEADING": "NOT_RUN_HEADING",
             "NOT_RUN_END": "NOT_RUN_CLOSING"}
    for name, shared in taken.items():
        assert getattr(core, name) is getattr(core_texts, shared), name
    assert core.EARLIER.startswith(core_texts.EARLIER_TURNS_KEEPS)
    table, facts = _table(FULL)
    printed = assembler.system_prompt(table, _board(table, facts), Options(), [])
    for text in (core_texts.BOARD, core_texts.BOARD_HELD, core_texts.BOARD_HELD_RECORD, core_texts.EVIDENCE,
                 core_texts.EVIDENCE_CARRIED, core_texts.RULES_HEAD):
        assert _template(text).search(printed), text


def test_no_core_text_and_no_text_of_the_assembler_holds_an_em_or_en_dash():
    """The texts of the repository use neither dash. Control: an em dash planted in a constant."""
    texts = [value for value in vars(core).values() if isinstance(value, str)]
    texts += [text for name in NAMES for text in kept_prompts.turns(name).values()]
    dashes = (chr(0x2013), chr(0x2014))
    assert not [t for t in texts if any(dash in t for dash in dashes)]


# ----- words of an asset -----

@pytest.mark.parametrize("name", NAMES)
def test_for_every_registered_asset_the_prompts_hold_no_word_of_another_asset(name):
    """The system prompt before and after the facts and the four turns, with a module and without, hold no whole word of a
    registered asset that the declaration does not hold itself. Control: a noun of another asset planted in a core constant
    (test_a_noun_of_another_asset_planted_in_a_core_constant_is_found)."""
    texts = [*kept_prompts.turns(name).values(), *kept_prompts.turns(name, modules=[doubles.Module()]).values()]
    assert not _hits(name, texts)
    if doubles.declarations()[name][0].asset_id not in {data["asset_id"] for data in doubles.registered_assets()}:
        assert _banned(name)


def test_a_noun_of_another_asset_planted_in_a_core_constant_is_found(monkeypatch):
    """The control of the test of the words of an asset, run: the short noun of the rig planted in BATCH shows in every prompt
    of the made-up port and of the tiny asset."""
    rig = next(data for data in doubles.registered_assets() if data["asset_id"] == "hyd_1")
    monkeypatch.setattr(core, "BATCH", core.BATCH + f" The {rig['text']['short_noun']} waits.")
    for name in ("port", "tiny"):
        assert _hits(name, kept_prompts.turns(name).values()) == [rig["text"]["short_noun"]]


@pytest.mark.parametrize("name", NAMES)
def test_the_prompt_of_an_asset_speaks_of_no_write_class_role_or_event_that_its_table_lacks(name):
    """A role or a write class stands in the head of TOOLS, in the clause that the plan page gives it, only where the table
    holds it, the events only where the declaration names them, and no tool of the role advice has a line. Control: every
    clause of the roles and the write classes printed whatever the table holds."""
    table, facts = _table(name)
    board = _board(table, facts)
    text = assembler.system_prompt(table, board, Options(), [])
    head = dict(_blocks(table, board))["TOOLS"].split("\n", 1)[0]
    roles, writes = _page_quotes("`{roles}`")[:4], _page_quotes("`{roles}`")[5:]
    short_noun = table.declaration.vocabulary.short_noun
    for clause in roles:
        role = clause.split()[0]
        assert (clause.format(short_noun=short_noun) in head) == any(row.role == role for row in _rows(table)), (name, role)
    for clause in writes:
        write = clause.split()[1]
        assert (clause.format(short_noun=short_noun) in head) == any(row.write == write for row in _rows(table)), (name, write)
    assert ("no_event" in text) == bool(table.declaration.events)
    assert not any(f"- {row.name} (" in text for row in table.tools.values() if row.role == "advice")


# ----- the switches -----

@pytest.mark.parametrize("name", NAMES)
def test_with_a_switch_off_its_block_or_sentence_is_absent_and_no_other_text_changes(name):
    """Each block of the system prompt with a switch off or set is the block with the switch at its default, but for the part
    of that switch: recall off takes out RECALL and the sentence of the rule recall_rows, parallel off takes out BATCH,
    summary_turn off takes out the clause of the summary of earlier turns from BOARD, and plan_length set changes the count of
    PLAN into the count of the plan page. expectations off changes more than one block, so for it the test holds the blocks
    that do not depend on it, ROLE, EVIDENCE, CANDIDATES, BOARD and RECALL, unchanged and the first sentence of LOOP changed.
    Control: a switch that changes another block."""
    table, facts = _table(name)
    board = _board(table, facts)
    on = _blocks(table, board)

    def expected(**changes):
        """the blocks of on with each named block replaced by its new text, and left out where the new text is None"""
        return [(key, changes.get(key, text)) for key, text in on if changes.get(key, text) is not None]

    texts = dict(on)
    recall_rule = dict(messages.RULE_SENTENCES)["recall_rows"]
    assert _blocks(table, board, Options(recall=False)) == expected(RECALL=None, RULES=_without(texts["RULES"], recall_rule, ";\n"))
    assert _blocks(table, board, Options(parallel=False)) == expected(BATCH=None)
    summary = next(quote for quote in _page_quotes("`{parts}`") if "summary of earlier turns" in quote)
    assert _blocks(table, board, Options(summary_turn=False)) == expected(BOARD=_without(texts["BOARD"], summary, "; "))
    set_count, paid_count = _page_quotes("`{count}`")
    paid = _template(paid_count).findall(texts["PLAN"])
    assert len(paid) == 1, paid
    assert _blocks(table, board, Options(plan_length=6)) == expected(PLAN=texts["PLAN"].replace(paid[0], set_count.format(n=6)))
    off = dict(_blocks(table, board, Options(expectations=False)))
    for key in ("ROLE", "EVIDENCE", "CANDIDATES", "BOARD", "RECALL"):
        assert off[key] == texts[key], key
    assert off["LOOP"].split(". ", 1)[0] != texts["LOOP"].split(". ", 1)[0]


@pytest.mark.parametrize("name", NAMES)
def test_with_the_switch_structured_output_off_no_text_changes(name):
    """The schema of a reply travels in a field of the request, never in its text, and the switches of the loop alone,
    backtracking and binding (which changes the table, not the text of one table), change no text of any turn either. Control:
    a sentence printed under structured_output."""
    on = kept_prompts.turns(name, Options())
    for switch in ("structured_output", "backtracking", "binding"):
        assert kept_prompts.turns(name, Options(**{switch: False})) == on, switch


# ----- the rendered texts -----

def test_evidence_names_the_tools_that_fill_an_argument_from_evidence_and_leaves_that_sentence_out_without_one():
    """EVIDENCE carries the sentence of core_texts.EVIDENCE_CARRIED, naming every tool whose row fills an argument from
    evidence, on every table that holds one, and leaves the sentence out on a table without one. Control: the sentence printed
    on every table."""
    seen = set()
    for name in NAMES:
        table, facts = _table(name)
        evidence = dict(_blocks(table, _board(table, facts)))["EVIDENCE"]
        carried = [row.name for row in _rows(table) if "evidence" in row.fills.values()]
        found = _template(core_texts.EVIDENCE_CARRIED).search(evidence)
        assert bool(found) == bool(carried), name
        if carried:
            assert all(re.search(rf"(?<!\w){re.escape(tool)}(?!\w)", found.group(0)) for tool in carried), name
        else:
            assert '"evidence"' not in evidence, name
        seen.add(bool(carried))
    assert seen == {True, False}


def test_the_sentence_of_a_call_with_nothing_new_stands_only_where_the_vocabulary_holds_its_terms():
    """The sentence of core_texts.READ_STANDS, in the terms time_unit and series of the vocabulary, ends the line of every
    observe tool with the key series where the vocabulary holds both terms, and stands in no other line, nor in any line of the
    same table with a vocabulary without them. Control: the sentence printed without the terms."""
    ending = re.compile(_template(core_texts.READ_STANDS).pattern + r"\Z")
    seen = set()
    for name in NAMES:
        declaration, listing, facts = doubles.declarations()[name]
        terms = declaration.vocabulary.terms
        bare = dataclasses.replace(declaration, vocabulary=dataclasses.replace(
            declaration.vocabulary, terms={key: value for key, value in terms.items() if key not in ("time_unit", "series")}))
        for each in (declaration, bare):
            table = each.table(listing)
            held = {"time_unit", "series"} <= set(each.vocabulary.terms)
            lines = _tool_lines(table, _board(table, facts))
            for row in _rows(table):
                found = ending.search(lines[row.name])
                wanted = held and row.role == "observe" and bool(row.series)
                assert bool(found) == wanted, (name, row.name)
                if found:
                    assert all(each.vocabulary.terms[key] in found.group(0) for key in ("time_unit", "series"))
                seen.add(wanted)
    assert seen == {True, False}


@pytest.mark.parametrize("name", NAMES)
def test_the_board_states_the_held_record_only_where_a_row_states_a_series(name):
    """BOARD ends with the sentence of core_texts.BOARD_HELD_RECORD, in the term series of the vocabulary, where a row states
    the key series and the vocabulary holds the term, and holds no such sentence otherwise, nor on the same table with a
    vocabulary without the term. Control: the sentence printed on every table."""
    declaration, listing, facts = doubles.declarations()[name]
    bare = dataclasses.replace(declaration, vocabulary=dataclasses.replace(
        declaration.vocabulary, terms={key: value for key, value in declaration.vocabulary.terms.items() if key != "series"}))
    for each in (declaration, bare):
        table = each.table(listing)
        board = dict(_blocks(table, _board(table, facts)))["BOARD"]
        series = each.vocabulary.terms.get("series") if any(row.series for row in _rows(table)) else None
        assert bool(_template(core_texts.BOARD_HELD_RECORD).search(board)) == bool(series), (name, each is bare)
        if series:
            assert board.endswith(core_texts.BOARD_HELD_RECORD.format(series=series)), name


def test_the_values_of_an_argument_come_from_the_facts_once_they_are_on_the_board():
    """Before the facts the argument of a key values names the path that the facts tool lists; once they are on the board, the
    values themselves. Control: the path printed after the facts."""
    checked = 0
    for name in NAMES:
        table, facts = _table(name)
        if facts is None:
            continue
        before = _tool_lines(table, _board(table, None))
        after = _tool_lines(table, _board(table, facts))
        for row in _rows(table):
            for path in row.values.values():
                named = f"one of the {path} that {table.facts_tool()} lists"
                assert named in before[row.name] and named not in after[row.name], (name, row.name, path)
                values = fact_value(facts, path)
                assert values is not MISSING, (name, path)
                assert all(json.dumps(value, ensure_ascii=False) in after[row.name] for value in values), (name, row.name, path)
                checked += 1
    assert checked


def test_the_requirement_of_a_tool_follows_the_precondition_card():
    """A tool that the precondition card requires names the value of the state that it needs ("Needs {state} {value}."), and a
    tool whose requirement depends on an argument names it with the values of that argument ("With {argument} {values}: needs
    {state} {value}."), the forms of the plan page, read from the key requirements of the card; a tool that the card does not
    name names no value of that state. Control: the card read under another key than requirements."""
    checked = 0
    for name in NAMES:
        table, facts = _table(name)
        lines = _tool_lines(table, _board(table, facts))
        for card in table.declaration.cards:
            if card.get("kind") != "precondition":
                continue
            state, requirements = card["parameters"]["state"], card["parameters"]["requirements"]
            for row in _rows(table):
                need = requirements.get(row.name)
                if isinstance(need, dict):
                    for value, needed in need["values"].items():
                        pattern = rf"With {need['argument']} (?:\S+ or )*{re.escape(value)}(?: or \S+)*: needs {state} {re.escape(needed)}\."
                        assert re.search(pattern, lines[row.name]), (name, row.name, value)
                elif need:
                    assert f"Needs {state} {need}." in lines[row.name], (name, row.name)
                else:
                    assert f"eeds {state} " not in lines[row.name], (name, row.name)
                checked += bool(need)
    assert checked


def test_candidates_and_the_commitment_render_from_the_commit_writes():
    """CANDIDATES names every argument under candidate of the write that holds them, and {commitment} names the commit writes
    and the write that ends, or the one write that does both, in the sentences of the plan page. Control: the commitment of the
    rig printed for the port."""
    commit_some, _end, both = (_template(quote) for quote in _page_quotes("| `{commitment}`"))
    for name in NAMES:
        table, facts = _table(name)
        text = dict(_blocks(table, _board(table, facts)))["CANDIDATES"]
        candidate = next((row for row in _rows(table) if row.candidate), None)
        if candidate:
            assert all(f"{argument}: " in text for argument in candidate.candidate), name
        commits, end = table.commit_tools(), table.end_tool()
        if tuple(commits) == (end,):
            assert both.search(text) and end in both.search(text).group(0) and not commit_some.search(text), name
        else:
            found = commit_some.search(text)
            assert bool(found) == bool(commits), name
            assert all(tool in found.group(0) for tool in commits), name
            if end:
                assert re.search(rf"(?<!\w){re.escape(end)} ends the episode\.", text), name


def test_the_limits_are_those_that_the_ledger_knows():
    """{limits} names the limits whose status the ledger sets, in the words of the plan page and in the term time_limit of the
    vocabulary, and "the limits of the episode" while the ledger knows none. Control: the limits printed whatever the ledger
    knows."""
    table, facts = _table(FULL)
    budget, time_limit, steps, none = _page_quotes("| `{limits}`")
    words = {"budget_left": budget, "time_limit": time_limit.replace("{time_limit term}", table.declaration.vocabulary.terms["time_limit"]),
             "steps_left": steps}
    for mask in range(2 ** len(doubles.LIMITS)):
        unset = {limit: None for index, limit in enumerate(doubles.LIMITS) if not mask >> index & 1}
        board = _board(table, facts, **unset)
        loop = dict(_blocks(table, board))["LOOP"]
        named = re.search(r"a plan that ([^\n]*?) cannot pay", loop).group(1)
        set_limits = [limit for limit in doubles.LIMITS if limit not in unset]
        assert all(words[limit] in named for limit in set_limits) and not any(words[limit] in named for limit in unset), mask
        assert (named == none) == (not set_limits), mask


def test_the_blocks_sentences_forms_and_identifiers_of_the_modules_stand_in_the_prompt():
    """The blocks of a module stand after BOARD and before PLAN, its expectation form in the line of every tool of the role it
    judges and in no other line, and its identifier forms in EVIDENCE; without it none stands. Control: the blocks of a module
    left out."""
    table, facts = _table(FULL)
    module = doubles.Module()
    with_module = _blocks(table, _board(table, facts, modules=[module]), modules=[module])
    names, texts = [key for key, _text in with_module], [text for _key, text in with_module]
    for block in module.blocks():
        assert block in texts and names.index("BOARD") < texts.index(block) < names.index("PLAN"), block
    lines = _tool_lines(table, _board(table, facts, modules=[module]), modules=[module])
    assert any(row.role == module.role for row in _rows(table))
    for row in _rows(table):
        assert (f'"{module.form}"' in lines[row.name]) == (row.role == module.role), row.name
    assert module.identifier[0] in dict(with_module)["EVIDENCE"]
    without = assembler.system_prompt(table, _board(table, facts), Options(), [])
    for text in (*module.blocks(), f'"{module.form}"', module.identifier[0]):
        assert text not in without, text


def test_identifier_forms_join_the_answer_forms_the_kind_the_modules_and_the_knowledge_tools():
    """identifier_forms returns each form once with what it names: one form for each answer form of the observations of the
    table, which stand first, the identifiers that the vocabulary declares, the forms of the modules, and every identifier that
    an answer of a knowledge tool on the board carries. Control: a form of a module left out, or the forms in another order."""
    answer = {"modes": [{"code": "c1", "evidence_id": "kn/1"}, {"code": "c2", "evidence_ids": ["kn/2"]}]}
    for name in NAMES:
        table, facts = _table(name)
        module = doubles.Module()
        board = _board(table, facts, modules=[module])
        knowledge = table.of_role("knowledge")
        if knowledge:
            doubles.record(board, knowledge[0], result=answer)
        forms = assembler.identifier_forms(table, board, [module])
        assert len(set(forms)) == len(forms), name
        observed = {row.answer for row in _rows(table)} & {"records", "text"}
        assert len([form for form, _meaning in forms if form.startswith("obs/")]) == len(observed), name
        assert not observed or forms[0][0].startswith("obs/"), name
        declared = [item if isinstance(item, str) else item[0] for item in table.declaration.vocabulary.identifiers]
        assert all(any(form == item for form, _meaning in forms) for item in declared), name
        assert module.identifier in forms and module.identifier not in assembler.identifier_forms(table, board, []), name
        for identifier in identifiers_in(answer) if knowledge else ():
            assert any(form == identifier and knowledge[0] in meaning for form, meaning in forms), (name, identifier)


def test_the_sentences_of_the_rules_follow_the_head_of_rules_joined_by_semicolons():
    """RULES prints the head of core_texts.RULES_HEAD in the short noun of the asset, then the sentence of every rule in force
    in the order of plan/messages.RULE_SENTENCES, one to a line, joined by semicolons and closed by a period, and stands before
    LOOP. Control: the sentences printed in another order."""
    for name in NAMES:
        table, facts = _table(name)
        board = _board(table, facts)
        blocks = _blocks(table, board)
        head, body = dict(blocks)["RULES"].split("\n", 1)
        assert head == core_texts.RULES_HEAD.format(short_noun=table.declaration.vocabulary.short_noun), name
        active = assembler.active_rules(table, board, Options(), ())
        assert body == ";\n".join(sentence for rule, sentence in messages.RULE_SENTENCES if rule in active) + ".", name
        names = [key for key, _text in blocks]
        assert names.index("RULES") < names.index("LOOP"), name


# ----- the four turns -----

@pytest.mark.parametrize("name", NAMES)
def test_planning_turn_prints_the_standing_steps_after_the_steps_that_did_not_run_and_none_without_them(name):
    """With standing steps the planning turn prints their section after the section of the steps that did not run, each step
    in the form of STOOD_LINE; without them it prints none, and without a cut no section of the steps that did not run. Control:
    the keyword stood left out of planning_turn."""
    table, facts = _table(name)
    board = _board(table, facts)
    tools = [row.name for row in _rows(table)]
    not_run = {"step": 3, "steps": [{"tool": tools[-1]}], "reasons": [f"step 3 ({tools[-1]}): a reason"]}
    stood = [(1, tools[0], "leave this step out, since it stood")]
    text = assembler.planning_turn(board, table, Options(), [], not_run=not_run, stood=stood)
    parts = (core_texts.NOT_RUN_HEADING, core_texts.NOT_RUN_CLOSING, core_texts.STOOD_HEADING, core_texts.STOOD_CLOSING)
    assert all(part in text for part in parts), [part for part in parts if part not in text]
    order = [text.index(part) for part in parts]
    assert order == sorted(order)
    assert core_texts.STOOD_LINE.format(number=1, step_name=tools[0], reason="leave this step out, since it stood") in text
    assert core_texts.STOOD_HEADING not in assembler.planning_turn(board, table, Options(), [], not_run=not_run)
    assert core_texts.NOT_RUN_HEADING not in assembler.planning_turn(board, table, Options(), [], stood=stood)


@pytest.mark.parametrize("name", NAMES)
def test_the_four_turns_hold_their_heading_their_ask_and_their_retry(name):
    """Every turn opens with the system prompt, then its heading, the one line that stands between the system prompt and the
    line of the task, and no two turns share a heading; the orientation ends with the ask of the differential and the retry, the
    planning turn with the objective, the summary of earlier turns with the list of what the board keeps of
    core_texts.EARLIER_TURNS_KEEPS, its ask and the note of the entries left out, and the closing summary holds every write with
    its arguments and its answer and ends with its ask in the short noun of the asset. Control: the ask of a turn left out, the
    heading of a turn left out, or the heading of one turn given to another."""
    turns = kept_prompts.turns(name)
    table, _facts = _table(name)
    headings = []
    for turn in ("orientation", "planning", "earlier_turns", "summary"):
        assert turns[turn].startswith(turns["system"]), turn
        before_task, task, _after = turns[turn][len(turns["system"]):].partition(doubles.TASK)
        lines = [line for line in before_task.split("\n")[:-1] if line.strip()]
        assert task and len(lines) == 1, (turn, lines)
        headings.append(lines[0])
    assert len(set(headings)) == len(headings), headings
    assert turns["orientation"].endswith(core.ORIENTATION.format() + "\n\n" + core.RETRY.format(reason=kept_prompts.RETRY))
    assert turns["planning"].endswith(core_texts.OBJECTIVE)
    earlier = turns["earlier_turns"]
    assert earlier.endswith(core.LEFT_OUT) and core_texts.EARLIER_TURNS_KEEPS in earlier
    assert earlier.index(core_texts.EARLIER_TURNS_KEEPS) > len(turns["system"])
    summary = turns["summary"]
    if table.end_tool():
        assert json.dumps(table.end_tool()) in summary and json.dumps(kept_prompts.ENDED, ensure_ascii=False, sort_keys=True)[1:-1] in summary
    assert summary.endswith(core.CLOSING.format(short_noun=table.declaration.vocabulary.short_noun))


# ----- the tests of the map under prompt -----

@pytest.mark.parametrize("name", NAMES)
def test_the_system_prompt_tells_that_a_turn_without_a_call_takes_a_step(name):
    """Told equals done: the system prompt states that a turn without a call of a tool still takes one step, and that a reply
    that runs nothing is asked again with the reasons. Control: LOOP left out of the system prompt."""
    table, facts = _table(name)
    text = assembler.system_prompt(table, _board(table, facts), Options(), [])
    assert f"A turn that calls no tool of the {table.declaration.vocabulary.short_noun} still takes one step." in text
    assert "asked again with the reasons" in text and "refuses twice" not in text


def test_the_planning_turn_names_a_count_only_when_one_is_set():
    """The planning turn ends with the objective, followed before the facts by the sentence of the opening, and the count of
    plan_length, in the words of the plan page, stands once in it when the switch sets one and not otherwise. Control: the
    count printed without plan_length."""
    table, facts = _table(FULL)
    counted = _template(_page_quotes("`{count}`")[0])
    for length in (None, 6):
        options = Options(plan_length=length)
        after = assembler.planning_turn(_board(table, facts, options), table, options, [])
        before = assembler.planning_turn(_board(table, None, options), table, options, [])
        assert after.endswith(core_texts.OBJECTIVE)
        assert before.endswith(core_texts.OBJECTIVE + "\n" + core.OPENING.format(facts_tool=table.facts_tool()))
        assert len(counted.findall(after)) == (1 if length else 0), length


def test_the_board_names_the_time_tools_on_a_clock_row_only():
    """The clock read stands in the prompt only on a row whose table lists it: on the row real_time of AssetOpsBench's servers and
    not on the base row, nor on the rig's own server, where the row withholds it. Control: a line printed for a tool the table
    does not hold."""
    real_time, facts = _table("aob_real_time")
    assert "- get_current_time (task)" in assembler.planning_turn(_board(real_time, facts), real_time, Options(), [])
    for name in ("aob", "rig"):
        table, facts = _table(name)
        assert "get_current_time" not in assembler.planning_turn(_board(table, facts), table, Options(), [])


@pytest.mark.parametrize("name", NAMES)
def test_every_prompt_of_an_episode_holds_the_task_message_with_its_block(name):
    """The task message of the episode, the briefing with a block appended, stands once in every prompt: the orientation, every
    planning turn, the summary of earlier turns and the closing summary. Control: the task left out of a turn, or printed twice."""
    for turn, text in kept_prompts.turns(name).items():
        if turn.startswith("system"):
            assert doubles.TASK not in text
        else:
            assert text.count(doubles.TASK) == 1, turn


def test_the_texts_of_the_registered_asset_keep_their_words():
    """The texts of the registered asset name it by its noun and its short noun and give its example field, from the
    vocabulary; a vocabulary without an example gives none. Control: the noun of a text not read from the vocabulary."""
    declaration, listing, facts = doubles.declarations()["rig"]
    data = next(d for d in doubles.registered_assets() if d["asset_id"] == declaration.asset_id)
    table = declaration.table(listing)
    text = assembler.system_prompt(table, _board(table, facts), Options(), [])
    assert f"You plan the work on one {data['text']['noun']} for a controller." in text
    assert f"A turn that calls no tool of the {data['text']['short_noun']} still takes one step." in text
    assert f", such as {data['text']['example_channel']}," in text
    plain_table = doubles.without_example(declaration).table(listing)
    plain = assembler.system_prompt(plain_table, _board(plain_table, facts), Options(), [])
    assert ", such as" not in plain and "and an underscore, and a field" in plain


def test_the_texts_the_agent_builds_for_the_tiny_asset_hold_no_word_of_another_asset():
    """The texts that the prompt builds for the tiny asset, read from its file, before and after the facts, with a retry, a cut,
    standing steps, a note and a module, on its own table and on the listed one, hold no whole word of a registered asset that the
    tiny asset does not hold itself; the words are read from the asset files, so a further registered asset needs no change.
    Control: a noun of the rig planted in a core constant (test_a_noun_of_another_asset_planted_in_a_core_constant_is_found)."""
    texts = [*kept_prompts.turns("tiny").values(), *kept_prompts.turns("tiny", modules=[doubles.Module()]).values()]
    listed, facts = _table("tiny", binding=False)
    texts.append(assembler.system_prompt(listed, _board(listed, facts), Options(), []))
    assert _banned("tiny") and not _hits("tiny", texts)


def test_the_texts_of_the_agent_name_the_plain_statistic_the_asset_serves():
    """The core names the values of an asset by no statistic of its own: a statistic reaches a text only through the vocabulary or
    the listing, so the texts of the tiny asset whose plain statistic is value hold no word of another statistic. Control: the
    word mean planted in a core constant."""
    other = re.compile(r"(?<![A-Za-z0-9])(?:means?|std|standard deviations?)(?![A-Za-z0-9])", re.IGNORECASE)
    declaration, listing, facts = doubles.tiny_declaration(value="value")
    table = declaration.table(listing)
    board = _board(table, facts)
    texts = [assembler.system_prompt(table, board, Options(), []), assembler.planning_turn(board, table, Options(), []),
             assembler.orientation_turn(board, table, Options(), []), assembler.summary_turn(board, table, Options(), [])]
    assert not [m.group(0) for text in texts for m in other.finditer(text)]
    assert not [value for value in vars(core).values() if isinstance(value, str) and other.search(value)]


def test_the_texts_of_the_schedule_on_the_tiny_asset_hold_no_word_of_another_asset():
    """The texts of the batch, the block BATCH and the sentences of a module beside it, on the tiny asset hold no whole word of
    another registered asset; the lines of the schedule itself are the module's and the loop's. Control: a noun of the rig
    planted in BATCH."""
    table, facts = _table("tiny")
    module = doubles.Module(block="Advice: the reads that several plans share.", sentence="The schedule shows the shared reads.")
    options = Options(parallel=True)
    text = assembler.system_prompt(table, _board(table, facts, options, [module]), options, [module])
    assert core.BATCH in text
    assert not _hits("tiny", [core.BATCH, *module.blocks()[:1], text])


# ----- the prompts kept as files -----

@pytest.mark.parametrize("name", NAMES)
def test_the_prompts_of_the_fixture_declarations_are_the_files_kept_for_review(name):
    """The prompts of every fixture declaration are kept as files under data/, so that a change of a text shows in review, and
    data/ holds no kept file that no declaration writes; kept_prompts.py writes them again. Control: one word of a core constant
    changed, or a kept file that the writer no longer writes."""
    for file, text in kept_prompts.kept(name).items():
        assert (kept_prompts.DATA / file).read_text(encoding="utf-8") == text, file
    written = {file for each in NAMES for file in kept_prompts.kept(each)}
    assert {path.name for path in kept_prompts.DATA.glob("*.txt")} == written
