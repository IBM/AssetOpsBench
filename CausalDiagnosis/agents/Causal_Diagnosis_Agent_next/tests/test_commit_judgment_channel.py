"""The channel of a judgment made before a write (CausalDiagnosis/docs/general-agent-plan.md, sections The prompt and Advice
modules): the key under which before_step returns the judgment of a commit by a ranked candidate is named by the frozen
docstring of before_step and by its line on the plan page, both of which place the judgment before the write; the shared text
EXPECTATIONS names both moments at which an expectation is checked; and every constant of the shared file that the plan page
prints as a text block under its name is that block word for word."""
import asyncio
import inspect
import re

import pytest

from CausalDiagnosis.agents.utils import core_texts
from CausalDiagnosis.agents.Causal_Diagnosis_Agent_next.advice import Module
from CausalDiagnosis.agents.Causal_Diagnosis_Agent_next.plan.plan_schema import Step
from CausalDiagnosis.agents.Causal_Diagnosis_Agent_next.advice.tests.test_ranking_module import (StubContext, _rig, _tiny, commit_step,
                                                                                                module, ranking)
from CausalDiagnosis.utils.paths import ROOT

PLAN_PAGE = ROOT / "CausalDiagnosis" / "docs" / "general-agent-plan.md"
# the two moments of a judgment: a module judges a write in before_step, before the write, and the forms of a batch in
# after_batch, once its answers have arrived; the plan page names them in these words
BEFORE_THE_WRITE = "before the write"
WHEN_THE_ANSWER_ARRIVES = "when the answer arrives"
# a key of a returned dict is named as the docstrings of the package name one, "under <key>"
KEY_FORM = "under {key}"
# the words that say how before_step reports that nothing was judged: the key left out, or the key with None
NOTHING_JUDGED = {"left out": "absent", "None": "None"}


def _module_block_line(method):
    """The line of the Module block of the plan page that declares the method."""
    text = PLAN_PAGE.read_text(encoding="utf-8")
    block = text[text.index("class Module:"):]
    return next(line for line in block[:block.index("```")].splitlines() if re.search(rf"\bdef {method}\(", line))


def _flat(text):
    """The text with every run of white space one space, so that a rewrapped docstring reads the same."""
    return " ".join(text.split())


def _names_every_key(text, keys):
    return all(re.search(rf"\b{re.escape(KEY_FORM.format(key=key))}\b", _flat(text)) for key in keys)


def _commit_fills(asset):
    """What before_step returns for a commit by the candidate of rank 1, on the ranking asked before the turn."""
    a, b = asset.targets[0], asset.targets[1]
    ctx = StubContext(ranking(asset, ((a,), 1, 0.6), ((b,), 1, 0.4)))
    m = module(asset)
    asyncio.run(m.before_turn(ctx))
    return asyncio.run(m.before_step(commit_step(asset, 1), asset.row(asset.tool(commits_by_candidate=True)), ctx))


@pytest.mark.parametrize("make", (_rig, _tiny), ids=("rig", "tiny"))
def test_the_key_of_a_commit_judgment_is_named_by_the_frozen_docstring_and_the_plan_page_line_of_before_step(make):
    fills = _commit_fills(make())
    keys = set(fills)
    assert keys and all(value is not None for value in fills.values()), fills  # a commit by a ranked candidate is judged
    docstring, line = inspect.getdoc(Module.before_step), _module_block_line("before_step")
    for text in (docstring, line):
        assert _names_every_key(text, keys) and BEFORE_THE_WRITE in text, text
    # the control: the docstring without the wording of a key is told apart, although the word itself may stay in it as a noun
    for key in keys:
        stripped = _flat(docstring).replace(KEY_FORM.format(key=key), "")
        assert not _names_every_key(stripped, keys)


def test_the_shared_expectations_text_names_both_moments_at_which_an_expectation_is_checked():
    assert WHEN_THE_ANSWER_ARRIVES in core_texts.EXPECTATIONS and BEFORE_THE_WRITE in core_texts.EXPECTATIONS
    assert BEFORE_THE_WRITE in inspect.getdoc(Module.before_step)  # the moment that the frozen docstring names


def _nothing_judged_forms(asset):
    """How before_step reports that nothing was judged, on a step it does not judge (an observe step) and on a commit when
    every ranking failed: "left out" where the dict lacks a key of a judged commit, "None" where it holds the key with None."""
    keys = set(_commit_fills(asset))
    failed = StubContext("the ranking failed")
    m = module(asset)
    asyncio.run(m.before_turn(failed))
    observe = asset.tool(role="observe")
    results = [asyncio.run(m.before_step(Step(observe, {}, {}, []), asset.row(observe), failed)),
               asyncio.run(m.before_step(commit_step(asset, 1), asset.row(asset.tool(commits_by_candidate=True)), failed))]
    return {"left out" for r in results if not keys <= set(r)} | {"None" for r in results for k in keys if k in r and r[k] is None}


@pytest.mark.parametrize("make", (_rig, _tiny), ids=("rig", "tiny"))
def test_the_frozen_docstring_of_before_step_names_each_way_the_module_reports_that_nothing_was_judged(make):
    forms = _nothing_judged_forms(make())
    assert forms, forms  # the module has a way to report it
    docstring = _flat(inspect.getdoc(Module.before_step))
    assert [form for form in sorted(forms) if not re.search(rf"\b{NOTHING_JUDGED[form]}\b", docstring)] == [], docstring
    # the control: a docstring that names only one of the ways is told apart where the module uses both
    if len(forms) > 1:
        one = docstring.replace(NOTHING_JUDGED["left out"], "")
        assert [form for form in sorted(forms) if not re.search(rf"\b{NOTHING_JUDGED[form]}\b", one)] == ["left out"]


def _page_blocks():
    """{name: text} of every text block of the plan page that stands under a line holding only its name."""
    text = PLAN_PAGE.read_text(encoding="utf-8")
    return {m.group(1): m.group(2) for m in re.finditer(r"^([A-Z][A-Z_]*)\n```text\n(.*?)\n```", text, re.M | re.S)}


def _differing(shared, blocks):
    return sorted(name for name in set(shared) & set(blocks) if shared[name] != blocks[name])


def test_every_shared_text_that_the_plan_page_prints_under_its_name_is_that_block_word_for_word():
    shared = {name: value for name, value in vars(core_texts).items() if name.isupper() and isinstance(value, str)}
    blocks = _page_blocks()
    printed = sorted(set(shared) & set(blocks))
    assert "EXPECTATIONS" in printed and _differing(shared, blocks) == [], _differing(shared, blocks)
    # the control: a shared text one character short of its block is named
    assert _differing({**shared, printed[0]: shared[printed[0]][:-1]}, blocks) == [printed[0]]
