"""The prompts of the fixture declarations kept as files for review (CausalDiagnosis/docs/general-agent-tasks.md, Task 6): for every
declaration of doubles.declarations(), the system prompt before and after the facts, the orientation with a retry, the planning
turn before the facts, after them and after a cut with standing steps, the summary of earlier turns with entries left out, the
closing summary after the write that ends the episode, and the system prompt with a module. test_prompt.py compares the files
under data/ with what the assembler prints;

    python -m CausalDiagnosis.agents.Causal_Diagnosis_Agent_next.prompt.tests.kept_prompts [FOLDER]

writes them again, into FOLDER or data/, after a reviewed change of a text."""
import sys
from pathlib import Path

from CausalDiagnosis.agents.Causal_Diagnosis_Agent_next.agent_options import Options
from CausalDiagnosis.agents.Causal_Diagnosis_Agent_next.prompt import assembler
from CausalDiagnosis.agents.Causal_Diagnosis_Agent_next.prompt.tests import doubles

DATA = Path(__file__).resolve().parent / "data"
RETRY = "The reply could not be read."
NOTE = "The episode ended."
ENDED = {"message": "The episode is closed."}


def turns(name, options=None, modules=()):
    """name of turn -> text, on the board of the declaration name with its facts and with the options and the modules given."""
    declaration, listing, facts = doubles.declarations()[name]
    table = declaration.table(listing)
    options = options or Options()
    board = doubles.board(table, facts, options, modules)
    before = doubles.board(table, None, options, modules)
    written = doubles.board(table, facts, options, modules)
    if table.end_tool():
        doubles.record(written, table.end_tool(), result=ENDED)
    tools = [tool for tool, row in table.tools.items() if row.role != "advice"]
    first, second = tools[0], tools[min(1, len(tools) - 1)]
    return {
        "system_before_facts": assembler.system_prompt(table, before, options, modules),
        "system": assembler.system_prompt(table, board, options, modules),
        "orientation": assembler.orientation_turn(board, table, options, modules, retry=RETRY),
        "planning_before_facts": assembler.planning_turn(before, table, options, modules),
        "planning": assembler.planning_turn(board, table, options, modules),
        "planning_after_a_cut": assembler.planning_turn(
            board, table, options, modules, retry=[f"step 2 ({second}): the reason of the check"],
            not_run={"step": 2, "steps": [{"tool": second}], "reasons": [f"step 2 ({second}): the reason of the check"]},
            stood=[(1, first, "the reason it stood")]),
        "earlier_turns": assembler.earlier_turns_turn(board, table, options, modules, left_out=2),
        "summary": assembler.summary_turn(written, table, options, modules, note=NOTE),
    }


def kept(name):
    """file name -> text of the kept prompts of the declaration name."""
    out = {f"{name}_{turn}.txt": text + "\n" for turn, text in turns(name).items()}
    out[f"{name}_system_with_module.txt"] = turns(name, modules=[doubles.Module()])["system"] + "\n"
    return out


def main(argv):
    folder = Path(argv[1]) if len(argv) > 1 else DATA
    folder.mkdir(parents=True, exist_ok=True)
    count = 0
    for name in doubles.declarations():
        for file, text in kept(name).items():
            (folder / file).write_text(text, encoding="utf-8")
            count += 1
    print(f"KEPT_PROMPTS {count} files in {folder}")


if __name__ == "__main__":
    main(sys.argv)
