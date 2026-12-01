import json
from pathlib import Path

from evaluation.loader import load_scenarios
from evaluation.scorers import get


def test_history_evidence_distinguishes_valid_completion_and_handoff():
    pack = Path(__file__).resolve().parents[3] / "examples/agent_eval_pipeline_712/pack"
    (scenario,) = load_scenarios(pack / "ground_truth/scenario.json")
    runs = map(json.loads, (pack / "runs.jsonl").read_text().splitlines())
    passed = {
        run["run_id"]
        for run in runs
        if get("history_evidence")(
            scenario, run["answer"], json.dumps(run["trajectory"])
        ).passed
    }
    assert passed == {"supported", "clean_handoff"}
