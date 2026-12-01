# Replay a partial telemetry failure

This optional example uses [agent-eval-pipeline](https://github.com/zizhengpeng-code/agent-eval-pipeline)
at `b315126` to freeze, isolate, and archive five synthetic #712 runs. It needs
no model credentials or database. Use a new output directory:

```sh
PYTHONPATH=src:/path/to/agent-eval-pipeline/scripts \
  python examples/agent_eval_pipeline_712/replay.py --output replay-712
```

Check `report.json` and the archived runs in `replay-712`. The evidence scorer
passes only the supported reading and clean handoff.
