# Normal ranges of the sensor channels

Status: settled, nothing to build in code. The rule of this commit stays, and the paper states where the ranges come from.

## 1. The rule as it stands

The normal range of a channel is the smallest to the largest value of the channel mean over every stable recording of the fault-free (healthy) combination: `BAND_QUANTILES = (0.0, 1.0)` and `_normal_ranges` in `CausalDiagnosis/datasets/dataset_loader/evidence_source.py`. The source binds the table once per world, and every reader takes the range from the published profile or from the released rules of an episode, never from the source itself.

An episode replays recordings of the same block: the prehistory and the live window are segments of the served recordings (`block_cap` and `segment_length` of the same file), and on a fault-free asset every one of them is in the set the range was taken over.

## 2. What follows from it

- No fault-free replay stands outside its own range. The healthy control raises no alarm, and the repair verification without the diagnostics server (`band_verdict` in `CausalDiagnosis/agents/Causal_Diagnosis_Agent/situation_board/asset_rules.py`), which calls a reading inconsistent with a restored rig when a channel lies outside its range, cannot refute a restored rig.
- These two facts hold by construction of the range, not by the skill of an agent. Every check against the range reads the same range, for the agents and for the CausalDiagnosis MCP alike, so the effect on a comparison between designs has no known sign.
- `CausalDiagnosis/docs/dataset.md` states the property: "The normal range cannot raise a false alarm in the replay", with the reason, and adds that a range over the stable cycles of one block is narrower than the spread of the bench over a longer time.
- The tests `test_normal_ranges_are_the_band_quantiles_of_the_healthy_block_on_served_values` and `test_no_healthy_recording_is_outside_a_band_while_every_single_fault_recording_is_on_every_tier` (`CausalDiagnosis/environment/Causal_Diagnosis_Environment/tests/test_env.py`) and `test_on_the_min_to_max_bands_every_healthy_recording_passes_and_every_recording_of_a_fault_is_refuted` (`CausalDiagnosis/agents/Causal_Diagnosis_Agent/tests/test_causal_diagnosis_agent.py`) pin the rule.

## 3. The decision

The ranges stay as they are, taken over every healthy recording. The paper states their provenance: the range of a channel is the smallest to the largest value over the stable recordings of the healthy combination, the replay draws from the same recordings, and the healthy control and the repair verification without the diagnostics server are therefore true by construction on the replayed data. No conclusion is drawn from the alarms of the healthy state, since their absence follows from the construction of the range.

## 4. The alternative not taken

A leave-out range, taken over the healthy recordings that an episode does not replay, removes the in-sample property for the live cycles. It was not built, for three reasons.

- A smallest to largest range over n exchangeable recordings misses a new one on a given channel with probability 2/(n + 1), whatever the distribution. The healthy block of the shipped asset holds few stable recordings, so the range over the half that an episode does not replay is narrow, and a new healthy recording falls outside it on some channel in most episodes even when nothing is wrong. The healthy control would then raise alarms, and the repair verification without the diagnostics server would record correct repairs as refuted.
- It would not remove the property everywhere. The rows of AssetOpsBench serve the prehistory of the start before cycle 0, and the range over the recordings an episode does not replay is then the range of that prehistory, so on a row without a clock every reading of a fault-free start stays inside its own range.
- A wider rule (a tolerance interval or a pooled spread) needs a coverage level and a model of the spread that the data do not fix.

The leave-out would not change the label values, the grades or the fits, since no label rollout or fit reads the range; it would move the label code digest and the run identity. Keeping the in-sample range and stating it is the choice that changes no result and hides nothing.

## 5. Done criteria

1. No file under `CausalDiagnosis` changes for this design.
2. The three tests of section 2 stay green on every later tree, and a change of `BAND_QUANTILES` or of the set the range is taken over is a design of its own.
3. The paper's sentence on the provenance of the ranges matches section 3, checked when the paper and the code are compared, and the paper draws no conclusion from the alarms of the healthy state.
