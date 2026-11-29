"""The recording source of the recorded levels kind (CausalDiagnosis/datasets/dataset_loader/evidence_source.py) on worlds of the tiny asset: a served
reading is formatted once per source and handed out as a copy, and the tables of a world, the normal ranges and the start
set, belong to the very objects of that world. The recordings served per combination are the shortest stable block of the
world, and a block too short for two segments is refused by name. No test needs the facts file."""
import random
import re

import pytest

from CausalDiagnosis.datasets.splits import development_split
from CausalDiagnosis.datasets.dataset_loader import evidence_source as evidence, recordings as records
from CausalDiagnosis.datasets.dataset_loader.evidence_source import RecordingSource
from CausalDiagnosis.environment.Causal_Diagnosis_Environment.env import HydraulicRigEnv

from CausalDiagnosis.datasets.tests.conftest import write_recordings


def _world(profile, path):
    cycles = records.load_cycles(path, profile)
    return cycles, records.build_blocks(cycles)


def _cut(blocks, lengths):
    """The blocks cut to the lengths, taken in turn over the combinations in sorted order."""
    return {c: blocks[c][:lengths[i % len(lengths)]] for i, c in enumerate(sorted(blocks))}


def _served(source, combination, entry):
    """The prehistory and the live window that the source serves to an episode entering the combination at the entry offset."""
    source.forget()
    source.open(combination, 0, random.Random(0), entry)
    return source.prehistory(combination), list(source.window["cycles"])


def _every_served(source, blocks):
    return {(c, entry): _served(source, c, entry) for c in sorted(blocks) for _start, entry in source.starts(c)}


def test_a_served_reading_is_a_copy_and_a_second_source_serves_its_own(tiny, tmp_path):
    """Changing the dict that a read returned does not change the next read of that recording, and two sources over two
    worlds whose recordings differ under the same indices serve their own values."""
    worlds = [_world(tiny, write_recordings(tmp_path / f"{seed}.jsonl", tiny, seed=seed)) for seed in (0, 1)]
    sources = [RecordingSource(tiny, {c.index: c for c in cycles}, blocks) for cycles, blocks in worlds]
    channels = tuple(tiny.channels)
    index = worlds[0][1][tiny.healthy_state()][0]
    served = sources[0].served_values(index, channels)
    served[next(iter(served))] = -1.0
    for source, (cycles, _blocks) in zip(sources, worlds):
        expected = evidence.served_values(next(c for c in cycles if c.index == index), channels, tiny)
        assert source.served_values(index, channels) == expected
    assert sources[0].served_values(index, channels) != sources[1].served_values(index, channels)


def test_two_worlds_have_their_own_bands_and_start_sets(tiny, tmp_path):
    """Two worlds of the tiny asset, the second with other recordings and one test combination removed, give environments
    whose normal ranges and start candidates are those that the world's own recordings give, whichever was built first and
    when one is built again. A store kept by the profile alone, or by the blocks alone, fails."""
    one = _world(tiny, write_recordings(tmp_path / "one.jsonl", tiny, seed=0))
    cycles, blocks = _world(tiny, write_recordings(tmp_path / "two.jsonl", tiny, seed=1))
    config = tiny.default_config()
    removed = next(k for k in RecordingSource(tiny, {c.index: c for c in cycles}, blocks).start_candidates(config) if k != tiny.healthy_state())
    two = ([c for c in cycles if c.combo != removed], {k: v for k, v in blocks.items() if k != removed})

    def own(world):
        source = RecordingSource(tiny, {c.index: c for c in world[0]}, world[1])
        moved = development_split.moved_to_development(tiny, world[1])
        return source._normal_ranges(), sorted(k for k in world[1] if config.within_fault_rule(k) and k not in moved)

    expected = {name: own(world) for name, world in (("one", one), ("two", two))}
    assert expected["one"] != expected["two"] and removed not in expected["two"][1]
    for name, world in (("one", one), ("two", two), ("one", one), ("two", two)):
        env = HydraulicRigEnv(*world, config)
        assert (env.normal_ranges, env.candidates) == expected[name], name


def test_cap_is_the_shortest_stable_block_on_mixed_lengths(tiny, tmp_path):
    """On blocks of 7, 10 and 19 stable recordings, and of 19 and 10, the cap is the shortest length and a segment half of it,
    rounded down. Every combination serves exactly cap entry offsets, and each entry offset serves two disjoint segments taken
    from the first cap recordings of its block, so an odd cap leaves one recording of every start state unserved. Recordings
    appended to a block that is not the shortest change nothing that any entry offset serves."""
    cycles, blocks = _world(tiny, write_recordings(tmp_path / "long.jsonl", tiny, stable=25))
    by_index = {c.index: c for c in cycles}
    for lengths in ((7, 10, 19), (19, 10)):
        cut = _cut(blocks, lengths)
        source = RecordingSource(tiny, by_index, cut)
        cap = min(len(block) for block in cut.values())
        assert (source.cap, source.segment) == (cap, cap // 2) and cap == min(lengths)
        served = _every_served(source, cut)
        for combination in cut:
            assert source.starts(combination) == [(0, entry) for entry in range(cap)]
        for (combination, _entry), (before, live) in served.items():
            assert len(before) == len(live) == source.segment and not set(before) & set(live)
            assert set(before) | set(live) <= set(cut[combination][:cap])
        longer = next(c for c in sorted(cut) if len(cut[c]) > cap)
        grown = {**cut, longer: blocks[longer]}
        assert len(grown[longer]) > len(cut[longer]) and _every_served(RecordingSource(tiny, by_index, grown), grown) == served


def test_a_block_below_two_recordings_is_refused_by_name(tiny, tmp_path):
    """A shortest block of no recording or of one, whose segment would hold none, is refused when the source is built, naming
    the first such combination in sorted order and its length; a shortest block of two serves segments of one."""
    cycles, blocks = _world(tiny, write_recordings(tmp_path / "cycles.jsonl", tiny))
    by_index = {c.index: c for c in cycles}
    first, second = sorted(blocks)[1], sorted(blocks)[-1]
    for n in (0, 1):
        with pytest.raises(ValueError, match=re.escape(f"of {first}, holds {n} recordings")):
            RecordingSource(tiny, by_index, {**blocks, second: blocks[second][:n], first: blocks[first][:n]})
    source = RecordingSource(tiny, by_index, {**blocks, first: blocks[first][:2]})
    assert (source.cap, source.segment) == (2, 1)
