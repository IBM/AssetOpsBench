"""Start states, the count of the seeds over them and the seed table (CausalDiagnosis/environment/Causal_Diagnosis_Environment/start_state_seeds.py)
on the v2 environment."""
import dataclasses
import json

import pytest

from CausalDiagnosis.datasets.dataset_loader import recordings as records
from CausalDiagnosis.datasets.tests.conftest import tiny, tiny_data, tiny_recordings  # noqa: F401
from CausalDiagnosis.environment.Causal_Diagnosis_Environment import layers
from CausalDiagnosis.environment.Causal_Diagnosis_Environment import start_state_seeds as sampler
from CausalDiagnosis.datasets.dataset_loader.evidence_source import block_cap
from CausalDiagnosis.environment.Causal_Diagnosis_Environment.env import HydraulicRigEnv
from CausalDiagnosis.environment.Causal_Diagnosis_Environment.episode_config import EpisodeConfig
from CausalDiagnosis.environment.Causal_Diagnosis_Environment.start_state_seeds import combination_seeds, sampled_combination_seeds, seed_table, start_state, start_states
from CausalDiagnosis.utils.paths import CONFIGS, preset_files

def replays(env, table):
    for seed, combo, w, e in table:
        env.reset(seed)
        if start_state(env) != (combo, w, e):
            return False
    return True


def test_a_seed_table_lists_every_start_state_once_and_each_seed_replays_its_start_state(make_env, world):
    cycles, blocks = world
    env = make_env(fault_rule={"min_faulty": 1, "max_faulty": 1})
    table = seed_table(env)
    assert [(c, w, e) for _, c, w, e in table] == sorted(start_states(env)) and replays(env, table)
    per_combination = [sum(1 for _, c, _, _ in table if c == combo) for combo in env.candidates]
    assert per_combination == [block_cap(blocks) for _combo in env.candidates]  # every window starts at 0, whatever the length of the block


def test_a_record_environment_has_its_own_seed_table(make_env):
    for combo in ((100, 100, 0, 90), (3, 100, 0, 130), (3, 73, 0, 130)):
        env = make_env(allowed=[list(combo)])
        table = seed_table(env)
        assert {c for _, c, _, _ in table} == {combo} and len(table) == len(start_states(env)) and replays(env, table)


def test_combination_seeds_draws_every_candidate_the_asked_number_of_times_with_its_smallest_seeds(make_env):
    env = make_env(fault_rule={"min_faulty": 1, "max_faulty": 2})
    seeds = combination_seeds(env, 2)
    drawn = []
    for seed in seeds:
        env.reset(seed)
        drawn.append(env.initial)
    assert len(seeds) == 2 * len(env.candidates) and sorted(set(seeds)) == sorted(seeds)
    assert drawn == [combo for combo in env.candidates for _ in range(2)]
    smaller = [s for s in range(max(seeds) + 1) if s not in seeds]
    for seed in smaller:  # every skipped seed draws a combination that already had its two smaller seeds
        env.reset(seed)
        assert sum(1 for s in seeds if s < seed and drawn[seeds.index(s)] == env.initial) == 2


def _state(env, seed):
    env.reset(seed)
    return start_state(env)


def test_every_start_plays_its_replicates_at_distinct_start_states_in_replicate_order_and_they_replay(make_env):
    """The five replicates of a start are five distinct start states of its block, one entry offset each, flat
    in replicate order (every start under the first replicate, then every start under the second), and replicate_seeds names
    the seeds of the one replicate that one run of a grid line plays."""
    env = make_env()
    n = len(env.candidates)
    five = sampled_combination_seeds(env, sampler.REPLICATES)
    assert sampler.REPLICATES == 5 and len(five) == 5 * n and five[:n] == sampled_combination_seeds(env)
    assert [sampler.replicate_seeds(env, k) for k in range(1, 6)] == [five[(k - 1) * n:k * n] for k in range(1, 6)]
    assert sampled_combination_seeds(env, 3) == five[:3 * n] and sampled_combination_seeds(env, 5) == five
    for i, combo in enumerate(env.candidates):
        states = [_state(env, seed) for seed in five[i::n]]
        assert {state[0] for state in states} == {combo} and len(set(states)) == 5
    with pytest.raises(ValueError, match="replicates"):
        sampled_combination_seeds(env, 6)


def test_training_plays_the_start_states_of_its_fold_that_no_replicate_of_the_test_set_plays(make_env):
    """The one exclusion that the stream of the online loop of GEPA and the fine tuning share: the start states of
    the combinations that the model of a fold trains on that no replicate of the test set plays, the cap of every block less
    REPLICATES, 70 per model on its 14 training combinations of hyd_1, the episodes of the reserved seeds among them, since no test number scores the
    episode of a reserved seed. The split is the rule with K = 2 and seed 0, the rig's registered file."""
    env = make_env()
    n = len(env.candidates)
    five = sampled_combination_seeds(env, sampler.REPLICATES)
    tested = {_state(env, seed) for seed in five}
    folds = sampler.combination_folds(env, 2, 0)
    development = combination_seeds(env, 1)
    for fold in sampler.split_folds(folds):
        trains = [combo for combo in env.candidates if fold in folds[combo][1]]
        every = {state for state in start_states(env) if state[0] in trains}
        training = sampler.training_start_states(env, folds, fold)
        assert training == sorted(training) and len(training) == len(set(training)) == (block_cap(env.source.blocks) - sampler.REPLICATES) * len(trains) == 70
        assert not set(training) & tested and set(training) | (tested & every) == every
        assert {_state(env, development[i]) for i, combo in enumerate(env.candidates) if combo in trains} <= set(training)
    assert len(five) == sampler.REPLICATES * n



# ----- the start state of a seed without a reset, and the scans that read it -----

SEEDS_CHECKED = 300
RESTRICTED = {"fault_rule": {"min_faulty": 1, "max_faulty": 1}, "allowed": [[3, 100, 0, 130], [100, 100, 0, 90], [100, 73, 0, 130]]}


def _starts_agree(build):
    """start_of on an environment before any reset, on one after the reset of another seed and after its own reset gives
    the state that reset(seed) reaches, for the first SEEDS_CHECKED seeds."""
    drawn, reached, mixed = build(), build(), build()
    before = [drawn.start_of(seed) for seed in range(SEEDS_CHECKED)]
    states = []
    for seed in range(SEEDS_CHECKED):
        reached.reset(seed)
        states.append(start_state(reached))
    after = []
    for seed in range(SEEDS_CHECKED):
        mixed.reset((seed + 1) % SEEDS_CHECKED)
        after.append(mixed.start_of(seed))
    return before == states == after == [reached.start_of(seed) for seed in range(SEEDS_CHECKED)]


def test_the_start_of_a_seed_is_the_start_that_its_reset_reaches(world, tiny, tiny_recordings):
    cycles, blocks = world
    presets = sorted(preset_files(CONFIGS).values())
    assert presets
    for path in presets:
        config = layers.compose(json.loads(path.read_text(encoding="utf-8")))
        assert _starts_agree(lambda: HydraulicRigEnv(cycles, blocks, config)), path.name
    tiny_cycles = records.load_cycles(tiny_recordings, tiny)
    assert _starts_agree(lambda: HydraulicRigEnv(tiny_cycles, records.build_blocks(tiny_cycles), tiny.default_config()))


def test_two_environments_keep_their_own_start_states(make_env):
    """The same seed on two configurations with different start sets reaches two states, each the state of its own reset,
    so a store of start states shared between environments fails."""
    full, few = make_env(), make_env(**RESTRICTED)
    differing = [seed for seed in range(50) if full.start_of(seed) != few.start_of(seed)]
    assert differing
    for env in (full, few):
        for seed in differing:
            env.reset(seed)
            assert env.start_of(seed) == start_state(env)


# ----- the count of the seeds over the start states -----

class _UnequalSource:
    """The recorded source with fewer start states on some combinations, the first counts[c] of starts(c), so that a configuration
    whose combinations hold unequal numbers of start states, which no asset of the fork has, plays through reset."""

    def __init__(self, inner, counts):
        self._inner, self._counts = inner, counts

    def starts(self, combination):
        return self._inner.starts(combination)[:self._counts[combination]]

    def __getattr__(self, name):
        return getattr(self._inner, name)


def _unequal_env(make_env, least=1, **overrides):
    """An environment of the recordings whose i-th start holds least + i mod (cap - least + 1) start states, cap the entry
    offsets of the recordings."""
    env = make_env(**overrides)
    cap = block_cap(env.source.blocks)
    env.source = _UnequalSource(env.source, {combo: least + i % (cap - least + 1) for i, combo in enumerate(env.candidates)})
    return env


def _tiny_env(tiny, tiny_recordings, **overrides):
    cycles = records.load_cycles(tiny_recordings, tiny)
    return HydraulicRigEnv(cycles, records.build_blocks(cycles), dataclasses.replace(tiny.default_config(), **overrides))


def _most_states(env):
    return max(len(env.source.starts(combo)) for combo in env.candidates)


def test_consecutive_seeds_count_the_start_states_in_rounds(make_env, tiny, tiny_recordings):
    """The seed s enters the start c_i, i = s mod C, at its (s div C mod n_i)-th start state of the n_i that source.starts lists:
    the first n_i seeds of a start enter its start states once each in that order, a round of C seeds holds every start once, the
    seeds 0 to C x n - 1 reach every start state, n the most start states of a start, each once where the counts are equal, and
    a seed one period later enters the same state there. An anchored configuration keeps its state for every seed, and a negative
    seed is refused by name. On the two assets of the tests and on a source whose starts hold unequal numbers of start states."""
    envs = {"hyd_1": make_env(), "tiny": _tiny_env(tiny, tiny_recordings), "unequal": _unequal_env(make_env)}
    for name, env in envs.items():
        count, most = len(env.candidates), _most_states(env)
        equal = all(len(env.source.starts(combo)) == most for combo in env.candidates)
        assert equal == (name != "unequal"), name
        for i, combo in enumerate(env.candidates):
            own = env.source.starts(combo)
            assert [env.start_of(i + k * count) for k in range(len(own))] == [(combo, *state) for state in own], name
        for k in range(most + 1):
            assert [env.start_of(seed)[0] for seed in range(k * count, (k + 1) * count)] == env.candidates, name
        reached = [env.start_of(seed) for seed in range(count * most)]
        assert set(reached) == set(start_states(env)), name
        if equal:
            assert len(set(reached)) == len(reached) and [env.start_of(seed + count * most) for seed in range(count * most)] == reached, name
        with pytest.raises(ValueError, match="count the start states from 0"):
            env.start_of(-1)
    combo, window, entry = envs["hyd_1"].start_of(len(envs["hyd_1"].candidates) + 1)
    pinned = make_env(start={"combination": list(combo), "entry_offset": entry})
    assert {pinned.start_of(seed) for seed in range(2 * len(pinned.candidates))} == {(combo, window, entry)}
    with pytest.raises(ValueError, match="distinct start states"):
        sampled_combination_seeds(pinned)


def _played(env, seed):
    """The log of the oracle policy's episode of the seed without the configuration it names, and its first envelope."""
    from CausalDiagnosis.environment.reference_policies.policies import OraclePolicy, run_episode

    first = env.reset(seed)
    log = run_episode(env, OraclePolicy(env), seed)
    return first, [{key: value for key, value in entry.items() if key != "config"} for entry in log]


def test_reset_equals_the_anchored_episode_of_the_counted_state(world, tiny, tiny_recordings):
    """reset(s) plays the episode that the configuration anchored at the state start_of(s) plays for the same seed, the first
    envelope and every entry of the oracle's log alike but the configuration that the log names: the count draws nothing, so the
    generator of the episode makes its first draw at the degradation schedule, as in an anchored episode. On every row of the
    ladder, on the scheduled configuration, whose degradation schedule draws, so that a draw of the generator before it would
    change the episode, and on the tiny asset, for seeds of round 0, of a replicate and past the period of the count."""
    from CausalDiagnosis.experiments.episode_runners.run_configuration import load_config

    cycles, blocks = world
    rows = [(cycles, blocks, layers.compose({"layers": list(layers.LADDER[1:k])})) for k in range(1, len(layers.LADDER) + 1)]
    scheduled, drawn = load_config("scheduled")[1], []
    rows.append((cycles, blocks, scheduled))
    tiny_cycles = records.load_cycles(tiny_recordings, tiny)
    rows.append((tiny_cycles, records.build_blocks(tiny_cycles), tiny.default_config()))
    for row_cycles, row_blocks, config in rows:
        env = HydraulicRigEnv(row_cycles, row_blocks, config)
        count = len(env.candidates)
        for seed in (0, count - 1, count, sampler.REPLICATES * count + 1, count * _most_states(env) + 2):
            combo, _window, entry = env.start_of(seed)
            anchored = HydraulicRigEnv(row_cycles, row_blocks, dataclasses.replace(config, start={"combination": list(combo), "entry_offset": entry}))
            if config is scheduled:  # the generator draws the schedule after the start alike, counted or anchored
                env.reset(seed)
                anchored.reset(seed)
                assert env.clock.schedule == anchored.clock.schedule, seed
                drawn.append(bool(env.clock.schedule))
            assert _played(env, seed) == _played(anchored, seed), (config.layers if hasattr(config, "layers") else config.asset_id, seed)
    assert any(drawn)  # the scheduled row drew a schedule, so a draw of the generator before it would change the episode


def test_a_seed_enters_the_same_start_on_every_row_of_the_ladder(world):
    """The rows of the ladder of the environment table share their start combinations, so a seed enters the same start state on
    every row, as start_of and as a reset reach it, and the rows of one seed differ by their layers alone."""
    cycles, blocks = world
    rows = [HydraulicRigEnv(cycles, blocks, layers.compose({"layers": list(layers.LADDER[1:k])})) for k in range(1, len(layers.LADDER) + 1)]
    seeds = range(len(rows[0].candidates) * (_most_states(rows[0]) + 1))
    first = [rows[0].start_of(seed) for seed in seeds]
    for row in rows:
        assert row.candidates == rows[0].candidates and [row.start_of(seed) for seed in seeds] == first
        for seed in seeds[::7]:
            row.reset(seed)
            assert start_state(row) == first[seed]


class _ThroughReset:
    """The start state of a seed as its reset reaches it, each seed reset once, for the naive scans below."""

    def __init__(self, env):
        self.env, self.seen = env, {}

    def __call__(self, seed):
        if seed not in self.seen:
            self.env.reset(seed)
            self.seen[seed] = start_state(self.env)
        return self.seen[seed]


def _far(env):
    """A bound of the naive scans, fifty times the start states, far beyond the periods of the count that bound the scans."""
    return 50 * len(start_states(env))


def _naive_combination_seeds(env, state_of, per_combination):
    found = {combo: [] for combo in env.candidates}
    for seed in range(_far(env)):
        seeds = found[state_of(seed)[0]]
        if len(seeds) < per_combination:
            seeds.append(seed)
        if all(len(s) == per_combination for s in found.values()):
            return [seed for combo in env.candidates for seed in found[combo]]
    raise AssertionError("the naive scan found too few seeds")


def _naive_replicates(env, state_of, replicates):
    """{start combination: its replicates}: the r-th is the smallest seed of the start after the earlier ones that enters at a start
    state that neither its reserved seed, its smallest seed, nor an earlier replicate enters."""
    out, played = {combo: [] for combo in env.candidates}, {}
    for seed in range(_far(env)):
        state = state_of(seed)
        if state[0] not in played:
            played[state[0]] = {state}  # the reserved seed of the start
        elif len(out[state[0]]) < replicates and state not in played[state[0]]:
            out[state[0]].append(seed)
            played[state[0]].add(state)
        if all(len(seeds) == replicates for seeds in out.values()):
            return out
    raise AssertionError("the naive scan found too few replicates")


def _naive_seed_table(env, state_of):
    wanted, first = set(start_states(env)), {}
    for seed in range(_far(env)):
        first.setdefault(state_of(seed), seed)
        if len(first) == len(wanted):
            return [(first[s], *s) for s in sorted(first)]
    raise AssertionError("the naive scan reached too few start states")


def _naive_training_seeds(env, state_of, split, sample, fold):
    states = sampler.training_start_states(env, split, fold)
    reserved = set(_naive_combination_seeds(env, state_of, 1))
    found = {state: [] for state in states}
    for seed in range(_far(env)):
        if all(len(seeds) == sample for seeds in found.values()):
            return [found[state][-1] for state in states]
        state = state_of(seed)
        if seed not in reserved and state in found and len(found[state]) < sample:
            found[state].append(seed)
    raise AssertionError("the naive scan found too few training seeds")


def _naive_training_stream(env, state_of, split, count, fold, first_seed, skip_per_state):
    states = set(sampler.training_start_states(env, split, fold))
    reserved = set(_naive_combination_seeds(env, state_of, 1))
    seeds, passed_over = [], dict.fromkeys(states, 0)
    for seed in range(_far(env)):
        if len(seeds) == count:
            break
        state = state_of(seed)
        if seed in reserved or state not in states:
            continue
        if passed_over[state] < skip_per_state:
            passed_over[state] += 1
        elif seed >= first_seed:
            seeds.append(seed)
    return seeds


def test_replicate_r_is_round_r_and_equals_a_naive_scan(make_env, tiny, tiny_recordings):
    """Replicate r of the test set is round r of the count, the seeds r x C to r x C + C - 1, and round 0 holds the reserved seeds;
    the replicates of a start enter distinct start states, none that of its reserved seed; and the seeds equal the naive scan
    through reset for the r-th smallest seed of a start off the state of its reserved seed and off the earlier replicates. A start
    with fewer than REPLICATES + 1 start states is refused by name, so no replicate repeats a start state."""
    replicates = sampler.REPLICATES
    envs = {"hyd_1": make_env(), "restricted": make_env(**RESTRICTED), "tiny": _tiny_env(tiny, tiny_recordings),
            "unequal": _unequal_env(make_env, least=replicates + 1)}
    for name, env in envs.items():
        count, state_of = len(env.candidates), _ThroughReset(env)
        seeds = sampled_combination_seeds(env, replicates)
        assert seeds == list(range(count, (replicates + 1) * count)), name
        assert seeds == [seed for r in range(1, replicates + 1) for seed in sampler.replicate_seeds(env, r)], name
        assert combination_seeds(env, 1) == sorted(sampler.reserved_seeds(env)) == list(range(count)), name
        naive = _naive_replicates(env, state_of, replicates)
        assert [naive[combo][r] for r in range(replicates) for combo in env.candidates] == seeds, name
        for i, combo in enumerate(env.candidates):
            states = [state_of(seed) for seed in (i, *seeds[i::count])]
            assert {state[0] for state in states} == {combo} and len(set(states)) == replicates + 1, name
    with pytest.raises(ValueError, match="distinct start states"):
        sampled_combination_seeds(_unequal_env(make_env, least=replicates))


def test_recordings_whose_shortest_block_holds_replicates_recordings_are_refused_and_one_more_is_counted(world):
    """On the recordings themselves, not a source that hides start states: blocks cut to REPLICATES recordings give every start
    REPLICATES start states, one too few for its reserved seed and REPLICATES replicates on distinct states, and the count
    refuses them by name, while blocks of REPLICATES + 1 recordings are counted in full."""
    cycles, blocks = world
    replicates = sampler.REPLICATES
    short = HydraulicRigEnv(cycles, {combo: block[:replicates] for combo, block in blocks.items()}, EpisodeConfig())
    assert short.source.cap == replicates
    with pytest.raises(ValueError, match="distinct start states"):
        sampled_combination_seeds(short, replicates)
    enough = HydraulicRigEnv(cycles, {combo: block[:replicates + 1] for combo, block in blocks.items()}, EpisodeConfig())
    assert len(sampled_combination_seeds(enough, replicates)) == replicates * len(enough.candidates)


def test_the_test_set_is_the_same_for_two_master_seeds():
    """The master seed orders the combinations of a cut look alone: a run of --starts sampled plays the seeds of the count on
    every replicate under two master seeds, on the line of the agent without training and on the line of each fold."""
    pytest.importorskip("mcp")
    from CausalDiagnosis.experiments.episode_runners import run_episodes
    from CausalDiagnosis.experiments.episode_runners.run_configuration import load_config, load_world

    _facts, cycles, blocks = load_world()
    config = load_config("static")[1]
    env = HydraulicRigEnv(cycles, blocks, config)
    split = sampler.combination_folds(env, 2, 0)

    def seeds(*extra):
        return run_episodes.planned_episodes.chosen_seeds(run_episodes.build_parser().parse_args(["--config", "static", "--agent", "causal",
                                                                                                    "--starts", "sampled", *extra]), config, cycles, blocks)

    for replicate in range(1, sampler.REPLICATES + 1):
        line = ("--replicate", str(replicate))
        assert seeds(*line, "--master-seed", "42") == seeds(*line, "--master-seed", "7") == sampler.replicate_seeds(env, replicate)
        for fold in sampler.split_folds(split):
            trained = (*line, "--training-variant", "ft", "--training-fold", str(fold))
            assert seeds(*trained, "--master-seed", "42") == seeds(*trained, "--master-seed", "7")


@pytest.mark.parametrize("build", ["default", "restricted", "unequal"])
def test_the_bounded_scans_equal_a_naive_scan_through_reset(make_env, build):
    """combination_seeds, seed_table, training_seeds of three samples and training_stream, from seed 0 and from a first seed past
    the period of the count, with and without seeds passed over per state, end within the periods of the count and give the seeds
    of the naive scans through reset with a far larger bound, on the default configuration, on one with a restricted start set and
    on a source whose starts hold unequal numbers of start states."""
    builders = {"default": lambda: make_env(), "restricted": lambda: make_env(**RESTRICTED),
                "unequal": lambda: _unequal_env(make_env, least=sampler.REPLICATES + 1)}
    scan, naive = builders[build](), builders[build]()
    state_of = _ThroughReset(naive)
    split = sampler.combination_folds(make_env(), 2, 0)
    period = len(scan.candidates) * _most_states(scan)
    assert combination_seeds(scan, 3) == _naive_combination_seeds(naive, state_of, 3)
    assert seed_table(scan) == _naive_seed_table(naive, state_of)
    for fold in sampler.split_folds(split):
        trains = bool(sampler.training_start_states(scan, split, fold))
        for sample in (1, 2, 3):
            assert sampler.training_seeds(scan, split, sample, fold) == _naive_training_seeds(naive, state_of, split, sample, fold), (fold, sample)
        for first_seed, skip in ((0, 0), (0, 2), (period + 7, 0), (period + 7, 2)):
            stream = sampler.training_stream(scan, split, 40, fold, first_seed, skip_per_state=skip)
            assert stream == _naive_training_stream(naive, state_of, split, 40, fold, first_seed, skip), (fold, first_seed, skip)
            assert len(stream) == (40 if trains else 0) and all(seed >= first_seed for seed in stream)
