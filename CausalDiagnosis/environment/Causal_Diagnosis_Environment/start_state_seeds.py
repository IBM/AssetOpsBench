"""Start states of an environment (CausalDiagnosis/docs/environment.md): the (combination, window start, entry offset)
triples that env.reset can enter. Every combination gives one window start and cap entry offsets, cap the recordings that the
source serves per combination (RecordingSource.cap), whatever the length of its block.
A seed is a count over the start states (env.start_of): the seed s enters the candidate c_i, i = s mod C, of the C start
combinations at its start state s div C, so round k, the seeds kC to kC + C - 1, holds every start combination once at its
start state k, and the first n seeds of a start, i, i + C and so on, enter its n start states once each. Round 0 holds the
reserved seed of every start, replicate r of the test set is round r, and no seed is drawn, pooled or searched.
A seed table maps every start state to the smallest seed whose reset reaches it, so an episode from any start state
replays through the public reset(seed); for a scenario record, an environment whose config allows its one combination,
the table lists the record's own seeds. An anchored start (config.start) fixes the state, so it needs no table.
Every scan reads the start state of a seed through env.start_of, which needs no reset, so a scan leaves the environment as
it found it, and it ends within a number of periods of the count, the seeds that enter every start state once, and the test
states of an environment are kept per environment, since its configuration and world never change."""
import math
import weakref
from fractions import Fraction

from CausalDiagnosis.datasets.splits.development_split import coverage_order, faulty_levels
from CausalDiagnosis.datasets.splits.train_test_folds import fault_folds


def combo_key(combination):
    """The key of a combination of condition levels in the tables of the starts, the label table and models.json: its levels
    joined by commas."""
    return ",".join(str(level) for level in combination)

REPLICATES = 5  # the start states of every start combination that the test set plays, one run of a grid line each
# the share of the test set that a grid plays unless told otherwise (pending_grid_lines.py, tables_from_runs/): one whole replicate
DEFAULT_FRACTION = "0.2"
# the agents of the wiring check: one run per preset proves the wiring, so on the test set such an agent plays the first replicate alone
WIRING_AGENTS = ("scripted",)
# the rule of the replicates, which run.json records, so that a run of another rule never stands for a replicate of a grid line
_KEPT = weakref.WeakKeyDictionary()  # environment -> {(table, arguments): the table}, for the life of the environment
REPLICATE_RULE = ("replicate r plays the seeds r x C to r x C + C - 1 of the configuration, every start combination once at its r-th "
                  "start state, and round 0, the seeds 0 to C - 1, is reserved")
# the rule of a cut look, which run.json records beside the fraction, so that a run of another rule never stands for its cells
FRACTION_RULE = ("a cut look plays replicate 1 on the first ceil(f x replicates x combinations) start combinations of an order that "
                 "the master seed shuffles, the combinations that add a faulty level no earlier one holds first")


def start_state(env):
    """(combination, window start, entry offset) of the current episode, read right after reset."""
    return env.initial, env.window_start, env.entry_offset


def _kept(env, name, args, compute):
    """compute(), kept for the environment under the name of the table and its arguments."""
    tables = _KEPT.setdefault(env, {})
    if (name, args) not in tables:
        tables[(name, args)] = compute()
    return tables[(name, args)]


def start_states(env):
    """Every (combination, window start, entry offset) that env.reset can draw."""
    return [(combo, w, e) for combo in env.candidates for w, e in env.source.starts(combo)]


def _period(env):
    """The seeds of one period of the count, which enters every start state once at least: C times the most start states of
    one start combination."""
    return len(env.candidates) * max(len(env.source.starts(combo)) for combo in env.candidates)


def combination_seeds(env, per_combination=1):
    """The per_combination smallest seeds whose reset enters each start combination of the environment, flat and in candidate
    order, the rounds 0 to per_combination - 1 of the count, the seeds i, i + C and so on of the start c_i, so that every line
    of a grid plays every combination its config allows under the same seeds."""
    count = len(env.candidates)
    return [i + k * count for i in range(count) for k in range(per_combination)]


def state_seeds(env):
    """{start combination c_i: its first n seeds i, i + C and so on below i + n x C, which enter its n start states once each in
    the order of source.starts}, the seeds of one rollout per start state."""
    count = len(env.candidates)
    return {combo: [i + k * count for k in range(len(env.source.starts(combo)))] for i, combo in enumerate(env.candidates)}


def sampled_combination_seeds(env, replicates=1):
    """The test set of a grid, the test set of the paper, flat in replicate order: replicate r is round r of the count, one seed
    per start combination in candidate order at its r-th start state, which every line plays under the same seeds. Round 0
    holds the reserved seed of every start, which combination_seeds plays, so the REPLICATES replicates of a start enter start
    states that differ from each other and from that of its reserved seed, since on a row without hidden processes the start
    state is the whole episode. A start whose rounds 0 to REPLICATES enter fewer distinct start states, a start with fewer than
    REPLICATES + 1 of them or the start of an anchored configuration, is refused by name."""
    if not 1 <= replicates <= REPLICATES:
        raise ValueError(f"the test set holds 1 to {REPLICATES} replicates of every start, got {replicates}")
    count = len(env.candidates)
    for i, combo in enumerate(env.candidates):
        entered = {_state_of(env, i + r * count) for r in range(REPLICATES + 1)}
        if len(entered) < REPLICATES + 1:
            raise ValueError(f"the seeds of the rounds 0 to {REPLICATES} enter {len(entered)} distinct start states of {list(combo)}, and the "
                             f"test set needs {REPLICATES + 1}, the state of its reserved seed and one per replicate")
    return [r * count + i for r in range(1, replicates + 1) for i in range(count)]


def replicate_seeds(env, replicate):
    """The seeds of one replicate of the evaluation set, one per start combination in candidate order, which one run of a grid
    line plays."""
    return sampled_combination_seeds(env, replicate)[(replicate - 1) * len(env.candidates):]


def fraction_plan(text, replicates=REPLICATES):
    """("whole", r) for a share r/replicates, which plays the replicates 1 to r as a grid plays them without a share, or ("cut", f)
    for a share below one replicate, a cut look of replicate 1. Any other share is refused with the two nearest whole shares, since
    a cut inside a later replicate gives the combinations of its prefix one episode more than the others, so every mean would
    weight the start combinations unequally. The test is exact, on a Fraction of the decimal text, and a share whose one written
    form (fraction_text) is not that value exactly is refused, so the units and the driver cut the same prefix."""
    if "/" in str(text):
        raise ValueError(f"the share {text} is written as a ratio: write it as a decimal, such as 0.05 or 0.4")
    try:
        f = Fraction(str(text))
    except (ValueError, ZeroDivisionError):
        raise ValueError(f"the share {text!r} is no number") from None
    if not 0 < f <= 1:
        raise ValueError(f"the share {text} lies outside (0, 1]")
    if Fraction(fraction_text(f)) != f:
        raise ValueError(f"the share {text} has no exact written form of six digits: write a shorter decimal")
    share = f * replicates
    if share.denominator == 1:
        return "whole", int(share)
    if share < 1:
        return "cut", f
    low, high = math.floor(share), math.ceil(share)
    raise ValueError(f"the share {text} cuts inside replicate {high} of {replicates}, which would weight its start combinations "
                     f"unequally: play {fraction_text(Fraction(low, replicates))} or {fraction_text(Fraction(high, replicates))}")


def fraction_text(f):
    """The one written form of a share, as the units of a grid carry it after --fraction."""
    return f"{float(f):g}"


def fraction_value(text):
    """The one stored form of a share, the float that run.json, the condition and the tables hold."""
    return float(Fraction(str(text)))


def cut_combinations(env, fraction, master_seed=42):
    """The start combinations of a cut look: the first ceil(f x REPLICATES x C) of the coverage order of the C candidates under
    the master seed, so a smaller cut lies inside a larger one and every row with the same candidates plays the same cells."""
    healthy = [env.config.healthy[c] for c in env.config.components]
    covering, rest = coverage_order(env.candidates, lambda combination: faulty_levels(combination, healthy), master_seed)
    return frozenset((covering + rest)[:math.ceil(Fraction(str(fraction)) * REPLICATES * len(env.candidates))])


def cut_seeds(env, seeds, fraction, master_seed=42):
    """The seeds of replicate 1 that a cut look plays, those whose start combination cut_combinations keeps, in their order. A fold
    line passes the seeds of its fold, so the prefix is cut over every combination before the fold filter."""
    kept = cut_combinations(env, fraction, master_seed)
    return [seed for seed in seeds if env.start_of(seed)[0] in kept]


def fold_line_empty(env, split, fold, fraction, master_seed=42):
    """Whether the line of the model of `fold` plays no episode at the share: a cut look whose prefix holds no combination of
    that fold. Such a line is not pending (pending_grid_lines.py) and no table expects its run (tables_from_runs/); a whole share gives
    every fold the combinations it holds out."""
    if fraction_plan(fraction)[0] == "whole":
        return False
    return not any(split[c][0] == fold for c in cut_combinations(env, fraction, master_seed) if c in split)


def training_start_states(env, split, fold):
    """The start states that the model of fold `fold` trains on, the one exclusion that the stream of
    the online loop of GEPA and the fine tuning share. split is the asset's registered split, {start combination: (fold, models
    that train on it)}, and the model of a fold is the model that holds that fold out: every start state of a combination whose
    models name the fold that no replicate of the test set plays, so no test episode enters training. The list includes the
    start state of the reserved seed, round 0, and those of the rounds after REPLICATES, since no test number scores those
    episodes."""
    _check_fold(split, fold)
    tested = _kept(env, "tested", (), lambda: frozenset(_state_of(env, seed) for seed in sampled_combination_seeds(env, REPLICATES)))
    trains = {combination for combination, (_f, models) in split.items() if fold in models}
    return [state for state in sorted(start_states(env)) if state[0] in trains and state not in tested]


def _state_of(env, seed):
    return env.start_of(seed)


def seed_table(env):
    """[(seed, combination, window start, entry offset)] in start-state order, each with the smallest seed reaching it, all of
    them within one period of the count."""
    wanted = set(start_states(env))
    first = {}
    for seed in range(_period(env)):
        first.setdefault(env.start_of(seed), seed)
        if len(first) == len(wanted):
            return [(first[s], *s) for s in sorted(first)]
    raise RuntimeError(f"the seeds 0 to {_period(env) - 1}, one period of the count, reach {len(first)} of the {len(wanted)} start states")


def split_folds(split):
    """The folds of a registered split, 1 to K, each holding the test starts of the model that holds it out."""
    return tuple(sorted({fold for fold, _models in split.values()}))


def _check_fold(split, fold):
    if fold not in split_folds(split):
        raise ValueError(f"the registered split names the folds {split_folds(split)}, got {fold!r}")


def combination_atoms(env, combination):
    """The fault atoms of a start combination, (component, level) for every component off its healthy level, in the
    component order of the config."""
    return tuple((c, level) for c, level in zip(env.config.components, combination) if level != env.config.healthy[c])


def combination_folds(env, k, seed):
    """{start combination: (fold, models that train on it)}, the general rule of CausalDiagnosis/datasets/splits/train_test_folds.py
    on the start combinations of env with K folds, which write_training_split.py registers per asset before any run. A repair of the
    rig only returns a component to healthy, so the folds are closed under repair."""
    starts = {combination: combination_atoms(env, combination) for combination in sorted(env.candidates)}
    return fault_folds(starts, list(env.config.components), k, seed)[0]


def fold_replicate_seeds(env, split, replicate, fold):
    """The seeds of one replicate of the test set that the model of `fold` plays: those of the
    combinations of that fold, the fold the model holds out, in candidate order, so the K models together play each replicate
    once and no model plays a combination it trained on. A configuration with a start that the registered split does not hold
    is refused, since no model of the split is judged on that start."""
    _check_fold(split, fold)
    outside = [combination for combination in env.candidates if combination not in split]
    if outside:
        raise ValueError(f"{outside[0]} is no start of the registered split, so no model of the split plays this configuration")
    seeds = replicate_seeds(env, replicate)
    return [seed for seed, combination in zip(seeds, env.candidates) if split[combination][0] == fold]


def reserved_seeds(env):
    """The seeds that no training episode plays, round 0, the reserved seed of every start, so that training never replays the
    episode of a reserved seed, while it may share its start state."""
    return set(combination_seeds(env, 1))


def training_seeds(env, split, sample, fold):
    """The seeds of training sample `sample` of one fold, counted from 1, one per training start state of the fold in the order
    of training_start_states: the sample-th smallest seed that enters at the state and is no reserved seed, so the samples of a
    state are distinct episodes. Every period of the count enters every start state and round 0 lies in the first period, so
    sample + 1 periods hold them."""
    if sample < 1:
        raise ValueError(f"the training samples count from 1, got {sample}")
    states = training_start_states(env, split, fold)
    reserved = reserved_seeds(env)
    found = {state: [] for state in states}
    for seed in range((sample + 1) * _period(env)):
        if all(len(seeds) == sample for seeds in found.values()):
            break
        if seed in reserved:
            continue
        state = _state_of(env, seed)
        if state in found and len(found[state]) < sample:
            found[state].append(seed)
    return [found[state][sample - 1] for state in states]


def training_stream(env, split, count, fold, first_seed=0, skip_per_state=0):
    """The stream of the online loop of GEPA on one fold: at most count seeds from first_seed on in seed order, each entering
    at a training start state of the fold and none reserved, the pool that the fine tuning of the fold samples from as well. Per
    training start state the first skip_per_state such seeds are passed over, counted from seed 0 whatever first_seed is: they
    are the seeds that training_seeds gives to the samples 1 to skip_per_state of that state, so a stream that passes over every
    sample of the fine tuning shares no seed with it. Every period of the count enters every training start state once at
    least and round 0 lies in the first period, so the passed over seeds end within skip_per_state + 1 periods and every later
    period adds a seed to the stream, and the scan ends there."""
    states = set(training_start_states(env, split, fold))
    reserved = reserved_seeds(env)
    seeds, passed_over = [], dict.fromkeys(states, 0)
    period = _period(env)
    for seed in range(0 if skip_per_state else first_seed, max(first_seed, (skip_per_state + 1) * period) + count * period):
        if len(seeds) == count:
            break
        if seed in reserved:
            continue
        state = _state_of(env, seed)
        if state not in passed_over:
            continue
        if passed_over[state] < skip_per_state:
            passed_over[state] += 1
        elif seed >= first_seed:
            seeds.append(seed)
    return seeds
