"""The columns of AGENTS and STRATA that read the declarations of insufficient evidence beside the registered cells: the reward and the
success with the credit of a declaration at zero, and the coverage and the Top-1 of a predictor that abstains by declaring. They describe
and decide nothing, so each carries the interval of the registered cells and no difference, no p value and no Holm cell."""
from . import cell_statistics


# the reward and the success of the registered cells with a declaration scored zero (episode_fields.reward_zero_credit), then the
# coverage of a predictor that abstains by declaring and its Top-1 over the episodes that wrote a diagnosis
ZERO_CREDIT = ("reward_zero_credit", "success_zero_credit")
SELECTIVE = ("selective_coverage", "selective_top1")
COLUMNS = [f"{metric}{part}" for metric in (*ZERO_CREDIT, *SELECTIVE) for part in ("", "_low", "_high", "_n")]


def declaration_cells(episodes, ctx):
    """The cells of COLUMNS over the episodes of one row of AGENTS or STRATA: the summary of each metric that is a share or a mean
    of an episode, and for the selective Top-1 the episodes with the right diagnosis over the episodes with a diagnosis, a ratio
    of sums whose bootstrap resamples the blocks of all the episodes, so that which blocks hold a diagnosis moves the interval.
    The count beside that share is the diagnoses it divides over, and the cell is empty where no episode wrote one."""
    cells = {}
    for metric in (*ZERO_CREDIT, "selective_coverage"):
        cells.update(cell_statistics.summary(episodes, metric, ctx))
    cells.update(cell_statistics.ratio_of_sums(episodes, "diagnosis_all_correct", "diagnosed", "selective_top1", ctx))
    cells["selective_top1_n"] = sum(1 for e in episodes if cell_statistics.value(e, "diagnosed") == 1.0)
    return cells
