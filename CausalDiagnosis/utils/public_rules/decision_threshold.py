"""E11, the threshold of one component (Heckerman, Breese and Rommelse 1995), as one rule for every reader of it: the decision
rule of the diagnostics server reports it, and the greedy reference policy of the environment commits at it on a row priced in
money, since the reference shares no model with the server. Standard library only."""


def one_component_threshold(c_test, c_unnecessary, c_misdiagnosis=0.0):
    """E11: with one uncertain component, one resolving test, a replacement that is unnecessary with probability 1 - p
    and a wrong diagnosis priced C_d, acting now is cheaper than testing when
    p >= 1 - C_t / (C_u + C_d). It shows what a fixed confidence cut stands for."""
    return 1 - c_test / (c_unnecessary + c_misdiagnosis)
