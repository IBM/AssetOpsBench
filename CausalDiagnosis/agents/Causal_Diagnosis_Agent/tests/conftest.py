"""The fixtures and hooks of the drivers' tests, shared with this folder, and the surfaces that a test of this folder builds a runner on."""
from CausalDiagnosis.agents.Causal_Diagnosis_Agent.tool_surfaces import RigSurface
from CausalDiagnosis.environment.Causal_Diagnosis_Environment import tool_contract
from CausalDiagnosis.experiments.episode_runners.tests.conftest import *  # noqa: F403
from CausalDiagnosis.experiments.episode_runners.tests.conftest import pytest_configure  # noqa: F401


def with_contract(surface, asset_id=None):
    """The surface holding the engine's tool contract of the asset, of the contract file for None, as the driver hands it over
    (agent_runs.causal_surface), since the agent's package reads no contract."""
    surface.asset, surface.contract = asset_id, tool_contract.load_contract(asset_id)
    return surface


def rig_surface():
    """The surface of the rig's own action server with the engine's contract, the default surface of a runner that a test builds."""
    return with_contract(RigSurface())
