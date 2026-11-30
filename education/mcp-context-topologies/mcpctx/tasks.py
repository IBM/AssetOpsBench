"""Forty labeled routing tasks over the AssetOpsBench tool corpus.

These utterances were written for this teaching package. They follow the
phrasing conventions of AssetOpsBench scenarios (a natural operator request,
no tool names leaked into the text) but none is copied from the benchmark, so
learners who later run the real benchmark are not measuring memorization.

Each task carries:

``gold``        the qualified tool(s) that correctly answer it
``server``      the server the gold tool lives on
``difficulty``  ``easy``   one obvious tool, no near neighbors
                ``medium`` competing tools inside one server
                ``hard``   competing tools *across* servers

The ``hard`` tier is the point of the whole exercise. The corpus contains
three cross-server confusable clusters that arise naturally whenever you
aggregate independently authored servers:

* six tools that all sound like "list the sensors" - ``iot.measured_sensors``,
  ``iot.installed_sensors``, ``iot.sensor_coverage``, ``iot.sensor_stats``,
  ``vibration.list_vibration_sensors``, ``utilities.get_sensor_catalog``
* three tools that all sound like "look up failures" -
  ``fmsr.get_failure_modes``, ``wo.get_failure_codes``,
  ``utilities.get_failure_mode_catalog``
* three "catalog of assets" tools - ``iot.assets``, ``iot.asset_ids``,
  ``utilities.get_asset_catalog``

No single server author did anything wrong. The ambiguity is created by
aggregation, which is exactly why it cannot be fixed by editing one server.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Task:
    id: int
    text: str
    gold: tuple[str, ...]
    difficulty: str

    @property
    def gold_servers(self) -> set[str]:
        return {g.split(".", 1)[0] for g in self.gold}


TASKS: list[Task] = [
    # ---- easy: one plausible tool ------------------------------------------
    Task(1, "Which sites do we have data for?", ("iot.sites",), "easy"),
    Task(2, "List every asset registered at site MAIN.", ("iot.asset_ids",), "easy"),
    Task(3, "What is the newest reading from Chiller 6?", ("iot.latest_reading",), "easy"),
    Task(4, "How far back does the telemetry for Pump 3 go, and how many rows is it?",
         ("iot.stream_extent",), "easy"),
    Task(5, "Compute the FFT amplitude spectrum for the stored signal on Motor 01.",
         ("vibration.compute_fft_spectrum",), "easy"),
    Task(6, "Classify how severe the vibration on this machine is under ISO 10816.",
         ("vibration.assess_vibration_severity",), "easy"),
    Task(7, "What bearings are in the built-in geometry database?",
         ("vibration.list_known_bearings",), "easy"),
    Task(8, "Work out BPFO, BPFI, BSF and FTF for a 6205 bearing at 1780 rpm.",
         ("vibration.calculate_bearing_frequencies",), "easy"),
    Task(9, "Show me work order 41207 at site MAIN.", ("wo.get_workorder",), "easy"),
    Task(10, "What time is it right now?", ("utilities.current_date_time",), "easy"),
    Task(11, "How many models are in the catalog?", ("tsfm.count_models",), "easy"),
    Task(12, "Which standardized time-series tasks does the benchmark define?",
         ("tsfm.list_tasks",), "easy"),
    Task(13, "Give me the template for authoring a new model card.",
         ("tsfm.model_template",), "easy"),
    Task(14, "Retire model card ttm-r2-base; we are not using it any more.",
         ("tsfm.deprecate_model",), "easy"),

    # ---- medium: competing tools inside one server -------------------------
    Task(15, "I need a shortlist of models worth trying for anomaly detection on this asset.",
         ("tsfm.find_models", "tsfm.describe_candidates"), "medium"),
    Task(16, "Find any model in the catalog whose name mentions 'patch'.",
         ("tsfm.search_models",), "medium"),
    Task(17, "Pull the compact records for these three model ids.",
         ("tsfm.describe_models",), "medium"),
    Task(18, "Before we run anything, check that this model card actually loads.",
         ("tsfm.resolve_model",), "medium"),
    Task(19, "Which extractors are actually worth keeping for this series?",
         ("tsfm.select_features",), "medium"),
    Task(20, "Compute the scalar feature values for this series using the named extractors.",
         ("tsfm.extract_features",), "medium"),
    Task(21, "Fetch the persisted forecasting result with id fc-8812.",
         ("tsfm.get_result",), "medium"),
    Task(22, "What runs have we recorded against Chiller 9?", ("tsfm.list_runs",), "medium"),
    Task(23, "Chain these three recipes together so each one feeds the next.",
         ("tsfm.run_plan",), "medium"),
    Task(24, "How bad is the missing-data problem in this dataset, and can you give me a cleaned copy?",
         ("tsfm.data_quality",), "medium"),
    Task(25, "What is the estimated-versus-actual hour and cost variance on work order 41207?",
         ("wo.get_workorder_actuals_vs_planned",), "medium"),
    Task(26, "Break down what work order 41207 actually cost us in labor and materials.",
         ("wo.get_workorder_costs",), "medium"),
    Task(27, "What is the current backlog and overdue count for site MAIN?",
         ("wo.get_workorder_kpis",), "medium"),
    Task(28, "What is on the maintenance calendar for the next two weeks?",
         ("wo.get_schedule_calendar",), "medium"),
    Task(29, "What is technician LAB-114 currently on the hook for?",
         ("wo.get_my_assigned_workorders",), "medium"),
    Task(30, "Raise a work order for the condenser fouling we just found on Chiller 6.",
         ("wo.generate_work_order",), "medium"),
    Task(31, "Put technician LAB-114 on work order 41207.", ("wo.assign_technician",), "medium"),
    Task(32, "Which assets at this site have a discharge pressure sensor fitted?",
         ("iot.find_assets_by_sensors",), "medium"),

    # ---- hard: competing tools across servers ------------------------------
    Task(33, "What sensors are physically fitted to Chiller 6 according to the registry?",
         ("iot.installed_sensors",), "hard"),
    Task(34, "Which sensor channels actually show up in Chiller 6's telemetry stream?",
         ("iot.measured_sensors",), "hard"),
    Task(35, "How complete is the data for each sensor on Chiller 6 - where are the gaps?",
         ("iot.sensor_coverage",), "hard"),
    Task(36, "Which vibration channels can I analyze for Motor 01?",
         ("vibration.list_vibration_sensors",), "hard"),
    Task(37, "What sensor types does our reference catalog recognize in general?",
         ("utilities.get_sensor_catalog",), "hard"),
    Task(38, "What are the known failure modes for centrifugal chillers?",
         ("fmsr.get_failure_modes",), "hard"),
    Task(39, "Look up the FCC failure-code reference we use when closing work orders.",
         ("wo.get_failure_codes",), "hard"),
    Task(40, "What failure modes does the reference catalog list for each asset category?",
         ("utilities.get_failure_mode_catalog",), "hard"),
]

#: Groups of tools that are hard to tell apart from the utterance alone.
CONFUSABLE_CLUSTERS: dict[str, tuple[str, ...]] = {
    "list the sensors": (
        "iot.installed_sensors",
        "iot.measured_sensors",
        "iot.sensor_coverage",
        "iot.sensor_stats",
        "vibration.list_vibration_sensors",
        "utilities.get_sensor_catalog",
    ),
    "look up failures": (
        "fmsr.get_failure_modes",
        "wo.get_failure_codes",
        "utilities.get_failure_mode_catalog",
    ),
    "catalog of assets": (
        "iot.assets",
        "iot.asset_ids",
        "utilities.get_asset_catalog",
    ),
    "list the models": (
        "tsfm.list_models",
        "tsfm.search_models",
        "tsfm.find_models",
        "tsfm.describe_models",
        "tsfm.describe_candidates",
        "tsfm.count_models",
    ),
}


def by_difficulty(level: str) -> list[Task]:
    return [t for t in TASKS if t.difficulty == level]


def counts() -> dict[str, int]:
    return {lv: len(by_difficulty(lv)) for lv in ("easy", "medium", "hard")}


__all__ = ["Task", "TASKS", "CONFUSABLE_CLUSTERS", "by_difficulty", "counts"]
