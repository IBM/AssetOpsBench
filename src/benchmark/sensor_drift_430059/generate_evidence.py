"""Extract both physical explanations from the existing SDTS development case."""

import json
import subprocess
import sys
from pathlib import Path


repo = Path(sys.argv[1]).resolve()
output_dir = Path(__file__).resolve().parent
source_commit = subprocess.check_output(
    ["git", "-C", str(repo), "rev-parse", "--short=8", "HEAD"], text=True
).strip()
sys.path.insert(0, str(repo / "experiments" / "oracle"))
sys.path.insert(0, str(repo / "experiments" / "v3"))

import dev_scenarios
import thermal_oracle as oracle


thermal = oracle.T
seed = 430059
cell = next(cell for cell in thermal.CELLS if cell.name == "drift_0.001")
record = dev_scenarios.run(seed, cell, "E0", "rw", "uniform")
count = len(record["y"])
lower, upper, ambient_path = oracle._margin(
    record["z"], count, True, True, output_dir / "solver-attempts"
)
if ambient_path is None or upper > thermal.DELTA:
    raise RuntimeError(f"The existing oracle did not certify consistency: [{lower}, {upper}]")

evidence = {
    "sdts_commit": source_commit,
    "seed": seed,
    "arm": record["arm"],
    "ambient_law": record["ambient_law"],
    "noise_law": record["noise_law"],
    "sample_period_s": thermal.DT,
    "observable": {"power_w": record["P"], "surface_readings_c": record["y"]},
    "witnesses": {
        "ambient_with_drift_c": record["TA"],
        "ambient_with_healthy_sensor_shifted_c": oracle._project(ambient_path, True, True).tolist(),
        "ambient_shift_c": oracle.SHIFT,
        "drift_onset_sample": record["t_f"],
        "drift_per_sample_c": cell.value,
    },
    "model": {
        "core_heat_capacity": thermal.CC,
        "surface_heat_capacity": thermal.CS,
        "core_surface_conductance": thermal.K,
        "surface_ambient_conductance": thermal.H,
        "initial_equilibrium_power_w": thermal.P0,
        "measurement_error_bound_c": thermal.DELTA,
        "ambient_rate_bound_c_per_sample": thermal.RHO_A,
        "ambient_bounds_c": [thermal.TA_LO, thermal.TA_HI],
    },
    "simulated_probe": {"sample": count - 1, "absolute_error_bound_c": 0.25},
}
path = output_dir / "evidence.json"
path.write_text(json.dumps(evidence, allow_nan=False, separators=(",", ":")) + "\n")
print(f"{path}: {count} samples, oracle residual bound [{lower:.12f}, {upper:.12f}] °C")
