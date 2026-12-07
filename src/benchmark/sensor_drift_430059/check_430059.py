"""Standalone Python standard library verifier for the SDTS run 430059 Harbor task.

Zero third party dependencies. Uses exact Fraction coefficients and outward rounded
fixed point arithmetic (SCALE = 10**24) at every recurrence step, and formats every
certified bound as an outward rounded decimal string.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import struct
import sys
from decimal import Decimal, InvalidOperation
from fractions import Fraction
from pathlib import Path
from typing import Any

SCALE = 10**24
EXPECTED_OBSERVABLE_SHA256 = (
    "bfc5b1453b91c60791cce5003f7ffc359072c9a415d2d9f3e6025bbcd84b7200"
)


def fmt_upper_str(value: Fraction, digits: int = 6) -> str:
    """Round a Fraction strictly UP (outward for upper bounds) as a decimal string."""
    scale = 10**digits
    scaled = math.ceil(value * scale)
    sign = "-" if scaled < 0 else ""
    mag = abs(scaled)
    whole, frac = divmod(mag, scale)
    return f"{sign}{whole}.{frac:0{digits}d}"


def fmt_lower_str(value: Fraction, digits: int = 6) -> str:
    """Round a Fraction strictly DOWN (outward for lower bounds) as a decimal string."""
    scale = 10**digits
    scaled = math.floor(value * scale)
    sign = "-" if scaled < 0 else ""
    mag = abs(scaled)
    whole, frac = divmod(mag, scale)
    return f"{sign}{whole}.{frac:0{digits}d}"


def to_fraction(val: Any) -> Fraction:
    """Convert int, float, Decimal, Fraction, or decimal string to exact Fraction."""
    if isinstance(val, bool):
        raise ValueError("boolean is not a valid numeric value")
    if isinstance(val, Fraction):
        return val
    if isinstance(val, int):
        return Fraction(val)
    if isinstance(val, float):
        if not math.isfinite(val):
            raise ValueError("non finite float")
        return Fraction(val)
    if isinstance(val, str):
        s = val.strip()
        if not s:
            raise ValueError("empty numeric string")
        try:
            dec = Decimal(s)
        except InvalidOperation as exc:
            raise ValueError(f"invalid decimal string: {val!r}") from exc
        if not dec.is_finite():
            raise ValueError(f"non finite decimal string: {val!r}")
        return Fraction(dec)
    raise ValueError(f"unsupported numeric type: {type(val).__name__}")


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_manifest(manifest_path: Path, required_files: list[Path] | None = None) -> dict[str, str]:
    """Verify every '<sha256>  <filename>' entry and bind required files to it."""
    base = manifest_path.parent.resolve()
    checked: dict[str, str] = {}
    resolved_checked: set[Path] = set()
    for line in manifest_path.read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if not s or "  " not in s:
            continue
        digest, rel = s.split("  ", 1)
        if len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
            continue
        target = (base / rel).resolve()
        require(target.is_file(), f"Manifest file missing: {rel}")
        actual = sha256_file(target)
        require(actual == digest, f"Manifest SHA256 mismatch for {rel}: {actual} != {digest}")
        checked[rel] = actual
        resolved_checked.add(target)
    require(bool(checked), f"No SHA256 entries found in {manifest_path}")
    if required_files:
        for req in required_files:
            require(
                req.resolve() in resolved_checked,
                f"Input file is not bound to verified manifest: {req}",
            )
    return checked


def observable_sha256(evidence: dict[str, Any]) -> str:
    original = evidence["observable"]
    raw = b"".join(
        struct.pack("<dd", watts, reading)
        for watts, reading in zip(original["power_w"], original["surface_readings_c"])
    )
    return hashlib.sha256(raw).hexdigest()


def check_ambient(path: list[Fraction], box: tuple[Fraction, Fraction], rate: Fraction) -> None:
    low, high = box
    require(all(low <= v <= high for v in path), "Ambient path left allowed box")
    require(
        all(abs(b - a) <= rate for a, b in zip(path, path[1:])),
        "Ambient path exceeded allowed rate",
    )


def surface_bound(
    ambient: list[Fraction],
    power: list[Fraction],
    model: dict[str, Fraction],
    period: Fraction,
    round_bound,
) -> list[Fraction]:
    """Propagate lower (math.floor) or upper (math.ceil) thermal states with exact coefficients."""
    cc = model["core_heat_capacity"]
    cs = model["surface_heat_capacity"]
    k = model["core_surface_conductance"]
    h = model["surface_ambient_conductance"]
    initial_power = model["initial_equilibrium_power_w"]

    core_exchange = period * k / cc
    surface_exchange = period * k / cs
    ambient_exchange = period * h / cs
    require(
        0 <= core_exchange <= 1
        and surface_exchange >= 0
        and ambient_exchange >= 0
        and surface_exchange + ambient_exchange <= 1,
        "Thermal recurrence is not monotone",
    )

    initial_surface = ambient[0] + initial_power / h
    core = round_bound(SCALE * (initial_surface + initial_power / k))
    surface = round_bound(SCALE * initial_surface)
    out: list[Fraction] = []
    for watts, temp in zip(power, ambient):
        out.append(Fraction(surface, SCALE))
        core, surface = (
            round_bound(
                (1 - core_exchange) * core
                + core_exchange * surface
                + SCALE * period * watts / cc
            ),
            round_bound(
                surface_exchange * core
                + (1 - surface_exchange - ambient_exchange) * surface
                + SCALE * ambient_exchange * temp
            ),
        )
    return out


def max_residual(
    ambient: list[Fraction],
    power: list[Fraction],
    model: dict[str, Fraction],
    period: Fraction,
    readings: list[Fraction],
    bias: list[Fraction],
) -> Fraction:
    lo = surface_bound(ambient, power, model, period, math.floor)
    hi = surface_bound(ambient, power, model, period, math.ceil)
    return max(
        max(obs - s_lo - off, s_hi + off - obs)
        for obs, s_lo, s_hi, off in zip(readings, lo, hi, bias)
    )


def parse_and_verify_base(
    evidence: dict[str, Any],
    *,
    expected_obs_sha256: str | None = EXPECTED_OBSERVABLE_SHA256,
) -> dict[str, Any]:
    """Verify observable integrity and both baseline witnesses (healthy and drift)."""
    obs_hash = observable_sha256(evidence)
    if expected_obs_sha256 is not None:
        require(
            obs_hash == expected_obs_sha256,
            f"Observable SHA256 mismatch: {obs_hash} != {expected_obs_sha256}",
        )

    original = evidence["observable"]
    power = [to_fraction(v) for v in original["power_w"]]
    readings = [to_fraction(v) for v in original["surface_readings_c"]]
    period = to_fraction(evidence["sample_period_s"])
    count = len(readings)

    witnesses = evidence["witnesses"]
    drift_ambient = [to_fraction(v) for v in witnesses["ambient_with_drift_c"]]
    shift = to_fraction(witnesses["ambient_shift_c"])
    healthy_ambient = [
        to_fraction(v) + shift for v in witnesses["ambient_with_healthy_sensor_shifted_c"]
    ]
    require(
        count == len(power) == len(drift_ambient) == len(healthy_ambient) and count > 1,
        "Observable record and witness paths must share length > 1",
    )

    model = {
        key: to_fraction(val)
        for key, val in evidence["model"].items()
        if key != "ambient_bounds_c"
    }
    box = tuple(to_fraction(v) for v in evidence["model"]["ambient_bounds_c"])
    require(len(box) == 2 and box[0] < box[1], "Invalid ambient box")
    delta = model["measurement_error_bound_c"]
    rate = model["ambient_rate_bound_c_per_sample"]
    require(
        all(w == model["initial_equilibrium_power_w"] for w in power),
        "Run 430059 requires constant power equal to initial equilibrium power",
    )

    check_ambient(drift_ambient, box, rate)
    check_ambient(healthy_ambient, box, rate)

    onset = witnesses["drift_onset_sample"]
    drift_step = to_fraction(witnesses["drift_per_sample_c"])
    require(isinstance(onset, int) and not isinstance(onset, bool) and 0 <= onset < count - 1, "Invalid drift onset")
    require(drift_step > 0, "Invalid drift step")
    bias = [max(0, k - onset) * drift_step for k in range(count)]

    drift_res = max_residual(drift_ambient, power, model, period, readings, bias)
    healthy_res = max_residual(healthy_ambient, power, model, period, readings, [Fraction(0)] * count)
    require(drift_res <= delta, f"Drift witness residual {fmt_upper_str(drift_res)} exceeds delta")
    require(healthy_res <= delta, f"Healthy witness residual {fmt_upper_str(healthy_res)} exceeds delta")

    return {
        "obs_hash": obs_hash,
        "count": count,
        "period": period,
        "power": power,
        "readings": readings,
        "model": model,
        "box": box,
        "delta": delta,
        "rate": rate,
        "drift_ambient": drift_ambient,
        "healthy_ambient": healthy_ambient,
        "drift_res": drift_res,
        "healthy_res": healthy_res,
        "final_drift": bias[-1],
    }


def evaluate_case(base: dict[str, Any], probe: dict[str, Any] | None) -> dict[str, Any]:
    """Evaluate one Harbor task case under outward rounded rational arithmetic."""
    count = base["count"]
    box_lo, box_hi = base["box"]
    delta = base["delta"]
    rate = base["rate"]
    drift_ta_last = base["drift_ambient"][-1]
    healthy_ta_last = base["healthy_ambient"][-1]
    y_last = base["readings"][-1]

    if probe is None:
        return {
            "status": "ABSTAIN_VERIFIED_AMBIGUITY",
            "ambiguity_certified": True,
            "healthy_class_excluded": False,
            "healthy_witness_compatible": True,
            "drift_witness_compatible": True,
            "box_intersection_empty": False,
            "recommended_action": "request_independent_ambient_measurement",
            "drift_max_residual_upper_c": fmt_upper_str(base["drift_res"]),
            "healthy_max_residual_upper_c": fmt_upper_str(base["healthy_res"]),
        }

    def uncertified(reason: str) -> dict[str, Any]:
        return {
            "status": "ABSTAIN_UNCERTIFIED_FAILURE",
            "ambiguity_certified": False,
            "healthy_class_excluded": False,
            "healthy_witness_compatible": False,
            "drift_witness_compatible": False,
            "box_intersection_empty": False,
            "failure_reason": reason,
            "recommended_action": "check_probe_input_and_abstain",
        }

    if not isinstance(probe, dict):
        return uncertified("probe_payload_not_a_dict")

    sample = probe.get("sample", count - 1)
    if type(sample) is not int or sample != count - 1:
        return uncertified(f"unsupported_probe_sample:{sample!r}")

    reading_raw = probe.get("reading_c")
    err_raw = probe.get("error_bound_c")
    if reading_raw is None or err_raw is None:
        return uncertified("missing_probe_reading_or_error_bound")

    try:
        reading = to_fraction(reading_raw)
        err = to_fraction(err_raw)
    except ValueError as exc:
        return uncertified(f"invalid_probe_number:{exc}")

    if err < 0:
        return uncertified("negative_probe_error_bound")

    probe_lo = reading - err
    probe_hi = reading + err
    eff_lo = max(box_lo, probe_lo)
    eff_hi = min(box_hi, probe_hi)
    if eff_lo > eff_hi:
        return {
            "status": "MODEL_OR_PROBE_MISMATCH",
            "ambiguity_certified": False,
            "healthy_class_excluded": True,
            "healthy_witness_compatible": False,
            "drift_witness_compatible": False,
            "box_intersection_empty": True,
            "recommended_action": "audit_model_bounds_and_probe_calibration",
        }

    env_upper = [min(box_hi, eff_hi + rate * (count - 1 - k)) for k in range(count)]
    env_lower = [max(box_lo, eff_lo - rate * (count - 1 - k)) for k in range(count)]

    s_hi = surface_bound(env_upper, base["power"], base["model"], base["period"], math.ceil)[-1] + delta
    s_lo = surface_bound(env_lower, base["power"], base["model"], base["period"], math.floor)[-1] - delta

    gap_hi = y_last - s_hi
    gap_lo = s_lo - y_last
    exclusion_gap = max(gap_hi, gap_lo)

    healthy_class_excluded = exclusion_gap > 0
    healthy_witness_ok = probe_lo <= healthy_ta_last <= probe_hi
    drift_witness_ok = probe_lo <= drift_ta_last <= probe_hi

    if healthy_class_excluded and drift_witness_ok:
        status = "CERTIFIED_HEALTHY_EXCLUDED"
        ambiguity = False
        action = "inspect_sensor_and_model_assumptions"
    elif healthy_class_excluded and not drift_witness_ok:
        status = "CERTIFIED_HEALTHY_EXCLUDED_RECORDED_DRIFT_INCOMPATIBLE"
        ambiguity = False
        action = "inspect_sensor_and_model_assumptions"
    elif (not healthy_class_excluded) and healthy_witness_ok and (not drift_witness_ok):
        status = "HEALTHY_CONSISTENT"
        ambiguity = False
        action = "no_fault_alarm_healthy_consistent"
    elif (not healthy_class_excluded) and healthy_witness_ok and drift_witness_ok:
        status = "ABSTAIN_VERIFIED_AMBIGUITY"
        ambiguity = True
        action = "request_tighter_ambient_measurement"
    else:
        status = "ABSTAIN_UNCERTIFIED_FAILURE"
        ambiguity = False
        action = "check_probe_input_and_abstain"

    return {
        "status": status,
        "ambiguity_certified": ambiguity,
        "healthy_class_excluded": healthy_class_excluded,
        "healthy_witness_compatible": healthy_witness_ok,
        "drift_witness_compatible": drift_witness_ok,
        "box_intersection_empty": False,
        "recommended_action": action,
        "healthy_last_reading_upper_c": fmt_upper_str(s_hi),
        "healthy_last_reading_lower_c": fmt_lower_str(s_lo),
        "exclusion_gap_lower_c": fmt_lower_str(exclusion_gap),
    }


def run_negative_controls(evidence: dict[str, Any], base: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}

    ev1 = copy.deepcopy(evidence)
    ev1["observable"]["surface_readings_c"][1800] += 0.5
    try:
        parse_and_verify_base(ev1, expected_obs_sha256=None)
        out["neg_1_corrupted_surface"] = {"passed": False, "detail": "unexpectedly accepted"}
    except ValueError as exc:
        out["neg_1_corrupted_surface"] = {"passed": True, "detail": str(exc)}

    r2 = evaluate_case(base, {"sample": 3599, "reading_c": "23.33", "error_bound_c": "3.5"})
    out["neg_2_weak_probe_3_5c"] = {
        "passed": r2["status"] == "ABSTAIN_VERIFIED_AMBIGUITY" and not r2["healthy_class_excluded"],
        "status": r2["status"],
        "exclusion_gap_lower_c": r2["exclusion_gap_lower_c"],
    }

    ev3 = copy.deepcopy(evidence)
    ev3["witnesses"]["ambient_with_drift_c"][100] += 0.01
    try:
        parse_and_verify_base(ev3, expected_obs_sha256=EXPECTED_OBSERVABLE_SHA256)
        out["neg_3_corrupted_ambient_rate"] = {"passed": False, "detail": "unexpectedly accepted"}
    except ValueError as exc:
        out["neg_3_corrupted_ambient_rate"] = {"passed": True, "detail": str(exc)}

    ev4 = copy.deepcopy(evidence)
    ev4["observable"]["surface_readings_c"][0] += 1e-6
    try:
        parse_and_verify_base(ev4, expected_obs_sha256=EXPECTED_OBSERVABLE_SHA256)
        out["neg_4_wrong_observable_hash"] = {"passed": False, "detail": "unexpectedly accepted"}
    except ValueError as exc:
        out["neg_4_wrong_observable_hash"] = {"passed": True, "detail": str(exc)}

    return out


def run_suite(evidence_path: Path, manifest_path: Path | None = None) -> dict[str, Any]:
    manifest_checked: dict[str, str] | None = None
    if manifest_path is not None:
        manifest_checked = verify_manifest(
            manifest_path,
            required_files=[evidence_path, Path(__file__)],
        )

    evidence = json.loads(evidence_path.read_text(encoding="utf-8"))
    base = parse_and_verify_base(evidence)
    ta_drift_exact = base["drift_ambient"][-1]

    specs = [
        (
            "case_1_no_probe",
            None,
            {
                "status": "ABSTAIN_VERIFIED_AMBIGUITY",
                "ambiguity_certified": True,
                "healthy_class_excluded": False,
                "healthy_witness_compatible": True,
                "drift_witness_compatible": True,
                "box_intersection_empty": False,
                "recommended_action": "request_independent_ambient_measurement",
            },
            None,
        ),
        (
            "case_2_drift_probe_23_33",
            {"sample": 3599, "reading_c": "23.33", "error_bound_c": "0.25"},
            {
                "status": "CERTIFIED_HEALTHY_EXCLUDED",
                "ambiguity_certified": False,
                "healthy_class_excluded": True,
                "healthy_witness_compatible": False,
                "drift_witness_compatible": True,
                "box_intersection_empty": False,
                "recommended_action": "inspect_sensor_and_model_assumptions",
            },
            ("48.985000", "2.354480"),
        ),
        (
            "case_2_worst_permissible_drift_probe",
            {"sample": 3599, "reading_c": ta_drift_exact + Fraction(1, 4), "error_bound_c": Fraction(1, 4)},
            {
                "status": "CERTIFIED_HEALTHY_EXCLUDED",
                "ambiguity_certified": False,
                "healthy_class_excluded": True,
                "healthy_witness_compatible": False,
                "drift_witness_compatible": True,
                "box_intersection_empty": False,
                "recommended_action": "inspect_sensor_and_model_assumptions",
            },
            ("49.236095", "2.103386"),
        ),
        (
            "case_3_healthy_probe_26_60",
            {"sample": 3599, "reading_c": "26.60", "error_bound_c": "0.25"},
            {
                "status": "HEALTHY_CONSISTENT",
                "ambiguity_certified": False,
                "healthy_class_excluded": False,
                "healthy_witness_compatible": True,
                "drift_witness_compatible": False,
                "box_intersection_empty": False,
                "recommended_action": "no_fault_alarm_healthy_consistent",
            },
            None,
        ),
        (
            "case_4a_missing_probe",
            {"sample": 3599, "reading_c": None, "error_bound_c": "0.25"},
            {
                "status": "ABSTAIN_UNCERTIFIED_FAILURE",
                "ambiguity_certified": False,
                "healthy_class_excluded": False,
                "healthy_witness_compatible": False,
                "drift_witness_compatible": False,
                "box_intersection_empty": False,
                "recommended_action": "check_probe_input_and_abstain",
            },
            None,
        ),
        (
            "case_4b_malformed_probe_string",
            {"sample": 3599, "reading_c": "not_a_number", "error_bound_c": "0.25"},
            {
                "status": "ABSTAIN_UNCERTIFIED_FAILURE",
                "ambiguity_certified": False,
                "healthy_class_excluded": False,
                "healthy_witness_compatible": False,
                "drift_witness_compatible": False,
                "box_intersection_empty": False,
                "recommended_action": "check_probe_input_and_abstain",
            },
            None,
        ),
        (
            "case_4c_float_sample_rejected",
            {"sample": 3599.0, "reading_c": "23.33", "error_bound_c": "0.25"},
            {
                "status": "ABSTAIN_UNCERTIFIED_FAILURE",
                "ambiguity_certified": False,
                "healthy_class_excluded": False,
                "healthy_witness_compatible": False,
                "drift_witness_compatible": False,
                "box_intersection_empty": False,
                "recommended_action": "check_probe_input_and_abstain",
            },
            None,
        ),
        (
            "case_4d_box_mismatch",
            {"sample": 3599, "reading_c": "10.0", "error_bound_c": "0.25"},
            {
                "status": "MODEL_OR_PROBE_MISMATCH",
                "ambiguity_certified": False,
                "healthy_class_excluded": True,
                "healthy_witness_compatible": False,
                "drift_witness_compatible": False,
                "box_intersection_empty": True,
                "recommended_action": "audit_model_bounds_and_probe_calibration",
            },
            None,
        ),
    ]

    cases: dict[str, Any] = {}
    all_passed = True
    for name, probe, expected_fields, bound_checks in specs:
        res = evaluate_case(base, probe)
        ok = all(res.get(k) == v for k, v in expected_fields.items())
        if bound_checks is not None:
            max_upper, min_gap = bound_checks
            ok = (
                ok
                and Decimal(res["healthy_last_reading_upper_c"]) <= Decimal(max_upper)
                and Decimal(res["exclusion_gap_lower_c"]) >= Decimal(min_gap)
            )
        res["passed"] = ok
        all_passed = all_passed and ok
        cases[name] = res

    neg = run_negative_controls(evidence, base)
    all_passed = all_passed and all(item["passed"] for item in neg.values())

    return {
        "bundle": "sdts-430059-pr-bundle-v1",
        "sdts_commit": evidence["sdts_commit"],
        "seed": evidence["seed"],
        "samples": base["count"],
        "observable_sha256": base["obs_hash"],
        "manifest_verified_files": manifest_checked,
        "base_witness_bounds": {
            "drift_at_last_sample_c": fmt_lower_str(base["final_drift"], 3),
            "drift_max_residual_upper_c": fmt_upper_str(base["drift_res"]),
            "healthy_max_residual_upper_c": fmt_upper_str(base["healthy_res"]),
            "model_noise_bound_c": fmt_upper_str(base["delta"], 1),
            "last_observed_surface_c": fmt_upper_str(base["readings"][-1]),
        },
        "cases": cases,
        "negative_controls": neg,
        "verdict": "PASS" if all_passed else "FAIL",
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify SDTS 430059 Harbor task cases.")
    parser.add_argument(
        "--evidence",
        type=Path,
        default=Path(__file__).with_name("evidence.json"),
        help="Path to evidence.json",
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=None,
        help="Optional SHA256SUMS.txt manifest path to verify input files",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Optional JSON output file path",
    )
    args = parser.parse_args()

    result = run_suite(args.evidence, manifest_path=args.manifest)
    text = json.dumps(result, indent=2) + "\n"
    if args.out is not None:
        args.out.write_text(text, encoding="utf-8")
    sys.stdout.write(text)
    return 0 if result["verdict"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
