# SDTS run 430059 Harbor task bundle

Standalone verification bundle prepared for the AssetOpsBench Harbor task proposal on SDTS development run `430059`.

## Contents

- `check_430059.py`: offline verifier using only the Python 3 standard library (`fractions.Fraction`, fixed point outward rounding with `SCALE = 10**24`, outward rounded decimal string reporting).
- `evidence.json`: observable power and surface temperature record (3,600 samples at 1 Hz, observable sha256 `bfc5b1453b91c60791cce5003f7ffc359072c9a415d2d9f3e6025bbcd84b7200`) together with the drift witness and healthy twin witness extracted from `X6e3/sdts-fault-monitors` at commit `8362489b`.
- `generate_evidence.py`: script that regenerates `evidence.json` from a local `sdts-fault-monitors` checkout at commit `8362489b` in its locked environment (CPython 3.12.13, NumPy 2.5.5, SciPy 1.18.1).
- `expected_results.json`: deterministic reference output produced by `check_430059.py`.
- `SHA256SUMS.txt`: sha256 manifest for the bundle files.

## Running the check

No external solver or third party package is required:

```bash
python3 check_430059.py
```

To verify file hashes against the manifest before running:

```bash
python3 check_430059.py --manifest SHA256SUMS.txt
```

## Cases checked

1. `case_1_no_probe`: no ambient probe; both drift (`<= 0.299897 °C`) and healthy (`<= 0.295533 °C`) witnesses fit within `delta = 0.3 °C` (`ABSTAIN_VERIFIED_AMBIGUITY`).
2. `case_2_drift_probe_23_33`: simulated ambient reading `23.33 °C ± 0.25 °C`; healthy class capped at `<= 48.985000 °C`, exclusion gap `>= 2.354480 °C`, drift witness compatible (`CERTIFIED_HEALTHY_EXCLUDED`).
3. `case_2_worst_permissible_drift_probe`: exact unrounded upper endpoint `T_A[3599] + 0.25 °C` (`±0.25 °C`); healthy class capped at `<= 49.236095 °C`, exclusion gap `>= 2.103386 °C` (`CERTIFIED_HEALTHY_EXCLUDED`).
4. `case_3_healthy_probe_26_60`: simulated ambient reading `26.60 °C ± 0.25 °C`; healthy witness survives, recorded drift witness incompatible (`HEALTHY_CONSISTENT`).
5. `case_4a` to `case_4d`: missing reading, non numeric string, non integer sample index (`ABSTAIN_UNCERTIFIED_FAILURE`), and a valid reading (`10.0 °C ± 0.25 °C`) whose error interval does not intersect `[23, 27] °C` (`MODEL_OR_PROBE_MISMATCH`).
6. Four negative controls: corrupted surface sample, weak `±3.5 °C` probe, violated ambient rate bound and corrupted observable sha256.

All traces and simulated ambient readings in this bundle are synthetic.
