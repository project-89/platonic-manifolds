# Deterministic Replay Guide — Experiment MS-2 (`inertial_wave_handoff`)

All sealed confirmatory receipts (`summary.json`, `per_world.jsonl`, `raw_arrays.npz`, `receipts.sha256`) are 100% deterministic and reproducible byte-for-byte from a clean Git checkout.

## 1. Verify Formal Lean 4 Companion (`12/12` declarations, `0 sorry`, standard axioms only)
```bash
python3 -B -O experiments/multiscale_living_coupling/inertial_wave_handoff_proof/check.py \
  --foundation /path/to/foundation
python3 -B experiments/multiscale_living_coupling/inertial_wave_handoff_proof/check.py \
  --foundation /path/to/foundation
```

## 2. Run Unit Tests (`8/8` tests)
```bash
python3 -B -O experiments/multiscale_living_coupling/inertial_wave_handoff/test_inertial_wave_handoff.py
python3 -B experiments/multiscale_living_coupling/inertial_wave_handoff/test_inertial_wave_handoff.py
```

## 3. Run Development Smoke (`DEV_SMOKE`, disjoint seeds `4100001..4100308`)
```bash
python3 -B -O experiments/multiscale_living_coupling/inertial_wave_handoff/run.py --split dev --workers 4
```

## 4. Run Sealed Confirmatory Production (from clean `PIN` commit only)
```bash
python3 -B -O experiments/multiscale_living_coupling/inertial_wave_handoff/run.py --split sealed --workers 4
```

## 5. Independent Bit-Exact Replay Check (verifies `4/4` SHA-256 receipts against archived output)
```bash
python3 -B -O experiments/multiscale_living_coupling/inertial_wave_handoff/run.py --replay-check --workers 4
python3 -B experiments/multiscale_living_coupling/inertial_wave_handoff/run.py --replay-check --workers 4
```
