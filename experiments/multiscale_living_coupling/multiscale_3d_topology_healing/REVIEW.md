# Experiment MS-4B Pre-Run Adversarial Review Ledger (`REVIEW.md`)

**Experiment:** `MS-4B` (`multiscale_3d_topology_healing`)
**Branch:** `research/ms4b-3d-topology-healing`
**Independent Pre-Run Reviewer:** Codex `gpt-6.3-astra` (read-only adversarial review across 3 bounded rounds; zero sealed worlds touched)
**Final Pre-Run Disposition:** **`APPROVED FOR PIN`** (`0 P0 / 0 P1 / 3 P2`, all 3 non-blocking P2 notes closed prior to `PIN`)

---

## 1. Round-by-Round Audit Summary

| Round | Bundle SHA-256 (12 Locked Files) | Disposition | Tally (`P0 / P1 / P2`) | Key Findings & Closures |
|---|---|---|---|---|
| **Round 1** | `fbf86404f6a5cc564f975e215ff8cde9065a96dea7330177088664d79b58b9bb` | `CHANGES REQUESTED` | `0 / 5 / 4` | Lean 4 `8/8` (`0 sorry`, standard axioms) passed clean on first shot. Requested: (1) matched-time `T = 16` & `T = 28` tests for Gate 4A fast vs slow `RampPG` with metastability disclosure; (2) exact matched-local-force `HalfPeriodPG` vs `FlatWilson` control; (3) exact `θ_0(fx+1, M) = θ_0(fx, M)` seam matching so `Δ_cov θ_e(0) = -δ_0` identically on every seam bond; (4) reflection-symmetric `L0 <-> coarse` Kirchhoff seam law (`kx_lo/ky_lo/kz_lo`); (5) strict `bal_err_dt4 < bal_err_dt1` Gate 1 check, `1e-13` exact holonomy tolerances, true checkpoint-restart invariance, and `REPLAY.md` wording updates. |
| **Round 2** | `91e84fabf32bef8bf750ed8e0a94a0316c304de580e3c650e4a6489831dbbcbb` | `CHANGES REQUESTED` | `0 / 2 / 2` | Closed all 5 R1 P1s and all 4 R1 P2s. Surfaced 2 surgical numerical defects in `physics.py` + 2 wording notes: (P1-1) residual x-reflection asymmetry in bruised-bond init, `L2 -> L1` split, `L0 -> L1` merge health averaging, and `_expand_sparse_to_dense`; (P1-2) mixed `L0 <-> coarse` CLR used frozen coarse `j_coarse` on stage 2 instead of joint midpoint `(k_mid, j_coarse_mid)`; (P2-1) floor-margin attribution in `PROTOCOL.md`; (P2-2) causal scope wording on `HalfPeriodPG` vs `FlatWilson`. |
| **Round 3 (Hard Ceiling)** | `04dda813aa2924e4e58a552a0d60a5a83c470e40eeacdfeb56688861764c782f` | **`APPROVED FOR PIN`** | **`0 / 0 / 3`** | Independently verified closure of P1-1 (exact reflection symmetry across off-center, block-boundary, simultaneous-split, and merge probes; max field error `1.78e-15`), P1-2 (independent seam-only RK2 ratios `0.249009–0.249024` across live `L1` and `L2` coarse neighbors), Lean 4 `8/8` dual-mode, DEV rescore `4/4` gates / `20/20` checks / `13/13` Holm (`91W/0L`), and `0` path leaks. Noted 3 minor non-blocking P2 polish items (below). |
| **Final `PIN` Lock** | `05602e786b775ecc978d86fec61f0c7b168eec66f57a968caca13633526f8899` | **`LOCKED FOR SEALED_CONFIRM`** | **`0 / 0 / 0`** | Closed all 3 non-blocking R3 P2 notes without touching `physics.py` (`84030952...`), `run.py`, `score.py`, `worlds.py`, or any Lean proof file (`599fe725...`): (1) updated `PROTOCOL.md:16` fast-ramp DEV minimum disclosure to `> 0.001 K*` (`min = 0.00127 K*`, recovery `> 0.99999 K*` by `T = 56.0`); (2) upgraded `test_12` to assert active `L0 -> L1` boundary-bruise merge (`n_l0_final == n_l0_init - 2`) under exact x-reflection; (3) upgraded `test_13` to assert BOTH `L1` and `L2` active mixed faces (`lvls == {1, 2}`) during coupled RK2 verification. Re-verified `13/13` tests PASS in both `-B -O` and `-B`. |

---

## 2. Final Locked 12-File `PIN` Bundle Digests

- **Composite `pre_run_bundle_sha256`:** `05602e786b775ecc978d86fec61f0c7b168eec66f57a968caca13633526f8899`
- **Engine (`physics.py`):** `84030952746a05c0a88fd7255dcc27ed2f2924a10db7b4f5e8ebc3cc910779e6` (bit-identical to R3 approved snapshot)
- **Lean 4 Proof (`Multiscale3DTopologyHealingHandoff.lean`):** `599fe7256ad85d36f0196b1ad6bfe5e83d8a8c3a1ca30a888719063a3d` (bit-identical across R1–R3)
- **Lean 4 Receipt (`receipt.json`):** `d2d6d3d8f6e4a28e975bf73fcd0cfe1232d18b334bea290b1dbe023a6fe8f187` (`8/8` theorems, `0 sorry`, standard axioms only)
- **Pre-PIN Verification:** `13/13` unit tests PASS (`python3 -B -O` & `python3 -B`); `8/8` Lean 4 PASS (`python3 -B -O` & `python3 -B`); `DEV` `4/4` gates, `20/20` checks, `13/13` Holm (`91W/0L`); `0` absolute path leaks; `0` sealed worlds (`6,400,000..6,499,999`) run or inspected prior to `PIN`.
