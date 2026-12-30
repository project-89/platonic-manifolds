# Post-Run Independent Cold-Start Audit — Experiment `R-J13` (`adelic_metriplectic_coherence`)

- **Auditor:** Independent cold-start **Astra (`codex / gpt-6.3-astra`, `reasoningEffort: high`)**
- **Audit Thread (Verbatim Link):** [R-J13 Post-Run Independent Audit (Astra)](t3-thread://v2/ca1e0d6c-caa5-40a8-bc9c-c907a214af4f/thread:delegated-task:command%3Amcp%3Ae85b105c-e09d-4ef9-a6a0-977ebf83554b%3Adelegate-task%3Arj13-postrun-audit-astra)
- **Disposition:** **`AUDIT PASSED WITH GUARDRAILS`** (**`P0: 0 · P1: 0 · P2: 4`**)
- **Promoted Evidence Tiers:**
  - **`PROVEN (Lean 4)`** — `12` verified public declarations in `AdelicMetriplecticCoherence.lean` (`0 sorry`, `-DwarningAsError=true`, standard axioms `[propext, Classical.choice, Quot.sound]` only, `Foundation` HEAD `e62d4f1b58e6bcb5eed017b36a42bb85d20dd6e8`, verified under both `-B` and `-B -O`).
  - **`MEASURED (Audited)`** — Locked confirmatory empirical archive (`ARCHIVE = 9b952c0fb44a07ae5cdc7a09407d99165c07c97f`, `PIN = 7bd1d308b4e15e98b79763bd449d5b99079a4517`), promoted here while preserving the immutable archived `summary.json` byte-for-byte.

---

## Independent Verification Summary

| Verification Check | Independent Result |
|---|---|
| `ARCHIVE` HEAD / `PIN` parent | `9b952c0fb44a07ae5cdc7a09407d99165c07c97f` / `7bd1d308b4e15e98b79763bd449d5b99079a4517` (`ARCHIVE^ == PIN`) |
| `PIN -> ARCHIVE` experiment diff | Empty (`0` changes in `experiments/`; exactly `4` result artifacts added) |
| `pre_run_bundle_sha256` (12 files) | `a5f93cb121b3ca799439ee2cec6e41b2bf61d0ecbd315dee1521a86e6de3f234` (exact match to Round 2 approval) |
| `receipts.sha256` sidecars | `3/3` payloads `OK` (`receipts.sha256 = 293e73181daeb2e111a4227051e000e632648045c54f4ff24097361f835bc969`) |
| Bit-exact replay (`-B -O`, 8 workers) | **`4/4` bit-exact SHA-256 match** (`8.98s`) |
| Lean 4 verification (`-B` and `-B -O`) | `12` declarations, `0 sorry`, standard axioms only, exact receipt match |
| `raw_arrays.npz` integrity | `168` non-empty arrays, `22,596` finite values, `0 NaN`, `0 Inf` |
| Clean-room Holm recomputation (no `score.py`) | **`10/10` exact matches** (`24W/0L/0T`, `p_raw = 5.960464e-8`, `p_holm = 2.980232e-7 < 0.01`) |
| Clean-room Gate-4 finite-bank & spectral recomputation | **`5/5` exact matches** (`16/16` wins on all 5 contrasts), **`48/48` spectra & `13,380` bulk gap ratios exact**; independent Hamiltonian/ODE reconstruction matched to `<= 2.86e-12` |
| Pre-registered verdict | **`PASS` (`4/4` gates, `47/47` checks)** |

---

## Mandatory Reporting Guardrails (`P2-1` – `P2-4`)

1. **Gate 1 formal scope & world accounting (`P2-1`):** The Lean receipt formally verifies the 12 algebraic, representation-theoretic, and component $J+M$/`CLR` laws; coupled trajectory free-capital balance (`dF/dt = D_M`) is an analytical derivation audited numerically across 3 seeded trajectories (`q in {11, 23, 31}`). The nominal 68-world total comprises 1 deterministic first-law panel (first reserved seed unused), 3 seeded coupled ODE trajectories, 48 randomized Gate-2/Gate-3 worlds (`24 + 24`), and 16 deterministic Gate-4 prime clocks — do not describe all 68 as independent randomized trials.
2. **Gate 2 order, comparator & finite-bank scope (`P2-2`):** The raw commutator comparator is bounded to `[0, 1]` and the commuting replacement pool uses independent noise realizations at matched scale. Unconditioned scrambled arrival caused false composite ignitions in `22/24` worlds (mean `1.5833`), confirming that low-to-high scale ordering is causally required without an explicit irreducibility penalty; all six witness clocks saturate prior to `d = 17` (`d17_witness_gain = 0.0` finite-bank exhaustion). `simple_leaky` also reached `artin_f1 = 1.0`, so its deficit is bond concentration purity.
3. **Gate 3 constructed-bank geometry & purity contrast (`P2-3`):** Fixed `GATE3_SIGMA_R = 0.0012` eliminates bandwidth leakage, while the constructed 96-candidate bank remains target-centered with symmetric local and wrap neighborhoods (which the detector does not exploit). Both `additive_sum_clr` and `simple_leaky_schur` also reached `24/24` exact recovery and `1.0` AUROCs; the decisive separation is bond concentration purity (`0.9999996` multiplicative Schur vs `0.0978` additive sum and `~0.8986` simple leaky). All 96 candidates are evaluated (`O(K_cand)`).
4. **Gate 4 autonomous coupling selection & finite-size spectral scope (`P2-4`):** Living `CliffordCLR` autonomously selects the coupling endpoint from `K_0 = 0.25` (`2.09e-5` subcritical vs `2.4786` supercritical), and the algebraically identical frozen matched-endpoint control reproduces the exact same spectrum (`0.0` discrepancy), bounding the living-dynamics claim to autonomous coupling selection. The 16 primes `307..397` are held out from all spectral development and exploratory banks (`311` appears in the separate pre-established Artin witness ladder). Bulk gap ratios (`0.3950 -> 0.5317 -> 0.5974`) support finite-size comparison against Poisson/GOE/GUE reference bands only — establishing neither asymptotic ensemble universality nor any claim concerning the Riemann Hypothesis.
