# Cold-Start Independent Post-Run Audit — Experiment R-J17

- **Cold-Start Auditor:** Claude Opus 5.6 (`claudeAgent / claude-opus-5-6`, `effort: high`)
- **Audit Thread (Verbatim Link):** [R-J17 Post-Run Independent Audit (Opus 5.6)](t3-thread://v2/ca1e0d6c-caa5-40a8-bc9c-c907a214af4f/thread:delegated-task:command%3Amcp%3A9fe454e2-e08e-4981-a05e-d79eebaa7eba%3Adelegate-task%3Arj17-postrun-audit-opus56)
- **Disposition:** **`AUDIT PASSED WITH GUARDRAILS`** (`0 P0 / 0 P1 / 8 P2`)
- **Empirical Evidence Tier:** **`MEASURED (Audited)`** — Sealed confirmatory **`PASS` (`4/4` strict gates, `49/49` pre-registered checks, `214` unseen worlds + `1` Gate-1 spot panel + `3` Gate-1 ODE scales)**
- **Formal Companion Tier:** **`PROVEN (Lean 4)`** under stated mathematical premises (`10/10` declarations verified under `-DwarningAsError=true`, `0 sorry`, standard axioms `[propext, Classical.choice, Quot.sound]` only on `Foundation` `e62d4f1b58e6bcb5eed017b36a42bb85d20dd6e8`)

---

## 1. Plain-English Audit Summary

The independent auditor verified every file digest, Lean 4 proof, bit-exact replay under both `-B -O` and `-B`, and clean-room statistical recomputation (`49/49` checks, `307` individual comparisons, `0` discrepancies). Every pre-registered gate cleared cleanly, and the core 2D living-sheet discovery held up unconditionally: frustrated topological seams self-sever into an `O(1)` conductance drop that remains strong with block size (`b = 6 → 24`) regardless of noise-unit convention, while pure-gauge decoys unwind and heal away and linear averages wash out. At the same time, the auditor added eight sharp non-blocking P2 guardrails — most notably demonstrating via exploratory probes that Gate 3A-1D's noisy-zoom advantage holds specifically under *relative* percentage readout precision (`1%` of each interval's healthy conductance `K*/w`, vanishing under fixed *absolute* conductance noise because a 1D chain's healthy conductance shrinks as `1/w`), whereas Gate 2's 2D square block keeps healthy conductance `O(K*)` scale-invariant at every size.

---

## 2. Custody & Verification Receipts

| Verification Item | Independently Audited Receipt |
|---|---|
| `PIN` commit (`platonic-manifolds`) | `ac40e01f05d33971ba37646c23c3ebea267efec5` |
| `ARCHIVE` commit (`HEAD`, `ARCHIVE^ == PIN`, `4/4` files) | `de6c4ba39b7b26cae58589590b6d5fbc76f77d00` |
| Upstream `Foundation` `HEAD` | `e62d4f1b58e6bcb5eed017b36a42bb85d20dd6e8` (clean tree) |
| Locked 12-File `pre_run_bundle_sha256` | `8393ad2a1576a8f7792c1e5cd0472be33d2254eec67dc227ca27e41acf8f99fc` |
| `summary.json` SHA-256 | `f4d2895c605db97278d9631f052caa6850b7b7a798403ba94d374a72648e8e47` (`OK`) |
| `per_world.jsonl` SHA-256 | `18cf66c59d3c5cff0de8edae6a2cf77e31d7233fd6ac69e6b383d2d1ecc91ccc` (`OK`) |
| `raw_arrays.npz` SHA-256 | `4f8f2ea5d56f31e9dc1d117adc0888638426d6bd5daf523e7e3ba220aca32df7` (`OK`) |
| `receipts.sha256` SHA-256 | `2097f68730943fc499fa6e18048fdd7de72eb8fd0f88df516f098bbcd1a05abd` |
| Lean 4 `check.py` (`-B` and `-B -O`) | `VERIFIED 10 declarations, 0 sorry, standard axioms only` |
| Author Full Replay (`-B -O` `32.36s` / `-B` `31.95s`) | `BIT-EXACT REPLAY VERIFIED (4/4 files match SHA-256)` |
| Auditor Independent Replay (`-B -O` `26.89s` / `-B` `25.81s`) | `BIT-EXACT REPLAY VERIFIED (4/4 files match SHA-256)` |
| Auditor Unit Tests (`-B -O` & `-B`) | `5/5 OK` in both modes |
| Raw Archive Integrity | `214` rows, `214` arrays, `0 NaN`, `0 Inf`, `214` unique seeds, exact row/array parity |
| Clean-Room Recomputation | `49/49` checks, `307` comparisons, `0` discrepancies; Gate 2 Holm `36W/0L` (`p_holm = 5.82e-11`); Gate 3 Holm `6/6` (`p_holm <= 4.58e-5`); Gate 4A Kron agreement `<= 2.9e-14`; `160/160` noisy zoom flags rebuilt (`0` mismatches) |

---

## 3. Non-Blocking P2 Findings & All 24 Mandatory Guardrails

### P2 Notes (`0 P0 / 0 P1 / 8 P2`; items marked † rest on post-hoc exploratory auditor probes)
- **`P2-1`† (Gate 3A-1D Noise Units):** Gate 3A-1D applies `1%` *relative* readout noise normalized to each interval's healthy conductance `K*/w` (which scales as `1/w`). In absolute conductance units, Kirchhoff and rigid drops match within `0.987–0.9999`, and under equal *absolute* noise Kirchhoff matched rigid in `80/80` exploratory worlds (`100%` at `depth=4`, `12.5%` at `depth=7`, `0%` at `depths=10, 13, 16`). **Crucially, Gate 2's 2D square block is NOT affected**, because its healthy conductance `b K* / (b - 1) ~ K*` stays `O(1)` at every size `b`.
- **`P2-2`† (Gate 3A-2D Noise-Free Only & Small Root Signal):** The hierarchical `2×2` series-parallel single-leaf pinhole drop decays as `O(1/N)` (`7.3e-4` at `depth=6`), and exploratory `1%` noise degrades root accuracy from `99%` (`depth=3`) to `31% / 9% / 8%` (`depths=4, 5, 6`, chance `6.25%`).
- **`P2-3` (Analytic Million-Site Bulk):** Gate 3A-1D evolves 3 non-bulk bonds with assigned alignments while the bulk sits at its exact analytical `CliffordCLR` fixed point `K*`.
- **`P2-4` (Amplitude vs. Localization Under Screening):** In Gate 4A, noise-free localization remains `100%` through `u = 4` and `94%` at `u = 6`, dropping to `22%` only at `u = 8` (amplitude collapses before noise-free localization).
- **`P2-5`† (Module-92 Alarm Delocalization vs. Seam Detection):** At `alpha = 0` on the cut ring, `1 - R_A` reads `0` across all `18` worlds (the phase scaling maps both cut ends to `±π`, the same circle point); at `alpha = 1`, `1 - R_A > 0.10` fires `100%` even without a seam and covers `3` distinct sizes (`N = 128, 256, 512`) rather than `18` distinct graphs.
- **`P2-6`† (Collapse Gain Uncertainty & World Scatter):** Bootstrap `95%` CI on the `37.1×` interior collapse gain is `~6×` to `44×` (still clearing `4×`), with world-to-world scatter `0.05–0.10` at `u = 2..3`; averaging over all `16` seam blocks yields an even tighter interior RMSE of `0.0034`.
- **`P2-7` (Naming Precision):** `pocket_self_energy_diff` measures a max `M`-port LDOS difference (`1.29e-14`), not a direct self-energy matrix norm; Gate 3A-2D is a hierarchical `2×2` series-parallel network, not a square-lattice Kron reduction.
- **`P2-8` (Seed-Disjoint Splits):** `DEV` and `CONFIRMATORY` splits are strictly seed-disjoint (and clock-disjoint in Gate 4B), while sharing sizes `b = 12` (Gate 2), `depth = 4` (3A-1D), `depth = 3` (3A-2D), and `b = 8, 16` (Gate 4A, with different `M`).

### Full Mandatory Guardrails (`1..24` — Enforced Across All Reports)
1. **Noise-free parity:** Disclose that noise-free `Living-Rigid` also hits `100%` recovery at all depths in 3A-1D/3A-2D and `AUROC = 1.0` at every `b` in Gate 2.
2. **Noise units:** Always specify "`1%` *relative* readout noise normalized to each interval's healthy conductance `K*/w`" in Gate 3A-1D and disclose exploratory `P2-1` equal-absolute-noise parity (`80/80` matched).
3. **All Gate 3A-1D noisy recovery rates:** Kirchhoff `100%` at all 5 depths (`4..16`); Rigid `100% / 12.5% / 0% / 0% / 0%`; Holm sign test `62W / 0L / 18T` (`p_holm = 1.08e-18`, no advantage at `N = 256`).
4. **All Gate 2 noisy AUROCs (`sigma_read = 0.05`, `n = 12`/band):** Schur `1.000 / 1.000 / 1.000`; Rigid `0.951 / 0.861 / 0.576`; Fourier `0.715 / 0.722 / 0.486` across `b = 6 / 12 / 24`.
5. **No noisy 2D quadtree claim:** Gate 3A-2D recovery is noise-free `Float64` only.
6. **Emergent vs. assigned alignment:** Only Gate 2 demonstrates emergent alignment from coupled flux dynamics; Gates 3A, 3B, and 4A assign `c` directly.
7. **Two distinct 2D scalings:** Gate 2 severs a full column wall (`O(1)` signal at all `b`); Gate 3A-2D plants a single-leaf pinhole (`O(1/N)` decay with constant `~3×` Schur-over-rigid gain).
8. **Gate 2 size range:** Confirmed on `b = 6..24` (worst `b = 24` world `0.832 >= 0.80`; auditor's exploratory `b = 48, 72` probes gave `0.88–0.93`).
9. **Active-node vs. aggregation cost:** `48` and `40` count top-down queried nodes once block conductances exist; Theorem 5 proves tree exactness and node bounds, not search success.
10. **Million-site wording:** Always state "analytic bulk with three dynamically evolved bonds."
11. **Frozen control framing:** Frozen seams and decoys share identical `K_0`, so frozen is blind by design (`AUROC = 0.50`, 1D root accuracy `28.75%` near `1/3` tie rate).
12. **Spectral error scope:** Gate 3A-1D spectral comparison covers `N = 256` only; always report coarse-only Kirchhoff (`3.93%`) alongside adaptive-zoomed Kirchhoff (`0.022%`) and rigid (`39,045%`).
13. **Mean-field screening scope:** `xi_MF(alpha) = 1 / arccosh(1/(1-alpha))` is a mean-field length; Theorem 7 proves the uniform-leak recurrence, and the collapse on `b = 8, 16, 32` (`M = 16`) is empirical.
14. **Amplitude vs. localization (`G4A`):** Describe `u >= 6` as amplitude suppression (`0.048 / 0.008`) while disclosing noise-free localization hits (`100%` through `u = 4`, `94%` at `u = 6`, `22%` at `u = 8`).
15. **Alarm wording (`G4A`):** Describe `alpha = 1` `alarm_frac = 1.0` as global eigenmode delocalization (not seam detection), and do not cite sparse alarms at `u = 1` as localization evidence.
16. **Collapse gain uncertainty:** Quote `37.1×` alongside its exploratory `95%` bootstrap range (`~6×` to `44×`) and world-to-world scatter (`0.05–0.10` at `u = 2..3`).
17. **Gate 4B null-consistency framing:** `AUROC = 0.406` (ripple) and `0.641` (CV) on `8 vs 8` clocks (~`15.5%` permutation union false-reject risk under a true null); consistency check only, not proof of equivalence.
18. **Pocket decoupling wording:** Describe `1.29e-14` as maximum `M`-port LDOS difference under pocket deletion.
19. **Zero static leakage (`3B`):** Exact `0.0` is structural (seam strictly disjoint from ports); Gate 3B detects a severed chiral ring globally and does not localize the cut site.
20. **Theorem 5 convention:** Lean's `0⁻¹ = 0` convention means physical reading requires strictly positive conductances (`K > 0`), which hold throughout the experiment.
21. **Theorem 6 structure:** Describe Theorem 6 as a conjunction of two linked `P ⊕ Q` laws (block-inverse/zero-static-difference and diagonal-gauge compressed-port reciprocity), each under its own hypotheses.
22. **Theorem 3 scope:** Applies to unwrapped phase lifts (`|A0| <= pi/2` on `S^1`); 2D subcritical severing is measured numerically in Gate 2 rather than deduced from Theorem 3 alone.
23. **DEV evidence & split wording:** Do not cite `DEV`'s pass of `g2_living_fourier_washes_out_with_b` as evidence; describe splits as strictly seed-disjoint (and clock-disjoint in Gate 4B).
24. **Overall limits:** Zero claims regarding factoring complexity, expander graph guarantees for affine maps, general nonlinear lower bounds, or the Riemann Hypothesis.
