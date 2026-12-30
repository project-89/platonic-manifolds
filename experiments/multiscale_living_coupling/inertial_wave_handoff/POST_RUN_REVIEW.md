# Independent Post-Run Audit Record — Experiment MS-2 (`inertial_wave_handoff`)

Independent cold-start post-run scientific audit conducted by **Astra (`codex / gpt-6.3-astra`, `reasoningEffort: high`)** on the immutable `ARCHIVE` commit to verify Git provenance, SHA-256 receipts, Lean 4 formal integrity, clean-room statistical & physics recomputation, and bit-exact deterministic replay.

- **Independent Audit Thread:** [MS-2 Post-Run Independent Audit (Astra)](t3-thread://v2/ca1e0d6c-caa5-40a8-bc9c-c907a214af4f/thread:delegated-task:command%3Amcp%3A56fa5cdb-c7dd-45a4-ba9d-1661c1bf8a03%3Adelegate-task%3Ams2-postrun-audit-astra)
- **Final Disposition:** **`AUDIT PASSED WITH GUARDRAILS`** (`0 P0 / 0 P1`)
- **Promoted Evidence Tiers:**
  - Empirical Sealed Confirmatory Suite: **`MEASURED (Audited)`** (`PASS`, `4/4` gates, `46/46` checks, `14/14` unanimous Holm–Bonferroni sign tests with zero losses or ties across `61` unseen sealed worlds + `1` spot panel)
  - Formal Companion: **`PROVEN (Lean 4)`** (`12/12` declarations verified live via `lean -DwarningAsError=true --stdin`, `0 sorry`, standard axioms `[propext, Classical.choice, Quot.sound]`, `leanprover/lean4:v4.31.0-rc1`)

---

## 1. Verified Immutable Git Provenance & SHA-256 Receipts

| Anchor / Artifact | Verified SHA / SHA-256 |
|---|---|
| `PIN` commit | `8d18a20eb538e3ca2040aca2de09fd304d46189a` |
| `ARCHIVE` commit (`ARCHIVE^ == PIN`, 4 receipt files only) | `cc525cb1727957801f31b48ac6016e3d899183a2` |
| Upstream `foundation` checkout | `e62d4f1b58e6bcb5eed017b36a42bb85d20dd6e8` |
| `pre_run_bundle_sha256` (exact match to Pre-Run Round 3) | `1767c5874bc8b15eee7f8d98abae460a400b0bce3c8b35c0d77c2cc7b847885d` |
| `inertial_wave_handoff_proof/InertialWaveHandoff.lean` | `8375178dd4f4cb4a95508243b10527e413745fd21cb20a635f0befb9330b38f5` |
| `inertial_wave_handoff_proof/receipt.json` | `0a5c28ae9f024139fe0e2d4b7d142b31ad55562a414f3a65c229b46017d152f7` |
| `results/.../per_world.jsonl` (`61` world rows) | `0766e5721506896bb67be3395ab5cdd1ed61ec7df7aebdab1d5b608222fa2c04` |
| `results/.../raw_arrays.npz` (`576/576` finite `(32,32)` float64 arrays) | `a0b4f747d49ea32686ae90569db772040f13d243e100ccc53ca4380b9278778a` |
| `results/.../summary.json` (`git_head_at_run == PIN`, `git_clean_at_run == true`) | `eb83beb1b2c46ab5c887be1c0fad28a79d5fc619d23349ada2fbace4b4e620ee` |
| `results/.../receipts.sha256` (`shasum -a 256 -c` 3/3 OK) | `99affa5e5cb309661de73cf28211ee1a6e1b7f35219ee64e318ca7fda38d89f4` |

- **Hygiene:** Zero absolute workstation home-directory path leaks, zero `__pycache__` directories, clean working tree throughout audit.
- **Seed Custody Verified:** `61` unseen sealed worlds (`G1: 4200001..4200003`, `G2: 4200109..4200124`, `G3: 4200201..4200212 & 4200251..4200262`, `G4: 4200301..4200318`), `135` SEALED vs. `59` DEV domain-separated streams (`0` overlap), all 8 retired pre-PIN Gate 2 seeds (`4200101..4200108`) permanently excluded.

---

## 2. Clean-Room Verification Summary

| Verification Track | Independent Result |
|---|---|
| Lean 4 Live Kernel Check (`-DwarningAsError=true`) | `12/12` declarations (`10` theorems + `2` lemmas), `0 sorry`, standard axioms only, `11/11` upstream Foundation digests matched |
| Unit Tests (`python3 -B -O` and `python3 -B`) | `8/8 PASS` in both modes |
| Clean-Room Gate & Holm Recomputation from Raw `per_world.jsonl` | `46/46` checks & `14/14` Holm–Bonferroni sign tests matched exactly (`G2: 16/16, p_holm=6.10e-5`; `G3: 24/24, p_holm=2.98e-7`; `G4: 18/18, p_holm=1.91e-5`) |
| Independent In-Memory Fine-Grid Physics Reconstruction | `90` phase fields (`<= 4.33e-13`), `42` velocity fields (`<= 7.82e-13`), `90` travels (`<= 1.21e-12`), `222` `E_rad`/`E_far`/`E_highk`/`v_rms` (`<= 7.61e-13` relative) |
| Author Dual Bit-Exact Replays (`-B -O` & `-B`, 4 workers) | `BIT-EXACT REPLAY VERIFIED (4/4 files match SHA-256)` in both modes |
| Auditor Independent Bit-Exact Replay (`-B -O`, 4 workers) | `BIT-EXACT REPLAY VERIFIED (4/4 files match SHA-256)` (`229.75s`) |

---

## 3. Mandatory Scientific Guardrails (Preserved Verbatim in Scope)

1. **Finite numerical scope:** Empirical results cover a periodic 2D `32×32` lattice (`b = 4`) with a single adaptive coarse/fine hierarchy. Recursive multi-level hierarchies, 3D lattices, and continuum scaling limits remain open.
2. **Error-energy interpretation:** `E_rad`, `E_highk`, and `E_far` are quadratic mechanical error-energy proxies (including coherent displacement error and excluding on-site pinning potential), not standalone physical radiation-flux measurements.
3. **Free-running localized pulse exception:** On Gate 3 `sg_pulse`, free-running `kirchhoff_kinetic_neutral` used lower mean active DOF (`0.5232` vs. `0.5445` for `rigid_lift`) and finished with slightly higher terminal `E_rad` (`3.9483` vs. `3.7395`, winning `3/12` free-running worlds). On the strictly equal-DOF matched mask (`rigid_matched_mask`), `kirchhoff_kinetic_neutral` won **`12/12` (`100%`)** (`3.9483` vs. `4.7596`). Equal-resolution-budget superiority is confirmed; unconditional free-running superiority on localized pulses is not claimed.
4. **Precise scope of kinetic neutrality:** In Gate 4, `kirchhoff_kinetic_neutral` achieved `4.4729` terminal `E_rad` vs. `4.9456` for equal-DOF `kirchhoff_full_matched_mask` (**`18/18` wins**, `p_holm = 1.91e-5`), because harmonic velocity lifting injected mean `+0.0213` kinetic energy per split-active step. Kinetic neutrality ($\Delta T_{\text{kin}} = 0$ to `<= 7.1e-15`) does **not** mean zero coarse→fine elastic topology jump: measured mean mixed-interface elastic split jump was positive (`+0.0358` for `kirchhoff_kinetic_neutral`, though `3.4×` smaller than `rigid_matched_mask`'s `+0.1226`).
5. **Bounded damping crossover:** Isolated single-parameter rigid/kinetic-neutral `E_rad` ratios dropped monotonically from `1.5302×` ($\gamma = 0.02$) and `1.5025×` ($\gamma = 0.25$) to `1.0323×` ($\gamma = 2.00$) and `1.0062×` ($\gamma = 14.00$). The reference bound $2\sqrt{8 J_{\text{eq}}} \approx 12.4384$ applies strictly to nonzero ($q \neq 0$) modes of the homogeneous linearized reference lattice (the uniform $q = 0$ mode is neutral and the evolving heterogeneous living lattice has a slightly shifted instantaneous spectrum). Gate 2A driven fluxon regimes co-vary drive and horizon to preserve travel distance.
6. **Aggregate ordering and endpoint topology:** Three-way instantaneous split ordering (`full < kinetic_neutral < rigid`) is an aggregate mean property (holding individually on `8/12` Gate 3 fluxon worlds). Fluxon winding parity is evaluated at the terminal endpoint $t = T$, not as continuous-time trajectory monitoring.
7. **Matched-mask and efficiency interpretation:** Matched-mask controls evaluate lift operators conditional on `kirchhoff_kinetic_neutral`'s resolution schedule. Active DOF measures active degrees of freedom; wall-clock speedup, memory footprint, and globally optimal adaptive scheduling require dedicated systems benchmarks.
8. **Formal-to-empirical boundary:** Lean 4 (`PROVEN (Lean 4)`) proves the exact analytical laws under their stated mathematical premises. Finite-lattice adaptive simulation trajectories, effect sizes, and numerical superiority remain empirical (`MEASURED (Audited)`).
