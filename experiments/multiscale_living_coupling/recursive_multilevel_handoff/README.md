# Experiment MS-3 — Recursive Multi-Level Living Wave Hierarchy, Heterogeneous Interface Refraction & True Sparse Speedup

- **Evidence Tiers:** **`PROVEN (Lean 4)`** (`12/12` declarations, `0 sorry`, standard axioms only) + **`MEASURED (Audited)`** (`47` unseen sealed worlds + `1` formal spot panel; independent cold-start audit by Astra: `AUDIT PASSED WITH GUARDRAILS`)
- **Immutable Sealed Verdict:** **`FAIL` (`3/4` gates, `45/46` checks, `14/14` Holm–Bonferroni sign tests PASS at `p_holm <= 9.77e-4`)** — preserved verbatim with exact mechanistic diagnosis of the single failed Gate 3 check.
- **Git Provenance (`research/ms3-recursive-multilevel-handoff`):**
  - `PIN`: `68ab6a7305800e37d4bb274132a35ac0f7042a8f` (`pre_run_bundle_sha256 = 2a22bc06107add44bcaf3c31fc4d978c72b5ec993bb33856600c2409b45e14de`)
  - `ARCHIVE`: `fe1192905a91516857ef886204168cbcef2a11ba` (`4` immutable receipts, bit-exact replay verified `4/4` under `-B -O` and `-B`)
  - Upstream Lean 4 Foundation: `e62d4f1b58e6bcb5eed017b36a42bb85d20dd6e8`

---

## Summary of Audited Sealed Results

| Track / Gate | Sealed Result | Key Quantitative Findings |
|---|---|---|
| **Formal Companion** (`RecursiveMultilevelHandoff.lean`) | **`PROVEN (Lean 4)`** (`12/12`) | Multi-level series conductance & ramp flux, tree Newton momentum, 2-stage Pythagorean kinetic-injection ladder, 1D weighted heterogeneous variational uniqueness & exact piecewise-linear recovery, Snell/Fresnel flux conservation, fixed-graph living Lyapunov balance, 3-level DOF bounds, heterogeneous `CliffordCLR` bruising, Foundation Module 92 bridge. |
| **Gate 1 — Formal Witnesses & Heterogeneous Tree ODE** | **PASS (`12/12`)** | All `10` analytical witnesses to `<= 1e-10` (`<= 1e-13` KKT/flux); `3` heterogeneous multi-level ODEs (`31/30`, `67/66`, `103/102` fast/slow edges), `symp_mom <= 1.08e-12`, `symp_ham <= 0.0169`, `2nd`-order refinement `0.2500`, monotone living $\mathcal{L}$ ascent with oscillating $\mathcal{F}$. |
| **Gate 2 — `128×128` Recursive 3-Level Living Handoff** (`16` worlds) | **PASS (`12/12`, `5/5` Holm `16W/0L`, `p = 7.63e-5`)** | Equal-DOF `kn` beats `rigid_3lvl_mm` (`1.600×` `E_rad`, `1.753×` `E_highk`) AND beats `kirchhoff_3lvl_full_mm` (`12.737 vs 14.641`, confirming compounding 2-stage kinetic injection at BOTH `L2→L1` and `L1→L0`); `16/16` living bond wins; `4.82%` active DOF, `4.69×` zero-omission memory compression, `16.77×` fewer force evaluations. |
| **Gate 3 — `128×128` Heterogeneous Media (`8` slabs + `8` lenses)** | **FAIL (`11/12`, `5/5` Holm PASS)** | **`16W/0L` (`p = 7.63e-5`) stiffness-weighted Kirchhoff beats unweighted `MS-2` harmonic lift on interface-straddling splits (`1.275×` overall: `1.205×` slab, `1.345×` lens; `6.24×` vs rigid)**; `16W/0L` vs rigid (`1.462×`) & static (`24.3×`); **`15W/1L` (`p = 2.59e-4`)** living vs frozen (`1.41×–3.85×` on `15/16` worlds), **missed ONLY aggregate mean ratio `1.092× < 1.20×`** due to one fringe coarse-interface scalar `k_int` broadcast outlier (`g3_lens_5200256`, block `(12, 16)`, causally localized by Astra: `0.380 → 0.026` on final-step swap). |
| **Gate 4 — `256×256` (`65,536`-Site) Sparse Scaling** (`12` worlds) | **PASS (`10/10`, `4/4` Holm `12W/0L`, `p = 9.77e-4`)** | **`1.51%` active DOF (`66×` DOF compression)**, **`12.78×` zero-omission persistent-array compression** (`0`-byte frame discrepancy verified across `960` frames), **`53.85×` fewer force evaluations**, beating 2-level by **`4.75×` DOF / `3.55×` memory / `4.59×` work**, and beating `rigid_3lvl_mm` (`1.607×`) & `kirchhoff_3lvl_full_mm` (`12W/0L`). |
| **Hardware Benchmark** (`wallclock_bench.json`, single-threaded `A-B-C / C-B-A`) | **PASS (`6/6` thresholds)** | Real end-to-end wall-clock speedup (including all splits, merges, 2:1 balance, edge rebuilds): **`3.67×` uniform / `2.79×` het_slab at `128×128`**; **`9.42×` uniform / `8.02×` het_slab at `256×256`** (**`4.15×–4.55×` faster than 2-level**). |

---

## Files & Navigation
- Pre-registered protocol & replay instructions: [`PROTOCOL.md`](PROTOCOL.md), [`REPLAY.md`](REPLAY.md)
- Pre-run & post-run independent audit ledgers: [`REVIEW.md`](REVIEW.md), [`POST_RUN_REVIEW.md`](POST_RUN_REVIEW.md)
- Visual dashboard: [`comparison.html`](comparison.html)
- Standalone hardware speedup receipt: [`wallclock_bench.json`](wallclock_bench.json)
- Formal Lean 4 companion: [`../recursive_multilevel_handoff_proof/RecursiveMultilevelHandoff.lean`](../recursive_multilevel_handoff_proof/RecursiveMultilevelHandoff.lean)
- Immutable sealed receipts: [`../../../results/multiscale_living_coupling/recursive_multilevel_handoff/`](../../../results/multiscale_living_coupling/recursive_multilevel_handoff/)
