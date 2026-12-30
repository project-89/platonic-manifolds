# Experiment `R-J13` — Adelic Metriplectic Coherence Ascent

## Story Emerging from the Data

Number theory sits on a fundamental clash: stepping forward by one and stretching by a multiplier do not commute. Earlier experiments explored two separate faces of that clash — continuous waves along the number line on one side, and wrapping modular remainder clocks on the other. Here we coupled both sides inside one self-adjusting physical system and tested three concrete questions without a single neural network or random matrix draw: whether non-commuting symmetry breaking can pick out genuine scaling operators and prime scales on its own, whether combining continuous scale waves with modular clock waves multiplicatively rather than additively clears away both kinds of wave ghosts at once, and whether turning on living non-commuting shift-and-stretch couplings pushes a purely deterministic arithmetic spectrum cleanly from uncoupled disorder through time-symmetric chaos into time-asymmetric quantum chaos.

All four pre-registered gates passed every single check on the first locked run, reproduced bit-for-bit on independent replay, and cleared independent cold-start review with explicit guardrails. On operator selection, a pure symmetry-breaking rule with no built-in product-checking shortcut separated genuine scaling operators from both commuting shifts and scrambled permutations and ignited every prime scale up through thirteen while starving every composite between them — and just as honestly broke down when arrival order was scrambled and stopped right at its finite clock horizon before seventeen. On two-place wave coupling, multiplying the continuous scale envelope with the modular clock response concentrated virtually all bond energy onto the true resonance while starving both nearby real-line decoys and far-away modular wrap aliases, whereas adding the exact same two signals left nine-tenths of the bond energy leaking into false aliases (though both rules still picked the same winning peak inside our constructed target-centered candidate bank). Most strikingly, across sixteen completely unseen larger prime clocks with zero random numbers anywhere, the living threshold rule autonomously melted subcritical systems down into uncorrelated Poisson-like spacing, self-ignited supercritical time-symmetric systems squarely onto the orthogonal chaotic reference band, and — once a directional chiral phase twist was switched on — lifted every single one of those sixteen clocks cleanly onto the unitary chaotic reference band, sweeping matched one-dimensional rings, frozen weak couplings, and melted chiral controls unanimously, while an explicit matched-endpoint frozen control confirmed that the living rule's exact causal role here is autonomously choosing the coupling strength rather than deviating from an already tuned operator.

This establishes a sharp, honest boundary for what comes next: the coupled wave mechanics and deterministic spectral transition work cleanly under strict zero-cheat controls, while future tests should replace target-centered candidate banks with structurally blind search layouts and probe wider unseen prime banks for deeper spectral diagnostics.

---

## Technical Details & Receipts

- **Evidence Tiers:**
  - **`PROVEN (Lean 4)`:** `12` declarations in [`AdelicMetriplecticCoherence.lean`](../adelic_metriplectic_coherence_proof/AdelicMetriplecticCoherence.lean) (`0 sorry`, `-DwarningAsError=true`, standard axioms `[propext, Classical.choice, Quot.sound]` only, `Foundation` HEAD `e62d4f1b58e6bcb5eed017b36a42bb85d20dd6e8`, [`receipt.json`](../adelic_metriplectic_coherence_proof/receipt.json)).
  - **`MEASURED (Audited)`:** Locked confirmatory archive promoted via independent cold-start audit ([`POST_RUN_REVIEW.md`](POST_RUN_REVIEW.md), **`AUDIT PASSED WITH GUARDRAILS`**, `0 P0 · 0 P1 · 4 P2` non-blocking guardrails).
- **Provenance & Custody:**
  - **`PIN` Commit:** `7bd1d308b4e15e98b79763bd449d5b99079a4517`
  - **`ARCHIVE` Commit:** `9b952c0fb44a07ae5cdc7a09407d99165c07c97f` (`ARCHIVE^ == PIN`, empty `experiments/` diff)
  - **`pre_run_bundle_sha256` (12 files):** `a5f93cb121b3ca799439ee2cec6e41b2bf61d0ecbd315dee1521a86e6de3f234`
  - **Pre-Run Audits:** [Round 1 (Astra)](t3-thread://v2/ca1e0d6c-caa5-40a8-bc9c-c907a214af4f/thread:delegated-task:command%3Amcp%3A9046fc9b-f567-4e27-ae2a-e3358594168a%3Adelegate-task%3Arj13-prerun-review-r1-astra) (`REVISIONS REQUIRED`, `0/5/3`) → [Round 2 (Astra)](t3-thread://v2/ca1e0d6c-caa5-40a8-bc9c-c907a214af4f/thread:delegated-task:command%3Amcp%3Ad556465e-a7b0-479f-9de7-015fa618d554%3Adelegate-task%3Arj13-prerun-review-r2-astra-final) (`APPROVED FOR PIN`, `0/0/3`) · [`REVIEW.md`](REVIEW.md)
  - **Post-Run Audit:** [Independent Cold Audit (Astra)](t3-thread://v2/ca1e0d6c-caa5-40a8-bc9c-c907a214af4f/thread:delegated-task:command%3Amcp%3Ae85b105c-e09d-4ef9-a6a0-977ebf83554b%3Adelegate-task%3Arj13-postrun-audit-astra) (`AUDIT PASSED WITH GUARDRAILS`, `0/0/4`) · [`POST_RUN_REVIEW.md`](POST_RUN_REVIEW.md)
  - **Replay:** `BIT-EXACT REPLAY VERIFIED (4/4 files match SHA-256)` under `-B -O` (`8.47s` / `8.98s` auditor) and `-B` (`8.42s`).
  - **Visual Comparison Dashboard:** [`comparison.html`](../../../results/geometry_of_number/adelic_metriplectic_coherence/comparison.html)

### Archived Confirmatory Results (`PASS`: `4/4` Gates, `47/47` Checks)

| Gate | Scope & Accounting | Key Sealed Metrics | Statistical / Bank Verdict |
|---|---|---|---|
| **Gate 1** | `14/14` checks (`1` algebra panel + `3` seeded $J+M$ trajectories `q ∈ {11, 23, 31}`) | `weyl_err = 0.0`, `ham_err = 0.0`, `norm_drift <= 1.33e-15`, `bal_quarter <= 2.63e-7`, `refine_k <= 0.2004`, `refine_psi <= 0.2000`, `restore_diff = 0.0` | **PASS** |
| **Gate 2** | `11/11` checks (`n = 24` randomized worlds; zero `relChain` penalty) | `norm_auroc = 1.000`, `norm_purity = 0.9999993`, `artin_f1 = 1.000`, `artin_purity = 0.9999999`, `living = 1.0000` vs `leaky = 0.980`, `raw_comm = 0.907`, `scrambled = 0.822` (`1.583` false comp. in `22/24`), `frozen = 0.300`, `commuting = 0.161`; `d17_cutoff = 1.0` | **PASS** (`5/5` Holm `24W/0L`, `p_holm = 2.98e-7`) |
| **Gate 3** | `10/10` checks (`n = 24` randomized worlds; fixed `sigma_r = 0.0012`, `96` candidates) | `exact = 1.000`, `wrap_auroc = 1.000`, `local_auroc = 1.000`, **`bond_purity = 0.9999996`** vs **`additive_sum = 0.0978`** (`simple_leaky ≈ 0.8986`), `living = 1.0000` vs `leaky = 0.970`, `additive = 0.729`, `modular = 0.254`, `archimedean = 0.243`, `frozen = 0.153`; `eval_count = 96` | **PASS** (`5/5` Holm `24W/0L`, `p_holm = 2.98e-7`) |
| **Gate 4** | `12/12` checks (`16` deterministic held-out prime clocks `307..397`, zero random draws) | `comm_circ = 7.04e-13`, `melted = 0.3950`, `subcrit_chiral = 0.3950`, `1d_ring = 0.3950`, `frozen_k0 = 0.4079`, **`living_GOE = 0.5317`** (ref `0.5307`), **`living_GUE = 0.5974`** (ref `0.5996`); `frozen_matched_endpoint_diff = 0.0` | **PASS** (`5/5` deterministic bank contrasts **`16/16` wins**, `GUE - GOE = +0.0657`) |

### Archive SHA-256 Receipts

- `summary.json`: `c5af90e3bd5cdf77467d8cca9b71f73b2ac1b61587cf1b8495303212b084aae1`
- `per_world.jsonl`: `8a578ba2bcaaa01508538199d1da44f8114c2eee02e3dd16e0a55a39c519a43e`
- `raw_arrays.npz`: `9f373042bb0b5a2e43595ea2d76ed180e82896f790269fcc7bf200f704a02fef`
- `receipts.sha256`: `293e73181daeb2e111a4227051e000e632648045c54f4ff24097361f835bc969`

### Guardrails

Preserved in full from [`POST_RUN_REVIEW.md`](POST_RUN_REVIEW.md): (1) Lean proves the 12 algebraic/component laws while coupled trajectory balance (`dF/dt = D_M`) is numerically audited across 3 trajectories; (2) Gate 2 confirms order dependence (`22/24` scrambled false composite ignitions) and finite-bank saturation prior to `d = 17`, with bounded/noise-matched comparators and `simple_leaky` matching `F1 = 1.0`; (3) Gate 3's fixed `sigma_r = 0.0012` eliminates bandwidth leakage while the constructed 96-resonator bank remains target-centered (`O(K_cand)` evaluation) and the decisive advantage over additive/leaky controls is bond concentration purity (`0.9999996` vs `0.0978` / `0.8986`); (4) Gate 4 proves autonomous coupling selection (`0.25 -> 2.09e-5` vs `2.4786`, exact `0.0` discrepancy vs matched-endpoint frozen control) and finite-size reference-band agreement on 16 spectral-held-out primes (`311` appears in the separate Artin witness ladder), with zero asymptotic universality or Riemann Hypothesis claims.
