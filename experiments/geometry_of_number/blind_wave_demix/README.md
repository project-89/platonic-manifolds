# Experiment R-J1 Panel 1 — Zero-Clamp Co-Evolution & Variational `env`-Gated Blind Wave De-Mixing

## Story Emerging from the Data

**What we were testing.** Two big questions sat at the heart of our joint bridge between an open number line and a wrapping modular clock — both tested strictly on a living, self-adjusting coupled-oscillator lattice with zero neural networks and zero artificial clamps or mid-run resets. First, under heavy corruption on the thirty-site clock, if we remove every last mid-run floor clamp and replace it with a smooth variational law, does co-evolving the living wave alongside the two maps actually pull them into cleaner geometry — and how does its unseen translation compare against simply fitting a wave afterwards to two uncoupled settled maps? Second, and much harder: what if we take a half-and-half mixture of two equally perfect, equally coherent worlds — the true clock and an exact scrambled twin or mirror twin — and hand the wave only a tiny local anchor that is one dimension short of seeing the full space? Can continuous, self-adjusting per-link springs blindly sort the real wave from its imposter twin better than keeping springs frozen, pooling guesses in discrete steps, or relying on the tiny anchor alone?

**Did it pass?** **Mixed — and reported completely honestly.** Half of our strict pre-registered gates passed outright (clearing every single foundational physics law and every heavy-corruption zero-clamp bridge check), while both blind wave-sorting gates failed narrowly, each missing two strict cutoffs out of ten. In all four misses the living lattice moved decisively in the right direction with clear confidence margins above zero: three missed only our tightest pre-registered significance thresholds, and one fell just a hair short of its absolute translation floor. The entire run was sealed beforehand, replayed bit-for-bit identically, and passed a cold cross-model independent audit with zero blocking issues and explicit reporting guardrails.

**Mechanically, why it behaved this way.**
- **Zero-clamp co-evolution buys real geometric sharpness, revealing a genuine trade-off.** Removing the last artificial mid-run reset worked seamlessly: on heavily corrupted worlds, the living wave amplified its own springs, starved scrambled decoys to dust, sharpened the open line's multiplicative prime scales, and even straightened overall ruler placement — something our earlier clamped bridge had failed to do. At the same time, our new after-the-fact wave control delivered an honest surprise: when you let the two worlds settle separately and fit a wave afterwards, that passive fit actually translated slightly more unseen numbers on average than co-evolving them together, even though the passive fit cannot sharpen the underlying number line's prime scales or straightness at all. Co-evolution earns sharper internal geometry rather than a higher passive translation score.
- **Blind wave sorting separates the twins strongly on average, but splits bimodally across worlds.** Starting from a tiny local anchor that is genuinely blind on its own, the continuous living springs decisively outperformed frozen springs, discrete pooled guessing, and the bare anchor on average — carving clean, sharp breaks between the real wave and its equally coherent rival where frozen springs never carved a single one. Yet roughly half the worlds locked onto a spotless clean break while the other half settled into a confident, half-sorted compromise. That world-to-world bimodality created just enough spread to miss our strictest significance bars and push average mirror-twin translation a hair below its floor. Starting from zero anchor at all remains an honest negative result because independent rotation planes can still freeze into opposite-sign chimeras.

**What this tells us to try next.** We do not loosen thresholds after the fact or re-run spent seeds. Instead, this clean diagnostic split points straight to two crisp next moves: (1) investigate *why* roughly half of blind-sorting worlds stall in half-sorted local compromises (and whether gentler annealing or slower symmetry-breaking unlocks them on a fresh pre-registered panel), and (2) treat the co-evolution geometric-sharpening versus post-hoc translation trade-off as its own focused design clue — while moving ahead with our partner track into the frozen-model geometric microscope on real cached language models.

---

## Technical Details & Receipts

**Epistemic Tier:** `PROVEN (Lean 4)` (`13` public theorems/lemmas, `0 sorry`, standard axioms only — see scope boundaries below) + `MEASURED (Audited)` (**Honest Partial Pass / Overall `FAIL`:** `overall_pass = False`, **`2/4` strict gates PASS**, **`57/61` literal checks PASS**, `78` strictly disjoint production worlds `1100001..1100078`).

### Provenance, Replay & Cross-Model Audits
- **Pre-Registered Protocol & Replay Guide:** [PROTOCOL.md](PROTOCOL.md) · [REPLAY.md](REPLAY.md)
- **Lean 4 Formal Proof Packet (`PROVEN (Lean 4)`):** [BlindWaveDemix.lean](../blind_wave_demix_proof/BlindWaveDemix.lean) · [Proof README](../blind_wave_demix_proof/README.md) · [Proof Receipt](../blind_wave_demix_proof/receipt.json) (`13` public theorems/lemmas, `0 sorry`, axioms $\subseteq$ `[propext, Classical.choice, Quot.sound]`, SHA-256 `6468b51bf5290bd2dafecd6f032e5f5cb932ab55403184a43026290450cd3872`, pinned to Foundation `18f6765b378fb3f6eda61cf53f9e10a4984bac7b`, verified under both `-B` and `-B -O`).
- **Pre-Run Adversarial Review (Codex `gpt-6.3-astra`, R1 `REVISIONS REQUIRED` -> R2 `APPROVED FOR PIN`, `0 P0 / 0 P1 / 2 P2`):** [REVIEW.md](REVIEW.md)
- **Post-Run Cold Independent Audit (Claude Opus 5.5, `AUDIT PASSED WITH GUARDRAILS`, `0 P0 / 0 P1 / 5 P2`):** [POST_RUN_REVIEW.md](POST_RUN_REVIEW.md)
- **Locked Git `PIN`:** `d3802e1c1134981401c5aa9cbaa9297f02348667` (`14`-file `pre_run_bundle_sha256 = f021663475dd322f08aeb38aef4af463b3ac52c3b8eec6b132a83a32bedaff4b`)
- **Immutable Raw `ARCHIVE`:** `d15985ce0c2852d9ee364e5ba52ab60e957aa8c2` (`ARCHIVE^ == PIN`, strictly `7` files in `results/geometry_of_number/blind_wave_demix/`, `0`-byte diff on all `14` `BUNDLE_FILES`)
- **Production Runtime:** `1853.022s` (`8` workers, single-threaded BLAS pinned, Python `3.11.2`, NumPy `2.3.5`, SciPy `1.17.0`, macOS ARM64)
- **Full `-B -O` Bit-Exact Replay:** **`PASS` (`REPLAY 100% BIT-EXACT in 1837.8s | 6/6 artifacts verified`)**; independent Claude Opus 5.5 `-B -O` spot replays verified all `50/50` archived arrays in `raw_arrays.npz` (`0` non-finite), `8/8` unit tests, all `48` de-mixing worlds rebuilt (`0/6` held vectors in Phase 1/2), and clean-room statistical recomputation (`0.0` max deviation across all `61/61` checks).
- **SHA-256 Receipts (`results/geometry_of_number/blind_wave_demix/receipts.sha256`, `5/5 OK`):**
  - `raw_results.json`: `baf96d89ba76359546ebd29a86d111894ce46a06e7f832e2cf5a9950d1ce39cf`
  - `verdict.json`: `75954515b4538a67f307e2767bcf4452ac55ca9679b365b6441405ffb6d84c56`
  - `summary.json`: `d041d0b663edbdb01fa4b25d2a10ce6bb462fe4299600707cd6196b35749e6df`
  - `raw_arrays.npz`: `0acbfb4056b36ff6003c1ed4b8487c71e7b8db6410a5f23c20a1a6f41ce1c2da`
  - `manifest.json`: `a52067767a1a6b49d9ba75e7e1258ef99250dcc458026362bfb1c89cc866ecbb`

---

### Four-Gate Confirmatory Scoreboard (`2/4` Gates PASS, `57/61` Checks PASS, `overall_pass = False`)

#### Gate 1 — First Laws, Variational `env`-Gated Chain Rule, Exact Rival Locks & Autonomous Lyapunov (`n = 6 + 3`, `31/31 PASS`)
- `frechet_max_err = 2.72e-9` (`<= 1e-8`), `gauge_max_err = 3.36e-15` (`<= 1e-12`), `mirror_galois_max_err = 3.94e-15` (`<= 1e-12`), `variational_env_grad_max_err = 1.04e-7` (`<= 1e-5`, including shape-deforming `err_shape_dir = 4.63e-8`).
- **`Z_30` zero-clamp (`1100001..1100003`):** `work_auto = 0.0`, `balance_err <= 8.41e-8`, `min_dF_post >= +3.16e-5`, `RK2 refine_ratio <= 0.24985`, `pred_agree = 1.0`, `.npz` restore `0.0`, `K_min = 1.25e-39 > 0`.
- **`Z_42` zero-clamp (`1100004..1100006`):** `work_auto = 0.0`, `balance_err <= 8.81e-8`, `min_dF_post >= +9.10e-5`, `RK2 refine_ratio <= 0.24997`, `pred_agree = 1.0`, `.npz` restore `0.0`, `K_min = 2.20e-39 > 0`.
- **Blind de-mixing ODE (`demix_z30`, `[28, 38]`):** `work_auto = 0.0`, `balance_err <= 1.41e-9`, `min_dF_post >= +3.95e-5`, `RK2 refine_ratio <= 0.24978`, `K_min = 2.81e-13 > 0`.

#### Gate 2 — Zero-Clamp Heavy-Corruption Co-Evolution vs. Sham & Post-Hoc (`Z_30`, `35%` Open Lies, `n = 24`, `10/10 PASS`)
| Check / Diagnostic | `one_wave` vs. Comparator | W / L / T | Mean / Med Diff & 95% CI | `p_holm` (`p_wilcoxon`) | Status |
|---|---|---|---:|---:|---|
| `g2_c_wave_vs_shuffled` | `0.839` vs `0.142` | `24 / 0 / 0` | `+0.697` `[+0.601, +0.783]` | `2.38e-7` (`5.96e-8`) | **PASS** |
| `g2_K_wave_vs_shuffled` | `0.995` vs `0.026` | `24 / 0 / 0` | `+0.969` `[+0.755, +1.169]` | `2.38e-7` (`5.96e-8`) | **PASS** |
| `g2_held_trans_vs_shuffled` | `82.6%` (`x2q 79.9%`, `q2x 85.4%`) vs `2.4%` | `24 / 0 / 0` | `+0.802` `[+0.677, +0.910]` | `2.38e-7` (`7.55e-6`) | **PASS** |
| `g2_lam_err_vs_decoupled` | `0.0430` (med `0.0154`) vs `0.0577` (med `0.0367`) | `19 / 5 / 0` | med `+0.0136` `[+0.0048, +0.0279]` | `3.31e-3` (`0.0115`) | **PASS** |
| `g2_arch_noninferior_inferential` | `92.4%` vs `90.2%` decoupled | `3 / 2 / 19` | `+0.0221`, `ci95_lo = -0.0196 >= -0.08` | — | **PASS** |
| `g2_fin_noninferior_inferential` | `98.3%` vs `99.2%` decoupled | `0 / 2 / 22` | `-0.0083`, `ci95_lo = -0.0208 >= -0.05` | — | **PASS** |
| *Diag:* `med_ae` vs `decoupled` | `0.593` (med `0.0097`) vs `0.675` (med `0.0573`) | `17 / 7 / 0` | mean `+0.082`, med `+0.0194` `[+0.0062, +0.0402]` | `0.0320` (`0.0475`) | *Diag (+)* |
| *Diag:* `mae` vs `decoupled` | `0.714` (med `0.0146`) vs `0.855` (med `0.0637`) | `19 / 5 / 0` | mean `+0.142`, med `+0.0263` `[+0.0183, +0.0498]` | `0.0033` (`0.0157`) | *Diag (+)* |
| *Diag:* `held_trans` vs `post_hoc` | **`82.6%` vs `92.0%`** (`x2q 91.0%`, `q2x 93.1%`) | **`2 / 8 / 14`** | **`-0.0938` `[-0.215, +0.017]`** | `0.989` (`0.931`) | *Trade-off* |
| *Diag:* `c_wave` vs `post_hoc` | mean `0.839 vs 0.893`, med **`0.996 vs 0.960`** | `16 / 8 / 0` | mean `-0.054`, med `+0.0098` | `0.0758` (`0.550`) | *Trade-off* |

#### Gates 3 & 4 — Blind 50/50 Wave De-Mixing from Rank-Deficient `S = 7` Seed (`n = 24` each; Gate 3 `8/10 FAIL`, Gate 4 `8/10 FAIL`)
| Metric (Arm Means) | Gate 3 (`galois11`: $11n+5 \bmod 30$) `live_single / discrete_pool / frozen / seed_only` | Gate 4 (`mirror`: $31 - n$) `live_single / discrete_pool / frozen / seed_only` |
|---|---|---|
| `new_auc` | **`0.858`** / `0.680` / `0.714` / `0.536` | **`0.9585`** / `0.819` / `0.749` / `0.411` |
| `new_pa` (`exact_pa` rate) | **`0.860` (`50.0%`)** / `0.713` (`16.7%`) / `0.703` (`29.2%`) / `0.507` (`16.7%`) | **`0.958` (`58.3%`)** / `0.826` (`50.0%`) / `0.735` (`12.5%`) / `0.434` (`4.2%`) |
| `t1_cliff` rate | **`45.8%` (`11/24`)** / `16.7%` / **`0.0%`** / `12.5%` | **`54.2%` (`13/24`)** / `12.5%` / **`0.0%`** / `4.2%` |
| `held_trans` | **`0.715`** / `0.438` / `0.476` / **`0.194`** | **`0.785`** (med `1.0`) / `0.524` / `0.323` / **`0.059`** |
| `cliff_margin` | **`+0.046`** / `-0.412` / `-0.474` / `-0.632` | **`+0.185`** / `-0.304` / `-0.497` / `-0.834` |

**Exact Pre-Registered Primary Contrasts & All `4` Misses (Reported Literally):**
- **Gate 3 (`8/10 FAIL`):** Passed all `6/6` floors plus `g3_new_auc_vs_discrete_pool` (`18W/2L/4T`, `+0.178`, `p_holm = 6.04e-4 < 0.01`) and `g3_ht_vs_seed_only` (`19W/1L/4T`, `+0.521`, `p_holm = 8.01e-5 < 0.001`). **Missed `2/10`:**
  1. `g3_margin_vs_frozen`: `19W/5L/0T`, mean diff `+0.520`, CI `[+0.301, +0.753]`, `p_holm = 3.31e-3 > 0.001` (Wilcoxon `1.61e-4`).
  2. `g3_new_auc_vs_seed_only`: `17W/3L/4T`, mean diff `+0.322`, CI `[+0.209, +0.435]`, `p_holm = 2.58e-3 > 0.001` (Wilcoxon `1.09e-4`).
- **Gate 4 (`8/10 FAIL`):** Passed `5/6` floors plus `g4_margin_vs_discrete_pool` (`22W/2L/0T`, `+0.489`, `p_holm = 5.38e-5 < 0.01`), `g4_ht_vs_frozen` (`20W/3L/1T`, `+0.462`, `p_holm = 4.88e-4 < 0.001`), and `g4_ht_vs_seed_only` (`22W/0L/2T`, `+0.726`, `p_holm = 9.54e-7 < 0.001`). Diagnostic `new_auc` beat `discrete_pool` `18W/0L/6T` (`p = 3.81e-6`), `frozen` `23W/1L` (`p = 1.49e-6`), and `seed_only` `23W/0L/1T` (`p = 1.19e-7`). **Missed `2/10`:**
  3. `g4_live_ht_floor`: mean `held_trans = 0.7847 < 0.80` (median `1.0`, missed by `0.0153`).
  4. `g4_ht_vs_discrete_pool`: `13W/3L/8T`, mean diff `+0.260`, CI `[+0.111, +0.420]`, `p_holm = 1.064e-2 > 0.01` (Wilcoxon `3.57e-3`, missed by `0.00064`).

---

### Explicit Epistemic Guardrails & Non-Claims
1. **Honest headline:** `overall_pass = False` (`2/4` gates, `57/61` literal checks). `R-J1` Panel 1 is **not** an overall pass.
2. **No post-hoc goalpost moving or spent-seed reruns:** All `4` misses above are preserved permanently on spent production seeds `1100001..1100078`. Any follow-up requires a new pre-registration on fresh seeds.
3. **Bimodal blind de-mixing:** Clean Tier-1 cliff separation occurred in `45.8%` (Gate 3) and `54.2%` (Gate 4) of worlds, and exact pairing in `50.0%` / `58.3%`; blind de-mixing is strongly above all controls on average, not reliable per world.
4. **Gate 2 co-evolution vs. post-hoc trade-off:** Zero-clamp `one_wave` sharpened `lam_err` (`19/5`) and `med_ae` (`17/7`) over `decoupled` (which `post_hoc` leaves untouched), but **lost to fixed-geometry `post_hoc` on mean `held_trans` (`0.826 vs 0.920`, `2W/8L/14T`)**. Co-evolution is not shown to outperform post-hoc wave fitting on held-out translation.
5. **Zero-seed (`S = 0`) negative preserved:** Pure zero-seed blind mirror breaking in multi-plane $SO(8)$ stalled (`0/6` exact in DEV calibration) due to Cartan-plane sign chimeras; Gates 3 and 4 start from a rank-deficient `S = 7` local seed drawn from the true branch.
6. **Codex R2 `P2-1` (Rank interpretation):** Phase 1 optimizes an unrestricted skew-symmetric matrix in $\mathfrak{so}(8)$ on `7` rank-deficient seed observations (linear span rank `7 < 8`); interpret Gate 3/4 recovery as dimensional recovery from rank-deficient `7`-site observations rather than a constrained $SO(7)$ Lie-subalgebra projection.
7. **Codex R2 `P2-2` (Explicit Phase-2 constants):** Phase-2 mobility and widening constants are explicit and locked in hashed `physics.py` (`demix_eta_k_wave = 1.0`, `demix_T_lock_end = 6.0`, `demix_T_rg_end = 24.0`, `demix_T_blend_end = 28.0`, `demix_T_end = 38.0`).
8. **Lean 4 scope honesty (`P2-A` & `P2-B`):** The `13` formal declarations prove sign/dichotomy laws, exact algebraic/combinatorial identities, and a *conditional* autonomous ascent theorem. Lean *defines* `gatedClrDrift := env * clrDrift` (the variational gradient equivalence is verified numerically in Gate 1, not formally in Lean), and `galois_wave_exact_lock` proves the lock for the unreduced affine twin $\exp((mn+b)A)q_0$ (the reduced $\bmod\,30$ map additionally requires $\exp(30A) = I$, which holds on ideal $\mathbb{Z}_{30}$ crystal eigenvalues and is checked numerically at `8.88e-16` in Gate 1).
9. **Mathematical non-claims (`PROTOCOL.md §5`):** Zero claim toward the Prime Number Theorem, the Riemann Hypothesis, nontrivial zeros of $\zeta(s)$, or a global adelic product formula.
