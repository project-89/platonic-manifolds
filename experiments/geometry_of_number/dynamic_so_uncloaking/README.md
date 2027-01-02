# Experiment `R-J23` — Zero-Knob Equilibrium Reset (`K ← K*`), Girth-8 Symplectic Uncloaking, Quenched High-Noise Survival (`r_eff = 7`), & Non-Stationary Crack Tracking

*`PROVEN (Lean 4)` + `MEASURED (Audited)` · Overall Pre-Registered Verdict: **`PASS`** (`4/4` gates, `32/32` checks, `5/5` invariants, `88` sealed worlds) · Independent Cold-Start Post-Run Audit (Claude Opus 5.6): **`AUDIT PASSED WITH GUARDRAILS`** (`0 P0 / 0 P1 / 7 non-blocking P2 notes`)*

## Story Emerging from the Data

Experiment `R-J22` showed that one local living coupled-oscillator law could uncloak hidden crystals up to eight thousand sites without neural networks, coordinates, or labels — while leaving four sharp frontiers open: stray single surface atoms still bridged the outer rims of every large crystal, girth-six diamond defeated triangle and square checks yet still fell to six-step hexagon checks, harsh background noise could evaporate real crystal bonds when the survival cutoff sat too high, and every crystal tested so far was static rather than changing over time.

In `R-J23`, we tackled all four frontiers at once across eighty-eight sealed worlds backed by six kernel-checked Lean 4 theorems and a compiled deterministic engine. All four pre-registered gates, all thirty-two checks, and all five structural invariants passed on the first sealed run, and an independent cold-start audit recomputed every metric directly from the raw bond arrays with zero mismatches and independently replayed seven representative worlds byte for byte (`AUDIT PASSED WITH GUARDRAILS`).

Mechanically, four clean discoveries emerged from the living physics:
- **Equal footing rescues every stray surface atom with zero reset-amplitude knobs.** Forensics on `R-J22` revealed that every single residual detached atom on large crystals was a single site dangling off one rogue clutter bond. Lifting dead crystal bonds only partway to a low safety floor left the rogue clutter bond at full strength, letting it overpower low-degree crystal rims. Resetting *every* bond uniformly back to the same neutral resting strength puts crystal neighbors and the lone rogue link on equal footing — so the coherent crystal majority outvotes the rogue bond and eliminates detached sites completely across noisy three-dimensional crystals, heavy-clutter diamond, and multi-world four-thousand- and eight-thousand-site crystals.
- **Exact girth-eight symplectic geometries blind every short-loop detector simultaneously.** On incidence graphs of symplectic generalized quadrangles whose shortest closed loops take eight steps, triangle checks, square checks, and compiled six-step hexagon checks all drop simultaneously to coin-flip guessing. Because our living network relaxes the continuous geometry collectively rather than counting loops, it recovers every crystal cleanly, uncloaks the scrambled seam, and strictly beats every tested static spectral baseline — including exact natural-rank spectral projectors.
- **Raising the coordination cutoff keeps noisy crystals physically alive.** Heavy geometric noise lowers average alignment across every true crystal bond. When the living survival bar sits above that noisy average, even genuine crystal bonds evaporate; raising the coordination parameter lowers the cutoff below the noisy crystal alignment, keeping the crystal physically strong while random clutter still washes out and holding a modest unanimous edge over four-cycle loop checks.
- **Moving cracks need a blind equilibrium reset to escape the dead-bond trap.** When a crack heals in one place while a new crack opens elsewhere mid-run, frozen bonds stay blind to the new crack and unpulsed living bonds remain permanently trapped near zero at the old healed crack. A single uniform reset triggered at the transition wakes every bond blindly without knowing where either crack sits — healing the closed crack back to full strength, severing the brand-new crack cleanly, and avoiding false healing on a stationary control whose crack never moved.

Just as importantly, the audit and our pre-registered disclosures keep ten honest boundaries in plain view: no full eighty-eight-world duplicate replay was completed (recorded transparently as a protocol deviation, with seven worlds independently replayed bit-exactly and all large worlds verified via raw-array recomputation); "zero-knob" applies strictly to the reset amplitude rather than all dynamical parameters; Gate 4 was told when the epoch switched without a cold-restart control; only static one-pass baselines were tested; and a real few-percent single-bond re-bridging tail observed during development stress runs remains physically possible even though no sealed world tripped it.

---

## Technical Details & Receipts

### 1. Formal Spine (`PROVEN (Lean 4)`) & Cryptographic Provenance

- **Lean 4 Companion:** [`DynamicSOUncloaking.lean`](../dynamic_so_uncloaking_proof/DynamicSOUncloaking.lean) (`6/6` kernel-verified declarations, `0 sorry`, `-DwarningAsError=true`, axioms $\subseteq [\text{propext}, \text{Classical.choice}, \text{Quot.sound}]$, pinned `Foundation` ancestor `73607b2f2ac580a25e2201ce3f4fbbdd2562142a` with `10/10` upstream SHA-256 checks, proof SHA-256 `a7006cf3e0a72e30cc85c70abef9abcc69815e7453466dc9e9aefab2dba31c53`).
  1. `zero_knob_equilibrium_reset_pendant_escape` — uniform reset `K ← K*` lifts pendant escape stiffness by `d_s (1 - β) q K*` over floor pulse `β K*`, slashing escape threshold to `q > 1/d_s`, with strictly positive Riemannian `O(D)` second variation.
  2. `symplectic_generalized_quadrangle_exact_girth_eight` — over **every** field `F` (`𝔽_4` for `2 × W(4)`, `𝔽_5` for `W(5)`), proves Levi graph girth `≥ 8` (`n_3 = n_4 = n_5 = n_6 = n_7 = 0`); exact equality `girth == 8` is verified numerically in Gate 1.
  3. `quenched_holonomy_exponential_cycle_attenuation_and_clr_threshold` — exact `q > q^4 > q^6 > 0` cycle attenuation and `Foundation.CLR` `4/r` survival threshold separating `r = 5` (`0.80`) from `r = 7` (`4/7`).
  4. `nonstationary_dead_bond_obstruction_and_blind_reset_rehealing` — exponential dead-bond trap `K(t) ≤ ε exp(η(1/2 - 2/r) t)` without reset vs. simultaneous equilibrium maintenance on healed Crack A and subcritical exponential decay on new Crack B after `K ← K*`.
  5. `post_reset_free_capital_ascent_and_subcritical_decay` — autonomous post-reset `SO(D) + Foundation.CLR` Free-Capital ascent `dF_mat/dt ≥ 0` and subcritical clutter decay.
  6. `foundation_clifford_clr_anchor_rj23` — explicit anchor to `Foundation.CliffordMotherPrimitive`, `Bessel.R0_lt_half`, `JointCoherenceAscent`, `MaxwellOrganogenesisAndScaleLaws`, and Rung-2 Module `92`.
- **Pre-Run Audits (Cold-Start Opus 5.6):** R1 `REVISIONS REQUIRED` (`0 P0 / 3 P1 / 11 P2`) → R2 (`0 P0 / 1 P1 / 5 P2`, `APPROVED FOR PIN` once `PROTOCOL.md` tail disclosure was corrected while keeping all `11` executable/proof/test files bit-identical).
- **Locked 12-File `pre_run_bundle_sha256`:** `15cc74bb5f67d6fcf8881a72c6281ab9d7c5bfd01e1c4b71bb7776b75e15aa59`
- **Clean `PIN` Commit:** `ec0ecf8b0b915b513724646ccdb4b14ba2bf5aeb`
- **Immutable `ARCHIVE` Commit (`HEAD~1 == PIN`, 4 archive files only):** `761edee038a35036986c9ab0b03cfd1d6dbfc746` (`88` worlds, `88` unique sealed seeds in `[1_250_100, 1_253_203]`, `elapsed = 12763.6s`)
  - `per_world.jsonl`: `0ac2dcffc47191809129cc7788f9b4f9917ad0a7b1e2ff46369dd506daeefde7`
  - `raw_arrays.npz`: `0821ee8a053aadfe2f4a927b390dfe2fa99fc6e905566ebb2b4492a403665f88` (`195` arrays)
  - `summary.json`: `e7e3a59f032c5273db818912e2532a2b5985153101bac4e9848d283c19a5dce0`
  - `receipts.sha256`: `1c44368c16d66e9c65af2a012d4dd99dc378d91b825505d56ed47723f66dc753`
- **Cold Post-Run Audit ([`POST_RUN_REVIEW.md`](POST_RUN_REVIEW.md)):** **`AUDIT PASSED WITH GUARDRAILS`** (`0 P0 / 0 P1 / 7 P2`; `1,702/1,702` clean-room raw-array metric comparisons exact `<= 6.7e-16`; `195/195` NPZ arrays; `32/32` checks & exact Holm `p`-values; `7/7` cross-flag `-B` spot replays bit-exact; protocol replay deviation explicitly documented below).
- **Interactive Dashboard:** [`results/geometry_of_number/dynamic_so_uncloaking/comparison.html`](../../../results/geometry_of_number/dynamic_so_uncloaking/comparison.html)

---

### 2. Sealed Confirmatory Scoreboard (`4/4` Gates, `32/32` Checks, `5/5` Invariants)

#### Gate 1 — Foundations, Lean 4 Verification, C++ / `hex6` Parity & Fine-`dt` Audit (`8/8 PASS`)
- Gauss CF `4.44e-16`; `K*(5)` residual `1.11e-16`, `K*(7)` residual `0.0`.
- Thm 1 Hessian: `Dia111` rim `h_reset = +0.3133 > 0` vs `h_floor = -0.0101 < 0`, `3D` rim `h_reset = +0.6450 > 0`, 5-point `hess_err = 3.06e-9`.
- Thm 2 exact graphs: `W(4)` (`N=170, M=425, girth=8`), `W(5)` (`N=312, M=936, girth=8`), `Dia111` (`girth=6`), all bipartite with `n_3 = n_4 = Tr(A^5) = 0`.
- Thm 3: `q1 = 0.6792 > q4 = 0.2123 > q6 = 0.0993`; `drift(r=5) = -0.0105 < 0 < drift(r=7) = +0.0066`.
- Thm 4: Cayley-RK2 `0` monotonicity violations, `bal_err = 6.07e-6`, `orth_err = 1.94e-14`, `order_ratio = 0.2514 <= 0.28`, `dead_bond_amp_ratio = 220.9587 <= exp(5.4)`.
- C++ CSR vs naive `<= 3.44e-15` (`0.0` `1`-vs-`8` chunk diff); compiled C++ `hex6_holonomy_csr` vs Python ref `1.11e-15` (`0.0` chunk diff).
- Paired `DT_PROD (0.025)` vs `DT_FINE (0.0125)`: `Dia111` noisy (`4/4`) `prod_rim_g = 3.07e-6` vs `fine = 2.63e-6` (`F1 = 1.0000`); high-noise 3D (`4/4`) `prod_int_g = 7.51e-4 (max 1.89e-3)` vs `fine = 6.09e-4 (max 6.86e-4)` (`F1 = 1.0000`, `fixed_f1 = 0.968`, `ksig_med = 0.710`).

#### Gate 2 — Zero-Knob Rim-Stabilized Uncloaking & Macro-Scale `4k`/`8k` (`8/8 PASS`, Holm `m = 4`)

| Sealed Arm (`n`) | Reset `K*` F1 (Fixed) | `R-J22` Floor `0.35 K*` F1 | No-Pulse F1 | Reset `rim_g` med (max) | Floor `rim_g` med (max) | Detached: Reset / Floor / NoP | Holm `p` |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`3D 4×` Noisy (`8`)** | **1.0000** (1.0000) | 0.9896 | 0.8669 | `1.40e-6` (`1.54e-6`, `8/8`) | `1.05e-6` (`0.324`) | **`0`** / `2.5` / `170.5` | `1.91e-6`\* |
| **`Dia111` Noisy (`8`)** | **1.0000** (1.0000) | 1.0000 | 0.9979 | `2.19e-6` (`5.64e-6`, `8/8`) | `6.88e-7` (`0.397`) | **`0`** / `0.0` (max `2`) / `0.5` | `1.91e-6`\* |
| **`Dia111` Heavy (`8`)** | **1.0000** (1.0000) | 0.9838 | 0.9343 | `1.48e-6` (`1.69e-6`, `8/8`) | `0.301` (`0.754`) | **`0`** / `4.0` / `19.5` (`3` shd) | `7.81e-3` |
| **`4k` 3D Noisy (`4`)** | **0.9998** (0.9942) | 0.9947 | — | `8.67e-5` (`1.50e-4`, `4/4`) | `0.186` (`0.226`) | **`0`** / `21.5` (`20–34`) / — | `1.91e-6`\* |
| **`8k` 3D Noisy (`3`)** | **1.0000** (0.9953) | — | — | `2.04e-4` (`2.68e-4`, `3/3`) | — | **`0`** / — / — | PASS |
| **Pooled Pairs (`28`)** | **`21W / 0L / 7T`** | — | — | **`31/31` dark rims (`0` shards)** | — | **`0` total vs `165` total** | **`1.91e-6`** |

*\*Pooled 28-pair Gate 2 `reset` vs `R-J22 floor` detachment and F1 sign tests.*

#### Gate 3 — Girth-8 Symplectic Total Short-Cycle Collapse & Quenched High-Noise Survival (`8/8 PASS`, Holm `m = 10`)

| Sealed Arm (`n`) | Girth | Reset F1 (Fixed) | `tri3` / `sq4` / `hex6` AUROC | `polar_D` / `proj_16` / `spec_best` F1 | Crack / Clutter Diagnostic | Holm `p` |
|---|---:|---:|---:|---:|---:|---:|
| **`2 × W(4)` Cracked (`8`)** | **8** | **1.0000** (1.0000) | `0.490` / `0.497` / **`0.495`** | `0.775` / `0.889` / `0.889` | `seam_g = 3.10e-7` (`max 3.49e-7`, `8/8`) | `0.0391` |
| **`2 × W(4)` Intact (`4`)** | 6 | **1.0000** (1.0000) | — | — | `seam_g = 0.945` (`min 0.936`, `4/4`) | PASS |
| **`W(5)` over `𝔽_5` (`8`)** | **8** | **1.0000** (1.0000) | `0.483` / `0.487` / **`0.498`** | `0.980` / `0.989` / `0.989` (`max 0.992`) | `kclut_max = 1.10e-7`, `ksig = 0.944` | `0.0391` |
| **`3D` High-Noise `σ=0.85` (`8`)** | 4 | **`r7: 1.0000`** (`0.9677`) | `sq4 F1 = 0.9905` (`0.987–0.995`) | `0.717` / `0.797` / `0.941` | `r7: ksig = 0.708, int_g = 6.94e-4 (8/8)` vs `r5: ksig = 0.109, fix = 0.605` | `0.0391` |

#### Gate 4 — Dynamic Non-Stationary Crack Tracking (`8/8 PASS`, Holm `m = 6`)

| Sealed Arm (`n`) | Ep1 `G_A` / `G_B` | Ep2 `nopulse` `G_A` (`kA_mean`) / F1 | Ep2 `frozen` `G_B` / F1 | Ep2 `reset (K*)` `G_A` (`kA`) / `G_B` (`kB`) / F1 | Holm `p` |
|---|---:|---:|---:|---:|---:|
| **Dynamic `D=8` (`8`)** | `3.18e-5` / `0.918` | `6.35e-10` (`6.78e-13`) / `0.9767` | `0.918` / `0.9545` | **`0.916` (`0.916`) / `2.28e-5` (`4.48e-8`) / `1.0000`** | `0.0234` |
| **Dynamic `D=16` (`8`)** | `4.37e-7` / `0.943` | `6.51e-11` (`6.78e-13`) / `0.9767` | `0.943` / `0.9545` | **`0.943` (`0.942`) / `2.58e-7` (`4.36e-9`) / `1.0000`** | `0.0234` |
| **Stationary Ctrl (`4`)** | `9.07e-5` / `0.914` | `5.35e-8` (`7.12e-13`) / `1.0000` | `0.914` / `1.0000` | **`7.76e-4` (max `4.74e-3`, `kA = 8.16e-8`) / `0.914` / `1.0000`** | PASS |

---

### 3. Mandatory Honest Reporting Guardrails (Opus 5.6 Certification)

1. **Replay (Protocol Deviation):** No full 88-world replay was completed. An attempted replay reached `45/88` worlds before a server restart interrupted it under shared host load and never reached its comparison step, so it provides no bit-exactness evidence. Seven worlds across Gates 1–4 were independently replayed bit-exactly under `-B`. No `4k`/`8k` world was replayed; those rest on raw-array recomputation. This deviation from `PROTOCOL.md`'s full-replay rule reflects the user's explicit decision to close efficiently.
2. **"Zero-knob" scope:** Covers only the reset amplitude (`K ← K*`); timing, `T1`, `T2`, `η_K`, `η_U`, and `r_eff` are chosen, with `r_eff = 7` selected knowing the high-noise regime.
3. **Crack tracking:** The uniform reset is blind to crack location and edge identity but timed to the known epoch switch; no cold-restart control was run, so no retained-memory advantage over cold restart is claimed. On stationary controls, resetting slightly raises port leakage `ga` (`med 0.00078, max 0.0047`) while direct crack-plane bonds stay dead (`<= 5.3e-7`).
4. **High-noise 3D:** The F1 edge over `sq4` is modest (`0.005–0.013`); fixed-threshold F1 at `r_eff = 7` is `~0.968`; at `r_eff = 5`, crystal bonds evaporate (`0.109 K*`, fixed F1 `0.605`), yet oracle ranking still reaches `>= 0.9957`. Exploratory post-hoc auditor checks gave `hex6 F1 = 0.827–0.862` and `tri3 F1 = 0.638`.
5. **Girth-8:** Lean proves girth `≥ 8`; exact equality `girth == 8` is numerical and applies to cracked `2 × W(4)` and `W(5)` (intact `2 × W(4)` has girth `6`).
6. **Baselines:** Only static, one-pass baselines were tested (no iterative/robust synchronization competitors); on `W(5)`, `proj_16` reaches `0.984–0.993`.
7. **Statistics:** Gate 3 and Gate 4 Holm `p`-values sit at the `n = 8` minimum, confirming consistent direction rather than large effect-size precision; the `reset vs frozen gb` tests confirm Crack B opening against `ep1_gb`.
8. **Large scale:** Evidence covers `4` worlds at `4k` and `3` at `8k` (no floor comparison at `8k`; fixed F1 `0.991–0.997`).
9. **Rare re-bridging tail:** Retain the disclosed `2.5–4%` DEV tail where a single spanning bond locks onto the free relative slab frame and grows to `~1.0 K*` (`0/32` sealed high-noise/dynamic worlds exceeded `0.01`, which does not rule the tail out).
10. **Lean scope:** Theorems formalize idealized equations under stated premises and do not prove finite-size convergence from random starts; zero claims regarding integer factorization complexity, cryptography, or the Riemann Hypothesis.
