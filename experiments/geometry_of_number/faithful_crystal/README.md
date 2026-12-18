# Experiment R-X10 — Faithful Crystals

*Boltzmann Self-Distinguishability, Composite Shadow-Collapse Immunity, Online Immune Cauterization, and Emergent 3D Symmetry on a Living Coupled-Oscillator Gauge Lattice*

## Story Emerging from the Data

In our previous arithmetic experiment, a living lattice of coupled oscillators discovered hidden rules of addition and multiplication without neural networks, training data, or labels — but it suffered from two revealing blind spots. First, its spacing force could not tell the difference between two distinct symbols sitting right on top of one another and two symbols standing cleanly on opposite sides of a sphere. Because of that blind spot, whole groups of symbols occasionally collapsed onto smaller, flattened "shadows" that still fit every visible clue while erasing real distinctions. Second, we had not yet tested whether a settled crystal could heal itself after a violent geometric jolt, whether its adaptive bonds could cauterize once-trusted facts that suddenly turned false, or whether the exact same living physics could discover the symmetries of physical three-dimensional shapes instead of numbers.

So we added a smooth, rotation-invariant self-distinguishability repulsion derived from statistical physics — a force that pushes colliding symbols apart while staying gentle toward genuinely opposite ones — and ran a strict, pre-registered six-gate test across clean composite number systems, lie-corrupted prime fields, online jolts and betrayals, and scrambled three-dimensional symmetries of tetrahedra and cubes.

**The strict pre-registered verdict came back mixed — failing overall because three of the six gates passed cleanly while three fell short of our strictest comparative bars.** Yet the physical story that emerged from the data is remarkably clear and instructive:

- **Shadow collapse vanished completely.** Under the older spacing rule, almost every three-dimensional symmetry world collapsed onto a flat shadow (looking accurate on paper only by breaking microscopic ties between nearly coincident points). Adding the self-distinguishability force drove shadow collapses all the way down to zero across every composite number system and every three-dimensional symmetry world, and eliminated every remaining miss on lie-corrupted prime fields.
- **The living crystal heals from jolts and remembers which facts deserve trust.** When we violently twisted a settled crystal's internal rotation frame, the living gauge snapped cleanly back into functional alignment while a frozen-frame control stayed broken. When previously trustworthy connections were suddenly betrayed mid-flight, the living lattice generally weakened those betrayed bonds and protected its geometry far better than frozen or ungated controls — though one difficult world still retained a misleading bond, showing that recovery is strong on average rather than absolute. In three-dimensional symmetry, scrambling which bonds held which learned strengths at the halfway point caused prediction accuracy to collapse, proving that the specific assignment of trust across individual connections carries real functional memory.
- **Honest limits revealed exactly where adaptive bonds help — and where they pay a price.** On *clean* composite worlds with zero lies, frozen uniform bonds matched living adaptive bonds — confirming that bond plasticity acts as an immune system for noisy or changing worlds rather than a magic boost on clean static ones. On corrupted prime fields, our newly repaired classical alternating solver turned out to be strong enough that the living lattice's clean sweep did not clear our strict multiple-testing bar against it on raw lookup accuracy, even while preserving far cleaner underlying geometry. And on the hardest three-dimensional cube symmetry worlds, three difficult worlds stumbled — some weakening genuine connections too early, another clinging to a false one, and one still climbing at the cutoff — letting a simpler memoryless robust flow beat our raw lookup score slightly while leaving the underlying symmetry relations several times more distorted and keeping far more weight on lies. Finally, on clean composite worlds, our chosen bootstrap test became numerically unstable precisely because almost every successful world converged to the exact same symmetric crystal, causing single non-converged outliers to inflate the uncertainty estimate wildly.

**What this tells us to try next:** Rather than activating aggressive bond pruning from the very first moment — before a complex crystal has finished finding its global shape — the next experiment should test a gentler, self-scheduled living lattice that lets the geometry nucleate first before sharpening its immune threshold, while using a statistical test that stays well-behaved when deterministic crystals converge cleanly.

---

## Technical Details & Receipts

- **Formal evidence tier:** `PROVEN (Lean 4)` — [FaithfulCrystal.lean](../faithful_crystal_proof/FaithfulCrystal.lean) (`33` declarations, `0 sorry`, standard axioms `[propext, Classical.choice, Quot.sound]` only, Foundation pin `9cc45d6908cbe4944e436631ac2f9acaf7e82a65`).
- **Empirical evidence tier:** `PRELIMINARY / EXPLORATORY` — strict registered conjunction verdict: **`FAIL (3/6 gates)`** (Gates 1, 4, and 6 **PASS**; Gates 2, 3, and 5 **FAIL**).
- **Independent audit verdict:** **`VERIFIED WITH CAVEATS`** (`0 P0, 0 P1` defects) — [POST_RUN_REVIEW.md](POST_RUN_REVIEW.md).
- **Pre-run reviews:** [REVIEW.md](REVIEW.md) (Round 1: `0 P0, 4 P1, 4 P2` → all repaired → Round 2: `0 P0, 0 P1, 4 P2`, `READY TO LOCK AND RUN`).
- **Locked protocol & interactive comparison:** [PROTOCOL.md](PROTOCOL.md) · [REPLAY.md](REPLAY.md) · [Interactive Comparison Chart](../../../results/geometry_of_number/faithful_crystal/comparison.html).

### 1. Gate-by-Gate Summary (184 Disjoint Worlds, `PRODUCTION_SEEDS = 300001..300184`)

| Gate | Scope | Verdict | Decisive Outcome |
|---|---|---|---|
| **Gate 1** | Physics, conservation, restoration & refinement | **PASS (12/12)** | `live_min_dF_all = +1.18e-7`, `balance_err = 3.06e-13`, `ortho_err = 1.61e-13`, `det_err = 3.55e-13`, `norm_err = 2.22e-16`, literal restorations & matched fork snapshots `0.0`, `dt=0.04→0.02` refinement `Δacc = 0.0` on both `F_19` and `S_4` (`Δerr <= 1.22e-5`). |
| **Gate 2** | Clean composite rings (`20 Z_15 SO(6) + 20 Z_21 SO(9)`) + `16 F_17` prime control | **FAIL** | All scalar targets passed (`acc = 95.16%`, `0/40` shadows vs `3/40` Nematic; `F_17 SO(9) 98.71% > SO(6) 60.97%`, `p_holm = 8.0e-5`). Failed: (a) **honest clean-world null** vs `frozen_k_infonce` (`95.16%` vs `95.06%`, `2+/2-`, `p_holm = 0.877`), and (b) 4 bootstrap tests (`z15_crt_mod3` `19/20`, `z15_crt_mod5` `19/20`, `z21_crt_mod7` `18/20`, `max_cos_sep` `40/40`) hit studentized denominator collapse (`p_holm = 0.215–0.718`; Wilcoxon `p <= 9.5e-6`, exact bounded-mean diag `p = 0.079–0.447`). |
| **Gate 3** | Corrupted prime fields (`16 F_13 + 16 F_19`, `frac_lie = 0.25`) | **FAIL** | `live_infonce` scored **`100.00%` (`32/32` perfect)**, `g_exact = 100.0%` (`abelian_so2 = 0.0%`), `comm_err = 0.076` (`11.1×` cleaner than `huber_flow` `0.848`, `p_holm = 8.0e-5`), `W_lie/W_true = 0.0104` (`31.5×` lower than Huber `0.329`, `p_holm = 8.0e-5`; `29.7×` lower than Tukey `0.310`, `p_raw = 1.0e-5`). Beat 5/6 classical/ablated controls (`p_holm <= 4.2e-4`), missing **only** repaired `huber_irls_procrustes` on accuracy (`93.31%`, `7+/0-`, `25` ceiling ties, `p_holm = 0.0604`, Wilcoxon `p = 0.0156`, `comm_err = 1.053`). |
| **Gate 4** | Online perturbation & betrayal (`32` clean settled `F_13 + F_19`) | **PASS (8/8)** | Pre-clean: `100.0%`, `comm_err = 5.0e-7`. **Kick (`eps=2.0`):** `live_post_kick` snapped back to **`100.0%`, `comm_err = 1.96e-6`** vs `frozen_r` `79.04%`, `2.17` (`p_holm = 8.0e-5`). **Betrayal (1 clean edge/op, pre-shock `K` min `1.054`, mean `1.104`):** `live_post_shock` `98.20%`, `comm_err = 0.288`, `W_bet/W_true = 0.092` beat `frozen_k` (`86.96%, 1.84`), `ungated_clr` (`90.04%, 1.75`), and `huber` (`comm 0.826, W_bet 0.347`) across all 8 tests (`p_holm <= 0.00526`). *(Exception: `F_13 w0` ended at `43.59%`, `comm 1.96`, one betrayed bond `K = 0.851`; `F_13 w10` also imperfect.)* |
| **Gate 5** | Emergent 3D symmetry (`20 A_4 SO(3) + 20 S_4 SO(6)`, `frac_lie = 0.25`) | **FAIL** | All scalar targets passed (`pooled = 97.15%`, `A_4 = 100.0%`, `S_4 = 94.29%`, **`0/40` shadows**). **Shadow elimination vs `live_nematic`: `0/40 (0.0%)` vs `38/40 (95.0%)`**, exact McNemar `p_holm = 8.73e-11`, `acc +11.1pp` (`p_holm = 0.00567`), `max_cos` improved `40/40` (`p_holm = 1.1e-4`). Beat 6/7 non-Huber rivals on accuracy (`p_holm <= 1.1e-4`) and Huber on lie suppression (`0.0285` vs `0.364`, `40/40`, `p_holm = 1.1e-4`). Failed 2/12 tests due to 3 imperfect `S_4` worlds (`w0, w1, w17`): `tukey_flow_infonce` accuracy (`93.92%`, `10+/3-`, `p_holm = 0.283`) and `huber_flow_infonce` partial `rel_err` (`0.100` vs `0.350`, **`37/40` wins**, `p_holm = 0.0310`, Wilcoxon `p = 3.81e-6`). Secondary: `huber_flow_infonce` reached `99.25%` accuracy (`0/40` shadows) vs `97.15%` (`p = 0.294`). |
| **Gate 6** | Causal bond memory in 3D symmetry (matched step-1250 fork on `20 A_4 + 20 S_4`) | **PASS (3/3)** | `AUC_K = 0.9983`, `W_lie/W_true = 0.0285`. Bit-identical step-1250 snapshot & sorted `K`: `live_fork = 95.89%` and `preserved_k_held = 95.10%` (`rel_err = 0.294`) beat `scrambled_k_held = 57.07%` (`rel_err = 1.083`) across all 3 tests (`34+/0-` acc, `39+/1-` rel_err, all `p_holm = 3.0e-5`). |

### 2. Per-Split Arm Summary Tables (from `run/report.json`)

#### Split A — Clean Composite Rings (`20 Z_15 SO(6) + 20 Z_21 SO(9)`) & Prime Control (`16 F_17`)
| Arm | Pooled Acc | `Z_15` Acc | `Z_21` Acc | Primary Shadows | Mean `max_cos` | `Z_15` (`m3`, `m5`) | `Z_21` (`m3`, `m7`) |
|---|---:|---:|---:|---:|---:|---|---|
| **`live_infonce`** | **95.16%** | 94.17% | 96.15% | **0.0% (0/40)** | **0.474** | `0.386, 0.539` | `0.396, 0.500` |
| `frozen_k_infonce` | 95.06% | 95.17% | 94.96% | 0.0% (0/40) | 0.472 | `0.378, 0.485` | `0.348, 0.490` |
| `live_nematic` (R-X9) | 92.03% | 91.72% | 92.34% | 7.5% (3/40) | 0.596 | `0.275, 0.725` | `0.250, 0.652` |
| `abelian_so2_infonce` | 10.29% | 11.33% | 9.25% | 0.0% (0/40) | 0.994 | `-0.135, -0.247` | `0.015, -0.225` |
| Prime control `F_17` | `SO(9)`: **98.71%** vs `SO(6)`: **60.97%** (`16+/0-`, `p_holm = 8.0e-5`) | — | — | — | — | — | — |

#### Split B1 — Corrupted Prime Fields (`16 F_13 + 16 F_19`, `frac_lie = 0.25`)
| Arm | Pooled Acc | `F_13` Acc | `F_19` Acc | `g_exact` | Mean `comm_err` | `W_lie / W_true` |
|---|---:|---:|---:|---:|---:|---:|
| **`live_infonce`** | **100.00%** | **100.00%** | **100.00%** | **100.0%** | **0.0764** | **0.0104** |
| `huber_flow_infonce` (`m_delta=0.35`) | 98.28% | 98.80% | 97.75% | 96.9% | 0.8479 | 0.3286 |
| `live_nematic` (R-X9) | 97.26% | 100.00% | 94.52% | 96.9% | 0.3587 | 0.0557 |
| `huber_irls_procrustes` (`delta=0.30`) | 93.31% | 95.91% | 90.72% | 90.6% | 1.0534 | 0.3085 |
| `tukey_flow_infonce` (`m_delta=1.60`) | 93.27% | 91.11% | 95.43% | 87.5% | 1.1128 | 0.3098 |
| `ungated_clr_infonce` (`c=0.75`) | 76.12% | 82.61% | 69.63% | 34.4% | 2.0696 | 1.0000 |
| `frozen_k_infonce` | 67.47% | 72.04% | 62.90% | 34.4% | 2.1850 | 1.0000 |
| `tukey_irls_procrustes` (`delta=1.50`) | 58.91% | 64.18% | 53.64% | 31.2% | 2.3597 | 0.4750 |
| `transition_table` | 21.91% | 20.91% | 22.90% | 0.0% | — | — |
| `abelian_so2_infonce` | 12.50% | 15.38% | 9.61% | 0.0% | 1.7866 | 0.8220 |

#### Split C — Emergent 3D Symmetry (`20 A_4 SO(3) + 20 S_4 SO(6)`, `frac_lie = 0.25`)
| Arm | Pooled Acc | `A_4` Acc | `S_4` Acc | Primary Shadows | All-Obs Shadows | Mean `max_cos` | Partial `rel_err` | `W_lie / W_true` | `AUC_W` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `huber_flow_infonce` | 99.25% | 100.00% | 98.49% | 0.0% (0/40) | 0.0% | 0.603 | 0.3497 | 0.3641 | 1.0000 |
| **`live_infonce`** | **97.15%** | **100.00%** | **94.29%** | **0.0% (0/40)** | 0.0% | **0.482** | **0.0995** | **0.0285** | **0.9983** |
| `live_fork` (step-1250 sel) | 95.89% | 100.00% | 91.77% | 0.0% (0/40) | 0.0% | 0.494 | 0.1430 | 0.0352 | 0.9963 |
| `preserved_k_held` | 95.10% | 100.00% | 90.19% | 0.0% (0/40) | 0.0% | 0.584 | 0.2936 | 0.1735 | 0.9943 |
| `tukey_flow_infonce` | 93.92% | 94.44% | 93.40% | 0.0% (0/40) | 0.0% | 0.657 | 0.3849 | 0.3832 | 0.9855 |
| `live_nematic` (R-X9) | 86.04% | 97.43% | 74.65% | **95.0% (38/40)** | 0.0% | 0.979 | 0.0996 | 0.3200 | 0.9234 |
| `huber_irls_procrustes` | 81.70% | 85.90% | 77.50% | **92.5% (37/40)** | 0.0% | 0.967 | 0.2658 | 0.4956 | 0.9628 |
| `ungated_clr_infonce` | 73.47% | 90.62% | 56.32% | 0.0% (0/40) | 0.0% | 0.576 | 0.9679 | 1.0000 | 0.5000 |
| `frozen_k_infonce` | 71.37% | 85.49% | 57.26% | 0.0% (0/40) | 0.0% | 0.715 | 0.8950 | 1.0000 | 0.5000 |
| `tukey_irls_procrustes` | 70.43% | 89.51% | 51.35% | 65.0% (26/40) | 0.0% | 0.966 | 0.5973 | 0.5134 | 0.8588 |
| **`scrambled_k_held`** | **57.07%** | 69.72% | 44.42% | 0.0% (0/40) | 0.0% | 0.735 | **1.0825** | 1.0000 | 0.5170 |
| `transition_table` | 19.95% | 22.29% | 17.60% | — | — | — | — | — | — |
| `abelian_so2_infonce` | 19.92% | 33.47% | 6.38% | 0.0% (0/40) | 0.0% | 0.968 | 1.3512 | 0.6568 | 0.8705 |

### 3. Mandatory Scientific Caveats & Methodological Boundaries (per Independent Audit)

1. **Strict registered failure preserved:** Overall registered verdict is **`FAIL (3/6 gates)`**; no post-hoc alteration of thresholds, estimands, bootstrap handling, or Holm families was performed.
2. **Formal vs. empirical boundary:** `FaithfulCrystal.lean` (`PROVEN (Lean 4)`) verifies only the stated continuous-time and algebraic premises; finite-step RK2/Cayley integration, convergence, predictive accuracy, robustness, and causal conclusions remain strictly empirical (`PRELIMINARY / EXPLORATORY`).
3. **Conditional shadow-theorem scope:** `infonce_total_crystal_beats_shadow` proves an inequality on the **InfoNCE penalty alone** under uniform exact-collision clusters ($m \ge 2$) versus $c_{\max}$-separated configurations; total-capital dominance and avoidance of isolated collisions remain empirical hypotheses.
4. **Lean-to-Python mapping:** Python specializes $\gamma_{2,\mathrm{Lean}} = \gamma_{2,\mathrm{Python}}/N$, integrates maintenance from $0$ rather than Foundation's base $1$ (an additive per-edge constant preserving all derivatives and within-world restart rankings), imposes `k_floor = 1e-9`, and integrates discretely via RK2 + Cayley.
5. **Shadow proxy definitions:** Primary `is_shadow` requires `max_offdiag_cos > 0.90` AND post-hoc `true_obs_align > 0.98`; badly fitting collapsed arms (like `abelian_so2`, `max_cos = 0.968–0.994`) escape this binary flag, and all-observation `is_shadow_all_obs` detects `0/40` on corrupted Split C because rejected lies depress `obs_align`. On `A_4`, `344/560` Nematic held/composition queries had top-two score margins `< 1e-8` (`85 < 1e-12`) versus minimum `live_infonce` margin `> 0.499`.
6. **Approximate statistical inference:** The stratified studentized bootstrap is asymptotically pivotal, not finite-sample exact, and suffered severe denominator collapse on Gate 2's super-converged distributions (`19/20` near-identical crystals + 1 outlier → `boot_se ~ 1e-14`, CIs down to `-3.5e11`). Companion exact bounded-mean (`p_exact_mean_diag`) and Wilcoxon diagnostics are secondary; exact McNemar assumes discordant-pair sign symmetry; Holm correction applies within each gate.
7. **Composition constituent overlap & genuine extrapolation:** Across reported splits, `3,878 / 5,472` (`70.87%`) composition queries had both constituent single-step transitions individually observed (post-betrayal overlap becomes `249/416` on `F_13` and `375/608` on `F_19`). On the exploratory unseen-constituent subset (at least one constituent transition missing), `live_infonce` answered `351/375` (`93.6%`) clean composite, `298/298` (`100.0%`) corrupted prime, and `478/504` (`94.8%`) 3D symmetry composition queries correctly.
8. **Corruption denominator:** `frac_lie = 0.25` specifies planted lies relative to `n_true` with integer rounding (`F_13`: 3/14 = 21.4%; `F_19`: 4/20 = 20.0%; `A_4`: 2/12 = 16.7%; `S_4`: 5/24 = 20.8%).
9. **Comparator qualifications:** On unit-sphere chordal residuals $r \in [0, 2]$, Huber weights have a structural floor $\delta/2$; redescending Tukey comparisons are reported alongside Huber in Gates 3 and 5, and IRLS Procrustes differs from continuous flows in regularizers, initialization streams, and solver mechanics.
10. **Dimensional & group-presentation limits:** `abelian_so2_infonce` changes both commutativity and dimension ($D = 2$); $S_4$ runs in $SO(6)$ and `rel_err` measures three necessary power relations (partial relation fidelity, not a full $S_4$ presentation or physical 3D coordinates).
11. **Imperfect perturbation recovery:** Curvature-kick recovery is functional/gauge-equivalent (mean matrix displacement `0.55–0.63` from pre-kick entries), and frozen-$R$ cannot repair a matrix-only kick by construction; betrayal recovery averaged `98.20%` with all `64/64` betrayed bonds showing immediate negative drift and ending weaker, yet `F_13 w0` ended at `43.59%` (`comm_err = 1.96`, one betrayed bond rebounding to `K = 0.851`) and `F_13 w10` was also imperfect.
12. **Causal bond-memory boundaries:** Gate 6 proves edge-specific bond assignment carries functional information relative to distribution-matched scrambling; `restored_k` is a zero-evolution reversal-and-restore integrity check (not recovery after sustained scrambled dynamics); `live_fork` selects restarts at step 1250 and differed from final-selected `live_infonce` in `10/40` worlds.
13. **Three imperfect `S_4` worlds (`w0, w1, w17`) remain a hypothesis:** Trajectory inspection showed genuine-bond suppression (`K_min = 0.010, 0.030`) in `w1`/`w17`, misleading false-bond retention (`K_max = 0.906`) in `w0`, and ongoing improvement in `w17` (terminal slope `0.0251`) — motivating a future soft-start/annealed living-CLR intervention rather than claiming early pruning caused every miss.
14. **Generalization boundary:** All results concern finite synthetic structures (`N <= 24`, fixed generator families, 2,500-step horizons, 5-restart selections) and do not establish universal arithmetic discovery, general group recovery, or general intelligence.

### 4. Custody Receipts

- **Pre-run source lock (`PIN`):** `c1c547582d22460c8b12f78e5b4a5ba91b50b27f`
- **Pre-run bundle SHA-256 (13 files):** `9fd8084665235ab17868fb689f6bb74f2e9c7078a4adba7acfcaa98fa1f7e8e4`
- **Immutable raw archive commit:** `eb320615f008ec1f937cbccc4a47db33b2513793` (`102` `.npz` + `4` `.json` + `receipts.sha256`, 3.0 MB)
- **Raw manifest `receipts.sha256` SHA-256:** `35989c46e6d200e696e3f9f0341be3802ccc29261429e85e036e225221824201`
- **Archived `report.json` SHA-256:** `2cc13bd2283484998de6c2f81c1c3f24d36deb8e2abbc81e881c797197d8b43d`
- **Foundation pin:** `9cc45d6908cbe4944e436631ac2f9acaf7e82a65` · **Lean source SHA-256:** `24c60a078af967e20ff511dcf3daddd7fa2a22730b89ca684cbc41b1c88d1c60`
- **Runtime:** `2755.43 s`, `peak_rss_native = 194,871,296` bytes (`Python 3.11.7`, `NumPy 2.4.6`, `SciPy 1.17.1`, `darwin/arm64`).
