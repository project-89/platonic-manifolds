# Experiment R-X14: The Universal Composite-Ladder Collapse-Phase Diagram & Tail-Powered Closure

> **Epistemic Summary:** **`PROVEN (Lean 4)`** (21 declarations, `0 sorry`, standard axioms only, under stated conditional premises) + **`MEASURED (Audited)`** (`193` strictly disjoint production worlds, `90/93` checks `PASS`, **`3/5` strict gates `PASS`**, **`overall_pass = false`** — honest mixed outcome, full `-B -O` deterministic replay `PASS`, independent cold audit **`VERIFIED — READY TO PUBLISH`**). Exploratory root-cause replay of the hardest composite ring's misses is explicitly tagged **`PRELIMINARY / EXPLORATORY`**.

---

## Story Emerging from the Data

### 1. What hypothesis were we testing?

In our previous experiment, one simple, constant outward push — scaled automatically to how many connections meet at each number — completely stopped smaller modular clocks from collapsing into misleading shadow copies, without needing temporary schedules or manual overrides. That left three sharper questions open. First, if we climb a four-step ladder of larger composite number systems, does that same simple balance keep every world cleanly separated while recovering its full arithmetic, even as a fixed flat push breaks down harder and harder? Second, if we sweep the outward push smoothly from weak to strong, do we see a real transition from widespread collapse to clean separation? Third, if we scale up our fresh tests on both the dense remainder clock and the two-scale world that links a continuous number line to a finite remainder clock through shared living bonds, does the equilibrium law close the two unresolved narrow margins from before and confirm that sharing bonds genuinely rescues the continuous line from planted lies?

### 2. Did it pass, fail, or come back mixed?

It came back **honestly mixed**: the strict all-or-nothing benchmark **failed overall**, passing three of the five strict gates while missing two checks on the hardest composite ring and one strict directional cutoff on the repulsion sweep. Every physical conservation law passed, both large-batch closure gates passed cleanly, and every single comparative test against ablated and fixed-floor baselines passed across all five gates. Yet the hardest composite ring stumbled on unseen combined multiplications even though it never collapsed, and pushing repulsion well past our working setting sharpened separation on average without clearing the strictest per-world consistency bar.

### 3. Mechanically, why did it behave that way?

Three clear physical lessons emerged from the trajectories:

- **The separation law held up across the entire ladder, even across a dimension drop.** Under our working equilibrium push, not a single world collapsed across the entire study. Under the old flat push, by contrast, collapses climbed steadily along the exact difficulty order predicted by our formal geometry — even at the top rung, where the larger composite ring actually lived in fewer geometric dimensions than the rung directly below it. What drove collapse vulnerability was the intrinsic crowding of the number system's geometric symmetry, not raw dimension count alone.
- **Sharing living bonds across scales really rescues the continuous line.** In the large-batch coupled test, the equilibrium rule closed the previous finite-clock collapse gap and proved that coupling the continuous number line to the finite clock through shared living bonds dramatically rescues the continuous side from planted lies, cutting surviving lie bonds by hundreds of times compared with keeping the two worlds separate. That benefit came with honest small tradeoffs: the coupled continuous side trailed the earlier annealed variant slightly, and the finite side was a hair below the decoupled finite control.
- **Keeping points apart and protecting slow arithmetic rules are two separate physical jobs.** The biggest surprise came from replaying the handful of worlds that caused the hardest composite ring to miss its unseen-composition target. Every single one of those worlds kept all seventy numbers cleanly separated, mastered all three stepping rules, and mastered the fast, short-cycle multiplier perfectly. The failure happened almost entirely on one slower, long-cycle multiplier. Because the living bond rule judges connections solely by how well they currently align — never by hidden truth labels — the slow multiplier's early low agreement looked indistinguishable from planted lies. The living lattice pruned away most of its genuine bonds before the rotation ever finished locking in, while the rest of the crystal grew so coherent that the global lie-versus-truth summary looked completely healthy. (One additional world showed a different subtlety: a near-miss parity swap that stayed just under the collapse threshold.)
- **The repulsion sweep revealed a real transition band with diminishing returns.** Weak outward pushes triggered widespread shadow collapses on both tested composite rings, then collapse plunged smoothly toward zero across the transition band, with the harder ring requiring a stronger push to settle. Pushing strength still higher tightened average separation further without changing held-out accuracy at all, while a few individual worlds already landed slightly tighter at moderate strength — leaving the strictest per-world sign cutoff narrowly missed.

### 4. What does this tell us to try next?

This experiment separates two challenges that were previously tangled together: **preventing geometric shadow collapse** (which the degree-scaled equilibrium push now handles reliably across all tested moduli) and **preventing fast short-orbit rules from starving slower long-orbit rules during early living adaptation**. The clear next experiment (`R-X15`) should test an operator-balanced living bond law or a gentle warm positive mobility ramp so slow multi-orbit rules can align before bond pruning takes hold — while keeping the deeper wave-operator and prime-counting frontier strictly deferred.

---

## Technical Details & Receipts

### 1. Verdict & Audit Summary (`MEASURED (Audited)`)

**Strict Pre-Registered Outcome:** **`overall_pass = false`** (`90 / 93` checks `PASS`, **`3 / 5` strict gates `PASS`**).

| Gate | Description | Worlds (`n`) | Checks Passed | Strict Verdict |
|---|---|---:|---:|---|
| **Gate 1** | Physical invariants, autonomous compact zero-work ascent, Adelic factor-of-2 shared-bond first law, bit-exact NPZ restore, RK2 refinement | `9` (`3 × 3`) | `26 / 26` | **PASS** |
| **Gate 2** | Tail-powered fresh high-degree $\mathbb{Z}_{30}$ (`SO(8)`, closes R-X13 Gate 3 tail contrast) | `48` | `9 / 9` | **PASS** |
| **Gate 3** | 4-modulus squarefree composite ladder ($\mathbb{Z}_{30}, \mathbb{Z}_{42}, \mathbb{Z}_{66}, \mathbb{Z}_{70}$ across `SO(8), SO(10), SO(14), SO(12)`) | `64` (`16 × 4`) | `27 / 29` | **FAIL** |
| **Gate 4** | Empirical $\alpha$-repulsion phase sweep ($\alpha \in \{0.03, 0.08, 0.15, 0.25, 0.45\}$ on $\mathbb{Z}_{42}$ & $\mathbb{Z}_{70}$) | `24` (`12 × 2`) | `14 / 15` | **FAIL** |
| **Gate 5** | Tail-powered coupled Adelic $\mathrm{Aff}^+(\mathbb{R}) \times SO(8)$ closure & confirmatory cross-place rescue (closes R-X13 Gate 6) | `48` | `14 / 14` | **PASS** |
| **Overall** | **Conjunction of all 5 pre-registered gates (`PRODUCTION_SEEDS = 700001..700193`)** | **`193`** | **`90 / 93`** | **FAIL (`3/5`)** |

- **Operational collapse tally at unchanged working point $\alpha = 0.25$ across Gates 2–5:** **`0 / 184`** (`0.0%`, counting Gate 4 $\alpha = 0.25$ once per world; largest observed `max_cos = 0.917157 < 0.95`).
- **Pre-Run Review (`REVIEW.md`):** 2-round bounded cold adversarial review (`codex / gpt-6.3-astra xhigh`) — **`APPROVED TO LOCK`** (`0 P0 · 0 P1 · 2 non-blocking P2 notes`).
- **Post-Run Independent Audit (`POST_RUN_REVIEW.md`):** Cold read-only audit (`codex / gpt-6.3-astra xhigh`) — **`VERIFIED — READY TO PUBLISH`** (`0` blocking scientific, statistical, provenance, or reproducibility defects; `10`-world `-B -O` independent spot-check replay `0` max abs diff across `286` JSON fields and all `61,478` bytes of `raw_arrays.npz`; full byte-for-byte statistical recomputation across all `93/93` decisions, `44/44` CIs, `163/163` summary fields, `6,620/6,620` finite JSON scalars, and `7,012/7,012` finite NPZ elements).
- **Full `-B -O` Deterministic Replay:** `REPLAY PASS (100% BIT-EXACT across all artifacts) in 1513.9s` across all `193` production worlds (`1670.1s` initial production run) and all `6` deterministic archived files.

---

### 2. Formal Lean 4 Proof Packet (`PROVEN (Lean 4)`)

- **File:** [`../prime_ladder_phase_proof/PrimeLadderPhase.lean`](../prime_ladder_phase_proof/PrimeLadderPhase.lean) (`SHA-256: b6bbc693205fbabc81ec8d43c431b42d7476bea7c68a1348031a2b606c559d3e`)
- **Checker & Receipt:** [`../prime_ladder_phase_proof/check.py`](../prime_ladder_phase_proof/check.py) · [`../prime_ladder_phase_proof/receipt.json`](../prime_ladder_phase_proof/receipt.json) (`e99f57b3b73efce9a4a14c99c36cace78e7a748198dd6b42614db46211e42502`)
- **Verification:** **`21` declarations (`11` theorems + `10` supporting lemmas), `0 sorry`, standard axioms `[propext, Classical.choice, Quot.sound]` only**, verified under both `python3 -B` and `python3 -B -O` against pinned Foundation commit `18f6765b378fb3f6eda61cf53f9e10a4984bac7b` (`Lean v4.31.0-rc1`, Mathlib `d568c8c09630de097a046763c17b9ea99f95f950`).
- **Independently verified conditional coefficients** (`r = 5`, `K*(5) = 1.4742699694568586`, maintenance offset `0.8325353744254747`, `β = 12`):

| Modulus `N` | Prime Factors | Constructive Sphere / Ambient | Direct-Sum Minimax `c*(N)` | `β_min(N)` | Limiting Sufficient `α_crit(N)` (`β = 12`) |
|---|---|---|---:|---:|---:|
| `30` | `2 · 3 · 5` | `S^7` / `SO(8)` | `29/59 ≈ 0.491525` | `6.622348` | `0.378369` |
| `42` | `2 · 3 · 7` | `S^9` / `SO(10)` | `43/85 ≈ 0.505882` | `7.515563` | `0.407033` |
| `66` | `2 · 3 · 11` | `S^13` / `SO(14)` | `71/137 ≈ 0.518248` | `8.665016` | `0.471533` |
| `70` | `2 · 5 · 7` | `S^11` / `SO(12)` | `81/151 ≈ 0.536424` | `9.133573` | `0.525074` |
| `210` | `2 · 3 · 5 · 7` | `S^13` / `SO(14)` | `0.645868` | `15.085734` | Outside `β = 12` horizon |

---

### 3. Gate-by-Gate Audited Measurements (`MEASURED (Audited)`)

#### Gate 1 — Physical Invariants & First Laws (`26/26 PASS`, `n = 9`)

| Family | External Work | `min ΔF` | `max` Balance Error | `max` RK2 Refinement Ratio | `min` Prediction Agreement | NPZ Restore Error |
|---|---:|---:|---:|---:|---:|---:|
| `Z_70` (`SO(12)`) | `0.0` | `+1.400e-3` | `1.951e-3` | `0.2932` | `1.0000` | `0.0` |
| `Z_66` (`SO(14)`) | `0.0` | `+7.616e-4` | `2.041e-3` | `0.2682` | `0.9714` | `0.0` |
| Coupled Adelic (post-cooling) | Cooling work only (`max|λ| = 1.545`) | `+1.652e-4` | `2.004e-4` | `0.2594` | `1.0000` | `0.0` |

#### Gate 2 — Fresh Tail-Powered High-Degree $\mathbb{Z}_{30}$ (`9/9 PASS`, `n = 48`)

- **Live Equilibrium (`α = 0.25`):** `98.33%` held-out accuracy, `97.57%` unseen `*17` composition, `0.9903` held cosine, `max_cos = 0.5421`, `W_r = 0.0134`, **`0/48` (`0.0%`) collapses** vs **`19/48` (`39.6%`)** for Fixed Floor (`γ_d = 0.50`, `76.50%` held).
- **Confirmatory Holm-4 Contrasts (`4/4 PASS`):**
  - Held vs Fixed Floor (`γ_d = 0.50`): **`+21.83 pp`** (`95% CI [+13.50, +30.50] pp`, `19W/0L/29T`, `p_holm = 1.91e-6`).
  - `max_cos` reduction vs Fixed Floor: **`0.1731`** (`95% CI [0.1111, 0.2403]`, `41W/7L`, `p_holm = 6.24e-7`).
  - Held cosine vs Frozen-$K$: **`+0.0912`** (`0.9903 vs 0.8991`, `95% CI [0.0776, 0.1049]`, `46W/2L`, `p_holm = 1.25e-11`).
  - Held vs Abelian `SO(2)`: **`+31.83 pp`** (`98.33% vs 66.50%`, `95% CI [+29.50, +33.92] pp`, `47W/0L/1T`, `p_holm = 2.84e-14`).
- **Exploratory Collapse McNemar:** `19W/0L/29T`, one-sided `p = 1.907e-6`.

#### Gate 3 — 4-Modulus Squarefree Composite Ladder (`27/29 FAIL`, `n = 64 = 16 × 4`)

| Modulus | Ambient | `c*(N)` | Live Col | Fixed Col | Live Held | Live Comp | Live Held Cos | Live `max_cos` | `W_r` | Fixed Held |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `Z_30` (`2·3·5`) | `SO(8)` | `0.4915` | **`0/16`** | `7/16` (`43.8%`) | `98.75%` | `97.08%` | `0.9949` | `0.5335` | `0.0145` | `74.25%` |
| `Z_42` (`2·3·7`) | `SO(10)` | `0.5059` | **`0/16`** | `12/16` (`75.0%`) | `98.54%` | `95.24%` | `0.9888` | `0.5459` | `0.0111` | `47.29%` |
| `Z_66` (`2·3·11`) | `SO(14)` | `0.5182` | **`0/16`** | `13/16` (`81.2%`) | `95.71%` | `94.32%` | `0.9876` | `0.5736` | `0.0106` | `36.07%` |
| `Z_70` (`2·5·7`) | `SO(12)` | `0.5364` | **`0/16`** | `14/16` (`87.5%`) | `94.82%` | **`82.86%` (`FAIL < 90%`)** | **`0.9490` (`FAIL < 0.96`)** | `0.5110` | `0.0060` | `31.07%` |

- **Confirmatory Holm-12 Contrasts (`12/12 PASS`):** Pooled held vs Fixed **`+49.79 pp`** (`p_holm = 1.28e-13`), pooled collapse reduction **`-71.88 pp`** (`0/64 vs 46/64`, `p_holm = 1.28e-13`), pooled `max_cos` reduction **`0.3438`** (`p_holm = 1.13e-15`), pooled held cos vs Frozen-$K$ **`+0.0702`** (`p_holm = 2.58e-13`), pooled held vs Abelian **`+36.23 pp`** (`p_holm = 6.51e-19`), pooled held vs Nematic **`+93.92 pp`** (`p_holm = 6.51e-19`), plus individual held & `max_cos` wins on `Z_42` (`+51.25 pp`, `p_holm = 2.44e-4`), `Z_66` (`+59.64 pp`, `p_holm = 2.44e-4`), and `Z_70` (`+63.75 pp`, `p_holm = 1.83e-4`).
- **Two Missed Threshold Checks:** `z70_comp_ge_0.90` (`0.828571` vs `>= 0.90`, shortfall `0.071429`) and `z70_held_cos_ge_0.96` (`0.948964` vs `>= 0.96`, shortfall `0.011036`).

#### Exploratory Root-Cause Diagnosis of the `Z_70` Misses (`PRELIMINARY / EXPLORATORY`)

Independent post-run replay of all `5` imperfect `Z_70` worlds (`×3(×11(x)) = ×33(x) mod 70`) matched archived live metrics bit-for-bit:

| Seed | `×3` Acc | `×11` Acc | Comp Acc | `max_cos` | `W_r` | Genuine `×3` Bonds `< 0.1` | Failure Mode |
|---:|---:|---:|---:|---:|---:|---:|---|
| `700109` | `34/70` | `70/70` | `34/70` | `0.4168` | `0.00183` | `33/63` | Selective `×3` CLR pruning |
| `700110` | `12/70` | `70/70` | `12/70` | `0.5387` | `0.00982` | `45/63` | Selective `×3` CLR pruning |
| `700117` | `32/70` | `70/70` | `33/70` | `0.4064` | `0.00280` | `33/63` | Selective `×3` CLR pruning |
| `700119` | `32/70` | `70/70` | `32/70` | `0.4117` | `0.00241` | `25/63` | Selective `×3` CLR pruning |
| `700112` | `70/70` | `56/70` | `47/70` | `0.8969` | `0.01595` | `0/63` | `Z_2` parity-shift ambiguity (`+35 mod 70`) |

- All three translation rules (`+1, +2, +3`) reached `70/70` on all `5` worlds. The `4` `×3`-pruned worlds accounted for **`169/192` (`88.0%`)** of all `Z_70` composition errors and **`95.2%`** of the held-cosine deficit.
- **Checkpoint Time Course (Seed `700110`, terminal `×3` mean alignment `0.2142` vs `×11` `0.9985`, median genuine `×3` bond `0.00521`):**

| Step | Mean Genuine `×3` Bond | Mean Genuine `×11` Bond | Mean Planted Lie Bond | Free Capital `F` |
|---:|---:|---:|---:|---:|
| `0` | `0.8000` | `0.8000` | `0.8000` | `-452.824` |
| `400` | `0.5825` | `0.6178` | `0.4966` | `-198.734` |
| `1,600` | `0.2635` | `0.6943` | `0.0879` | `-157.616` |
| `3,200` | `0.1423` | `1.0683` | `0.0104` | `-142.578` |

Because Foundation CLR responds strictly to local alignment without access to ground-truth edge labels, fast short-orbit operations (`+1,+2,+3`, order-3 `×11`) aligned and raised total capital while slow order-12 `×3` bonds decayed alongside planted lies — masked in the global `W_r` ratio by strong surviving bonds on the other four operations. Establishing causal remedy requires a fresh pre-registered intervention (`R-X15`).

#### Gate 4 — Empirical $\alpha$-Phase Sweep (`14/15 FAIL`, `n = 24 = 12 × 2`)

| `α` | `Z_42` Col | `Z_42` Held | `Z_42` `max_cos` | `Z_42` `W_r` | `Z_70` Col | `Z_70` Held | `Z_70` `max_cos` | `Z_70` `W_r` |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `0.03` | `8/12` (`66.7%`) | `50.28%` | `0.9195` | `0.1187` | `9/12` (`75.0%`) | `38.81%` | `0.9041` | `0.1008` |
| `0.08` | `1/12` (`8.3%`) | `98.33%` | `0.6106` | `0.0273` | `2/12` (`16.7%`) | `91.67%` | `0.6425` | `0.0191` |
| `0.15` | `0/12` (`0.0%`) | `100.00%` | `0.5189` | `0.0092` | `1/12` (`8.3%`) | `97.14%` | `0.5782` | `0.0083` |
| `0.25` | `0/12` (`0.0%`) | `99.17%` | `0.5104` | `0.0080` | `0/12` (`0.0%`) | `98.33%` | `0.5351` | `0.0064` |
| `0.45` | `0/12` (`0.0%`) | `99.17%` | `0.5021` | `0.0075` | `0/12` (`0.0%`) | `98.33%` | `0.4936` | `0.0048` |

- **Passed `14/15` checks** (`8/8` absolute thresholds + `6/7` Holm contrasts: held `0.25/0.45 vs 0.03` `+54.21 pp` `p_holm = 3.81e-5`, collapse `0.25 vs 0.03` `-70.83 pp` `p_holm = 3.81e-5`, `max_cos` `0.25/0.45 vs 0.03` `0.389/0.414` `p_holm = 4.17e-7`, `W_r` `0.45 vs 0.08` `0.0171` `p_holm = 3.81e-5`).
- **Single Missed Check (`pool_a45_mcos_vs_a08`):** Beat mean margin (`0.128728 >= 0.06`) and lower bootstrap CI (`0.070739 > 0`, CI `[0.0707, 0.1937]`), with `19W / 5L / 0T` (reversals on seeds `700123, 700124, 700126, 700135, 700136`), yielding exact sign `p_sign = p_holm = 0.003305 >= 0.001` (`FAIL`; auxiliary Wilcoxon `p = 6.35e-5` does not replace the primary sign test). Exploratory pooled held difference between `α = 0.45` and `α = 0.25` is exactly `0.00 pp`.

#### Gate 5 — Tail-Powered Coupled Adelic Closure & Cross-Place Rescue (`14/14 PASS`, `n = 48`)

- **Live Coupled Adelic (`α = 0.25`):** Archimedean held `94.73%`, order `98.58%`, `λ`-err `0.1053`, finite held **`98.75%`**, finite held cos `0.9909`, `max_cos = 0.5158`, **`0/48` (`0.0%`) collapses**, shared lie/true ratio **`W_sh = 0.000131`** (`380×` lower than decoupled `0.0498`, `47W/1L`, exploratory `p = 1.74e-13`), `adelic_log_ratio_err = 0.2021` (`286/288` valid observations).
- **Confirmatory Holm-6 Contrasts (`6/6 PASS`):**
  - Finite held vs R-X12 Annealing: **`+12.60 pp`** (`98.75% vs 86.15%`, `10W/1L/37T`, `CI [+5.31, +21.15] pp`, `p_holm = 0.00586`) — closes R-X13 Gate 6.
  - Finite collapse reduction vs R-X12: **`-20.83 pp`** (`0/48 vs 10/48`, `CI [+10.42, +33.33] pp`, `p_holm = 0.00195`).
  - Finite `max_cos` reduction vs R-X12: **`0.1042`** (`0.5158 vs 0.6200`, `43W/5L`, `CI [0.0481, 0.1640]`, `p_holm = 2.74e-8`).
  - **Confirmatory Cross-Place Rescue (Arch held vs Decoupled Places):** **`+9.93 pp`** (`94.73% vs 84.80%`, `22W/1L/25T`, `CI [+6.25, +13.85] pp`, `p_holm = 8.58e-6`).
  - Arch held vs Frozen-$K$: **`+51.47 pp`** (`94.73% vs 43.26%`, `p_holm = 1.71e-12`); Finite cos vs Frozen-$K$: **`+0.1159`** (`0.9909 vs 0.8750`, `p_holm = 1.04e-12`).
- **Honest Exploratory Tradeoffs:** Live Arch held vs R-X12 Annealing was **`-2.57 pp`** (`94.73% vs 97.30%`, `4W/8L/36T`), and Live Fin held vs Decoupled was **`-0.21 pp`** (`98.75% vs 98.96%`).

---

### 4. Mandatory Scope & Publication Guardrails

1. **Overall strict failure:** `overall_pass = false` (`90/93` checks, `3/5` strict gates; Gate 3 `27/29` FAIL, Gate 4 `14/15` FAIL) is preserved verbatim.
2. **Separation and arithmetic recovery are distinct capabilities:** `Z_70` provides a direct empirical counterexample to treating `0/16` collapse separation as sufficient for full composition recovery; the selective `×3` pruning mechanism is strictly **`PRELIMINARY / EXPLORATORY`**.
3. **Finite empirical coverage:** Observing `0/184` collapses (`max_cos <= 0.917157`) at `α = 0.25` does not establish zero population collapse risk or universal dynamical immunity.
4. **Control scope:** The registered fixed floor (`γ_d = 0.50`) compares against scaled operating values `≈ 3.83–4.15`; this confirms superiority against the registered baseline without isolating degree scaling from increased repulsion magnitude alone.
5. **Empirical transition region:** Gate 4 maps an empirical suppression transition region rather than proving a sharp critical point, universal phase boundary, or general superiority of `α = 0.45` over `α = 0.25` (exploratory pooled held difference `0.00 pp`).
6. **Adelic tradeoffs & open-system cooling:** Preserve both exploratory tradeoffs (`Arch vs R-X12 = -2.57 pp`, `Fin vs Decoupled = -0.21 pp`) and note that Archimedean cooling performs external work before post-cooling autonomous ascent.
7. **Exact Lean conditional boundary:** `PrimeLadderPhase.lean` proves conditional global dominance over aligned ideal witnesses with resting/starved bonds, bounded overlap, favorable bulk penalties, and **at least `m` coincident sites at every shadow site** — it does not prove dynamical convergence or single-pair collision exclusion. The minimax bound is scoped to the squarefree direct-sum character family, and `d = ∑(p_j - 1)` is a constructive upper bound on spherical realization dimension.
8. **Conservative numerical boundary:** For `Z_42` at `α = 0.45`, the conservative strict upper bound is `0 < ε < 0.01729175` (not rounded upward to `0.017292`); for `Z_70`, both `α = 0.25` and `0.45` remain below the limiting sufficient coefficient `0.525074`.
9. **Number-theoretic non-claims:** Zero claim toward the Prime Number Theorem, Riemann Hypothesis, nontrivial zeta zeros, or a global adelic product formula; Gap 4 (`R-G6`) remains strictly deferred.

---

### 5. Custody, Commits & SHA-256 Receipts

- **Branch:** `research/faithful-gauge-coherence-capital` (`main` untouched).
- **Execution `PIN`:** `6e8b603c4daec691d019df6843f7fb59dae548af` (`pre_run_bundle_sha256 = b3a5957fd85b43f533861ecfcd14fbc78ba8489248b6753aff8214dc30731497`, `12` bundle files).
- **Immutable `ARCHIVE`:** `02aaab967e7301b031a79292f665026c76f5e0a0` (`ARCHIVE^ == PIN`, exact 7 archived files added, `0` workstation path leaks, `0` blobs `> 10 MiB`).
- **Pinned Foundation Commit:** `18f6765b378fb3f6eda61cf53f9e10a4984bac7b` (`Lean v4.31.0-rc1`, Mathlib `d568c8c09630de097a046763c17b9ea99f95f950`).
- **Interactive Visualization:** [`../../../results/geometry_of_number/prime_ladder_phase/comparison.html`](../../../results/geometry_of_number/prime_ladder_phase/comparison.html)
- **Protocol, Replay & Audits:** [`PROTOCOL.md`](PROTOCOL.md) · [`REPLAY.md`](REPLAY.md) · [`REVIEW.md`](REVIEW.md) · [`POST_RUN_REVIEW.md`](POST_RUN_REVIEW.md)

| Artifact | Verified SHA-256 |
|---|---|
| `results/geometry_of_number/prime_ladder_phase/raw_results.json` | `ce565f7a6e0a7ac951cf43427530804b956901c36f1a52506929ba0cb295d660` |
| `results/geometry_of_number/prime_ladder_phase/verdict.json` | `0edde068cccb4de5a36a162e76e6c786f201a7b66aba19b7b9d16e198558fb6e` |
| `results/geometry_of_number/prime_ladder_phase/summary.json` | `30065ed0d105c0eacb66a0e8280eb606629f63f1a345a0138816d9b75daf16fb` |
| `results/geometry_of_number/prime_ladder_phase/raw_arrays.npz` | `d3f00432a6787164726c81f524185a219dcf690607da1d2ce0c75cfed1722c6f` |
| `results/geometry_of_number/prime_ladder_phase/manifest.json` | `2ae8b16e95065f596d8ca8119d28f78181b90cae622f4d8cbcc13b7e4ee42076` |
| `results/geometry_of_number/prime_ladder_phase/receipts.sha256` | `85d04b6eb8054e26f1a5667c5985e1cadfbd04587f7470e809ee8f3c28ce24cb` |
| `results/geometry_of_number/prime_ladder_phase/runtime_telemetry.json` | `7de8d9f08fec0b2e577dcc06cb13e09a39a22db9a440f6d510706548fb1febc0` |
| `experiments/geometry_of_number/prime_ladder_phase_proof/PrimeLadderPhase.lean` | `b6bbc693205fbabc81ec8d43c431b42d7476bea7c68a1348031a2b606c559d3e` |
| `experiments/geometry_of_number/prime_ladder_phase_proof/receipt.json` | `e99f57b3b73efce9a4a14c99c36cace78e7a748198dd6b42614db46211e42502` |
