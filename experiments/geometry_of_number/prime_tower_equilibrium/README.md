# Experiment R-X13: The Degree-Scaled Autonomous Equilibrium Law & Universal Multi-Prime Crystal Closure

## Story Emerging from the Data

### What we were testing
In our previous experiment, a living oscillator lattice could already discover an open number line, grow new dimensions when a new prime factor arrived, and store memory inside its connection weights. One stubborn failure remained: when we placed a richly connected multi-prime clock on a curved sphere, temporary extra push-apart force cooled back down to a fixed shallow floor, and distinct numbers collapsed back on top of one another into smaller shadow copies.

We asked a simple geometric question: **if the outward push-apart force scales automatically with how many connections meet at each number—matching the resting pull of the lattice's own living connections—does one constant, self-running rule eliminate collapse everywhere without any cooling schedule or per-task tuning?** We tested that single rule on the original three-prime clock, on denser five-operation clocks, on a brand-new composite system introducing the prime factor seven in ten dimensions, on online growth from six to thirty states, on an open number line with a quarter added lies, and on a coupled system joining the open line and compact clock across shared connections.

### What happened (honest mixed verdict)
The overall strict six-gate conjunction came back **mixed**: four of six gates passed outright, **89 of 91 pre-registered checks passed**, and **every single absolute performance threshold across all six gates cleared comfortably**, while two narrow head-to-head statistical checks missed because so many worlds tied at a perfect score.

- **Complete closure of the original compact failure and zero collapses on dense crystals:** On the original three-prime clock, the single autonomous rule cleared every check cleanly—moving from our earlier failure to near-perfect recovery with zero external cooling work. On both the dense five-operation clock and the brand-new composite system introducing prime seven, the rule recovered **every single held-out relationship across every single world** with zero collapses, whereas keeping the old shallow push-apart floor collapsed most of the new ten-dimensional worlds.
- **Stronger online growth and decisive causal bond memory:** Using the same equilibrium floor during online growth preserved nearly all of the inherited six-state geometry while nearly erasing the gap to starting fresh. On the open number line, transplanting the settled connection strengths onto fresh random positions recovered every single hidden relationship, while scrambling those same strengths destroyed recovery almost completely—proving directly that the memory lives in which connections survive.
- **Major rescue inside the coupled crystal—plus an unexpected cross-place bonus:** Inside the coupled open-and-compact crystal, replacing the old cooling schedule eliminated compact collapses completely and jumped finite-place accuracy sharply. Even better, because the compact side stayed clean instead of collapsing, its shared connections actively pulled the open number line upward compared to running the two sides separately.

### Why it behaved that way (plain mechanical intuition)
Every true relationship pulls a point inward with a resting tension set by the lattice's living bond law, so a vertex with twice as many connections feels twice as much inward pull—and twice as many false edges trying to drag distinct points into a single collapsed lump. A fixed shallow push-apart floor eventually loses that tug-of-war as soon as the graph gets denser or introduces a new prime factor. Scaling the push-apart floor linearly with average connection degree balances the inward pull automatically, keeping distinct numbers spaced far enough apart that planted lies automatically fall below the lattice's own survival threshold and wither away toward zero.

The **two honest misses** out of 91 checks both stem from the exact same statistical geometry rather than a breakdown of the mechanism:
1. On the smaller dense thirty-state test, the old shallow floor sat right on the edge of the collapse cliff—it collapsed badly in only two of sixteen worlds and tied at a perfect score on the other fourteen. That gave our new rule a clean win on those two worlds with zero losses, but too few non-tied worlds to clear the pre-registered margin and sign-test cutoff (whereas stepping up to the larger forty-two-state system pushed the shallow floor right off the cliff, collapsing ten of sixteen worlds).
2. Inside the coupled crystal, the new rule delivered a large accuracy jump over our previous experiment—rescuing six collapsed worlds with only one dip—but thirteen worlds tied at perfection, leaving the exact binomial sign test just above the five-percent cutoff by a single world (even though rank-weighted testing and worst-case overlap both cleared decisively).

### What this tells us to try next
The degree-scaled equilibrium rule clearly fixes the physical mechanism behind compact shadow collapse, while also confirming two clean boundaries: the experimental scaling coefficient remains empirical (sitting below our worst-case formal proof threshold), and universal closure is not yet established under strict all-gate rules. The next natural experiment should measure collapse frequency across a wider ladder of composite moduli and larger fresh world batches so tail collapse rates are tightly powered, while keeping the deeper wave-operator / spectral-duality frontier (`R-G6`) strictly separate and deferred.

---

## Technical Details & Receipts

- **Epistemic Tier:** `PROVEN (Lean 4)` (`15` declarations, `0 sorry`, `[propext, Classical.choice, Quot.sound]` only) + `MEASURED (Audited)` (`137` strictly disjoint production worlds `600001..600137`; `89/91` checks, `4/6` strict gates, `overall_pass = false`).
- **Locked Provenance & Full Replay:**
  - `PIN`: `6a92c9f730d786dbf13dc8ac6c188c3c0612ddb2`
  - `ARCHIVE`: `a74c257291993997a3b2bbd7a2907d6843fe9559` (`ARCHIVE^ == PIN`)
  - Foundation pin: `18f6765b378fb3f6eda61cf53f9e10a4984bac7b` (`leanprover/lean4:v4.31.0-rc1`)
  - `pre_run_bundle_sha256`: `4f704f12c13befe2d6543c406b6dc7ac52c600f1d826774381a29f3fcdcdbe41`
  - Production wall time: `737.1s` (8 workers) · Full `-B -O` deterministic replay: **`PASS` (100% bit-exact across all 6 archived deterministic files)** in `772.0s`.
  - Independent cold pre-run review: **APPROVED TO LOCK & RUN** (`codex / gpt-6.3-astra xhigh`, 2 bounded rounds, `0 P0 / 0 P1` open; see [REVIEW.md](REVIEW.md)).
  - Independent cold post-run audit: **VERIFIED — READY TO PUBLISH** (`codex / gpt-6.3-astra xhigh`, 14-world `-B -O` spot-check replay 100% bit-exact, full raw-to-verdict recomputation; see [POST_RUN_REVIEW.md](POST_RUN_REVIEW.md)).
- **Interactive Visual:** [results/geometry_of_number/prime_tower_equilibrium/comparison.html](../../../results/geometry_of_number/prime_tower_equilibrium/comparison.html)
- **Universal Equilibrium Law Tested (`HYPOTHESIS → MEASURED`):** $\gamma_{d,\mathrm{eq}}(N, E, r) = \alpha_{\mathrm{eq}} \cdot \bar{d} \cdot K^*(r)$ with $\bar{d} = 2E/N$, $\alpha_{\mathrm{eq}} = 0.25$, $\beta = 12.0$, zero compact cooling schedule ($\dot W \equiv 0$), and active Foundation CLR from $t = 0$. (As proved in `PrimeTowerEquilibrium.lean`, the worst-case conditional sufficient threshold for the $\mathbb{Z}_{42}$ witness at $m=2, \rho_{\mathrm{lie}} = 0.20$ requires $\alpha > 0.407033$, so $\alpha_{\mathrm{eq}} = 0.25$ is strictly empirical.)

### Six-Gate Audited Scorecard (`89/91` Checks, `4/6` Strict Gates)

| Gate | Description | Checks | Verdict | Key Audited Metrics |
|---|---|---:|---|---|
| **Gate 1** | Autonomous compact (`Ẇ ≡ 0`), spawn & coupled Adelic first laws + NPZ restore + RK2 refinement (`n = 9`) | `26/26` | **PASS** | Compact `work = 0.0`, `min_dF = +3.97e-4`, `bal <= 1.44e-3`; Spawn `fiber_norm <= 4.44e-16`, `handoff <= 7.11e-15`; Adelic `min_dF_post = +2.22e-4`, `bal <= 2.06e-4`, `max|λ| = 1.531`; all restores `0.0`, RK2 ratios `<= 0.302`, `agree = 1.0`. |
| **Gate 2** | Compact $\mathbb{Z}_{30}$ (`3` ops, `16` clean + `20` corrupt @ `+20%` added lies = `14/86`) | `11/11` | **PASS** | Clean **`98.26%`** held / **`99.79%`** comp (vs Abelian `40.63%`, `p_holm = 2.29e-5`); Corrupt **`97.22%`** held / **`99.33%`** comp / `W_r = 0.0272` / `max_cos = 0.606` (vs Frozen-$K$ `68.06%`, Ungated `68.33%`, Abelian `36.11%`, Nematic `15.83%`, Table `0.0%`, all `p_holm <= 2.29e-5`; exploratory vs Huber `88.06%`, IRLS `47.78%`, Tukey `2.78%`, R-X12 `95.56%`, Fixed `0.50` `95.83%` & `max_cos 0.709`, `p = 2.01e-4`). |
| **Gate 3** | OOD High-Deg $\mathbb{Z}_{30}$ (`SO(8)`, `16` worlds, `31/156` lies) & Composite $\mathbb{Z}_{42} = 2\times 3\times 7$ (`SO(10)`, `16` worlds, `45/225` lies) | `15/16` | **FAIL** *(1 check)* | **`100.00%` held & `100.00%` comp on all `32/32` worlds** (`0/32` collapses, `held_cos = 0.99997` / `0.99996`, `W_r = 0.0053` / `0.0083`, `max_cos = 0.505` / `0.521`). On $\mathbb{Z}_{42}$: crushed Fixed `0.50` (`53.96%`, `10/16` collapses, `+46.04 pp`, `p_holm < 0.001`), Nematic (`1.25%`), Abelian (`55.42%`), and Frozen-$K$ `held_cos` (`0.9287`). **Missed check (`z30_vs_fixed_gd05`):** on $\mathbb{Z}_{30}$, Fixed `0.50` achieved `90.50%` (`2/16` collapses: `600055` `32%`, `600056` `16%`; `14` ties at `100%`; mean gain `+9.50 pp < 15 pp`, CI `[0, 24.25] pp`, `p_sign = 0.25`; exploratory `max_cos` `15/16`, `p = 2.59e-4`). Standalone retuned R-X12 (`5.50 → 0.50`, `Ẇ ≠ 0`) also scored `100%`. |
| **Gate 4** | Online Parity-Lifted Product-Bundle Growth ($\mathbb{Z}_6$ $D=4 \to \mathbb{Z}_{30}$ $D=9$, `n = 20`, conditional on declared `q_map`) | `11/11` | **PASS** | Exact `max|ΔPR| = 1.33e-15` (`0/20` Nematic) vs `max|ΔInfoNCE - (γ_d/β) log 5| = 5.00e-16` (`20/20` InfoNCE); `spawn_product_d9` **`95.28%`** held (`+29.4 pp` vs R-X11 $D=8$ `65.83%`, `+67.8 pp` vs Frozen $D=4$ `27.50%`) AND **`96.53%`** $\mathbb{Z}_6$ retention (vs Cold $D=9$ `7.43%`, Direct $D=9$ `71.40%`), shrinking plasticity gap vs Cold $D=9$ (`96.94%`) to **`1.67 pp`**. |
| **Gate 5** | Open `{1..30}` Conformal Cooling (`+25%` added lies = `24/122`, `n = 20`) + Matched Causal Bond-Memory Fork | `16/16` | **PASS** | Open `{1..30}`: **`98.82%`** held, **`99.68%`** order, `lam_err = 0.119`, `zero_spread = 0.137`, `n_hat_mae = 0.820`, `W_r = 0.118`, `max|y| = 0.00068` (crushed Frozen-$K$ `35.88%`, Ungated `22.65%`, IRLS `7.94%`, Mult-Only `24.0%`, Compact $SO(8)$ comp `60.95%` vs `90.71%`, all `p_holm = 7.63e-6`). Causal fork (frozen `K` verified bit-exact): **`preserved_k_held = 100.00%`** (`ord 99.99%`, `lam_err 0.051`) vs **`scrambled_k_held = 8.53%`** (`ord 77.89%`, `lam_err 0.666`) — `+91.47 pp`, `20/20`, `p_holm = 7.63e-6` (`live_fork = 95.29%`). |
| **Gate 6** | Joint Adelic Crystal $\mathrm{Aff}^+(\mathbb{R}) \times SO(8)$ (`+25%` added lies = `37/187`, `n = 20`) | `10/11` | **FAIL** *(1 check)* | All `7/7` thresholds passed: **`arch_held = 96.47%`** (`ord 98.61%`, `lam_err 0.105`), **`fin_held = 98.00%`** (`fin_cos 0.9866`, `max_cos 0.561`, `0/20` collapses vs `6/20` R-X12 collapses to `1.000`), `w_sh = 0.00016`, `adelic_log_ratio_err = 0.189` (`6.0/6` valid). Beat Frozen-$K$ on Arch (`38.24%`, `20/20`, `p_holm = 3.81e-6`) and `fin_cos` (`0.8276`, `20/20`, `p_holm = 3.81e-6`), and beat R-X12 on lower `max_cos` (`0.561 vs 0.689`, `19/20`, `p_holm = 4.01e-5`). Directional cross-place rescue (exploratory): coupled Arch `96.47%` vs Decoupled `84.12%` (`+12.35 pp`, `10/0/10`, `p = 9.77e-4`; Fin `98.0% vs 98.5%`). **Missed check (`fin_vs_rx12_anneal`):** `+17.50 pp` (`98.0% vs 80.5%`, CI `[+4.75, +32.0] pp`, `6` wins / `1` loss / `13` ties at `100%`, exact sign `p_sign = p_holm = 0.0625 >= 0.05`; companion `p_wilcoxon = 0.0156` does not replace the pre-registered sign test). |

### Artifact SHA-256 Receipts

```text
pre_run_bundle_sha256   4f704f12c13befe2d6543c406b6dc7ac52c600f1d826774381a29f3fcdcdbe41
raw_results.json        2d50891265219c706182c6d433134371704b581e75fda68394da92564f106abf
verdict.json            5efa4a2f0db98230a43878b99f8bad7fc034645bc6b0dac9b7cf98f67a767e56
summary.json            d723f3208dd18669623211890408eaff3b83174bb173ad550459e04eaf74934b
raw_arrays.npz          25d18b5bf02d30672b217233508d5113e64a5a7bd2530c092a0375f510a6cd0e
manifest.json           8160dbf490d957759d8dbc6dbf6134e46222e9b9a70a13473d15c820ba50bd77
receipts.sha256         73fbaa85065491b90356adf82b0818d8207bd4f9331b649ea01194983143fbb0
```

### Explicit Non-Claims
R-X13 makes no claim toward the Prime Number Theorem, the Riemann Hypothesis, nontrivial zeta zeros, or a global adelic product formula; Gap 4 (`R-G6`) remains strictly deferred.
