# Experiment R-X12: Self-Scheduled Basin Annealing & Parity-Lifted Product-Bundle Fiber Spawning

## Story Emerging from the Data

We were testing two concrete geometric fixes for the three bottlenecks left open by Experiment R-X11: first, whether gently cooling a living lattice from a wide, strongly separating early state into a sharp final crystal would cure both rare sideways folds on open number lines and smaller-quotient trapping on compact multi-prime spheres; second, whether adding one extra orientation-free dimension and protecting existing coordinates on a product sphere while a newly arrived prime grows would let an organism learn the new prime cleanly without erasing its earlier memory.

The overall pre-registered verdict came back **mixed**: the open number line, causal bond memory, numerical energy accounting, and online prime growth all passed cleanly, while cooling alone failed to cure quotient collapse on compact multi-prime spheres.

Mechanically, the contrast is crystal clear:
- **Why online prime growth succeeded so decisively:** In R-X11, preserving a settled four-dimensional crystal while growing four more dimensions ran straight into an orientation wall — the new prime's doubling map reverses orientation, so no proper eight-dimensional block rotation could keep the old space intact and fit the new prime at the same time. Giving the newly sprouted subspace a fifth parity dimension removed that topological wall, lifting new-prime prediction dramatically, while nurturing the new coordinates on a separate protected sphere before releasing them cleanly onto the full sphere kept almost all of the inherited memory intact and shrank the plasticity gap against starting fresh to just a few percentage points.
- **Why cooling cured the open number line:** Starting with a broad interaction reach pulled isolated boundary primes smoothly onto the shared number line before adaptive bonds sharpened and starved planted lies, eliminating sideways folds completely on clean windows and improving corrupted recovery across nearly every world.
- **Why temporary cooling failed on compact multi-prime spheres:** Heating the repulsion early and cooling it back down to the same low final floor revealed that compact quotient collapse is not merely a barrier you can jump over early — once the repulsion cools back down, collapsing five numbers onto nearly identical points still costs less energy than absorbing a handful of corrupted edges, so a substantial fraction of worlds slid right back into near-identical vertex clusters despite almost perfect alignment scores. On the sparse compact tower, throttling early bond adaptation also delayed starving planted lies compared to letting the adaptive bonds run at full speed from the start.

This tells us exactly what to try next: keep parity-lifted product-bundle spawning and broad-to-sharp conformal scale cooling intact, and replace temporary repulsion heating on compact multi-prime spheres with a degree-scaled equilibrium repulsion floor that stays strong enough at the cold endpoint to keep collapsed quotient shadows energetically unprofitable without throttling early lie starvation.

---

## Technical Details & Receipts

- **Evidence Tiers:**
  - Formal proof packet: **`PROVEN (Lean 4) · Conditional`** — [PrimeTowerAnneal.lean](../prime_tower_anneal_proof/PrimeTowerAnneal.lean) (`17` public declarations, `0 sorry`, axioms $\subseteq$ `[propext, Classical.choice, Quot.sound]`, Foundation pin `18f6765b378fb3f6eda61cf53f9e10a4984bac7b`).
  - Confirmatory suite: **`MEASURED (Audited)`** — `111` strictly disjoint production worlds (`500001..500111`), **`4/6` gates `PASS` (`79/83` checks `PASS`)**, overall pre-registered conjunction **`FAIL`**, full `python3 -B -O` bit-exact deterministic replay **`PASS`**, cold post-run audit **`ARCHIVE VERIFIED` (`0 P0 · 0 P1 · 1 P2`)**.
- **Interactive Comparison Visual:** [comparison.html](../../../results/geometry_of_number/prime_tower_anneal/comparison.html)
- **Protocol & Reviews:** [PROTOCOL.md](PROTOCOL.md) · [REVIEW.md](REVIEW.md) · [POST_RUN_REVIEW.md](POST_RUN_REVIEW.md) · [REPLAY.md](REPLAY.md)

### Six-Gate Confirmatory Summary

| Gate | Scope | Checks | Verdict | Key Audited Metrics (`MEASURED`) |
|---|---|---:|---|---|
| **Gate 1** | Open-system first law, zero-clamp positivity, zero-work release handoff & RK2 refinement (`n=9`) | `24/24` | **PASS** | Max normalized work-balance residual `6.58e-4`; spawn `max_fiber_norm_err = 4.44e-16`, `handoff_jump = 3.55e-15`, `norm_err = 2.22e-16`; conformal `sl2_det_err = 2.22e-16`, `max|λ| = 1.479`; RK2 `refine_ratio <= 0.282`, `agree = 1.000`; `K_min > 0` with zero live clamps; NPZ restore `= 0.0`. |
| **Gate 2** | Compact `Z_30` in `SO(8)` with basin annealing (`16` clean + `20` corrupt @ `20%` lies) | `10/12` | **FAIL** | Clean: `held = 97.22%`, `comp = 99.58%` (beats Abelian `41.3%`, `p_holm = 6.1e-5`). Corrupt: `held = 85.56%` (**missed `>= 88%`**), `comp = 96.33%`, `W_r = 0.0479`, beating Nematic (`20.8%`), Frozen-$K$ (`64.4%`), Ungated (`61.1%`), Abelian (`38.1%`), and Table (`0.0%`) at `p_holm <= 2.17e-4`. Pooled vs matched 3200-step R-X11 (`90.74% vs 92.75%`, `3W/7L/26T`, `p_holm = 0.945`) **missed**. |
| **Gate 3** | Online parity-lifted product-bundle fiber spawning `Z_6 (D=4) -> Z_30 (D=9)` (`n=20`, conditional on supplied lineage `q_map`) | `11/11` | **PASS** | Exact triggers (`max|ΔPR| = 1.33e-15`, `0/20` Nematic; `max|ΔInfoNCE - τ log 5| = 3.47e-16`, `20/20` InfoNCE). `spawn_product_d9`: **`held = 92.22%`**, **`Z_6 retain = 96.96%`**, plasticity gap vs `cold_d9` (`96.67%`) **`4.44 pp`**. Beats `frozen_d4` & `nematic_trig` (`25.0%`, `20/20`, `p_holm = 3.8e-6`), beats matched R-X11 `D=4->8` (`61.94%`, `+30.3 pp`, `15W/3L/2T`, `p_holm = 0.00377`), and beats `cold_d9` retention (`9.35%`, `+87.6 pp`, `20/20`). Exploratory causal isolation vs `spawn_direct_d9` (`94.17%` held, `74.03%` retain): product bundle adds `+22.92 pp` retention (`19/20`, `p_sign = 2.0e-5`). |
| **Gate 4** | Open `{1..30}` with conformal scale-width cooling (`10` clean + `20` corrupt @ `25%` lies) | `21/21` | **PASS** | Clean: **`100.0%` held-out, `100.0%` order**, `lam_err = 0.0622`, `zero_spread = 0.0198`, `n_hat_mae = 0.383`, **`max|y| = 3.34e-7`** (completely curing R-X11's `0.0158` clean fold). Corrupt: **`97.06%` held-out**, **`99.97%` order**, `94.0%` prime-mult, `86.7%` unseen composites, `lam_err = 0.1331`, `max|y| = 0.0065` (beats R-X11 `0.0152` on `19/20`, `p = 2.0e-5`), `W_r = 0.0895`; swept all `8/8` confirmatory contrasts (`p_holm <= 2.01e-4`), including compute-matched cross-geometry `compact_so8` (`54.0%` comp, `19/20`), Frozen-$K$ (`37.1%`), Ungated (`16.5%`), Mult-Only (`20.0%`), and classical IRLS (`6.5%`). |
| **Gate 5** | Matched causal bond-memory fork on corrupted open `{1..30}` (`n=20`) | `5/5` | **PASS** | `preserved_k_held = 97.65%` vs `scrambled_k_held = 9.12%` (`+88.5 pp`, `20/20`, `p_holm = 3.8e-6`); order `99.99% vs 80.11%`; `lam_err 0.0366 vs 0.4913` (`13.4×` lower); `live_fork = 96.47%`; NPZ restore `= 0.0`. |
| **Gate 6** | Joint adelic crystal `Aff+(R) × SO(8)` @ `25%` lies (`n=16`) | `8/10` | **FAIL** | Archimedean & coupling passed: **`arch_held = 98.53%`** (`14/16` perfect `100%`, beating Frozen-$K$ `48.5%`, `16/16`, `p_holm = 4.6e-5`, exploratory R-X11 `91.5%`, `p = 0.0195`, and Decoupled `93.0%`, `p = 0.035`), `ord = 99.41%`, `lam_err = 0.0855`, `adelic_log_ratio_err = 0.1641` (`6.0/6.0` valid), `fin_cos = 1.0000` (vs Frozen `0.8744`, `16/16`), `W_sh = 9.7e-5`. Finite held-out (`80.31%`, exploratory `+11.9 pp` vs Decoupled `68.4%`, `p = 0.035`) **missed `>= 88%`** and R-X11 superiority (`75.31%`, `6W/3L/7T`, `p_holm = 0.254`) due to `6/16` worlds collapsing to distinct-vertex cosine `>= 0.999999` after `γ_d` cooled back to `0.50`. |

*Note on clipping (Audit `P2-1`):* All living-lattice bonds and conformal scales evolved strictly positive and unclipped (`0` live clamps; peak live `|λ| = 2.090 < 20`). Only the classical non-ODE affine IRLS baseline (`baselines.py:409`) explicitly clips fitted slopes into `[0.1, 20.0]`.

### Custody & Reproducibility Receipts

- **Locked Pre-Run Commit (`PIN`):** `e88cc1ea6f27dd2d9c049ab7933366273d368239`
- **Immutable Raw Archive Commit (`ARCHIVE`):** `8aa78e9acd97021b76e5b948d3340dda557f4341`
- **Foundation Pin:** `18f6765b378fb3f6eda61cf53f9e10a4984bac7b`
- **Pre-Run Bundle SHA-256:** `88253c44075aaaceb2b1805fd4d16597f202dbf830086212a412e4771aa9ee80`
- **Production Runtime:** `482.0s` (`8` workers); **`-B -O` Deterministic Replay:** `606.3s` (`REPLAY PASS — 100% BIT-EXACT across all 6 artifacts`).
- **Explicit Non-Claims:** R-X12 makes no claim toward the Prime Number Theorem, the Riemann Hypothesis, nontrivial zeta zeros, or a global adelic product formula; Gap 4 (`R-G6`) remains strictly deferred.
