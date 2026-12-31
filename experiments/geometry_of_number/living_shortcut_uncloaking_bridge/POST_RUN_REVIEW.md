# Independent Post-Run Audit — Experiment `R-J19` (`living_shortcut_uncloaking_bridge`)

- **Disposition:** **`AUDIT PASSED WITH GUARDRAILS`** (`0 P0 / 0 P1 / 12 P2`)
- **Auditor:** Independent cold-start Opus 5.6 (`claude-opus-5-6`, `effort: high`)
- **Evidence Tiers:** `PROVEN (Lean 4)` (`10/10` kernel-checked declarations on `Foundation` `e62d4f1b58e6`, `0 sorry`, `-DwarningAsError=true`, standard axioms `[propext, Classical.choice, Quot.sound]` only) + `MEASURED (Audited)` (**`PASS`: `4/4` strict gates, `37/37` empirical/numerical checks + `6/6` structural invariants** across `398` sealed rows using `394` distinct primary seeds in `750_000..799_999`).

## Verification Receipts

| Check | Result |
|---|---|
| `HEAD` (`ARCHIVE`) / `HEAD^` (`PIN`) | `32d3248d62b56b930df34c9a4a8538bac94223e6` / `4a3e43f4b1d10d6b8ce6dea7b6588a9ed87415c2` |
| `git diff --name-status HEAD^ HEAD` | Exactly `4` added files in `results/geometry_of_number/living_shortcut_uncloaking_bridge/` |
| Working tree at audit | Clean tracked tree (only pre-existing unrelated untracked `experiments/multiscale_living_coupling/`, untouched) |
| `pre_run_bundle_sha256` (12 locked files) | `7c93aab3eb1afd89bd06dc8277f77f4aca06a4fabb8fcc3b548ccf70b2a51aae` (matches live & `summary.json`) |
| `summary.json` SHA-256 | `8e8a99c171176f91115cad01d670d82321c57b81871345769b6cc9a80b6f41cb` |
| `per_world.jsonl` SHA-256 | `b158f0a77b74710a7cd675112c09c60c11fe4a27328b697af3c0ad467ceb69d7` |
| `raw_arrays.npz` SHA-256 | `ee7bd77edd33b25386df1616b44cca13f0de41964a62aa33fcb3292404d254e4` |
| `receipts.sha256` SHA-256 | `efbbc518be1739cc0a5a7bd2ddaf414b8bb4378c20d1d8379fc85e0f91b0c422` (`3/3` sidecar payloads verified) |
| Lean 4 `check.py` (`-B -O` and `-B`) | `10/10` declarations verified, `0 sorry`, standard axioms only, Foundation `e62d4f1b`, receipt matches |
| Unit tests (`-B -O` and `-B`) | `7/7 OK` in both modes |
| Author bit-exact replay (`-B -O` / `-B`) | `4/4` files match SHA-256 (`129.15s` / `129.79s`; Python `3.11.2`, NumPy `2.3.5`, SciPy `1.17.0`) |
| Independent auditor bit-exact replay (`-B -O`) | `4/4` files match SHA-256 (`168.77s`; plain `-B` author-reported only) |
| Clean-room recomputation (zero repo imports) | **`719` numeric comparisons, `0` mismatches**, `37/37` checks & `82/82` NPZ arrays verified, `5/6` invariants re-derived from raw rows (`6th` via `check.py`) |
| Independent second simulator (`126/398` worlds) | Unsplit RK4 on generic edge list, direct Bessel, dissipated-power conductance, separate eigensolver: agreed on every scored outcome across G2A (`44`), frozen sweep (`18/18`), G2B (`7`), G3 (`40`), G4A (`8`), G4B (`3`), G4C (`6`); reproduced tolerance ratios **`62.3 / 242.0 / 1282.7`** (**`20.6×`** growth) vs archived **`62.9 / 249.4 / 1292.4`** (**`20.56×`**) |

## Audited Headline Numbers (`ARCHIVE = 32d3248d`)

| Gate / Metric | Sealed Confirmatory Value |
|---|---|
| Gate 1 (`8/8`) | Gauss CF `7.77e-16`; PCG vs LU `1.59e-15`; RK2 monotone ascent (`0` violations, `bal_qtr = 6.1e-8..2.4e-7`, `rk2_ratio = 0.009..0.068`); Split-Euler vs RK2 at `T = 40`: 2D+Weyl `K_err = 2.11e-5, G_err = 2.20e-9`, scrambled `K_err = 4.95e-7, l2_err = 9.83e-12` |
| Gate 2A (`8/8`) — Tolerance ratios `deg_living_05 / deg_frozen_05` | `L = 32`: `0.477 / 0.00759 = 62.9×` (bracket `59–99×`; frozen `3.88` shortcuts); `L = 64`: `0.811 / 0.00325 = 249.4×` (bracket `231–323×`; frozen `6.66`); `L = 128`: `0.767 / 0.000593 = 1,292.4×` (bracket `1,264–1,770×`; frozen `4.86`); growth **`20.56×`** (bracket `12.8–29.8×`) |
| Gate 2A — Uncloaking & opposite-world merger | `6/6` uncloaked at `deg <= 0.45` for all `L` (`G_living/G_hom = 2.2e-11..3.4e-8`, `intra >= 0.9991`) and at `deg = 0.75` for `L = 64, 128` (`5.1e-6, 1.97e-5`); `0/6` at `deg = 2.00` (merger: `cross >= 0.989, wall >= 0.982, phase_sep <= 1.4e-7`); subcritical sign tests `18/18` per `L`, `p_holm = 1.144e-5` |
| Gate 2B (`4/4`) — Causal & timescale controls (`L = 64`) | `in_phase` stays intact (`wall = 1.000, cross = 1.000, G/Gh = 14.64`); pre-weakened `0.45 rad` decoy heals (`wall = 0.994, cross = 0.9996, G/Gh = 14.73`); `supercrit_living` (`2.5 rad`, full `K*`) self-uncloaks (`wall = 3.9e-11, cross = 2.3e-12, intra = 0.99993, G/Gh = 3.1e-9`); `η_K/η_θ = 1.5, 2.0, 3.0, 4.0` crossings **`0.573 → 0.958 → 1.631 → 2.255`** (`3.93×`) |
| Gate 3 (`8/8`) — Scrambled `N = 256, 512` Fiedler-cut amplification | `mod_low (d_out = 0.25)`: `12/12` cleaved at `N = 256` (`λ_2: 0.592 → 8.8e-12, cross = 1.0e-11`) & `12/12` at `N = 512` (`λ_2: 0.619 → 6.1e-12, cross = 7.5e-12`), preserving `acc_frozen = 1.000 → acc_living = 1.000`; `0/12` on all 4 controls at both `N` (`mod_low_rand_init`, `er_null`, `mod_low_subcrit`, and `mod_wall` [`d_out = 1.50, acc_frozen = 0.997`]); `4/4` Fisher/Holm `p_holm = 1.479e-6` |
| Gate 4A (`3/3`) — Unified slit tearing (`L = 128`) | `ell = 16, 32, 64` at unified rates (`1.0/0.5, T = 80`): `k_slit = 6.78e-13`, `max_gap <= 5.4e-6` (`ell = 64`: `gain/ell = 0.735080` vs ideal `0.735082`, `gap = 2.22e-6`, beating paired `R-J18` `0.5/4.0, T = 65` `gap = 3.7–9.9%` on `4/4` worlds) |
| Gate 4B (`4/4`) — Three-regime noise phase map | Full spanning seam at `L = 128`: coarse readout (`4.5%`, `200` draws) `Schur AUROC = 1.000` vs `Rigid = 0.541` (`120.8×`); clipped additive per-bond (`25%`) `Schur SNR = 10.07 (AUROC 1.000)` vs `Rigid 3.52 (AUROC 0.995)` (**`2.86×`**, world-bootstrap `2.50–3.30×`, rising `1.64 → 2.28 → 2.86×` across `L = 32..128`); multiplicative per-bond (`25%`) `Schur SNR = 545.2` vs `Rigid 4.35` (**`125.4×`**, rising `40.9 → 73.8 → 125.4×`). On `L = 128` `ell = 16` slit: additive `Schur AUROC = 0.979 (SNR 2.82)` vs `Rigid 0.656 (0.50, 5.65×)`; coarse noise weakens Schur (`AUROC 1.000 → 0.795 → 0.606`, `SNR 4.59 → 1.19 → 0.30`) |
| Gate 4C (`2/2`) — High-sample Weyl screening (`n = 48`) | Collapse gain **`30.51×`** (`rmse_u = 0.00801` vs `rmse_α = 0.2445`), **`95%` bootstrap CI `[18.62×, 35.07×]`** (median `27.56×`; alternate seed `18.69–35.49×`); `α = 0.00110` drops `L = 128` signal to `3.46%` |

## Mandatory Reporting Guardrails (`P2-1`–`P2-12`)

All twelve audit guardrails are non-blocking reporting constraints (zero archive or code changes required) and govern every summary, roadmap entry, and downstream claim:

1. **`P2-1` Cloaking versus healing (most important):** At `deg = 0.004`, and in nearly all of the `1–16`-shortcut sweep, frozen shortcuts hide a wall that remains torn. At higher density they also re-synchronize the domains and the wall heals: at `deg = 0.45`, the mean frozen wall coupling is `1.00`, `0.44`, and `0.53` of `K*` at `L = 32, 64, 128`, with phase separation `<= 0.04 rad`. The large frozen conductances there are not pure cloaking of an intact crack.
2. **`P2-2` Tolerance scaling:** The measured tolerance ratio grows from `62.9×` to `1,292.4×` (`20.56×`; bracket range `12.8–29.8×`), consistent with `O(L²)`, with no power-law exponent measured. Living crossings are resolved only to grid brackets (`0.45–0.75`, `0.75–1.05`, `0.75–1.05`) and are not monotone in `L`. There are `6` worlds per cell, and `L = 32` ran to `T = 160` versus `T = 40` at `L = 64, 128`.
3. **`P2-3` Meaning of degree:** `deg` is total shortcut degree; only about `37–42%` of shortcuts cross the wall at the degrees that matter. The shortcuts are a structured arithmetic Weyl `(3, 5)` family, not random small-world links.
4. **`P2-4` Transition band:** `deg = 0.75` at `L = 32` and `deg = 1.05` at `L = 64, 128` are transitional and sensitive to horizon and integrator. The first-order split-Euler integrator is slightly biased toward pruning in this band (`1.3–4×` lower conductance at `deg = 1.05`; on `g2a_L32_d0.750_r2`, archive gives `7.8e-7` vs RK4 `0.609`, both already scored not uncloaked). Claim uncloaking only for tested degrees below the transition band and merger at `deg = 2.00`. (Auditor post-hoc probe confirmed all 6 `L = 64, deg = 0.75` worlds remain uncloaked at `T = 160`, while `deg = 1.05` splits.)
5. **`P2-5` Lean scope:** Theorems 4 and 5 are conservative sufficient conditions (`0.2521` and `5.464`) for a two-domain mean-field ODE, not exact thresholds or proofs about the simulated sheets. Counting wall bonds as `2/L`, every scored subcritical world has realized cross-degree `< 0.2521`; uncloaking at `deg = 0.75` for `L >= 64` exceeds that bound and is measured only. Theorem 6 compares two formulas; Theorem 8 is an upper bound.
6. **`P2-6` Gate 3 is sparsity-threshold cut amplification, not community discovery or validation:** Frozen Fiedler accuracy was already `1.000` on `mod_low`, and living accuracy was identical in every world (`0` classification gain). Living dynamics retained cuts with realized cross-degree `0.16–0.32` and erased the genuine `mod_wall` communities (`cross-degree 1.3–1.7`, Fiedler accuracy `0.997`). Do not repeat the internal key name `zero_oracle` as a claim.
7. **`P2-7` Statistical tests & seed count:** Frozen shortcuts cannot prune by construction, so the Gate 2A sign-test p-values (`1.144e-5`) are confirmatory formalities; the real evidence is effect size, causal controls, and tolerance ratios. The `398` rows use `394` distinct primary seeds because the four `ell = 64` paired worlds share seeds.
8. **`P2-8` Slit tearing:** Unified rates (`1.0/0.5, T = 80`) tore all `12` slits completely, but the comparison with `R-J18` (`0.5/4.0, T = 65`) changes both rates and horizon. In a post-hoc audit probe, all four `ell = 64` baseline worlds also tore completely under `R-J18` rates at `T = 160` (`gap <= 2.3e-5`), while at matched coupling time (`T = 32.5`) unified rates still reached `gap ≈ 6.5e-4`. No confirmatory baseline world contained a metastable stitch, so stitching elimination rests on pre-run off-split evidence (`150/150` + DEV seed `711125`), not the sealed run.
9. **`P2-9` Coarse noise on small slits:** The `O(1)` Schur advantage under coarse noise applies to full spanning seams. For the `ell = 16` slit, Schur AUROC falls `1.000 → 0.795 → 0.606` and SNR falls `4.59 → 1.19 → 0.30` from `L = 32` to `L = 128` — Schur is also weak there.
10. **`P2-10` Additive-noise saturation was not observed:** The full-seam additive advantage rises `1.64 → 2.28 → 2.86` and is still rising at `L = 128` (auditor ideal-seam probe gives `1.56, 1.92, 2.72, 3.90` at `L = 32, 64, 128, 256`). Theorem 9(3) proves `O(1/L)` decay of the mean drop, not saturation of the measured SNR ratio. Label any saturation at larger `L` strictly as a prediction.
11. **`P2-11` Screening collapse:** Report `30.51×` together with its `95%` bootstrap CI `[18.62×, 35.07×]`. World-to-world variation comes mainly from seam position (`9`, `12`, and `14` distinct positions among `16` worlds at `L = 32, 64, 128`). Scope is frozen, uniformly weighted Weyl shortcuts applied after evolution.
12. **`P2-12` Carried-over and housekeeping items:** Report exact `K* = 1.474270` (`1.4742699695`; the `1.4742702965...` prose value in `PROTOCOL.md` is a typo); `work_auto = 0.0` and `autonomous_zero_work_ode` are hard-coded metadata rather than runtime measurements; leftover "Exact" (Theorems 4–5) and "Strang-Split" wording in locked comments is inaccurate; bootstrap seed `799_001` is shared between smoke and confirm runs (zero leakage); scrambled-graph RK2 energy balance in seed `750104` stayed tiny (`8.9e-8 → 1.4e-7`) though not cleanly second-order on the final step halving.

## Standing Scope Disclosures

- Gate 2 plants a `2.5 rad` two-domain initial phase contrast (`A ≡ 0`, unpinned, `K(0) = K*`).
- Gate 3 initializes from the median-split Fiedler eigenvector on scrambled, coordinate-free graphs.
- Gate 4 uses a prescribed staggered gauge field with pinned left and right edges.
- Zero claims are made regarding integer factorization, expander graphs, or the Riemann Hypothesis.

## Recommended Follow-Up Frontiers

1. Add a frozen-shortcut control with the wall held torn, cleanly separating pure hiding from shortcut-induced healing.
2. Resolve shortcut degree `0.45–1.05` finely at `L = 64–256` using matched horizons and a higher-order integrator.
3. Sweep Gate 3 cross-degree across `0.3–1.3` and test regimes where frozen Fiedler accuracy drops below `1.0` (entering the opposite world where communities are harder to separate).
4. Run a `2 × 2` slit design (rates × coupling time) with `>= 100` worlds per arm to test rare metastable dimer stitching directly in a sealed run.
5. Extend clipped additive per-bond noise to `L >= 512` before claiming saturation.
