# Independent Post-Run Audit — Experiment `R-J18` (`large_emergent_2d_sheet`)

- **Disposition:** **`AUDIT PASSED WITH GUARDRAILS`** (`0 P0 / 0 P1 / 10 P2`)
- **Auditor:** Independent cold-start Opus 5.6 (`claude-opus-5-6`, `effort: high`)
- **Evidence Tiers:** `PROVEN (Lean 4)` (`10/10` kernel-checked declarations on `Foundation` `e62d4f1b58e6`, `0 sorry`, standard axioms only) + `MEASURED (Audited)` (**`PASS`: `4/4` strict gates, `40/40` empirical/numerical checks + `10/10` structural invariants** across `77` unseen confirmatory worlds in `v2`, consistent with the initial `40/40` `v1` run on separate seeds).

## Verification Receipts

| Check | Result |
|---|---|
| `HEAD` (`ARCHIVE-v2`) / `HEAD^` (`PIN-v2`) / `HEAD^^` (`ARCHIVE-v1`) | `ff7376887cd5926e0ab92367af8e8d0725502c98` / `4e1d1e3d9d6d5202c5053a5f9bf6cdcd01b5e0ec` / `1f5d1bdd43a7dd75a5c73f2d4d6fe8c63f901f78` |
| `git diff --name-status HEAD^ HEAD` | Exactly `4` added files in `results/geometry_of_number/large_emergent_2d_sheet/` |
| `PIN-v1` (`4d98aba8`) → `PIN-v2` (`4e1d1e3d`) diff | Deterministic ARPACK `v0` seed in Gate 3B `eigsh`, seed rotation (`500k` retired → `600k` unseen), repeat-determinism test, docs, and `git mv` preservation of all 4 `v1` blobs (identical to `1f5d1bdd`). Zero physics, threshold, or Lean changes. |
| `pre_run_bundle_sha256` (12 locked files) | `d5546eb202ce018042c9d9527abce8daebfee4d1a40976798a3ecd6441685f4c` (matches live & `summary.json`) |
| `summary.json` SHA-256 | `bde496e6e08cd7e8668bce2a6c2a33871ed3a70084e34b51066495ca7e6a6c87` |
| `per_world.jsonl` SHA-256 | `6f1477775c5e5ac022cb91ab9fd83dee58421628c5d4f0088b8ee792e261cc66` |
| `raw_arrays.npz` SHA-256 | `c609736155f8456de897301dad562423e0dd1cb982e0ea68ff1689b7ed344332` |
| `receipts.sha256` SHA-256 | `0af868c58bf2720c27cac5a2b18fa62ef1a64168085d8296876b4c4bb58f8d2b` |
| Lean 4 `check.py` (`-B -O` and `-B`) | `10` declarations verified, `0 sorry`, standard axioms only, receipt matches |
| Unit tests (`-B -O` and `-B`) | `6/6 OK` in both modes |
| Author bit-exact replay (`-B -O` / `-B`) | `4/4` files match SHA-256 (`118.33s` / `140.56s`) |
| Independent auditor bit-exact replay (`-B -O` / `-B`) | `4/4` files match SHA-256 (`143.32s` / `160.81s`; Python `3.11.2`, NumPy `2.3.5`, SciPy `1.17.0`) |
| Raw archive integrity | `77` rows, `77` arrays, `0` NaN/Inf, `77/77` row-to-array exact match, `81` unique seeds in `600_000..699_999` |
| Clean-room recomputation | **`40/40` checks, `10/10` invariants, `208` comparisons, `0` discrepancies** |
| Independent second simulator (`65/77` worlds, zero experiment imports) | G2 `<= 5e-5`, G3A `<= 3.1e-5`, G4B `<= 1.1e-4`, G4A `<= 0.62%` (`ell <= 32`) / `1.1–2.0%` (`ell = 64`), G3B `λ_1` `+1.8–6.0%` (time-stepper sensitivity, see `P2-6`) |

## Confirmatory Results: `v2` (`600k`, Bit-Exact) Alongside Preserved `v1` (`500k`)

| Metric | `v2` (`ff737688`, scored) | `v1` (`1f5d1bdd`, preserved) |
|---|---:|---:|
| Gate 2 `L = 256` (`65,536` sites) Schur relative drop (mean / min) | `0.99945` / `0.99911` | `0.99971` / `0.99949` |
| Gate 2 `L = 256` Schur / Rigid gain | `254.82×` | `254.90×` |
| Gate 2 `L = 256` 25-draw noisy AUROC (abs): Schur / Rigid / Fourier | `1.000` / `0.532` / `0.522` | `1.000` / `0.532` / `0.526` |
| Gate 2 `L = 256` 25-draw noisy AUROC (rel): Schur / Rigid / Fourier | `1.000` / `0.522` / `0.509` | `1.000` / `0.534` / `0.529` |
| Gate 3A `128×128` 3-level zoom, fixed absolute noise: Schur / Rigid / Fourier | `16/16` / `5/16` / `3/16` | `16/16` / `2/16` / `2/16` |
| Gate 3A `128×128` 3-level zoom, fixed relative noise: Schur / Rigid / Fourier | `16/16` / `1/16` / `1/16` | `16/16` / `0/16` / `0/16` |
| Gate 3A `128×128` 20-draw L1 hit rate (abs): Schur / Rigid / Fourier | `100.0%` / `10.0%` / `7.2%` | `100.0%` / `11.6%` / `10.0%` |
| Gate 3B `64×64` coarse Rigid / coarse Schur `λ_1` error ratio (zoomed parity) | `63,537×` (`7.89e-5` tie) | `32,657×` (`1.42e-4` tie) |
| Gate 4A `128×128` slit slope (Schur / Rigid) | `1.843` / `1.000` | `1.818` / `1.000` |
| Gate 4A dipole coeff `gain/ell` at `ell = 4, 8, 16, 32, 64` | `1.070, 0.923, 0.846, 0.766, 0.615` | `1.070, 0.923, 0.846, 0.725, 0.687` |
| Gate 4B Weyl collapse gain (interior scaled RMSE) | `428.3×` (`0.00048`) | `18.8×` (`0.0108`) |
| Gate 4B `L = 128` `α(u = 6)` / residual drop at `u = 6` | `0.00110` / `2.48%` | `0.00110` / `2.48%` |
| Gate 4B scrambled-layout collapse ratio / noisy L1 hit | `44.3×` / `9.4%` (`16W/0L`) | `48.1×` / `8.4%` (`16W/0L`) |

## Mandatory Audit Guardrails (`P2-1`–`P2-10`)

1. **`v2` is a second confirmatory run (`P2-1`):** `v1` (`1f5d1bdd`) had already passed `40/40` on `500k` seeds before `v2` (`ff737688`) ran on fresh `600k` seeds. Both runs are reported side by side; `PIN-v2` (`d5546eb2...`) had no separate pre-run review beyond R2's approval of `b4f2e646...`, and this post-run audit confirmed after the fact that the `v1 → v2` diff changed only `eigsh` `v0` determinism, seed rotation, repeat test, and `v1` preservation.
2. **Incident precision correction (`P2-2`):** The `v1` unseeded-`eigsh` replay drift was `4–26` ULPs across all `8` Gate 3B worlds (at `λ_1 ~ 1e-6`, `1 ULP ~ 2.1e-22..8.5e-22`, not `8.89e-21`); the other `69/77` worlds were bit-exact, and `summary.json` differed via the derived Gate 3B error means.
3. **Do not headline `428×` collapse gain alone (`P2-3`):** Based on `3` worlds per `L` and `3` chosen bare `α` points (exploratory bootstrap 95% CI `~26×–538×`; `v1` gave `18.8×`). Report as clearing the preregistered `4×` threshold in both runs (`18.8×` in `v1`, `428×` in `v2`).
4. **`π/4` dipole law is consistent with intermediate lengths, not a measured constant (`P2-4`):** `gain/ell` decreases steadily (`1.070 → 0.923 → 0.846 → 0.766 → 0.615`). At `ell = 64`, tearing is incomplete (mean `K/K* = 0.019`, individual bonds `10–24%` in the independent simulator, local slope drops to `1.68`) combined with finite-box effects (`0.735` for ideal cut at `L = 128`, `0.783` at `L = 256`).
5. **Gate 3A absolute-noise Rigid single-draw margin (`P2-5`):** Rigid scored `5/16` (`0.3125` vs `0.35` cap) on the single per-world draw (`0.6%` tail draw vs auditor's `400`-draw true rate `7.9%` for Rigid, `4.2%` for Fourier, and logged 20-draw L1 rate `10.0%`).
6. **Gate 3B framing (`P2-6`):** Per-world coarse ratios span `24,656×–191,774×` (`v2`) and `5,504×–478,734×` (`v1`) because `λ_1^(fine) → 0` inflates coarse Rigid's relative error; frame this as coarse Rigid missing the soft mode. Zoomed Rigid ties zoomed Schur at `7.886e-5`, and `λ_1` itself shifts `1.8–6.0%` across integrators — so `7.9e-5` is same-sheet reduction accuracy, not absolute ODE eigenvalue accuracy.
7. **Noise model & noise-free parity (`P2-7`):** The readout advantage applies under equal-amplitude readout noise added to each coarse tile/sheet readout (independent `5%` per-bond noise would leave Rigid at `SNR ~ 20` across all Gate 2 sizes). Without noise, `Living-Rigid` AND `Living-Fourier` both achieve `AUROC = 1.0` at every Gate 2 size (`32..256`) and `16/16` in Gate 3A (and picking the single weakest fine bond also locates `16/16` Gate 3A faults).
8. **No double-counting of evidence (`P2-8`):** Shared noise draws cancel in Gate 2's paired `noisy_abs_sep_*` Holm contrasts (residual `<= 4.4e-16`), so cite them as noise-free separation contrasts and cite the 25-draw AUROCs for noise robustness. Finite-slit end plaquettes carry flux `~1.5 < 2.6`, so Lean Theorem 2 covers every *interior* seam plaquette (every slit bond touches one) and gives instantaneous weakening of at least one edge rather than full tearing; `g1_thm2` verifies the implementation rather than providing independent empirical evidence.
9. **Gate 4B scope (`P2-9`):** Nonlocal shortcuts are fixed and added *after* the sheet evolves (not co-evolved); at `L = 128`, just `α ≈ 0.0011` (`0.11%`) drops the signal to `2.48%` (amplitude loss, not localization). The scrambled-hit metric targets the tile with the most scattered broken bonds rather than the original fault coordinates.
10. **General scope & reproducibility (`P2-10`):** Gauge flux `A` is specified in the lattice setup (so a direct fine-scale curl check locates the fault at `t = 0`), slits are quadrant-aligned, `28` queries count tile solves (Level 1 inspects all `16` tiles), frozen controls fail by design, Gate 2 has `6` worlds at `L = 256`, and bit-exact replay is verified for the tested Python `3.11.2` / NumPy `2.3.5` / SciPy `1.17.0` environment. Zero claims are made regarding integer factorization, expander guarantees, or the Riemann Hypothesis.
