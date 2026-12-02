# Pre-Run Adversarial Audit Trail — `EXP-NEXT-19 (CONV-025, v1.1.0)`

**Date:** 2026-12-02  
**Auditor:** Independent Cold Read-Only Adversarial Subagent (`EXP-NEXT-19 Cold Pre-Run Adversarial Auditor`)  
**Audited Scope:** `zero_nn/spontaneous_organogenesis.py` (`v0.14.0`), `tests/test_spontaneous_organogenesis.py`, `experiments/exp_next_19_spontaneous_organogenesis_and_scaling/PREREGISTRATION_EXP_NEXT_19_EXEC.md`, `experiments/exp_next_19_spontaneous_organogenesis_and_scaling/bench_exp_next_19_spontaneous_organogenesis.py`, and dry-run receipts (`v10`, `v11`).  
**Final Pre-Run Certification:** **`PASS (0 P0 / 0 P1 / 0 P2)`** (Round 2)

---

## Round 1 Verdict (`v1.0.0`): `FAIL (4 P0 / 5 P1 / 3 P2)`

### Round 1 Findings Summary
- **`P0-1`:** Hardcoded local-path/username strings inside `bench_exp_next_19` PII scrub check broke `tests/test_zero_nn_invariants.py::test_public_repo_zero_local_path_leaks`.
- **`P0-2`:** `H2b` reused `j_coup`-dependent `out_c` weights `w_meta` when scoring `j_perm` and `j_zero`, and `gamma_symp = 1.2` suppressed partner organs lowering $N_{\text{eff}}$.
- **`P0-3`:** `H1c` `vs_flat` depended on `familiarity_gate=True` at `80°` shock (open recall gave `flat = 0.9788`), and preregistration described 1-step associative recall on steps `12..35` as a `"36-step equivariant rollout"`.
- **`P0-4`:** `H3a` framed FIFO spare-recruitment / hub-overflow primacy lock (`M = 64 -> 1,024`) as `"deep-horizon resistance"`, and window `(240, 260)` straddled `M = 256`.
- **`P1-1`:** Float64 ULP false-fail risk on `mean(op_ari - 0.90) >= 0.05` when `mean(ARI) = 19/20 = 0.95`.
- **`P1-2`:** `H1c` 1-lit audit aggregated shocked Organ A (`0/48`) and unshocked B+S (`95/96`) together.
- **`P1-3`:** `H2c` lacked a non-resonant linear Hebbian baseline (`W_lin = C^T C`), and `gamma_symp = 1.2` caused mutual partner-organ suppression.
- **`P1-4`:** `H2a` `mixed_stream_null` lacked matched `55%` prototype recurrence (`36` mixed prototypes).
- **`P1-5`:** `--confirmatory` did not hard-enforce a clean git tree, and preregistration omitted `H2b`/`H2c` hyperparameters and `w_meta` formula.
- **`P2-1`:** `discover_spontaneous_organs` off-by-one `evals[:min(m, k_max)]` capped `k_hat` at `k_max - 1`.
- **`P2-2`:** Minor preregistration-vs-code `> +0.05` vs `>= +0.05` and `tests/test_reflexive_self_monitoring.py` file-list omission.
- **`P2-3`:** Dead vars `x_traj_parts`/`y_traj_parts`; `.sort` missing from AST ban & unit test set sync; unpaired query noise in `H3a`/`H3b`; ambient noise in unit-test `cue_a`; specialized-only (`purity > 0.85`) territory counts not logged.

---

## Round 2 Re-Verification Audit Report (`v1.1.0`): `PASS (0 P0 / 0 P1 / 0 P2)`

**Final Verdict: `PASS (0 P0 / 0 P1 / 0 P2)`**  
*(All `4 P0 / 5 P1 / 3 P2` Round 1 findings are cleanly remediated with zero regressions. Cleared for clean commit & blind 20-fold `--confirmatory` execution.)*

### Independent Verification Matrix (All 12 Round 1 Findings)

#### `P0` Blockers — All 4 Verified Closed
1. **`P0-1` (PII / Local-Path Leak & Repo Pytest) — VERIFIED CLOSED:**
   - `bench_exp_next_19_spontaneous_organogenesis.py:337-347, 1554` dynamically constructs 5 runtime PII needles via `_runtime_pii_needles()` with zero literal path/username/org tokens in tracked files.
   - Independent scan across all 5 `v1.1.0` artifacts (plus `v10` dry-run receipt): **`0` PII hits**.
   - Full repo test suite (`.venv/bin/pytest -q`): **`102 passed in 9.73s` (`0` failures)**, including `tests/test_zero_nn_invariants.py::test_public_repo_zero_local_path_leaks`.
2. **`P0-2` (`H2b` Circular `w_meta` & `gamma_symp` Suppression) — VERIFIED CLOSED:**
   - `bench_exp_next_19:848-861` and `tests/test_spontaneous_organogenesis.py:232-237` compute `w_meta` strictly independently of `j_coup` via `c0_resonant_stuart_landau_ode(k_spec @ comp_eps[e], None, n_steps=45, dt=0.06, g_drive=16.0, gamma_inh=0.15, mu_base=0.10)` and evaluate the identical `w_meta` across `j_coup`, `j_perm`, and `j_zero`.
   - `gamma_symp` updated to `0.20` (`zero_nn/spontaneous_organogenesis.py:655`, `bench_exp_next_19:123, 831, 834`), raising dry-run `reawaken_coupled` from `0.8466 -> 0.9511`.
   - `v11_dry_run.json` `H2b`: `coupled = 0.9446` vs `permuted_j = 0.4652` (`+0.4794 >> +0.20`) and `uncoupled = 0.4570` (`+0.4877 >> +0.35`).
3. **`P0-3` (`H1c` Gate-Handicap Asymmetry & Preregistration Wording) — VERIFIED CLOSED:**
   - `H1c` upgraded to severe `165°` Organ-A phase-inversion shock (`bench_exp_next_19:108`) with **open recall (`familiarity_gate=False`)** as primary confirmatory (`bench_exp_next_19:1267-1272`), giving `flat` zero threshold handicap (`24/24` `1-lit` per fold; `spontaneous = 0.9668`, `oracle = 0.9681`, `flat = 0.2640`, `static_pca = 0.3381`, `naive_axis = 0.2994`, `random_orth = 0.2988`; binding `mean_diff = +0.6287 >> +0.25`).
   - Live gated mode (`familiarity_gate=True`) logged alongside with read-only audit routing (`shocked_bank_idx` at `bench_exp_next_19:461-464`, verified zero effect on recall or scoring).
   - `PREREGISTRATION_EXP_NEXT_19_EXEC.md:49-54` accurately describes independent 1-step associative transition recall on steps `12..35` (no autoregressive rollout claim).
4. **`P0-4` (`H3a` Capacity Reframing, Non-Straddling Windows & Matched 75% Load) — VERIFIED CLOSED:**
   - `PREREGISTRATION_EXP_NEXT_19_EXEC.md:72-75` candidly reframes `H3a` as Correlated Episodic Capacity & Zero-`argmax` Resolution Scaling with explicit FIFO/hub-overflow primacy disclosure.
   - `SCALE_WINDOWS` (`[0,20)`, `[160,180)`, `[380,400)`, `[600,620)`) cleanly sit strictly inside each scale bracket (`<64`, `[64,256)`, `[256,512)`, `[512,640)`).
   - Matched `75%` utilization load diagnostic (`N = 0.75 * M`: `48, 192, 384, 768`; `40` distinct probes) verified in `v11_dry_run.json:867-892`: `mean_cos = 1.000`, `one_lit_rate = 1.000` at every scale through `M = 1,024` (`mean_in_use = 769.5`).

#### `P1` Serious Findings — All 5 Verified Closed
- **`P1-1` (ULP Margin Floor):** `bench_exp_next_19:1130` (`>= float(fl) - 1e-12`) independently tested on exact `mean(ARI) = 19/20 = 0.95` (`mean_diff = 0.049999999999999996`): `margin_pass=True`, `pass=True`.
- **`P1-2` (`H1c` 1-lit Breakdown):** Separated `h1c_gated_spontaneous_shocked_a` (`1/48` lit = `97.9%` shock quarantine) vs `h1c_gated_spontaneous_unshocked_bs` (`96/96` lit = `100%`) and `h1c_open_spontaneous_unshocked_bs` (`96/96` lit = `100%`).
- **`P1-3` (`H2c` Linear Hebbian Control & `gamma_symp = 0.20`):** `w_lin = comp_eps.T @ comp_eps` added as 3rd confirmatory `H2c` subtest (`vs_linear_hebbian >= +0.12`; dry-run `0.9511 vs 0.6751`, `diff = +0.2760`), with `"h2c_lin"` registered in `WILCOXON_KEYS`.
- **`P1-4` (`H2a` Matched-Recurrence Null):** `events_mixed` (`bench_exp_next_19:765-775`) matches `55%` recurrence across `36` isotropic prototypes (`0.03` jitter) + `45%` fresh $S^{23}$ points (`mixed_stream_null = 0.0881` vs `post_plasticity = 0.4833`, `diff = +0.3952 >> +0.25`).
- **`P1-5` (Clean-Git Guard & Prereg Spec):** Confirmed `run_battery(..., require_clean_git=True)` (`bench_exp_next_19:1155-1159, 1595`) immediately raises `RuntimeError` on a dirty tree without writing to disk; all `H2b`/`H2c` hyperparameters documented verbatim in `PREREGISTRATION_EXP_NEXT_19_EXEC.md:62-69`.

#### `P2` Polish Findings — All 3 Verified Closed
- **`P2-1`:** `upper_k = min(m, int(k_max) + 1)` fixed at `zero_nn/spontaneous_organogenesis.py:373` and unit-tested at `k_max=3` (`tests/test_spontaneous_organogenesis.py:154`).
- **`P2-2`:** `PREREGISTRATION:103` aligned to `>= +0.05` and `PREREGISTRATION:29` documents `tests/test_reflexive_self_monitoring.py`.
- **`P2-3`:** Dead vars removed; `"sort"` + full AST ban synced across `bench_exp_next_19:352` and `test_spontaneous_organogenesis.py:56-67`; paired query noise implemented in `H3a` (`paired_cues_3a`) & `H3b` (`paired_cues_3b`); unit-test `cue_a` noise confined to Organ A (`test_spontaneous_organogenesis.py:215-217`); `specialized_territory_counts` (`purity > 0.85`) logged in `organ_specialization_metrics` and `v11_dry_run.json:799-803`.

### Independent Regression & Integrity Checks (`v1.1.0`)
- **SHA-256 Locks:** All 3 locks in `exp_next_19_v11_dry_run.json` match files on disk (`d435_body_py: 26f57a19118b8d6a`, `spontaneous_organogenesis_py: abe4d76d69b80f96`, `preregistration_md: 6368993cf18a3487`).
- **Bit-Exact Multiprocessing Determinism:** Independent in-process execution of Fold 0 (`workers=1`) vs saved `workers=2` `exp_next_19_v11_dry_run.json` yielded **`0` bit-exact diffs** across all metrics and nested dicts.
- **Seed Hygiene:** `all_disjoint = True` (`0` overlap across `dry_run_v19` [283], `confirmatory_20fold_v19` [2,587], `EXP-NEXT-17` [8,636], `EXP-NEXT-18` [54,634]); `0` rogue seeds (`243` unique draws `<= 283` enumerated).
- **AST & Boundary Gates:** `0` AST zero-`argmax`/sort violations across 2,169 lines of `d435_body.py` + all 5 functions in `PHYSICAL_ZERO_ARGMAX_FUNCTIONS`; `0` ML imports; `0` diff on all 18 earlier `zero_nn` modules; `0` writes to `../foundation/`.
