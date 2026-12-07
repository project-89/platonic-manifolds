# Round-3 Cold Independent Adversarial Scientific & Formal-Methods Audit (`zero_nn_eeg_manifold` v3, `2026-12-03`)

*Strictly read-only audit (zero files created, edited, or deleted; `git status` verified unchanged). Every check was verified independently from disk and via read-only execution: independent `lake env lean` kernel compilation inside `foundation/`, `shasum -a 256`, `python3 -B verify_receipts_and_invariants.py`, `python3 -B muse_studio/test_muse_engine_invariants.py`, line-by-line proof review of all 15 new Lean 4 v3 theorems, and direct programmatic cross-checks of raw `.json` receipts and `muse_engine.py` numerical behavior.*

---

## 1. Round-3 Verdict: **`PASS WITH MINOR CAVEATS`**

**Justification:**
- **ALL Round-2 P0 blockers and mandatory fixes are CLOSED:**
  1. **Opus R2 `P0-A`** (`warm_start_from_canonical` forced lock + fake `0.68` + `connect()` carry-over) is fixed in `muse_engine.py:559-578, 1309-1362` and verified by passing `test_muse_engine_invariants.py` (isolated in `tempfile.TemporaryDirectory()` from line 1, zero `sessions/` pollution).
  2. **Opus R2 `P0-B`** (Lean build reproducibility, warning/error/sorry receipt, `AGENTS.md §4` tier framing) is fixed via `lean_edges/verify_lean_edges.sh` + `LEAN_BUILD_AXIOM_RECEIPT.txt` + removal of non-canonical `"KERNEL-CHECKED (Companion Module)"` tier tags; **independently re-verified** via `cd foundation && lake env lean ../platonic-manifolds/experiments/zero_nn_eeg_manifold/lean_edges/FailureEdgeTheorems.lean` (`EXIT_CODE=0`, `0` warnings, `0` errors, `0 sorryAx`, all `35/35` theorems strictly in `[propext, Classical.choice, Quot.sound]`, SHA256 `65242d3ad367b172398f51afe7e2eb8444345aafddca12959656e710074f9e4e` exact match).
  3. **Neon R2 Mandatory Confound Fix** (`Pilot F3c` Step 4 `log1p(T)` duration confound) is closed: `np.log1p(T)` is stripped (`run_pilot_f3c:434-436`), scalar `dur_go` AUROC `0.9942` is disclosed explicitly, all 4 cells of the no-`logT` 2×2 are receipted (honestly flagging `4/33 = 12.1%` as a failed zero-leak gate), and the strictly duration-free `180`-bin (`3.6s < min 189`) causal prefix (`Block 5 = 0.9825`, `Block 6 = 0.8452`, pooled `0.7711`, `1/33` leaks, `33/47` unlocked) is receipted and reported verbatim.
  4. **All 15 new Lean 4 v3 theorems** (`1f–1k`, `2e–2g`, `3e–3g`, `5c–5d`, `6c`) are mathematically sound, non-vacuous, and a genuine leap in formal depth over v2.
- **Why `PASS WITH MINOR CAVEATS` rather than unconditional `PASS`:** Four concrete, verifiable **P1** issues remain that must be corrected before external/paper citation (none invalidate the Lean proofs or headline empirical conclusions, and all are fast surgical fixes):
  1. **P1-1 (Theorem-to-Code Mismatch on `1k` vs `muse_engine.py`):** `FailureEdgeTheorems.lean:663` and `FAILURE_EDGES:29` claim Theorem `1k` directly formalizes `muse_engine.py`'s CLR guard with a hard ceiling of `0.45825`. Direct execution of `muse_engine.py:1859-1867`'s update rule proves `class_share` reaches **`1.000` (`100%`)** during the `clr_updates < 6` warmup bypass and jumps to **`0.600` (`60.0%`)** in a single step from `0.44` even post-warmup!
  2. **P1-2 (Reproducibility Crash in `run_pilot_f3c_kunz_preregistered_causal.py:735-736`):** `main()` still indexes removed firewall keys (`"whole_block_zscore_unbalanced_theorem6b_failure"` and `"whole_block_zscore_balanced_prior"`), so running `run_pilot_f3c` end-to-end crashes with `KeyError` before writing `OUT_JSON`.
  3. **P1-3 (Markdown-vs-JSON Parity Slip in `FINDINGS:68-74`):** Six of seven **Raw `ρ`** entries in `FINDINGS` §2C (`D3E` Exp C table) disagree with `results_pilot_d3e_causal_norm_and_depth_control.json:1399-1514` in the 3rd–4th decimal place despite `FINDINGS:3`'s verbatim-traceability claim.
  4. **P1-4 (Physical/Code Fidelity & Live Safety Caveats):** `muse_engine.py:123` still cites `1d` (false for `W = C_rest^{-1/2}` on correlated EEG; we verified entrywise `max|f1 - f2| = 1.6068` vs `test_m11`'s `0.08` under realistic correlated rest + diagonal gain, while Frobenius norm matches to `0.0008` per `1f`); `1h`'s `P_perp` is rank-deficient (cannot be fed directly to `cfc Real.log`); `6c`'s variance-shrinkage direction (`p_cal = 0.5 → p_eval < 0.5`) is opposite to Kunz `chittychittybangbang`'s leak direction (`Block 6 p = 0.70 → Block 5 p = 0.475`); and `load_last_saved_session` + `index.html:398` still reuse old-session rest whitening and auto-start Blind Test without fresh same-session rest calibration.

---

## 2. Round-2 Blocker & Finding Closure Matrix

| Round-2 Item | Status | Independent Verification & Exact File / Line Evidence |
|---|---|---|
| **Opus `P0-A`:** `warm_start_from_canonical` lock bypass, fake `lopo_2afc=0.68`, stale `rest_*`, `connect()` carry-over | **CLOSED** | `muse_engine.py:1339-1362` clears `rest_eeg/rest_whiten/rest_feat_mean/iaf_hz`, sets `manifold_locked = False`, `lopo_2afc = 0.50`, `lopo_8way_total = 0`. `connect()` (`:560-574`) calls `disconnect()`, rotates `_autosave_id`, calls `_clear_calibration_buffers()`, clears `rest_*`. Verified by `test_muse_engine_invariants.py:69-92` (executed live, PASS). *(Residual P1-4: `load_last_saved_session` still reuses old session's rest whitening + auto-starts blind test via `index.html:398-400`.)* |
| **Opus `P0-B`:** Lean build reproducibility, no script/commit/warnings/errors, non-canonical tier label | **CLOSED** | `lean_edges/verify_lean_edges.sh:1-62` + `LEAN_BUILD_AXIOM_RECEIPT.txt:1-67` pin exact command, `FoundationCommit: 72740286da71621dde51ef7f86112c2b529a0358`, Lean `4.31.0-rc1`, SHA256 `65242d3ad367...`, `WarningCount: 0`, `ErrorCount: 0`, `SorryAxInAxioms: 0`, verbatim output. Independently re-compiled via `lake env lean` -> byte-for-byte identical, `EXIT_CODE=0`. Non-canonical `"KERNEL-CHECKED (Companion Module)"` label removed (`FAILURE_EDGES:9`); `FINDINGS:25-33` strictly uses canonical `AGENTS.md §4` tiers. *(Minor P2: `verify_lean_edges.sh:54` only checks `$SORRY_AX -eq 0` for `AllowedAxiomsOnly`, though `verify_receipts_and_invariants.py:63-66` validates every axiom token.)* |
| **Neon Mandatory Fix + Opus `P1-6`:** `F3c` Step 4 `log1p(T)` duration confound, missing 2×2 cell, zero-leak framing | **CLOSED** *(new P1-2 crash in `main()`)* | `run_pilot_f3c:434-436` strips trailing `np.log1p(T)` (verified at `run_pilot_f2:157` as the sole trailing duration element when `spatial_basis=None`). `results_pilot_f3c:494-637` records `dur_go` confound (`0.9942`), complete 4-cell no-`logT` 2×2 (`21/33`, `21/33`, `7/33`, `4/33`), and strictly duration-free `180`-bin (`3.6s < min 189`) prefix (`B5=0.9825, B6=0.8452, pooled=0.7711, 1/33 leaks, 33/47 unlocked`). Reported verbatim in `FINDINGS:18,29,118-125` (explicitly calling `4/33 = 12.1%` a failed zero-leak gate). **Regression:** `run_pilot_f3c:735-736` crashes in `main()` due to stale key names (P1-2). |
| **Opus `P1-1..P1-4` & Neon `P1-1, P1-5`:** `D3E` reporting gaps (omitted `norm_x`/`logit_lens_top1` partials, 2-model/12-test caveats, `all_tokens` + `λ<1` collapse, within-CHAT McNemar label, Llama `BOS_SINK_PRESERVED` bug) | **CLOSED** *(new P1-3 table rounding/value slip)* | `FINDINGS:15,30,40-76` now reports ALL 6 Exp C features (explicitly flagging `norm_x`/`logit_lens_top1` as `model_id` confounds, `theta_rem` as n.s. after 12-test Bonferroni, and 2-model autocorrelation), discloses `scale_scope="all_tokens"`, symmetric `λ<1` collapse, Qwen `4×` F1 drop `100%→48.6%`, `56` uncorrected McNemar tests, labels Exp B McNemar tests explicitly as **within-CHAT** (noting no RAW-vs-CHAT test), and discloses the Llama `BOS_SINK_PRESERVED` tokenizer bug (`:61`). **Slip:** Raw `ρ` column in `FINDINGS:68-74` differs from JSON `:1399-1514` in 6/7 rows (P1-3). *(Note: `run_pilot_d3e:303,371-373` code bug itself was disclosed rather than re-run.)* |
| **Opus `P1-5` & Neon `P1-2, P1-3`:** `F3c` unfair `"+14 pp"` Qwen QA2 win & `"Pre-Registered"` relabeling | **CLOSED** | `FINDINGS:17,28,116` explicitly retracts the 2-way superiority claim (citing uncalibrated `(A)` prior dropping clean `Oracle 95%→89%` and `PRIMARY 56.0%, p = 0.1356`) and re-labels `F4c`/`F3c` as **"Post-Audit Clean Re-Run (Locked Train-Only Protocol)"** noting reuse of R1 holdout sets (`:16-17,27-28,80,100`). |
| **Opus `P1` (`D3A`), `P1-10`, `P2` (`F2b`, `0.6271`):** `D3A` demotion, missing Ruxy `≤1w`, JSON `0.0` p-values, `F2b` raw vs blend | **CLOSED** | `FINDINGS:31` demotes `D3A` Part 2 to `PRELIMINARY / EXPLORATORY` with all 3 legacy caveats + full `ORACLE 20.6–41.2%` range; `:106-107` removes phantom `≤1w 44` (`not in is5_summary`); `:68-73` cites `0.0 in JSON` verbatim; `:116` fixes `p ≥ 0.6271`; `:117` separates `top_len_recall_raw = 49.15%` from `blend = 48.04%`. |
| **Neon `P1-4` & Opus `P2`:** `muse_studio` test isolation, future `t_cursor`, `R_live` assertion, `FAILURE_EDGES:16` prose | **CLOSED** | `test_muse_engine_invariants.py:57-226` wraps all engine tests in `tempfile.TemporaryDirectory()` from line 1 (verified zero new files written to `muse_studio/sessions/`), sets `t_base = time.time() - 180.0` (strictly past across all 12 pages), and asserts `res_corrupt["probs"] == res_ident["probs"]` (`:199`). `FAILURE_EDGES:16` now accurately distinguishes calibration `linspace` from blind-test `extract_segment_2s_subwindows` + reading vs imagery tasks. |
| **Opus `P1-11, P1-12` & Neon `Rule 6`:** Sequential lock alpha-spending, `load_last_saved_session` old rest reuse, constant `eyes_state`, `.md`-to-JSON automated gate | **PARTIALLY CLOSED** | `FAILURE_EDGES:17,74` transparently discloses sequential lock checking caveat; `connect()` now clears `blind_trials_log` and rotates `_autosave_id` (`muse_engine.py:569-570,824`). Remaining open items tracked under P1-4 / P2 below (`load_last_saved_session`, `eyes_state`, `verify_receipts_and_invariants.py` `.md` parser). |

---

## 3. Deep Mathematical & Formal-Methods Critique of the 15 New Lean 4 v3 Theorems

### Independent Build, Axiom, SHA256 & `AGENTS.md §4` Verification
- **Executed directly (read-only):**
  - `shasum -a 256 FailureEdgeTheorems.lean` → `65242d3ad367b172398f51afe7e2eb8444345aafddca12959656e710074f9e4e` (matches `LEAN_BUILD_AXIOM_RECEIPT.txt:7` and `FAILURE_EDGES:3` byte-for-byte).
  - `git -C foundation rev-parse HEAD` → `72740286da71621dde51ef7f86112c2b529a0358` (matches `LEAN_BUILD_AXIOM_RECEIPT.txt:4` and `FAILURE_EDGES:9`).
  - `cd foundation && ~/.elan/bin/lake env lean ../platonic-manifolds/experiments/zero_nn_eeg_manifold/lean_edges/FailureEdgeTheorems.lean` → **`EXIT_CODE=0`**, **`0` warnings**, **`0` errors**, **`0 sorryAx`**, all **`35/35`** `#print axioms` entries strictly subsets of `[propext, Classical.choice, Quot.sound]`, output byte-for-byte identical to `LEAN_BUILD_AXIOM_RECEIPT.txt:15-65`.
  - `python3 -B verify_receipts_and_invariants.py` → `[PASS] ALL RECEIPT & INVARIANT GATES PASSED!`
- **Framing compliance (`AGENTS.md §4`):** Honest. `FAILURE_EDGES:9` explicitly declines to claim `foundation/` CI-promoted `PROVEN (Lean 4)` while outside `foundation/`'s CI registry, and removes v2's invented tier label.
- **Script hardening nit (P2-1):** `verify_lean_edges.sh:54` computes `AllowedAxiomsOnly` solely from `[ "$SORRY_AX" -eq 0 ]` — it would falsely echo `true` if a custom non-`sorryAx` axiom (e.g. `axiom bogus : False` or `Lean.ofReduceBool`) were introduced. (`verify_receipts_and_invariants.py:63-66` does properly parse every axiom token and catches custom axioms, so the combined pipeline is safe, but the shell script itself should check axiom sets explicitly.)

---

### Theorem-by-Theorem Audit of All 15 New v3 Theorems

#### A. Edge 1 — Riemannian Symmetric Whitening & Rank-1 Berger Obstruction (`1f`, `1g`, `1h`)
1. **`1f` `symmetric_whitening_log_spd_orthogonal_invariance` (`FailureEdgeTheorems.lean:230-309`):**
   - **Verdict:** **Mathematically sound, non-vacuous, genuinely fixes R2's `1d` critique.**
   - **Proof audit:** From `hW_white : W * (A * Aᵀ) * Wᵀ = 1` and `mul_eq_one_comm`, proves `Q := W * A ∈ O(n)` (`Q * Qᵀ = 1 ∧ Qᵀ * Q = 1`) without redundant invertibility hypotheses; builds `U_Q : unitary (Matrix (Fin n) (Fin n) ℝ)` and uses Mathlib's actual `Unitary.conjStarAlgAut` + `StarAlgHomClass.map_cfc` to prove `cfc f (W (A C₁ Aᵀ) Wᵀ) = Q * cfc f C₁ * Qᵀ` and exact `frobSq` invariance.
   - **Subtle check (non-issue, worth noting):** Neither `PosDef` on `C₁, C₂` nor `ContinuousOn f` is assumed; `fun_prop` discharges `ContinuousOn f (spectrum ℝ C)` legitimately because `spectrum ℝ C` is finite (`DiscreteTopology`). Thus the theorem holds for *all* symmetric matrices and *all* `f : ℝ → ℝ`, specializing cleanly to the genuine Riemannian matrix logarithm `cfc Real.log` on SPD matrices. (Generalizing rest covariance `Σ_rest ≠ I` simply absorbs `Σ_rest^{1/2}` into `A` and whitens `C_i` by `Σ_rest^{-1/2}`.)
   - **Code/physics fidelity catch (P1-4a):** `_logm_spd_upper` (`eeg_zero_nn_physics.py:349-353`) DOES apply the exact `√2` off-diagonal weighting so `‖vec(M)‖₂² = frobSq(M)`! However, `muse_engine.py:123` still mis-cites Theorem `1d` (`W (A C Aᵀ) Wᵀ = C`). We tested `fit_rest_congruence` + `extract_hum_safe_logspd` on realistic correlated 4-ch rest EEG (`common 10 Hz alpha` + noise) under purely diagonal gain `A = diag(2.5, 0.7, 3.0, 1.4)`: **entrywise `max|f1 - f2| = 1.6068`** (20× above `test_m11`'s `0.08` tolerance!) because `(A C_rest A)^{-1/2} A C_rest^{1/2} = Q ≠ I` whenever `C_rest` is non-diagonal; meanwhile Frobenius norm `‖f1‖ = 7.6152` vs `‖f2‖ = 7.6160` (`Δ = 0.0008`) obeys `1f` to 4 significant digits! (`test_m11` only passed because its synthetic 4 channels had distinct frequencies `10.5..12.6 Hz`, making `C_rest` artificially nearly diagonal.) Furthermore, downstream `GoldilocksWhitener` (`muse_engine.py:1836`) divides by per-coordinate `std_`, which breaks `O(n)` equivariance.

2. **`1g` `rank1_berger_source_surge_log_spd_obstruction` (`FailureEdgeTheorems.lean:320-442`):**
   - **Verdict:** **Strongest Riemannian theorem in the file; mathematically exact, non-vacuous, genuinely models the Berger source-power surge.**
   - **Proof audit:** For unit `u` (`dotProduct u u = 1`, which automatically excludes `n = 0`) and `γ > 0`, proves exact eigenvalues `{1, 1 + γ}` via the annihilating polynomial `(M - 1)(M - (1 + γ)I) = 0` and `hM_herm.spectrum_real_eq_range_eigenvalues`, interpolates `Real.log` on `{1, 1 + γ}` by `t ↦ (log(1+γ)/γ)(t - 1)`, applies `cfc_congr/cfc_const_mul/cfc_sub/cfc_id'/cfc_const_one` to derive **`cfc Real.log (1 + γ • P_u) = Real.log (1 + γ) • P_u`** and **`frobSq (cfc Real.log M) = (Real.log (1 + γ))² > 0`**. Zero hidden assumptions or vacuity.
   - **Minor physical scope note:** Models perturbation around the whitened rest identity `I` (during an active cognitive state `C_task ≠ I` that does not commute with `u uᵀ`, `logm(C_task + γ u uᵀ) - logm(C_task)` involves non-commutative Fréchet/BCH coupling rather than pure `log(1+γ) P_u`, though the obstruction conclusion remains valid).

3. **`1h` `rank1_alpha_deflation_cancels_berger_surge` (`FailureEdgeTheorems.lean:447-475`):**
   - **Verdict:** **Algebraically exact, but has a crucial Riemannian caveat (P1-4b).**
   - **Critique:** Proves `P_perp * (1 + γ • P_u) * P_perpᵀ = P_perp` cleanly (`P_perp = 1 - u uᵀ`). **Subtle gap:** `P_perp` is **singular (rank `n - 1`)** with `0 ∈ spectrum ℝ P_perp`, so `P_perp (1 + γ P_u) P_perpᵀ` lies on the singular PSD boundary and **cannot be fed directly into `cfc Real.log` / `_logm_spd_upper`** without either projecting into an `(n - 1) × n` orthonormal complement basis `V_⊥` (`V_⊥ V_⊥ᵀ = I_{n-1}`) so the deflated covariance remains SPD, or adding ridge regularization on `span{u}`. Also `1h` is protocol guidance not yet implemented in `muse_engine.py`.

---

#### B. Edge 1 — Living-Mind CLR Absorbing Collapse vs. Class-Share Guard (`1i`, `1j`, `1k`)
4. **`1i` `clr_unconstrained_absorbing_collapse` (`FailureEdgeTheorems.lean:501-582`):**
   - **Verdict:** **Mathematically exact linear EMA recurrence.** Assumes `pred t = c_star` for all `t` (serves as the closed-form companion to `1j`, which removes that assumption).

5. **`1j` `clr_self_reinforcing_absorbing_basin` (`FailureEdgeTheorems.lean:594-660`):**
   - **Verdict:** **Genuine, non-circular inductive dynamical-systems theorem** (does NOT assume `pred t = c_star` for `t > 0`; proves permanent capture `∀ t, pred t = c_star` and monotonic margin growth to `‖u_drift‖²` strictly from any `t = 0` positive lead and greedy `argmax`).
   - **Modeling caveat:** Idealizes (i) noiseless constant input `u(t) ≡ u_drift`, and (ii) unnormalized prototypes with global `(1 - α)` decay across *all* classes `c`. In `muse_engine.py:1843-1866`, prototypes `P_eff` are anchored to `2.0 * P_prior` and unit-normalized, and non-selected classes `c ≠ pred_i` are NOT decayed!

6. **`1k` `clr_class_share_guard_prevents_capture` (`FailureEdgeTheorems.lean:671-725`):**
   - **Verdict:** **Mathematically sound for `clrGuardedWeightStep`, BUT FAILS THEOREM-TO-CODE FIDELITY AGAINST `muse_engine.py` (P1-1)!**
   - **Math audit:** Clean induction on the simplex (`∑ W 0 = 1`, `W 0 c ≤ τ + α(1 - τ)`) proving `W t c ≤ τ + α(1 - τ) < 1` and competitor mass `≥ (1 - α)(1 - τ) > 0` for all `t` and arbitrary adversarial `pred : ℕ → ι`. Non-vacuous for any `|ι| ≥ 3, τ = 0.45, α = 0.015`.
   - **Concrete P1-1 theorem-to-code mismatch (`FailureEdgeTheorems.lean:663`, `FAILURE_EDGES:29` vs `muse_engine.py:1302, 1859-1867`):** Both the Lean docstring and `FAILURE_EDGES:29` claim `1k` *"Directly formalizes `muse_engine.py`'s `class_share < τ` guard (`τ = 0.45, α = 0.015`) ... (`0.45825` in `muse_engine.py`)"*. In reality, `muse_engine.py:1859-1867`:
     1. Initializes `_W_clr_acc = np.zeros(n_sec)` (`tot_w = 0`, NOT on the simplex) and has a **6-update warmup bypass**: `balanced_ok = (self.clr_updates < 6) or (class_share < 0.45)`. Running `muse_engine.py`'s exact update on 6 consecutive predictions of class `0` yields **`class_share = 1.0000` (`100%`)** on steps 1–6 and **`0.0` competitor mass**!
     2. Decays ONLY `pred_i` (`_W_clr_acc[pred_i] = 0.985 * _W_clr_acc[pred_i] + w_b`) and adds variable `w_b = r_t * c12 * 0.45` (NOT `α = 0.015` on a unit simplex). Even *after* `clr_updates >= 6`, starting from `W = [0.44, 0.28, 0.28, 0.0]` (`class_share = 0.44 < 0.45`), a single gated step with `r_t = 0.95, c12 = 0.95` (`w_b = 0.4061`) jumps `class_share` to **`0.5999` (`60.0%`)**, violating `0.45825`!
     3. Also `1k` models only scalar weights `W t` without coupling to `Z t` or `_R_live`. Either update `muse_engine.py` to a true simplex-initialized guarded EMA without the `< 6` single-class bypass, OR retract the `"0.45825 in muse_engine.py"` claim and describe `1k` as an idealized simplex-EMA guard.

---

#### C. Edge 2 — Anti-Concentration Lower Bound & Two-Sided `Θ(√d_η)` Phase Transition (`2e`, `2f`, `2g`)
7. **`2e` `paley_zygmund_finite_prob` (`FailureEdgeTheorems.lean:837-903`):**
   - **Verdict:** **Textbook-clean, completely rigorous finite-probability Paley-Zygmund via Cauchy-Schwarz.** Zero flaws or hidden assumptions.

8. **`2f` `fourth_moment_fourwise_indep_sum` (`FailureEdgeTheorems.lean:911-1087`):**
   - **Verdict:** **Substantive, completely rigorous 4-index combinatorial moment expansion.**
   - **Proof audit:** Cleanly partitions `∑_{a,b,c,d} g a b c d` into `a = b = c = d` (`d_η` terms `≤ κ v²`) and the 3 disjoint pairing patterns (`3 d_η (d_η - 1)` terms `≤ v²`), handling `d_η = 0` cleanly (`:1070`) and deriving `(κ + 3)(d_η v)²` (`:1073-1087`). *(Tiny tightness note: weakening `d_η κ v²` to `d_η² κ v²` costs a harmless constant factor `(κ + 3)` vs `3 + κ/d_η`, while part (1) preserves the exact `d_η κ + 3 d_η(d_η - 1)` formula.)*

9. **`2g` `high_dim_knn_anticoncentration_lower_bound` (`FailureEdgeTheorems.lean:1099-1245`):**
   - **Verdict:** **Genuine, non-vacuous, physically faithful anti-concentration lower bound — cleanly completes the two-sided `Θ(√(d_η v))` phase transition with Theorem `2b`!**
   - **Satisfiability & edge-case check:** Explicitly satisfiable for all `d_η ≥ 1, v > 0, κ ≥ 1, θ ∈ [0, 1)` (e.g., `Ω = (Fin d_η → Bool)` uniform i.i.d. Rademacher `±√v`, bit-flip involution `σ`, `κ = 1`). Even the boundary `Δ_sq = 0` is handled cleanly without vacuity (`C ⊆ A ∪ B` gives `1 ≤ 2 P(S ≥ 0)`).
   - **kNN physical fidelity:** For `Z_r = (η_{i,r} - η_{j,r})² - (η_{i,r} - η_{k,r})²` with i.i.d. points `(i, j, k)` and 4-wise independent coordinates `r`, swapping `j ↔ k` defines the exact measure-preserving involution `σ` with `S(σ ω) = -S(ω)`, matching `2b`'s exact `Δ_sq` convention (`Δ² ≤ √(θ d_η v)` vs `P ≤ d_η v / Δ⁴`). `FAILURE_EDGES:38` honestly notes the 4-wise-uncorrelated symmetry caveat.

---

#### D. Edge 3 — `RMSNorm` Scale Invariance & Two-Sided Goldilocks Corridor (`3e`, `3f`, `3g`)
10. **`3e` `rmsnorm_pos_scale_invariant` (`FailureEdgeTheorems.lean:1450-1459`):**
    - **Verdict:** **Clean, exact zero-homogeneity** `rmsNorm d (λ • h) = rmsNorm d h` for all `λ > 0` (even handles `h = 0`).
    - **Minor real-transformer note:** Idealizes `RMSNorm` with `ε = 0` (real `Qwen3`/`Llama` use `√(‖h‖² + d ε)`; negligible at `λ ∈ [0.25, 4.0]` where `d ε ≪ (λ ‖h‖)²`, differing only in the strict `λ → 0⁺` limit).

11. **`3f` `prenorm_two_sided_asymptotic_collapse` (`FailureEdgeTheorems.lean:1470-1502`):**
    - **Verdict:** **Mathematically exact and genuinely resolves the R2 logical contradiction between `3d` and `Pilot D3E` Exp A.** By explicitly modeling the pre-norm residual block `h_next(λ) = λ • h + f(rmsNorm d (λ • h))`, scaling `h ↦ λ • h` with `δ_inj = 0` now genuinely produces BOTH the `λ → ∞` frozen-stream limit (`≤ 2‖w‖/(λ‖h‖)`) AND the `λ → 0⁺` context-overwrite limit (`≤ 2λ‖h‖/‖w‖`).

12. **`3g` `prenorm_goldilocks_norm_corridor` (`FailureEdgeTheorems.lean:1513-1534`):**
    - **Verdict:** **Sound, non-vacuous necessary two-sided corridor** `(δ_keep ‖w‖)/(2‖h‖) ≤ λ ≤ (2‖w‖)/(δ_write ‖h‖)` (non-empty for all `0 < δ_write, δ_keep ≤ 2`, e.g. `0.25 ≤ λ ≤ 4.0` when `‖w‖ = ‖h‖` and `δ = 0.5`).
    - **Scientific fidelity nuance:** While `3f–3g` cleanly explain the symmetric two-sided gain imbalance of a pre-norm `RMSNorm` block, notice that in `Pilot D3E` Exp A at `λ < 1` (`Llama L8 0.25×` and `Qwen L12 0.50×`), **verbatim readout remained high (`86.9%` / `94.4%` F1)** while only `DirectQA4` collapsed (`26%` / `38%`). Thus `λ < 1` did not completely overwrite `h` at the single-block level — selective multi-hop failure before verbatim readout depends on multi-layer/multi-token routing (and `all_tokens` scaling, honestly caveated at `FAILURE_EDGES:47`).

---

#### E. Edge 5 — Probabilistic `√(log |V|)` Hubness Ceiling (`5c`, `5d`)
13. **`5c` `indep_vocab_max_exceedance_lower_bound` (`FailureEdgeTheorems.lean:1737-1786`):**
    - **Verdict:** **Clean, sound, non-vacuous extreme-value complement bound** `P(∃ m < M, G_m ≥ μ) ≥ 1 - (1 - p₀)^M ≥ 1 - exp(-M p₀)` using `Real.add_one_le_exp (-p₀)` (valid for all `p₀ ≤ 1`).

14. **`5d` `vocab_log_hubness_failure_ceiling` (`FailureEdgeTheorems.lean:1798-1842`):**
    - **Verdict:** **Genuinely delivers Opus's requested probabilistic `√(log |V|)` hubness ceiling contrasting `5a`!**
    - **Audit & edge cases:** Sound and non-vacuous for all `M ≥ 1/c_tail` (vacuous only if `c_tail * M < 1`, where `log(c_tail M) < 0` makes `hsnr_low` unsatisfiable — irrelevant for vocabularies `|V| = 8,016 / 50,257`). Moreover, standard Gaussian tails genuinely satisfy the assumed lower bound `c_tail exp(-c_rate z²)` for all `z ≥ 0` (e.g., via Mills' ratio `1/(√(2π)(z+1)) ≥ (1/(2√(2π))) exp(-z²/2)` giving `c_tail ≈ 0.199, c_rate = 1.0`).
    - **Minor formal & geometric notes:** (i) Adding `hσ : 0 < σ` would be cleaner (Lean treats `μ/0 = 0`, harmless); (ii) in `D`-dimensional embedding lookup `G_m = ⟪η, w_m - w_true⟫`, all `M` distractors share the same `D`-dimensional noise vector `η`, so `M_eff` in `FAILURE_EDGES:61`'s caveat is further geometry-limited by `log M_eff ≲ D`.

---

#### F. Edge 6 — Full Block Z-Score Variance Shrinkage (`6c`)
15. **`6c` `block_full_zscore_variance_shrinkage_amplification` (`FailureEdgeTheorems.lean:1914-1971`):**
    - **Verdict:** **Algebraically sound for balanced-to-low-prior deployment (`p_cal = 1/2 → p_eval < 1/2`), with an important empirical direction mismatch against Kunz `chittychittybangbang` (P1-4c).**
    - **Math audit:** Cleanly uses `1/4 - p(1 - p) = (p - 1/2)² > 0` to prove `σ(p_eval) < σ(1/2)` and strict amplification of `(s_neg - m(p)) / σ(p)` whenever `s_neg > m(p_eval)` (upper-tail private trials near a positive threshold).
    - **Three honest caveats:**
      1. **Direction mismatch vs `Pilot F3c` Step 4:** In Kunz `chittychittybangbang` (`results_pilot_f3c:480-493`), **all leaks occur from Block 6 (`p_cal = 0.70`, `p(1-p) = 0.21`) → Block 5 (`p_eval = 0.475`, `p(1-p) = 0.2494`)**, where between-class variance *increases* by `+18.8%` rather than shrinks! (`6c` correctly models the realistic private-majority deployment regime `p_cal = 0.5 → p_eval < 0.5`, NOT the `0.70 → 0.475` Kunz direction.)
      2. **Equal-variance assumption & baked-in formula:** Assumes equal within-class variance `v₀` (if `v₁ ≠ v₀`, the variance maximizer shifts off `p = 1/2`), and defines `blockMixtureVar` directly by `v₀ + p(1-p)(μ₊ - μ₋)²` rather than deriving the law of total variance from a finite probability space.
      3. **Feature-level vs score-level z-scoring:** `run_pilot_f3c:371-374` z-scores raw 256-channel neural features before ridge projection rather than the scalar output `s`.

---

## 4. Remaining P0 / P1 / P2 Issues

### P0 Issues: **None (0)**

### P1 Issues (Fix Before External / Paper Citation)
1. **P1-1 — False Theorem-to-Code Claim on `1k` vs `muse_engine.py` (`FailureEdgeTheorems.lean:663`, `FAILURE_EDGES:29`, `muse_engine.py:1302, 1859-1867`):**
   - `muse_engine.py` starts at `_W_clr_acc = 0`, bypasses the guard for `clr_updates < 6` (hitting **`class_share = 1.000`** immediately on 1–6 same-class updates with `0.0` competitor mass), decays only `pred_i`, and adds `w_b = r_t * c12 * 0.45` (jumping `0.44 → 0.600` in one step even post-warmup) — directly refuting the claimed `0.45825 in muse_engine.py` ceiling. Either change `muse_engine.py` to match the guarded simplex EMA (and add a unit test!), or revise `FAILURE_EDGES:29` and `FailureEdgeTheorems.lean:663` to distinguish the idealized simplex guard from `muse_engine.py`'s current unnormalized heuristic.
2. **P1-2 — End-to-End `KeyError` Crash in `run_pilot_f3c_kunz_preregistered_causal.py:735-736`:**
   - `main()` loops over `("whole_block_zscore_unbalanced_theorem6b_failure", "whole_block_zscore_balanced_prior", ...)` which no longer exist in `eval_receipted_firewall()` (`:511-529`). Running the full script without `--recompute-firewall-only` crashes before writing `OUT_JSON`. Update lines 735–742 to iterate over the actual `no_logT_2x2_*` and `strictly_duration_free_*` keys.
3. **P1-3 — Raw Spearman `ρ` Mismatches in `FINDINGS:68-74` vs `results_pilot_d3e_causal_norm_and_depth_control.json:1399-1514`:**
   - Six of seven rows in `FINDINGS` §2C do not match the saved JSON verbatim:
     - `depth_frac`: `-0.7964 / -0.9388` vs JSON `-0.7958 / -0.9394`
     - `attn_rem_frac`: `+0.7908 / +0.9481` vs JSON `+0.7910 / +0.9483`
     - `theta_rem`: `+0.7763 / +0.9522` vs JSON `+0.7759 / +0.9517`
     - `kick_attn`: `+0.6484 / +0.8722` vs JSON `+0.6480 / +0.8724`
     - `logit_lens_top1`: `-0.6147 / -0.8639` vs JSON `-0.6154 / -0.8636`
     - `pr`: `+0.0257 (0.90460) / (0.53860)` vs JSON `+0.0258 (0.90457) / (0.53857)`
   - Re-sync `FINDINGS:68-74` to the JSON verbatim (and fix Qwen `L=24` `CHAT_TEMPLATE_INFRAME` `ReadoutF1` `0.6495` → `65.0%` or `64.95%` at `:30,60`).
4. **P1-4 — Physical/Code Fidelity Disclosures & `muse_studio` Same-Session Rest Guard:**
   - Update `muse_engine.py:123` docstring (replace Theorem `1d` with `1f` + polar rotation caveat) and strengthen `test_m11` to verify Frobenius norm invariance on correlated rest EEG (rather than relying on artificially diagonal distinct-frequency rest).
   - Add an explicit caveat to `FAILURE_EDGES:25` (`1h`) that `P_perp` is singular PSD and requires reduced-rank `(n-1) × n` projection `V_⊥` before `logm`, and to `FAILURE_EDGES:68` (`6c`) that Kunz `chittychittybangbang`'s leak direction is `p = 0.70 → 0.475` (variance increase) while `6c` applies to balanced-to-private-heavy (`0.5 → <0.5`) blocks.
   - In `muse_engine.py:1387-1393` & `index.html:395-401`, stop auto-starting a live Blind Test straight from `load_last_saved_session()` with an old session's `rest_whiten` without requiring a fresh same-session rest baseline (and make `eyes_state` user-selectable rather than hardcoded at `:377`).

### P2 Issues (Polish & Gate Hardening)
1. **`verify_lean_edges.sh:54`:** Validate parsed axiom tokens strictly against `{propext, Classical.choice, Quot.sound}` instead of checking only `$SORRY_AX -eq 0`.
2. **`run_pilot_f3c:526` & `results_pilot_f3c:615`:** Rename key `"strictly_duration_free_causal_prefix_300bins_6p0s"` to `"partial_duration_causal_prefix_300bins_6p0s"` (since `private_min_go_bins = 189 < 300`). Also have `recompute_qwen_qa_from_saved_oof()` (`:813-862`) log to `post_run_updates` and recompute `paired_cc50k_vs_qwen_l0_mcnemar`.
3. **`verify_receipts_and_invariants.py`:** Add automated Markdown-to-JSON numeric parity checks (would have caught `P1-3` automatically!).
4. **`muse_studio/` minor nits:** Add a monotonic counter or millisecond suffix to `_autosave_id` (`muse_engine.py:388,569`) so rapid reconnects within 1s cannot collide; align `load_last_saved_session` `K <= 8` (`:1410`) with live `target_k <= 10` (`:951`); align `start_rest_calibration` default `12.0s` (`:864`, `server.py:119`) with UI `20.0s` (`index.html:264,389`); wire `/api/blind_commit` in `index.html`.
5. **Lean minor hygiene:** Add `hσ : 0 < σ` to `5d` (`FailureEdgeTheorems.lean:1802`); note `ε = 0` idealization in `3e` and `log M_eff ≲ D` shared-noise geometry limit in `5d`; note `AGENTS.md:102` baseline pin (`e84238aae`) vs current local `foundation/` HEAD (`72740286da71...`).
