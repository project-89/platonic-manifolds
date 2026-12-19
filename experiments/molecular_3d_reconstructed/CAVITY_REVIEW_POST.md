# M3D-21 (`cavity01`) — Post-Run Independent Scientific & Custody Audit Log

- **Auditor:** Independent cross-provider audit (Astra, `codex` / `gpt-6.3-astra`, `reasoningEffort: xhigh`, strictly read-only)
- **Commit Ancestry (local `platonic-manifolds/main`):**
  - Commit 1 (Preregistration): `3d663303ae704688fb9f9379a5fa7116be3bf1d8`
  - Commit 2 (R2-approved implementation): `6e7cbbb23749187997395d36c44b301900ca5a5f`
  - Commit 2b (Surgical rank-collapse handling): `a27229c9a84f9866ca267e67aff23ab040bbdb4e`
- **Confirmatory Run Receipts (`results/molecular_3d_reconstructed/cavity01/`):**
  - `pre_run_bundle_sha256` (Commit 2b): `a041f6dc3ebfd050c62a342d877a1ea55d2c5343c1d33d15cf748692d3f17e98`
  - `pre_run_bundle_sha256` (aborted Commit 2): `665fe173387acf8ff8e83ba4c14bccef34b4653f1575e0946cf13e30836741d5`
  - `CAVITY_PROTOCOL.md`: `66a5a4cde3b1d7f648a792a78f0c879cb54bbe537b4007e8c265cf67c4b4cdea`
  - `cavity_inputs.sha256`: `cbafd8129fe98c120dea972c52f6acb5611d36632ee1b7c5572deba8cfcaf8dc`
  - `lean/DrivenPauliLattice.lean`: `d5a24c6ae626fd05df1a4861dff9f554367d3cbc48ca312b6433af6a889bee86`
  - Exclusion universe (`3,751` keys): `4aa90bec3d61a7e732e58c100c7aa9870f7f44b300bb4fba04fab04a7325d238`
  - `receipts.sha256` manifest digest: `8afc9ccea7aa58a30bb809db715757f8c12eb10102421643373b86b45bf9dd58`
  - `summary.json` (`197,627` bytes): `fe1da7849ea9c8a622425363a91b5e86531f16ead82ea110f29cdbd9e359e4b3`
  - `comparison.html` (`28,433` bytes): `bb834391c03243125ea80f86ee0e9b0c5b7f1892ca0704d475c59dc110d71cc3`
- **Reverse-Order Byte-Exact Replay (`-B -O --verify --reverse`):** `PASS` (`4881.8s`, exact byte parity across all receipts; inherited execution evidence noted by auditor)
- **Post-Run Audit Verdict:** **`PASS WITH CAVEATS`** (`0 P0 · 0 P1 · Non-blocking reporting corrections required`)
- **Final Confirmatory Outcome:** **`0/5` Holm-5 gates passed** (`4 HONEST_NULL`, `1 INVALID`) — Evidence ceiling strictly **`PRELIMINARY / EXPLORATORY`**

---

## Independent Verification Summary

1. **Git Ancestry, Commit 2b Scope, & Custody:** Verified direct ancestry `3d663303` -> `6e7cbbb2` -> `a27229c9` on a clean tracked tree. Inspected the full Commit 2b diff (`4` files, `+32/-7` lines: `cavity_transfer.py`, `cavity_summary.py`, `cavity_view.py`, `test_cavity.py`), confirming protocol, input manifest, Lean companion, cohort seals, physics, and runner remained untouched. Independently rebuilt both pre-run bundles (`10` study files, `31` dependency files, `138` unique inputs), verified `25/25` direct manifest digests, `7/7` confirmatory artifact digests, `3,751` exclusion keys, `19/19` cohort seals, zero prohibited crossings, zero absolute workstation path leaks, and byte-identical parity of `d1_fixed.json`, `d1_secondaries.json`, and `d2_properties.json` against `results/molecular_3d_reconstructed/cavity01_aborted_d3_rank234/` (modulo `pre_run_bundle_sha256`).
2. **Statistical & Report Reconstruction:** Regenerated `summary.json` (`fe1da784...`) and `comparison.html` (`bb834391...`) byte-for-byte in memory from raw receipts. Independently reimplemented all `43` primary contrast slots (`42` estimable + `1` invalidated), reproducing all `4,199,958` sign flips, exceedance counts, one-sided p-values, Holm-5 decisions, molecule-level win/loss/tie counts, and `10,000`-resample bootstrap CIs (max effect discrepancy `3.55e-15`, max CI endpoint discrepancy `1.07e-14`), plus exact finite conditional sign-flip enumerations for all estimable D3 primary contrasts (e.g., `199/8192 = 0.024292` vs `cav_gamma_only`; `256/512 = 0.5` vs `cav_shadow`).
3. **Rank-Collapse & Numerical Certification:** Independently reconstructed the historical D3 sparse bath centered `499 x 256` chart and verified its locked numerical rank is `234` (`234`th squared singular value `2.851928e-11` > cutoff `1.631750e-11` > `235`th `1.299245e-11`; NumPy default tolerance gives `256`), confirming `H4` invalidation at `256`-D while reproducing `128`-D scores. Audited all `600` represented trajectories (`119/120` individually recorded certified + `1` honestly invalidated secondary `cav_shadow` on D1 `direct_reserved` fold 0 with `dx_inf = 2.0858e-6`, `dE = 6.8989e-6 > 1e-7` + `480` certified shams across `30` aggregates; zero initial switching discrepancy across all `19` inherited trajectories in both directions).
4. **Independent Execution Spot-Checks & Formal Proofs:** Under read-only `python -B -O`, reproduced all three fixed scalar live trajectories (`D1 dg`, `D1 mp`, `D2 state`), their refinement diagnostics, held-out predictions (`<= 5.04e-13` augmented-system readout error, `<= 4.16e-16` explicit deleted-row capital error), both cold-start switching curves, all `21` scorable D3 readout methods across Qwen, spelling-adjusted Qwen, and ZeroNN (`33,768` query ahead/tie counts exact; max cosine discrepancy `1.69e-14`), `5/5` unit tests, and direct Lean 4 compilation of all `9/9` theorems using only `[propext, Classical.choice, Quot.sound]`.
5. **Non-Blocking Code Notes (Preserved Unmodified):**
   - `cavity_summary.py:399`: `n_positive = 5` on H4 counts an exact molecule-weighted tie (`41/536` vs `41/536` for `pauli_e7c_frozen` vs `static_kridge_full_g1`) due to `+1.6653345369377348e-16` floating-point residual; scientifically the count is `4` strict improvements, `1` exact tie, `1` invalid comparison.
   - `cavity_view.py:194`: `comparison.html` omits `cav_live_direct` and `kta_static_direct` from the D3 scoreboard table; `summary.json` is authoritative for method counts and rankings.

---

## Required Verbatim Caveats (Preserved from Astra Post-Run Audit)

1. **Confirmatory status.** "M3D-21 passed 0/5 preregistered Holm-5 gates. H1, H2, H3 and H5 are honest nulls. H4 is invalid. Every adjusted gate p-value is 1.0. Individual raw contrasts and secondary analyses remain exploratory."
2. **Post-abort amendment.** "Commit 2b followed an aborted Commit 2 execution that had already completed D1 and D2. The amendment enabled graceful propagation of insufficient chart rank. All completed earlier receipts reproduce byte-for-byte after substitution of the bundle digest. No outcome, threshold, comparator or physical law was changed."
3. **Numerical rank.** "The shared sparse reference chart has numerical rank 234 under the locked Gram-eigenvalue tolerance. Both sparse arms are unavailable at 256 dimensions and evaluable at 128. H4 cannot receive confirmatory replication credit."
4. **Floating-point tie.** "The archived H4 positive-count field reports five positives because an exactly tied molecule-weighted comparison accumulated a floating-point residual of 1.6653345369377348e-16. E7c and static ridge g1 each retrieve 41/536. The scientifically correct count is four strict improvements, one tie and one invalid comparison. The verdict is unaffected."
5. **Ranking denominator.** "At 256 dimensions, the complete scoreboard contains 24 rows including the sham aggregate and privileged spelling control. Two sparse rows are unavailable. Among 21 scorable chemistry-based rows including the sham aggregate, live, mix-only and E7c LOO-CV charge tie at 43/536. Privileged spelling achieves 88.6194%."
6. **Report coverage.** "The HTML scoreboard omits the available live-direct and KTA-direct rows. The complete JSON scoreboard is authoritative for method counts and rankings."
7. **Reference diversity.** "D1 uses two connected structural components comprising 88 and 22 molecules. These contain nine distinct nonempty Murcko scaffolds and sixteen scaffold-empty molecules. Describing the reference set as exactly two scaffolds is inaccurate."
8. **Hydration provenance.** "The 218 indirect hydration records may share physical dependencies with melting through vapor pressure and solubility. The direct-plus-reserved sensitivity does not reproduce the fixed-split advantage over regularization controls. Its fold-zero shadow trajectory failed energy refinement and the pooled shadow comparison is unavailable."
9. **Switching attribution.** "Hydration-adapted frozen composition outperformed fresh melting adaptation numerically. Inherited gamma-only also outperformed full switching on the registered integrated melting endpoint. Reverse switching lost to shadow. The return trajectories did not exactly recover their original allocations. Seamless or reversible beneficial adaptation is unconfirmed."
10. **Reference-size explanation.** "The melting CV improvement relative to ridge is numerical and nonsignificant. CV changes reference size, composition and evaluation design together. Reference diversity and regularization dominance remain explanatory hypotheses."
11. **State-label scope.** "D2 labels are text-derived PubChem annotations rather than controlled-temperature phase measurements. Brier uses clipped predictions and equal-component weighting. Balanced accuracy is a separate secondary measure. Appearance-language targets were analyzed separately."
12. **Language robustness.** "The live advantage over frozen E7c reverses under equal-component weighting and ZeroNN. At 128 dimensions live ties gamma-only and ridge charge. Generic-scaffold sensitivity ties shadow. Spelling-adjusted Qwen falls to 2.4254%, below shadow at 2.7985%. The results do not establish language-independent chemical superiority."
13. **Inference limitations.** "Sign-flip inference assumes conditional component sign symmetry. The registered p-values use deterministic Monte Carlo sampling with a plus-one correction. D3 shares a 536-candidate gallery and has size-weighted effective component count 29.63036. The 465-query sensitivity retains that gallery. Five-fold sensitivities have overlapping reference sets and approximate inference."
14. **Mechanistic boundary.** "The cavity objective is exactly negative half normalized conditional leave-one-out multi-kernel ridge error with reference feature scales held fixed. Its ascent is non-concave and guarantees neither global optimality nor improved held-out retrieval. Observed channel movement establishes adaptive reorganization without establishing an independent benefit from full feedback."
15. **Numerical diagnostics.** "The archive contains 119 certified individually recorded trajectories, one invalid secondary shadow, and 480 certified shams represented through 30 aggregate records. Sham-level Euler and budget extrema are not independently recoverable from these aggregates. Shadow Euler diagnostics cover the initial and terminal gradient evaluations. The minimum-potential-step diagnostic is initialized at zero and therefore cannot report a strictly positive minimum."
16. **Evidence boundary.** "The cohorts are untouched relative to the specified M3D exclusion universe and reuse previously archived M2D panels and language representations. The formal results establish mathematical identities and conditional continuous-time properties. Empirical transfer and numerical implementation remain separate evidence claims."

---

## Disposition

**Accept the audited negative closure with all 16 caveats preserved verbatim.** Keep the archived `PRELIMINARY / EXPLORATORY` evidence tier, retain `results/molecular_3d_reconstructed/cavity01/` and `results/molecular_3d_reconstructed/cavity01_aborted_d3_rank234/` untouched, and close M3D-21 without further audit rounds.
