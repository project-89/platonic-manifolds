# Experiment R-J2 Pre-Run Adversarial Review Ledger

**Reviewer:** Independent cross-provider Codex (`gpt-6.3-astra`, `reasoningEffort: high`, strictly read-only, zero confirmatory `201..999` model access).  
**Final Pre-Run Disposition:** **`APPROVED FOR PIN` — `0 P0 / 0 P1 / 0 P2`**  
**Approved `15`-File `pre_run_bundle_sha256`:** `bba92ca921fa5d0c39d380fe5097821400223f7db474fa91bd592cb8a9997171`  
**Formal Lean 4 Proof (`PlatonicPrimeMicroscope.lean`):** `70e81efa3963af933eb446555241b5ce4a9f3ec652d6ebfa7573b2f944f3d07b` (`12` declarations, `0 sorry`, standard axioms only, verified under `-B` and `-B -O`).

---

## Round-by-Round Audit Summary

1. **Round 1 (`REVISIONS REQUIRED` — `0 P0 / 4 P1 / 4 P2`):**
   - Candidate bundle SHA: `241f79e8877bf6b91b4cab1f1d1c256e4d18f153359c53a42fa79b7e8b40b06a`
   - Verified train/test isolation (`0.0` perturbation diff), living `CliffordCLR` ODE gradients/cost/RK2 (`0.24935`/`0.24940`), Lean 4 proofs (`12` theorems), and all `73` gate checks.
   - Raised 4 reachable scientific P1 findings:
     - **P1.1:** Replace ordinary Mann-Whitney U on dependent Gate 3 LOO centroid scores with exact full-recomputation label-permutation randomization (and randomization test for InfoNCE isolation).
     - **P1.2:** Add explicit pre-registered zero-signal rule so annihilated digit-by-digit Layer-0 residuals (`~1e-15`) yield exact `AUROC = 0.5, p = 1.0` instead of normalizing floating-point residue.
     - **P1.3:** Correct coprime-to-30 population to exact `212` (`122` primes, `90` composites = `5` squares + `85` non-square composites; `207` non-square), separate full-panel (`N = 799`) from coprime-to-30 endpoints, report exact linear ranks (`Q_dec = 37`, `Q_ext = 41`), log post-normalization confound projection, and scope claims strictly to structure surviving linear projection.
     - **P1.4:** Upgrade Gate 2 alignment tests to design-aware multi-shuffle Procrustes training-pairing permutations (`n_shuf = 9999`), explicitly register conditional item-level scope for sign tests/bootstrap CIs, upgrade Gate 4 AUROC bootstrap to mirror-pair-clustered resampling (`200` disjoint mirror pairs), and add `5` independent corruption-draw refitting replicates.
   - Addressed all 4 P2 disclosures (two-sided RK2 `[0.20, 0.30]` + full finiteness + `external_interventions == 0`, continuous `align_lie_auc` across all 4 arms, exact HuggingFace snapshot revision pins + deterministic manifest excluding wall-clock timestamps, complete raw arrays + fixed comments/terminology).

2. **Round 2 (`REVISIONS REQUIRED` — `0 P0 / 1 P1 / 2 P2`):**
   - Candidate bundle SHA: `6279d0dc0ccc005d343efb14822209f929ac686dbf571ba6059e094e4473b067`
   - Confirmed R1 P1.1 (2,000 Gaussian null trials: `1.00% / 5.30% / 10.25%` at nominal `1% / 5% / 10%`; 100 trials at `9999` perms KS `p = 0.97465`), P1.3, P1.4, P2.1, P2.2, and all `73` checks.
   - Caught one remaining numerical conditioning defect in `geometry.py:build_extended_basis`: an unscaled algebraically redundant `nf ** 2` column degraded SVD conditioning enough to raise last-digit Layer-0 relative residual to `1.875e-10` (above the `1e-10` threshold). Also noted P2.1 (complete digit-sequence suffix check in `extract.py`) and P2.2 (3 additional companion arrays in `run.py`).
   - Fixed by projecting `[d0*d1, d1*d2, d0*d2, log(n)]` orthogonal to `Q_dec`, column-normalizing before SVD, and re-orthogonalizing via QR (preserving exact rank `41`, `Q_ext^T Q_ext = I` to `5.44e-15`, `n^2` relative residual `4.10e-15`, and `1.79e-15` Layer-0 annihilation across widths `64`, `3584`, `4096`), plus both P2 cleanups and extended regression tests.

3. **Round 3 (`APPROVED FOR PIN` — `0 P0 / 0 P1 / 0 P2`):**
   - Verified bundle SHA `bba92ca921fa5d0c39d380fe5097821400223f7db474fa91bd592cb8a9997171` (`15/15` files).
   - Verified `Q_ext` rank `41`, orthogonality error `5.44e-15`, `n^2` residual `4.10e-15`, and exact `AUROC = 0.5000 / 0.5000`, `p = 1.0` across widths `64`, `3584`, `4096`.
   - Verified `10/10` offline regression tests (`-B -O`), `0`-byte tracked/staged diff, `0` path leaks, and zero confirmatory checkpoint access.
