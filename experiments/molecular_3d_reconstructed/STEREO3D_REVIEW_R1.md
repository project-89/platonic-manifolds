# M3D-22 (`stereo3d01`) — Pre-Run Independent Adversarial Audit (Round 1)

- **Reviewer:** Independent Astra (`codex` / `gpt-6.3-astra`, `reasoningEffort: xhigh`, strictly read-only, zero predictive evaluation)
- **Thread:** [Astra Pre-Run Independent Audit R1 for M3D-22 (stereo3d01)](t3-thread://v2/ca1e0d6c-caa5-40a8-bc9c-c907a214af4f/thread:delegated-task:command%3Amcp%3A5cbf27c3-0f43-4a2e-8f1a-d6ea8846b0eb%3Adelegate-task%3Am3d22-astra-prerun-r1-001)
- **Audited Receipts (Preserved Verbatim in `results/molecular_3d_reconstructed/stereo3d01/r1_superseded_outcome_blind/`):**
  - Commit 1: `c53ba9f873a1ec99c2efc719b526f6b76de49668`
  - Original outcome-blind `cohort_lock.json` SHA-256: `43277aaa87b3fc57b625a8fe50a2250a492f135bea8fb76cca9095e3afb7b3bc`
  - Original outcome-blind `cohort_bundle.npz` SHA-256: `e49700dd898ed3da6bb16bfaa12043a10a4fa754cfc2908c08b7df3e89b91bc1`
- **Round 1 Verdict:** **`NO-GO`** (`1 P0`, `4 P1`, `3 P2` — all outcome-blind)

---

## Summary of Findings & Required Fixes

### P0 — Confirmatory Validity Blocker
- **P0.1 — Incomplete Historical Exclusion Universe (Confirmed Crossings):**
  - `stereo3d_cohort.py` reconstructed `15,029` connectivity keys from M3D panels and tracked M2D JSONs, omitting the full `M2D L1–L9` historical exclusion loader (`125,652` keys + `78,068` historical scaffolds from `experiments/molecular_2d_cross_generalization/prepare.py`, including `results/molecular_2d_wording/panel/pairs.json`), multiring Murcko scaffolds of earlier M3D panels (`HIST_COHORT`, `B1`/`B2`, `HYDR_FREESOLV`, `HYDR_EXTERNAL`, `CONTRASTS_PANEL`, `C2`), and explicit connectivity/InChIKey-14 exclusions from development shards `shard_001..003, 043`.
  - Independent check against the full historical archive found **3 exact connectivity crossings** (`A_cal: OSCTXCOERRNGLW`, `B_test: VUXXHRUEGZWTPI`, `C_cal: QMYGFTJCQFEDST`), **227 selected pair rows sharing 210 distinct historical multiring scaffolds**, and **38 selected pair connectivity keys appearing in development shards**.
  - **Resolution:** Preserve the original R1 cohort receipts verbatim in `r1_superseded_outcome_blind/`, rebuild the comprehensive exclusion universe from `load_all_historical_exclusions` + all M3D structures + standardized parents + all multiring Murcko scaffolds + explicit development-shard (`001..003, 043`) connectivity keys, freeze its deterministic manifest (`exclusion_universe.json.gz`), and regenerate + reseal all 7 splits with zero crossings.

### P1 — Required Corrections Before Launch
- **P1.1 — G6 Accepts an Unfinished Shadow Trajectory:**
  - `integrate_living_richness_clr` could exit early on `shadow_initial_gradient` after hitting the artificial `1e-9` positivity cutoff during frozen-gradient exponential decay, leaving `shadow_traj` uncertified while G6 checked only `living_traj["certified"]`.
  - **Resolution:** Remove the artificial `1e-9` bisection floor for strictly positive `p > 0.0` (retaining exact positivity-preserving interior integration on the matched horizon `T = 128`), enforce `max_simplex_err <= 1e-12` on BOTH coarse (`256`) and refined (`512`) resolutions, and require BOTH `living_traj["certified"]` AND `shadow_traj["certified"]` in Gate `G6`.
- **P1.2 — GPU Zero-Dose Parity Mixes CPU & Device Paths + Unused `T - 1` Position in Cancellation Denominator:**
  - Baseline/oracle logits were scored on CPU while dose-grid curves were scored on CUDA, risking `~1e-5` BF16 reduction discrepancy > `1e-6` parity threshold. `_build_routed_field` also counted the unscored final token position `T - 1` in cancellation rates.
  - **Resolution:** Route baseline, familiar-oracle, and dose-grid curves through ONE shared on-device `batch_size = 60` scoring function (`_score_logits_on_device`), and restrict routed positions strictly to scored prediction tokens `t in [colon + 1 .. T - 2]` (`range(pb_len, min(t_end, T - 1))`).
- **P1.3 — Material Differences from Locked Commit 1 Spectral Specification:**
  - `Spec3D_BurgHeat` uses 76 features (vs 52 enumerated in Commit 1 prose); all three spectral arms apply symmetric degree normalization $D_A^{-1/2} K_A D_A^{-1/2}$; `cc_phalf_even3` omitted the finite-width `D = 256` spherical diagnostic; `static_eigh_even3` did not enforce rank adequacy; `direct_ridge_all5` omitted `Blind_2D_ap`/`Blind_2D_tt`.
  - **Resolution:** Implement the finite-width `D = 256` spherical Coherence Capital diagnostic, enforce `static_eigh_even3` rank adequacy, include `Blind_2D_ap`/`Blind_2D_tt` in `direct_ridge_all5`, and document the exact 76-feature enumeration and matched symmetric degree normalization in dated outcome-blind `STEREO3D_AMENDMENT_V1.md` prior to regeneration and Commit 2.
- **P1.4 — Post-Preregistration Mining Stopping Rule & Bridge-Free Thinning:**
  - `POOL_STOP_A_PAIRS` rose from `800` to `950` and sequential mutually `ECFP4 < 0.40` singleton selection thinned the candidate graph prior to final joint union-find.
  - **Resolution:** Explicitly specify the updated post-exclusion stopping rule, sequential bridge-free thinning/fill policy, candidate caps, and retained-graph component guarantee in `STEREO3D_AMENDMENT_V1.md` BEFORE regenerating the replacement cohort.

### P2 — Interpretation & Reproducibility Improvements (All Addressed)
- **Conformer diversity:** Compute and log near-duplicate conformer rates (`max |D3_a - D3_b| < 1e-4 Å`) and per-candidate attrition in `cohort_lock.json`.
- **Per-fold calibration scaling & component-blocked Rademacher sensitivity:** Recompute `feat_scale` strictly inside each calibration OOF training fold (mirrored in permutations), and report component-blocked Rademacher `p`-values alongside pair-level Rademacher in `G1`.
- **Secondary ring wording & suffix-only sensitivity:** Update secondary `RING_NEU`/`rg3` wording (`"saturated ring"` instead of `"saturated carbon ring"` / `"cycloalkane"` to match heterocyclic Cohort B rings; re-verify dual-tokenizer parity & 0 n-gram overlap), and record `suffix_mean_lp` (`k >= div_k`) alongside `full_mean_lp` and `first_div_lp` in `stereo3d_gpu.py` & `stereo3d_analyze.py`.

### Checks Passing Independently in R1
Lean 4 (`9/9`, `0 sorry`, standard axioms only), `test_stereo3d.py -B -O` (`9/9`), input manifest & shard SHA-256 provenance, internal 7-split disjointness (`max ECFP4 = 0.397059`), Cohort B ring ground truth (`1,440/1,440` conformers agreed with topology, `min |f| = 0.150326`), exact `0.0` `Blind_2D` / `E(3)` mirror / chiral oddness invariants, causal token indexing, dual-tokenizer parity & `97`-token generic atlas, synthetic BF16 Qwen2/OLMo2 hook compatibility, and statistical/Holm-6 arithmetic.
