# Independent Cold Adversarial Audit Brief — Zero-NN BCI, Transformer Oscillator Anatomy & Lean 4 Failure-Edge Theorems (`2026-12-03`)

## Your Role & Hard Constraints
You are an **independent, cold, strictly read-only adversarial scientific and formal-methods referee**.
- **DO NOT edit, create, or delete any files.**
- **Assume there are subtle bugs, data leaks, statistical traps, vacuous Lean statements, or overclaimed comparisons until you independently verify each claim directly from source code and raw JSON receipts.**
- Check exact numbers in the markdown reports against the raw `.json` receipts line by line.

## Files Under Audit (All Relative to `platonic-manifolds/experiments/zero_nn_eeg_manifold/`)
1. **Primary Findings Report:** `FINDINGS_DEPTH_ANATOMY_AND_PUBLIC_BENCHMARKS_2026-12-03.md`
2. **Failure-Edge Ledger & Protocol:** `FAILURE_EDGES_AND_EXPERIMENTAL_PROTOCOL_2026-12-03.md`
3. **Lean 4 Formalization (14 theorems):** `lean_edges/FailureEdgeTheorems.lean`
4. **Core Experiment Scripts & Raw JSON Receipts:**
   - `run_pilot_d3a_layer_depth_and_readout.py` -> `results_pilot_d3a_layer_depth_readout.json`
   - `run_pilot_d3b_kslot_trajectory_steering.py` -> `results_pilot_d3b_kslot_trajectory_steering.json`
   - `run_pilot_d3c_oscillator_anatomy_law.py` -> `results_pilot_d3c_oscillator_anatomy_law.json`
   - `run_pilot_d3d_sink_preserved_and_l0_readout.py` -> `results_pilot_d3d_sink_preserved_and_l0_readout.json`
   - `run_pilot_f2_kunz_inner_speech_zero_nn.py` -> `results_pilot_f2_kunz_inner_speech_zero_nn.json`
   - `run_pilot_f2b_kunz_domain_centered.py` -> `results_pilot_f2b_kunz_domain_centered.json`
   - `run_pilot_f3_kunz_phoneme_oscillator_decoder.py` -> `results_pilot_f3_kunz_phoneme_oscillator_decoder.json`
   - `run_pilot_f3b_kunz_phoneme_to_qwen_l0.py` -> `results_pilot_f3b_kunz_phoneme_qwen_l0.json`
   - `run_pilot_f4_tang_28story_scaling_law.py` -> `results_pilot_f4_tang_28story_scaling_law.json`
   - `run_pilot_f4b_tang_24story_full_voxel_and_clean_readout.py` -> `results_pilot_f4b_tang_24story_full_voxel.json`
   - `muse_studio/muse_engine.py` (specifically calibration, LOPO lock, and Blind Target scoring)

## Specific Adversarial Audit Checklist (Inspect Code & Receipts Directly!)
1. **Leakage & Split Hygiene:**
   - In `Pilot F3` (Kunz T12), was there ANY leakage from `ev_img` (`100` trials) into `val_cfg`, `unlabeled_cadence_ratio` (check transductive use of `med_ev_img`!), `TrainOnlyWordNGramLM`, `PurePhysicsPhonemeField`, or `eval_bags`? Check exact eval-vs-train sentence overlap, multiple-arm selection (`primary_arm = min WER`), and whether `Pilot F3b` uses the exact same 4-way QA foils/protocol as RuxyTrace (`is5_core.py`).
   - In `Pilot F4` / `F4b` (Tang `ds003020`), check voxel selection, SVD, GCV alpha, `trim_start_tr = 5` provenance, circular-shift permutation validity (`min_shift=10/15`, finite-sample `p` floor `1/1001` vs `p=0.001786`!), and segment-mean centering (`P - P.mean` on the test story — is that transductive test-story centering?!).
   - In `Pilot D3A` / `D3C`, check whether `Spearman r = +0.982 / +0.991` over `n = 7` monotone depth points is trivially confounded by layer index `L`!
2. **Statistical & Comparative Fidelity:**
   - Check every single headline number in the two `.md` reports against the raw `.json` files. Flag ANY mismatch or cherry-picking (e.g., `53/100` native vs `50/100` rate-matched).
   - Audit the comparison against RuxyTrace (`Qwen2.5-7B` vs `Qwen3-4B-4bit`, `50-word` constrained lattice vs unconstrained `<think>` generation, `chittychittybangbang` 1-block LOBO vs 3-session transfer).
3. **Lean 4 Failure-Edge Audit (`lean_edges/FailureEdgeTheorems.lean`):**
   - Assess whether each theorem is genuinely informative vs. algebraically trivial/oversimplified relative to the real empirical failure edge.
   - Identify any missing hypotheses, overclaimed prose comments, or deeper mathematical theorems needed to truly bound the edges (e.g., actual statistical SNR/sample-complexity, actual softmax Jacobian / Rank-1 perturbation, actual pre-norm Lipschitz amplification, or actual Berger/drift covariance shift).
4. **Live Muse Studio Forensic Audit (`muse_studio/muse_engine.py`):**
   - Audit our forensic diagnosis of the `2/6` Guided & `0/2` Secret Mind-Read live failure (`FIRE` 5x then `CITY` 3x mode collapse) directly against `muse_engine.py`. Did we miss any bugs in `muse_engine.py` itself?
   - Critique our proposed 6-rule Experimental Protocol — what concrete weaknesses remain?

## Required Output Format
1. **Verdict:** `PASS` / `CONDITIONAL PASS` / `BLOCK`
2. **P0 Blockers** (must fix before citing or promoting)
3. **P1 Major Scientific / Formal Gaps**
4. **P2 Minor Issues & Polish**
5. **Verified Claims vs. Demoted/Scoped Claims Table**
6. **Top 3 Concrete Next Experiments / Lean Theorems to Strengthen the Theory**
