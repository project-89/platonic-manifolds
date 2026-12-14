# Prospective Preregistration — ZeroNN v17: Hypothesis-Directed Internal Sensing Instrument

- **Track / Version:** `v17` — Hypothesis-Directed Internal Sensing (`zero_nn/hypothesis_directed_sensor.py`, handoff instrument for Core Track D3)
- **Epistemic Tier:** `PRELIMINARY / EXPLORATORY` (prospective empirical evaluation of Lean-grounded external-sensing geometry; not a deductive proof of runtime conformance)
- **Core Philosophy:** *No AI, No Neural Networks — All Physics, Math & Geometry — Always a Living Lattice ($\dot{K} \neq 0, \dot{A} \neq 0$).*
- **Formal Grounding (Lean 4 references in `wt-organism-bridge/lean/`):**
  - `AnchorRecovery.lean`: direct single-step tangent inverse and `anchor_stability` bound.
  - `ProbeSeparation.lean`: `probe_no_decision`, `probe_resolution_iff`, `probe_contrast_error`, `probe_illuminated_separation`, and `probe_resolution_witness`.
  - `ChiralSurvival.lean`: `chiral_skew`, `chiral_covariant` ($O(D)$ + improper reflection $\det(Q) = -1$ + site-permutation covariance), and `chiral_field_margin`.

---

## 1. Scientific Question & Resting-Consolidation Mechanism

When a living coupled-oscillator lattice ($\dot{K} \neq 0, \dot{A} \neq 0$) consolidates a sensory episode and settles toward quiet rest ($q = 0$, `settle_steps = 40`), its endogenous quiet drift $z_{\mathrm{quiet}}(\Delta t) - z_{\mathrm{pre}}$ shrinks toward equilibrium (`ProbeSeparation.lean:162`, *"resting sites with identical quiet displacement"*). Two competing consolidated memories $(i, j)$ therefore become difficult or worst-case impossible to separate by quiet observation alone, even though their living internal couplings $(K, A)$ and anchored geometry remain deeply distinct.

`v17` tests whether **hypothesis-directed internal sensing** — selecting the single most informative internal perturbation $q^*$ **strictly from cached external pre-onset responses with ZERO private-state (`Z, K, A, P_hist`) ranking and `0`-bit parent mutation**:

$$q^* = \arg\max_{q \in \mathcal{Q}} \Big( \|R_i(q) - R_j(q)\|_F - \epsilon_i(q) - \epsilon_j(q) \Big)$$

beats **both** matched-budget quiet observation and matched-budget non-adaptive uniform active probing across fresh disjoint worlds, cuts active sensing cost by **`13.5×`** relative to a full 26-probe sweep at identical propagation depth (`8` vs `108` clone steps at `probe_steps = 4`; `2` vs `27` at `probe_steps = 1`), harnesses short multi-step living coupling propagation (`probe_steps = 4`) to amplify external signal through $K_{\mathrm{eff}} + \lambda_a A_{\mathrm{eff}}$ without increasing observation noise $\sigma$, and preserves exact $O(D)$ + improper-reflection ($\det = -1$) covariance alongside direct verification of all three Lean 4 bounds.

### Strict Non-Cheating, Observability & Uncertainty Semantics Contract
1. **Zero private-state ranking:** `select_hypothesis_directed_probes` accepts only external `CachedHypothesisProfile` objects (never a sensor instance or private `Z, K, A, P_hist`).
2. **Strict distinction between empirical Gaussian RMS scales and deterministic Lean error balls:**
   - **Families 1, 1b, and 2 (unbounded Gaussian observation noise):** Independent Gaussian noise is applied to **both** cached profile capture and live test observations using independent per-regime RNG namespaces (and fresh OS-entropy default RNGs when `noise_rng=None`). Profile radii default to the **empirical combined cache-to-test RMS discrepancy scale** $\epsilon = \sqrt{2 N D (\sigma_{\mathrm{cache}}^2 + \sigma_{\mathrm{test}}^2)}$ (`radius_semantics="gaussian_rms_empirical_scale"`). Because Gaussian noise has unbounded support, these radii guide **noise-aware empirical probe ranking**, NOT deterministic worst-case Lean ball certification. Primary outcomes in Families 1–2 are empirical nearest-distance accuracies.
   - **Family 3 (`H6`, deterministic bounded-error Lean audit):** Exercises `ProbeSeparation.lean` directly using explicit deterministic bounded-error balls (`radius_semantics="deterministic_bounded_error"`, $\|e\|_F \le r$ / $\epsilon$) across admissible positive quiet-ambiguous cases, worst-case quiet-midpoint `probe_no_decision` witnesses, exact contact-boundary negative cases ($\epsilon_i + \epsilon_j = \|R_i(q^*) - R_j(q^*)\|_F$), and the ideal single-site tangent inequality (`probe_illuminated_separation`, reported distinctly from nonlinear finite-step contrast evolution). Numerical boundary guards use conservative IEEE-754 tolerance `_EPS = 1e-12`.
3. **Truly frozen static controls (`living_k=False, living_a=False`) & matched `P_hist`:** Static baseline twins use `LivingSensorConfig(living_k=False, living_a=False)` while keeping identical `P_hist` and sensory fast/slow trace evolution during formation — ensuring `||ΔK||_F == 0.0` and `||ΔA||_F == 0.0` throughout formation, consolidation, cache capture, AND live 4-step probing. A separate diagnostic ablation (`chiral_off`: `living_k=True, living_a=False`) is also recorded in Families 1 and 2 to decompose symmetric-$K$ vs chiral-$A$ contributions honestly.
4. **Equal-multiplicity temporal reversal (`Family 1`):** Competing localized histories share identical `prefix`, identical trailing `bridge`, and exact equal-multiplicity reversed localized blocks (`[u, u, u, v, v, v]` vs `[v, v, v, u, u, u]`, `3u + 3v` each, giving `||P_hist_i - P_hist_j||_F <= 1e-13`). The physical shuffled-history null keeps `prefix` and `bridge` bit-exact and permutes **only** the 6-item middle block (`3u + 3v`).

---

## 2. Disjoint Splits, Seed Bands & Corpus Custody

All `v17` seeds and prose sentences are programmatically verified to have **zero overlap** with both locked `v15` (`{1000..2201, 73100..74315}`) and locked `v16` (`{860100..863015}`), AND **zero sentence overlap** between `v17` dry-run and confirmatory evaluation/bridge/OOV pools:

| Family | Mode | Seeds | Worlds | Trials per Condition | Description |
|---|---|---|---:|---:|---|
| Family 1 | Dry-run | `970100..970101` | 2 | 4 | Consolidated equal-count localized temporal-reversal pairs (`3u+3v`, `sp=6, settle=40`) + Family 1b heteroscedastic audit |
| Family 1 | Confirmatory | `971000..971023` | 24 | 48 | Consolidated equal-count localized temporal-reversal pairs (`clean`, `sym_8e3`, `online_25e3`) + Family 1b heteroscedastic audit |
| Family 2 | Dry-run | `970200..970201` | 2 | 8 | Brand-new consolidated 4-visit prose using dedicated `V17_DRY_*` eval & bridge passages (`sp=2, settle=40`) |
| Family 2 | Confirmatory | `972000..972019` | 20 | 80 | Consolidated 4-visit prose using dedicated `V17_CONF_*` eval & bridge passages (`clean`, `sym_10e3`, `online_55e3`) |
| Family 3 | Dry-run | `970300..970301` | 2 | 2 | Exact $O(D)$ + Haar reflection covariance, dedicated `V17_DRY_OOV` abstention & nonvacuous triple Lean 4 bounds |
| Family 3 | Confirmatory | `973000..973015` | 16 | 16 | Exact $O(D)$ + Haar reflection covariance, dedicated `V17_CONF_OOV` abstention & nonvacuous triple Lean 4 bounds |

### Brand-New Disjoint Prose Corpus (`v17`)
- **4 In-Distribution Domains:** `optics`, `ceramics`, `forestry`, `metallurgy` (`16` training docs each, pure `t = 5` spectral diffusion geometry in `D = 12`, zero neural embeddings; `2` dedicated dry eval sentences + `4` dedicated confirmatory eval sentences per domain).
- **Neutral Shared Bridge (`chronicle`):** `2` dedicated dry bridges + `4` dedicated confirmatory bridges (appended identically to all 4 competing visit orders per world, followed by `settle_steps = 40` resting consolidation).
- **Orthogonal Unseen OOV Domain (`heraldry`):** `2` dedicated dry OOV sentences + `4` dedicated confirmatory OOV sentences (mapped strictly onto orthogonal axis `D - 1`, `max_oov_train_cosine == 0.0`).
- **Programmatic Custody Check:** `0` sentence overlap across `dry_eval ∩ conf_eval`, `dry_bridge ∩ conf_bridge`, `dry_oov ∩ conf_oov`, `train`, `v15`, and `v16`.

---

## 3. Pre-Registered Confirmatory Hypotheses (`H1–H6`)

Statistical contrasts use **exact two-sided paired Wilcoxon signed-rank tests** across world-level paired accuracy differences (pure Python/NumPy DP, zero `scipy`), corrected simultaneously across all `12` primary confirmatory contrasts (`C01–C12`) via **Holm–Bonferroni** at family-wise $\alpha_{\mathrm{Holm}} = 0.01$. In `--dry-run` mode, confirmatory statistical hypotheses and Holm checks report `"NOT_EVALUATED"`.

### `H1` — Consolidated Localized Ambiguity: Directed $q^*$ Beats Matched-Budget Quiet & Uniform Probing
On Family 1 (`24` worlds, `48` binary trials per condition; `directed_b1_m4` = `8` clone steps = `13.5×` cheaper than 108-step full `m = 4`):
1. **Symmetric equal noise (`sym_8e3`, $\sigma_c = \sigma_t = 8\times 10^{-3}$):** `directed_b1_m4` achieves accuracy $\ge 0.85$ and strictly outperforms matched-budget `quiet_matched_8steps` (`C01`, $p_{\mathrm{Holm}} < 0.01$) AND matched-budget `uniform_matched_b1_m4` (`C02`, $p_{\mathrm{Holm}} < 0.01$).
2. **High-noise online sensing (`online_25e3`, $\sigma_c = 2\times 10^{-3}, \sigma_t = 2.5\times 10^{-2}$):** `directed_b1_m4` achieves accuracy $\ge 0.85$ and strictly outperforms matched-budget `quiet_matched_8steps` (`C03`, $p_{\mathrm{Holm}} < 0.01$) AND matched-budget `uniform_matched_b1_m4` (`C04`, $p_{\mathrm{Holm}} < 0.01$).

### `H2` — Heteroscedastic Noise-Aware Net-Margin Selection (`- eps_i - eps_j` Causal Verification)
On Family 1b (`24` worlds at `online_25e3`, `m = 4`, where the highest-raw-gap probe $q_{\mathrm{raw}}$ is corrupted by heavy channel noise $\sigma_{\mathrm{corrupt}} = 0.20$ with matched combined cache+test empirical RMS uncertainty radius):
- Noise-aware net-margin $q^*$ achieves accuracy $\ge 0.80$ and strictly beats naive raw-gap selection ($\arg\max_q \|R_i(q) - R_j(q)\|_F$) with mean accuracy gain $\ge +0.20$ (`C05`, $p_{\mathrm{Holm}} < 0.01$).

### `H3` — Living Coupling Consolidation ($\dot{K} \neq 0, \dot{A} \neq 0$) & Equal-Count Temporal-Order Causality
On Family 1 (`24` worlds at `online_25e3`, `m = 4`, with verified `||P_hist_i - P_hist_j||_F <= 1e-13` and `||ΔK||_F == ||ΔA||_F == 0.0` on frozen static twins):
- Living `directed_b1_m4` strictly outperforms matched-budget truly frozen `static_dK0_directed_b1_m4` (`living_k=False, living_a=False`, `C06`, $p_{\mathrm{Holm}} < 0.01$) AND strictly outperforms the middle-only physical `shuffled_history_null_b1_m4` (`C07`, $p_{\mathrm{Holm}} < 0.01$, shuffled null mean accuracy $\le 0.65$). The isolated `chiral_off` (`living_k=True, living_a=False`) diagnostic is reported alongside on equal footing.

### `H4` — Consolidated 4-Visit Disjoint Prose: Directed Disambiguation & Multi-Step Living Coupling Propagation
On Family 2 (`20` worlds × 4 visit orders = `80` trials per condition, using dedicated `V17_CONF_*` passages):
- **Symmetric equal noise (`sym_10e3`, $\sigma_c = \sigma_t = 1.0\times 10^{-2}$):**
  - On pairwise competing prose disambiguation `(true_visit, closest_quiet_rival)`: `pair_directed_b1_m4` (`8` steps) strictly outperforms matched-budget `pair_quiet_matched_8steps` (`C08`, $p_{\mathrm{Holm}} < 0.01$), truly frozen `pair_static_dK0_directed_b1_m4` (`C09`, $p_{\mathrm{Holm}} < 0.01$), and physical `pair_permuted_prose_null_m4` (`C10`, $p_{\mathrm{Holm}} < 0.01$).
  - On end-to-end 4-way bank selection (`select_and_disambiguate_from_bank`): `shortlist_plus_directed_b1_m4` (`9` steps) strictly outperforms `quiet_shortlist_only` (`1` step, `C11`, $p_{\mathrm{Holm}} < 0.01$).
- **High-noise online sensing (`online_55e3`, $\sigma_c = 2\times 10^{-3}, \sigma_t = 5.5\times 10^{-2}$):**
  - On pairwise competing prose disambiguation: `pair_directed_b1_m4` strictly outperforms matched-budget non-adaptive `pair_uniform_matched_b1_m4` (`C12`, $p_{\mathrm{Holm}} < 0.01$).
- Note on attribution: A positive `H4` establishes directed discrimination under living multi-step coupling propagation (`living_k=True, living_a=True`), not isolated chiral attribution by itself; the `pair_chiral_off_directed_b1_m4` (`living_k=True, living_a=False`) diagnostic, `shortlist_plus_quiet_matched_9steps`, `quiet_top2_recall`, `shortlist_plus_directed_b1_m1`, and `full_27step_active_m1_reference` are all reported on equal footing.

### `H5` — Exact $O(D)$ + Improper-Reflection Covariance, Zero Private State, Zero Mutation & Fail-Closed OOV Abstention
On Family 3 (`16/16` worlds):
- `100%` exact covariance ($\le 10^{-12}$) under both full Haar proper rotations ($\det = +1$) and full Haar improper reflections ($\det = -1$) for `select_hypothesis_directed_probes` and `disambiguate_hypotheses_directed`.
- `100%` exact crossed-frame transport ($\le 10^{-12}$) via `align_profile_via_calibration_axes`.
- `0`-bit parent state mutation across all sensor reads (`state_digest()` invariant on `16/16` worlds).
- `100%` fail-closed `UNCERTIFIED_PROBE_MARGIN` abstention (`simulated_steps == 0`) when radii reach or exceed the contact boundary, and `100%` `OUTSIDE_BOTH_CERTIFIED_BALLS` abstention on unseen OOV `heraldry` sensors under `require_ball_membership=True`.

### `H6` — Nonvacuous Triple Lean 4 Bounds Audit (`AnchorRecovery`, `ProbeSeparation`, `ChiralSurvival`)
On Family 3 (`16/16` worlds):
- `100%` satisfaction (`max_violation == 0.0`) across every world for:
  1. `AnchorRecovery.lean`: `verify_anchor_recovery_lean_bound` across all eligible illuminated pairs (`max_violation == 0.0`).
  2. `ProbeSeparation.lean`: nonvacuous deterministic bounded-error audit on every world exercising: (a) admissible positive quiet-ambiguous `ProbeResolves` (`quiet_overlap == True`, `active_margin == True`, `probe_resolves_evaluated == True`, worst-case quiet midpoint inside both quiet balls witnessing `probe_no_decision`, and bounded active perturbations certifying `100%` binary recovery), (b) exact contact-boundary negative case (`probe_resolves_evaluated == False` + `UNCERTIFIED_PROBE_MARGIN`), and (c) ideal single-site tangent inequality (`probe_illuminated_separation`, `ideal_tangent_max_violation == 0.0`, reported separately from finite-step contrast evolution).
  3. `ChiralSurvival.lean`: `verify_chiral_survival_lean_bounds` (`chiral_skew <= 1e-15`, `chiral_covariant <= 1e-12` under Haar improper reflection + site permutation, `chiral_field_margin` `max_violation == 0.0`, and margin preservation on all positive-margin sites).

---

## 4. Provenance, Minimal Validation & Execution Protocol

1. **Commit #1 (Pre-run lock):** Commit `zero_nn/hypothesis_directed_sensor.py`, `tests/test_hypothesis_directed_sensor.py`, this preregistration, `exp_hypothesis_directed_v17.py`, and verbatim R1–R2 Astra audit archives on local branch `research/living-zeronn` (clean `HEAD`, zero local path leaks).
2. **Locked Confirmatory Run:** Execute `python3 experiments/hypothesis_directed_v17/exp_hypothesis_directed_v17.py --confirmatory` from clean `HEAD` (never `--allow-dirty`), producing a receipt JSON + `.sha256` sidecar.
3. **Minimal Receipt Verification:** `--verify-receipt` checks `.sha256` sidecar, zero local path leaks, schema, finiteness, split/seed/sentence disjointness (and source bundle parity when on matching clean `HEAD`), and exact recomputation of all Family 1, Family 2, and Family 3 summaries and all `12` exact Wilcoxon/Holm contrasts directly from raw per-world rows.
4. **Zero Post-Hoc Retuning:** Confirmatory outcomes (passes and honest failures/caveats alike) are archived verbatim in Commit #2 on `research/living-zeronn` (local commit only; no push).
