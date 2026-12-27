# Past–Future Hankel Realization and a Living Pure-Physics External Hippocampus for Frozen Language Models

**Author:** Michael Sharpe (`project-89`)  
**Date:** December 23, 2026 · **Version:** `1.0.0` · **License:** `CC-BY-4.0`  
**Repository:** `project-89/platonic-manifolds` (`papers/11_past_future_hankel_living_hippocampus/`)  
**Epistemic Tiers:** `PROVEN (Lean 4)` · `ALGEBRAIC IDENTITY` · `PRELIMINARY / EXPLORATORY`

> **Review & Epistemic Notice:** Empirical findings are `PRELIMINARY / EXPLORATORY`. The Codex GPT-6.3 Astra R1 and R2 records (`audits/`) are automated AI model audits, not human peer review. Both R1 and R2 returned `NO-GO` pending corrections (R1: 0 P0 / 6 P1 / 6 P2; R2: 0 P0 / 1 P1 / 2 P2); the listed corrections were applied in this manuscript, but no R3 closure audit exists, so the NO-GO verdicts remain open in the audit record. The pre-lock ZN-H1/ZN-H2/ZN-H3 summary is author-compiled rather than a verbatim transcript. Lean-module audits of the two Foundation modules are formal-module audits, separate from empirical audits. **Reproducer scope:** `reproduce.py` verifies the 10 committed receipt SHA-256 hashes against `paper.json`, scans for workstation path leaks, recomputes selected summary metrics and recorded exact sign-flip/Holm–Bonferroni $p$-values from available receipt rows, and can optionally replay pure-NumPy dry runs and regenerate figures. It does not rerun live GPU inference, does not retain the validation corpus, and cannot reconstruct raw H2/H3 rows (only four example rows per twelve-swap H2 suite and aggregate H3 collateral retention are retained), so it does not recompute every table cell, p-value, or figure claim.

---

## Plain-English Executive Summary (Start Here)

Earlier work on closed-form representation geometry showed that independently trained language models and pure-physics oscillator lattices share remarkably similar conceptual maps up to a rigid rotation. Yet static maps built purely from word pairs have two deep limitations: they are mathematically blind to multi-step rules that depend on combined history (such as word order or parity), and pure rotations can never forget, reset at a sentence boundary, or update a single changing fact without distorting the rest of the map.

In this paper, we replace static word-pair geometry with a **past-to-future dynamical geometry** built with zero neural networks, zero backpropagation, and zero gradient descent, and we connect it all the way from machine-checked Lean 4 theorems to live seven- and eight-billion-parameter open language models.

1. **The mathematical unification (Lean 4 proven):** Placing a positive-rank past-vs-future transition table into our Coherence Capital functional yields a trace-scaled Gram fixed point that recovers balanced realization coordinates up to one rigid rotation. Writing conditional futures as square-root amplitudes guarantees strictly non-negative probabilities via the Born rule, turns our Participation Ratio into exact past–future Rényi-2 quantum entanglement entropy (characterizing rank-1 memoryless collapse), and explains irreversible resetting inside a finite mind as the open-system shadow of a larger unitary oscillator lattice.
2. **Sequence realization, living reversals, and zero-label alignment (`ZN-H1`):** On multi-step synthetic rules and real open prose, the Born-rule realization beats word-pair methods and eliminates the negative probabilities that routinely break classical linear sequence models. Keeping the oscillator couplings alive lets the system detect sudden mid-stream rule reversals and re-lock autonomously while staying quiet during calm periods—whereas on stationary prose whose rules never shift, online adaptation slightly hurts accuracy, showing honestly where living plasticity helps and where a frozen predictor is better. Furthermore, matching non-commuting transition operators with trivial orthogonal commutant aligns two hidden coordinate frames—including mirror reflections—up to global sign with **zero shared word labels**, allowing an update learned in one system to transplant accurately into an untouched second system.
3. **Single-injection steering across five frozen language models (`ZN-H2`):** Injecting one pure-physics country state into a shared, question-blind prompt prefix steers currency and an explicitly withheld continent across five distinct model families (`Qwen2.5-7B`, `Meta-Llama-3.1-8B`, `Mistral-7B-v0.3`, `Gemma-2-9B`, and `Falcon3-7B`) with exact zero prompt leakage—including a four-of-four `Brazil -> Portugal` hit (`Lisbon`, `Europe`, `euro`, `Portuguese`, with shared language `Portuguese` unchanged) on Meta-Llama-3.1-8B. Equally honestly, unseen capital cities remain near zero accuracy, and one-shot known-fact edits match direct attribute replacement identically in target-hit indicators.
4. **A living pure-physics "external hippocampus" for frozen language models (`ZN-H3`):** To close the one-shot vs. living gap, we attach a living supercritical oscillator core behind a frozen geometric rotation (`0.0` anchor drift, zero language-model weight updates, and zero words of the news stream ever entering the prompt) and stream noisy, unannounced three-phase world reversals containing short two-step false-rumor bursts across eight distinct held-out countries. On both frozen `Meta-Llama-3.1-8B` and frozen `Qwen2.5-7B`, the living external hippocampus clears all six out of six country-level multiple-testing checks per architecture (and all twelve out of twelve under a joint cross-architecture correction) against frozen memory, instant overwriting, random rotations, and matched-trace linear and winner-take-all exponential filters—preserving roughly twice as many unrelated facts as swapping countries wholesale, while candidly trailing slightly in raw live hit rate against a strong buffered five-step discrete majority baseline.

---

## Abstract

Static word-pair embeddings recover conceptual geometry up to a rigid orthogonal rotation, yet they are mathematically blind to higher-order compositional rules and cannot forget or reset without breaking orthogonality. We unify past–future Hankel realization, Born-rule quantum Matrix Product States (MPS), and living coupled-oscillator dynamics (`CliffordCLR`) into a pure-physics framework containing zero neural networks, zero backpropagation, and zero gradient descent. Formally, 21 machine-checked Lean 4 theorems (`foundation` `main` @ `ed27b49b3`, `0 sorry`, `0` custom axioms) establish that on positive-rank bipartite Jordan–Wielandt Hankel matrices, the trace-$(m+n)$ Gram fixed point of trace-relaxed $p = \tfrac{1}{2}$ Coherence Capital yields balanced realization factors up to $O(r)$, that $\log\mathrm{PR}$ equals exact past–future Rényi-2 entanglement entropy $S_2(\rho)$ characterizing rank-1 collapse, that irreversible within-mind resetting is the Stinespring partial trace of a unitary Mother Primitive, and that orthogonally equivariant living updates (specifically proved for `Spine.clr` using the Bessel ratio $I_1/I_0$) commute with between-mind orthogonal alignment. Empirically (`PRELIMINARY / EXPLORATORY`), `ZN-H1` verifies exact 3-bit parity separation, zero negative probabilities for Born-QMPS versus `12.0%–19.3%` negative scores in classical Hankel WFA, autonomous mid-stream reversal recovery (`84.2%` vs `0.0%` frozen, `5/5` Holm $p = 0.0195$), Born-QMPS superiority on open validation prose (`1.767` vs `1.879` WPMI NLL, $p = 1.91 \times 10^{-6}$, preserving the honest negative that online CLR degrades stationary prose to `1.836`), and zero-word-label $O(r)$ recovery via two non-commuting operators up to global sign (exact residual `1.09e-15`, $\det(R_\star) = -1$; unseen-query transplant TVD `9.54e-16` vs `0.40` wrong rotation). Across five frozen open LLMs (`Qwen2.5-7B`, `Meta-Llama-3.1-8B`, `Mistral-7B-v0.3`, `Gemma-2-9B`, `Falcon3-7B-Base`), `ZN-H2` verifies exact `0.0` subject-prefix invariance and single-injection transfer of currency (`48.3%–51.7%`) and explicitly withheld continent (`43.3%–51.7%` vs `13.3%–15.0%` centroid), while documenting `0%–8.3%` held-out capital accuracy and one-shot `CLR == direct` target-hit parity (`19/40 = 47.5%` raw target hits, `9/40 = 22.5%` paired transitions, `9/24 = 37.5%` conditional on original correctness). Finally, `ZN-H3` attaches a living supercritical `CliffordCLR` (`tanh`) external hippocampus behind a frozen orthogonal bridge (`0.0` anchor drift, `0` LLM weight updates, `0` prompt tokens added) across 8 strictly distinct held-out countries undergoing unannounced 3-phase noisy world reversals with randomized 2-tick false-rumor bursts. On frozen `Meta-Llama-3.1-8B` (L7) and `Qwen2.5-7B` (L8), `living_clr` passes `6/6` country-level Holm–Bonferroni margin tests per architecture ($p_{\text{Holm}} = 0.02344$; and `12/12` under joint 12-test Holm correction at $p_{\text{Holm,joint}} = 0.04688$) against frozen, direct overwrite, Haar random, and matched-trace linear EMA and argmax EMA, retains `1.7×–2.1×` more collateral facts than full-entity swap, and is reported candidly alongside an explicit 5-tick buffered majority baseline.

---

## 1. Introduction & Scientific Motivation

Two complementary questions sit at the heart of geometric approaches to intelligence without neural networks (`ZeroNN`):

1. **Beyond static word pairs:** Co-occurrence matrices and shifted pointwise mutual information (WPMI) recover static semantic geometry up to an orthogonal transformation $R \in O(D)$ [1, 12], yet pairwise marginals are provably blind to higher-order multi-step dependencies (such as 3-bit parity or compositional sequence order). Moreover, modeling within-mind word updates as orthogonal rotations $Q \in O(r)$ leads to a mathematical obstruction: an isometry preserves pairwise distances identically and therefore cannot merge distinct histories into a shared reset state at a sentence boundary or topic shift.
2. **From static geometry to living external memory for frozen LLMs:** Even when an analytical geometric manifold aligns cleanly with the residual stream of a frozen large language model (LLM) through a rigid orthogonal Procrustes map $R \in O(D)$ [8, 9], static coordinates (`dK/dt = 0`) cannot adapt to an evolving world. Conversely, one-shot known-fact edits (`ZN-H2` Test 2) do not by themselves distinguish continuous living oscillator dynamics from simple direct attribute replacement. To test whether living coupling plasticity (`dK/dt ≠ 0`) genuinely matters for frozen LLMs, the external physics system must observe an **unannounced, noisy stream of world changes and false rumors**—with zero tokens of that stream entering the LLM's context window, zero LLM fine-tuning, and zero refitting of the orthogonal bridge $R$.

This paper addresses both questions end-to-end across four interlocking pillars:

| Pillar | Evidence Tier | Scope & Primary Result |
|---|---|---|
| **Formal Spine (`foundation` `main` @ `ed27b49b3`)** | `PROVEN (Lean 4)` | **21 theorems** (`0 sorry`, `0` custom axioms) unifying bipartite Mother Primitive, trace-$(m+n)$ $p = \tfrac{1}{2}$ Coherence Capital Gram fixed point = balanced Hankel factors, $\log\mathrm{PR} = S_2(\rho)$ & rank-1 collapse characterization, Stinespring open-system reset, trivial-commutant rigidity up to $\pm I$, and equivariant `Spine.clr` (`I_1/I_0`) commutation. |
| **`ZN-H1` Sequence Realization & Commutation** | `ALGEBRAIC IDENTITY` / `PRELIMINARY / EXPLORATORY` | Exact 3-bit parity & entanglement gates ($\le 5.53\times 10^{-15}$); `0` negative scores for Born-QMPS vs `12–19%` for classical WFA; `84.2%` vs `0%` autonomous reversal recovery (`5/5` Holm $p=0.0195$); open validation prose NLL `1.767` vs `1.879` WPMI (honest CLR stationary-prose negative `1.836`); zero-label $O(r)$ recovery (`1.09e-15`) & unseen-query update commutation (`9.54e-16` vs `0.40` wrong $R$). |
| **`ZN-H2` 5-Architecture Single-Injection Steering** | `PRELIMINARY / EXPLORATORY` | Identical locked bundle across 5 open LLM families (`Qwen2.5-7B`, `Meta-Llama-3.1-8B`, `Mistral-7B-v0.3`, `Gemma-2-9B`, `Falcon3-7B`): exact `0.0` prefix leakage, `48–52%` currency & `43–52%` withheld continent transfer (`4/4` `Brazil->Portugal` target hits on Llama-3.1-8B), `39/40` positive counterfactual lifts (`+4.61` nats; `47.5%` raw target hits, `22.5%` paired transitions), alongside honest capital-ID (`0–8.3%`) and one-shot `CLR == direct` target-hit parity. |
| **`ZN-H3` Living External Hippocampus on Frozen LLMs** | `PRELIMINARY / EXPLORATORY` | Supercritical `CliffordCLR` (`r_{\text{coord}} = 4.0$, $c_{\text{crit}} = 0.50$) behind frozen $R$ (`0.0` anchor drift, `0` context tokens added) across 8 strictly distinct held-out countries on noisy 3-phase reversal streams with 2-tick false-rumor bursts: **`6/6` country-level Holm wins per model ($p_{\text{Holm}} = 0.02344$; joint `12/12` $p_{\text{Holm,joint}} = 0.04688$)** across frozen `Meta-Llama-3.1-8B` and `Qwen2.5-7B`, `1.7×–2.1×` collateral retention vs full-entity swap, and candid comparison to buffered `win5_majority`. |

---

## 2. Formal Mathematical Framework (`PROVEN (Lean 4)`)

All core algebraic and dynamical identities in this paper are machine-checked in Lean 4 inside `project-89/Foundation` (`main` @ `ed27b49b3`, `0 sorry`, axioms $\subseteq \{\text{propext}, \text{Classical.choice}, \text{Quot.sound}\}$) across two modules: `Foundation/Rung0_Substrate/HankelRealizationEntanglement.lean` (14 theorems; Codex GPT-6.3 Astra Lean-module model audit R2 — AI model audit, not human peer review) and `Foundation/Rung0_Substrate/LivingLatticeArbitrationAndReciprocalFeedback.lean` (7 theorems; Codex GPT-6.3 Astra Lean-module model audit R1 — AI model audit, not human peer review).

### 2.1 Bipartite Mother Primitive & Balanced Hankel Coordinates

Start from the unified matrix-oscillator energy functional of the Mother Primitive:
$$H_G(U) = -\sum_{i,j} K_{ij}\,\operatorname{Re}\operatorname{Tr}(U_i^\dagger R_{ij} U_j).$$
Specializing the index set to the disjoint union $\mathcal{U} \sqcup \mathcal{V}$ of past histories $u \in \mathcal{U}$ and future continuations $v \in \mathcal{V}$ with bipartite Jordan–Wielandt Hankel coupling
$$K_{\text{JW}} = J(H) := \begin{pmatrix} 0 & H \\ H^\top & 0 \end{pmatrix}$$
yields $-H_G^{\text{JW}}(X, Y) = 2\operatorname{Tr}(X^\top H Y) = I_\phi(J(H), Z)$ (`bipartite_mother_primitive_jordanWielandt_spine_bridge`, `bipartite_motherEnergy_diag_eq_alignmentObservable`). For any positive-rank ($r > 0$) Hankel matrix with compact SVD $H = U \Sigma V^\top$, the positive spectral part satisfies $2 J(H)_+ = W W^\top$ with $W = \begin{pmatrix} U\Sigma^{1/2} \\ V\Sigma^{1/2} \end{pmatrix}$. By `jordanWielandt_coherenceCapital_half_recovers_balanced_factors`, the trace-$(m+n)$ Gram matrix
$$G_{\text{Nys}} = \frac{m+n}{2\sum_k \sigma_k} W W^\top = (m+n)\,\frac{2 J(H)_+}{\operatorname{Tr}(2 J(H)_+)}$$
is a fixed point of the trace-relaxed $p = \tfrac{1}{2}$ Coherence Capital map and attains the unique variational energy minimum over the trace-$(m+n)$ positive-semidefinite spectrahedron, recovering the balanced reachability/observability factors $(U\Sigma^{1/2}, V\Sigma^{1/2})$ up to $R \in O(r)$. Conditioned on a rank-$r$ linear realization and complete basis prefix/suffix index sets containing the empty strings $u_0 = []$, $v_0 = []$ with compact rank-$r$ SVD of $H$, the symbol-shifted operators $A_a = \Sigma^{-1/2} U^\top H^{(a)} V \Sigma^{-1/2}$ reconstruct exact finite-rank sequence weights (`balanced_hankel_wfa_exact_reconstruction`) [1, 2].

### 2.2 Weighted Amplitude Hankel, Born Positivity & Past–Future Rényi-2 Entanglement

Classical truncated Weighted Finite Automata (WFA) can emit negative pseudo-probabilities whenever spectral truncation breaks cone invariance. Given history distribution $p(u)$ ($\sum_u p(u) = 1$, $p(u) \ge 0$) and conditional future distributions $P(v \mid u)$ ($\sum_v P(v \mid u) = 1$, $P(v \mid u) \ge 0$), define the **weighted amplitude Hankel matrix**
$$H_{\text{amp}}(u, v) := \sqrt{p(u)\,P(v \mid u)}, \qquad \|H_{\text{amp}}\|_F^2 = 1,$$
whose rows $\psi_u(v) = \sqrt{P(v \mid u)}$ lie automatically on the unit hypersphere by probability conservation. The reduced density operators across the past–future cut are $\rho_{\text{past}} = H_{\text{amp}} H_{\text{amp}}^\top$ and $\rho_{\text{fut}} = H_{\text{amp}}^\top H_{\text{amp}}$, sharing unit trace and identical nonzero eigenvalues $\{\sigma_k^2\}_{k=1}^r$. Defining the minimal pure-state MPS bond dimension across the past–future cut as $d_{\text{MPS}} := \operatorname{rank}(H_{\text{amp}})$, two exact identities follow (`weighted_hankel_renyi2_eq_log_pr_and_coherenceCapital`, `mps_bond_dimension_lower_bound_and_purity_collapse`, with $I_\phi > 0$ for the logarithmic capital identity):
$$S_2(\rho_{\text{past}}) = S_2(\rho_{\text{fut}}) = -\log\operatorname{Tr}(\rho^2) = \log \mathrm{PR}(H_{\text{amp}}), \qquad 1 \le \mathrm{PR}(H_{\text{amp}}) = e^{S_2(\rho)} \le \operatorname{rank}(H_{\text{amp}}) = d_{\text{MPS}},$$
$$\log C_p = \log I_\phi + p\, S_2(\rho_{\text{past}\leftrightarrow\text{fut}}) \qquad (I_\phi > 0).$$
Moreover, `mps_bond_dimension_lower_bound_and_purity_collapse` explicitly **characterizes** rank-1 memoryless collapse: $S_2(\rho) = 0 \iff \operatorname{rank}(H_{\text{amp}}) = 1 \iff P(v \mid u) = q(v)$ is independent of past history $u$ on all positive-probability histories [3, 4].

### 2.3 Between-Mind Orthogonal Gauge vs. Within-Mind Open-System Resetting

Any orthogonal operator $Q \in O(r)$ preserves pairwise distances ($\|Q x - Q y\| = \|x - y\|$) and therefore cannot collapse distinct histories into a shared reset state (`orthogonal_reset_obstruction_and_polar_factorization`). Realization theory and Stinespring dilation [5, 6] separate the two roles cleanly:

- **Between minds (gauge freedom):** Two balanced realizations of the same predictive process are related by a rigid orthogonal transformation $R \in O(r)$ intertwining every transition operator, $A_a R = R B_a$ (`between_mind_orthogonal_gauge_intertwining`). Whenever the orthogonal commutant $\{Q \in O(r) : \forall a,\, A_a Q = Q A_a\}$ is trivial ($\{\pm I\}$), any two orthogonal intertwiners agree up to a global sign, $R_1 = \pm R_2$ (`operator_intertwining_centralizer_rigidity`); in particular, for every $r \ge 2$ the explicit non-commuting diagonal and irreversible upper-shift pair (`diagOp`, `shiftOp` with $S_{ij} = \mathbf{1}_{i+1=j}$, without wraparound) has trivial orthogonal commutant $\{\pm I\}$ (`two_noncommuting_operators_break_orth_symmetry`), witnessing label-free recovery of $R$ (including reflections $\det R = -1$) up to global sign.
- **Within a mind (irreversible open-system contraction):** Symbol updates are completely positive trace-preserving (CPTP) Kraus maps $\mathcal{E}_a(\rho) = \sum_\mu K_{a,\mu} \rho K_{a,\mu}^\dagger$ with $\sum_\mu K_{a,\mu}^\dagger K_{a,\mu} = I$, yielding strictly non-negative Born probabilities $P(a \mid \rho) = \operatorname{Tr}(K_a^\dagger K_a \rho) \ge 0$ (`stinespring_kraus_open_system_and_born_nonneg`) and dilating back to a unitary Mother-Primitive operator $U^{\text{sys+env}}$ over system plus environment ancilla.
- **Living equivariant updates (`dK/dt ≠ 0`):** Any orthogonally equivariant operator update law $\Phi_a$ commutes identically with between-mind orthogonal transport $R \in O(r)$ (`equivariant_living_operator_update_commutation`). In Lean 4, this commutation and separation from frozen dynamics are formalized directly for the abstract `Spine.clr` Bessel-ratio ($I_1/I_0$) coupling law (`living_clr_operator_plasticity_commutes_and_separates_from_frozen`, `multibond_living_clr_operator_plasticity_and_arbitration_commutation`). Our experimental pure-NumPy core (`CliffordCLR`) instantiates the supercritical scalar bond law $\dot{k}_e = \eta [c_e \tanh(k_e) - 2 k_e / r_{\text{coord}}]$ driven strictly by $O(r)$-invariant inner-product/Born coherences $c_e$; its orthogonal equivariance follows analytically from the invariance of $c_e$ under conjugation by $R \in O(r)$ (not as a separate Lean formalization of the $\tanh$ variant) and is verified empirically to `max_tvd = 9.54e-16` in `ZN-H1` Pillar 4.

---

## 3. Experiment `ZN-H1`: Past–Future Realization, Real Prose, and Zero-Label Update Commutation

Experiment `ZN-H1` (`experiments/zn_h1_hankel_realization/exp_zn_h1_hankel_realization.py`, locked Commit `498f5ea`, confirmatory receipt `03114608...`, bit-exact `-IB == -IBO`) evaluates all four pillars of the realization framework in pure Python + NumPy (zero neural networks, zero `scipy`).

![Figure 1: ZN-H1 empirical results across controlled non-Markovian reversal streams, real Non-Wiki 200M validation prose, and zero-word-label O(r) operator intertwining and update commutation.](figures/fig1_zn_h1_realization_and_commutation.png)

### 3.1 Pillar 1: Exact Mathematical Sanity Gates (`ALGEBRAIC IDENTITY`)

- **3-bit parity separation (`three_bit_parity_hankel_separation_witness`):** Comparing the 8-document even-parity corpus against the 8-document uniform corpus yields pairwise marginal difference `0.0`, pairwise PMI difference `0.0`, and pairwise accuracy `50.0%` on both corpora, whereas the weighted amplitude Hankel matrix cleanly separates them by rank (`2` vs `1`), Rényi-2 entanglement ($S_2 = \ln 2$ vs `0.0`, exact $|S_2(\text{parity}) - \ln 2| = 0.0$ and floating-point $|S_2 - \log\mathrm{PR}| \le 4.45 \times 10^{-16}$, max `4.441e-16`), and Born-QMPS accuracy (`100.0%` vs `50.0%`, `0` negative scores).
- **Entanglement & Jordan–Wielandt identities:** Across 8 random bipartite systems, $|S_2(\rho_{\text{past}}) - \log\mathrm{PR}| \le 1.00 \times 10^{-15}$ (max `9.992e-16`) and Jordan–Wielandt $p = \tfrac{1}{2}$ balanced-factor residual $\le 5.53 \times 10^{-15}$ (max `5.523e-15`).
- **Rank-1 reset vs. orthogonal isometry & Stinespring dilation:** The rank-1 irreversible reset collapses orthogonal pure states from distance $\sqrt{2} = 1.4142$ down to `1.57e-16`, whereas every $Q \in O(r)$ preserves distance `1.4142` (error `2.22e-16`). Decomposing irreversible Landauer reset into its 4 exact rank-1 Kraus branches yields an explicit orthogonal Stinespring dilation $U_{\text{sys+env}} \in O(24)$ with CPTP completeness error `7.96e-16`, unitarity error `1.09e-15`, and partial-trace error `2.98e-16`.

### 3.2 Pillar 2: Controlled Non-Markovian Streams & Autonomous Mid-Stream Reversal (`N = 8` Worlds)

Across 8 disjoint random worlds generating 4-token blocks `[a, b, (a + b) mod 4, RESET]` followed by an unannounced mid-stream rule reversal `c -> (a + b + 2) mod 4` (empirical amplitude Hankel rank `[16, 16]`):

| Model / Regime | Slot-2 Acc | Slot-2 NLL | Neg. Score Rate | Stationary `dK` Drift |
|---|---:|---:|---:|---:|
| Static Phase-Aware WPMI-SVD (stationary) | `24.27%` | — | `0.0%` | `0.0` |
| Static Unmasked WPMI-SVD (stationary) | `0.00%` | — | `0.0%` | `0.0` |
| Static Classical Hankel WFA (`r=10` / `r=7`, stationary) | `70.31%` | — | `17.58%` / `11.97%` | `0.0` |
| Static Born-QMPS (`r=10` / `r=7`, stationary) | **`100.00%`** | — | **`0.00%` (`0` total)** | `0.0` |
| Frozen Born-QMPS (`dK/dt = 0`, mid-stream reversal) | `0.00%` | `2.621` | `0.00%` | `0.0` |
| Ablation: Fixed-$k$ Readout (`k = k*`, mid-stream reversal) | `77.50%` | **`0.902`** | `0.00%` | — |
| **Living Supercritical `CliffordCLR` (`r_{\text{coord}} = 3.0`, reversal)** | **`84.17%`** | `0.912` | **`0.00%`** | **`2.26`** (vs `100.35` ungated) |

All five preregistered Holm–Bonferroni sign-flip tests clear $p_{\text{Holm}} = 0.01953$ (unanimous across `8/8` worlds): Born-QMPS beats phase-aware WPMI; living `CliffordCLR` beats frozen on reversal accuracy and NLL; truncated WFA exhibits negative scores vs zero for Born; and CLR coherence gating cuts stationary drift `44.5×` relative to ungated updates (`2.26` vs `100.35`). We report the fixed-$k$ ablation candidly: adaptive CLR gains `+6.67` points in reversal accuracy (`84.17%` vs `77.50%`) at a tiny `+0.010` nat NLL trade-off (`0.912` vs `0.902`).

### 3.3 Pillar 3: Real Open Validation Prose & Honest Stationary-Prose Negative

Evaluated strictly on the open `train_tokens[:500_000]` prefix and 20 open `val_tokens` documents (`22,000` validation tokens; zero access to any sealed test member) of the Non-Wiki 200M corpus over a `64`-class alphabet (`63` frequent tokens plus `OTHER`, where `38.1%` of validation tokens fall inside the top-63 retained vocabulary; full empirical amplitude Hankel matrix rank `191`, $S_2 = 0.4362$, $\mathrm{PR} = 1.547$, identity residual `6.66e-16`; evaluated predictors truncated to rank `16`):

- **Static Born-QMPS** achieves validation NLL **`1.7667`** (`0` negative scores, top-1 `62.12%`), decisively beating **Static Pairwise WPMI-SVD** (`1.8785` NLL, one-sided sign-flip $p = 1.91 \times 10^{-6}$) and **Classical Hankel WFA** (`2.0204` NLL, `271,999` raw negative scores = `19.32%`; receipt negative-rate test `p_wfa_neg_gt_zero` and independent Born-vs-WFA NLL test both yield $p = 9.54 \times 10^{-7}$).
- **Honest negative preserved:** Enabling online living `CliffordCLR` updates on stationary validation prose slightly *degraded* NLL to **`1.8358`** (top-1 `61.53%`, one-sided test for `living_clr < Static Born` NLL: $p = 0.999994$). Online plasticity earns its keep when the world reverses (`ZN-H1` Pillar 2, `ZN-H3`), not on stationary text where the static distribution never shifts.

### 3.4 Pillar 4: Zero-Word-Label $O(r)$ Operator Intertwining & Non-Tautological Update Commutation

Given an unknown hidden orthogonal frame $R_\star \in O(10)$ with reflection $\det(R_\star) = -1$ and **zero paired word labels**, solving the joint orthogonal intertwining system $A_a R = R B_a$ and $A_a^\top R = R B_a^\top$ recovers $R_\star$ to sign-invariant Frobenius error **`1.09e-15`** (`det_R_hat = -1.0`) with just $m = 2$ non-commuting operators (exact) and **`0.0292`** under $\sigma = 0.01$ operator noise (`0.0158` at $m = 5$). By contrast, static word-anchor Procrustes (`E7b`) fails for $k \le 8$ anchors (`0.63–1.30` error), and the single-symmetric-operator commutant control fails at `1.095` due to discrete orthogonal sign ambiguities across its 10D linear commutant.

To test non-tautological update transfer, Donor $A$ undergoes living `CliffordCLR` updates (`donor_total_dk_norm = 8.26`) while Recipient $B$ remains untouched at its initial state $K_B^{(0)}$. Transplanting Donor's rotated updated readout $M'_{A \to B} = \hat{R}^\top M'_A \hat{R}$ into Recipient $B$ and evaluating on **4 strictly unseen held-out query prefixes (`0` occurrences in the update stream)** matches native Recipient learning to **`max_tvd = 9.54e-16`** (and `2.15e-4` on a nonlinearly warped recipient, `100%` top-1 agreement), whereas transplanting through a wrong rotation $R_{\text{wrong}}$ breaks sharply (**`max_tvd = 0.3988`**, `mean_tvd = 0.2495`; state injection `max_tvd = 0.5435`, `25%` top-1 agreement; frozen control `max_tvd = 0.3650`).

---

## 4. Experiment `ZN-H2`: Five-Architecture Single-Injection Multi-Branch Steering & Honest Boundaries

Experiment `ZN-H2` (`experiments/zn_h2_multibranch_steering/exp_zn_h2_multibranch_steering.py`, locked Commit `498f5ea`, `pre_run_bundle_sha256 = 522f741f...`) tests a pure-physics Entity $\times$ Attribute weighted amplitude Hankel donor (`26` train countries strictly disjoint from `12` held-out test countries; prompt format anchors `Norway` and `Thailand` excluded from both splits; **`continent` and `capital` strictly excluded from the donor feature matrix**, `donor_continent_excluded = True`; train-only rank-25 Schmidt basis $V_r$ and rigid orthogonal Procrustes map $R \in O(25)$).

To guarantee strict zero-leakage single injection, all four branch prompts (`capital`, `language`, `currency`, held-out `continent`) share a **100% byte-identical prefix through `{subject}`**, verified live on every architecture via `max_subject_prefix_causal_invariance_diff == 0.0`. All five distinct open-weights architectures (`Qwen/Qwen2.5-7B` L8, `NousResearch/Meta-Llama-3.1-8B` L7, `mistralai/Mistral-7B-v0.3` L9, `unsloth/gemma-2-9b` L12, and `tiiuae/Falcon3-7B-Base` L6) ran on identical Apple M1 Max `bfloat16` MPS hardware from clean Git HEAD.

![Figure 2: ZN-H2 five-architecture hardware-matched comparison for zero-leakage multi-branch steering (Test 1) and counterfactual external editing behind frozen R (Test 2).](figures/fig2_zn_h2_five_arch_multibranch.png)

### 4.1 Five-Architecture Results Table

| Model (`Layer`, `d_model`) | Base Recall | Same-Lang `zero_nn` (`cap / lang / cur / cont`) | Same-Lang Centroid (`cur / cont`) | Cross-Lang `zero_nn` (`cur / cont`) | Cross-Lang Centroid (`cur / cont`) | Test 2 Target Hit (`clr / dir / frz / haar`) & Paired (`clr`) | Test 2 Margin Lift (`clr / dir`, `#>0`) | Test 2 Collat (`clr / full`) |
|---|---:|---|---|---|---|---|---|---|
| `Qwen/Qwen2.5-7B` (`L8`, `3584`) | `97.9%` | `0.0% / 91.7% / 58.3% / 58.3%` | `33.3% / 8.3%` | `58.3% / 66.7%` | `33.3% / 8.3%` | `37.5 / 37.5 / 0.0 / 25.0%` (`25.0%`) | `+4.75 / +4.78` (`8/8`) | `33.3% / 25.0%` |
| `Meta-Llama-3.1-8B` (`L7`, `4096`) | `95.8%` | `8.3% / 83.3% / 33.3% / 50.0%` | `8.3% / 25.0%` | `41.7% / 50.0%` | `8.3% / 25.0%` | `50.0 / 50.0 / 0.0 / 25.0%` (`25.0%`) | `+5.41 / +5.41` (`8/8`) | `37.5% / 25.0%` |
| `Mistral-7B-v0.3` (`L9`, `4096`) | `91.7%` | `0.0% / 91.7% / 41.7% / 50.0%` | `16.7% / 16.7%` | `41.7% / 50.0%` | `16.7% / 16.7%` | `50.0 / 50.0 / 0.0 / 25.0%` (`12.5%`) | `+4.15 / +4.20` (`8/8`) | `41.7% / 29.2%` |
| `unsloth/gemma-2-9b` (`L12`, `3584`) | `97.9%` | `0.0% / 83.3% / 50.0% / 58.3%` | `33.3% / 16.7%` | `58.3% / 66.7%` | `33.3% / 16.7%` | `50.0 / 50.0 / 0.0 / 25.0%` (`12.5%`) | `+3.98 / +4.00` (`7/8`) | `41.7% / 20.8%` |
| `tiiuae/Falcon3-7B-Base` (`L6`, `3072`) | `85.4%` | `0.0% / 83.3% / 58.3% / 0.0%*` | `25.0% / 0.0%` | `58.3% / 25.0%*` | `16.7% / 8.3%` | `50.0 / 50.0 / 0.0 / 0.0%` (`37.5%`) | `+4.76 / +4.79` (`8/8`) | `25.0% / 12.5%` |
| **5-Model Mean** | **`93.8%`** | **`1.7% / 86.7% / 48.3% / 43.3%`** | **`23.3% / 13.3%`** | **`51.7% / 51.7%`** | **`21.7% / 15.0%`** | **`47.5 / 47.5 / 0.0 / 20.0%` (`22.5%`)** | **`+4.61 / +4.63` (`39/40`)** | **`35.8% / 22.5%`** |

*\*`Falcon3-7B-Base` emitted literal fill-in-the-blank underscores (`"____."`) on several continent prompts (depressing even `oracle` continent recall to `50.0%`) despite positive candidate log-prob margin `+3.78` nats toward `Europe` on `Brazil -> Portugal`. Oracle donor hidden baseline across the 5 families: `capital 66.7–100.0%`, `continent 50.0–100.0%`, `currency 50.0–91.7%`, `language 91.7–100.0%`, all-4 simultaneous `33.3–83.3%`. Test 2 parenthetical shows the paired `orig_correct -> cf_hit` transition rate (`9/40 = 22.5%` overall, `9/24 = 37.5%` conditional on the `24/40` trials where the frozen baseline answered the original fact correctly).*

### 4.2 What Worked — and Three Honest Boundaries Exposed by `ZN-H2`

1. **Shared geopolitical axes transfer cleanly across all 5 families:** With exact `0.0` prompt leakage and `procrustes_orth_err <= 9.74e-15` (max `9.731e-15`), `zero_nn_physics` beats both `ctrl_language_centroid` and `ctrl_haar_random` on `currency` in **5/5 architectures across both pair suites** (`48.3%–51.7%` vs `21.7%–23.3%` centroid and `10.0%–13.3%` Haar) and on cross-language withheld `continent` in **5/5 architectures** (`51.7%` vs `15.0%` centroid and `25.0%` Haar; `58.3%` mean across the four clean-format models). Note candidly that while the explicit `continent` relation is withheld from the donor core, general geopolitical tags (`western_europe`, `latin_america`, etc.) remain informative proxies mediating this transfer.
2. **Unique entity-ID `capital` boundary (`0.0%–8.3%`):** On `Meta-Llama-3.1-8B`, a single `Brazil -> Portugal` physics injection produced all four correct target answers (`Lisbon`, `Europe`, `euro`, `Portuguese`, with shared language `Portuguese` unchanged; within-injection candidate log-probability margins `+4.24` to `+7.25` nats across capital, continent, and currency). Across all 12 held-out countries, however, unseen capital lookup remained `0.0%` on 4/5 models and `8.3%` on Llama-3.1-8B: a rank-25 relational bridge carries shared regional coordinates reliably, whereas unique 1-to-1 memorized labels fail to transfer reliably (saved examples show substitutions toward familiar training capitals such as `Rome`).
3. **One-shot counterfactual edit parity (`CLR == direct_static` target-hit indicators):** Editing a single `language` or `currency` attribute behind the frozen Procrustes map (`0.0` anchor drift) produced a positive log-probability lift on **`39/40` trials** across the 5 architectures (mean `+4.61` nats for CLR vs `+4.63` nats for direct replacement), a **`19/40 = 47.5%` raw target-hit rate** (vs `0.0%` frozen and `20.0%` Haar), a **`9/40 = 22.5%` paired `orig_correct -> cf_hit` transition rate** (`9/24 = 37.5%` conditional on original correctness), and higher collateral retention than full-entity swap on `5/5` models (`35.8%` vs `22.5%`). Crucially, converged single-attribute `CliffordCLR` matched one-shot `direct_static_replacement` identically in every target-hit indicator (`19/40 = 47.5%` each, with slightly different mean margins `+4.61` vs `+4.63` nats) — demonstrating that one-shot edits test frozen-bridge transport rather than dynamical CLR superiority. This exact observation directly motivated `ZN-H3`.

---

## 5. Experiment `ZN-H3`: A Living Pure-Physics "External Hippocampus" for Frozen Language Models

To isolate the causal advantage of living coupled-oscillator dynamics on real frozen 8B language models, `ZN-H3` (`zero_nn/living_hippocampus.py`, `experiments/zn_h3_living_hippocampus/exp_zn_h3_living_hippocampus.py`, locked Commit `6c4f0f3f`, `pre_run_bundle_sha256 = 8208dfe8...`; Codex GPT-6.3 Astra pre-lock model audit R2 record, author-compiled summary; AI model audit, not human peer review) places an external streaming physics core behind the **frozen** Procrustes bridge $R \in O(25)$ (`0.0` anchor drift at every single tick, `0` LLM weight updates, and **`0` tokens of the observation stream ever added to the LLM's prompt**).

### 5.1 Unannounced Three-Phase Noisy Streams & Matched-Trace Controllers

Eight **strictly distinct held-out test countries** (`4` language scenarios: `Brazil`, `Portugal`, `Mexico`, `Australia`; `4` currency scenarios: `United Kingdom`, `Spain`, `Ireland`, `Canada` — zero repeated country, mixing `A -> B -> C` transitions and `A -> B -> A` reversions) each evolve over `T = 60` unannounced discrete ticks (`Phase 1`: `0..19`, `Phase 2`: `20..39`, `Phase 3`: `40..59`) with `15%` random distractor noise plus one randomized **2-tick coherent false-rumor burst** inside each phase. Controllers receive strictly the scalar observation index `obs_t` (zero phase, reset, or burst flags).

All three continuous-trace controllers share the **exact same** local running coherence trace $c_j(t) = (1 - \gamma) c_j(t-1) + \gamma \mathbf{1}[\text{obs}_t = j]$ ($\gamma = 0.28$):
- **`living_clr`:** Complete seeded supercritical `CliffordCLR` ODE (`r_{\text{coord}} = 4.0`, exact pitchfork threshold $c_{\text{crit}} = 2/r_{\text{coord}} = 0.50$, $\eta = 0.85$, `4` substeps/tick, nucleation seed $k_{\text{nuc}} = 0.04$ on observed bond). Subcritical ambient noise ($c_j < 0.50$) decays asymptotically toward `0.0`, eliminating $\sqrt{p_{\text{noise}}}$ Born-amplitude pollution, while an established crystal basin ($k^* \approx 1.915$) provides bistable hysteresis against 2-tick false-rumor bursts.
- **`linear_ema`:** Proportional weights $w_j \propto c_j(t)$ on the identical trace $c(t)$.
- **`argmax_ema`:** Hard winner-take-all $w = e_{\arg\max c(t)}$ on the identical trace $c(t)$.
- **`direct_overwrite`:** Instant one-shot replacement $w = e_{\text{obs}_t}$ (the `ZN-H2` Test 2 baseline).
- **`win5_majority`:** Strong non-strawman 5-tick discrete ring-buffer majority counter with incumbent-preserving tie-breaking.
- **`frozen_dK_zero`** (`dK/dt = 0`), **`ungated_additive`** (dry-run), **`haar_random`** ($R_{\text{haar}}$), and **`full_entity_swap`** (collateral control).

### 5.2 Live Two-Architecture Frozen Open-LLM Confirmation (`Meta-Llama-3.1-8B` & `Qwen2.5-7B`)

At 8 unannounced checkpoints per country (`3` burst-end ticks, `3` steady noisy ticks, `2` post-reversal ticks), we inject each controller's rotated state at Layer 7 (`Meta-Llama-3.1-8B`) or Layer 8 (`Qwen/Qwen2.5-7B`) into the exact unchanged question-blind prompt (`max_subject_prefix_causal_invariance_diff == 0.0`, `max_anchor_drift == 0.0`, `zero_context_tokens_added_to_llm == True`) and score exact multi-token conditional log-probability margins and strictly value-specific semantic alias hits (54 leak-free aliases across 17 languages & 18 currencies). Within each architecture, primary inference uses country-level paired averages across the `N = 8` distinct countries (`2^8 = 256` exact sign-flip, zero within-scenario pseudoreplication) with 6-comparison Holm–Bonferroni correction ($p_{\text{Holm}} = 0.02344$); because both architectures reuse the same 8 held-out countries and seeded streams, we also report the joint 12-comparison Holm–Bonferroni adjustment across both models combined ($p_{\text{Holm,joint}} = 0.04688 < 0.05$).

![Figure 3: Hero live frozen-LLM results for ZN-H3 on Meta-Llama-3.1-8B (L7) and Qwen2.5-7B (L8): rumor-burst and overall hit rates (Panel A), paired margin gains across 8 distinct countries passing 6/6 per model at p=0.02344 and 12/12 jointly at p=0.04688 (Panel B), and live 3-phase trajectory on Portugal A->B->A with zero prompt tokens added (Panel C).](figures/fig3_zn_h3_living_hippocampus_live_llms.png)

#### Live Arm Summary (`Meta-Llama-3.1-8B` L7 & `Qwen/Qwen2.5-7B` L8)

| Model (`Layer`) | Arm | Overall Hit | Phase 1 Hit | Shifted Hit (`Ph2+3`) | Steady Hit / Margin | 2-Tick Burst Hit / Margin / Hijack | Collateral Ret. |
|---|---|---:|---:|---:|---|---|---:|
| **`Meta-Llama-3.1-8B` (`L7`)** | **`living_clr`** | **`62.5%`** | `68.8%` | **`60.4%`** | `66.7%` / `+3.10` | **`58.3%` / `+5.43` / `4.2%`** | **`40.3%`** |
| (`inv_diff = 0.0`, | `win5_majority` *(buf.)* | `64.1%` | `68.8%` | `62.5%` | `66.7%` / `+3.10` | `62.5%` / `+5.69` / `4.2%` | — |
| `anchor_drift = 0.0`, | `argmax_ema` *(same `c`)* | `53.1%` | `56.2%` | `52.1%` | `66.7%` / `+3.10` | `33.3%` / `+0.94` / `16.7%` | `40.3%` |
| `base_rec = 93.8%`, | `linear_ema` *(same `c`)* | `48.4%` | `62.5%` | `43.8%` | `58.3%` / `+2.52` | `41.7%` / `+3.64` / `4.2%` | `41.7%` |
| `full_swap col = 19.4%`) | `direct_overwrite` | `43.8%` | `50.0%` | `41.7%` | `66.7%` / `+2.97` | `12.5%` / `-0.40` / `16.7%` | — |
| | `frozen_dK_zero` | `32.8%` | `75.0%` | `18.8%` | `37.5%` / `-0.42` | `37.5%` / `+4.01` / `0.0%` | `37.5%` |
| | `haar_random` | `39.1%` | `37.5%` | `39.6%` | `37.5%` / `+1.24` | `41.7%` / `+2.94` / `4.2%` | — |
| **`Qwen/Qwen2.5-7B` (`L8`)** | **`living_clr`** | **`73.4%`** | `81.2%` | **`70.8%`** | `79.2%` / `+2.50` | **`66.7%` / `+5.00` / `4.2%`** | **`40.3%`** |
| (`inv_diff = 0.0`, | `win5_majority` *(buf.)* | `76.6%` | `81.2%` | `75.0%` | `79.2%` / `+2.52` | `75.0%` / `+5.15` / `4.2%` | — |
| `anchor_drift = 0.0`, | `argmax_ema` *(same `c`)* | `62.5%` | `68.8%` | `60.4%` | `79.2%` / `+2.52` | `37.5%` / `+1.11` / `16.7%` | `38.9%` |
| `base_rec = 96.9%`, | `linear_ema` *(same `c`)* | `57.8%` | `62.5%` | `56.2%` | `66.7%` / `+2.06` | `45.8%` / `+2.98` / `12.5%` | `44.4%` |
| `full_swap col = 23.6%`) | `direct_overwrite` | `53.1%` | `62.5%` | `50.0%` | `70.8%` / `+2.22` | `25.0%` / `-0.71` / `20.8%` | — |
| | `frozen_dK_zero` | `40.6%` | `87.5%` | `25.0%` | `45.8%` / `-0.10` | `45.8%` / `+3.27` / `4.2%` | `45.8%` |
| | `haar_random` | `10.9%` | `0.0%` | `14.6%` | `8.3%` / `+0.01` | `8.3%` / `+2.09` / `8.3%` | — |

#### Country-Level Exact Sign-Flip Tests (`6/6` per Model at $p_{\text{Holm}} = 0.02344$; Joint `12/12` at $p_{\text{Holm,joint}} = 0.04688$)

| Preregistered Paired Margin Comparison | `Meta-Llama-3.1-8B` (`countries`, `mean Δ`, `p_Holm`, `ck_wins`) | `Qwen/Qwen2.5-7B` (`countries`, `mean Δ`, `p_Holm`, `ck_wins`) |
|---|---|---|
| `living_clr` vs `frozen_dK_zero` (shifted phases 2+3) | `8/8` (`+4.29` nats, **`0.02344`**, `38/48`) | `8/8` (`+3.54` nats, **`0.02344`**, `37/48`) |
| `living_clr` vs `direct_overwrite` (2-tick rumor bursts) | `8/8` (`+5.82` nats, **`0.02344`**, `21/24`) | `8/8` (`+5.71` nats, **`0.02344`**, `23/24`) |
| `living_clr` vs `linear_ema` (same `c(t)`, 2-tick bursts) | `8/8` (`+1.78` nats, **`0.02344`**, `23/24`) | `8/8` (`+2.02` nats, **`0.02344`**, `23/24`) |
| `living_clr` vs `linear_ema` (same `c(t)`, steady noisy) | `7/8` (`+0.58` nats, **`0.02344`**, `17/24`) | `8/8` (`+0.44` nats, **`0.02344`**, `19/24`) |
| `living_clr` vs `argmax_ema` (same `c(t)`, 2-tick bursts) | `7/8` (`+4.49` nats, **`0.02344`**, `16/24`) | `7/8` (`+3.89` nats, **`0.02344`**, `17/24`) |
| `living_clr` vs `haar_random` (overall margin) | `7/8` (`+1.88` nats, **`0.02344`**, `46/64`) | `8/8` (`+2.32` nats, **`0.02344`**, `47/64`) |

Qualitative live generations confirm the mechanism transparently: on frozen `Meta-Llama-3.1-8B`, `living_clr` scored **`16/16` consecutive live hits** across `Brazil` (`Portuguese -> Spanish -> French`) and `Portugal` (`Portuguese -> French -> Portuguese`), holding `'French'` (`+9.00` nats) during a 2-tick `'greek'` rumor burst where both `direct_overwrite` and `argmax_ema` were hijacked into generating `'Greek'`, and snapping back to `'Portuguese'` (`+3.25` nats) on Phase 3 restoration while `linear_ema` remained stuck on `'French'` (`-0.62` nats). The exact same pattern replicated on frozen `Qwen2.5-7B` (`8/8` hits on `Brazil`, holding `'Spanish'` at `+6.47` nats during a `'swahili'` burst where `direct_overwrite` and `argmax_ema` both emitted `'of Swahili.'`).

### 5.3 Bifurcation Mechanism & Sixteen-World Controlled Benchmark (`-IB == -IBO` 0-Byte Parity)

![Figure 4: Supercritical CliffordCLR pitchfork bifurcation mechanism (Panel A) and 16-world x 8-country controlled nonlinear synthetic benchmark (Panel B).](figures/fig4_zn_h3_16world_bifurcation_landscape.png)

Across `N = 16` disjoint noisy worlds (`128` 60-tick streams; `anchor_drift == 0.0`, `procrustes_orth_err = 9.49e-15`), `living_clr` ranks **#1 across all four reported accuracy metrics** (`overall_acc = 80.5%`, `shifted_acc = 74.0%`, `steady_acc = 83.3%`, `burst_acc = 81.8%`) and `steady_margin = +4.12`, with `collat = 67.9%` vs `22.2%` full-swap, and clears all `5/5` Holm–Bonferroni tests unanimously at the exact 16-world floor **$p_{\text{Holm}} = 7.63 \times 10^{-5}$** against `frozen` (`18.8%` shifted), `direct_overwrite` (`19.3%` burst), `linear_ema` (`+3.44` vs `+4.12` steady margin; `+1.91` vs `+5.04` burst margin), `argmax_ema` (`37.2%` burst), and `full_entity_swap`. Candidly, `win5_majority` achieves slightly higher `overall_amp` (`0.9038` vs `0.9003` for `living_clr`), higher `burst_margin` (`+5.72` vs `+5.04`), and higher `shifted_margin` (`+3.93` vs `+3.58`), while `haar_random` shares `living_clr`'s donor Born amplitudes (`steady_amp = 0.994`, `burst_amp = 0.950`, `overall_amp = 0.900`) because it applies a random orthogonal map to the same CLR donor vector (yielding `25.4%` accuracy).

---

## 6. Complete Honest Negatives, Scope Boundaries & Competing Explanations

Following the Coherence Lattice equal-footing epistemic standard, we preserve five explicit negative findings and mechanistic boundaries:

1. **Online plasticity hurts stationary validation prose (`ZN-H1` Pillar 3):** Static Born-QMPS (`1.7667` NLL) beat online living `CliffordCLR` (`1.8358` NLL, one-sided $p = 0.999994$) on stationary Non-Wiki validation prose (truncated rank `16`, `64`-class alphabet with `38.1%` in-top-63 validation coverage). Living adaptation is justified under non-stationary regime shifts (`ZN-H1` Pillar 2, `ZN-H3`), not stationary corpora.
2. **Held-out unique entity-ID `capital` boundary (`ZN-H2` Test 1):** A compact rank-25 relational bridge fitted on 26 training countries transfers shared geopolitical axes (`currency`, withheld `continent`, `language`) reliably across 5 model families, yet achieved only `0.0%–8.3%` on held-out capital cities (outside Llama-3.1-8B's `4/4` `Brazil -> Portugal` hit), with saved examples showing substitutions toward familiar training capitals such as `Rome`. In addition, general geographic tags in the donor matrix serve as informative proxies for the explicitly withheld `continent` column.
3. **One-shot known-fact edit parity (`ZN-H2` Test 2):** When given a single clean counterfactual edit, converged `CliffordCLR` matches direct static attribute replacement identically in raw target-hit indicators (`19/40 = 47.5%` each; paired `orig_correct -> cf_hit` rate `9/40 = 22.5%`, or `9/24 = 37.5%` conditional on original correctness), with slightly different mean margins (`+4.61` vs `+4.63` nats across 5 models). Dynamical CLR separation emerges strictly under noisy streaming reversals (`ZN-H3`).
4. **Buffered discrete majority baseline (`ZN-H3`):** An explicit 5-tick ring-buffer majority counter with incumbent tie-breaking (`win5_majority`) slightly edged out `living_clr` on raw live hit rate (`64.1%` vs `62.5%` on Llama-3.1-8B; `76.6%` vs `73.4%` on Qwen2.5-7B) and on 16-world dry-run `overall_amp` (`0.9038` vs `0.9003`), `burst_margin` (`+5.72` vs `+5.04`), and `shifted_margin` (`+3.93` vs `+3.58`), while trailing `living_clr` on all four 16-world dry-run accuracy metrics (`78.9%` vs `80.5%` overall, `78.1%` vs `81.8%` burst). We claim no superiority over buffered discrete window voting; our result isolates the complete seeded supercritical `CliffordCLR` continuous-time local ODE (`(c, k)` scalars per bond, zero ring buffer) against all memoryless and matched-trace baselines (`6/6` per-model Holm $p = 0.02344$; joint `12/12` $p = 0.04688$).
5. **Base-model prompt template sensitivity (`Falcon3-7B-Base`):** On `ZN-H2`, `Falcon3-7B-Base` emitted literal fill-in-the-blank underscores (`"____."`) on several continent queries despite positive candidate log-probability margins (`+3.78` nats on `Brazil -> Portugal`).

---

## 7. Reproducibility & Cryptographic Provenance

The reproducer verifies the 10 committed JSON receipt SHA-256 hashes against `paper.json` (zero workstation path leaks), recomputes selected summary metrics and recorded exact sign-flip/Holm–Bonferroni $p$-values from available receipt rows, and can optionally replay pure-NumPy dry runs and regenerate figures by running:

```bash
python3 papers/11_past_future_hankel_living_hippocampus/reproduce.py --replay-dryrun --figures
```

**Reproducer scope caveat:** The R1/R2 reviews did not rerun live GPU inference or the original validation corpus; H2 saves only four example rows per twelve-swap suite and H3 saves aggregate collateral retention without the underlying collateral generations. The raw H2/H3 rows and validation corpus are not retained in the archive, so `reproduce.py` does not independently recompute every table cell, p-value, or figure claim. It verifies the committed receipt hashes, scans for path leaks, recomputes selected summary metrics and recorded Holm values, and optionally replays dry runs/regenerates figures; it cannot reconstruct the missing raw rows.

- **Formal Lean 4 Spine (`project-89/Foundation` `main` @ `ed27b49b3`):** 21 machine-checked Lean 4 theorems across `HankelRealizationEntanglement.lean` (14) and `LivingLatticeArbitrationAndReciprocalFeedback.lean` (7).
- **Source & Receipt Commits (`project-89/platonic-manifolds`, branch `research/living-zeronn`):**
  - `ZN-H1` & `ZN-H2` source lock `498f5eac` -> confirmatory receipts `662711ca`, `93b8eaa7`, `abef3082`.
  - `ZN-H3` source lock `6c4f0f3f` -> confirmatory receipts `e1f24072`.

---

## References

1. B. Balle, X. Carreras, F. M. Luque, and A. Quattoni, *Spectral learning of weighted automata: A forward-backward perspective*, Machine Learning 96(1):33–63, 2014.
2. D. Hsu, S. M. Kakade, and T. Zhang, *A spectral algorithm for learning hidden Markov models*, J. Comput. Syst. Sci. 78(5):1460–1480, 2012.
3. J. P. Crutchfield and K. Young, *Inferring statistical complexity*, Phys. Rev. Lett. 63(2):105–108, 1989.
4. C. Yang, F. C. Binder, V. Narasimhachar, and M. Gu, *Matrix product states for quantum stochastic modeling*, Phys. Rev. Lett. 121(26):260602, 2018.
5. W. F. Stinespring, *Positive functions on C\*-algebras*, Proc. AMS 6(2):211–216, 1955.
6. K. A. Fischer, R. Trivedi, V. Ramasesh, I. Siddiqi, and J. Vučković, *Scattering into one-dimensional waveguides from a coherently-driven quantum-optical system*, Quantum 2:69, 2018.
7. M. A. Lohe, *Non-Abelian Kuramoto models and synchronization*, J. Phys. A 42(39):395101, 2009.
8. P. H. Schönemann, *A generalized solution of the orthogonal Procrustes problem*, Psychometrika 31(1):1–10, 1966.
9. M. Huh, B. Cheung, T. Wang, and P. Isola, *Position: The Platonic Representation Hypothesis*, ICML, 2024.
10. K. Meng, D. Bau, A. Andonian, and Y. Belinkov, *Locating and editing factual associations in GPT*, NeurIPS 35:17359–17372, 2022.
11. S. Holm, *A simple sequentially rejective multiple test procedure*, Scand. J. Stat. 6(2):65–70, 1979.
12. M. Sharpe, *The Platonic Manifold: Coherence Capital Ascent, Algebraic Unification, and Sub-Millisecond Zero-NN Alignment of Language Models*, Coherence Lattice Monograph Series (`project-89/platonic-manifolds`), 2026.
