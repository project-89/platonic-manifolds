# A Molecule Without Its Name

[Read the 26-page draft (v0.5.0)](main.pdf) · [Edit the manuscript](MANUSCRIPT.md) · [Inspect the numbers](evidence.json) · [Review responses](audits/response.md)

## Story Emerging from the Data

This draft maps a **layered cross-modal atlas** by peeling away progressively finer linguistic and chemical cues while keeping the molecular side strictly free of words, names, and labels:

- **Layer 1 · Broad pharmacological class (`MEASURED (Audited)`, `E7c`):** Molecular bond-graph relationships can steer five frozen language models toward a donor drug's therapeutic class (`34.68%` vs `2.03%` wrong-class) after calibration on other named drugs; coarse class prototypes performed even better (`41.01%`).
- **Layer 2 · Individual drug identity & systematic nomenclature (`PRELIMINARY / EXPLORATORY`, `I5` & scaling):** A projection from the 2D bond graph picked out individual name states on 822 held-out drugs (`44.65%` vs `33.33%` chance), though choices rose by only `+15` net decisions and subtracting a spelling-based prediction erased the advantage — reflecting that chemical nomenclature deliberately mirrors structure, so subtracting spelling peels past naming to ask what pure geometry remains underneath.
- **Layer 3 · Bulk physicochemical properties (`PRELIMINARY / EXPLORATORY`, companion studies `I5F`–`I5P` below):** Exploratory studies peeled through anonymous physical-state, hydration, and polarity descriptions outside the locked manuscript replay.
- **Layer 4 · Relative spatial geometry (`PRELIMINARY / EXPLORATORY`, `M2D-L11`–`M2D-L19B` & `M2D-L19A`):** Holding chemical formula and mass fixed, excluding explicit bulk descriptors from the primary molecular representation, and outperforming a 15D descriptor-only control (note that connectivity-sensitive `BertzCT` still varies across `602/900` `L16_FRESH` pairs while the descriptor control stays near chance), moving one substituent around a six-membered aromatic ring traces a disciplined causal progression across frozen `Qwen2.5-7B` and `allenai/OLMo-2-1124-7B`:
  1. **Origin, prefix decay & branch placement (`M2D-L11`, `M2D-L13`, `M2D-L14`, `M2D-L15`, `M2D-L16`):** Blank-prompt replacement stalled at chance in `M2D-L11` and `M2D-L13`; preserving neutral origin or subtracting `mu-cal` passed Format A's primary triplet in `M2D-L14` (`2/9` cut14 gates: `61.83%` add / `76.67%` replace, while Format A's alternate reversed `44.72%–45.00%` and all six Format B full-sentence gates failed `48.57%–51.76%`). `M2D-L15` (`4/6` gates at `cut21`) isolated sharp single-token prefix decay (`79.11% -> 51.37%`, `ρ = -0.90`) and rescued `6/8` full-sentence sets via branch placement (`70.94% / 81.19%`, `+18.72 pp` matched; `cut14` failed). `M2D-L16` (`6/6` gates, `65/65` checks, zero `L8` anchor refitting) replicated on `900` brand-new unseen halogen pairs (`L16_FRESH`) in `Qwen2.5-7B` (`80.54%` immediate; `70.44% / 80.33%` branch-aligned, `6/8` sets) and generalized to `OLMo-2-1124-7B` at `cut24` (`79.56%`; `69.62% / 73.54%` fresh, `69.41% / 73.60%` locked, complementary `6/8` sets; `69.26%` at `cut20`) while directly measuring `~68°–76°` token-role plane rotation.
  2. **Wording-blind frame transport, norm restoration & deconfounded routing (`M2D-L17`, `M2D-L18`):** In `M2D-L17` (`1/6` gates PASS: `W4` PASS `13/13` in `OLMo-2` at `62.22% / 68.21%`, `6/8` sets; `W2` FAIL `12/13` breadth-only in `Qwen` at `57.62% / 66.83%`, `4/8` sets; colon cascades `W1`/`W3` and living-vs-static `W5`/`W6` FAIL), a purely analytical 85-entry local 2D frame atlas from the colon plus 8 strictly disjoint generic prose clauses reduced inter-plane angles by `5.97°–30.41°` across all primary nonempty stems, and diagnostic `α = 1.0` lifted both models to `7/8` sets (`62.56% / 71.33%` Qwen; `67.32% / 67.93%` OLMo-2). In `M2D-L18` (`4/8` gates PASS; exploratory reuse of `L16_FRESH` for `N1/N2/R1/R2`, fresh zero-halogen `L18_BROADER` for `B1/B2`, and fresh free-gen endpoint on reused `L16_FRESH` for `F1/F2`), calibration-only norm restoration cleared both families (`N1` `61.86% / 70.46%`, `N2` `67.49% / 68.89%`, `13/13`, `7/8` sets in both; pure norm restoration at fixed `α = 0.5` already recovered `7/8` breadth in both, `+2.65 / +2.84 pp`), and exact per-`(mol, tok)` float32 norm- & coverage-matched dynamic routing strictly beat constant post-colon direction (`R1` `+2.40 / +8.06 pp`, `R2` `+0.95 / +3.42 pp`, `4/4` both; pure colon-coverage toggle neutral in Qwen `+0.38 / +0.07 pp`, `-2.89 pp` ass penalty in OLMo-2). Initial zero-halogen `L18_BROADER` (`B1`/`B2` FAIL despite causal reversal in all 3 families) traced attenuation to binary `K_topo_general` (`67.06%` offline) and abstract calibration wording, while base-model greedy free generation failed (`F1`/`F2` `0%` parsed first-sentence same-side boilerplate — explicit `"cis"` in `118/360` live Qwen first sentences and `0/360` live OLMo-2 first sentences — even on `oracle_3`).
  3. **Zero-halogen ring-spectral mastery (`M2D-L19B`, `TIER_2_FULL_MASTERY_BOTH`):** Pairing zero-knob pure-physics `K_topo_ring_spectral` (`99.11% / 100.00%` cal CV, `<= 1.62e-12` atom-order invariance) with concrete site-neutral `new_wording` cleared Tier 1 and Tier 2 in both models on **`900` brand-new strictly cross-family-unique zero-halogen pairs (`L19_BROADER_FRESH`)** — `Qwen cut21` **`61.43% / 68.18%`** (`6/8` sets, `T1 9/9`, `T2 14/14`) and `OLMo-2 cut24` **`63.65% / 64.94%`** (`5/8` sets, `T1 9/9`, `T2 14/14`), uniform across `methyl`, `methoxy`, and heteroaromatic `C5N` `pyridyl` (establishing causal transfer of explicitly computed general ring geometry). The ring-free ablation `K_topo_count_glob` already beat binary `old_gen` (`+1.86 pp` Qwen, `+1.22 pp` OLMo-2) before ring-spectral features added `+4.38 / +8.31 pp`; exact 2×2 attribution showed replicated positive synergy (`+4.62 pp` Qwen, `+3.74 pp` OLMo-2; `6/6` fresh families & `5/6` archived families, with OLMo-2 `2-4` negative interaction `-3.08 pp`); independent routing gates failed (`R1_Qwen 3/4`, `R2_OLMo2 2/4` with `const_post_only = 65.50% / 73.32%` beating `dyn_post_only` in OLMo-2 under `new_wording`); and `8/8` living-vs-static CIs crossed zero.
  4. **Instruction-tuned forced-choice jump & closed-loop free generation (`M2D-L19A`):** Moving assistant-only `dyn_post_only` inside official chat templates of `Qwen2.5-7B-Instruct` (`cut21`) and `OLMo-2-1124-7B-Instruct` (`cut24`) on reused `L16_FRESH` passed `4/6` Tier 1 gates (`FG1, FG3, FC1, FC2`) and `1/6` Tier 2 (`FC1` `12/12`: **`80.27% / 83.17%`**, `7/8` sets, `+18.6 pp` over base Qwen; `FC2` `11/12` missing only `>=5/8` breadth at `4/8`, `64.34% / 69.28%`; `FG2`/`FG4` `NO_SIGNAL` at primary `α = 0.75`, with `FG2` counterfactual `const_post_only` reaching `58.89%` vs `50.00%`, `-8.89 pp [-9.44, -8.47]`). On 100% wording-blind `gen_spatial_open`, `FG1` (`58.61%` pd, `33.33%` ex3, `0` both-correct; `0.5` credit covers `122` conflicts and `60` third-class answers) demonstrated causal wording steering with unresolved internal contradictions (`120/120` true para opened `"orth..."` before mid-sentence steering forced `"directly opposite each other"`, scored `"conflict"`, plus `26` missed meta contradictions); on `gen_term_direct` (whose user prompt explicitly names `ortho`, `meta`, and `para`), `FG3` (`56.11% / 42.22%`, `100%` parsed, `100` third-class half-credits, `32/120` clean ortho flips, `0` false flips, beating `const_post_only` by `+6.11 / +8.89 pp`) gave cleaner single-class selection; non-gating `α = 1.0` diagnostics (`75.00% / 66.67%` Qwen & `72.78% / 63.33%` OLMo-2 direct; `58.61%` OLMo-2 open) separated direct greedy decoding-threshold effects from `FG2`'s parser-coverage confound; simultaneous three-way greedy separation remains open; and all six living-vs-static 95% CIs included zero (several `[0, 0]`).

- **HYPOTHESIS** · Whether multi-layer or early-token interventions unlock conflict-free three-way free generation, whether this geometric channel extends beyond 2D planar rings to 3D stereochemistry and chirality, and whether genuine online coupling plasticity (`dK/dt ≠ 0`) separates from frozen spectral geometry under sequential adaptation connect this follow-up to [The Platonic Manifold](../../the_platonic_manifold/main.tex).

## Companion working paper

[From Molecular Graphs to Words (v0.4.0)](structure_to_words/main.pdf) asks which
descriptions a molecular graph can distinguish across pure-physics and
frozen-layer manifolds without causal steering. Teaching ring positions lets a
graph match unseen molecules to those labels and swapping the labels reverses
nearly every choice, yet rephrasing those positions in unfamiliar words
initially erased the advantage under the static word-bag SVD baseline and
recipe-heavy calibration prose. Upgrading the text side to our true
pure-physics ZeroNN language geometry (zero neural networks, zero gradient
descent, zero LLM weights) or frozen `Qwen2.5-7B` inner layers restored
centered text-only matching, and canceling whole-molecule composition onto the
rank-2 familiar plane finally passed the pre-registered unfamiliar-wording
transfer gates in both systems while leaving the static word-bag at chance; a
topological and effective-resistance molecular manifold ordered the ring sites
and lifted descriptive transfer further. High-rank subtraction, clause-local
gauge binding, `Qwen2.5-1.5B`, and companion `M2D-L11`/`L13` steering failed.
The [evidence and replay](structure_to_words/README.md) keep that
**PRELIMINARY / EXPLORATORY** retrieval and geometry study separate from the
causal-steering manuscript above.

## Subsequent experiments

**PRELIMINARY / EXPLORATORY** · The [I5A reference sweep](../../../experiments/molecular_2d_anchors/README.md) halves the 768 pairs while holding the 100,000-node graph and all 903 test drugs fixed. This follow-up reuses the I5 panel. It is separate from the current manuscript and its locked evidence.

**PRELIMINARY / EXPLORATORY** · [I5B](../../../experiments/molecular_2d_coverage/README.md) selects 96 references using molecular geometry. Coverage improved on the primary panel without a clear gain in Qwen or ZeroNN name-state retrieval. A smaller class-matched panel warrants replication. These results remain outside the locked draft.

**PRELIMINARY / EXPLORATORY** · [I5C](../../../experiments/molecular_2d_contrasts/README.md) found a smaller, uncertain gain on 55 new class-matched triples. A controlled spelling comparison gave mixed results. The original exclusions left no unused triples, so this cohort allowed historical structural neighbors. **PROVEN (Lean 4)** · The [margin counterexample](../../../experiments/molecular_2d_contrasts/lean/README.md) establishes a limit of coverage as an objective. These follow-ups remain separate from the manuscript evidence.

**PRELIMINARY / EXPLORATORY** · [I5D](../../../experiments/molecular_2d_differences/README.md) chose 96 anchors to retain local molecular differences. The geometric gain carried over to unseen drugs. Name retrieval showed no clear improvement in either Qwen or ZeroNN. **PROVEN (Lean 4)** · [A two-choice example](../../../experiments/molecular_2d_differences/lean/ROTATION.md) shows why greater separation can accompany two wrong choices. These subsequent results remain outside the locked manuscript.

**PRELIMINARY / EXPLORATORY** · [I5E](../../../experiments/molecular_2d_orientation/README.md) held 96 reference molecules and names fixed and changed only their pairings. After spelling adjustment the primary result on 195 same-stem pairs was inconclusive. In a post hoc check using 376 fixed queries, other-stem rivals were easier to distinguish in both raw spaces. The spelling adjustment chosen on reference folds was smaller than the adjustment used in the manuscript. **PROVEN (Lean 4)** · [Fixed-span identities](../../../experiments/molecular_2d_orientation/lean/README.md) specify the geometric invariants of this comparison. These results remain separate from the locked manuscript.

**PRELIMINARY / EXPLORATORY** · [I5F](../../../experiments/molecular_2d_properties/README.md) removed molecular names from both sides. With 96 labeled references, Qwen chose the correct anonymous appearance phrase in 114/192 comparisons within the same physical state. The primary margin cleared the state-preserving shuffle control. Direct descriptors were competitive, and an exploratory restriction to identical form words reduced the advantage. ZeroNN's mean margin improved but accuracy stayed close to chance. **PROVEN (Lean 4)** · [The paired identity](../../../experiments/molecular_2d_properties/lean/README.md) separates between-group and within-group margins. These results remain outside the locked draft.

**PRELIMINARY / EXPLORATORY** · [I5G](../../../experiments/molecular_2d_hydration/README.md) used 96 paired references to fit a map from 2D structures to one way of describing experimental hydration energy. With a second wording, Qwen assigned the descriptions correctly on 89/121 new pairs and 75/121 in reverse. With two favorable transfers the scores were 58/83 and 43/83. Calculated logP alone ordered 104/121 correctly. These are supervised assignments of five authored bands. The experiment provides no generation or steering evidence.

**PRELIMINARY / EXPLORATORY** · [I5H](../../../experiments/molecular_2d_hydration_matched/README.md) matched on size and calculated logP in 19 new pairs with favorable transfer energies derived from measured Henry solubilities. Qwen assigned 14 and 15 pairs correctly using the original wordings, then 12 and 8 with two new wordings. Neither joint test cleared the locked criteria. Keep this result as a limit on generalization across language, separate from steering.

**PRELIMINARY / EXPLORATORY** · [I5I](../../../experiments/molecular_2d_hydration_families/README.md) averaged twelve changes of wording before deciding each pair. The supervised Qwen map matched 29/43 new indirect estimates (68.80% weighted, reference-swap tail 0.043), including 15/20 reversals of logP order. Separate direct measurements gave 4/7. Ordinary descriptors reached 79.58% with Qwen and 69.29% with ZeroNN. Adaptive coordinates reached 50.10% with ZeroNN. The result concerns assignment of anonymous physical descriptions. Keep it separate from the intervention evidence and from the manuscript replay.

**PRELIMINARY / EXPLORATORY** · [I5J](../../../experiments/molecular_2d_hydration_residual/README.md) found that a map fitted on ordinary descriptors alone assigned paired descriptions correctly in 32 of 39 new indirect comparisons with Qwen. Removing fitted descriptor predictions from adaptive coordinates left 21/39. Removing their entire slope span left 24/39. Adding these residuals to descriptors gave 32/39 and 31/39. Standalone ZeroNN showed no incremental benefit either. The five direct pairs remain separate. The finding supports a supervised structure-to-description association. The tested adaptive coordinates have no demonstrated advantage over ordinary descriptors. Keep this exploratory follow-up outside the frozen intervention replay.

**PRELIMINARY / EXPLORATORY** · [I5K](../../../experiments/molecular_2d_hydration_language/README.md) held the I5J molecular descriptors fixed and changed the evaluation wording. Standalone ZeroNN and Qwen each assigned 32/39 pairs correctly. Order alone gave 31/39. The adaptive molecular chart gave ZeroNN 23/39 in a separate follow-up. Unfitted adaptive-to-ZeroNN neighborhood alignment was positive on both indirect panels. After removing shared energy bands, the remaining agreement varied between panels. Present this as a limit on the interpretation of supervised transfer. No new causal intervention or full-space rotation is established. Keep this follow-up separate from the frozen manuscript replay.

**PRELIMINARY / EXPLORATORY** · [I5L](../../../experiments/molecular_2d_hydration_multi/README.md) tests a second physical property. Unfitted neighborhoods agree on both tasks, but random tokens reproduce the coarse agreement. The supervised adaptive map to ZeroNN matches 13/13 hydration pairs and just 7/20 melting pairs. Two numerical ranks give 12/13 and 16/20. Mass alone orders 19/20 melting pairs. Use this as a boundary on the interpretation of a shared geometry. The two tests share 17 molecules and provide no additional evidence of causal steering.

**PRELIMINARY / EXPLORATORY** · [I5M](../../../experiments/molecular_2d_hydration_balance/README.md) found a limit to the I5L interpretation. On 50 directly measured molecules with mass order balanced, ZeroNN wording chosen by text-only calibration gave 7/16 melting and 8/18 hydration assignments. The original wording on these same pairs gave 8/16 and 13/18. Neither direct neighborhood comparison passed. A larger, separate indirect panel showed coarse similarity that did not survive adjustment for band equality and order. These checks concern assignment and geometry, without a new intervention.

**PRELIMINARY / EXPLORATORY** · [I5N](../../../experiments/molecular_2d_hydration_split/README.md) reused I5M to compare a shared alignment with separate property maps. The reference fits improved. Direct hydration rose from 8/18 to 11/18 and melting stayed 7/16. Neither paired gain passed the locked screen. Do not count these tests as new molecules or infer that the properties interfere in a shared language space.

**PRELIMINARY / EXPLORATORY** · [I5O](../../../experiments/molecular_2d_hydration_continuous/README.md) compared distances within matched property bands without a fitted map or LLM. Of 47 reused direct molecules, one group of 12 accounted for nearly all the structure–hydration alignment. ZeroNN identified the nearer printed temperature 71.5% of the time. Keeping only the numbers gave 71.2% in a post hoc check. Neither property showed all three links between molecular structure, measurement and description. Keep these explicit-value comparisons separate from molecular queries that supply no donor text.

**PRELIMINARY / EXPLORATORY** · [I5P](../../../experiments/molecular_2d_hydration_external/README.md) found structure–hydration agreement among previously unscored molecules. It predicted relative hydration weakly through a fixed verbal contrast. The strict panel gave CKA 0.1192 (tail 0.008) and ordering accuracy 54.17% versus 56.91% for rank alone. Fixed molecular edges gave similar alignment. The broader sample passed both association screens without demonstrating a ZeroNN advantage. The study uses reference supervision and no LLM. It supplies no new evidence for causal steering or unique cross-domain geometry.

**PRELIMINARY / EXPLORATORY** · [M2D-L4](../../../experiments/molecular_2d_domain/README.md)
changed the domain of ZeroNN text while holding the molecular queries,
token vocabulary and reference pairs fixed. Chemistry improved English
Top-10 from 15.31% to 17.97% at 10M tokens and 1,024D. The paired
advantage over weighted counts was uncertain. First place, the overall
ranking and transfer to a second editorial source showed no advantage
over general writing. This is an exploratory shortlist result on
previously studied panels. It used no LLM and sits outside the locked
manuscript evidence. [Inspect the cutoff](../../../results/molecular_2d_domain/comparison.html).

**PRELIMINARY / EXPLORATORY** · [M2D-L5 paper note and figure](LANGUAGE_SCALE.md)
test anonymous description retrieval on 512 new molecules with no LLM.
Shuffling reference pairs lowered Top-10 from 15.14% to 4.88%. Shuffling
words inside chemistry articles left 15.53%. Broader science also reached
15.53%, and weighted counts reached 18.36%. More language dimensions
helped across domains. A larger chemistry library gave no clear gain.
The earlier discussion advantage did not replicate. The best possible
rotation of full centered chemistry directions reached mean cosine 0.542.
This follow-up sits outside the locked manuscript evidence.

**PRELIMINARY / EXPLORATORY** · [M2D-L6 paper note and figure](AUTHOR_TRANSFER.md)
change the writer and extend language width to 4,096 dimensions.
With structure-only queries, Top-10 reached 31.25% on ChEBI ↔ NCIt
and 14.96% on ChEBI ↔ Wikipedia, versus 9.66% and 8.03% with
shuffled reference pairs. Weighted counts reached 32.39% and
14.23%. The extra width helped clearly only on the earlier English
sets. In a post hoc check the fit lost its advantage against the
closest structural rival. This follow-up is outside the locked
manuscript evidence. [Explore the results](../../../results/molecular_2d_crosswidth/comparison.html).

**PRELIMINARY / EXPLORATORY** · [M2D-L7 paper note and figure](ONE_ATOM.md)
ask if a one-atom difference can select between sentences with
the same words. Plain pooling tied. With supplied roles, ordinary
reference prose reached 47.16% forced assignment and systematic
names reached 74.34%. Targeted spelling swaps reduced the latter
to 15.28% post hoc. Direct labeled structural contrasts recovered
722/723 pairs. These tests sit outside the locked manuscript
evidence. [Compare the readouts](../../../results/molecular_2d_minimal_pairs/comparison.html).

## Replay without a GPU

Run in the leaf repository at the manuscript commit. The historical `v0.1.0` source experiments (`E7c`, `I5`, scaling) were present at `d91a2ae36e9eca4e997e75bfc03ed13330cda2ef`; `M2D-L11`/`L13`/`L14` from `f6266f3378c3857a14c7ee1bae2da3270b48766d`; `M2D-L15` from `73e7960fcb3838481328b52f3cc6dc3655280aed`; `M2D-L16` from `a794cbafbed5c09492745d6a6b21452f13e1ee74` (execution `42d702c414a33dcb5b18b803d02aa6790b27a3aa`); `M2D-L17` from `387e58ce9f09ee966d9bc13023f0cecd116ff7a9` (execution `aa4308d51da5c4d1cc8f2e185d5b40cb3b5d62c5`); `M2D-L18` from `9f7bf5d5ec1791dacd29ca1ba87e360a50047c5f` (execution `c30af67665fe80eb818765059c863d70889beb73`); `M2D-L19A` from `30ff5cb7c68984787ea61538cb2f49bc48ec178e` (execution `3fd6a60dab68c549dab509a8320289dc1e118c07`); and `M2D-L19B` from `2bfbd38f7b4f58c0a1c222a1eaa5bfc6cd5f616b` (execution `eff3a9430851700db9b26ee78354a99f8cb93d6b`) onward. The CPU replay uses local receipts and needs no model, credentials, GPU or network once dependencies are installed.

```sh
paper=papers/drafts/molecular_geometry
uv run --no-project --python 3.11 --with numpy==2.4.6 --with scipy==1.17.1 --with rdkit==2025.9.1 \
  python -B "$paper/reproduce.py"
```

The default checks [evidence.json](evidence.json) byte for byte, including the pinned source digests. With `--json` it writes the recomputed document to standard output. Keep single-thread BLAS for exact numerical comparison. The manuscript is an authored interpretation, with plots drawn from the JSON. The replay checks data, not prose.

| Section | Record and scope |
| --- | --- |
| 3 · MEASURED (Audited) | [E7c](../../../experiments/zero_nn_e7_frontier/README.md) and [conditional original review](../../../audits/OPUS_ADVERSARIAL_VERIFICATION_E7_2026-11-27.md). Validation selection, full-pair hit rates, McNemar tests and paired bootstrap replay from archived hits. Missing IDs prevent independent rescoring and reconstruction of the two subset tests in [the original report](../../../audits/FINDINGS_E7.md). |
| 4–6 · PRELIMINARY / EXPLORATORY | [I5 protocol](../../../experiments/molecular_2d_replication_gpu/PROTOCOL.md), [reviews](../../../experiments/molecular_2d_replication_gpu/REVIEW.md) and [archive](../../../results/molecular_2d_replication_gpu/receipts.sha256). Replay from per-trial scores, including the first stem triple, switches, Holm family, paired intervals and the separate atlas comparison. No new inference. |
| 7 · PRELIMINARY / EXPLORATORY | [Scaling grid](../../../experiments/molecular_2d_matrix/README.md). Recompute Table 2, the 512-dimensional comparison and the neighbor vote from rank rows. Compute the obstruction from stored cosines. The solver discussion uses the source report. |
| 8 & Appendix D · PRELIMINARY / EXPLORATORY | Positional-isomer causal steering progression in frozen `Qwen2.5-7B` and `OLMo-2-1124-7B` (base & Instruct): [M2D-L11](../../../experiments/molecular_2d_llm_positions/README.md) ([receipts](../../../results/molecular_2d_llm_positions/receipts.sha256)), [M2D-L13](../../../experiments/molecular_2d_composition_cancellation/README.md) ([receipts](../../../results/molecular_2d_composition_cancellation/receipts.sha256)), [M2D-L14](../../../experiments/molecular_2d_zero_mean_steering/README.md) ([protocol](../../../experiments/molecular_2d_zero_mean_steering/PROTOCOL.md), [receipts](../../../results/molecular_2d_zero_mean_steering/receipts.sha256)), [M2D-L15](../../../experiments/molecular_2d_prefix_ablation/README.md) ([protocol](../../../experiments/molecular_2d_prefix_ablation/PROTOCOL.md), [results](../../../experiments/molecular_2d_prefix_ablation/RESULTS.md), [receipts](../../../results/molecular_2d_prefix_ablation/receipts.sha256)), [M2D-L16](../../../results/molecular_2d_cross_generalization/README.md) ([protocol](../../../experiments/molecular_2d_cross_generalization/PROTOCOL.md), [results](../../../results/molecular_2d_cross_generalization/RESULTS.md), [fresh_pairs.json](../../../results/molecular_2d_cross_generalization/fresh_pairs.json), [receipts](../../../results/molecular_2d_cross_generalization/receipts.sha256)), [M2D-L17](../../../results/molecular_2d_wording_blind/README.md) ([protocol](../../../experiments/molecular_2d_wording_blind/PROTOCOL.md), [results](../../../results/molecular_2d_wording_blind/RESULTS.md), [receipts](../../../results/molecular_2d_wording_blind/receipts.sha256)), [M2D-L18](../../../results/molecular_2d_wording_blind_v2/README.md) ([protocol](../../../experiments/molecular_2d_wording_blind_v2/PROTOCOL.md), [results](../../../results/molecular_2d_wording_blind_v2/RESULTS.md), [receipts](../../../results/molecular_2d_wording_blind_v2/receipts.sha256)), [M2D-L19B](../../../results/molecular_2d_broader_scaffolds/README.md) ([protocol](../../../experiments/molecular_2d_broader_scaffolds/PROTOCOL.md), [results](../../../results/molecular_2d_broader_scaffolds/RESULTS.md), [receipts](../../../results/molecular_2d_broader_scaffolds/receipts.sha256)), and [M2D-L19A](../../../results/molecular_2d_free_gen/README.md) ([protocol](../../../experiments/molecular_2d_free_gen/PROTOCOL.md), [results](../../../results/molecular_2d_free_gen/RESULTS.md), [receipts](../../../results/molecular_2d_free_gen/receipts.sha256)). Always verifies all tracked JSON receipts and tracked free-generation transcripts (`M2D-L18` `F1`/`F2`, `M2D-L19A` `FG1`–`FG4` + `α=1.0` & secondary cuts), recomputes all pre-registered gates, contrasts, and 2×2 synergies directly from locally archived raw `.npz` arrays when present, and supports optional `M2D_MOL_NPZ` / `M2D_L16_MOL_NPZ` / `M2D_L17_MOL_NPZ` / `M2D_L18_MOL_NPZ` / `M2D_L19B_MOL_NPZ` / `M2D_L19A_MOL_NPZ` end-to-end replay. |
| 9 · PRELIMINARY / EXPLORATORY | [English descriptions](../../../experiments/molecular_2d_subspace/README.md) and [fresh functional comparison](../../../experiments/molecular_2d_replication/README.md). Context from earlier studies outside the draft replay. |
| Appendix C · PRELIMINARY / EXPLORATORY | Development history from [I1](../../../experiments/molecular_2d_intervention/README.md), [I2](../../../experiments/molecular_2d_sites/README.md), [I3](../../../experiments/molecular_2d_names/README.md), [I4](../../../experiments/molecular_2d_triples/README.md) and [the size pilot](../../../experiments/molecular_2d_gpu/README.md). The 14B fresh test is absent. No pilot serves as a replacement. |

### Per-model class results

**MEASURED (Audited)** · Successful completions out of the same 79 donor–base pairs per row. The paired bootstrap resamples pairs with their five recipients together. The table gives raw counts from the selected arms in `e7c.per_model`.

| Recipient | Graph | Wrong class | Name features | Nearest class center |
| --- | ---: | ---: | ---: | ---: |
| Falcon3-7B | 44 | 0 | 43 | 43 |
| Gemma-2-9B | 42 | 2 | 39 | 46 |
| Llama-3-8B | 28 | 4 | 23 | 33 |
| Mistral-7B | 16 | 2 | 12 | 23 |
| Qwen2.5-7B | 7 | 0 | 5 | 17 |
| Total over 395 completions | 137 | 8 | 122 | 162 |

### Formal scope

**PROVEN (Lean 4)** · [Isometry.lean](../../../experiments/molecular_2d_matrix/lean/Isometry.lean) bounds simultaneous fit error and gives a perfect-retrieval counterexample. [AllRoles.lean](../../../experiments/molecular_2d_replication_gpu/lean/AllRoles.lean) proves the cyclic control identity and the constant-choice case. Their premises and limits are documented [here](../../../experiments/molecular_2d_matrix/lean/README.md) and [here](../../../experiments/molecular_2d_replication_gpu/lean/README.md). The CPU replay checks source hashes. The kernel checks are separate. Supply a Foundation checkout with prebuilt Mathlib at `6c11e65e3b7e018e47bd25559e6f657146140a76`.

```sh
python3 -B experiments/molecular_2d_matrix/lean/check.py --foundation "$FOUNDATION"
python3 -B experiments/molecular_2d_replication_gpu/lean/check.py --foundation "$FOUNDATION"
```

Neither theorem establishes an empirical model result.

## Rebuild the figures and paper

The Markdown is the source. Horizontal rules separate pages. The plot functions in [build.py](build.py) write the eleven inline PNGs and draw the same graphics directly into the PDF. Figure 3 starts with three [ChEMBL 37](https://chembl.gitbook.io/chembl-interface-documentation/about) records, including each structure's ID. The source subset and derived drawings retain [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/).

```sh
paper=papers/drafts/molecular_geometry
uv run --no-project --python 3.11 --with rdkit==2025.9.1 \
  python -B "$paper/molecules.py"
uv run --no-project --python 3.12 --with reportlab==4.4.10 \
  python -B "$paper/build.py"
```

The first command is optional if the three drawings are already present. The second needs Poppler's `pdftoppm` and Georgia with Arial on macOS or DejaVu Serif and Sans on Linux. Font metrics change line breaks. This draft was rendered and inspected on macOS.

## Release boundary

This directory holds a local working draft for review after the flagship. [paper.json](paper.json) stages the v1 fields with an intentionally unreleased status. The portal accepts owner-reviewed releases only. Keep the draft nested outside discovery. Before release confirm byline and licensing, refresh evidence and publication metadata, and arrange registration of the leaf Lean declarations for portal verification. The two editorial reviews are scoped critiques, independent of publication approval. The [program brief](../../../docs/PLATONIC_FOLLOW_UPS.md) tracks this manuscript separately from EEG and 3D.
