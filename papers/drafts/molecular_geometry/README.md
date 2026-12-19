# A Molecule Without Its Name

[Read the 19-page draft (v0.4.0)](main.pdf) · [Edit the manuscript](MANUSCRIPT.md) · [Inspect the numbers](evidence.json) · [Review responses](audits/response.md)

## Story Emerging from the Data

**MEASURED (Audited)** · Molecular relationships can steer a frozen language model toward a drug class after calibration with other named drugs. A coarse class representation worked even better.

**PRELIMINARY / EXPLORATORY** · A projection from the bond graph also picked out individual name states on a fresh drug panel, though little reached the answer and subtracting a spelling-based prediction erased the advantage. Removing drug names altogether by moving a single halogen around a fixed-formula benzene ring across 900 locked isomer pairs in frozen `Qwen2.5-7B` (`M2D-L11`, `M2D-L13`, `M2D-L14`, `M2D-L15`) isolated and then resolved a sharp causal boundary: blank-prompt replacement stalled at chance in `M2D-L11` (4,095-reference 32D fit; `99.89%` same-choice calibrated primary / `88.44%` pooled at `cut14`, `68.28%` calibrated / `100.0%` raw at `cut7`), failed primary `cut7` in `M2D-L13` (`0/3` gates, `47.00% / 46.89%`) and collapsed to `100.0%` same-choice at diagnostic `cut14` (`50.00%` ind despite `69.67%` paired). In `M2D-L14`, preserving the neutral residual origin (`Gate S3-topo`: `61.83%` individual / `71.00%` paired, swap `34.89%`) or subtracting a single zero-molecule calibration-origin pass (`Gate S4-A`: individual rose `50.00% -> 76.67%` while preserving `83.22%` paired assignment, swap `22.39%`) passed two of nine pre-registered gates at `cut14` on Format A's primary triplet (with exploratory `cut21` additive reaching `87.33% / 96.67%`, swap `10.50%`), yet Format A's alternate unfamiliar triplet reversed below chance (`44.72%`, `45.00%`, `44.06%`) and all six full-sentence `Format B` pooled gates failed (`48.57%–51.76%`). In `M2D-L15` (batch-60 matched across all baselines, 3-row tiled oracles and molecular arms; `4/6` gates PASS across both depths, all four at `cut21`: `P1`, `P2`, `P3`, `P5`; `2/6` FAIL: `P4`, `P6`), a controlled prefix-length ablation at `cut21` identified a position-dependent limitation: single-token steering attenuated sharply after a single intervening shared token (`79.11% -> 51.37% -> 47.56% -> 48.02% -> 47.20%`, Spearman `ρ = -0.90`, `P1` & `P2` PASS; fixed-`K=0` vector `79.11% -> 52.94% -> 50.55%`) and failed cross-position transfer (`2 × 2` factorial `cal K=10` at `inj K=0`: `51.17% [50.06, 52.28]` individual, `50.85% [49.19, 52.52]` paired, oracle `50.0%`). Persistent-stream broadcasting rescued `K=10` on the shared-frame panel (`P3` PASS: `62.93% / 71.93%`, `+15.72 pp`, though `d_prim` reversed to `40.33%`) but failed wording-blind on heterogeneous `Format B` (`P4` FAIL: `53.30% / 56.90%`, oracle `50.00%`), whereas set-level branch placement with position-matched recalibration brought five additional unmodified locked `M2D-L9` full-sentence sets above threshold (`6/8` passing overall, including `b4` which already passed at the colon; `P5` PASS: `70.94% / 81.19%`, swap `31.13% / 22.18%`, matching the batch-60 exact text oracle on individual `70.94% vs 70.83%` and exceeding it on paired `81.19% vs 75.00%`, `+18.72 pp` on matched `full_mean_lp`; misses `a2 = 53.7%` and `a4 = 51.1%`). Historical `cut14` failed (`P6`: `53.04% / 53.25%`). In `M2D-L16` (`6/6` pre-registered gates PASS, `65/65` checks, locked commit `42d702c414`, zero refitting of the frozen `L8` 4,095-anchor manifold, `0.0` anchor drift, `27/27` exact `0.0` GPU parity checks, `60/60` bit-exact shared `Qwen2.5-7B` arrays vs `M2D-L15`), 900 brand-new unseen isomer pairs (`L16_FRESH`, 1,800 molecules, 900 unique scaffolds from 22 never-previously-scanned PubChem shards excluding all `125,652` historical keys and `78,068` scaffolds across `M2D-L1..L9`) gave fresh-panel replication with comparable performance in `Qwen2.5-7B` at `cut21` (`G1` PASS: `80.54% / 91.89%`; `G2` PASS: `70.44% / 80.33%`, `+17.90 pp` matched, same `6/8` passing sets including `b4`, without claiming a formal equivalence proof of zero overfitting) and generalized across families to `allenai/OLMo-2-1124-7B` (`Olmo2ForCausalLM`, post-norm + QK-norm, cl100k BPE, 32 layers, `d = 4096`, 4T-token `OLMo-mix-1124` + `Dolmino-mix-1124` open training mix; without claiming proven zero-overlap web-corpus independence) at matched 75% depth `cut24` (`G3` PASS: `79.56% / 89.52%`, `d_prim = 99.4%`; `G4` PASS: `79.56% -> 56.27% -> 51.41% -> 50.33% -> 55.54%`, `K0 - K10 = +24.02 pp`, `ρ = -0.70`; `G5` PASS on `L16_FRESH`: `69.62% / 73.54%`, `+22.45 pp` matched, beating batch-60 oracle `68.75% / 70.83%`; `G6` PASS on locked `L9`: `69.41% / 73.60%`, `+21.44 pp` matched) and at secondary 62.5% depth `cut20` (`69.26% / 73.11%`). Cross-family mechanics diverged cleanly (`OLMo-2` fixed-`K=0` survived `K=1` at `78.98% / 90.96%` and `K=3` at `58.22%` before dipping to `48.77%` at `K=6`; cross-position `cal K=10` at `K=0` scored `68.89% / 80.59%`; `K=10` persistent streaming reversed to `43.48% [42.69, 44.26]`; and branch placement produced a complementary `6/8` breadth profile passing 6 of 7 nonempty-stem primary sets `a1, a2, a3, b1, b2, b3` — 5 newly crossing 55% individual since `a1` already scored `58.11%` on `L16` / `57.44%` on `L9` at the colon where no Block 2 single-token swap arm ran — while `a4 = 31.6%` and `b4 = 40.2%` inverted). Directly measured 2D inter-plane principal angles confirmed ~68°–76° token-role rotation in both models (`K=0` vs `K=10`: `70.42° / 75.52°`, cos `+0.298` in `Qwen cut21`; `67.89° / 74.39°`, cos `+0.315` in `OLMo-2 cut24`; `K=1`: `40.4° / 50.9°` and `45.6° / 49.9°`; `K=3` OLMo-2 cos `+0.301`; primary nonempty Block 3 stems `58°–85°` from colon; OLMo-2 `familiar` control `43.32° / 53.31°`). Across every passing static-controlled gate (`G1, G2, G3, G5, G6`), descriptive static topology matched live query insertion (`80.78%` vs `80.54%`, `70.66%` vs `70.44%`, `79.44%` vs `79.56%`, `70.26%` vs `69.62%`, `69.86%` vs `69.41%`), wording-blind colon steering stayed weak or inconsistent (`52.08%` Qwen single; `44.94%` OLMo-2 single; `55.07%` OLMo-2 colon stream), and `a4` failed in both families. **HYPOTHESIS** · Whether the steering channel can bridge ~70° syntactic-role rotations wording-blind without per-set branch calibration, extend to new chemical families and free generation, and isolate live query plasticity from frozen-anchor topology connects this follow-up to [The Platonic Manifold](../../the_platonic_manifold/main.tex).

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

Run in the leaf repository at the manuscript commit. The historical `v0.1.0` source experiments (`E7c`, `I5`, scaling) were present at `d91a2ae36e9eca4e997e75bfc03ed13330cda2ef`; the `M2D-L11`, `M2D-L13`, and `M2D-L14` archives are present from `f6266f3378c3857a14c7ee1bae2da3270b48766d` onward; the `M2D-L15` prefix-length and persistent-stream ablation archives are present from `73e7960fcb3838481328b52f3cc6dc3655280aed` (`73e7960`) onward; and the `M2D-L16` fresh-panel and cross-family (`OLMo-2-1124-7B`) archives are present from `a794cbafbed5c09492745d6a6b21452f13e1ee74` (`a794cba`, locked execution commit `42d702c414a33dcb5b18b803d02aa6790b27a3aa`) onward. The CPU replay uses local receipts and needs no model, credentials, GPU or network once dependencies are installed.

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
| 8 & Appendix D · PRELIMINARY / EXPLORATORY | Positional-isomer causal steering progression in frozen `Qwen2.5-7B` and `OLMo-2-1124-7B`: [M2D-L11](../../../experiments/molecular_2d_llm_positions/README.md) ([receipts](../../../results/molecular_2d_llm_positions/receipts.sha256)), [M2D-L13](../../../experiments/molecular_2d_composition_cancellation/README.md) ([receipts](../../../results/molecular_2d_composition_cancellation/receipts.sha256)), [M2D-L14](../../../experiments/molecular_2d_zero_mean_steering/README.md) ([protocol](../../../experiments/molecular_2d_zero_mean_steering/PROTOCOL.md), [receipts](../../../results/molecular_2d_zero_mean_steering/receipts.sha256)), [M2D-L15](../../../experiments/molecular_2d_prefix_ablation/README.md) ([protocol](../../../experiments/molecular_2d_prefix_ablation/PROTOCOL.md), [results](../../../experiments/molecular_2d_prefix_ablation/RESULTS.md), [receipts](../../../results/molecular_2d_prefix_ablation/receipts.sha256)) and [M2D-L16](../../../results/molecular_2d_cross_generalization/README.md) ([protocol](../../../experiments/molecular_2d_cross_generalization/PROTOCOL.md), [results](../../../results/molecular_2d_cross_generalization/RESULTS.md), [fresh_pairs.json](../../../results/molecular_2d_cross_generalization/fresh_pairs.json), [receipts](../../../results/molecular_2d_cross_generalization/receipts.sha256)). Verifies all tracked JSON receipts (plus locally archived `.npz` arrays when present), recomputes all nine pre-registered M2D-L14 gates, all six pre-registered M2D-L15 gates, and all six pre-registered M2D-L16 gates (65/65 checks, matched `full_mean_lp` gains, per-set `a1..b4` accuracies, Block 1 decay & fixed-`K=0` & `2 × 2` factorial arms, all batch-60 oracles, `OLMo-2 cut20` diagnostic, exact `0.0` `b4` diffs, bit-exact 54,000-score L15/L14 Format B parity, and 60/60 bit-exact shared `Qwen2.5-7B` L16/L15 unpatched/oracle arrays) directly from `raw/part_s_steer.npz`, `raw/part_prefix_ablation.npz`, and `raw/part_cross_gen.npz` when archived locally, and supports optional `M2D_MOL_NPZ` and `M2D_L16_MOL_NPZ` end-to-end replay. |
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

The Markdown is the source. Horizontal rules separate pages. The plot functions in [build.py](build.py) write the eight inline PNGs and draw the same graphics directly into the PDF. Figure 3 starts with three [ChEMBL 37](https://chembl.gitbook.io/chembl-interface-documentation/about) records, including each structure's ID. The source subset and derived drawings retain [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/).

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
