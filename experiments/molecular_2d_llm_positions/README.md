# M2D-L11 · Can 2D Positional Isomers Rotate Into Frozen LLM Inner Layers?

## Story Emerging from the Data

We tested whether moving a single atom around a benzene ring—keeping the chemical
formula and exact mass completely identical—could be translated from our pure-physics
2D molecular manifold straight into the hidden layers of a frozen language model
(`Qwen2.5-7B` and `Qwen2.5-1.5B`). We calibrated the rotation using only chemical
position terms (*ortho*, *meta*, *para*), then asked three progressively harder
questions on completely unseen molecular families: does the language model itself
connect those terms to ordinary descriptions like *adjacent* and *opposite*, can a
rotated molecular structure pick the right unfamiliar description in hidden space,
and can injecting that molecular vector into a blank prompt causally steer the
model's own word choices?

**All three pre-registered primary tests failed at our locked halfway layer.**
Neither model cleared the bar for zero-shot transfer to unfamiliar wording or live
causal steering at the middle layer.

Yet the depth diagnostics uncovered **why** it behaved that way—and exposed three
sharp mechanistic clues that reshape what to try next:

1. **Connecting *ortho* to *adjacent* depends sharply on depth and readout.**
   On the primary last-token readout, `Qwen2.5-7B` already placed the intended
   mapping first on raw scores halfway through the network, yet remained modest
   after centering until three-quarters depth (`last_L21`), where centered
   accuracy climbed cleanly to first place across all three terms. The smaller
   model struggled on the primary halfway and late last-token readouts, though
   alternate readouts (`last_L7` and sink-stripped `mean_L14`) did reach first
   place on centered definitions.
2. **Molecular geometry clearly rotated onto taught chemical labels inside the LLM,
   and reversed cleanly when we lied.** On familiar *ortho / meta / para* labels,
   the molecular graph strongly beat shuffling and reversed dramatically when we
   exchanged the calibration words—confirming that the molecular manifold really does
   map cleanly into the model's hidden space. On unfamiliar wording at the deeper
   layer, a tiny positive signal appeared and flipped under label swapping, but
   remained far too weak to pass.
3. **A clean steering channel exists early, suggesting a testable hypothesis for
   why molecular steering stalled.** When we tested the model's *own* clean
   position vector as an oracle ceiling, injecting it a quarter of the way
   through the larger model steered its unfamiliar continuations strongly—proving
   that a single residual-stream vector *can* push the model toward *adjacent*
   vs. *opposite*. By contrast, our molecular calibration sentences spent most of
   their text listing carbon, hydrogen, nitrogen, ring, and bond counts; one
   natural **hypothesis** (not yet isolated by a dedicated ablation here) is that
   the global orthogonal rotation spent most of its capacity matching composition
   rather than the subtle ring-position direction.

**What this tells us to try next:** Separate composition from position before
fitting the rotation. Either calibrate on **within-scaffold isomer differences**
(subtracting partner molecules so composition cancels out identically) or strip
the composition filler from the calibration prompts and target the late alignment
layer and early steering layer directly in a fresh preregistered test.

---

## Technical Details & Receipts

**PRELIMINARY / EXPLORATORY · M2D-L11** · Locked pre-run commit
`d48774c4db6747093c2b967b468635e1a4a65539` · Pre-run bundle SHA-256
`33c44b8e69b1a7f56e00931312f8dbfad496bf2d970a2545afffbbd36135bccc` ·
[Protocol](PROTOCOL.md) · [Summary JSON](../../results/molecular_2d_llm_positions/summary.json) ·
[SHA-256 receipts](../../results/molecular_2d_llm_positions/receipts.sha256).

* **Primary gate verdicts (locked `L14` / `cut14`):**
  * `Qwen2.5-7B` (`d149729398`): `gate_a_ruler = False`, `gate_b_alignment = False`, `gate_c_steering = False`.
  * `Qwen2.5-1.5B` (`8faed761d4`): `gate_a_ruler = False`, `gate_b_alignment = False`, `gate_c_steering = False`.
* **Mandatory causal-injection parity checks (`cut14` and `cut7`, both models):**
  Exact `noop = 0.0`, `prefix = 0.0`, `before = 0.0`, `head = 0.0`, `zero_change > 0` (`79.44–220.09`).

### Part A · Frozen LLM Text-Only Diagnostic Ruler (Exact `M2D-L10` 15 Fresh Triplets)

| Model & Readout | `L10` Raw (Rank) | `L10` Centered (Rank) | Centered `O / M / P` | `L9` Centered | `Example` Centered | Ring Metric (`fam / L10`) |
|---|---:|---:|---|---:|---:|---|
| `Qwen2.5-7B` `last_L7` | 51.11% (3/6) | 45.56% (6/6) | 50.0 / 46.7 / 40.0% | 43.75% | 83.33% | `False / False` |
| **`Qwen2.5-7B` `last_L14` (primary)** | **52.22% (1/6)** | **57.78% (3/6)** | 66.7 / 50.0 / 56.7% | 45.83% | 66.67% | `False / False` |
| `Qwen2.5-7B` `last_L21` (diag) | 52.22% (2/6) | **70.00% (1/6)** | **76.7 / 70.0 / 63.3%** | **64.58%** | **83.33%** | `False / False` |
| `Qwen2.5-7B` `mean_L21` (diag) | 53.33% (1/6) | 61.11% (2/6) | 66.7 / 66.7 / 50.0% | 62.50% | 50.00% | `True / False` |
| `Qwen2.5-1.5B` `last_L14` | 50.00% (4/6) | 47.78% (5/6) | 50.0 / 53.3 / 40.0% | 37.50% | 83.33% | `False / False` |
| `Qwen2.5-1.5B` `last_L21` | 50.00% (6/6) | 43.33% (5/6) | 30.0 / 56.7 / 43.3% | 50.00% | 100.0% | `False / False` |
| `Qwen2.5-1.5B` `mean_L14` | 51.11% (3/6) | 66.67% (1/6) | 70.0 / 70.0 / 60.0% | 54.17% | 50.00% | `False / False` |

### Part B · Molecular Manifold → Frozen LLM Alignment (900 Fresh `L9` Pairs, 4,095 `L8` Refs)

| Model / Layer / Arm | Familiar Ind / Ass | `L9` Unfam Ind [95% CI] | `L9` Ass | `L10` Unfam Ind | `Example` Ind | Text Cos (`full / proj`) |
|---|---:|---|---:|---:|---:|---|
| **`7B L14` `live` (primary)** | **63.33% / 85.00%** | **50.31%** [49.88, 50.73] | 50.68% | 50.93% | 45.44% | `-0.0098 / -0.0641` |
| `7B L14` `fixed` | 63.78% / 85.56% | 50.24% [49.81, 50.67] | 50.36% | 51.07% | 44.89% | — |
| `7B L14` `desc` (15D) | 50.17% / 54.50% | 50.08% [49.99, 50.17] | 63.40% | 50.09% | 49.94% | — |
| `7B L14` `shuffle` | 50.78% / 57.56% | 49.28% [48.88, 49.70] | 49.21% | 48.81% | 52.33% | — |
| `7B L14` `swap` (counterfactual) | **39.33% / 17.33%** | 49.86% [49.44, 50.28] | 48.31% | 48.99% | 53.28% | — |
| `7B L14` `orig_order` (prose) | 49.94% / 54.11% | 48.51% [48.10, 48.90] | 42.01% | 48.45% | 45.06% | — |
| `7B L21` `live` (diag) | 55.44% / 74.33% | 51.90% [51.49, 52.33] | 55.65% | 50.52% | 50.56% | `+0.0198 / +0.0636` |
| `7B L21` `swap` (diag) | 46.33% / 35.33% | 49.30% [48.88, 49.69] | 46.22% | 49.97% | 51.06% | — |
| `1.5B L14` `live` | 65.00% / 87.56% | 50.02% [49.63, 50.40] | 50.78% | 51.54% | 52.61% | `-0.0219 / -0.0175` |
| `1.5B L14` `swap` | 36.39% / 8.44% | 50.53% [50.11, 50.96] | 50.88% | 49.30% | 48.33% | — |

* `7B L14` 999 within-element permutations: `p_perm(familiar) = 0.001`, `p_perm(L9 unfamiliar) = 0.478`, `p_perm(L10 unfamiliar) = 0.266`.
* `1.5B L14` 999 permutations: `p_perm(familiar) = 0.001`, `p_perm(L9 unfamiliar) = 0.462`, `p_perm(L10 unfamiliar) = 0.036`.

### Part C · Live Causal Steering Into Blank Neutral Prompt (900 Fresh `L9` Pairs)

| Model / Cut / Arm | Unfam Prior-Cal Ind [95% CI] | Unfam Paired Ass [95% CI] | Unfam Raw Ind | Familiar Prior-Cal Ind / Ass |
|---|---:|---:|---:|---:|
| `7B cut14` `oracle_familiar` | 33.33% | 16.67% | 50.00% | 50.00% / 33.33% |
| **`7B cut14` `live` (primary)** | **49.56%** [48.78, 50.33] | **50.94%** [48.72, 53.22] | 50.00% | 50.06% / 47.89% |
| `7B cut14` `shuffle_mean` (4 fits) | 50.04% [49.65, 50.42] | 49.61% [48.50, 50.71] | 50.00% | — |
| `7B cut14` `swap` | 49.69% [48.89, 50.50] | 47.94% [45.61, 50.28] | 49.94% | 50.94% / 54.22% |
| **`7B cut7` `oracle_familiar` (diag)** | **75.00%** | **66.67%** | 50.00% | **83.33% / 66.67%** |
| `7B cut7` `live` (diag) | 49.69% [48.44, 50.95] | 51.56% [49.33, 53.78] | 50.00% | 49.67% / 49.78% |
| `7B cut7` `shuffle_mean` (4 fits) | 49.88% [49.19, 50.55] | 49.74% [48.58, 50.90] | 50.00% | — |
| `1.5B cut14` `live` | 49.92% [48.61, 51.19] | 52.28% [50.06, 54.61] | 50.00% | 50.39% / 46.22% |
| `1.5B cut14` `swap` | 49.92% [48.61, 51.22] | 48.50% [46.11, 50.89] | 50.00% | 50.78% / 53.11% |

### Provenance & Replay

* Independent re-execution of `analyze.py` reproduced `summary.json` byte-for-byte
  (`b6660415e849d7c909ee211ff410c50e34f7b8777c2b337574dfb0797ce7fa18`).
* `receipts.sha256` covers all 8 raw GPU artifacts (`part_a/b/c.npz`, `run_meta.json`
  for `qwen_7` and `qwen_1.5`) plus `summary.json`.
