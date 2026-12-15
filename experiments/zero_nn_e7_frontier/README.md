# E7c · Two-dimensional molecular graphs

## Story Emerging from the Data

**MEASURED (Audited)** · The bond graph sent a recognizable drug-class signal into
five language models. A representation reduced to the nearest training class
centroid did even better. This leaves a specific question for the follow-up.
Can we distinguish two different molecules in the **same** class after controlling
for their names?

**PRELIMINARY / EXPLORATORY** · [M2D-I1](../molecular_2d_intervention/README.md)
tested a different endpoint. Swapping two 2D donors in the same class
scored 49.16% on relative mechanism preference with a fixed host and a
single midpoint patch. The original class-generation results below remain
separate.

Follow the [validation-only name probe](NAME_ALIGNMENT_DEV.md) and
[molecular paper brief](../../docs/PLATONIC_FOLLOW_UPS.md#1-molecular-geometry-beyond-drug-names)
for the current work.

E7c is the original **2D** experiment. Its inputs were SMILES connectivity,
fingerprints and two-dimensional RDKit descriptors. No 3D conformers or electron
densities enter this track. The later [R3D v0 study](../../papers/02_3d_molecular_resonance/FINDINGS_R3D_v0.md)
reused this cohort.

## Reproduce on CPU

Run from the root of `platonic-manifolds` with Python 3.11. The default check
uses NumPy, reads the archived hit vectors and makes no network or GPU calls.

```sh
python experiments/zero_nn_e7_frontier/reproduce_e7c.py
```

To rebuild **only** E7c from the two original ChEMBL responses, use a fresh
output directory. The command preserves the rebuilt files and refuses to
overwrite an existing directory.

```sh
uv run --no-project --python 3.11 --with numpy==2.4.6 --with scipy==1.17.1 --with rdkit==2025.9.1 \
  python experiments/zero_nn_e7_frontier/reproduce_e7c.py --rebuild-to "$(mktemp -d)/e7c"
```

The second check requires matching SHA-256 digests for the JSON and NPZ and
identical builder metadata. RDKit, BLAS, NumPy or compression differences can
affect a byte comparison. Keep the frozen inputs intact when investigating drift.
The original combined builder also needs unrelated Wikipedia and Wikidata inputs
for E7a and writes into the historical cache. Use the isolated command above.

## What the experiment measured

**MEASURED (Audited)** · The [preregistration, §4](PREREGISTRATION_E7.md)
assigned **203 train, 62 validation and 143 test** molecules across 12 classes,
grouped by the first 14 InChIKey characters. The [builder](build_e7_frozen_artifacts.py)
formed a train-only graph using weights 0.45 ECFP4, 0.25 ECFP6, 0.20 MACCS
and 0.10 descriptor similarity. It produced a static reference with fixed graph
couplings and a grid of repulsion strengths. Drug names and labels were excluded
from the primary molecular representation. Each recipient's orthogonal alignment
used its own hidden states on the 203 **named** training prompts.

The [evaluator](eval_e7_frontier_gpu.py) required baseline class recall in all five
models, falling back to at least four when fewer than 50 qualified. The [run log](v1_1_results/e7_full.log)
records 32 and 80 eligible test molecules respectively. Pair construction yielded
**79 donor–base pairs**, each reused across five recipients. Thus 395 interventions
supply 79 pair clusters. The primary test asks whether the response names the
donor class without also naming the base class.

| Historical contrast | Primary | Comparator | Interpretation |
| --- | ---: | ---: | --- |
| H-E7c.1 · wrong-class donor, same superclass when possible | 34.68% | 2.03% | MEASURED (Audited) · pass, 4 of 5 directional McNemar tests below 0.01 |
| H-E7c.2 · name-only, all 79 pairs | 34.68% | 30.89% | MEASURED (Audited) · inconclusive, 95% interval for the difference −2.78 to +10.63 points |
| H-E7c.2 · name-only, 18 listed-stem-free donors | 28.89% | 13.33% | MEASURED (Audited) · inconclusive |
| H-E7c.2 · wrong-class donor, 17 novel scaffolds | 15.29% | 2.35% | MEASURED (Audited) · inconclusive |
| Secondary · nearest training class centroid | 34.68% | 41.01% | MEASURED (Audited) · label-informed control wins |
| Secondary · same class, different molecule, 78 pairs | 35.13% | 40.51% | MEASURED (Audited) · inconclusive |

The [findings](../../audits/FINDINGS_E7.md) include the per-recipient results,
the name control's advantage on novel scaffolds, and the failed E7a/E7b tests.
Read the [pre-run review](../../audits/OPUS_PRERUN_AUDIT_E7_2026-11-27.md)
and [conditional post-run review](../../audits/OPUS_ADVERSARIAL_VERIFICATION_E7_2026-11-27.md)
alongside them. The 35 novel-scaffold and 40 stem-free *test rows* used for the
offline graph diagnostics are larger groups than the eligible steering subsets.

## Replay boundary

[reproduce_e7c.py](reproduce_e7c.py) checks the [archive hashes](E7c.sha256),
the original six hard-coded locks, split separation, array shapes and finiteness,
and each model's layer and run signature. It repeats selection from the stored
validation scores, the primary McNemar tests and 10,000 pair-cluster bootstrap
draws, the all-pair name test and seven full-pair secondary comparisons.

The GPU files contain decoded strings and hit vectors. They omit the original
eligibility masks and ordered donor, base and control IDs. The replay therefore
starts from **recorded binary hits**. Subset membership, raw text scoring and
GPU inference cannot be reconstructed from those hits. The three-test Holm
check combines the replayed all-pair result with the two archived subset
p-values. No subset has been inferred from the reported answers.

## Archive and provenance

- [408 records](cache/e7c_molecules_dataset.json), [14 arrays of shape 408 × 128](cache/e7c_molecules_manifolds_frozen.npz)
  and [builder provenance](cache/e7_frozen_provenance.json).
- [Master result](v1_1_results/e7_frontier_gpu_results.json) and original
  per-recipient generations for [Llama](v1_1_results/e7_eval_llama3_8b.json),
  [Qwen](v1_1_results/e7_eval_qwen25_7b.json), [Gemma](v1_1_results/e7_eval_gemma2_9b.json),
  [Mistral](v1_1_results/e7_eval_mistral_7b.json) and [Falcon](v1_1_results/e7_eval_falcon3_7b.json).
  The [run directory](v1_1_results/) retains the full log and all three smoke artifacts.
  The short smoke log shows an earlier harness prefix. The full run and smoke JSONs
  identify the locked evaluator. The raw JSON version remains 1.1.0, the amended
  protocol and report are 1.1.1.
- The unmodified GPU program checks E6 and E7a **before any E7c inference**.
  Their four frozen inputs and both suites' provenance files are retained at the
  paths in [§1](PREREGISTRATION_E7.md). The checksum list also covers the builder,
  evaluator and shared [centroid utilities](../platonic_centroid_causal/run_platonic_centroid_causal.py).
  Run `shasum -a 256 -c experiments/zero_nn_e7_frontier/E7c.sha256` from the repo root.
- The original Wayfaring history under `06_intelligence/coherence_lattice/experiments/`
  records the input freeze `5d3b840fc7776f8549208eb3ac0bba03f8b13b39`,
  harness `41a6b6f57db73cb1cfa3ade8a8fa54601fdba841`,
  full results `e59d5b6e56fd7bc291741f1cd67591b15cd5828d`.
  The large source caches came from local storage. Their migration checksums
  record the bytes recovered, independently of the six original preregistered locks.

## Source data

Data from the [ChEMBL Database](https://chembl.gitbook.io/chembl-interface-documentation/about#data-licensing),
[CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/).
The [original notice](../../.licenses/chembl_database_LICENSE.txt) accompanies
the unchanged [first](../zero_nn_platonic_plm/cache/chembl_drugs_p0.json) and
[second](../zero_nn_platonic_plm/cache/chembl_drugs_p1.json) API responses
(`max_phase=4`, small molecules, offsets 0 and 1000). The E7c data subset
and derived molecular data retain this attribution and share-alike license.
The builder selected names, structures and ATC categories, standardized fragments,
generated descriptors, and added split and audit fields. The source filter
alone does not establish US regulatory approval for every record.
