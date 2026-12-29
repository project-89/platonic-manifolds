# The Platonic Manifold II: A Molecule Without Its Name (`v0.8.0`)

**Subtitle:** *Wordless Molecular Geometry, Orthogonal Rotation, and Causal Steering Inside Frozen Language Models*
**Evidence Tiers:** `PROVEN (Lean 4)` (16 formal invariants across 4 modules, `0 sorry`) · `MEASURED (Audited)` (Layer 1 `E7c`) · `PRELIMINARY / EXPLORATORY` (Layer 2 `I5`, Layer 4, `M2D-L20`, 50K Universal `M2D-L21`, 13B/14B Scaling, & 4-Family Orthogonal Rotation `M2D-L22`) · `FALSIFIED / NEGATIVE` (Block 0 `G_CLR`, query-edge `dK/dt` advantage over fixed spherical settling, `Desc15D` outperforming ZeroNN on broad orthogonal cosine 4/4, unlabeled SMILES-to-English causal transfer, 13B/14B fixed-gain isomer direct prose failure, and open-ended chemistry prose completeness)

This directory contains the mainstream arXiv LaTeX source (`main.tex`), BibTeX bibliography (`references.bib`), figure generator (`make_figures.py`), compiled PDF (`main.pdf`), offline verification script (`reproduce.py`), locked evidence bundle (`evidence.json`), paper manifest (`paper.json`), and verbatim independent audit reports (`audits/`).

## Manuscript Structure (`main.pdf`)

| Section | Content |
|---|---|
| Abstract & Sec. 1 | Crystal-clear arXiv-length abstract (`<= 1,920` chars, fits on page 1), contributions summary, worked example (`CID 69140382` / `69138416`), and metric definitions (`prior_cal` vs. `raw_lp`, paired accuracy, swap, `oracle_12`) |
| Sec. 2 | Compact methods overview: pure-physics kernels, fixed spectral vs. spherical settling + query CLR, Lean 4 `Secular.lean`, linear transport, stacking rules |
| Sec. 3 | Peeling Layers 1--3 (`E7c` class-center trap, `I5` spelling collapse + `Isometry.lean` / `AllRoles.lean`, Layer 3 bulk-descriptor control) |
| Sec. 4 | Layer 4 positional isomers (`M2D-L11--L19B`): additive vs. overwrite, prefix decay & plane rotation, wording-blind transport, halogen-free & ring-free ablation, Instruct single-axis |
| Sec. 5 | 7B 3-trait compositional stacking (`M2D-L20`, `CompositionalAtlas.lean`): `prior_cal` vs. `raw_lp`, template inversions, geometric orthogonality vs. downstream `P -> C` chemical-prior coupling, directional `L -> {C,P}` selectivity, direct vs. withdrawn open prose, and Block 0 `G_CLR` negative |
| Sec. 6 | Universal scaling onto one 50,000-molecule PubChem sphere at 7B (`M2D-L21`): isomer twins matched (`45.7%` OLMo-2, `29.8%` Qwen2.5), broad 16-way OLMo-2 pass (`26.3%`, `+6.0 pp` routing win) vs. Qwen oracle bottleneck (`12.2%`), coupled broad `P <-> N` prose, and factorized spherical-settling parity |
| Sec. 7 | **Scaling from 7B to 13B/14B (`7.1–7.4`):** 8-way jumps (`60.4%` / `61.8%` L20; `55.1%` / `59.6%` L21 50K; OLMo `raw_lp` dip `29.0% -> 23.8%`), ~8× collapse of `P -> C` cross-talk (`58.1 -> 7.1 pp`, `6.2 -> 0.8 pp`), `+13.5–14.0 pp` clause-routing win, OLMo-13B `+1.33 pp` 50K twin gain decomposed to spherical settling (`+1.83 pp`) vs. query-edge plasticity (`-0.50 pp`), broad `P != N` separation (`17/20` right in OLMo-13B vs. `0/11` in Qwen-14B), and fixed-gain isomer prose failure |
| Sec. 8 | **Orthogonal rotation and four-family composition (`M2D-L22`, `8.1–8.4`):** `O(16)` shared-map composition across `OLMo-2`, `Qwen2.5`, `Llama-3.1`, and `Mistral-v0.3` (`79.8%–88.6%` of direct cosine), `Desc15D` (`4/4` win, `p_Holm = 0.0008`) & `L0_mean` prompt controls, `Settled > Live > Static`, and Part 2 orthonormal-column molecular readout (`V^T V = I_4`, 1 global scale) reaching `32.5%` / `23.8%` `prior_cal` (`10.0%` / `8.8%` `raw_lp`, no detectable drop vs. ridge) alongside unlabeled SMILES-to-English and `PCA4` negatives |
| Sec. 9--10 | Related work, numbered 7-item limitations, next four experiments (`32B`/MoE scaling, two-room SMILES-to-English orthogonal bridge, Layer 5 3D chirality, streaming plasticity), unified epistemic ledger, offline verification |
| Appendices A--C | Kernel specifications, cohort/panel disjointness audit table, fifteen-study experimental logbook with gate-code key, and preflight/provenance/numerical diagnostics |

## Offline Verification & Rebuild

**1. Verify SHA-256 receipts (`36/36` manifest hashes), replay tracked transcripts and all 20 `M2D-L22` Part 2 causal arms, check tracked `13B/14B` scaling NPZ digests/schema/finiteness, and check Lean 4 receipt digests (CPU-only):**

```bash
uv run --no-project --python 3.11 --with numpy --with scipy --with rdkit \
  python papers/drafts/molecular_geometry/reproduce.py
```

Optional local 7B raw `.npz` score archives (`~236 MB`, `M2D-L14` through `M2D-L21`) are replayed automatically when present and skipped gracefully on lightweight clones; full summary recomputation of `13B/14B` scaling runs uses the experiment `analyze.py` scripts documented in Appendix C.

**2. Kernel-check all four Lean 4 modules (`16` declarations, `0 sorry`):**

```bash
python3 -B experiments/molecular_2d_matrix/lean/check.py --foundation ../foundation
python3 -B experiments/molecular_2d_replication_gpu/lean/check.py --foundation ../foundation
python3 -B experiments/molecular_2d_compositional_atlas/lean/check.py --foundation ../foundation
```

**3. Regenerate all 10 vector figures and recompile `main.pdf`:**

```bash
python3 papers/drafts/molecular_geometry/make_figures.py
cd papers/drafts/molecular_geometry
pdflatex main.tex && bibtex main && pdflatex main.tex && pdflatex main.tex
```

## Independent Audit Trail (`audits/`)

- `audits/neon.md` & `audits/fable.md` — Early R1 audits covering `E7c`, `I5`, and initial scaling.
- `audits/v060_opus56_readability.md` — Opus 5.6 readability, structure, abstract, and figure audit (`v0.6.0`).
- `audits/v060_astra_rigor.md` & `../../../results/molecular_2d_compositional_atlas/AUDIT_ASTRA.md` — Astra experimental rigor, offline reproducibility, and `M2D-L20` post-run audit.
- `audits/v060_neon_architecture.md` — Neon experiment architecture, per-stratum Simpson's-cancellation discovery, and living-vs-static framing audit.
- `audits/v060_author_response.md` — Point-by-point author disposition of every P0/P1/P2 finding.
- `../../../results/molecular_2d_universal_manifold/AUDIT_ASTRA.md` — Independent post-run audit of `M2D-L21` (50,000-molecule universal manifold, `0 P0`, byte-for-byte replay).
- `../../../results/molecular_2d_compositional_atlas/scaling_13b_14b/AUDIT_ASTRA_13B14B.md` & `../../../results/molecular_2d_universal_manifold/scaling_13b_14b/AUDIT_ASTRA_13B14B.md` — Independent post-run audits of `7B -> 13B/14B` scaling (`0 P0`, byte-for-byte replay across both 4-model summaries).
- `../../../results/molecular_2d_rigid_rotation/AUDIT_ASTRA.md` — Independent post-run audit of `M2D-L22` (`0 P0`, byte-for-byte Part 1 & exact 20-arm Part 2 replay).
- `audits/v080_astra_rigor.md` — Astra `v0.8.0` rigor & replay audit (`0 P0`, `36/36` manifest receipts PASS, all P1/P2 reporting fixes applied).
- `audits/v080_opus56_readability.md` — Opus 5.6 `v0.8.0` mainstream preprint editorial & readability review (all P1/P2 revisions applied).
