# A Molecule Without Its Name (`v0.6.0`)

**Subtitle:** *Wordless Bond Graphs Causally Steer Frozen Language Models*
**Evidence Tiers:** `PROVEN (Lean 4)` (16 formal invariants across 4 modules, `0 sorry`) · `MEASURED (Audited)` (Layer 1 `E7c`) · `PRELIMINARY / EXPLORATORY` (Layer 2 `I5`, Layer 4, & `M2D-L20`) · `FALSIFIED / NEGATIVE` (Block 0 `G_CLR`, living-over-static advantage on static snapshots, open-ended `fg_comp_open` parser artifacts)

This directory contains the mainstream arXiv LaTeX source (`main.tex`), BibTeX bibliography (`references.bib`), figure generator (`make_figures.py`), compiled PDF (`main.pdf`), offline verification script (`reproduce.py`), locked evidence bundle (`evidence.json`), paper manifest (`paper.json`), and verbatim independent audit reports (`audits/`).

## Manuscript Structure (`main.pdf`, 21 pages)

| Section | Content |
|---|---|
| Abstract & Sec. 1 | Bold opening question, concrete worked example (`CID 69140382` / `69138416`), and metric definitions (`prior_cal` vs. `raw_lp`, paired accuracy, swap, `oracle_12`, Tier 1/2) |
| Sec. 2 | Compact methods overview: pure-physics kernels, fixed spectral vs. spherical settling + query CLR, Lean 4 `Secular.lean`, linear transport, stacking rules |
| Sec. 3 | Peeling Layers 1--3 (`E7c` class-center trap, `I5` spelling collapse + `Isometry.lean` / `AllRoles.lean`, Layer 3 bulk-descriptor control) |
| Sec. 4 | Layer 4 positional isomers (`M2D-L11--L19B`): additive vs. overwrite, prefix decay & plane rotation, wording-blind transport, halogen-free & ring-free ablation, Instruct single-axis |
| Sec. 5 | Crown-jewel 3-trait compositional stacking (`M2D-L20`, `CompositionalAtlas.lean`): `prior_cal` vs. `raw_lp`, template polarity inversions, geometric orthogonality vs. downstream `P -> C` chemical-prior coupling, directional `L -> {C,P}` selectivity (`<= 1.5 pp` per stratum), direct vs. unresolved open prose, and honest living-vs-static negative |
| Sec. 6--7 | Related work, consolidated limitations, next three experiments (`13B/14B` locked, 3D stereochemistry, streaming plasticity), unified epistemic ledger, offline verification |
| Appendices A--B | Kernel specifications, cohort/panel disjointness audit table, and complete twelve-study experimental logbook |

## Offline Verification & Rebuild

**1. Verify summaries, 31 SHA-256 receipts, tracked `M2D-L20` free-generation transcripts (`8,736` outputs), and all 16 Lean 4 receipts (CPU-only):**

```bash
uv run --no-project --python 3.11 --with numpy --with scipy --with rdkit \
  python papers/drafts/molecular_geometry/reproduce.py
```

When the optional local raw `.npz` score archives (`~230 MB` across `M2D-L14` through `M2D-L20`) are present, `reproduce.py` additionally recomputes all raw forced-choice tensors (`8/8` suites). When absent on a lightweight clone, tracked summaries, receipts, Lean proofs, and `M2D-L20` transcripts still verify cleanly.

**2. Kernel-check all four Lean 4 modules (`16` declarations, `0 sorry`):**

```bash
python3 -B experiments/molecular_2d_matrix/lean/check.py --foundation ../foundation
python3 -B experiments/molecular_2d_replication_gpu/lean/check.py --foundation ../foundation
python3 -B experiments/molecular_2d_compositional_atlas/lean/check.py --foundation ../foundation
```

**3. Regenerate vector figures and recompile `main.pdf`:**

```bash
python3 papers/drafts/molecular_geometry/make_figures.py
cd papers/drafts/molecular_geometry
pdflatex main.tex && bibtex main && pdflatex main.tex && pdflatex main.tex
```

## Independent Audit Trail (`audits/`)

- `audits/neon.md` & `audits/fable.md` — Early R1 audits covering `E7c`, `I5`, and initial scaling.
- `audits/v060_opus56_readability.md` — Opus 5.6 readability, structure, abstract, and figure audit (`v0.6.0`).
- `audits/v060_astra_rigor.md` & `../../results/molecular_2d_compositional_atlas/AUDIT_ASTRA.md` — Astra experimental rigor, offline reproducibility, and `M2D-L20` post-run audit.
- `audits/v060_neon_architecture.md` — Neon experiment architecture, per-stratum Simpson's-cancellation discovery, and living-vs-static framing audit.
- `audits/v060_author_response.md` — Point-by-point author disposition of every P0/P1/P2 finding.
