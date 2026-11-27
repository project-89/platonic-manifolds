# Paper A: The Analytical Shape of Shared Representations (Zero-NN Platonic Manifolds)

Standalone, chemistry-free preprint, 1-command CPU verifier (`reproduce.py`), and frozen benchmark provenance for the core Zero-NN Platonic Manifold program.

- **Manuscript (`v2.0.0`, standalone Paper A):** `MANUSCRIPT.md`
- **Combined v1.0.0 archival draft (preserved unmodified):** `MANUSCRIPT_v1_combined_archive.md`
- **Companion Cross-Modal Chemistry Paper (Paper B):** `../zero_nn_3d_molecular_resonance/PAPER_DRAFT.md`
- **Reusable Python Library:** `project-89/platonic-manifolds` (`zero_nn` package)
- **Lean 4 Formal Proofs (`2,092` nodes, `0 sorry`):** `project-89/Foundation` (`feat/manifold-unification-e7-theorems @ 5bb63c875`)

## Quick CPU Verification (~2 seconds, zero GPU, NumPy + SciPy only)

```bash
python reproduce.py
```

Verifies directly on CPU:
1. Exact algebraic identity `InfoNCE 2nd-order uniformity == 1 + beta*||z_bar||^2 + (beta^2/2)*||C||_F^2` (`|err| <= 1e-14`).
2. Zero-anchor-drift online insertion (`0.0` drift) + global basin uniqueness (`cos > 0.99`).
3. Exact `0.0e+00` future leakage and anti-collapse depth stability for strictly causal prefix nematic repulsion.
4. Rigid $O(d)$ Procrustes rotation recovery (`cos > 0.999999`).
5. Summarizes all verified live 5-LLM (`E6 v4`, `E7b`) and analytical Pareto JSON artifacts.
