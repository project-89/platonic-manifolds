# Paper 07 — Pure-Physics Generative Geometry of Low-Perplexity Text

**Companion Library:** `zero_nn.generative_gauge_lm` (`platonic-manifolds v0.17.0`, 100% pure stdlib + NumPy)
**Lean 4 Formalization:** `Foundation` Waves 27–29 (`12` `.rooted` Rung-0 theorems, `0 sorry`, `[propext, Classical.choice, Quot.sound]`, commits `b0e8af8c2`, `1b6d8130f`, `124643a1d`)
**Retained Experiment Archive:** `../../experiments/zero_nn_low_ppl_geometry/` (`EXP-01..EXP-10`, `15` scripts + `15` JSONs)

## Headline Certified Result (Zero NNs · Zero SGD · Zero `MKN-4` · Zero Archive)

| Operating Regime | Sealed `WT-103 data/2` Test PPL (95% CI) | `WT-103 data/1` Val PPL | Sealed `Top-1 / Top-5` |
|---|---:|---:|---:|
| Dualistic 4-Lag Baseline | `277.13` `[237.5, 320.3]` | `245.52` | `19.5% / 37.1%` |
| Pure Continuous IR (`0` cliques, `0` mem) | **`195.93`** `[163.9, 229.7]` | **`166.28`** | `22.1% / 41.0%` |
| Cache-Free Local (`1-3` Step UV, `0` doc mem) | **`112.30`** `[88.2, 138.4]` *(beats `3g 124.4`, `5g 130.4`!)* | **`89.40`** | `29.1% / 48.7%` |
| **Zero-Ring Fixed `O(1)` Quantum (`0` ring!)** | **`85.72`** `[68.3, 105.0]` | **`69.41`** | `30.6% / 50.4%` |
| **Full Pure-Physics Stack (`Möbius Schur m=1..4`)** | **`73.81`** `[58.3, 90.8]` | **`59.31`** | **`31.6% / 52.5%`** |

## Quickstart Verification (`< 1 s` CPU)

```bash
cd /path/to/coherence-lattice/platonic-manifolds
.venv/bin/python papers/07_pure_physics_low_ppl_text_geometry/reproduce.py
.venv/bin/python papers/07_pure_physics_low_ppl_text_geometry/generate_figures.py
.venv/bin/pytest tests/test_generative_gauge_lm.py -q
```

## Contents
- `MANUSCRIPT.md` — Full paper manuscript (theory, 12 Lean 4 theorems, `EXP-01..EXP-10`, sealed certification, honest boundaries).
- `reproduce.py` — `< 1 s` pure-NumPy invariant verifier + frozen JSON SHA-256 receipt auditor.
- `generate_figures.py` — Generates all 4 publication 300-DPI PNG/SVG figures directly from frozen JSONs.
- `figures/` — Generated 300-DPI PNG + vector SVG figures (`fig1`–`fig4`).
