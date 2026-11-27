# Index

## Top-level

| File | Purpose |
|---|---|
| `README.md` | Landing page — claims, headline numbers, reproduce instructions |
| `paper.tex` | REVTeX manuscript |
| `references.bib` | Bibliography |
| `Makefile` | `make figures`, `make experiments`, `make reproduce`, `make` (PDF) |
| `NOTICE` | License (PolyForm Noncommercial 1.0.0) |

## Code (`scripts/`)

| File | Purpose |
|---|---|
| `crt.py` | **Self-contained CRT module — no external project dependency.** Implements `l2n`, `kinematics`, `pas_ema`, `spherical_pca_chart`, `harmonize`, `fit_procrustes`, `fit_lohe`, `crt_pipeline`, `audit`, `fit_family`, `triangle_closure` |
| `01_compute_embeddings.py` | Fetch + cache embeddings from OpenAI / Gemini / Cohere / sentence-transformers. Skips re-fetch if cached |
| `02_headline_2x2.py` | Procrustes vs Procrustes+Lohe, in-sample vs held-out (the load-bearing experiment) |
| `03_dimensional_collapse.py` | Sweep chart dimension D — finds the intrinsic alignment dimension D\* |
| `04_encoder_zoo.py` | Pairwise + triangle closure across all cached encoders |
| `05_anchor_scaling.py` | Sweep number of paired anchors |
| `06_pas_floor_ablation.py` | Sweep PAS legality-corridor floor |
| `07_domain_holdout.py` | Leave-one-domain-out — universality test |
| `08_negative_control.py` | Random-rotation recovery + Gaussian-noise sweep |
| `09_narrowing_dstar.py` | Multi-seed bisection on D — pins D* to integer precision |
| `10_capability_convergence.py` | All-pairs matrix + per-encoder centrality/closure burden + BGE family scaling — direct PRH test |
| `11_platonic_score.py` | Platonic Centroid Score (PCS): unsupervised quality metric + capability extrapolation |
| `plot_all.py` | Regenerate publication figures from `data/` |
| `reproduce_all.py` | Run every experiment + plot end-to-end |

## Data (`data/`)

Each experiment writes a single JSON artifact. Re-running an experiment overwrites
its artifact in place. `plot_all.py` reads only from `data/`.

| File | Produced by |
|---|---|
| `headline_2x2.json` | `02_headline_2x2.py` |
| `dimensional_collapse.json` | `03_dimensional_collapse.py` |
| `encoder_zoo.json` | `04_encoder_zoo.py` |
| `anchor_scaling.json` | `05_anchor_scaling.py` |
| `pas_floor_ablation.json` | `06_pas_floor_ablation.py` |
| `domain_holdout.json` | `07_domain_holdout.py` |
| `negative_control.json` | `08_negative_control.py` |
| `narrowing_dstar.json` (loose ε=0.005) | `09_narrowing_dstar.py` |
| `narrowing_dstar_tight.json` (tight ε=0.002) | `09_narrowing_dstar.py` |
| `capability_convergence.json` | `10_capability_convergence.py` |
| `platonic_score.json` | `11_platonic_score.py` |

## Embeddings (`embeddings/`)

| File | Shape | Source |
|---|---|---|
| `corpus.jsonl` | 2000 lines | The 10-domain text corpus |
| `domains.json` | — | Domain block layout (200 per domain) |
| `gemini-embedding-001.npy` | (2000, 768) | Cached, float64 |
| `openai-text-embedding-3-large.npy` | (2000, 3072) | Cached, float64 |

Additional encoders are fetched on demand by `01_compute_embeddings.py`. Cache filenames
follow the pattern `<provider>__<model>.npy` (slashes in model IDs become double underscores).

## Figures (`figures/`)

Regenerated from `data/` by `python3 scripts/plot_all.py`.

| File | Source experiment |
|---|---|
| `headline_2x2.png` | `data/headline_2x2.json` |
| `dimensional_collapse.png` | `data/dimensional_collapse.json` |
| `encoder_zoo.png` *(if generated)* | `data/encoder_zoo.json` |
| `anchor_scaling.png` | `data/anchor_scaling.json` |
| `pas_floor_ablation.png` | `data/pas_floor_ablation.json` |
| `domain_holdout.png` | `data/domain_holdout.json` |
| `negative_control.png` | `data/negative_control.json` |
| `narrowing_dstar_loose.png` | `data/narrowing_dstar.json` (ε=0.005) |
| `narrowing_dstar_tight.png` | `data/narrowing_dstar_tight.json` (ε=0.002) |
| `multi_pair_dstar.png` | All `data/narrowing_dstar*.json` |
| `encoder_zoo.png` | `data/encoder_zoo.json` |
| `capability_convergence.png` | `data/capability_convergence.json` |
| `platonic_score.png` | `data/platonic_score.json` |
