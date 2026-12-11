# Hostile Cold-Start Adversarial Audit — Launch Drop 1: *"The Platonic Manifold"*

**Audit Date:** 2026-12-09  
**Auditor Role:** Cold-Start Senior Academic Referee (ICML / PRH / Representation Geometry) & Lean 4 Formal-Verification Auditor  
**Target Bundle:** `papers/the_platonic_manifold/{main.tex,main.pdf,references.bib,reproduce.py,README.md}`, `experiments/zero_nn_platonic_rotation_7embedders.py`, `results/results_zero_nn_platonic_rotation_7embedders.json`, `notebooks/the_platonic_manifold_quickstart.ipynb`, all pinned JSON receipts & `FINDINGS_*.md`, and all 14 Lean 4 modules in `project-89/Foundation` (`main @ 02edd4826`).

---

## Executive Verdict: **FAIL (Do Not Ship Until All 5 Blockers & 9 Majors Are Closed)**

| Severity | Count | Summary |
|---|---:|---|
| **BLOCKER** | **5** | Stale/corrupted `main.pdf` (unreadable colliding Table 3 + Tables 3–7 dumped after References); apples-to-oranges unit error in Table 5 (`Latency / Item` vs. whole-graph reveal-stage time); LODO train/test leakage on `platonic_centroid` in `zero_nn_platonic_rotation_7embedders.py`; transductive train/test leakage in both Beat 3 & Beat 4 of the Colab notebook; leaked private monorepo path (`wayfaring/06_intelligence/...`) & internal conversation IDs (`CONV-011/012`) in public script/paper/Figure 3. |
| **MAJOR** | **9** | Abstract/README misattribute Regime A's `98.2%` to WT-103 50K; `dim/n_pos = 1.64` over-whitening misattributed to ChEMBL (was `N=200` world graph); `G3_dir_svd_unit` falsely called "exact directed SVD" + symmetric-vs-directed apples-to-oranges framing; `T=20` speedup (`1,626.6×`) conflated with `T=250` converged `cos = 0.9977`; false provenance on `reproduce.py` InfoNCE truncation errors (`0.009%..29.460%` vs. actual `0.019%..41.919%`); missing raw JSON receipts for `E6 v4`, `E6 Step 0` (`CKA=0.9991`), and `E7a/b`; unweighted centroid mislabeled "capability-weighted" + silent `100.0%` inactive-token mask + ensemble-denoising confound; 5 Lean 4 semantic/attribution/count discrepancies; prior-art misattributions (`Balestriero2026JEPA` "zero-pair COCO captioning" + wrong `cs.LG` primaryClass + dropped arXiv IDs in `plainnat`; `Roy2007EffectiveRank` misattributed for Participation Ratio). |
| **MINOR** | **7** | Haar null T1 rounding (`0.13` printed as `0.2%`) & Regime A/B mismatch; broken sibling directory name in `README.md`; `reproduce.py` docstring receipt count (`9` vs `10`) & `< 0.1 s` vs `0.96 s` wall time; incomplete `coherence_capital_p=0.5` row in Table 2; "five" vs "six" families & Lean CPU phrasing; selective omission of inverted Regime B BGE CKA scaling; uncited `Sharpe2026DeadHead`, `@article` for ICML, one-sided SIGReg clipping quote, `T1/lmtt/bx/it` font warning, and `73.81 PPL` small-slice scope. |
| **NOTE** | **3** | Verified Lean 4 core (`286` pub thms, `203` registered nodes, `0 sorry`, standard axioms only at `02edd4826`); `reproduce.py` passes `10/10` SHA-256 receipt locks; pre-launch GitHub push prerequisite for Colab `pip install`. |

The underlying mathematical and empirical work is genuinely substantial — notably, the Lean 4 formal spine (`0 sorry`, standard axioms only, exact `286`/`203` counts at `02edd4826`) and the clean LODO re-check of `platonic_centroid` (`67.25%` T1 / `95.50%` T10) hold up under direct verification. However, shipping the bundle in its current state would invite immediate, undeniable rejection by hostile referees on PDF rendering corruption, table unit distortion, code-level LODO/notebook leakage, and factual/provenance errors. Every single issue below has a fast, concrete fix.

---

## 1. BLOCKER Findings (Must Fix Before Release)

### [BLOCKER-1] Stale, Unrecompiled `main.pdf` With Unreadable Colliding Table 3 and Tables 3–7 Dumped After References
- **Locations:**
  - `papers/the_platonic_manifold/main.pdf` (mtime `2026-12-09 11:35:11`) vs. `main.tex` (mtime `2026-12-09 11:35:57`)
  - `papers/the_platonic_manifold/main.tex:383–408` (`tab:seven_embedders`), `433–454` (`tab:steering`), `507–528` (`tab:living`), `562–590` (`tab:lean`), `596–617` (`tab:falsification`)
  - `papers/the_platonic_manifold/main.log` (14 `\hbox` overflows at lines 405–405, up to **`67.86267 pt` too wide**)
- **Audit Evidence:**
  1. `main.tex` was edited 46 seconds *after* `main.pdf` was last compiled, leaving `main.pdf` out of sync (e.g., `main.pdf` page 22 still shows old verbose Table 3 labels `Target Neural Space`, `E5-large-v2 (1024d)`, `BGE-large-en-v1.5 (1024d)`, `Recomputed eigh Behind Frozen R_0`).
  2. Visual rendering of `main.pdf` page 22 reveals **catastrophic text collision**: the first column (`X`) collapses narrower than the model names, causing `BGE-large-en-v1.5`, `BGE-base-en-v1.5`, `BGE-small-en-v1.5`, `E5-large-v2`, `MPNet-base-v2`, and `Recomputed` to print directly on top of the numeric `T1` and `T10` columns.
  3. Because every table uses `[t]`-only placement (`\begin{table}[t]`), oversized Table 3 overflows top-float constraints and queues at the end of the document, dragging **all five tables (Tables 3, 4, 5, 6, and 7) onto pages 22–24 AFTER the References (pages 20–21)**.
- **Concrete Fix:**
  1. Change `\begin{table}[t]` to `\begin{table}[tbp]` on all tables (and consider `\usepackage[section]{placeins}` or manual `\FloatBarrier` before `\bibliographystyle`).
  2. Replace `tabularx` on `tab:seven_embedders` with a compact `\begin{tabular}{@{}lrrrrrrrrr@{}}` (wrapped in `\resizebox{\textwidth}{!}{...}` only if needed, or clean column headers at `\scriptsize` with `\tabcolsep=3pt`).
  3. Re-run `pdflatex main && bibtex main && pdflatex main && pdflatex main`, verify `main.log` has zero overfull hboxes > 5 pt, and visually inspect every page of the rebuilt `main.pdf`.

### [BLOCKER-2] Apples-to-Oranges Unit/Denominator Error in Table 5 (`tab:living`): Full-Graph Stage Time Placed in `Latency / Item` Column
- **Locations:**
  - `papers/the_platonic_manifold/main.tex:513–520` (`Table 5`, header `Latency / Item`, rows `fresh_eigh_signfixed` = `1,005 ms` and `nematic_auto_adiabatic` = `976 ms`)
  - Source code verified: `experiments/zero_nn_e7_frontier/bench_adiabatic_ablation_5seed.py:359–383,459`
  - Source receipts verified: `results/results_adiabatic_ablation_5seed.json` (`mean_step_sec = 1.005`, `0.976`) vs. `results/results_living_manifold_surprise_5llm.json` (`throughput_median_of_5`: `0.1562`, `0.2461`, `0.2480 ms/item`)
- **Audit Evidence:**
  - In `bench_adiabatic_ablation_5seed.py:359–382`, `step_sec_log["fresh_eigh_signfixed"]` (`1.005 s`) and `step_sec_log["nematic_auto_adiabatic"]` (`0.976 s`) time the **entire reveal-stage full-graph rebuild** (updating all 900 anchor nodes + 629 queries per reveal step across the 5 stages `30% → 40% → 50% → 65% → 80% → 100%`), **not** per-item latency.
  - Meanwhile, lines `517–519` (`0.156 ms`, `0.246 ms`, `0.248 ms`) are **per-item** streaming latencies imported from a *different* benchmark (`results_living_manifold_surprise_5llm.json`, 629 streamed items).
  - Putting `1,005 ms` and `976 ms` (full-graph stage rebuild times) directly in a **`Latency / Item`** column beside `0.156 ms` (per-item latency) is a severe unit/denominator error that misleads the reader by two orders of magnitude.
- **Concrete Fix:**
  - Explicitly distinguish units in Table 5: either add `/stage (full graph)` directly in cells `515` and `520` (`1,005 ms / stage`, `976 ms / stage`) and rename the column `Latency (Item vs. Stage)`, or split into separate `Per-Item Stream` and `Full-Stage Rebuild` columns and note in the caption which numbers come from `results_living_manifold_surprise_5llm.json` vs. `results_adiabatic_ablation_5seed.json`.

### [BLOCKER-3] LODO Train/Test Contamination of `platonic_centroid` in `zero_nn_platonic_rotation_7embedders.py`
- **Locations:**
  - `experiments/zero_nn_platonic_rotation_7embedders.py:464` (single fit on stratified `tr_idx`)
  - `experiments/zero_nn_platonic_rotation_7embedders.py:537` (Regime B LODO) and `553–566` (Regime A LODO)
  - `papers/the_platonic_manifold/main.tex:83,371–372,393` (`67.2%` LODO T1 / `95.5%` LODO T10; `92.2%` Regime A LODO T10)
- **Audit Evidence:**
  - Line `464` computes `embs["platonic_centroid"] = build_platonic_centroid(embs, tr_idx, d_chart=128)` **once** using the 70/30 stratified `tr_idx`, which includes **`140 / 200` (70%) of every single semantic domain**.
  - Lines `537` and `553–566` then evaluate Leave-One-Domain-Out (claiming *"hold out an ENTIRE semantic domain (200 sentences)"*) using that precomputed `embs["platonic_centroid"]`, whose reference mean `mu_ref`, 128-D PCA basis `B`, and all 6 cross-embedder Procrustes charts `ch` were already fitted on 140 sentences of the held-out domain.
  - **Quantitative clean check (verified in-memory without editing files):** Properly refitting `build_platonic_centroid(embs, tr_d, d_chart=128)` strictly on the 9 training domains inside each LODO fold yields **Regime B: `67.25%` T1 / `95.50%` T10 / `cos = 0.4786`** (compared to leaky `67.15%` T1 / `95.50%` T10 / `cos = 0.4453`; delta `-0.10 pp` T1, `0.00 pp` T10). Thus the empirical finding survives unscathed — **which makes fixing this protocol bug strictly mandatory and painless**.
- **Concrete Fix:**
  - Refactor `eval_lodo` (Regime B) and lines `553–573` (Regime A) so that when `key == "platonic_centroid"`, `build_platonic_centroid(embs, tr_d, d_chart=128)` is computed strictly inside each LODO fold on `tr_d = [i for i, d in enumerate(domains) if d != held_dom]`.
  - Re-run `zero_nn_platonic_rotation_7embedders.py`, refresh `results_zero_nn_platonic_rotation_7embedders.json`, update its SHA-256 lock in `reproduce.py:167`, and update Table 3 / prose.

### [BLOCKER-4] Transductive Data Leakage in Both Beat 3 and Beat 4 of the Colab Quickstart Notebook
- **Locations:**
  - `notebooks/the_platonic_manifold_quickstart.ipynb` Cell 7 (JSON lines `466–538`, Beat 3) and Cell 9 (JSON lines `640–655`, Beat 4)
  - Markdown claims in Cell 0 (lines `36–37`), Cell 6 (line `263`), and Cell 8 (line `627`)
- **Audit Evidence:**
  1. **Beat 3 transductive leak:** Lines `467–487` construct `vocab`, `idf`, `X_sym`, `W_sym`, symmetric degree normalization `inv_sd`, `K_world`, and `Z_platonic = solve_coherence_capital_lohe(K_world, ...)` across **all 179 concepts simultaneously** — and only at line `524` perform the 60/40 split (`107` train / `72` test) before declaring the 72 concepts `"72 UNSEEN CONCEPTS"`. Quantitative verification shows **`112 / 387` vocabulary tags (`28.9%`) occur exclusively in the 72 held-out test concepts**, yet they directly shape IDF weights, degrees, and the joint oscillator equilibrium of the 107 train anchors.
  2. **Beat 4 contaminated slice:** Lines `641–642` purport to simulate *"72 brand-new concepts arrive"* onto a frozen 107-anchor bath, yet build `K_tr = K_world[np.ix_(tr_idx, tr_idx)]` and `K_cross = K_world[np.ix_(te_idx, tr_idx)]` by slicing the already-transductive `K_world`. Quantitative check against strictly train-only construction shows **`40.98%` relative Frobenius error on `K_tr`**, **`57.66%` relative Frobenius error on `K_cross`**, and un-renormalized train row sums dropping from `0.9839` to **`0.6266`** because every anchor's degree denominator already absorbed edges to the 72 "future" concepts.
- **Concrete Fix:**
  - Perform the 60/40 `tr_idx, te_idx` split *first* in Cell 7.
  - Build a clean helper `build_train_only_coupling(docs, tr_idx, te_idx)` using **strictly train vocabulary, train IDF, and train degrees** (matching `zero_nn_platonic_rotation_7embedders.py:199–247`) to produce strictly inductive `K_tr`, `K_cross`, and (for Beat 4's recomputed-`eigh` demonstration only) properly re-normalized `K_full`.
  - Use strictly inductive frozen-bath settling in Beat 3 (or explicitly label Beat 3 transductive and build clean `K_tr`/`K_cross` from scratch in Beat 4).

### [BLOCKER-5] Leaked Private Monorepo Path & Internal Conversation IDs (`CONV-011/012`) in Public Drop 1 Artifacts
- **Locations:**
  - `experiments/zero_nn_platonic_rotation_7embedders.py:412`: `default=REPO_ROOT.parent.parent / "wayfaring" / "06_intelligence" / "coherence_lattice" / "standalone" / "platonic_rotation_repo" / "embeddings"`
  - `papers/the_platonic_manifold/main.tex:96,346,356` (`CONV-011`, `CONV-012`)
  - `papers/the_platonic_manifold/figures/fig3_coherence_capital_scale_invariance_50k.png` (Panel A title `(CONV-011)` and Panel B title `(CONV-012)` baked into PNG)
- **Audit Evidence:**
  - Line `412` exposes the private internal directory layout (`wayfaring/06_intelligence/coherence_lattice/standalone/...`) and breaks out-of-the-box execution for any external clone of `project-89/platonic-manifolds`.
  - `CONV-011` and `CONV-012` are internal research-log conversation identifiers meaningless to external readers and inappropriate in a flagship manuscript and figure title.
- **Concrete Fix:**
  - Replace line `412`'s default with an environment-variable / repo-relative path (e.g., `pathlib.Path(os.environ.get("PLATONIC_ROTATION_EMBEDDINGS_DIR", REPO_ROOT / "data" / "platonic_rotation_embeddings"))`) with a clear error message pointing users to `https://github.com/project-89/platonic_rotation`.
  - Remove `CONV-011` / `CONV-012` from `main.tex:96,346,356` (replace with receipt filenames or section names) and regenerate `fig3_coherence_capital_scale_invariance_50k.png` without `(CONV-011)` / `(CONV-012)`.

---

## 2. MAJOR Findings

### [MAJOR-1] Abstract and README Misattribute Regime A's `98.2%` (In-Corpus TF-IDF) to the Wikipedia-Only 50K Atlas
- **Locations:** `papers/the_platonic_manifold/main.tex:83`, `papers/the_platonic_manifold/README.md:14`
- **Audit Evidence:** Both lines state that rotating *"our pure-physics WikiText-103 50K Zero-NN Platonic Manifold coordinates"* into all seven embedders hits **`97.3%–98.2%` Top-10 into `OpenAI-3-large`**. In `results/results_zero_nn_platonic_rotation_7embedders.json`, Regime B (WikiText-103 50K) hits **`97.33%`** into `OpenAI-3-large` (`92.00%–97.83%` across the 7 individual embedders), whereas **`98.17%` (`98.2%`) is Regime A** (in-corpus TF-IDF on `corpus.jsonl`), not WikiText-103 50K.
- **Fix:** Rewrite both sentences to distinguish the two regimes cleanly: *"hits **97.3%** Top-10 into `OpenAI-3-large` from the Wikipedia-only 50K atlas (**98.2%** under inductive corpus Coherence Capital)..."*.

### [MAJOR-2] `dim / n_pos = 1.64` Over-Whitening Boundary Falsely Attributed to ChEMBL (Actually `N=200` 5-LLM World Graph)
- **Locations:** `papers/the_platonic_manifold/main.tex:349`, `main.tex:612` (`Table 7`, Falsification Ledger Row 9)
- **Audit Evidence:**
  - `main.tex:349` (ChEMBL bullet) and `main.tex:612` (*"On high-ratio ChEMBL splits ($\mathrm{dim}/n_{\mathrm{pos}}=1.64$), $p=1.0$ can over-whiten"*) claim the `1.64` over-whitening boundary occurred on ChEMBL.
  - Raw source `results/results_coherence_capital_lohe_5llm.json` (`part2_scale_and_size_stress.graph_size_scaling_4_5x["N=200"]`: `N_train=200, dim=128, n_pos_eigs=78 -> 128/78 = 1.641`, where `p=1.0` dropped to `11.08%` vs. `p=0.5` `16.70%`) and `results/FINDINGS_COHERENCE_CAPITAL_LOHE_2026-11-29.md:239` explicitly prove **`dim/n_pos = 1.64` occurred on the `N=200` 5-LLM world-graph size-scaling split**, whereas on ChEMBL Cohort B `dim/n_pos ≈ 1.09` (`dim=192`, `n_pos ∈ [161, 182]`) and `p=1.0` was the top performer (`41.32%`).
- **Fix:** Move the `dim/n_pos = 1.64` boundary disclosure from the ChEMBL bullet to the world-graph size-scaling bullet, and correct Table 7 Row 9 to say *"On over-parameterized $N=200$ world-graph splits ($\mathrm{dim}/n_{\mathrm{pos}}=1.64$), $p=1.0$ over-whitens (`11.08%` vs `16.70%` at $p=\tfrac{1}{2}$); $p=\tfrac{1}{2}$ matches exact $K_+$ support."*

### [MAJOR-3] `G3_dir_svd_unit` Falsely Called "Exact Directed SVD" + Asymmetric Symmetric-vs-Directed Framing on 50K English
- **Locations:** `papers/the_platonic_manifold/main.tex:85,350`, `papers/the_platonic_manifold/README.md:14`
- **Audit Evidence:**
  - `main.tex:350` calls `G2_pmi_svd_unit` (`69.15% T1 / 93.25% T10`) *"randomized PMI-SVD"* and calls `G3_dir_svd_unit` (`73.65% T1 / 96.30% T10`) ***"exact directed SVD"***.
  - In `experiments/zero_nn_e7_frontier/bench_coherence_capital_50k_wikitext.py:391,395` and `results/results_coherence_capital_50k_wikitext.json` (`provenance.svd_method`), **both `G2` and `G3` used the exact same `randomized_svd_fast(oversample=32, n_iter=6, seed=911)`** — indeed, `Figure 3 Panel B` itself prints `"Directed SVD (rand. SVD ref)"` directly above the text!
  - Moreover, highlighting that *directed bipartite* `CC_dirJW_p1.0` (`72.20% / 95.40%`, `119.0 s`) beats *symmetric* `G2_pmi_svd_unit` (`69.15% / 93.25%`, `56.0 s`) omits that:
    - Symmetric-to-symmetric: `CC_sym_p0.5` (`60.80% / 88.40%`, `194.3 s`) **loses** to symmetric `G2_pmi_svd_unit` by `-8.35 pp T1 / -4.85 pp T10`.
    - Directed-to-directed: `CC_dirJW_p1.0` (`72.20% / 95.40%`, `119.0 s`) **trails** directed randomized SVD `G3_dir_svd_unit` (`73.65% / 96.30%`, `24.85 s`, **4.8× faster**); and in `part1b_inductive_unseen_words`, `svd_foldin` (`0.288 ms/word`, `86.20% T1 / 99.60% T10`) is **5.3× faster** and **`+4.60 pp` T1 higher** than `CC_dirJW_p0.5` (`1.523 ms/word`, `81.60% T1 / 99.40% T10`).
- **Fix:** Change `"exact directed SVD"` to `"randomized directed SVD"` in `main.tex:350`; specify `"symmetric randomized PMI-SVD"` whenever citing the `+3.05 / +2.15 pp` gain of directed `CC_dirJW_p1.0`; report symmetric `CC_sym_p0.5` (`88.40%`) and directed SVD timings candidly (framing CC's genuine win as zero-SVD, scale-invariant, physically local dynamics matching directed SVD within `0.90 pp` T10, `p_holm10 = 0.2024`).

### [MAJOR-4] Mismatched Operating Points Conflated in World-Graph Online Insertion Headline (`T=20` Speedup Paired With `T=250` Converged Cosine)
- **Locations:** `main.tex:87,501`, `README.md:16`, `notebooks/the_platonic_manifold_quickstart.ipynb` Cell 10 (line `765`)
- **Audit Evidence:**
  - `main.tex:501` states: *"Across 1,775 insertions into 900 anchors, frozen-bath Lohe ODE settling (T=20) runs in **0.6019 ms/entity** ... matching full transductive recomputation (979.0 ms/entity, 0.0374 anchor drift) to **cos=0.9977** at a **1,626.6× speedup**."*
  - Inspecting `experiments/zero_nn_e7_frontier/bench_online_insertion.py:313,320,333–359` and `results/results_online_insertion_bench.json` proves:
    - `0.6019 ms/entity` and `1,626.6×` (`979.0 / 0.6019`) are at **`T=20`** (benchmarked over `n_bench = 500`), where `cos_to_converged_fixed_point = 0.9915` (`0.991489`), **not** `0.9977`.
    - `mean_cos_online_vs_recompute = 0.9977` compares **`Z_ref_att` (converged `steps=250, tol=1e-6`, >3.2 ms/entity)** against full transductive recomputation on **`n_sampled = 25`** sampled entities (`line 357`), NOT `T=20`!
- **Fix:** Report both operating points accurately: *"At $T=20$ ($0.6019\text{ ms/entity}$ over $500$ timed queries; $1{,}626.6\times$ faster than $979.0\text{ ms}$ full recomputation), frozen-bath settling reaches $\cos=0.9915$ to its own converged fixed point; at convergence ($T \le 250$), it matches full transductive recomputation to $\cos=0.9977$ ($n=25$ sampled, $0.0$ vs.\ $0.0374$ anchor drift)."*

### [MAJOR-5] False Provenance Claim on `reproduce.py` InfoNCE Truncation Errors & Float64 Machine-Epsilon Bound
- **Locations:** `papers/the_platonic_manifold/main.tex:84,233`, `papers/the_platonic_manifold/reproduce.py:56–59`
- **Audit Evidence:**
  - `main.tex:233` claims: *"Direct numerical verification via `reproduce.py` confirms $|\mathrm{LHS}-\mathrm{RHS}| \le 2.22\times 10^{-16}$ across $\beta\in\{0.5,1,2,5\}$ (truncation error vs.\ exact $\mathbb{E}[\exp(\beta\langle z_i,z_j\rangle)]$ is `0.009%` at $\beta=0.5$, `0.087%` at $\beta=1$, `0.927%` at $\beta=2$, diverging to `29.460%` at $\beta=5$)."*
  - Direct execution of `verify_infonce_nematic_identity` on `reproduce.py`'s exact `Z` (`128 × 32`, seed 42) produces:
    - `abs_identity_error = 2.220446e-16` (strictly *greater* than `2.22e-16`; `reproduce.py:59` asserts `<= 2.22e-15`).
    - `truncation_rel_error` = **`0.019%`** ($\beta=0.5$), **`0.177%`** ($\beta=1$), **`1.841%`** ($\beta=2$), **`41.919%`** ($\beta=5$) — NOT `0.009%, 0.087%, 0.927%, 29.460%`! Nor does `reproduce.py` print truncation errors.
  - Those `0.009%..29.460%` figures originated from an unrelated higher-dimensional test (`FINDINGS_WAVE14` / `EXP_NEXT_18`), not `reproduce.py`.
- **Fix:** Either report `reproduce.py`'s exact `128×32` truncation numbers (`0.019%`, `0.177%`, `1.841%`, `41.919%`) and print them in `reproduce.py`, or explicitly attribute `0.009%..29.460%` to the exact `D` / dataset on which they were computed; replace `$\le 2.22\times 10^{-16}$` with `$\le \varepsilon_{\mathrm{mach}} \approx 2.22\times 10^{-16}$` (or `$\le 2.23\times 10^{-16}$`).

### [MAJOR-6] Missing Raw JSON Receipts for Headline Suites (`E6 v4`, `E6 Step 0` `CKA=0.9991`, `E7a`/`E7b`)
- **Locations:** `papers/the_platonic_manifold/main.tex:96,233,419,627`, `papers/the_platonic_manifold/reproduce.py:158–180`
- **Audit Evidence:**
  - `main.tex:96` asserts: *"All empirical suites carry frozen SHA-256 JSON receipts (verified in `<0.1 s` via `reproduce.py`)"*.
  - Searching the entire `platonic-manifolds` repository confirms that **none** of the following raw JSON files exist on disk or in `reproduce.py`:
    - `e6_v4_gpu_results.json` (`results/FINDINGS_E6_v4.md:130` explicitly says `"archived externally"`)
    - `e6_step0_opus_forensics.json` (the sole empirical source of the headline **`CKA = 0.9991`**, `Gram r = 0.9991`, and `98.19%` top-256 variance in `main.tex:84,233` — also `"archived externally"`)
    - `experiments/zero_nn_e7_frontier/v1_1_results/e7_frontier_gpu_results.json` (`audits/FINDINGS_E7.md:155` links to a directory that does not exist in `platonic-manifolds`)
- **Fix:** Either copy the lightweight summary JSONs (`e6_v4_gpu_results.json`, `e6_step0_opus_forensics.json`, `e7_frontier_gpu_results.json`) into `results/` and pin their SHA-256 locks in `reproduce.py`, OR explicitly qualify `main.tex:96,627` to state that `reproduce.py` verifies the 10 bundled analytical/5-LLM/50K/7-embedder/streaming JSON receipts while `E6 v4` / `E7a–b` GPU logs are archived externally and summarized with SHA-256 manifests in `FINDINGS_E6_v4.md` / `FINDINGS_E7.md`.

### [MAJOR-7] `zero_nn_platonic_rotation_7embedders.py`: Unweighted Centroid Mislabeled "Capability-Weighted", Silent `100.0%` Inactive-Token Mask, and Ensemble-Denoising Overclaim
- **Locations:**
  - `experiments/zero_nn_platonic_rotation_7embedders.py:9,195,260–277`
  - `papers/the_platonic_manifold/main.tex:83,188,193,366,372`
- **Audit Evidence:**
  1. **Unweighted vs. Capability-Weighted:** `main.tex:83,188,193` and the script docstring (`line 9`) call the Platonic Centroid *"capability-weighted"*, matching May 2026's `scripts/11_platonic_score.py` (which weighted encoders by centrality). Yet `build_platonic_centroid` (`line 195`) computes a flat **unweighted 1/7 mean** (`np.mean(np.stack(aligned, axis=0), axis=0)`) anchored on `OpenAI-3-large`'s 128-D PCA chart.
  2. **Artificial `100.0%` Active-Token Coverage & Misleading Comment:** `results_coherence_capital_50k_wikitext.json` records `n_active_both = 45,529` active WikiText-103 tokens (`4,728` inactive). However, inspecting `cc_dirjw_p05_80st_s911.npz` reveals `min_norm = max_norm = 1.000000` (`0` zero rows — inactive rows retain random unit-sphere initialization). Thus `active = norms > 1e-6` (`line 262`) is vacuously `True` for all 50,257 tokens, inflating `atlas_active_tokens = 50,257` and `token_coverage_pct = 100.0%`. Furthermore, `line 266` comments `(skipping token 0 and punctuation-only zero rows)` while `line 271` skips neither!
  3. **Interpretive Confound (`main.tex:372`):** Claiming that aligning more strongly to the 7-encoder mean (`82.0%` T1) than to any single encoder (`55.8%–75.5%`) is *"Direct Evidence for Hypothesis B"* overlooks **elementary ensemble variance reduction**: averaging 7 correlated noisy targets increases alignment SNR for *any* shared predictor (including neural predictors — as shown by May 2026's own `PCS ∈ [0.977, 0.998]`). The decisive test of Hypothesis B is that *zero-NN* coordinates align at `95.2%–98.2%` Top-10 in the first place, not that target averaging boosts SNR.
- **Fix:** (i) Either weight `build_platonic_centroid` by capability/centrality or accurately describe Section 4.3's target as the equal-weighted 7-encoder spherical centroid anchored on `OpenAI-3-large`; (ii) mask genuinely inactive WikiText-103 tokens using `tok_counts` (or report exact active-in-WT103 token coverage) and delete the inaccurate `line 266` comment; (iii) temper `main.tex:372` to acknowledge that target averaging reduces per-model noise variance generally while remaining consistent with Hypothesis B.

### [MAJOR-8] Lean 4 Semantic Alignment, Module Attribution, and Theorem Count Discrepancies
- **Locations:** `main.tex:84,242–256,267,338,481–484`; `notebooks/the_platonic_manifold_quickstart.ipynb` Cell 10 (`lines 762,764`)
- **Audit Evidence:** All 14 modules in Table 6 were verified directly against `project-89/Foundation @ 02edd4826` (`286` public thms/lemmas, `203` registered nodes, `0 sorry`, standard axioms only). However, five prose/citation discrepancies overstate or misattribute the verified Lean statements:
  1. **Wrong module attribution (`main.tex:481–484`):** Attributes `frozen_bath_zero_anchor_drift` to `CausalBurgShermanMorrison.lean`; it is actually declared in `ZeroNNFrontierTheorems.lean:1207`.
  2. **Eigenvalue-vector vs. full-matrix optimality (`main.tex:242–254`):** Theorem 3.2 quantifies all items *"Over $\{G \succeq 0 : \Tr(G) = N\}$"*. While `spectral_waterfilling_global_minimizer` (`L1537`) truly optimizes over all PSD trace-$N$ **matrices** `G : Matrix (Fin N) (Fin N) ℝ`, `schatten_p_lohe_eq_diffusionNystrom_t` (`L3360`), `entropicLohe_eq_graphHeatKernel_full_rank` (`L3413`), and `burgLogDetLohe_eq_laplacianResolvent_full_rank` (`L3612`) prove optimality strictly over **spectral vectors** `σ : Fin N → ℝ` (commuting eigenbasis, not arbitrary non-commuting matrices via von Neumann's trace inequality).
  3. **Omitted $d$-regularity / connectedness hypotheses (`main.tex:242,248,338`):** Both `fiedler_bifurcation_threshold_and_rank1_collapse` (`SpectralLoheNystromDuality.lean:2254`) and `coherenceCapital_PR_fiedler_instability` (`CoherenceCapitalPlatonicLohe.lean:1360`) strictly require a **$d$-regular** coupling matrix (`∀ i, ∑_j K i j = d`), plus connectedness (`hconn`) and `IsSimpleFiedlerEigenpair` for Fiedler collapse. `main.tex` omits `$d$-regular` (and empirical $\tilde{K}=D^{-1/2}AD^{-1/2}$ is irregular).
  4. **Abstract $\mathbb{R}$-gating overclaimed as float64 continuous ascent (`main.tex:338`):** `discrete_capital_ascent_certified_trace` (`CoherenceCapitalPlatonicLohe.lean:2164`) proves discrete monotonicity/telescoping for an abstract `C : S → ℝ` when `C(run k) ≤ C(run (k+1))`. Lean proves nothing about IEEE-754 `float64` arithmetic or continuous-time $dC/dt \ge 0$.
  5. **Misnamed theorem citations & inconsistent counts:**
     - `main.tex:255` cites `jordanWielandt_eigenpair_iff_svd` for the harmonic-mean PR lower bound (actually proved in `bipartite_productSphere_frobSq_identity`, `L4137`); `main.tex:254` cites `burgLogDetLohe_eq_laplacianResolvent_full_rank` for the sitewise gradient `+(α/N) C⁻¹ z_i` (actually proved in `burg_logDet_sitewise_directional_deriv`, `L3759`).
     - `main.tex:84` says `(64 Lean 4 theorems)` (`38` in `SpectralLoheNystromDuality` + `26` *registered* in `ZeroNNFrontierTheorems`, conflating theorem count with registered count and spanning non-unification theorems).
     - `main.tex:267` writes `IsotropySNRTradeoffLaws.lean (5 thms)` and `OutOfSampleSpectralTransferLaws.lean (8 thms)` — citing *registered* counts (`5, 8`) as `"thms"`, contradicting Table 6 (`13` Thms / `5` Reg and `11` Thms / `8` Reg).
     - Notebook Cell 10 (`line 764`) states **`ZeroNNFrontierTheorems.lean (42 thms)`** — incorrect (actual: `52` public thms/lemmas, `26` registered nodes).
- **Fix:** Correct every module/theorem citation and count across `main.tex` and the notebook; qualify Theorem 3.2 items 2–3 as *"over $K$-commuting spectra"* (while noting `entropicLohe_heatKernel_matrix_posDef_and_no_collapse` and `burgLogDetLohe_eq_laplacianResolvent_full_rank` prove matrix `PosDef` & resolvent identity); add the `$d$-regular` hypothesis to Theorem 3.2 item 1 and Theorem 4.2 item 3; separate Lean's exact discrete $\mathbb{R}$-monotonicity theorem from empirical `float64` backtracking.

### [MAJOR-9] Prior-Art Misattributions (`Balestriero2026JEPA` & `Roy2007EffectiveRank`) and Missing arXiv IDs in Bibliography
- **Locations:** `papers/the_platonic_manifold/main.tex:140,317,632`, `papers/the_platonic_manifold/references.bib:11–19,175–181`
- **Audit Evidence:**
  1. **`Balestriero2026JEPA` COCO captioning misattributed (`main.tex:140`):** Claims Balestriero & LeCun showed *"rigid-rotation **zero-pair** captioning on COCO"*. Verbatim verification against `/tmp/balestriero_2610_39302.html` (Section 5.1) confirms their COCO captioner fits its orthogonal rotation on **30k Flickr image–caption pairs** (*"one linear map with orthonormal rows, the only part fitted on pairs ... fitted on the 30k Flickr pairs"*); their genuinely pair-free alignment is Section 5.2 zero-shot classification, not COCO captioning.
  2. **`Balestriero2026JEPA` wrong arXiv class & dropped eprints (`references.bib:18`, `main.pdf:20–21`):** `references.bib:18` lists `primaryClass = {cs.LG}`, whereas the actual paper header is **`arXiv:2610.39302v1 [cs.AI] 29 Oct 2026`**. Furthermore, `\bibliographystyle{plainnat}` silently strips `eprint`/`archivePrefix`, causing `[1] Balestriero & LeCun` and `[17] Loshchilov et al.` to render in `main.pdf` with **no arXiv ID or URL**.
  3. **`Roy2007EffectiveRank` misattributed for Participation Ratio (`main.tex:317`):** Cites Roy & Vetterli (2007) directly for `PR(Z) := N^2 / ||Z^T Z||_F^2`. Roy & Vetterli defined Shannon-entropy **Effective Rank** $\exp(-\sum p_k \log p_k)$ on singular values $\sigma_k$, NOT the Rényi-2 / inverse-Simpson **Participation Ratio** $(\sum \lambda_k)^2/\sum \lambda_k^2$ (Bell & Dean 1970; Abbott, Rajan & Sompolinsky 2011; Gao et al. 2017).
- **Fix:** Correct `main.tex:140` to *"cross-dataset COCO captioning via a single rotation fitted on 30k Flickr pairs (and pair-free zero-shot classification)"*; change `primaryClass = {cs.AI}` and add `note = {arXiv:2610.39302}` (and `arXiv:2410.01131` for `Loshchilov2024nGPT`) or use an `eprint`-aware BibTeX style; cite Bell & Dean (1970) / Gao et al. (2017) for Participation Ratio.

---

## 3. MINOR Findings

1. **[MINOR-1] Haar Null Top-1 Rounding Error (`0.2%` vs. `0.13%`) & Regime A/B Mismatch (`main.tex:371,402`, `zero_nn_platonic_rotation_7embedders.py:521`):**
   - `results_zero_nn_platonic_rotation_7embedders.json:376` records `"top1": 0.13`, `"top10": 1.55`. `main.tex:371` and Table 3 (`line 402`) print `0.2%` instead of `0.1%`. In addition, `haar_null_openai` was computed only on Regime A (`Z_te_a @ Q`, uncentered) yet cited inline inside the Regime B paragraph (`main.tex:371`). Proper Regime B Haar null on `OpenAI-3-large` (`Zp_te @ Q`, 50 draws) is `0.24%` T1 / `2.01%` T10; compute and report both explicitly.
2. **[MINOR-2] Broken Sibling Directory Name in `README.md:35`:**
   - References `08_neural_oscillator_manifold/`; actual directory on disk is `papers/08_zero_nn_neural_language_manifold/`.
3. **[MINOR-3] `reproduce.py` Docstring Receipt Count (`9` vs `10`) & Runtime Wording (`< 0.1 s` vs `0.96 s`):**
   - `reproduce.py:14` says `"all 9 pinned frozen experimental receipts"` while line `159` verifies `10`.
   - `main.tex:96,627` and `README.md:18` claim `< 0.1 s` (true post-import: `0.04 s`), whereas full CLI wall-clock time is `0.96 s` (`reproduce.py:7` says `< 2s CPU`). Standardize to `< 1 s` (`0.04 s` post-import).
4. **[MINOR-4] Incomplete `coherence_capital_p=0.5` Row & Minor Cross-Receipt Offset in Table 2 (`main.tex:287`):**
   - Displays `---` for `val_241`, `test T1`, `MRR`, `comb T10` and `144.8` (1 decimal) despite all exact values existing in `results_coherence_capital_lohe_5llm.json` (`PR=144.75`, `val=77.76%`, `test T1=23.30%`, `test T10=68.87%`, `MRR=0.3777`, `comb T10=59.94%`). Note also the `0.06 pp` run-to-run baseline difference (`nystrom_t=0.5`: `68.20%` in `results_pareto_burg_resolvent_5llm.json` vs `68.14%` in `results_coherence_capital_lohe_5llm.json`).
5. **[MINOR-5] "Five" vs. "Six" Analytical Families & Lean CPU Overstatement (`main.tex:142`):**
   - Line `142` says *"we prove in Lean 4 that **six** analytical families compute its spherical equilibrium directly on a CPU"*, clashing with **"five"** elsewhere (`lines 84,266,301`); Lean proves mathematical equivalence, not CPU execution.
6. **[MINOR-6] Selective Omission of Inverted Regime B BGE Scaling (`main.tex:372`):**
   - Reports Regime A monotonic BGE CKA (`0.464 → 0.485 → 0.486`) while omitting that in Regime B (`results_zero_nn_platonic_rotation_7embedders.json:401–405`), `bge_small` exceeds `bge_large` on CKA (`0.533` vs `0.526`), cosine (`0.4914` vs `0.4821`), and LODO T1 (`58.7%` vs `58.2%`).
7. **[MINOR-7] Bibliography / Framing Polish:**
   - Uncited entry `Sharpe2026DeadHead` in `references.bib:37–42`; `@article` instead of `@inproceedings` for `Huh2024Platonic` (`references.bib:1`).
   - `main.tex:144` cites Balestriero & LeCun's unclipped SIGReg collapse (`3 of 36 runs`) without noting their immediately following sentence that gradient clipping stabilizes all tested SIGReg weights ($\lambda \in \{0.005, 0.02, 0.1\}$).
   - `main.log` font warning: `Font shape T1/lmtt/bx/it in size <10.95> not available`.
   - `main.tex:550` cites `"73.81 PPL on WikiText-103 with zero neural networks"` in passing without noting that `FINDINGS_ZERO_NN_LOW_PPL_GEOMETRY_2026-12-07.md` evaluated this on a `4,917`-token sealed `data/2` slice (95% CI `[58.3, 90.8]`), not the full `245,569`-token WikiText-103 test split.
   - Table 3 CKA half-up rounding: `0.5165 → 0.517` (`openai_3_large`), `0.5375 → 0.538` (`e5_large`) — acceptable half-up convention, just note alongside `0.13 → 0.1`.

---

## 4. Verified Positive Controls & Release Preconditions (NOTES)

- **[NOTE-1] Lean 4 Formal Spine Verified Bit-for-Bit at `02edd4826`:** Direct audit of `project-89/Foundation @ 02edd4826` confirms **exact matches** on every single module in Table 6 (`286` public theorems/lemmas, `203` registered nodes, `0 sorry`, axiom basis strictly `⊆ {propext, Classical.choice, Quot.sound}`, `0` assumed nodes in the 14 paper modules; global registry at `02edd4826`: `3,163` nodes across `564` `.lean` files, `3,162` proven + `1` `.assumed` in unrelated `K_BKT`; zero diffs on the 14 modules between `02edd4826` and local `HEAD d2b204feb`).
- **[NOTE-2] `reproduce.py` & Core Receipt Arithmetic Verified:** `PYTHONPATH=../.. .venv/bin/python reproduce.py` exits 0 in `0.04 s` post-import (`0.96 s` wall-clock) and confirms all 10 SHA-256 hashes. Spot-checked cells across Table 2 (`results_pareto_burg_resolvent_5llm.json`), Table 4 (`FINDINGS_E6_v4.md`), `E7a/b` (`FINDINGS_E7.md`), `LivingPlatonicManifold` (`results_living_manifold_surprise_5llm.json`), `5-seed` Top-10/Holm p-values (`results_adiabatic_ablation_5seed.json`), and `50K` word/sentence metrics (`results_coherence_capital_50k_wikitext.json`) match raw receipts exactly outside the specific findings above.
- **[NOTE-3] Public GitHub Precondition:** `notebooks/the_platonic_manifold_quickstart.ipynb` Cell 1 runs `pip install git+https://github.com/project-89/platonic-manifolds.git` (`pyproject.toml` verified clean, NumPy+SciPy only). Ensure `project-89/platonic-manifolds` and `project-89/Foundation` are publicly pushed with all remediation commits prior to publishing Launch Drop 1.


---

# Round-2 Strict Zero-Trust Re-Audit Verification

**Re-Audit Date:** 2026-12-09 (post-remediation verification)  
**Scope:** Independent on-disk re-verification of every Round-1 finding (`[BLOCKER-1..5]`, `[MAJOR-1..9]`, `[MINOR-1..7]`), visual inspection of the recompiled 25-page `main.pdf` and updated PNG figures, live execution of `reproduce.py` and the Colab quickstart notebook, and regression check across all modified Drop 1 artifacts.  
**Round-2 Severity Tally:** **`0 BLOCKER · 0 MAJOR · 2 MINOR · 0 NOTE`**  
**Final Round-2 Verdict:** **`PASS`** *(Release-ready for Launch Drop 1. All 5 Round-1 BLOCKERs, all 9 Round-1 MAJORs, and all 7 Round-1 MINORs are independently verified closed on disk; only 2 tiny cosmetic polish items remain.)*

---

## 1. Round-2 Closure Verification Matrix

### 1.1 BLOCKERs (5 / 5 Closed)

| ID | Round-1 Finding | Status | Verified Round-2 Evidence on Disk |
|---|---|---|---|
| **BLOCKER-1** | Stale `main.pdf` (`Table 6/7` dumped after References; `tab:seven_embedders` margin collision) | **CLOSED** | `main.pdf` (`2026-12-09 12:12:22`) strictly newer than `main.tex` (`12:12:09`). `main.log` has **0 warnings**, **0 undefined refs/citations**, **0 font warnings**, max overfull `3.4852 pt` (lines 249–250). `\clearpage` before `\bibliography{references}` cleanly keeps all 7 tables and 7 figures in-section (Tables 1–7 on pages 6, 11, 15, 16, 20, 22; References on pages 24–25). Visually verified rendered PNGs of Pages 11, 13, 15, 16, 20, 22, 24, 25: zero overflow, zero collision. |
| **BLOCKER-2** | Table 5 mixed per-stage rebuild ms (`1,005 / 976 ms`) with per-item ms (`0.156–0.248 ms`) | **CLOSED** | `main.tex:513–527` (rendered Page 20) renames column to `Latency (Item vs. Stage)`, labels `1,005 ms / stage‡` and `976 ms / stage‡` vs. `0.156–0.248 ms / item†` and `1.523 ms / word`, and explicitly attributes `‡` to `results_adiabatic_ablation_5seed.json` (900 anchors + 629 queries) and `†` to `results_living_manifold_surprise_5llm.json` (629 streamed items). |
| **BLOCKER-3** | LODO target leakage in `zero_nn_platonic_rotation_7embedders.py` (`platonic_centroid` fitted on all 2,000 sentences before LODO) | **CLOSED** | `zero_nn_platonic_rotation_7embedders.py:139–178,549–550,580–586` refits `build_platonic_centroid(embs, tr_d, d_chart=128)` strictly inside each of the 10 LODO folds (`tr_d` only) for BOTH Regime A (`93.35%` LODO T10, `63.10%` LODO T1) and Regime B (`67.25%` LODO T1 / `95.50%` LODO T10 / `cos=0.4786`). Re-run receipt `results_zero_nn_platonic_rotation_7embedders.json` (`sha256:555def0de3e7..`) is pinned in `reproduce.py:174` and matches `main.tex:372,393` (`93.4`, `67.3/95.5`). |
| **BLOCKER-4** | Transductive leakage in `notebooks/the_platonic_manifold_quickstart.ipynb` Beat 3 & Beat 4 | **CLOSED** | Cell 7 (`lines 466–519`) performs `tr_idx, te_idx` split FIRST, builds strictly train-only `K_tr`, `K_cross`, `K_full` via `build_train_only_coupling` (`275` train-only tags), solves `Z_tr_cc` on train anchors ONLY, and settles `Z_te_cc` inductively with `0.0` anchor drift. Cell 9 (`lines 660–724`) reuses strictly train-only `K_tr`, `K_cross`, `bath_tr`, `chart_R0`. All 6 code cells executed cleanly in Python offline mode (`HAS_GPT2=False`) with zero errors. |
| **BLOCKER-5** | Hardcoded sibling repo path (`wayfaring/...`) and internal `CONV-011/012` IDs in `main.tex` & `fig3` | **CLOSED** | `zero_nn_platonic_rotation_7embedders.py:415–425` resolves embeddings via `PLATONIC_ROTATION_EMBEDDINGS_DIR` or `REPO_ROOT / "data" / "platonic_rotation_embeddings"` (zero `/Users/`, `/home/`, or `wayfaring` paths across the entire Drop 1 bundle). Zero `CONV-011`/`CONV-012` occurrences remain in `main.tex` or regenerated `fig3_coherence_capital_scale_invariance_50k.png` (visually verified on Page 13). |

### 1.2 MAJORs (9 / 9 Closed)

| ID | Round-1 Finding | Status | Verified Round-2 Evidence on Disk |
|---|---|---|---|
| **MAJOR-1** | Conflated `98.2%` (Regime A inductive corpus CC) with `97.3%` (Regime B Wikipedia-only 50K) in Section 1 | **CLOSED** | `main.tex:83` and `README.md:14` cleanly separate `97.3%` (cross-corpus Wikipedia-only 50K Atlas) from `98.2%` (inductive corpus CC). |
| **MAJOR-2** | `dim/n_pos = 128/78 = 1.64` (`11.08%` vs. `16.70%`) misattributed to ChEMBL | **CLOSED** | `main.tex:348–349` and Table 7 Row 9 (`main.tex:612`, Page 22) accurately attribute `dim/n_pos = 128/78 = 1.64` (`11.08%` vs. `16.70%`) to the over-parameterized `N=200` world-graph split, and note ChEMBL separately (`dim/n_pos ≈ 1.09`, `41.32%`). |
| **MAJOR-3** | `"exact directed SVD"` misnomer & missing `CC_sym_p0.5` / `svd_foldin` disclosures | **CLOSED** | `main.tex:85,350,356,503`, `README.md:14`, and regenerated `fig3` Panel B use `"randomized directed SVD"` and `"symmetric randomized PMI-SVD"` (`69.15%/93.25%, 56.0 s`), explicitly report `CC_sym_p0.5` (`60.80%/88.40%, 194.3 s`), `G3_dir_svd_unit` (`73.65%/96.30%, 24.85 s`), and `svd_foldin` (`86.20% T1 / 99.60% T10, 0.288 ms/word`). |
| **MAJOR-4** | `0.60 ms` (`T=20`, `cos=0.9915`) conflated with converged `cos=0.9977` (`T<=250`) | **CLOSED** | `main.tex:87,501`, `README.md:16`, and notebook Cell 10 (`line 780`) clearly separate fast `T=20` (`0.6019 ms/entity` over `n=500`, `1,626.6x` speedup, `cos=0.9915` to fixed point) from converged `T<=250` (`cos=0.9977` vs. transductive recompute on `n=25`). |
| **MAJOR-5** | Exact-identity residual `< 1e-15` vs. `reproduce.py` `<= 2.22e-16`, and unverified truncation percentages | **CLOSED** | `main.tex:84,233` and `reproduce.py:8,56–63,83` align verbatim: `<= eps_mach ≈ 2.22e-16` (`2.220e-16`), and `reproduce.py` live-prints and verifies `0.019%, 0.177%, 1.841%, 41.919%` on `N=128, D=32, seed 42`. |
| **MAJOR-6** | Claimed `"every JSON receipt verified by reproduce.py"` while E6 v4 / E7a–b receipts are externally archived | **CLOSED** | `main.tex:96,233,627` and `README.md:27` explicitly scope `reproduce.py` to the 10 bundled SHA-256-locked receipts and direct readers to `FINDINGS_E6_v4.md` and `FINDINGS_E7.md` for the externally archived GPU experiment SHA-256 manifests. |
| **MAJOR-7** | Overstated `"7-encoder centroid"` as `Platonic Centroid` without noting variance reduction; misleading `atlas_active_tokens`/`token_coverage_pct` metadata | **CLOSED** | `main.tex:83,363,366,372,379,393,406`, `README.md:14`, notebook `line 776`, and `zero_nn_platonic_rotation_7embedders.py:9,271–292,608` name it `"equal-weighted 7-encoder spherical centroid"`, acknowledge ensemble variance reduction, replace the misleading fields with `atlas_wt103_active_tokens_from_receipt: 45529` and `gpt2_vocab_lookup_pct: 100.0`, and remove the erroneous token-0 comment. |
| **MAJOR-8** | Lean 4 semantic overstatements (`d`-regular, full spectrahedron vs. `K`-commuting, `frozen_bath_zero_anchor_drift` module, theorem/reg counts, discrete gating vs. float64) | **CLOSED** | Verified directly in `main.tex:84,244–255,267,338,481,484,580–596` (Page 22): `frozen_bath_zero_anchor_drift` correctly attributed to `ZeroNNFrontierTheorems.lean`; `$d$-regular` + `connected` + `simple Fiedler` hypotheses explicitly stated; full spectrahedron (`spectral_waterfilling_global_minimizer`) distinguished from `K`-commuting spectra (`schatten_p`, `entropicLohe`, `burgLogDetLohe`) with matrix-level `entropicLohe_heatKernel_matrix_posDef_and_no_collapse`, `burg_logDet_sitewise_directional_deriv`, and `bipartite_productSphere_frobSq_identity` cited; discrete $\mathbb{R}$-valued gating separated from float64 backtracking; counts fixed (`90` core theorems = `52+38`; `13/5` and `11/8` in `tab:lean` and notebook Cell 10). |
| **MAJOR-9** | Citation metadata & attribution bugs (`Balestriero2026` category & arXiv visibility, `Cheng2026` cross-dataset wording, `Roy2007` misapplied to PR) | **CLOSED** | Verified in `references.bib` and rendered Pages 24–25: `[1]` displays `arXiv:2610.39302 [cs.AI]`, `[19]` displays `arXiv:2410.01131 [cs.LG]`, `[13]` displays `arXiv:2405.07987`; `main.tex:140` accurately cites `Cheng2026` (*cross-dataset COCO captioning via a single rigid rotation fitted on 30k Flickr pairs, and pair-free zero-shot classification*); `Bell1970PR` `[2]` & `Gao2017PR` `[9]` are cited for PR while `Roy2007EffectiveRank` `[22]` is scoped strictly to Shannon-entropy effective rank. |

### 1.3 MINORs (7 / 7 Closed)

| ID | Round-1 Finding | Status | Verified Round-2 Evidence |
|---|---|---|---|
| **MINOR-1** | Regime A Haar null rounded inconsistently & Regime B Haar null missing | **CLOSED** | `results_zero_nn_platonic_rotation_7embedders.json` adds `haar_null_openai_regime_b` (`0.20% / 2.10%`); Table 3 (`main.tex:402`, Page 15) shows `0.1 / 1.6` (Regime A) and `0.2 / 2.1` (Regime B). |
| **MINOR-2** | Broken relative link `08_zero_nn_platonic_manifold/` in `README.md` | **CLOSED** | `README.md:35` fixed to `08_zero_nn_neural_language_manifold/`. |
| **MINOR-3** | `reproduce.py` docstring said `9` locks and runtime varied (`0.05s` vs `< 2s`) | **CLOSED** | `reproduce.py:7,14` fixed to `10` receipts; runtime standardized to `< 1 s CLI (0.04 s post-import)` in `main.tex:96,627`, `README.md:18`, and `reproduce.py:7`. Live run exited `0` in `0.04 s` post-import (`1.25 s` CLI) with `10/10` SHA-256 locks passing. |
| **MINOR-4** | Table 2 left `coherence_capital_p=0.5` cells blank (`---`) | **CLOSED** | `main.tex:287,301` (Page 11) populates all 6 columns (`144.75`, `77.76%`, `23.30%`, `68.87%`, `0.3777`, `59.94%`) with a `†` footnote disclosing the `0.06 pp` cross-receipt offset. |
| **MINOR-5** | Section 2 said `"four analytical families"` & conflated Lean with empirical sweeps | **CLOSED** | `main.tex:142` fixed to `"five analytical families"` and cleanly separates Lean 4 theorem proving from empirical CPU computation. |
| **MINOR-6** | Section 4.3 omitted Regime B BGE CKA (`0.533` vs. `0.526`) and LODO T1 nuance | **CLOSED** | `main.tex:372` explicitly discloses BGE-small CKA (`0.533` vs. `0.526`) and LODO T1 (`58.7%` vs. `57.3%/58.2%`). |
| **MINOR-7** | Unused `Sharpe2026DeadHead` bib entry, `Huh2024` `@article`, missing clipping caveat, font warning, `73.81 PPL` slice | **CLOSED** | `Sharpe2026DeadHead` removed (`0` uncited keys); `Huh2024Platonic` is `@inproceedings`; `main.tex:144` adds gradient-clipping note; `\textup{\texttt{...}}` eliminates font warning; `main.tex:550` scopes `73.81 PPL` to `"a sealed 4,917-token WikiText-103 data/2 slice, 95% CI [58.3, 90.8]"`. |

---

## 2. Residual Non-Blocking Cosmetic MINORs Found in Round 2 (2 Total)

1. **`[R2-MINOR-1]` Table 3 caption states *"half-up rounding"*, while 5 `.x5` LODO cells used round-half-to-even (`main.tex:395,398,400,406`):**
   - Exact `Decimal(ROUND_HALF_UP)` check on `results_zero_nn_platonic_rotation_7embedders.json` shows 5 `.x5` values rendered with half-to-even (`gemini_001` A_LO10 `84.05 -> 84.0`, `bge_base` A_LO10 `86.55 -> 86.5`, `bge_base` B_LO10 `92.05 -> 92.0`, `mpnet_base` A_LO10 `72.55 -> 72.5`, `mpnet_base` B_LO10 `80.05 -> 80.0`), while other `.x5` cells (`platonic_centroid` B_LO1 `67.25 -> 67.3`, `e5_large` B_LO10 `92.95 -> 93.0`, `bge_small` B_LO10 `92.65 -> 92.7`) used half-up. All deltas are `0.05 pp` and purely cosmetic; either drop `"half-up rounding"` from the caption or apply `ROUND_HALF_UP` uniformly on a future pass.
2. **`[R2-MINOR-2]` Minor stale prose/stdout strings in helper artifacts:**
   - `experiments/zero_nn_platonic_rotation_7embedders.py:667` prints hardcoded `"0.18ms settling"` to stdout (actual JSON receipt value is `0.1714 ms`, accurately reported as `0.171 ms` / `0.17 ms` in `main.tex` and Figure 7).
   - `notebooks/the_platonic_manifold_quickstart.ipynb` Cell 6 markdown (`line 262`) still describes Beat 3 prose as solving across `179` concepts rather than mentioning the strictly inductive `107`-anchor train-only split now executed in Cell 7; Cell 0 (`line 34`) writes `<= 2.22e-16` and Cell 4 (`line 188`) writes `dC/dt >= 0`.

---

## 3. Final Release Certification

- **`reproduce.py` Verification:** Exit code `0`, `0.04 s` post-import (`1.25 s` CLI), `10/10` SHA-256 locks PASSED (including `results_zero_nn_platonic_rotation_7embedders.json` at `sha256:555def0de3e7..`), live InfoNCE identity residual `2.220e-16` and truncation percentages `[0.019%, 0.177%, 1.841%, 41.919%]` verified.
- **PDF Build & Visual Integrity:** `main.pdf` cleanly compiled after `main.tex` with `0` warnings and `0` layout/margin defects across all 25 pages.
- **Zero-Leakage & Hygiene Integrity:** Clean per-fold LODO centroid refitting in `zero_nn_platonic_rotation_7embedders.py`, clean inductive train-only splits in `the_platonic_manifold_quickstart.ipynb`, zero leaked host paths or internal `CONV-011/012` markers.

**Final Round-2 Verdict: `PASS` (`0 BLOCKER · 0 MAJOR · 2 MINOR`). Ready for Launch Drop 1.**
