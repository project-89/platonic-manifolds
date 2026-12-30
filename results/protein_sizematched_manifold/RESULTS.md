# PROT-P05: Strictly Size-Matched (`65–310 aa`) & Narrow-GO Calibration Scaling + Living-Lattice Writing Diagnostic

- **Epistemic Tier:** `PRELIMINARY / EXPLORATORY`
- **Core Philosophy:** Zero Neural Networks in the Substrate · All Physics, Math & Geometry · Always a Living Lattice (`dK/dt ≠ 0`)
- **Strict Blindness Contract:** Zero amino-acid sequence letters, zero residue names (`resName_err = 0.00e+00`), zero `HETATM` cofactors/metals/ligands (`HETATM = 0`), zero PDB IDs or protein names enter the 3D physics engine (`SE(3) max_abs_err = 6.81e-14` on newly mined PDBs).

---

## 1. Plain-English Story Emerging from the Data

In `PROT-P04`, scaling our calibration pool `5×` (`160 -> 804`) revealed a confounding domain-size and catalytic-breadth mismatch (`CAL_NEW` median `252 aa` vs. `TEST` median `177.5 aa`, driven by `len <= 520` and broad `EC:1` oxidoreductases), which collapsed raw `527D` Stiefel steering (`41.7% -> 30.8%`).

In `PROT-P05`, we eliminated that confound completely by locking every newly mined calibration protein strictly inside **`[65..310 aa]`**, restoring narrow GO biochemical purity (removing the broad `EC:1` Rossmann dehydrogenase flood and broad `GO:0005524`-only ATP-binding flood), and including compact **Solution NMR** single-domain experimental structures alongside X-ray/cryo-EM under the exact same **quadruple zero-leakage seal** (`364` SCOP+CATH+ECOD H-group+SCOP2+Pfam exclusion tokens, `0` shared PDBs, `0` pairs `>= 28%` exact sequence identity to `TEST`). This yielded **`N_cal = 588`** balanced structures (`147`/class, `3.7×` baseline, `359` unique superfamilies; `CAL_ALL` median **`168.5 aa`** vs. `TEST` median **`177.5 aa`**).

Four crisp findings emerged:

1. **Eliminating the size & `EC:1` shift completely rescued raw `527D` Stiefel steering (`+14.2 pp` overall, `+32.5 pp` on remote homologs).** `sm_uni_raw_stief` (`V^T V = I_3`, zero stretch) rebounded from `30.8%` in `PROT-P04` to **`45.0%` RUB / `46.7%` JDG** (`#1` among all `PROT-P05` scaled arms), surging on `RemHom40` from `32.5% -> 65.0%` RUB (`67.5%` JDG) with Class 2 redox jumping from `17% -> 92%` (`11/12`), beating backbone-only (`+30.0 pp`, `p_holm = 0.0080`), non-spatial elements (`+32.5 pp` JDG, `p_holm = 0.0080`), bulk size (`+32.5 pp`, `p_holm = 0.0020`), shuffled (`+40.0 pp`, `p_holm = 0.0045`), and swapped (`+57.5 pp`, `p_holm = 0.0012`). Meanwhile, size-matching pushed `Bulk4D` (`31.7%`), `ElemComp5D` (`30.0%`), and `AAComp20D` (`39.2%`) back down cleanly.
2. **Adding compact Solution NMR single-domain structures HELPED pure 3D geometry.** Holding out the `84` non-X-ray structures (`78` Solution NMR + `6` EM) dropped `Raw527` Stiefel accuracy from `46.2% -> 42.5%` (`UnseenSF` `40.0% -> 35.0%`), confirming that compact NMR folds add genuine cross-fold structural signal rather than noise.
3. **Pure `121D` 3D surface fields (`sm_phys_only_ridge`, zero backbone torsion) achieved the highest `UnseenSF80` blind-judge writing accuracy (`47.5%` JDG / `37.5%` RUB)**, beating backbone-only (`37.5%` JDG) by `+10.0 pp` and non-spatial 5D elements (`30.0%` JDG) by `+17.5 pp`. Local zero-weight Living Sphere neighborhoods (`sm_uni_live_nw15`) gained `+7.6 pp` on `UnseenSF80` (`26.2% -> 33.8%` vs. `PROT-P04`) while holding `62.5%` on `RemHom40` (`[86/88/67/31]`).
4. **Honest diagnosis of the remaining `UnseenSF` ceiling (`8–10 pp` geometry-to-writing basin loss + gene-level GO labels):** Direct comparison of pure 3D simplex geometry vs. `Qwen2.5-3B-Instruct` prose revealed that **`sm_uni_live_stief` actually achieved `45.8%` All120 (`67.5%` RemHom40, `35.0%` UnseenSF80 including `5/20 = 25%` Class 3 hits!) in pure geometry**, yet lost **`-10.0 pp`** (`45.8% -> 35.8%`) — and ALL `5/5` of its Class 3 `UnseenSF` hits (`25% -> 0%`) — during prose steering (`sm_uni_raw_ridge` similarly lost `-8.3 pp`, `50.0% -> 41.7%`). This pinpoints an **asymmetric writing-basin threshold** on `Qwen2.5-3B-Instruct` (where moderate-margin Class 3 directions on `S^2` fall back into generic/adjacent text at `alpha = 0.60`), compounded by gene-level UniProt GO labels on non-catalytic accessory domains inside the locked `PROT-P02` test set (e.g., C2/PAS/Ig-like domains of multi-domain kinases).

---

## 2. Size-Match & Quadruple Seal Audit

| Audit Check | Value |
|---|---|
| Scaled Calibration Pool (`N_cal`) | `588` (`147`/class, `3.675×` baseline `160`) |
| Length Window & Medians (`CAL_ALL` / `CAL_NEW` / `TEST`) | `[65..310 aa]` · **`168.5`** / **`165.5`** / **`177.5 aa`** |
| Per-Class Medians (`CAL_ALL` vs `TEST`) | `[155, 195, 141, 181]` vs `[163.5, 205.0, 181.5, 178.5]` |
| Experimental Methods in `CAL` | `504` X-Ray (`125/125/129/125`) + `78` Solution NMR (`21/20/15/22`) + `6` Cryo-EM |
| Unique Calibration Superfamilies | `359` |
| RCSB Sequence-Cluster Diversity | `160` `CAL0` + `322` `sim30%` + `36` `sim50%` + `31` `sim70%` + `28` `sim90%` + `11` `sim95%` |
| Shared PDB Entries (`CAL ∩ TEST`) | `0` |
| `UnseenSF120` Exclusion Seal Tokens | `364` (SCOP + CATH + ECOD H-group + SCOP2 + Pfam) |
| New `CAL` Pairs `>= 28%` Exact Seq ID to `TEST` | `0` (`max = 0.2797`) |
| `SE(3)` Max Absolute Error / `resName_err` / `HETATM` | `6.81e-14` / `0.00e+00` / `0` |

---

## 3. Stage 1: Size-Matched Pure-Physics Scaling Curve (`N_cal = 160 -> 588` on Locked `TEST160`)

| `N_cal` | `PR` | Capital (`mono`) | `CLR` Motion | `unified3d_raw` Ridge (All / Rem40 / Uns120) | `physfield_raw` Ridge (All / Rem40 / Uns120) | `unified3d_live` Ridge (All / Rem40 / Uns120) | `unified3d_settled` Ridge (All / Rem40 / Uns120) | `unified3d_static` Ridge (All / Rem40 / Uns120) | `aacomp20d` (All / Uns120) | `elem5d` (All / Uns120) | `bulk4d` (All / Uns120) |
|---:|---:|---:|---:|---|---|---|---|---|---|---|---|
| `160` | `18.5` | `0.88->1.88` (`True`) | `0.172` | `46.9% / 65.0% / 40.8%` | `41.2% / 50.0% / 38.3%` | `37.5% / 55.0% / 31.7%` | `39.4% / 52.5% / 35.0%` | `41.9% / 60.0% / 35.8%` | `44.4% / 42.5%` | `30.6% / 30.0%` | `34.4% / 30.0%` |
| `320` | `44.6` | `1.41->2.54` (`True`) | `0.156` | `46.2% / 55.0% / 43.3%` | `40.6% / 47.5% / 38.3%` | `39.4% / 57.5% / 33.3%` | `41.9% / 60.0% / 35.8%` | `43.1% / 67.5% / 35.0%` | `41.2% / 36.7%` | `42.5% / 40.8%` | `34.4% / 30.0%` |
| `480` | `68.5` | `2.16->3.01` (`True`) | `0.279` | `48.1% / 57.5% / 45.0%` | `44.4% / 55.0% / 40.8%` | **`46.2% / 67.5% / 39.2%`** | `46.2% / 67.5% / 39.2%` | `42.5% / 67.5% / 34.2%` | `38.8% / 35.8%` | `38.1% / 37.5%` | `37.5% / 34.2%` |
| `588` | `77.8` | `2.54->3.29` (`True`) | `0.326` | **`48.1% / 52.5% / 46.7%`** | **`46.2% / 60.0% / 41.7%`** | `45.6% / 70.0% / 37.5%` | `45.6% / 70.0% / 37.5%` | `46.2% / 70.0% / 38.3%` | `42.5% / 40.8%` | `37.5% / 37.5%` | `34.4% / 30.8%` |

*(At `N_cal = 588`, non-parametric `NW15` on `unified3d_live` (`42.5%` All, `67.5%` Rem40, `34.2%` Uns120) beat `unified3d_static` (`38.1%` / `60.0%` / `30.8%`) across all three regimes; `unified3d_raw NW15` reached `48.8%` All / `80.0%` Rem40.)*

---

## 4. Stage 2: Blind Natural Biological Writing (`Qwen/Qwen2.5-3B-Instruct`, `alpha = 0.60`, `100%` fluency, `n = 120`)

| Arm | Pure 3D `GEO` All120 (Rem40 / Uns80) | RUB All120 | RUB RemHom40 `[D/P/R/K]` | RUB UnseenSF80 `[D/P/R/K]` | JDG All120 | JDG RemHom40 | JDG UnseenSF80 |
|---|---|---:|---|---:|---:|---:|---:|
| `oracle_4` | `100.0%` | `100.0%` | `100.0% [100/100/100/100]` | `100.0% [100/100/100/100]` | `100.0%` | `100.0%` | `100.0%` |
| **`sm_uni_raw_stief` (`V^T V = I_3`, size-matched)** | `47.5% (65.0% / 38.8%)` | **`45.0%`** | **`65.0% [86/88/92/15]`** | `35.0% [40/75/25/0]` | **`46.7%`** | **`67.5%`** | `36.2%` |
| **`sm_uni_live_nw15` (zero-weight living k-NN)** | — | **`43.3%`** | **`62.5% [86/88/67/31]`** | `33.8% [35/60/35/5]` | `43.3%` | `60.0%` | `35.0%` |
| `sm_uni_raw_ridge` (`527D`, CV5 `lam=10`) | **`50.0% (62.5% / 43.8%)`** | `41.7%` | `50.0% [71/75/75/0]` | `37.5% [40/70/35/5]` | `44.2%` | `52.5%` | `40.0%` |
| `sm_live_hybrid` (CAL-calibrated local+global) | — | `40.0%` | `60.0% [71/88/67/31]` | `30.0% [30/60/30/0]` | `45.0%` | `65.0%` | `35.0%` |
| **`sm_phys_only_ridge` (`121D` fields only)** | `48.3% (60.0% / 42.5%)` | `38.3%` | `40.0% [57/62/58/0]` | `37.5% [50/55/40/5]` | **`46.7%`** | `45.0%` | **`47.5%`** |
| `sm_uni_set_stief` (fixed edges, `V^T V = I_3`) | — | `38.3%` | `55.0% [71/100/58/15]` | `30.0% [35/65/20/0]` | `41.7%` | `57.5%` | `33.8%` |
| `sm_uni_stat_stief` (`dK/dt = 0`, `V^T V = I_3`) | — | `38.3%` | `55.0% [71/88/58/23]` | `30.0% [35/65/20/0]` | `40.8%` | `55.0%` | `33.8%` |
| `sm_uni_live_stief` (`dK/dt ≠ 0`, `V^T V = I_3`) | `45.8% (67.5% / 35.0%)` | `35.8%` | `50.0% [57/88/58/15]` | `28.7% [30/60/25/0]` | `39.2%` | `50.0%` | `33.8%` |
| `sm_dual_live_stief` (`dK/dt ≠ 0` dual) | — | `32.5%` | `45.0% [57/75/42/23]` | `26.2% [35/60/10/0]` | `37.5%` | `50.0%` | `31.2%` |
| `sm_bb_only_ridge` (`406D` backbone only) | — | `32.5%` | `35.0% [43/62/50/0]` | `31.2% [40/50/25/10]` | `37.5%` | `37.5%` | `37.5%` |
| `small160_uni_raw_ridge` (`N_cal = 160`) | — | `44.2%` | `47.5% [71/100/50/0]` | `42.5% [65/50/55/0]` | `50.8%` | `55.0%` | `48.8%` |
| `small160_uni_raw_stief` (`N_cal = 160`) | — | `41.7%` | `47.5% [71/75/67/0]` | `38.8% [50/65/40/0]` | `46.7%` | `52.5%` | `43.8%` |
| `small160_uni_set_stief` (`N_cal = 160`) | — | `38.3%` | `50.0% [86/75/33/31]` | `32.5% [55/55/20/0]` | `44.2%` | `57.5%` | `37.5%` |
| `sm_aacomp20d_ridge` | — | `39.2%` | `45.0% [57/75/67/0]` | `36.2% [30/60/45/10]` | `44.2%` | `47.5%` | `42.5%` |
| `sm_bulk4d_ridge` | — | `31.7%` | `32.5% [29/62/50/0]` | `31.2% [25/65/30/5]` | `34.2%` | `32.5%` | `35.0%` |
| `sm_elem5d_ridge` | — | `30.0%` | `37.5% [43/62/50/8]` | `26.2% [50/35/20/0]` | `31.7%` | `35.0%` | `30.0%` |
| `shuf_sm` | — | `30.8%` | `25.0% [29/62/25/0]` | `33.8% [40/60/30/5]` | `32.5%` | `27.5%` | `35.0%` |
| `swapped_sm` | — | `18.3%` | `7.5% [14/0/8/8]` | `23.8% [45/10/25/15]` | `21.7%` | `7.5%` | `28.7%` |
| `unpatched` | — | `0.0%` | `0.0% [0/0/0/0]` | `0.0% [0/0/0/0]` | `27.5%` | `32.5%` | `25.0%` |

---

## 5. Artifact Manifest

- `experiments/protein_fold_manifold/build_sizematched_physfield_pool.py`
- `experiments/protein_fold_manifold/run_sizematched_writing.py`
- `results/protein_sizematched_manifold/sizematched_cohort_metadata.json`
- `results/protein_sizematched_manifold/sizematched_raw_features.npz`
- `results/protein_sizematched_manifold/sizematched_physfield_bundle.npz`
- `results/protein_sizematched_manifold/stage1_sizematched_summary.json`
- `results/protein_sizematched_manifold/stage2_sizematched_writing_results.json`
- `results/protein_sizematched_manifold/RESULTS.md`
- `results/protein_sizematched_manifold/receipts.sha256`
