# Adversarial Audit — Legacy 3D Electron-Density / Resonance Atlas Stack (Nov 2025)

- **Date:** 2026-11-27
- **Auditor:** Independent Claude Opus adversarial review + direct line-by-line source verification
- **Raw Opus output (preserved unmodified):** `OPUS_ADVERSARIAL_AUDIT_LEGACY_ELECTRON_DENSITY_2026-11-27.md`
- **Verdict:** **`DO NOT REUSE AS-IS — REBUILD CLEANLY`**
- **Scope Impact on Current Work:** **Zero impact** on our modern Zero-NN Platonic Manifold / Nematic Lohe / `E7 v1.1.1` / Lean 4 work (`git grep` confirms none of those import `coherence_lattice/cgat/model_torch.py` or the legacy chemistry modules). Legacy callers (`experiments/eeg_transference/25–38`, `experiments/resonance_model/20_rlm_text_cgat_drive.py`, `coherence_lattice/controller/rt_cgat.py`, `coherence_lattice/decoder/codebook_fingerprint.py`, and legacy `scripts/*`) do import `model_torch.py` and should be treated with caution regarding `P0-4` and `P1-5`.

---

## 1. P0 — Critical Invalidation Findings (All 6 Verified Against Source)

| ID | File & Lines | Defect | Consequence |
|---|---|---|---|
| **P0-1** | `coherence_lattice/cubes.py:137–152, 170–188` vs. `coherence_lattice/field.py:48–67` | **Cube round-trip scrambles every 3D z-slice.** `np.meshgrid(xs, ys, zs, indexing='xy')` produces shape `(ny, nx, nz)`, so `np.transpose(rho, (2, 1, 0))` yields `(nz, nx, ny)` — not `(nz, ny, nx)`. `write_cube` writes header `(len(xs), len(ys), len(zs))` then loops `(nz, nx, ny)`; `load_density` reshapes back to `(nz, ny, nx)`. | Whenever `nx != ny` (almost every molecule), every z-slice is scrambled rather than transposed. Hits every `psychedelics_atlas` entry and every `chem_generator` call. Deterministic, so repeat runs silently look consistent. |
| **P0-2** | `coherence_lattice/cubes.py:98–105, 143–149` | **Promolecular "electron density" is element-blind & inverted.** Line 149 uses `math.exp(0.0) * exp(-r²/(2σ²))` — unit amplitude `1.0` for every atom regardless of atomic number `Z`, with `_sigma_for_Z` driven solely by `_VDW_RADIUS` (missing Br, I, metals). | Because VdW radius decreases across period 2 (`C 1.7 > N 1.55 > O 1.52 > F 1.47`, `H 1.2`), integrated weight gives H `0.62×` C and O `0.85×` C — **inverting C vs. N/O/F electron ordering**. |
| **P0-3** | `coherence_lattice/chem_api.py:68, 121–122`, `scripts/build_psychedelics_atlas.py:23` | **Zero SO(3) rotational invariance + severe `H × W` size confound.** Projects along arbitrary unaligned RDKit Cartesian axes `[0, 1, 2]` and sets lattice `dims = [d2.shape[0], d2.shape[1]]`. | Rotating a molecule changes its projection and box shape; small molecules run on tiny lattices (~`14×16`) while large molecules run on huge lattices (~`48×32`), confounding every lattice metric with bounding-box size and arbitrary pose. |
| **P0-4** | `coherence_lattice/cgat/model_torch.py:28–42, 245, 291` | **Broken lattice PDE: linear Laplacian on wrapped `[-π, π)` phases.** Couples neighbors linearly (`θ_j - θ_i`, not `sin(θ_j - θ_i)`) while modulo-wrapping `θ` into `[-π, π)` every RK2 step (`:291`). | Every phase wrap across `±π` injects unphysical **`±2πK` (`≈ ±26.1`) shockwave kicks** into adjacent sites, breaking $U(1)$ phase-shift symmetry completely. |
| **P0-5** | `scripts/atlas_builder.py` vs. `scripts/retrieve_chem.py` / `coherence_lattice/decoder/chem_generator.py:81–83`, `scripts/atlas_embed.py:156` | **Cross-domain mismatch in `Q_transform_v2.npz`.** Linear alignment `Q` was fit on PySCF DFT cubes (`atlas_builder.py`), then applied at inference to scrambled promolecular cubes (`build_psychedelics_atlas.py`, `chem_generator.py`), with inconsistent near-zero-variance masking (`1e-9` floor at fit vs. `1e-6` mask at inference). | Train and inference physics vectors do not even come from the same distribution or feature scaling. |
| **P0-6** | `scripts/test_retrieval_v2.py:53` | **Retrieval evaluated exclusively on its own training anchors (`p > n`).** `Y_chem_in_text = fp_anchors @ Q + b` tests queries only against the exact anchors used to fit `Q` with zero held-out split. | Exact in-sample interpolation / memorization; zero out-of-sample generalization evidence. |

---

## 2. P1 — Major Design & Physics Flaws (14 Findings)

- **P1-1 (`cubes.py:112–120`, `scale_fpe_atlas.py:30`):** Non-`None` `spacing` silently overrides `nx=ny=nz=32`; fixed-`n` grids produce anisotropic voxels while the lattice Laplacian assumes isotropic unit spacing.
- **P1-2 (`field.py:107–113, 162–168`, `chem_api.py:23`):** Per-image 5–95% robust clipping wipes out the nuclear $\rho(0) \propto Z^3$ core peaks where element identity lives and couples normalization to molecule/vacuum area fraction.
- **P1-3 (`model_torch.py:245, 277–292, 455`, `chem_api.py:18`):** Noise `sigma` (`UNIVERSAL_THETA["sigma"] = 0.005`) is **100% dead code** — never enters the RHS or RK2 integrator.
- **P1-4 (`model_torch.py:277–292`, `chem_api.py:15–17` — analytical derivation, verify in L7):** `K = 4.158` at `dt = 0.08, beta = 0.13` sits `~0.5%` below the explicit RK2 checkerboard instability boundary (`K_crit ≈ 4.18`, `|R| = 0.99994` vs. physical `0.99481`), cancelling ~99% of grid-scale damping. Tuning a "universal" `K` right below the RK2 instability edge strongly suggests parameter search exploited numerical instability.
- **P1-5 (`model_torch.py:116–130` — CROSS-REPO WARNING):** `interband_coupling_torch` has a **flipped sign — it is REPULSIVE (`+κ Σ sin(θ_j - θ_i)`), NOT attractive**, in both 3D and 4D paths, contradicting its docstring. Any legacy experiment relying on `model_torch.py` for interband locking/"binding" claims must be re-checked.
- **P1-6 (`atlas_builder.py:148, 155–157, 175, 189–190`, `build_psychedelics_atlas.py:23–24`):** Single vacuum conformer; unchecked MMFF return codes; unseeded `ETKDGv3()`; zero pH-7.4 protonation, tautomer, or formal-charge handling (amines/tryptamines modeled as neutral free bases, charged SMILES silently dropped).
- **P1-7 (`chem_api.py:76`, `model_torch.py:135, 141, 146, 330–331`):** Fixed seed with variable tensor shape confounds initial RNG stream with grid size; hardware-dependent device selection & CUDA fp16 autocast.
- **P1-8 (`chem_api.py:284–289`, `model_torch.py:527`):** `get_holographic_lattice_vector` unpacks `final_state` from return slot 0 (`score`, a float!), so `"lattice_vector"` is silently never returned.
- **P1-9 (`chem_api.py:149–156`):** Builds a packet from dummy `np.zeros((1,1))` and calls `agg.update(packet["core"])` *after* writing real aggregated metrics, overwriting colliding keys.
- **P1-10 (`fingerprint_nextgen.py:90–100, 150, 160`, `fpe.py:86, 97, 101, 110–116`):** `8×8` spatial grid crops up to 13% of bottom/right rows/columns and reads a single arbitrary final frame; FPE angle histogram is unweighted and dominated by box vacuum halo.
- **P1-11 (`retrieve_chem.py:44–60`, `chem_generator.py:54, 78, 81–83, 129–141`, `atlas_embed.py:145, 156, 167`):** Positional alignment with silent drops, `pinv(Q)` underdetermined non-identifiable inverse, mismatched zero-variance thresholds.
- **P1-12 (`atlas_builder.py:65, 189`, `atlas_embed.py:20, 40–42, 116`, `test_retrieval_v2.py:36`):** Pentavalent nitro `N(=O)=O` rejected by RDKit (nitrobenzene & p-dinitrobenzene silently dropped despite query looking for nitrobenzene); `"alkane_c" in name` hijacks `cycloalkane_cN` so cyclobutane–cyclooctane receive straight-chain alkane text (`:40–42` unreachable).
- **P1-13 (`atlas_embed.py:20–51`):** 69 homologous-series descriptions differ only by carbon count `n` and 28 benzenes differ only by substituent word — leaking molecular size directly into text targets.
- **P1-14 (`cubes.py:235–315`, `field.py:161–174`):** Signed molecular orbitals normalized without squaring (arbitrary MO phase sign and basis-dependent degenerate HOMOs).

*(Plus P2 minor bugs and `[UNVERIFIED]` external-dependency tags documented in `OPUS_ADVERSARIAL_AUDIT_LEGACY_ELECTRON_DENSITY_2026-11-27.md`.)*

---

## 3. Quarantine & Salvage Policy

- **Quarantine (keep untouched for provenance per repo rules, NEVER use as inputs or baselines):** `out/atlas_v2.json`, `out/codebook_anchors_v2.npz`, `out/Q_transform_v2.npz`, `out/psychedelics_atlas.json`, `out/grand_atlas*.json`.
- **Do not reuse in new 3D chemistry work:** `cubes.py` promolecular writer/reader, `field.py` drive/normalization, `model_torch.py` for chemistry, `chem_api.py`, `fingerprint_v2.py`, `fingerprint_nextgen.py`, `fpe.py`, `atlas_embed.py`, `test_retrieval_v2.py`, `retrieve_chem.py`, `chem_generator.py`.
- **Reference patterns only (rewrite clean under tests):** RDKit embed/MMFF loop (with seeds, conformer ensembles, and return-code checks); PySCF density call pattern (with charge/spin from pH-7.4 protonation, implicit solvent, and `def2-SVP`+ basis); `atlas_builder.py` molecule list as a **size-null diagnostic panel only** (after fixing nitro SMILES & cycloalkane labels).

---

## 4. Clean-Room Zero-NN Blueprint: **`R3D v0`** (Analytically E(3)-Invariant)

Replace frame-aligned grids and wrapped 2D PDEs with exact, orientation-averaged 3D physical invariants (`~64D`, `p ≪ n`, 100% zero-NN):

1. **Standardization & pH 7.4 Chemistry:** RDKit `MolStandardize` + rule-based SMARTS pH 7.4 protonation (`Dimorphite-DL`, no ML pKa model); record $Q_{\text{tot}}$ and stereocenters.
2. **Conformer Ensemble:** Seeded `ETKDGv3` (64 conformers; 300 if >8 rotatable bonds) → `MMFF94s` (reject nonzero return codes) → heavy-atom `0.5 Å` RMSD pruning → semi-empirical tight-binding `GFN2-xTB` in `ALPB(water)` (zero-NN) → Boltzmann weights at `298.15 K` within `3 kcal/mol`. Validate Tier A (`GFN2-xTB`) against Tier B (`PySCF B3LYP-D3/def2-SVP ddCOSMO(water)` MBIS/RESP + $\rho=0.001\text{ au}$ ESP) on a subset.
3. **Analytic E(3)-Invariant Blocks (Boltzmann-averaged):**
   - **D1 — Electron-Density Form-Factor Spectrum (Debye / Independent-Atom Model):**
     $$P_\rho(k) = \frac{\sum_{i,j} f_i(k) f_j(k)\,\operatorname{sinc}(k r_{ij})}{\left(\sum_i Z_i\right)^2}, \qquad k \in [0.3, 6.0]\text{ \AA}^{-1}\text{ (24 bins)}$$
     using analytic Waasmaier–Kirfel X-ray form factors $f_i(k)$ — the exact orientation-averaged 3D density power spectrum, element-aware, zero grid!
   - **D2 — Electrostatic Charge Structure Factor:**
     $$S_q(k) = \frac{\sum_{i,j} q_i q_j\,\operatorname{sinc}(k r_{ij})}{\sum_i q_i^2}$$
     plus physiological Debye-screened potential spectrum ($\kappa^{-1} = 7.85\text{ \AA}$ at 150 mM) and scalars $Q_{\text{tot}}, q_{\text{rms}}$.
   - **D3 — Surface ESP (Murray–Politzer GIPF):** $V_{s,\max}, V_{s,\min}, \bar{V}_{s,\pm}, \sigma^2_\pm, \nu, \Pi, A_\pm/A$ on the solvent-accessible surface (Bondi + 1.4 Å probe, Lebedev-302).
   - **D4 — Multipole & Response:** $Q_{\text{tot}}$, $|\boldsymbol{\mu}|$ (center of mass), sorted traceless quadrupole eigenvalues, $\alpha_{\text{iso}}, \alpha_{\text{aniso}}$, HOMO–LUMO gap (+ optional **D5** SE(3) chirality pseudoscalar).
4. **Size Control & Ablations:** Train-fold-only residualization against nuisance vector $S = [\text{MW}, n_{\text{heavy}}, n_{\text{atoms}}, R_g, \text{SASA}, n_{\text{rot}}]$. Seven CI correctness gates (`T1–T7`: SO(3)/permutation invariance to `≤1e-10`, analytic Guinier/diatomic checks, `CH₃F/Cl/Br/I` monotonicity, amine protonation shift, conformer ICC `≥0.9`, size-null `R²(S) ≤ 0.05`, bitwise CPU determinism).
5. **Evaluation & Crucial Controls (Scaffold / Butina-0.4 Cluster Splits):** Compare matched-dimension arms including **`(e)` Geometry-Ablated Control** (identical formulas with 3D $r_{ij}$ replaced by topological graph distance $\times 1.45\text{ \AA}$), **`(f)` 2D baselines (`E7 v1.1.1` / ECFP4)**, **`(g)` Size-only null**, **`(h)` Random/permuted nulls**, and **`(i)` 2D+3D combined**, with Holm-corrected primary contrasts `(i) > (f)`, `(a) > (e)`, `(a) > (g)`.

---

## 5. Proposed 11-Test CPU Falsification Battery (`L1–L11`, Read-Only)

Ready to run on CPU in ~1 minute against legacy modules (read-only, no legacy edits) if empirical confirmation is desired:
- `L1` (P0-1): Hexane `write_cube` → `load_density` correlation & ASE comparison (`nx ≠ ny` scramble).
- `L2` (P0-2): Robust-normalized drive maps for `CH₃F/Cl/Br/I` and `CH₃OH` vs. `C₂H₆` (element blindness).
- `L3` (P0-3): 20 random SO(3) rotations of 1 conformer vs. 20 distinct molecules (within- vs. between-molecule variance).
- `L4` (P0-3): Regress legacy fingerprints on `(H, W, H·W)` across psychedelics + size panel.
- `L5` (P1-3): Run `σ ∈ {0, 0.005, 1.0}` → bitwise-identical `theta_hist`.
- `L6` (P0-4): Uniform phase shift `θ₀ + 1.0` → fingerprint changes ($U(1)$ broken).
- `L7` (P1-4): Checkerboard perturbation sweep `K ∈ {4.10, 4.158, 4.18, 4.22}` → verify `K_crit ≈ 4.18`.
- `L8` (P1-5): 2-band `Δθ = 0.1, κ = 0.5, K = 0` → `Δθ` grows (repulsive coupling).
- `L9` (P1-8): Call `get_holographic_lattice_vector` → missing `"lattice_vector"` key.
- `L10` (P1-12): Parse `atlas_builder` SMILES + `generate_description` → 2 nitro failures & 5 cycloalkane collisions.
- `L11` (P0-6): Check `out/codebook_anchors_v2.npz` & `out/Q_transform_v2.npz` query rankings vs. `Y_desc` (in-sample interpolation check).
