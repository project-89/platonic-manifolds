
<invoke name="Edit">
<parameter name="file_path">~/.claude/plans/you-are-an-adversarial-rustling-sun-of-5247f9b1-cf73-4818-a3d4-8f23283cf305.md</parameter>
<parameter name="old_string">- Label corruption and missing nitro compounds compound this (P1-12). The query at `:36` targets nitrobenzene, which is absent.
</parameter>
<parameter name="new_string">- Label corruption and missing nitro compounds compound this (P1-12). The query at `:36` targets nitrobenzene, which is absent.

## P1 — Major design/physics flaws

**P1-1 · Spacing silently overrides nx/ny/nz; fixed-n grids are anisotropic**
- `cubes.py:112–120`: a non-None `spacing` wins, and the default is 0.3 (`:127`).
- `scale_fpe_atlas.py:30` passes `spacing=0.5, nx=ny=nz=32`. The 32s are ignored, so grid size varies by molecule.
- `batch_cubes_from_xyz` has the same bug (`cubes.py:327,:362–365`).
- The fixed-n path (`:117–120`) and PySCF `nx=64` (`atlas_builder.py:185`) both linspace over unequal per-axis extents. Voxels are therefore anisotropic.
  - Estimated spacing, assuming PySCF's default 3-bohr margin: ≈0.15 bohr/voxel for methane, ≈0.8 bohr along an extended C20.
  - Cusp sampling resolution therefore correlates with molecule size.
- The lattice Laplacian assumes unit isotropic spacing throughout.

**P1-2 · Per-image robust 5–95% normalization destroys identity and couples to size**
- `field.py:107–113` and `:162–168`.
- Absolute density is discarded.
- The top 5% is clipped, which saturates nuclei and cores. For DFT, the ρ(0)∝Z³ cusp *is* the element signal.
- Where the clip lands depends on the molecule/vacuum area fraction, so it couples to size.
- γ=0.45 (`chem_api.py:23`) compresses whatever contrast remains.

**P1-3 · The noise σ is dead code**
- σ never appears in the RHS (`model_torch.py:245`) or in the integrator (`:277–292`).
- The generator returned at `:455` is never used.
- `UNIVERSAL_THETA["sigma"]` (`chem_api.py:18`) is therefore a no-op.
- Each molecule gets one deterministic trajectory, so no thermal or stat-mech reading is possible.

**P1-4 · K=4.158 sits ~0.5% below the RK2 stability edge** *(derivation)*
- Setup:
  - The integrator is explicit midpoint, R(z)=1+z+z²/2.
  - The checkerboard mode (eigenvalue 8 of −∇² for even dims) has λ = −β/2 ± i√(8K−β²/4).
- At K=4.158, dt=0.08, β=0.13:
  - Per step, |R| = 0.99994, versus the exact e^{−βdt/2} = 0.99481. The integrator cancels ≈99% of the physical grid-scale damping.
  - Over 1500 steps, the numerical factor is 0.91×, versus 4×10⁻⁴ physically.
- |R|=1 at K≈4.18.
- Configurations that go unstable:
  - `gain` above 1.006 (`:238–243`)
  - a `K_intra` schedule ending above 4.18 (`:348–352`)
  - Stability also depends on lattice parity, which is size-coupled.
- Hypothesis: a "universal" K tuned to sit just below this edge suggests the optimizer was exploiting the integrator.

**P1-5 · Interband coupling sign is flipped (repulsive)**
- `model_torch.py:123–124`: `diff[i,j]=θ_j−θ_i` summed over i gives the force on band j as κΣsin(θ_j−θ_i).
- `:127–128` gives κΣsin(θ_i−θ_j) on band i.
- Both are repulsive. The docstring (`:117`) specifies the attractive sin(θ_b′−θ_b).
- The impact here is small because κ=0.109 is far below the band-frequency mismatch.
- **However, any other experiment that imports `interband_coupling_torch` for locking or "binding" claims must be re-checked.**

**P1-6 · Single conformer; no pH-7.4 chemistry**
- Conformers:
  - A single ETKDG conformer (seed 42) is MMFF-optimized in vacuum.
  - Return codes are unchecked (`build_psychedelics_atlas.py:23–24`, `scale_fpe_atlas.py:20–21`, `chem_generator.py:98–99`). If MMFF parameters are missing, the unoptimized geometry is used silently.
  - `atlas_builder.py:155–157` calls `ETKDGv3()` unseeded, so the atlas is irreproducible.
  - The stale-cube skip (`:148`) hides geometry changes.
- Protonation, tautomers and charge:
  - None of these are handled anywhere. PySCF defaults to charge 0 (`atlas_builder.py:175`).
  - Tryptamines and phenethylamines (pKa ~9–10) are therefore modelled as free bases, and amino acids are not zwitterions.
  - Charged SMILES fail the electron/spin check and are dropped silently (`:189–190`).
- For flexible molecules, conformer choice moves the box and therefore everything else (P0-3).

**P1-7 · Fixed seed, variable shape, device-dependent RNG**
- The seed is fixed at 42 (`chem_api.py:76`). `torch.rand(shape)` (`model_torch.py:141,:146`) lays the stream out by shape, so the initial condition is confounded with size.
- Only one run is made per molecule, so within-molecule variance is never measured.
- The CUDA/MPS/CPU auto-select (`:135`) and fp16 autocast on CUDA (`:330–331`, capture path) make results hardware-dependent.

**P1-8 · `get_holographic_lattice_vector` never returns `lattice_vector`**
- `chem_api.py:284` unpacks `final_state, metrics, _, _`.
- `run_chunk_stateful_torch` actually returns `(score, metrics, state, theta_hist)` (`model_torch.py:527`). So `final_state` is a float.
- The guard at `:289` then disables the feature silently. The comment at `:288` shows this was papered over.
- The "128D" claim holds only when H+W=128.

**P1-9 · A dummy-X packet can overwrite real metrics**
- `chem_api.py:153` builds a packet from `np.zeros((1,1))`.
- `:156` then calls `agg.update(packet["core"])` *after* the real means are written (`:149`). Any colliding key is replaced by a dummy-derived value.
- The V1 trajectory X (`:96`) has a dimension that scales with B·H·W: another size path [V1 internals UNVERIFIED].

**P1-10 · NextGen and FPE features are size- and frame-coupled**
- `fingerprint_nextgen.py:150` uses `energy_total_obj`. "Total" alongside a separate "energy_density" suggests an extensive quantity [UNVERIFIED].
- `:90–100` stretches the 8×8 map to fit, so a cell covers 2–4 voxels depending on dims.
- The crop at `:98` always drops the bottom/right rows and columns, up to about 13%.
- `:160` builds the spatial block from a single last frame, taken at an arbitrary branch-cut phase.
- `fpe.py:97` sets the magnitude-histogram range ∝ mean|∇|, which depends on vacuum fraction.
- `fpe.py:86,:101` builds an unweighted, unmasked angle histogram. It is dominated by the vacuum halo, whose directions are set by the box.
- `fpe.py:110–116`: log-power carries a ~log N offset and is anisotropic when H≠W.

**P1-11 · Silent train/inference feature misalignment**
- `retrieve_chem.py:44–60` aligns features by position and silently drops entries whose length differs.
- `chem_generator.py:129–134` sets missing or non-scalar keys to 0.0, then z-scores them.
- `atlas_embed.py:145,:167` saves `fp_keys` from the last entry only.
- Near-constant columns are treated inconsistently:
  - Training: `atlas_embed.py:156` floors std at 1e-9, so these columns are blown up to unit variance.
  - Inference: `chem_generator.py:81–83,:137–141` masks the same columns at std>1e-6.
- The pinv(Q) inverse (`chem_generator.py:54,:78`) is a min-norm preimage of an underdetermined fit. The resulting "target physics vector" is not identifiable.

**P1-12 · Dataset and label corruption**
- `atlas_builder.py:65` writes nitro as `N(=O)=O`, i.e. pentavalent N.
  - RDKit rejects it, `MolFromSmiles` returns None, and the error is swallowed at `:189`.
  - Nitrobenzene and p-dinitrobenzene are therefore absent.
- `atlas_embed.py:20` tests `"alkane_c" in name`, which also matches `cycloalkane_cN`.
  - Cyclobutane–cyclooctane get text **identical** to butane–octane ("…in a straight chain").
  - `:40–42` is unreachable.
- `methylamine` falls through to `:116`, which puts its SMILES into the "semantic" target.

**P1-13 · Template and size leakage into the text targets**
- 69 homologous-series targets differ only by the integer n (`atlas_embed.py:20–42`).
- 28 benzene targets differ only by the substituent word (`:45–51`).
- Any fingerprint that tracks size or family will therefore show high "alignment" with no physics involved.

**P1-14 · Orbital cubes are ill-defined inputs**
- In `cubes.py:235–315`, MO phase is arbitrary.
- Degenerate HOMOs (e.g. benzene e1g) are basis-dependent.
- `field.py:161–174` normalizes these signed fields without squaring them.
</parameter>
</invoke>
Now the P2 section and the question map.


<invoke name="Edit">
<parameter name="file_path">~/.claude/plans/you-are-an-adversarial-rustling-sun-of-5247f9b1-cf73-4818-a3d4-8f23283cf305.md</parameter>
<parameter name="old_string">- `field.py:161–174` normalizes these signed fields without squaring them.
</parameter>
<parameter name="new_string">- `field.py:161–174` normalizes these signed fields without squaring them.

## P2 — Minor
- **`cubes.py`**
  - The element table ends at Ca (`:19–23`), so the XYZ/MOL readers reject Br and I (`:41–47`, `:86–91`).
  - `_Z2SYM` passes "35" to PySCF (`:210,:230`); check that PySCF accepts this.
  - `:138` is a dead allocation with mislabelled dims.
  - Coordinates in Å are written with a positive voxel count, which the spec reads as Bohr (`:169–175`).
  - The writer emits no line break per z-row (`:185–188`).
  - The MOL parser prefers whitespace splitting over fixed-width fields (`:77–85`), and the counts line can fuse (`:63–73`).
- **`field.py`**
  - MO cubes with negative natoms carry an extra line, which shifts all data (`:52`).
  - Bad tokens are skipped silently (`:56–60`).
  - Voxel vectors and units are discarded (`:45–50`).
  - The nearest-neighbour resize floors indices and aliases (`:70–74`).
- **`chem_api.py`**
  - `get_multiband_fingerprint` forces a 64×64 lattice (`:197`), which is incompatible with the universal path.
  - The view-axis comment is wrong (`:117`).
  - `projection="none"` is a no-op (`:26`).
  - With `holographic=False`, every `_std` feature is ≡0 (`:146`).
  - The name "beta" is used for both damping and drive gains (`:17` vs `:22`).
  - The legality gates are inconsistent: `:161–170` uses ε=0.12 plus an energy test, while `:235` uses ε=0.05 with no energy test.
- **`model_torch.py`**
  - The `accel` check tests MPS availability rather than the tensor's device (`:230`).
  - The schedule mutates the shared cfg in place (`:363–367,:510–514`).
  - Edge weights are non-reciprocal (`:99–112`).
  - The ω fallback ratio is hard-coded to 1/3 (`:183`); the configured ω values are [UNVERIFIED].
- **`fingerprint_nextgen.py`**
  - The docstring says 226D, but the vector is 216 (8+192+16).
  - The constant-tile fallback (`:94–96`) becomes all zeros after centering (`:165`).
    - It is not hit in the shipped paths, where the minimum dim is ≈13 (promolecular) or 64 (DFT).
    - It fires when H<8 or W<8, e.g. for 2D `.npy` inputs (`field.py:18–19`).
  - λ_max falls back silently to 1.0 (`:60–64`), after a redundant standardization (`:56–58`).
  - The `energy_series` stride differs from the frame stride (`:172–174`).
- **`fpe.py`**: `zoom` is applied without an anti-aliasing filter (`:107`).
- **`chem_generator.py`**
  - `hash()` is salted per process, so cache names are not reproducible (`:113`).
  - The MAX_ATOMS check is a no-op (`:93–96`).
  - `Any` is not imported (`:5,:32`); harmless under `from __future__ import annotations`.
- **Scripts**
  - Swallowed exceptions cause survivorship bias (`scale_fpe_atlas.py:35–36`, `build_psychedelics_atlas.py:75–76`).
  - Output order is nondeterministic (`scale_fpe_atlas.py:62`, `atlas_builder.py:245–249`).
  - Cubes are deleted after use, so provenance is lost (`build_psychedelics_atlas.py:86`).
  - STO-3G is a minimal basis (`atlas_builder.py:173`).
- **Normalization "leakage"**
  - `atlas_embed.py:155–157` fits fp_mean/fp_std on all anchors.
  - There is no split, so this is not itself a train→test leak. It would become one only if a split were later cut from the saved, already-standardized `fp`.
  - The real problems are P0-5 (wrong-domain stats) and P0-6 (no test set).

## Question → finding map

| Topic | Findings |
|---|---|
| Axis ordering / cube I/O | P0-1 |
| Z weighting | P0-2 |
| Spacing vs nx/ny/nz precedence | P1-1 |
| Robust normalization | P1-2 |
| Invariance | P0-3 |
| Variable `dims` confound | P0-3, P1-7, P1-10 |
| `grid_size=8` truncation and fallback | P1-10, P2 |
| Conformers / protonation | P1-6 |
| Linear vs sin coupling, wrap, periodic boundaries, energy | P0-4 |
| σ | P1-3 |
| dt/K stability | P1-4 |
| Interband sign | P1-5 |
| Split, p>n, templates | P0-6, P1-12, P1-13 |
| fp_mean/fp_std | P2, P0-5 |

## Salvage list
- **Reference only — rewrite under tests**
  - RDKit embed/optimize scaffolding: add seeds, ensembles and return-code checks.
  - The `pyscf_density_cube` call pattern: charge/spin from protonation, implicit solvent, a basis of at least def2-SVP, and correct units.
  - The `atlas_builder.py` molecule list, as a **size-diagnostic panel only**:
    - fix the nitro SMILES to `[N+](=O)[O-]`;
    - fix the cycloalkane labels;
    - never use it as an evaluation set.
- **Discard**
  - The promolecular density and cube I/O. Use ASE or PySCF cube readers instead.
  - `field.py` drive/normalization, and `model_torch.py` for chemistry.
  - `chem_api.py`, `fingerprint_v2.py`, `fingerprint_nextgen.py` and `fpe.py`.
  - `atlas_embed`, `train_Q*`, `test_retrieval_v2`, `retrieve_chem` and `chem_generator`.
- **Quarantine (never use as inputs or baselines)**
  - The `out/` artifacts: `atlas_v2.json`, `codebook_anchors_v2.npz`, `Q_transform_v2.npz`, `psychedelics_atlas.json`, `grand_atlas*.json`.
</parameter>
</invoke>
Now the clean-room blueprint.


<invoke name="Edit">
<parameter name="file_path">~/.claude/plans/you-are-an-adversarial-rustling-sun-of-5247f9b1-cf73-4818-a3d4-8f23283cf305.md</parameter>
<parameter name="old_string">  - The `out/` artifacts: `atlas_v2.json`, `codebook_anchors_v2.npz`, `Q_transform_v2.npz`, `psychedelics_atlas.json`, `grand_atlas*.json`.
</parameter>
<parameter name="new_string">  - The `out/` artifacts: `atlas_v2.json`, `codebook_anchors_v2.npz`, `Q_transform_v2.npz`, `psychedelics_atlas.json`, `grand_atlas*.json`.

## Clean-room blueprint — E7c-3D representation "R3D v0" (zero-NN, E(3)-invariant)

**Principle.** Compute physically defined, analytically invariant quantities. Use no frame-aligned grids and no simulated dynamics. Here, "resonance" means the k-space structure of the rotation-averaged density and potential, which is a well-defined physical object.

### Pipeline (all rule- or physics-based; no learned models)

1. **Standardize the molecule**
   - Use RDKit MolStandardize: cleanup, keep the largest fragment, canonicalize the tautomer.
   - Protonate at pH 7.4 with **Dimorphite-DL**. It uses rule-based SMARTS pKa rules, so it is not an ML pKa model.
   - Keep the dominant microstate as primary, and run a sensitivity analysis with the top-2 microstates.
   - Record the total charge Q_tot.
   - For unspecified stereocentres, either enumerate or exclude, and log which.

2. **Build the conformer ensemble**
   - Generate with ETKDGv3 using a fixed seed: 64 conformers, or 300 when there are more than 8 rotatable bonds.
   - Optimize with MMFF94s, and reject any conformer whose optimizer return code is non-zero.
   - Prune at heavy-atom RMSD 0.5 Å.
   - Re-rank with **GFN2-xTB** in ALPB(water). This is semi-empirical tight-binding, so it stays zero-NN.
   - Keep conformers within a 3 kcal/mol window and apply Boltzmann weights at 298.15 K.
   - Run on CPU with pinned threads, and log all software versions and seeds.

3. **Compute charges and fields**
   - **Tier A (all molecules):** GFN2-xTB charges per conformer.
   - **Tier B (validation subset):** PySCF B3LYP-D3/def2-SVP with ddCOSMO(water), at the correct charge and spin.
     - Derive MBIS/RESP charges.
     - Compute the ESP on the ρ=0.001 au isosurface.
     - Use Tier B to validate Tier A.

4. **Compute the invariant blocks** (Boltzmann-averaged; per-conformer spread is also kept)
   - **D1 — Density form-factor spectrum (Debye / independent-atom model):**
     - P_ρ(k) = Σ_ij f_i(k) f_j(k) sinc(k r_ij) / (Σ_i Z_i)²
     - f_i(k) are the Waasmaier–Kirfel analytic X-ray form factors, with k = 4π sinθ/λ.
     - Evaluate on 24 values of k from 0.3 to 6 Å⁻¹.
     - This is exactly the orientation-averaged power spectrum of the IAM density. It is element-aware and needs no grid.
   - **D2 — Charge structure factor (electrostatics):**
     - S_q(k) = Σ_ij q_i q_j sinc(k r_ij) / Σ_i q_i², on the same k grid.
     - Add the scalars Q_tot and q_rms.
     - The physiological screened-potential spectrum is S_q·Σq²/(k²+κ²)², with κ⁻¹ = 7.85 Å at 150 mM.
   - **D3 — Surface ESP (Murray–Politzer GIPF):**
     - Features: V_s,max, V_s,min, V̄_s±, σ²_±, ν, Π, A_±/A.
     - Tier A computes them from point charges on the solvent-accessible surface (Bondi radii + 1.4 Å probe, Lebedev-302 points).
     - Tier B computes them from the DFT ESP on the isodensity surface.
     - Total area A is a nuisance covariate, not a feature.
   - **D4 — Multipole and response:**
     - Q_tot and |μ| about the centre of mass (state the origin explicitly).
     - Sorted traceless quadrupole eigenvalues.
     - α_iso and α_aniso from xTB.
     - The HOMO–LUMO gap.
   - **D5 (optional) — SE(3) chirality pseudoscalar:**
     - A signed triple product over CIP-ordered neighbours, per stereocentre.
     - D1–D4 are reflection-invariant by design, so D5 is the only chirality-sensitive block.
   - Total dimension is about 64, keeping p≪n.

5. **Control for size** — size is real chemistry, so control it rather than erase it.
   - Use intensive normalizations: P_ρ(0)=1, divide charge terms by Σq², and use area fractions.
   - Define the nuisance vector S = [MW, n_heavy, n_atoms, R_g, SASA, n_rot].
   - Residualize each feature on S, fitting **on the training fold only**.
   - As a sensitivity check, restrict D1 to k > 2/R_g, which is beyond the Guinier size regime.

### Correctness gates (must pass in CI before any LLM run)

| Gate | Test | Pass criterion |
|---|---|---|
| T1 | Random SO(3) rotations, translations, reflections and atom permutations | D1/D2/D4 agree to ≤1e-10 relative; D3 to ≤1e-3 |
| T2 | Analytic checks | Single atom gives f²/Z²; diatomic oscillates with period 2π/r; Guinier slope equals R_g²/3 |
| T3 | Element sensitivity on CH₃X, X = F/Cl/Br/I | Monotone ordering at high k (regression test for P0-2) |
| T4 | Charge sensitivity on a protonated vs neutral amine | Large ΔD2/ΔD3, small ΔD1 |
| T5 | Conformer robustness on a flexible panel | ICC ≥ 0.9 |
| T6 | Size-null panel (corrected homologous series) | Residualized features have R²(S) ≤ 0.05 on held-out data |
| T7 | Determinism | Two CPU runs are bitwise identical; cross-machine tolerance is documented |

### Evaluation design for novel-scaffold transfer

**Splits**
- Group molecules by Bemis–Murcko generic scaffold, then Butina-cluster on ECFP4 at Tanimoto 0.4.
- Split at the cluster level, and report the distribution of max test→train Tanimoto similarity.
- Tune every hyperparameter with nested CV over clusters.
- Fit every scaler, PCA and residualizer inside each fold.

**Arms** (matched dimension; identical mapping and hyperparameter search for every arm)

| Arm | Representation |
|---|---|
| (a) | R3D full |
| (b) | D1 only (density) |
| (c) | D2 + D3 (electrostatics) |
| (d) | Charge-ablated: q = 0, element information only |
| (e) | **Geometry-ablated:** same equations, with r_ij replaced by topological distance × 1.45 Å. This isolates what 3D geometry adds. |
| (f) | 2D baselines: ECFP4 counts reduced by train-fit SVD to matched dimension; RDKit 2D descriptors; plus the 2D representation used in the E7 v1.1.1 harness |
| (g) | Size/MW null: S only |
| (h) | Random-vector and permuted-mapping nulls |
| (i) | 2D + 3D combined, compared against 2D alone |

**Targets**
- Never template targets from molecule names or size.
- For the LLM side, reuse the locked **E7 v1.1.1 harness** (commit `41a6b6f57`), with blinded scoring.

**Primary contrasts** (preregistered; Holm-corrected)
- (i) > (f): 3D adds value beyond 2D.
- (a) > (e): 3D geometry itself matters.
- (a) > (g): the signal goes beyond size.

**Statistics**
- Pair results by molecule.
- Test with a cluster-level permutation test, and report 10k-resample cluster-bootstrap CIs.
- Preregister α, the minimum effect size of interest, and a power check from a pilot.
- Report the ridge effective degrees of freedom, and keep n_train ≥ 10× the number of fitted parameters.

**Freeze**
- Lock the code hash and the parameter file (k-grid, κ, surface settings, conformer settings) before the first LLM run.
</parameter>
</invoke>
Finally, the execution and verification sections.


<invoke name="Edit">
<parameter name="file_path">~/.claude/plans/you-are-an-adversarial-rustling-sun-of-5247f9b1-cf73-4818-a3d4-8f23283cf305.md</parameter>
<parameter name="old_string">- Lock the code hash and the parameter file (k-grid, κ, surface settings, conformer settings) before the first LLM run.
</parameter>
<parameter name="new_string">- Lock the code hash and the parameter file (k-grid, κ, surface settings, conformer settings) before the first LLM run.

## Execution on approval
1. **Register the work.** Follow `coherence_lattice/CLAUDE.md`:
   - read `AGENT.md`;
   - run `scripts/agent_context_sync.sh --agent claude --scope "e7c-3d legacy atlas audit"`;
   - run `scripts/agent_registry_check.sh --agent claude --note "legacy 3D atlas audit"`.
2. **Save the audit.** Write everything above this section to `audits/2026-11-27-e7c3d-legacy-3d-atlas-audit.md`.
3. **Resolve the [UNVERIFIED] items.**
   - Read these files with `git show HEAD:<path>`:
     - `coherence_lattice/cgat/objective.py`
     - `cgat/config.py`
     - `fingerprint.py`
     - `scripts/train_Q_v2.py`
     - `scripts/train_Q_v3_explicit.py`
     - `providers/embeddings.py`
     - `scripts/build_grand_atlas.py`
   - Mark each [UNVERIFIED] tag in the audit as confirmed or refuted.
   - If the reads are still inconsistent, ask you to paste those files.
4. **Run the falsification battery** (below).
   - Put it in a new directory, `experiments/e7c_3d_legacy_audit/`.
   - Import legacy modules read-only. **No legacy file is edited.**
   - Write the outputs to JSON, and append a pass/fail table to the audit.
5. **Do not implement R3D yet.** Building it is a separate step that needs your approval.

## Verification — falsification battery
Each test states the outcome expected if the audit is correct. All tests run on CPU in minutes.

| Test | Finding | What it does | Expected if the audit is right |
|---|---|---|---|
| L1 | P0-1 | Writes a hexane cube with `write_cube`, reads it back with `load_density`, and compares against the in-memory rho and ASE's `read_cube_data` | nx≠ny, correlation ≪ 1, and ASE disagrees |
| L2 | P0-2 | Builds robust-normalized drive maps for CH₃F/Cl/Br/I, and for CH₃OH vs C₂H₆ | Pixel correlation ≈ 1 |
| L3 | P0-3 | Applies 20 random SO(3) rotations to one conformer and compares against a 20-molecule panel | Within-molecule variance ≳ between-molecule variance |
| L4 | P0-3 | Regresses fingerprint features on (H, W, H·W) across the psychedelics set plus the size panel | Large R² |
| L5 | P1-3 | Runs with σ ∈ {0, 0.005, 1.0} | `theta_hist` is bitwise identical |
| L6 | P0-4 | Injects θ₀+1.0 via `run_chunk_stateful_torch(state=…)` | The fingerprint changes (U(1) is broken) |
| L7 | P1-4 | Monkeypatches ω=0, zero drive, adds a 1e-3 checkerboard on 64×64, sweeps K ∈ {4.10, 4.158, 4.18, 4.22} | Per-step growth matches the predicted \|R\|, with K_crit ≈ 4.18 |
| L8 | P1-5 | Two bands, Δθ=0.1, κ=0.5, K=0 | Δθ grows (repulsive coupling) |
| L9 | P1-8 | Calls `get_holographic_lattice_vector` | The output has no `"lattice_vector"` key |
| L10 | P1-12 | RDKit-parses the `atlas_builder` SMILES and runs `generate_description` | 2 nitro parse failures and 5 description collisions |
| L11 | P0-6 | Only if `out/codebook_anchors_v2.npz` and `out/Q_transform_v2.npz` exist, read-only: ranks the 10 queries against Y_chem_in_text and against Y_desc | Spearman ≈ 1 if Q interpolates |

If any test fails to reproduce its prediction, the corresponding finding is downgraded in the audit, and the audit says so explicitly.
</parameter>
</invoke>
The audit is written in the plan file. Two things to know before you review it:

- **Evidence basis.** I worked only from the code you pasted. When I tried to read the dependencies outside the paste, the results contradicted each other and the `wc -l` line counts. Those files are `cgat/objective.py`, `cgat/config.py`, `fingerprint.py` and `scripts/train_Q_v2.py`. For example, `train_Q_v2.py` came back once as 2002 lines and once as 24 lines, against 78 lines on disk. I used none of that output as evidence. Any claim that depends on those files is tagged [UNVERIFIED], and step 3 of the plan resolves those tags from git.
- **Derived numbers.** The RK2 stability edge (K≈4.18) and the "clean-limit Poisson" reduction are my own calculations, not things I measured. They are labelled that way in the audit, and test L7 checks them.

Verdict: **DO NOT REUSE AS-IS — REBUILD CLEANLY.** The findings that surprised me most, all checked directly against the pasted lines:

- **Cube round-trip garbles the density.** The writer in `cubes.py` and the reader in `field.py` use inconsistent array layouts. Whenever the grid is not square in x and y (almost every molecule), each z-slice is scrambled rather than just transposed. This hits every psychedelics-atlas entry and every evaluation in `chem_generator`. The garbling is deterministic, so repeat runs look consistent, which hides the bug.
- **The "density" is element-blind.** Every atom gets the same unit-amplitude Gaussian. That gives hydrogen 0.62× the weight of carbon and oxygen 0.85×, so the C versus N/O/F ordering is inverted.
- **The lattice is not an XY/Kuramoto model.** It couples phases with a linear Laplacian and then wraps them every step, so every branch-cut crossing produces ±2πK impulses on neighbouring sites.
- **Smaller dead or broken pieces:**
  - The noise parameter σ is never used.
  - The interband coupling has the wrong sign (repulsive, not attractive).
  - `get_holographic_lattice_vector` can never return its vector.
- **Dataset and label errors:**
  - Cyclobutane through cyclooctane get text identical to butane through octane.
  - The nitro SMILES is invalid, so nitrobenzene is missing from the atlas, even though one retrieval query expects it.
- **Retrieval design:** the mapping was fit on DFT cubes but applied to promolecular cubes, and it was tested only on its own training anchors.

The blueprint replaces all of this with analytic, E(3)-invariant spectra computed by zero-NN tools. For electron density it uses the orientation-averaged form-factor spectrum. For electrostatics it uses a charge structure factor plus surface-ESP statistics, with conformer ensembles and pH 7.4 protonation. The key control is a geometry-ablated arm, alongside 2D, size/MW and random nulls on scaffold-cluster splits.

The interband-coupling sign bug may matter beyond this pipeline. If any other experiment imports `interband_coupling_torch` to support locking or "binding" claims, it should be re-checked.


<invoke name="ExitPlanMode">
</invoke>
