# Experiment R-J1 Panel 1 Independent Cold Post-Run Audit (`AUDIT PASSED WITH GUARDRAILS`)

Independent, read-only, cold-start cross-model post-run audit performed by **Claude Opus 5.5 (`claudeAgent / claude-opus-5-5`, `effort: high`)** against immutable `ARCHIVE = d15985ce0c2852d9ee364e5ba52ab60e957aa8c2` (`ARCHIVE^ == PIN = d3802e1c1134981401c5aa9cbaa9297f02348667`), strictly independent from the pre-run Codex (`gpt-6.3-astra`) referee.

---

## Disposition & Severity Tally

- **Disposition:** **`AUDIT PASSED WITH GUARDRAILS`**
- **Severity tally:** **`0 P0` | `0 P1` | `5 P2` (all non-blocking)**
- **Honest Scientific Verdict:** **`overall_pass = False`** (`2/4` pre-registered gates `PASS`, `57/61` literal checks `PASS`; Gate 1 `31/31` PASS, Gate 2 `10/10` PASS, Gate 3 `8/10` FAIL, Gate 4 `8/10` FAIL).
- **Filesystem cleanliness:** `0` modifications to the worktree; `git status --porcelain` empty before and after audit.

---

## Independent Verification Receipts

### 1. Git Provenance, Immutability & Receipts (`PASS`)
| Item | Independently Verified | Result |
|---|---|---|
| `ARCHIVE` (`HEAD`) | `d15985ce0c2852d9ee364e5ba52ab60e957aa8c2` | **PASS** |
| `PIN` (`HEAD^`) | `d3802e1c1134981401c5aa9cbaa9297f02348667` (`ARCHIVE^ == PIN`) | **PASS** |
| Archive delta | `git diff --name-only PIN ARCHIVE` contains strictly the `7` files in `results/geometry_of_number/blind_wave_demix/` | **PASS** |
| Locked bundle immutability | `0` lines diff across all `14` `BUNDLE_FILES` between `PIN` and `ARCHIVE` | **PASS** |
| Recomputed `pre_run_bundle_sha256` (`14` files, parsed via `ast` from `run.py`) | `f021663475dd322f08aeb38aef4af463b3ac52c3b8eec6b132a83a32bedaff4b` (exact match to `manifest.json` and every per-file digest) | **PASS** |
| `manifest.json` `deterministic_artifacts_sha256` | All `4/4` recomputed identically | **PASS** |
| SHA-256 sidecar | `(cd results/geometry_of_number/blind_wave_demix && shasum -a 256 -c receipts.sha256)`: `5/5 OK` | **PASS** |
| Workstation path hygiene | `0` `/Users/`, `/home/`, or `/private/tmp/` hits across `blind_wave_demix*` and `results/geometry_of_number/blind_wave_demix/` | **PASS** |
| Production telemetry | Python `3.11.2`, darwin, `1853.022s` wall time, `ru_maxrss_native = 106,659,840` | **RECORDED** |
| Full `78`-world `-B -O` bit-exact replay (author-executed) | `REPLAY 100% BIT-EXACT in 1837.8s | pin=d3802e1c1134 | bundle=f021663475dd | 6/6 artifacts verified` | **RECORDED** |

#### Verified SHA-256 Receipts (`results/geometry_of_number/blind_wave_demix/receipts.sha256`)
| Artifact | Verified SHA-256 |
|---|---|
| `pre_run_bundle_sha256` (`14` files) | `f021663475dd322f08aeb38aef4af463b3ac52c3b8eec6b132a83a32bedaff4b` |
| `BlindWaveDemix.lean` | `6468b51bf5290bd2dafecd6f032e5f5cb932ab55403184a43026290450cd3872` |
| `raw_results.json` | `baf96d89ba76359546ebd29a86d111894ce46a06e7f832e2cf5a9950d1ce39cf` |
| `verdict.json` | `75954515b4538a67f307e2767bcf4452ac55ca9679b365b6441405ffb6d84c56` |
| `summary.json` | `d041d0b663edbdb01fa4b25d2a10ce6bb462fe4299600707cd6196b35749e6df` |
| `raw_arrays.npz` (`165,840` bytes, `50` arrays, `0` non-finite) | `0acbfb4056b36ff6003c1ed4b8487c71e7b8db6410a5f23c20a1a6f41ce1c2da` |
| `manifest.json` | `a52067767a1a6b49d9ba75e7e1258ef99250dcc458026362bfb1c89cc866ecbb` |

### 2. Lean 4 Formal Spine (`PASS`, `-B` and `-B -O`)
- `python3 -B experiments/geometry_of_number/blind_wave_demix_proof/check.py --foundation ../wt-foundation-faithful-capital` and `python3 -B -O ...`: **`VERIFIED 13 declarations, 0 sorry, standard axioms only`** against clean Foundation `HEAD = 18f6765b378fb3f6eda61cf53f9e10a4984bac7b`, exact `receipt.json` drift match.
- `0` occurrences of `sorry`, `admit`, `axiom`, `native_decide`, or `unsafe`; axioms strictly $\subseteq$ `[propext, Classical.choice, Quot.sound]` (`[propext, Quot.sound]` on decidable lemmas).
- Scope wording notes (`P2-A` and `P2-B`, non-blocking): see §5 below.

### 3. Clean-Room Statistical Recomputation & Split Isolation (`PASS`, `0.0` Max Deviation)
- Independent clean-room implementation (zero import of `score.py`: `scipy.stats.binomtest`, manual step-down Holm-Bonferroni, Wilcoxon, bootstrap) matched all **`61/61`** checks, W/L/T counts, mean/median diffs, CI bounds, raw/Holm/Wilcoxon p-values, and `summary.json` arm means with **`0.0` maximum deviation**. Alternative bootstrap seed shifted CI lower bounds by `<= 0.005` with zero verdict changes.
- **Seed custody & split isolation:** All `78` production seeds are strictly unique (`1100001..1100078`) and disjoint from DEV seeds (`Gate 1 demix_z30` reuses `1100001..1100003` with pre-registered distinct lie rate and sub-seed tags per `PROTOCOL.md §3`).
- **All `48` de-mixing worlds independently rebuilt from definitions:**
  - Held clock vectors entering Phase 1: **`0/6`** across all `48` worlds.
  - Held clock vectors entering Phase 2 (candidate `Q` site IDs or training positions on either branch): **`0/6`** across all `48` worlds.
  - Rival-invariance failures: **`0`**; non-contiguous seeds: **`0`**; seed `Q` span rank verified `= 7`.
  - Perturbing `x_dec` / `Q_dec` leaves the split bit-identical; `seed_sites`, `held_sites`, and `is_p0` match `raw_arrays.npz`.
  - Phase 1 (`fit_wave_fixed_state`, `sx_ref=None`) reads only `x_seed` and `Q_seed`; Phase 2 replicate selection uses label-free `F_w` only (`is_p0` touched strictly in evaluation).

### 4. Independent Unit Tests & `-B -O` Spot Replays (`PASS`, `50/50` `.npz` Arrays Verified)
- `python3 -B -O -m unittest discover -s experiments/geometry_of_number/blind_wave_demix -p 'test_*.py'`: **`8/8 OK`** in `1.6s`.
- Single-threaded BLAS pinned under `python3 -B -O`:
  - Gate 1 deterministic checks (Fréchet `D=8/D=12/zero_Om`, gauge, `mirror_galois`, `variational_env_grad`) + `demix_z30 1100001` (`11/11` fields, `74s`): **bit-exact**.
  - **Gate 2 `1100007`**: `55/55` JSON fields + `18/18` `.npz` arrays (`145s`): **bit-exact**.
  - **Gate 3 `1100031`** (`38/38` fields + `16/16` `.npz` arrays, `85s`) & **`1100042`** (`38/38` fields, `84s`): **bit-exact**.
  - **Gate 4 `1100055`** (`38/38` fields + `16/16` `.npz` arrays, `85s`) & **`1100070`** (`38/38` fields, `85s`): **bit-exact**.
- Together, spot replays verified all **`50/50`** archived arrays in `raw_arrays.npz` (`0` non-finite values), and independent arm metric recomputation (`scipy.linalg.expm` beam + Mann–Whitney AUROC) matched to `< 1e-9`. The only bare `assert`s are `None`-guards (`run.py:773`, `run.py:947`), so `-O` alters no science.

---

## 5. Exact Non-Blocking `P2` Notes (`0 P0 | 0 P1 | 5 P2`)

1. **`P2-A` (Variational derivation scope in `PROTOCOL.md §2`):** Lean *defines* `gatedClrDrift := env * clrDrift` and proves its sign, dichotomy, and dissipation properties; the claim that this equals the gradient flow of $F_{\mathrm{wave}}^{\mathrm{gated}}$ is verified numerically in Gate 1 (`balance_err`, `variational_env_grad_max_err`, `err_shape_dir`), not formally in Lean.
2. **`P2-B` (Modular periodicity qualifier in `galois_wave_exact_lock`):** Lean proves the exact lock for the unreduced affine twin $\exp((mn+b)A) q_0$; applying it to the reduced modular map $n \mapsto (11n+5)\bmod 30$ also uses $\exp(30A) = I$ (which holds for ideal $\mathbb{Z}_{30}$ crystal eigenvalues $2\pi k/30$ and is verified numerically in Gate 1 at `galois11_lock_err = 8.88e-16`).
3. **`P2-C` (Pre-run `README.md`):** Resolved by the post-run documentation commit adding `POST_RUN_REVIEW.md` and updating `README.md` without touching any of the `14` locked `BUNDLE_FILES` or `results/`.
4. **`P2-1` (Carried verbatim from Codex R2):** Phase 1 optimizes an unrestricted skew-symmetric matrix in $\mathfrak{so}(8)$ on `7` rank-deficient seed observations (whose linear span has rank `7 < 8`); interpret Gate 3/4 recovery as dimensional recovery from rank-deficient `7`-site observations rather than a constrained $SO(7)$ Lie-subalgebra projection.
5. **`P2-2` (Carried verbatim from Codex R2):** Phase-2 mobility and widening constants are explicit and locked in hashed `physics.py` (`demix_eta_k_wave = 1.0`, `demix_T_lock_end = 6.0`, `demix_T_rg_end = 24.0`, `demix_T_blend_end = 28.0`, `demix_T_end = 38.0`).

*Informational note:* Gate 1 `z30` and `z42` `K_min` reach `~1e-39`; values stay strictly positive (`> 0`), reflecting intended CLR starvation of corrupted/sham bonds rather than a defect.

---

## 6. Mandatory Epistemic Guardrails (Enforced Verbatim in Final Documentation)

1. **Headline honesty:** `overall_pass = False` (`2/4` gates, `57/61` literal checks). Never frame `R-J1` Panel 1 as an overall "PASS".
2. **Literal reporting of all `4` misses (no goalpost moving, no spent-seed reruns):**
   - Gate 3 `g3_margin_vs_frozen`: `19W/5L/0T`, mean diff `+0.520`, 95% CI `[+0.301, +0.753]`, `p_holm = 3.31e-3 > 0.001` (Wilcoxon `1.61e-4`).
   - Gate 3 `g3_new_auc_vs_seed_only`: `17W/3L/4T`, mean diff `+0.322`, 95% CI `[+0.209, +0.435]`, `p_holm = 2.58e-3 > 0.001` (Wilcoxon `1.09e-4`).
   - Gate 4 `g4_ht_vs_discrete_pool`: `13W/3L/8T`, mean diff `+0.260`, 95% CI `[+0.111, +0.420]`, `p_holm = 1.064e-2 > 0.01` (Wilcoxon `3.57e-3`).
   - Gate 4 `g4_live_ht_floor`: mean `held_trans = 0.7847 < 0.80` (median `1.0`).
   - Any follow-up testing partial-sort remedies or higher power must be a brand-new pre-registered panel on fresh seeds.
3. **Bimodal blind de-mixing heterogeneity:** `live_single` achieved a clean Tier-1 cliff in `45.8%` (`11/24`, Gate 3) and `54.2%` (`13/24`, Gate 4) of worlds, and exact pairing in `50.0%` (`12/24`, Gate 3) and `58.3%` (`14/24`, Gate 4). Do not claim blind de-mixing is reliable per world.
4. **Gate 2 co-evolution vs. post-hoc trade-off:** Zero-clamp `one_wave` swept all `10/10` primary Gate 2 checks, sharpened `lam_err` (`19/5`, median `0.0154 vs 0.0367`), and improved `med_ae` (`17/7`, median `0.0097 vs 0.0573`) and `mae` (`19/5`), **yet lost on mean `held_trans` to the independent fixed-geometry `post_hoc` wave fit (`0.826 vs 0.920`, `2W/8L/14T`, mean diff `-0.094`, CI `[-0.215, +0.017]`)**. Co-evolution earned geometric sharpening, not superior held-out translation over fitting afterwards.
5. **Zero-seed (`S = 0`) negative preserved:** Pure zero-seed blind mirror breaking in multi-plane $SO(8)$ remains a documented negative result due to Cartan-plane sign chimeras; Gates 3 and 4 start from a rank-deficient `S = 7` local seed drawn from the true branch.
6. **Codex R2 P2 notes preserved verbatim** (rank-7 seed observations vs. unrestricted $\mathfrak{so}(8)$ generator; explicit Phase-2 constants in `physics.py`).
7. **Lean 4 scope honesty:** The `13` formal declarations prove sign/dichotomy laws, exact algebraic/combinatorial identities, and a *conditional* autonomous ascent theorem; they do **not** formally prove blind de-mixing convergence, the variational gradient derivation of gated CLR (`P2-A`), or the modular Galois lock without the $\exp(30A) = I$ periodicity hypothesis (`P2-B`).
8. **Mathematical non-claims (`PROTOCOL.md §5`):** Zero claim toward the Prime Number Theorem, the Riemann Hypothesis, nontrivial zeros of $\zeta(s)$, or a global adelic product formula.
