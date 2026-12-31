# Independent Post-Run Audit — Experiment `R-J20` (`opposite_world_expander_decloaking`)

- **Independent Auditor:** Cold-start `Claude Opus 5.6` (`effort: high`)
- **Post-Run Audit Verdict:** **`VERIFIED & ARCHIVED`** (`0 P0`, `0 P1` against the archive; **10 mandatory reporting guardrails**)
- **Sealed Confirmatory Verdict (Immutable):** **`FAIL` — `3/4` gates PASS, `37/38` checks PASS, `5/5` structural invariants PASS (`163` sealed worlds)**
  - `gate1_foundations`: **PASS (`8/8`)**
  - `gate2_dense_merger_wall_and_het_sbm`: **PASS (`10/10`)**
  - `gate3_nonabelian_expander_decloaking`: **PASS (`11/11`)**
  - `gate4_heavy_clutter_living_vs_frozen_and_spectral`: **FAIL (`8/9`)** — missed `g4_dc32_4x_recovery_and_uncloaking` solely on its median conductance clause (`0.00568 > 0.001`)

## Plain-English Summary

We tested whether a living network whose connections strengthen or fade on their own can accomplish two tasks that defeated our previous study: first, splitting dense communities from completely random starts without collapsing into one lump; second, lifting a hidden ordered two-dimensional sheet and its hidden electrical crack out of dense random wiring.

The sealed result came back honestly mixed — officially a **`FAIL`** under our strict all-gates rule. The dense community test, the high-dimensional phase-transition test, the four-way causal controls (including the matched-dimension commuting torus), and the moderate-clutter (`2×–3×`) uncloaking tests all passed cleanly. At `4×` clutter, the living lattice still recovered the buried sheet edges cleanly and tore the crack itself wide open, yet failed the strict conductance-uncloaking test because half the worlds still leaked current across the crack.

Forensic inspection of the archived worlds revealed the exact physical mechanism. The crack itself never failed to tear; instead, the leaks came from low-degree vertices sitting right on the sheet's outer boundary where the measurement electrodes attach (having only five true sheet neighbors instead of eight in the interior). Under dense random clutter, a boundary vertex can be pulled off the sheet and lock onto a single random clutter wire; when that captured vertex is an electrode, that single wire forms a direct bridge across the crack. Two worlds (`r1`, `r2`) were permanently trapped at stable fixed points, while the third (`r4`) was **not** a slowly decaying leak — it was an actively forming capture that grows much worse if the run continues (`T = 880`). Exploratory finer-step checks also revealed time-step sensitivity for individual worlds at `4×`, while confirming a genuine ~20–25% underlying boundary-capture leak rate across fresh off-split worlds.

---

## Technical Details & Receipts

### 1. Provenance & Integrity Verification

| Audit Check | Verified Result |
|---|---|
| `PIN` commit | `0d355f5feb26043917e914686c1b1c502dd7d478` |
| `ARCHIVE` commit (`PIN` is direct parent) | `bc8b37db254b5c2f9aae3d38771d34260191a6a5` |
| `git diff 0d355f5f..bc8b37db` | Exactly 4 added files in `results/geometry_of_number/opposite_world_expander_decloaking/`; `0` edits to locked bundle |
| `pre_run_bundle_sha256` (12 files, live / PIN / ARCHIVE / `summary.json`) | `cd7ac88ebc2d1354d0630975dcac68b2eaeb545619d31a37b1aca7c94dc99445` (exact match) |
| `shasum -a 256 -c receipts.sha256` | `3/3 OK` (`per_world.jsonl`, `raw_arrays.npz`, `summary.json`) |
| Lean 4 `check.py` (`Foundation` `e62d4f1b58e6`) | `VERIFIED 10 declarations, 0 sorry, standard axioms only` (`-B -O` & `-B`) |
| Unit tests (`unittest`) | `7/7 OK` (`-B -O` & `-B`) |

### 2. Bit-Exact Deterministic Replay

Both author (`-B -O`: `332.5s`, `-B`: `289.6s`) and independent cold auditor (`-B -O`: `455s`, 8 workers) verified `REPLAY_VERIFY_OK: 4/4 archive files bit-exact`:

- `per_world.jsonl`: `d8a3aa652f32c8b9641ea4921cf5b17ad7fea556ca5bdccb5f085b241400383a`
- `raw_arrays.npz`: `b009425c18ad3f1d977935790886872b657fea7bb9274843df7dc5186ea97f1a`
- `summary.json`: `c3718699be8df496944306470013dee74f2d5a7ac42e343fe25dbc13fe2eb9fd`
- `receipts.sha256`: `bac9fcc9cffad925be7832db0d34c683f58a6583b3845519ec5cac39c2b9b909c`

### 3. Clean-Room Statistical & Array Recomputation

Without importing `score.py` or `physics.py` (using `worlds.py` solely to reconstruct graph topologies):
- **Checks & invariants:** `38/38` check booleans and `5/5` structural invariants matched `summary.json` identically (`37` PASS, `1` FAIL solely on the `4×` median conductance clause).
- **Summary scalars & p-values:** `342/342` comparisons (including all Fisher, exact sign, sum-permutation, and Holm–Bonferroni step-down values) matched with `0` mismatches and worst floating-point error `3.3e-16`.
- **Raw arrays:** All `144/144` `raw_arrays.npz` `K_rel` arrays matched `per_world.jsonl` exactly on F1, AUROC, edge/triangle/survival counts, conductance (`<= 4e-16` relative), and `λ₂` (`<= 6e-14`), with edge labels independently confirmed from plaquette holonomies.

### 4. Forensics on the `4×` Conductance Miss (`g4_dc32_4x_recovery_and_uncloaking`)

Deleting only cross-seam clutter edges drops every `4×` world to `g <= 1.1e-8`; deleting seam bonds alone changes nothing visible in the leaking worlds (`k_seam ~ 8.3e-11 .. 7.1e-10`).

| World (`dc = 32`) | Archived `g_liv_rel` (`T = 110`) | Crossing clutter `K > 0.5 K*` | Physical current path | Exploratory `g` at `T = 880` |
|---|---:|---:|---|---:|
| `g4_dc32_r0` | `4.52e-06` | `0` | Cleanly uncloaked | `~5e-10` |
| `g4_dc32_r1` | `0.2360` | `3` | `1` captured electrode edge carries `100%`; `2` dead-end leaves | `0.236` (permanently trapped) |
| `g4_dc32_r2` | `0.5238` | `2` | `2` captured electrodes carry `59%` and `41%` | `0.530` (permanently trapped) |
| `g4_dc32_r3` | `1.19e-06` | `0` | Cleanly uncloaked | `~5e-10` |
| `g4_dc32_r4` | `0.01136` | `1` (dead-end leaf) | `4` weak edges (`0.002–0.023 K*`), `2` electrode wires actively growing to `1.0` | **`0.432` (actively worsens!)** |
| `g4_dc32_r5` | `3.53e-06` | `0` | Cleanly uncloaked | `~5e-10` |

- **Boundary vulnerability:** All `13` fully detached vertices across the six `4×` worlds sit in low-degree boundary/seam columns (`x ∈ {0, 7, 8}`), which carry only `5` healthy sheet edges rather than the bulk `8`.
- **Exploratory time-step sensitivity (does not alter verdict):** An independent second simulator agreed with archived `dt = 0.05` runs to `~1e-12`; with finer steps (`dt = 0.025` and `dt = 0.0125`), leaking sealed worlds dropped from `3/6` to `1/6` (`r1` only), while across `24` off-split `4×` worlds the leak rate stayed real at `6/24` (`25%`, median `2.5e-6`) for `dt = 0.05` and `5/24` (`21%`, median `3.5e-6`) for `dt = 0.0125`.

### 5. Mandatory Reporting Guardrails (All Enforced Across Docs & Dashboard)

1. **Headline:** State **`FAIL` — `3/4` gates, `37/38` checks, `5/5` invariants** explicitly. Never call the run "passed", "essentially passed", or a "near-pass". Uncloaking holds cleanly for **`2×–3×` only**; at `4×`, report "sheet recovered (`F1 = 0.983`), conductance uncloaking failed (`median = 0.00568 > 0.001`)".
2. **No post-hoc rescue:** Exploratory finer-step and `T = 880` probes do not alter the locked verdict. Any follow-up requires a fresh pre-registration.
3. **Exact leak attribution:** Describe the `4×` miss as **captured low-degree electrode vertices (two permanently trapped, one actively forming and worsening to `0.432` by `T = 880`)**, disclose time-step sensitivity at `4×`, and never describe it as "slow decay", "failed seam tearing", or solvable by longer horizons.
4. **Gate 2 Frozen parity:** Living and Frozen achieve identical mean accuracy on `het_hard` (`0.9844` each; `1W/10T/1L`), Living trails Frozen slightly on `hom_wall` (`0.9967` vs `0.9980`), and ties on `hom_dense` (`1.0000`). The accuracy win is strictly over plain unnormalized Fiedler `L` (`0.8548`, `+13.0 pp`), while Living's distinct capability is physically severing the inter-community bonds (`λ₂` ratio `~10⁻⁸`). Repulsion drives the split; Theorem 4 starts from a supplied jittered split.
5. **`SO(8)` vs `SO(2)^4` mechanism:** Attribute clutter evaporation to **trace-variance concentration** (`E[c²] = 1/64` on `SO(8)` vs `1/8` on `SO(2)^4`), not non-commutativity per se (a sufficiently large Abelian torus `SO(2)^32` at `D = 64` achieves the same `1/64` variance).
6. **Stronger static baselines alongside Living:** One-pass local triangle holonomy scores `F1 = 1.000` at every clutter level on this noise-free sheet; unrounded rank-`4D` spectral projector already overtakes Living on mean AUROC at **`4×`** (`0.9981` vs `0.9970`, `3–3` split) and on mean F1 at **`5×`** (`0.9314` vs `0.9129`, `5/6` worlds). Living's `18/18` wins are strictly against Frozen `SO(8)` and Polar-Rounded Top-`D` Sync.
7. **Exact conductance ratio ranges:** Report per-world uncloaking ratios spanning `~5×10⁵×` to `~1×10⁸×` at `2×–3×` (dropping to `171×` in the worst `4×` world `r2`) against the `Frozen-Wall-Torn` control (seam removed by hand), rather than a blanket `10⁶–10⁷×` slogan.
8. **Pure-expander null meaning:** "Zero hallucination" means zero coherent loops (`0` active triangles across all `6/6` worlds); the loop-free spanning forest still retains `~245.7` active edges and conducts (`mean g = 1.51`).
9. **Lean 4 scope:** The 10 kernel-checked theorems hold strictly under their stated mathematical premises (Thm 3 local stability; Thm 7 abstract isotropy without formalizing Haar `SO(D)`; Thm 8(1) requires all clutter small; Thm 8(2) requires unit drop `|v(src)-v(dst)| = 1` across each bypass edge, not relaxed multi-hop conductance; Thm 9 requires alignment to stay subcritical, which captured moving frames violate).
10. **Synthetic scope:** `N = 256` sites, noise-free sheet, `6` worlds per arm; zero claims regarding integer factorization, cryptography, or the Riemann Hypothesis.
