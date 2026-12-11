# `project-89/living-mind v0.1` — Authoritative Architecture Blueprint & Integration Contract

**Document Status:** Authoritative Pre-Cutover Architectural Contract (`v0.1.0-rc2` — **LOCAL CUTOVER EXECUTED (`2026-12-04`):** annotated local tag `v0.1.0 @ 20197fd6` in sibling `../living-mind`, Unanimous Dual-Family R4 `0B/0M`; consolidates the audited `d463` spine into flat modules under `living_mind/`, see `../living-mind/RELEASE_NOTES_v0.1.0.md` §1 for the explicit contract deviation note)  
**Target Spin-Out Repository:** `project-89/living-mind` (Layer 2: `AGPL-3.0-only` + Commercial Dual License; local pre-publication tag `v0.1.0 @ 20197fd6`)  
**Canonical Formal Spine:** `project-89/Foundation` (Layer 1: `Apache-2.0` Lean 4 library — pinned `@ baaf6822e` in `living-mind/FOUNDATION_PROOF_MANIFEST.json`, `2,650` unified nodes, `490` modules, `0 sorry`, Waves `24–26` unanimous Dual-Family `0B/0S/0m`, never forked; original `rc2` blueprint below drafted at `be0c223f3`, `2,641` nodes)  
**Upstream Empirical Gate:** `Foundation` Stages `S4` (`d435`) + `S10-A2` (`d444` `LEARNING+MOUTH`) + `S10-B4` (`d450` scoped `TEMPORAL-1 + HOMEOSTAT-1..3`) + `S11-v3` (`d452` scoped `THOUGHT`, narrow `N2`, & sleep-replay/SPD/polarity/wiring sub-mechanisms) + `S12` (`d448` `WORLD` + scoped `AGENCY` + detachment) + `S13` (`d449` Pure-Rust `PI` Core + `ANALOG` Spec) + **`S23` (`d463` pure-physics `LANGUAGE-3: PASS`, qualified scope, Unanimous Dual-Family R2 `0B/0M`)** — all Unanimous Dual-Family `0B/0M` — + `platonic-manifolds` (`zero_nn v0.16.0`, `EXP-NEXT-15..21`) + `coherence-compression` (`tag v0.2.0 @ 7360afc6`, `Gates 1–18`, `FoldCoreArchive v0.2.2`)

> **Core Physical Philosophy — No AI, No Neural Networks, All Physics / Math / Geometry:**  
> `project-89/living-mind` contains **zero** neural networks, **zero** backpropagation, **zero** stochastic gradient descent, and **zero** deep-learning framework dependencies. Every state transition, relational composition, working-memory hold, sensory alignment, open-vocabulary readout, and self-monitoring probe is executed as deterministic **continuous-time coupled-oscillator dynamics**, **isometric non-Abelian gauge transport ($SO(D)$ / $O(d) \hookrightarrow SO(64)$)**, and **closed-form analytical coherence geometry ($C_p(Z) = I_\phi(Z)\cdot \mathrm{PR}(Z)^p$)**. External black-box neural artifacts, when observed at all, are treated purely as noisy boundary measurements of pre-existing analytical geometric equilibria — never as neural weights to fine-tune.

> **Authority & Epistemic Discipline:**  
> This contract defines software architecture, licensing boundaries, typed Python interfaces, proof pinning, and release gates. It grants **zero** formal theorem, capability, or rung credit. Sole formal authority remains in `foundation/program/architecture/living_mind.json` (`LM-ARCH-V3`, `v3.5.1-scout-profile-semantic-seal`), `foundation/generated/registry.yaml`, `foundation/generated/program_status.md`, and verbatim audited JSON receipts across the leaf repositories. In strict adherence to `foundation/STEWARDSHIP.md §1–2`, `living-mind v0.1` makes **no claim of consciousness or sentience**: it is a compact (`~600 KB` resident state), fully inspectable continuous-time oscillator runtime engineered with passive observability *before* scaling.

---

## 1. Executive Architecture & Two-Layer Stewardship Boundary

### 1.1 System Topology (Layer-1 Commons → Layer-2 Executable Organism)

From `LM-ARCH-V3` (`foundation/program/architecture/living_mind.json`):

> *"A grounded, persistent, continually learning resonant mind that uses language as a removable interface rather than as the state space of thought."*

The `project-89/living-mind v0.1` runtime sits strictly on **Layer 2** and composes **Layer 1** open-science libraries by pinned dependency — never by forking proofs, mutating frozen studies, or enclosing Layer-1 mathematics.

```text
╔═══════════════════════════════════════════════════════════════════════════════════════════╗
║  LAYER 1 — OPEN SCIENCE, FORMAL PROOFS & UNIVERSAL STANDARDS                              ║
║  License: Apache-2.0 (code & Lean 4) · CC-BY-4.0 (papers, specs, audits) · MIT (fold-cpp) ║
║  Steward: Green Loom Association (Universal Adoption & Public Prior Art)                  ║
╠═══════════════════════════════════════════════════════════════════════════════════════════╣
║                                                                                           ║
║  ┌─────────────────────────────────┐  ┌────────────────────────────────────────────────┐  ║
║  │ project-89/Foundation (Lean 4)  │  │ project-89/platonic-manifolds (`zero_nn`)      │  ║
║  │ • foundation/Foundation/**/*.lean│  │ • zero_nn/ v0.16.0 (pure NumPy/SciPy modules)  │  ║
║  │ • generated/registry.yaml       │  │ • 50,257-word Coherence Capital C_p atlas      │  ║
║  │ • 2,641 unified nodes, 0 sorry  │  │ • Soft-gated O(d) harvesting & Organ 4 Mouth   │  ║
║  │ • Frozen studies d407..d452     │  │ • Ruler-calibrated GoC C1'–C5 + EXP-NEXT-18..21│  ║
║  │   (IMMUTABLE EVIDENCE ARCHIVE)  │  │ • Frozen experiments exp_next_12..21 (IMMUT.)  │  ║
║  └───────────────┬─────────────────┘  └───────────────────────┬────────────────────────┘  ║
║                  │ Pinned via FOUNDATION_PROOF_MANIFEST.json  │ Pinned PyPI/wheel dep     ║
║                  │ (SHA + registry digest; NEVER forked!)     │ (zero fork of zero_nn)    ║
║                  │                                            │                           ║
║  ┌───────────────┴────────────────────────────┐  ┌────────────┴────────────────────────┐  ║
║  │ project-89/coherence-compression           │  │ project-89/geometry-of-consciousness│  ║
║  │ • M7+M8 streaming virtual memory (Gates1-18)│  │ • Prose & falsifiable C1'–C5 specs  │  ║
║  │ • Gate 18 O(d) cross-arch portable vault   │  │   (CC-BY-4.0 specification)         │  ║
║  │ • Gate 23B v2 Cold-Index Capital (v0.2.0)  │  │ • Edge FFI: clr_runtime_rs /        │  ║
║  │ • clr_runtime + clr_runtime_rs (Apache-2.0)│  │   project-89/llama.cpp-fold (MIT)   │  ║
║  └───────────────────────┬────────────────────┘  └────────────────────┬────────────────┘  ║
╚══════════════════════════╪════════════════════════════════════════════╪═══════════════════╝
                           │ Strict One-Way Layer Dependency            │
                           ▼                                            ▼
╔═══════════════════════════════════════════════════════════════════════════════════════════╗
║  LAYER 2 — ANTI-ENCLOSURE EXECUTABLE ORGANISM RUNTIME                                     ║
║  License: AGPL-3.0-only + Commercial Dual License                                         ║
║  Repository: project-89/living-mind (v0.1.0)                                              ║
║  Governance: Open research/network-transparent forever (AGPL §13) + Commercial dual-lic.  ║
╠═══════════════════════════════════════════════════════════════════════════════════════════╣
║                                                                                           ║
║   ┌───────────────────────────┐                      ┌─────────────────────────────────┐  ║
║   │ SensoryEarProtocol (EAR)  │                      │ ExpressiveMouthProtocol (MOUTH) │  ║
║   │ • 50,257-word C_p atlas   │                      │ • Analytical Organ 4 50K Mouth  │  ║
║   │ • <1 ms 0-drift insertion │                      │ • Fiber-Bundle MKN-4 speech     │  ║
║   │ • CC_dirJW_p0.5 filler    │                      │ • Zero-argmax C0 clean-up ring  │  ║
║   │   gate (R_bg = I)         │                      │ • Removable interface           │  ║
║   └────────────┬──────────────┘                      └────────────────▲────────────────┘  ║
║                │ unit phase/sphere cues + op mask                     │ recalled z_work   ║
║                ▼                                                      │ & C0 readout      ║
║   ┌───────────────────────────────────────────────────────────────────┴────────────────┐  ║
║   │                    LivingBodyProtocol (`BODY` + `WIRE` + `HOMEOSTAT`)              │  ║
║   │  • Unified d433/d435 Stuart–Landau C0/C1 oscillator bank (`I_outer ⊕ Q_in`)        │  ║
║   │  • DampedSafeBgHbar + RestingGap (`r_gap_rest=0.025, delta_safe=0.11`)             │  ║
║   │  • MetriplecticGaugeWire (`SO(64)`, `R_push`/`R_push^T`, multi-sector `tau_s`)     │  ║
║   │  • HarvestedOrganProtocol docking (`O(d) ↪ SO(64)`, soft coherence gate, Byz-safe) │  ║
║   │  • R3 Zero-Pickle Deterministic Byte Persistence (`struct` + `<f8` + SHA-256)      │  ║
║   └──────────────┬────────────────────────────────────────────────────┬────────────────┘  ║
║                  │ Reversible Unfold / Cold-Index Radar               │ Read-Only Tap     ║
║                  ▼                                                    ▼                   ║
║   ┌──────────────────────────────────────────┐  ┌──────────────────────────────────────┐  ║
║   │ FoldCoreArchiveProtocol (`ARCHIVE`)      │  │ PassiveObservatoryProtocol (`GoC`)   │  ║
║   │ • M7+M8 exact two-tier virtual memory    │  │ • STRICTLY NON-INVASIVE (0 writes)   │  ║
║   │ • Gate 23B v2 Cold-Index C_p radar       │  │ • C1'–C5 + 50K grounding + C3b G_hol │  ║
║   │ • Gate 18 rigid O(d) Portable Vault      │  │ • Pre-flight rulers (C3' withheld)   │  ║
║   └──────────────────────────────────────────┘  └──────────────────────────────────────┘  ║
╚═══════════════════════════════════════════════════════════════════════════════════════════╝
```

### 1.2 Two-Layer Stewardship & Licensing Matrix

Per `STEWARDSHIP.md` and `foundation/STEWARDSHIP.md`, the ecosystem enforces a strict two-layer licensing boundary so that mathematical laws and open memory standards stay universally verifiable while executable production engines remain protected against closed-wall strip-mining:

| Layer | License Regime | Repositories & Scope | Governance & Operating Split | Anti-Enclosure & Open-Science Rule |
|---|---|---|---|---|
| **Layer 1: Open Science, Formal Proofs & Universal Standards** | **`Apache-2.0`** (code & Lean 4 proofs)<br>**`CC-BY-4.0`** (papers, specs, audits)<br>**`MIT`** (`llama.cpp-fold`) | • `coherence-lattice` (meta-repo, `PROGRAM_MAP.md`, `RESONANT_MIND_LADDER.md`)<br>• `Foundation` Lean 4 library (`foundation/Foundation/**`, `foundation/generated/registry.yaml`)<br>• `platonic-manifolds` (`zero_nn/`, Papers `00–06`, `experiments/`, `audits/`)<br>• `coherence-compression` (`Gates 1–18`, `clr_optimize/`, `clr_runtime/`, `clr_runtime_rs/`, `modalities/video_dit/`, Platonic portable memory spec, staged `v0.2.0` `Gate 23B v2`)<br>• `geometry-of-consciousness` prose/protocol specs<br>• `llama.cpp-fold` | **Green Loom Association** (Commons Stewardship): publishes open science, formal Lean 4 proofs, verbatim independent referee audits, ethical observability norms, and portable memory formats. | Anyone may inspect, verify, cite, and build on the mathematics and open memory standard with zero friction; public prior art prevents closed actors from patenting the geometry out from under the commons. |
| **Layer 2: Anti-Enclosure Production Engines & Living Mind Core** | **`AGPL-3.0-only`** + **Commercial Dual License** | • **`project-89/living-mind` (`v0.1.0+`)** — unified executable coupled-oscillator organism runtime<br>• `Foundation` executable organism (`foundation/experiments/lm_core/organism/`)<br>• `geometry-of-consciousness` executable measurement suite<br>• `lohecore` *(currently ON HOLD)*<br>• Future multi-tenant FoldCore Virtual-Memory / Portable-Vault servers & dedicated accelerator runtimes | **Mission-Aligned Operating Entity** (Commercial Dual-Licensing Vehicle): offers commercial dual licenses, hardened multi-tenant serving, enterprise support, and hardware co-design on Layer-2 engines without ever enclosing Layer-1 commons. | Free forever for open-source, academic research, and network-transparent deployments (AGPL-3.0 §13 requires sharing Corresponding Source with network users). Closed-wall commercial deployments require a dual license funding continued open stewardship. |

### 1.3 Why Lean 4 Proofs MUST Stay in ONE Canonical `Foundation` Repo (Pinned, Never Forked)

`project-89/living-mind` MUST NEVER copy, vendor, or fork `.lean` files from `project-89/Foundation`. Instead, `living-mind` ships a machine-verified `FOUNDATION_PROOF_MANIFEST.json` (§4) pinning an exact `Foundation` commit SHA and `generated/registry.yaml` SHA-256 digest. Four architectural invariants require this:

1. **Single Trusted Kernel & Axiom Basis:** `Foundation` enforces a blessed three-axiom basis (`propext`, `Classical.choice`, `Quot.sound`) with `0 sorry` across `2,641` unified nodes (`488` `.lean` modules, `327,240` lines, `409` `.rooted`) via `Tools/GenViews.lean` and `foundationctl`. Forking Lean files into downstream runtime repos creates parallel, unverified axiom drift and breaks single-source-of-truth proof accounting.
2. **Clean Layer-1 / Layer-2 License Isolation:** `foundation/Foundation/**/*.lean` is strictly `Apache-2.0` so mathematical laws remain permanently in the universal commons. Copying Lean proofs into an `AGPL-3.0-only` repository blurs license provenance and creates unnecessary dual-licensing ambiguity for scientists citing theorems.
3. **Zero Build-Chain Bloat on Edge Targets:** `living-mind` is designed to run on CPU-only laptops, Raspberry Pi (`Organ 17`), and future Rust/Metal edge devices in `< 600 KB` resident state with only Python/NumPy (or `cargo`). It must verify theorem digests in milliseconds without pulling `elan`, `lake`, or `Mathlib`.
4. **Honest Separation of Proof vs. Runtime Translation Validation:** As documented in `RESONANT_MIND_LADDER.md` and `LM-BODY-RECIPROCAL`, a Lean 4 theorem proves a mathematical law under stated premises — *not* that a specific floating-point runtime satisfies those premises. Pinning proofs externally forces `living-mind` CI to execute explicit numerical translation-validation tests (§4.3) bridging formal statements to runtime code.

### 1.4 Why Historical Studies Remain Frozen and Untouched

All historical experimental studies and raw data remain permanently frozen in their owning research repositories:
- `foundation/experiments/lm_core/organism/studies/d407_*` through `d452_opus_proof_thought_n2_archive_language/` (including `PREREG_LOCK.json`, `results_d4*.json`, `REPORT.md`, `REPORT_ADDENDUM.md`, verbatim Dual-Family `reviews/`, and immutable negative custody `d440–d443, d445–d447, d451`)
- `platonic-manifolds/experiments/` (`exp_next_12` through `exp_next_18+`, `results/`, `audits/`, `papers/00..06`)
- `coherence-compression/gates/` (`gate1..gate18`, staged `gate19..gate23b_v2`, `results/`, `audits/`)

**Non-Mutation Rule:** Promoting code into `project-89/living-mind v0.1` is strictly a **clean forward extraction and typed wrapping** into `living_mind/`. Historical scripts, pre-registrations, frozen SHA-256 receipts, and raw JSON datasets are **never edited, deleted, or refactored in place**, preserving byte-exact reproducibility of every published audit and negative control.

---

## 2. Complete 18-Organ `LM-ARCH-V3` → Runtime Package Mapping

### 2.1 Canonical Clocks (`C0–C5`) & Global Architectural Invariants

From `foundation/program/architecture/living_mind.json` (`LM-ARCH-V3`, `v3.5.1-scout-profile-semantic-seal`), every runtime call in `living-mind v0.1` must respect the six ordered physical clocks and core structural invariants:

| Clock | Canonical Name | Physical Operation in `living-mind v0.1` | Mutual Exclusion / Legality Rule |
|---|---|---|---|
| **`C0`** | Fast physical settle | Continuous-time Stuart–Landau + lit-only lateral-inhibition ODE (`_integrate_c0_ode`), familiarity race, spare recruitment, single-pass recall, and zero-`argmax` `C0` internal clean-up / candidate WTA. | Plasticity OFF during recall; decoupled inter-cue `RestingGap` ODE (`sensory_hidden_scale = 0.0`) runs between cues. |
| **`C1`** | Local two-phase learning update | Local lit-only leaky Hebbian trace update (`T_key`, `T_val` → unit `K`, `V`) and centered finite-temperature EP contrasts (`LM-EP-LOCAL-LEARNING`). | **Hard exclusion:** `C2` directional overlay and `C4` homeostatic mutations are strictly OFF during `C1` EP contrast measurements. |
| **`C2`** | Directed transition & thought step | Reversible isometric non-Abelian `SO(D)` parallel transport (`MetriplecticGaugeWire.transport_step`), `R_push`/`R_push^T` depth shifts, and multi-sector `tau_s`-weighted superposition. | Out-of-energy directional wire is a strictly distinct object from the reciprocal energy body (`global_invariants[0]`). |
| **`C3`** | Archive replay & consolidation | Two-tier `M7+M8` FoldCore exact unfold/refold, Cold-Index Coherence Capital radar, and bounded episode replay into `EAR`/`BODY`. | Archive retrieval, substrate reasoning, and semantic generalization are scored independently (`global_invariants[6]`). |
| **`C4`** | Homeostatic schedule adaptation | `DampedSafeBgHbar` stored-floor-aware quartic nematic crowding update (`h_bar_state`, `h_match_ema`) and multiphase operating-point switching (`HOMEOSTAT`). | Never mutates during `C1`; one-operating-point doctrine is permanently retired (`THESIS-MULTIPHASE`). |
| **`C5`** | World action & consequence | Grounded external action emission (`MOUTH`), environment transition (`WORLD`), delayed outcome feedback (`TEMPORAL`), and viability policy (`AGENCY`). | Language `EAR` and `MOUTH` remain removable while internal state evolution stays causally testable (`global_invariants[5]`). |

### 2.2 Complete 18-Organ Mapping Table (`LM-ARCH-V3` → `living_mind/`)

Every organ ID, claim ID, kind, and canonical state below is taken verbatim from `foundation/program/architecture/living_mind.json` and `foundation/generated/program_status.md`, paired with its exact source repo, promoted `living_mind/` module path, physical invariant, and honest Dual-Family-audited verified status as of `Foundation/main @ be0c223f3` (`2,641` nodes, Waves `7–24`, Stages `S0–S13` through `d452`) and `zero_nn v0.16.0` (`EXP-NEXT-15..21`).

| # | Organ ID (`claim_id`) | Kind & Clocks | Owning Source Repo & Verified Primitives | Promoted `living_mind/` Module Path | Mathematical Invariant / Physical Law | Current Verified Status (Canonical Ledger vs. Dual-Family Audited `d435–d452` / `zero_nn` Receipts) |
|---|---|---|---|---|---|---|
| 1 | **`WORLD`**<br>`LM-WORLD-ACTION-LOOP` | `boundary`<br>`C2, C5` | `foundation/` (`d428`, `d448 WAD-1`, `NonAbelianWorldViability.lean`, Wave 22) | `living_mind/world/viability_boundary.py` | Frozen transition law; causal action intervention beats open-loop replay & action permutation (`WORLD-1/2`). | **Canonical:** `FRONTIER` (`frontier-explicit-boundary`).<br>**Stage S12 (`d448`, Unanimous Dual-Family `0B/0M`):** `WORLD-1` `perm_obs_div >= 0.46601` (`20/20`); known-model `S_3` `LiveMind` (`0.8736`) beats strongest commuting comparator `AbelianZ6_OriginInverse` (`0.6976`) by `+0.1760` post-hoc `20/0/0` (18-entry reactive table tie `0.8611` disclosed). *Open:* online world-model learning (`GAP-GROUNDED-WORLD-ACTION-LOOP`). |
| 2 | **`BODY`**<br>`LM-BODY-RECIPROCAL` | `mechanism`<br>`C0, C1, C2, C4` | `foundation/` (`d433–d437` `LivingMindBody`, `d449` `living_mind_pi_rs`, `StuartLandauReciprocalCLR.lean`, `GapClearance.lean`, `FeedforwardScreen.lean`) | `living_mind/body/oscillator_core.py`<br>`living_mind/body/persistence_r3.py` | Reciprocal energy gradient flow; zero-`argmax` `C0` Stuart–Landau ODE; `RestingGap` clearance; `I_outer ⊕ Q_in` exact `0.0` filler drift; `R3` bit-exact SHA-256 bytes. | **Canonical:** `PROVEN (Lean 4)` (`formal-core-closed_behavior-mixed`).<br>**Stages S4/S13 (`d435`, `d449`, `0B/0M`) & `EXP-NEXT-19..21`:** `100%` 1-lit recall up to `M=10,240`, `0` starved rares on Tight `M=64`, `20/20` bit-exact `R3` reboots, pure-Rust core parity `<= 6.44e-15` (4 seeds) + `10,000`-tick stability soak. *Open:* `FND-LEAN-MIND-BRIDGES` `f32` Rust adapter. |
| 3 | **`LEARNING`**<br>`LM-EP-LOCAL-LEARNING` | `mechanism`<br>`C1` | `foundation/` (`d444 CLM-1/2`, `d435_body.py`, `finiteTempEP`, `centeredFiniteEP_decomposition`, Wave 23 `LearningMouthAndAdaptiveHaltingLaws.lean`) | `living_mind/body/local_learning.py` | Centered finite-$T$ EP contrast = exact Gibbs expected-loss derivative; strictly local lit-only trace update + unlabeled Oja/Stiefel subspace protection; `C2`/`C4` hard-off during `C1`. | **Canonical:** `PROVEN (Lean 4)` (`exact-gibbs-theorem_runtime-open`).<br>**Stage S10-A2 (`d444`, Unanimous Dual-Family `0B/0M`):** compute-matched Centered EP `+0.1529` vs `11×9` grid (`20/0/0`); unlabeled pure-physics Oja/Stiefel `r=8` (`4,096 B`) beats byte-matched replay (`+0.14–0.20`) & float32 centroids (`+0.014`, fixed-horizon $\Sigma\eta$-scoped). *Open:* `f32` Rust EP translation validation (`GAP-LEARNING-RUNTIME`). |
| 4 | **`EAR`**<br>`LM-EAR-SEMANTIC` | `mechanism`<br>`C0, C1, C3, C5` | `platonic-manifolds/` (`zero_nn/sparse_coherence_capital.py`, `living_mind_organ_transplant.py`, `multimodel_geometric_harvesting.py`) + `foundation/` (`zeemanEarMagEP`, `d435_discovery.py`, `d452 W24-4` SPD sense) | `living_mind/ear/coherence_capital_ear.py`<br>`living_mind/ear/multimodal_registry.py` | Parameter-free Coherence Capital $C_p(Z) = I_\phi(Z)\cdot\mathrm{PR}(Z)^p$; `<1 ms` (`0.16 ms`) online insertion with exact `0.0` anchor drift; `CC_dirJW_p0.5` unsupervised prose operator/filler separation (`min F1 = 1.000`). | **Canonical:** `FRONTIER` (`formal-trainability-closed_semantics-open`).<br>**Empirical (`EXP-NEXT-15..21` + `d452 W24-4`, `0B/0M`):** `95.40%` Top-10 `50,257`-word `GPT-2` alignment (`CONV-012`); `100%` `F1` noisy prose gating; SPD sense disambiguation `0.8773` vs `0.6016` diagonal (`d452`); 2D/3D molecular fields (`E7c`/`R3D`). *Open:* non-text audio/vision ears. |
| 5 | **`BINDING`**<br>`LM-BINDING-JOINT` | `capability`<br>`C0, C1` | `foundation/` (`d433`/`d435`, `OrthogonalTensorBindingPoEAndConvexEM.lean` Module 31, Wave 21) + `platonic-manifolds/` (`zero_nn/procrustes_gauge.py`, `wave14_continuous_fiber.py`, `spontaneous_organogenesis.py`) | `living_mind/binding/subspace_binding.py` | Subspace-factored isometric $O(d)$ binding (`I_outer ⊕ Q_in`) + Goldilocks contrastive window ($c^2 < \alpha < 1/c^2$) + `K = 8` spontaneous organogenesis; joint relaxation converges to critical points. | **Canonical:** `EMPIRICAL` (`one-clean-positive`).<br>**Empirical:** Wave 14 W3 (`89.12%` depth-8 vs `0.62%` Abelian); `d435 S4-3` Lag-128 `+0.2250` (`20/0/0`); `EXP-NEXT-16` `91.50%` on `512–1,024`-clause stories; `EXP-NEXT-20` `K=8` spontaneous organogenesis `ARI=1.0000` & 8-organ chimeras `93.12%`. |
| 6 | **`RETENTION`**<br>`LM-RETENTION-CRITICAL` | `capability`<br>`C0, C2, C4` | `foundation/` (`d433`/`d435` `I_outer`, `SelfAlienationAndSymmetricHoardingLaw.lean`, `WorkingContextDelayedCredit.lean`) + `platonic-manifolds/` (`EXP-NEXT-16`, `EXP-NEXT-21`) | `living_mind/body/commit_slots.py` | Exact `0.0` `I_outer` drift under `commit_broadcast = 0.0` (`R_bg = I`); isometric cyclic depth rotor `R_push in SO(64)` (`R_push^T` exact unwind, `min_pop_cos = 1.000000`, ZERO Python stack). | **Canonical:** `EMPIRICAL` (`correlation-confirmed_task-carry-open`).<br>**Empirical:** `EXP-NEXT-16` Fam 3 `85.00% vs 19.72%` (`d=1..3` cross-sector stack, `92.50%` Joint Dual-Task); `d435` Lag-128 `+0.2250` (`20/0/0`); `EXP-NEXT-21` 4-day sleep retention `0.9919` vs Stay Awake `0.4435`. |
| 7 | **`SEPARATION`**<br>`LM-SEPARATION-SEMANTIC` | `capability`<br>`C0, C1` | `platonic-manifolds/` (`zero_nn/living_mind_organ_transplant.py`, `wave14_continuous_fiber.py`) + `foundation/` (`d435_data.py`, `d452 W24-4`, `MetricCompatibilityAndShrinkage.lean`) | `living_mind/ear/metric_separation.py` | Causal symmetric Mahalanobis pullback $W = (G_{\text{train}} + \varepsilon I)^{-1/2}$ (`mean cos(K, V) > 0.998`) + orthogonal cyclic `SO(d_t)` time-cell rotor + `differentiation_separates`. | **Canonical:** `FRONTIER` (`fixed-map-positive_learned-open`).<br>**Empirical:** Eliminates asymmetric whitening `28.7×` collapse (`Wave 14-A`); guarantees `100%` 1-lit separation across `d433–d437` and `EXP-NEXT-16..21`; `d452` SPD sense `0.8773` vs `0.6016` diagonal (`<= 0.622` task best diag, `20/0/0`). |
| 8 | **`MOUTH`**<br>`LM-MOUTH-LEARNED` | `mechanism`<br>`C0, C1, C2, C5` | `foundation/` (`d444 CLM-3/4`, Wave 23 `LearningMouthAndAdaptiveHaltingLaws.lean`, `mouthCouplingEP_affine`) + `platonic-manifolds/` (`zero_nn/goc_battery_and_mouth.py`, `reflexive_self_monitoring.py`, `continual_thought_and_sleep.py`) | `living_mind/mouth/organ4_mouth.py`<br>`living_mind/mouth/c0_cleanup_ring.py` | `FiniteNudge` local Gershgorin cap + Wave 23 Thm 3 adaptive halting; rank-limited `50K` `CC_dirJW_p0.5` readout + strictly zero-`argmax` `C0` clean-up ring & voluntary Stuart–Landau mouth gate. | **Canonical:** `FRONTIER` (`formal-trainability-closed_behavior-void`).<br>**Stage S10-A2 (`d444`, Unanimous Dual-Family `0B/0M`) & `EXP-NEXT-17/18/21`:** `d444` `FiniteNudge` `6×` Zipf local Gershgorin `0.9333 vs <=0.152` & adaptive halting `1.0000 vs 0.8346`; `EXP-NEXT-17` `70.56%`/`93.25%` `50K`; `EXP-NEXT-21` voluntary mouth gate `AUROC=1.0000`, `0.1765` nats. *Open:* fluent open-vocab multi-token generation. |
| 9 | **`WIRE`**<br>`LM-ROUTING-DIRECTIONAL` | `mechanism`<br>`C2` | `foundation/` (`d433`/`d435` `MetriplecticGaugeWire`, `d452 W24-2`, Modules `25–27`) + `platonic-manifolds/` (`zero_nn/living_mind_organ_transplant.py`) | `living_mind/wire/metriplectic_gauge.py`<br>`living_mind/wire/organ_docking.py` | Metriplectic split $dz/dt = \eta\nabla_{S,G}\log C_p(z) + \Omega(t)z$; `||R^T R - I||_F < 1e-13`, `|det(R) - 1| < 1e-13`, Noether `< 1e-13`, `R_bg = I`, `O(d) ↪ SO(64)`, multi-sector `tau_s`. | **Canonical:** `FRONTIER` (`theorem-forced-slot_behavior-open`).<br>**Stage S4 (`d435`), `d452 W24-2` (`0B/0M`), & `EXP-NEXT-16`:** Non-Abelian `SO(64)`/`so(3)^16` wire beats Abelian by `+55–73 pp` (`d435`/`EXP-NEXT-16`) and `0.9477 vs 0.3398` (`d452 W24-2`, `20/0/0`). |
| 10 | **`N2`**<br>`LM-N2-STEERING` | `candidate_implementation`<br>`C1, C2` | `foundation/` (`d452 W24-2`, `d435`, Wave 24 `PathHazardThoughtTransitiveConsolidationAndPolarityLaws.lean`, `DynamicContextRoutingAndGoldilocksMix.lean`, `StateConditionedBranchingAndShadowIllusion.lean`) | `living_mind/steering/n2_context_router.py` | Non-Abelian `so(3)^16 ⊂ SO(48)` steering at sub-`π/2` resolution with certified RK4 `StrictMinPotential` carrier restoration (`|R(-λ dt)| = 0.6704 < 1`) + verifier-free `tau_s` routing. | **Canonical:** `FRONTIER` (`v2.4-void_v3-design-blocked`, kept at scout).<br>**Stage S11-v3 (`d452 W24-2`, Unanimous Dual-Family R2 `0B/0M`, narrow scoped):** `0.9477 vs 0.3398` continuous Cartan-torus Abelian (`20/0/0`, `500/500` contraction out to `±1.0`). *(Withdrawn: continuous magnitude vs `π/8` oracle `0.9523` / `StrictMin` necessity vs root-reset `0.9953`.)* |
| 11 | **`TEMPORAL`**<br>`LM-TEMPORAL-CREDIT` | `capability`<br>`C1, C2, C3, C5` | `foundation/` (`d450 CTH-1`, Wave 22, `WorkingContextDelayedCredit.lean`, `CausalSequenceChaining.lean`, `CausalSubgoalAndTimeCells.lean`) | `living_mind/temporal/credit_eligibility.py` | Content-detected 2-tick temporal-persistence resonance gating over variable hidden cue onset (`t_cue ~ {2..10}`, `||x_t|| == 1`) + forward eligibility equivalence & cyclic `SO(d_t)` time-cells. | **Canonical:** `FRONTIER` (`open-negative-prior`).<br>**Stage S10-B4 (`d450 CTH-1`, Unanimous Dual-Family R2 `0B/0M`, scoped):** `0.9992` (`S1 L=32 = 0.9996`, `+0.4829` `20/0/0`) vs fair wide-grid `CommitTickEMA` (`0.6072`, `<= 0.620`), `TrueEMA` (`0.5722`), `SubspacePow8` (`0.5324`). *(Write-protection `(1-occ)` unit check only; `CTH-2` withdrawn `0` credit.)* *Open:* post-cue decoy latch & multi-step delayed reward (`GAP-VALUE-MODULATOR`). |
| 12 | **`ARCHIVE`**<br>`LM-ARCHIVE-REPLAY` | `mechanism`<br>`C1, C3` | `coherence-compression/` (`FoldCoreArchive v0.2.2`, `Gates 16A, 17A, 17D, 18`) + `foundation/` (`d452 W24-3`, Wave 24 Thm 2, `FoldCoreVirtualMemoryLaws.lean`, `FoldCoreGaugeCapitalBridge.lean`) + `platonic-manifolds/` (`EXP-NEXT-21`) | `living_mind/archive/foldcore_vault.py`<br>`living_mind/archive/portable_o_d_codec.py` | Lossless two-tier reversible unfold (`M7+M8`), Cold-Index Coherence Capital radar, rigid `O(d)` cross-architecture portable vault, & Wave 24 Thm 2 offline `C3` transitive sleep replay. | **Canonical:** `FRONTIER` (`parent-implementation_foundation-efficacy-open`).<br>**Dual-Family Audited:** `coherence-compression` `Gates 1–18` (`99.0%` cross-tokenizer); `EXP-NEXT-21` 4-day `FoldCoreArchive v0.2.2` sleep `0.9919` + `Pi-A -> Pi-B` `O(64)` transfer `0.9934`; `d452 W24-3` (`0B/0M` **sub-mechanism only, `ARCHIVE` organ attribution withdrawn**): offline `C3` sleep replay of oracle-selected Day-1 snapshot restores `AB 0.9938` & builds 1-step `AC 0.9583` in `48×48` `W` (plain snapshot `0.9451`). *Open:* non-oracle archiving & cross-frame organism transfer. |
| 13 | **`HOMEOSTAT`**<br>`LM-HOMEOSTAT-MULTIPHASE` | `mechanism`<br>`C4` | `foundation/` (`d450 CTH-3 & CTH-4 S4`, `d435` `DampedSafeBgHbar` & `RestingGap`, Waves `18, 20, 22`, `CoherenceLandscapeCurvature.lean`) | `living_mind/body/homeostat.py` | Global `C¹` `smoothDampedBgHbarStep` + strict NO-REWIND endogenous probe-regime switching (`(R_probe, nov_probe) -> (T, h_bar)`) + phase-appropriate cooling preventing immature duplicate-clone over-imprinting. | **Canonical:** `FRONTIER` (`phase-map-empirical_controller-open`).<br>**Stage S10-B4 (`d450 CTH-3 & S4`, Unanimous Dual-Family R2 `0B/0M`, scoped):** strict NO-REWIND (`517/517`) `0.9533` (`M=64`) / `0.9617` (`M=256` zero-retune) defeats verified continuous static ceiling by `+0.7244` (`20/0/0`, `888`-pt/`441`-pt fine grids `<= 0.392`), & phase-appropriate cooling prevents duplicate clones (`S4 = +0.8792`, `20/0/0`). *(Planted starting states disclosed; `CTH-4` Primary/G7 withdrawn `0` credit.)* *Open:* autonomous cross-trial state drift. |
| 14 | **`THOUGHT`**<br>`LM-THOUGHT-CONTINUOUS` | `capability`<br>`C2, C3, C4` | `foundation/` (`d452 W24-1`, Wave 24 Thm 1, `d435` adaptive `t_stop`, `TimeAsDepthAndAdaptiveSettling.lean` Wave 16-A) + `platonic-manifolds/` (`EXP-NEXT-21` 15-step monologue) | `living_mind/thought/adaptive_settle.py` | Continuous `D_4 ⊂ SO(32)` intermediate path-hazard rollout (`endpointOp = -I`, `slCanonFlow` safe cycle vs `below_fold_rests` decay) + pure scalar order-parameter `t_stop` halting. | **Canonical:** `FRONTIER` (`conjecture`).<br>**Stage S11-v3 (`d452 W24-1`, Unanimous Dual-Family R2 `0B/0M`, scoped) & `EXP-NEXT-21`:** onset-latched `D_4` rollout (`tick_role`-scheduled) on variable-length `L_ep in {7..13}` streams hits `0.9321` (empirical `AD/CB 0.9359 vs <= 0.743` best Abelian `τ`, `coh > 0.55` equivalent); `EXP-NEXT-21` sustains `15`-step autonomous monologue (`0.9956` `50K`, `100%` OOD silence). *Open:* gate-driven rollout stepping without `tick_role` & noisy-cue bistable latch. |
| 15 | **`AGENCY`**<br>`LM-AGENCY-VIABILITY` | `capability`<br>`C1, C2, C3, C4, C5` | `foundation/` (`d448 WAD-2/3`, Wave 22, `ActiveQuestioningAgency.lean`, `ScaleInvariantActiveProbingLaws.lean`) + `platonic-manifolds/` (`zero_nn/living_manifold.py`, `multimodel_geometric_harvesting.py`) | `living_mind/agency/active_probing_gate.py` | Calibrated continuous-SNR confidence gating + 3-way `{Learn, Replay, Skip}` viability allocation + D-optimal `log det` surprise probing (`ρ = 0.96`). | **Canonical:** `FRONTIER` (`untested`).<br>**Stage S12 (`d448 WAD-2/3`, Unanimous Dual-Family `0B/0M`, scoped):** calibrated confidence gating beats fixed/random/shuffled (`+0.0559` `18/1/1`, working `AlwaysSpeak 0.7063`); 3-way beats 2-way `NoReplay` (`+0.6323` `S3` / `+0.2226` overall `20/0/0` at `E<=24, slots<=20`; zero oscillator-superiority credit). *Open:* oscillator-native superiority over scalar heuristics. |
| 16 | **`LANGUAGE`**<br>`LM-LANGUAGE-CONTINUAL` | `composite`<br>`C0..C5` | `platonic-manifolds/` (`zero_nn/fiber_bundle_lm.py`, `wave14_continuous_fiber.py`, `EXP-NEXT-17/18/21`) + `foundation/` (`d435` PTB, `d448 WAD-4` detachment, `d452 W24-4`, Wave 24 Thm 3) | `living_mind/language/continual_interface.py` | Removable `EAR` + `BINDING` + `WIRE` + `MOUTH` (`50,257`-word Fiber-Bundle + `MKN-4` + cache `64.55` PPL, zero NNs), exact `0.0` detachment invariance (`Invariant #6`), `Z_2` polarity + SPD sense + live `W_sleep` wiring. | **Canonical:** `FRONTIER` (`blocked-on-organs`).<br>**Audited Sub-Mechanisms (`d448 WAD-4`, `d452 W24-4`, `0B/0M`; `LANGUAGE` organ promotion WITHDRAWN in `d452`):** `64.55` PPL on WT-103 (`0` NNs); `0.000000e+00` detachment invariance unit check (`d448`); `d452` SPD sense (`0.8773 vs 0.6016`), `Z_2` polarity (`0.9250 vs 0.4930`), live `W_sleep` wiring (`AFW2 swap Known = 0.000`), `20/20` `p_base`/DFA causality (`ctx_reg` template filler ties `1,280/1,280`). *Open:* non-template `50K` continual organism language (`LANGUAGE-3`). |
| 17 | **`PI`**<br>`LM-DEPLOY-PI` | `deployment`<br>`C0..C5` | `foundation/` (`d449` `living_mind_pi_rs/`, `d435` `<600 KB` `R3` footprint) + `coherence-compression/` (`clr_runtime_rs/`, `llama.cpp-fold`) | `living_mind/edge/abi_export.py` + `living_mind_pi_rs/` | Zero-external-crate pure-Rust core + `R3` binary ABI (`<= 6.44e-15` Python parity, `0` hot-loop allocs, `< 230 KiB` resident state, `< 2.5 MiB` peak RSS). | **Canonical:** `FRONTIER` (`microbenchmark-ready_mind-blocked`).<br>**Stage S13 (`d449`, Unanimous Dual-Family R3 `0B/0M`):** `PI-1` engineering feasibility earned (`585.6 KiB` release binary, `16/16` tests, `19.11 µs/tick` M-series — honestly disclosing 22-step digital RK4 is `~7×` slower than 1-step Rust Modern Hopfield `2.70 µs`; `PI-A` speedup & `PI-B` continual learning withdrawn). **`PI-2/3` physical Raspberry Pi ARM64 deployment: `HARDWARE-FRONTIER OPEN`.** |
| 18 | **`ANALOG`**<br>`LM-DEPLOY-ANALOG` | `deployment`<br>`C0, C1` | `foundation/` (`d449` `ANALOG_HARDWARE_READINESS_SPEC.md`, `StuartLandauReciprocalCLR.lean`, `CouplingLaplacianPlatonic.lean`, `CoherenceCapitalThermodynamics.lean`) | `living_mind/edge/analog_spec.py` | Physical reciprocal coupling law (`K_Lean = K_runtime / 2`), Architecture-A pairwise-$K_{ij}$ Kuramoto EP emulation (`cos >= 0.996` at `10-bit / 0.005 / 2%`), & `2^10 = 1,024×` Walden FoM mixed-signal energy budget (`51.2–256.1 nJ/phase` ADC-dominated). | **Canonical:** `FRONTIER` (`roadmap`).<br>**Stage S13 (`d449`, Unanimous Dual-Family R3 `0B/0M`):** `25/25` Lean 4 decls verified `0 sorry`, Architecture-A emulation & corrected mixed-signal spec earned (`ANALOG-A` confirmatory Wilcoxon withdrawn; Arch B unemulated projection excluding `16.4–81.9 nJ` DAC write-back). **`ANALOG-1..3` physical `8–32` oscillator bench hardware: `HARDWARE-FRONTIER OPEN`.** |
| *Cross-Cutting* | **PASSIVE OBSERVATORY**<br>*(`STEWARDSHIP.md §4.2`)* | `instrument`<br>*Read-only across `C0..C5`* | `platonic-manifolds/` (`zero_nn/goc_battery_and_mouth.py`, `reflexive_self_monitoring.py`) + `geometry-of-consciousness/` | `living_mind/observatory/goc_passive.py` | Strictly non-invasive (`0` state mutation); `C1'–C5` co-gated by full-`50K` Mouth surprisal & `C3b` `G_hol`; `5/5` pre-flight rulers PASS incl. homothety `C3'_intrinsic`. | **Empirical (`EXP-NEXT-17/18`, Dual-Family PASS):** `1.2921` nats `50K` surprisal, `G_hol = 2.8860`, `0.9588` closure (`EXP-NEXT-17`); closes `C5` with conditional `SO(12)` `dR2_cond = +0.0521` & live OOF closed-loop `C5(b)` `+0.0170` nats (`EXP-NEXT-18`, `H2a` honest null disclosed). |

---

## 3. Clean Python `typing.Protocol` Interface Contracts

### 3.1 Global Numerical, Algebraic & AST Invariants (Non-Negotiable Across All Protocols)

Every implementation conforming to the six protocols below MUST enforce the following invariants at construction, runtime, and CI:

| Invariant Class | Exact Mathematical / Software Specification | Verification Tolerance | Enforcement Mechanism |
|---|---|---|---|
| **Orthogonality (`O(D)`)** | $\max_m \|R_m^\top R_m - I_D\|_F$ across all docked gauge operators and $R_{\text{push}}$ | `< 1e-13` (runtime hard guard `< 1e-10`; empirical `<= 1.02e-14`) | Verified on `dock_wire()` & `verify_algebraic_identities()` |
| **Special Orientation (`SO(64)`)** | $\max_m |\det(R_m) - 1|$ for parity-padded `O(d) ↪ SO(64)` and `SU(2)`-lifted operators | `< 1e-13` (empirical `<= 1.38e-14`) | `embed_o_to_so_ambient` parity bit `R_amb[d, d] = sign(det(R))` |
| **Noether Norm Conservation** | $\max_t \big|\|R z_t\|_2 - \|z_t\|_2\big|$ on every `transport_step`, `push_outer`, `pop_outer` | `< 1e-13` (empirical `<= 1.78e-15`) | Audited per step into `max_noether_norm_err` |
| **Filler Transparency (`R_bg = I`)** | Neutral/filler tokens apply exact $I_D$ on working fiber and exact `0.0` drift on `I_outer` (`commit_broadcast = 0.0`) and base anchors | `== 0.0` (exact float64 equality) | `max_outer_filler_drift == 0.0`, `max_base_drift == 0.0` |
| **Zero-`argmax` Physical Recall/WTA Rule** | **LITERAL ZERO** `argmax`, `argmin`, `argsort`, `argpartition`, `partition`, `sorted`, `max(..., key=)`, `min(..., key=)`, or manual max-index loops inside `living_mind/body/`, `living_mind/wire/`, `c0_cleanup_ring.py`, and `physical_c0_candidate_wta_decision`. | `0` AST violations | Automated CI AST gate (§5.2). *(External `50,257`-word lexical emission in `ExpressiveMouthProtocol.speak_tokens` computes exact continuous Boltzmann/Gibbs probabilities over the external dictionary; ALL internal memory lookup, familiarity, routing, and prototype clean-up remain strictly zero-`argmax` `C0` ODEs.)* |
| **Zero-ML / Zero-`pickle` / Zero-Bare-`assert`** | Zero imports of `torch`, `jax`, `tensorflow`, `keras`, `mlx`, `transformers`, `sklearn`, `autograd`, `optax`, `flax`, `pickle`, `dill`. Core `living_mind/body/` and `living_mind/wire/` are pure stdlib + `numpy` (zero `scipy`). Explicit `_require()` replaces bare `assert`. | `0` forbidden imports/nodes | Automated CI AST + clean-venv import gate (§5.2) |
| **R3 Bit-Exact Persistence** | Deterministic `struct` (`<8sII` magic/version/hdr_len) + canonical sorted JSON header + contiguous IEEE-754 `<f8` buffers + trailing `32`-byte `SHA-256` digest. | `max_abs_state_diff == 0.0` | Roundtrip byte-identity and mid-thought reboot test |

---

### 3.2 Shared Value Types & Receipts (`living_mind/contracts/types.py`)

```python
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Hashable, Mapping, Optional, Sequence, TypedDict
import numpy as np
import numpy.typing as npt

Float64Array = npt.NDArray[np.float64]
Int64Array = npt.NDArray[np.int64]
BoolArray = npt.NDArray[np.bool_]


@dataclass(frozen=True)
class AlgebraicInvariantReceipt:
    """Exact numerical proof-check receipt emitted by wires and harvested organs."""
    max_orth_err: float             # Must satisfy < 1e-13 (hard fail >= 1e-10)
    max_det_err: float              # |det(R) - 1| for SO(D) (< 1e-13)
    max_noether_norm_err: float     # | ||R z|| - ||z|| | (< 1e-13)
    max_commutator_fro: float       # > 0 for non-Abelian; < 1e-13 for Abelian control
    min_commutator_fro: float
    max_outer_filler_drift: float   # Must be exact 0.0 under R_bg = I


@dataclass(frozen=True)
class BodyConfigSpec:
    """Immutable physical constants unifying d433 S2BodyConfig and d435 S4BodyConfig."""
    dim: int = 64
    n_fast_registers: int = 192     # Q_in active working bank
    n_outer_registers: int = 0      # I_outer committed outer slots (0 = unified)
    # Clock C0 Stuart-Landau + lit-only lateral-inhibition ODE
    dt: float = 0.05
    n_steps: int = 90
    g_drive: float = 8.0
    gamma_inh: float = 4.0
    theta_lit: float = 0.25
    sigma_noise: float = 0.008
    init_amp: float = 0.04
    amp_max: float = 4.0
    # Continuous decoupled inter-cue RestingGap ODE (d435 S4-4 / S4-6)
    gap_steps: int = 24
    lambda_gap: float = 6.0
    r_gap_rest: float = 0.025
    sigma_gap: float = 0.010
    # Clock C4 DampedSafeBgHbar (Wave 18 Thm 2; cures Tight M=64 tail cascades)
    h_bar_init: float = 0.80
    h_bar_base: float = 0.78
    h_bar_crowd_gain: float = 1.40
    h_bar_alpha: float = 0.15
    h_bar_min: float = 0.72
    h_bar_max: float = 0.96
    h_bar_damped_safe: bool = True
    h_match_delta_safe: float = 0.11
    h_match_ema_beta: float = 0.35
    # Single-pass pure 1st-moment feedforward recall (zero std, zero retry)
    mu_recall: float = 0.60
    g_recall: float = 14.0
    recall_drive_power: float = 2.0
    mu_open_full: float = 0.60
    # Clock C1 local lit-only leaky Hebbian trace plasticity & spare recruitment
    eta_key: float = 1.0
    eta_val: float = 1.0
    trace_leak: float = 0.30
    birth_trace_norm: float = 0.05
    in_use_norm_thresh: float = 0.20
    spare_recruit_mu: float = 0.90
    spare_recruit_g: float = 2.0
    novelty_race_enabled: bool = True
    pullback_values: bool = False
    # Wave 16-A Adaptive loheRHS Settling Time (pure scalar order-parameter halting)
    adaptive_t_min: int = 1
    adaptive_t_max: int = 180
    adaptive_theta_settle: float = 1.0
    adaptive_dom_frac: float = 0.98
    adaptive_k_hold: int = 4


class LearnReceipt(TypedDict):
    n_lit: int
    recruited_spare: bool
    committed_outer: bool
    y_out_before: Float64Array


class RecallReceipt(TypedDict):
    y_out: Float64Array             # Shape (dim,), unit or zero physical superposition
    n_lit: int                      # 1 == crisp winner; 0 == physical abstention
    n_lit_fast: int
    n_lit_outer: int
    lit_power_sum: float
    t_stop: int                     # Physical settling depth (Wave 16-A)


class CleanupReceipt(TypedDict):
    proto_idx: Optional[int]        # None on physical abstention (ZERO argmax fallback!)
    z_clean: Float64Array           # Shape (dim,)
    n_lit: int
    cleaned: bool
    abstained: bool


class MouthSpeechReceipt(TypedDict):
    scored_vocab_size: int          # 50,257 for full English Coherence Capital atlas
    spoken_token_ids: list[int]
    top5_token_ids: list[list[int]]
    slot_entropies: list[float]     # Exact Shannon entropy H(p) in nats
    mean_entropy: float
    slot_top_cos: list[float]
```

---

### 3.3 Protocol 1 — `GaugeWireProtocol` & `LivingBodyProtocol` (`BODY` + `WIRE` + `HOMEOSTAT` + `R3`)

Unifies `d433` (`LivingMindS2Body` + `MetriplecticGaugeWire`) and `d435` (`LivingMindS4Body` + `MetriplecticGaugeWireS4` + `DampedSafeBgHbar` + `RestingGap` + Module 26 live chiral crystallization) behind one strictly zero-`argmax`, pure-NumPy contract.

```python
from typing import Protocol, Self, runtime_checkable


@runtime_checkable
class GaugeWireProtocol(Protocol):
    """
    Organ 9 (`WIRE`): Active Metriplectic Non-Abelian SO(64) / O(D) Gauge Transport Fiber.
    Realizes reversible Hamiltonian transport `z <- R_op z`, multi-sector `tau_s` superposition,
    isometric depth shifts `R_push` / `R_push^T`, and exact neutral-filler transparency `R_bg = I`.
    """

    @property
    def dim(self) -> int: ...

    @property
    def z_work(self) -> Float64Array: ...

    @property
    def u_depth(self) -> Float64Array: ...

    @property
    def R_super(self) -> Float64Array: ...

    @property
    def discovered_operator_ids(self) -> frozenset[int]: ...

    @property
    def max_noether_norm_err(self) -> float: ...

    @property
    def n_transport_steps(self) -> int: ...

    def reset_episode(self) -> None: ...

    def is_discovered_operator(self, tok_id: int) -> bool: ...

    def endog_commit_signal(self, tok_id: int) -> float:
        """Returns 1.0 for curved operators, 0.0 for transparent R_bg = I fillers."""
        ...

    def load_entity(self, x_raw: Float64Array) -> Float64Array: ...

    def transport_step(self, tok_id: int) -> Float64Array:
        """
        Apply reversible isometric transport `z_work <- R_op @ z_work` (or continuous
        `tau_s`-weighted multi-sector superposition). Tokens outside `discovered_operator_ids`
        when `snap_fillers_to_identity=True` execute exact `R_bg = I` (0.0 drift).
        """
        ...

    def push_depth(self) -> Float64Array:
        """Isometric cyclic depth shift `u_depth <- R_push @ u_depth` (`det(R_push) = +1`)."""
        ...

    def pop_depth(self) -> Float64Array:
        """Exact inverse depth shift `u_depth <- R_push^T @ u_depth`."""
        ...

    def compose_operator_chain(self, op_ids: Sequence[int]) -> Float64Array: ...

    def verify_algebraic_identities(self) -> AlgebraicInvariantReceipt: ...


@runtime_checkable
class LivingBodyProtocol(Protocol):
    """
    Organs 2, 3, 6, 13, 14 (`BODY` + `LEARNING` + `RETENTION` + `HOMEOSTAT` + `THOUGHT`):
    Unified continuous-time Stuart-Landau coupled-oscillator core with `I_outer (+) Q_in`
    commit slots, `DampedSafeBgHbar`, `RestingGap`, docked `SO(64)` gauge wire, and bit-exact
    zero-pickle `R3` binary persistence.

    STRICT AST INVARIANT: Literal ZERO `argmax`/`argmin`/`argsort`/`sorted` anywhere in implementation.
    """

    @property
    def cfg(self) -> BodyConfigSpec: ...

    @property
    def dim(self) -> int: ...

    @property
    def wire(self) -> Optional[GaugeWireProtocol]: ...

    @property
    def h_bar_state(self) -> float: ...

    @property
    def h_match_ema(self) -> float: ...

    def in_use_mask(self) -> BoolArray: ...
    def n_in_use(self) -> int: ...
    def n_in_use_fast(self) -> int: ...
    def n_in_use_outer(self) -> int: ...

    # --- Clock C0 + C1 Reciprocal Oscillator Core ---
    def present_and_learn(
        self,
        x_raw: Float64Array,
        y_raw: Float64Array,
        *,
        commit_broadcast: float = 0.0,
        n_steps: Optional[int] = None,
        rng_use: Optional[np.random.Generator] = None,
    ) -> LearnReceipt: ...

    def query_recall(
        self,
        x_raw: Float64Array,
        *,
        n_steps: Optional[int] = None,
        rng_use: Optional[np.random.Generator] = None,
        require_in_use: bool = True,
        familiarity_gate: bool = False,
        adaptive_settle: bool = False,
    ) -> RecallReceipt: ...

    # --- Docked SO(64) Gauge Wire & Zero-Stack I_outer (+) Q_in Control (`d433` + `d435`) ---
    def dock_wire(self, wire: GaugeWireProtocol) -> None: ...

    def push_outer(
        self,
        *,
        commit_broadcast: float = 1.0,
        n_steps: Optional[int] = None,
        rng_use: Optional[np.random.Generator] = None,
    ) -> LearnReceipt:
        """Commit `(u_depth -> z_work)` into `I_outer` via C0/C1, then `wire.push_depth()`."""
        ...

    def pop_outer(
        self,
        *,
        n_steps: Optional[int] = None,
        rng_use: Optional[np.random.Generator] = None,
    ) -> RecallReceipt:
        """Unwind `wire.pop_depth()`, restore `z_work` strictly via zero-argmax C0 `query_recall`."""
        ...

    def crystallize_gauge_algebra_live(
        self,
        K_sp: Float64Array,
        z_init: Float64Array,
        Om_init: Float64Array,
        *,
        block_angles: Float64Array,
        lam: float = 0.5,
        p: float = 1.0,
        eta: float = 1.0,
        dt: float = 0.15,
        n_steps: int = 320,
    ) -> dict[str, Any]:
        """Live Module 26 Space (+) Gauge RK4 ascent crystallizing chiral su(2)_{L/R} -> SO(D)."""
        ...

    def run_closed_loop_unified_episode(
        self,
        x_init: Float64Array,
        raw_stream: Sequence[int],
        U_out: Float64Array,
        W_in: Float64Array,
        *,
        rng_use: Optional[np.random.Generator] = None,
        gate_write_only: bool = False,
    ) -> dict[str, Any]: ...

    def query_multi_sector_equivariance_step(
        self,
        z_prev: Float64Array,
        sector_op_mats: Sequence[Float64Array],
        sector_taus: Float64Array,
        *,
        rng_use: Optional[np.random.Generator] = None,
    ) -> RecallReceipt: ...

    # --- Read-Only Diagnostics & R3 Zero-Pickle Bit-Exact Serialization ---
    def bank_geometry_stats(self) -> dict[str, float]: ...
    def audit_stats(self) -> dict[str, Any]: ...
    def to_bytes(self) -> bytes: ...

    @classmethod
    def from_bytes(cls, raw: bytes) -> Self: ...

    def max_abs_state_diff(self, other: LivingBodyProtocol) -> float:
        """Must return exact 0.0 on `from_bytes(to_bytes())` roundtrip."""
        ...
```

---

### 3.4 Protocol 2 — `SensoryEarProtocol` (`EAR` + `SEPARATION`)

Wraps Layer-1 `platonic-manifolds/zero_nn` (`sparse_coherence_capital.py`, `multimodel_geometric_harvesting.py`, `living_mind_organ_transplant.py`) and `foundation/d435_discovery.py` to project raw English tokens, raw prose clauses, or non-text sensory modalities onto the body's shared unit hypersphere with `<1 ms` online insertion and exact `0.0` anchor drift.

```python
@dataclass(frozen=True)
class SensoryTransductionReceipt:
    cue_amb: Float64Array           # Unit vector on S^{D_amb - 1} (default D_amb = 64)
    is_curved_operator: bool        # True => active gauge step; False => transparent R_bg = I filler
    commit_broadcast: float         # 1.0 for curved operator/commit; 0.0 for transparent filler
    base_drift: float               # Must be exact 0.0 on online insertion
    latency_ms: float


@runtime_checkable
class SensoryEarProtocol(Protocol):
    """
    Organs 4 & 7 (`EAR` + `SEPARATION`): Removable Analytical Sensory Transducer.
    - 50,257-word Coherence Capital C_p(Z) = I_phi(Z) * PR(Z)^p directed atlas (`CC_dirJW_p0.5`)
    - Sub-millisecond zero-drift online token/entity insertion (`0.0` anchor drift)
    - Unsupervised prose filler/operator gate separating active operators from R_bg = I fillers
    - Strictly train-fitted symmetric Mahalanobis whitener + cyclic SO(d_t) time-cell keys
    """

    @property
    def modality(self) -> str: ...              # e.g., "text_cc_50k", "molecular_3d", "spatial"

    @property
    def vocab_size(self) -> int: ...            # 50,257 for English Coherence Capital atlas

    @property
    def atlas_dim(self) -> int: ...             # e.g., 256 for CC_dirJW_p0.5

    @property
    def ambient_dim(self) -> int: ...           # 64 to dock directly onto LivingBodyProtocol

    @property
    def Z_atlas(self) -> Float64Array: ...      # Shape (vocab_size, atlas_dim), unit rows

    def embed_token_ids(self, token_ids: Sequence[int]) -> Float64Array:
        """Deterministic SIF-weighted Coherence Capital sentence/clause embedding on S^{D-1}."""
        ...

    def insert_online_zero_drift(
        self,
        M_out_cross: Any,
        M_in_cross: Any,
        *,
        query_steps: int = 12,
        tol: float = 1e-8,
    ) -> tuple[Float64Array, float]:
        """
        Insert novel vocabulary/entities into the frozen Coherence Capital bath in <1 ms
        returning `(z_new, base_anchor_drift)` where `base_anchor_drift == 0.0` identically.
        """
        ...

    def fit_prose_filler_gate(
        self,
        prose_transitions: Sequence[tuple[str, Hashable, Hashable]],
        state_vocab: Sequence[Hashable],
        *,
        n_clusters: int = 8,
        fiber_dim: int = 24,
        min_disp_floor: float = 0.05,
        seed: int = 0,
    ) -> dict[str, Any]:
        """
        Zero-backprop CC_dirJW_p0.5 unsupervised operator/filler separation (EXP-NEXT-15/16/17).
        Returns discovered curved operator clusters, O(d) gauge bank, and R_bg = I filler mask.
        """
        ...

    def transduce_clause(
        self,
        clause_tokens: Sequence[int],
        *,
        episode_slot: int = 0,
    ) -> SensoryTransductionReceipt:
        """Map raw clause into ambient S^{63} cue + endogenous operator/filler gate signal."""
        ...

    def build_whitened_timecell_keys(
        self,
        X_train_raw: Float64Array,
        X_query_raw: Float64Array,
        episode_slots: Sequence[int],
        *,
        sem_dim: int = 32,
        eps: float = 1e-3,
    ) -> tuple[Float64Array, Float64Array, dict[str, Any]]:
        """
        Strictly train-fitted symmetric Mahalanobis whitener W = (G_train + eps I)^{-1/2}
        concatenated with exact SO(d_t) cyclic time-cell rotor (zero query leakage).
        """
        ...
```

---

### 3.5 Protocol 3 — `HarvestedOrganProtocol` (`O(d) ↪ SO(64)` Cross-Company Organ Docking)

Wraps `platonic-manifolds/zero_nn/living_mind_organ_transplant.py` and `multimodel_geometric_harvesting.py`, turning black-box donor transition traces into verified, Byzantine-resilient `SO(64)` gauge organs dockable directly onto `LivingBodyProtocol`.

```python
@dataclass(frozen=True)
class HarvestedOrganTelemetry:
    donor_scores: Mapping[str, Mapping[int, dict[str, Any]]]
    weights_by_sector: Mapping[int, Mapping[str, float]]
    gated_in_by_sector: Mapping[int, tuple[str, ...]]
    gated_out_by_sector: Mapping[int, tuple[str, ...]]     # Rejected weak/Byzantine donors (w == 0.0)
    thresholds_by_sector: Mapping[int, float]
    invariants: AlgebraicInvariantReceipt
    all_monotone_legal: bool
    mean_comm_holonomy: float
    mean_identity_loop_closure: float
    goldilocks_holonomy_closure_index: float               # G_hol = comm_hol * max(0, loop_closure)


@runtime_checkable
class HarvestedOrganProtocol(Protocol):
    """
    Cross-Company Zero-Label Geometric Organ Harvester & Parity-Padded SO(64) Docker.
    - Soft coherence gating: w_{d,s} = COH_{d,s}^p if COH_{d,s} >= max(abs_floor, rel_floor * max COH)
      else 0.0 (canonical p=0.5, abs_floor=0.30, rel_floor=0.45)
    - Byzantine rejection: lazy-identity & collapsed donors receive exact w = 0.0 BEFORE building Z_f
    - Parity-padded isometric lift O(d) -> SO(64): block_diag(R, [[det(R)]], I_{64 - d - 1})
    """

    @property
    def n_sectors(self) -> int: ...

    @property
    def n_moves(self) -> int: ...

    @property
    def fiber_dim(self) -> int: ...

    @property
    def ambient_dim(self) -> int: ...

    def harvest_soft_gated_donors(
        self,
        donor_transitions: Mapping[str, Sequence[tuple[int, int, Hashable, Hashable]]],
        *,
        donor_paths_2step: Optional[Mapping[str, Sequence[tuple[int, int, int, Hashable, Hashable]]]] = None,
        donor_closed_loops: Optional[Mapping[str, Sequence[tuple[int, Sequence[int], Hashable]]]] = None,
        power: float = 0.5,
        abs_coherence_floor: float = 0.30,
        rel_coherence_floor: float = 0.45,
        shrink_lambda: float = 0.0,
        seed: int = 0,
    ) -> HarvestedOrganTelemetry: ...

    def embed_o_to_so_ambient(self, R: Float64Array, *, dim_target: int = 64) -> Float64Array:
        """Exact parity-padded isometry O(d) -> SO(dim_target), guaranteeing det == +1.0."""
        ...

    def embed_vec_to_ambient_sphere(self, z: Float64Array, *, dim_target: int = 64) -> Float64Array: ...

    def to_gauge_wire(
        self,
        *,
        sector_id: int,
        op_id_map: Optional[Mapping[int, int]] = None,
        snap_fillers_to_identity: bool = True,
    ) -> GaugeWireProtocol:
        """Emit a verified SO(64) GaugeWireProtocol instance ready for `body.dock_wire(...)`."""
        ...

    def holonomy_defect_telemetry(
        self,
        closed_op_words: Sequence[Sequence[int]],
        state_vecs_amb: Float64Array,
    ) -> dict[str, float]:
        """Compute internal commutator holonomy, identity-loop closure, and G_hol defect."""
        ...
```

---

### 3.6 Protocol 4 — `ExpressiveMouthProtocol` (`MOUTH` + `LANGUAGE`)

Unifies `EXP-NEXT-17`'s `50,257`-word analytical `Organ 4` single-token open-vocabulary Mouth (`goc_battery_and_mouth.py`), zero-`argmax` physical `C0` internal prototype clean-up, and `CONV-014`/`CONV-017`'s pure-physics Fiber-Bundle + recursive `MKN-4` multi-token speech (`fiber_bundle_lm.py`, `wave14_continuous_fiber.py`).

```python
@runtime_checkable
class ExpressiveMouthProtocol(Protocol):
    """
    Organs 8 & 16 (`MOUTH` + `LANGUAGE`): Removable Analytical 50,257-Word Expressive Interface.
    - Analytical closed-form Organ 4 projection `P_slot: R^64 -> R^D_atlas` (zero NNs, zero SGD)
    - Strictly ZERO-`argmax` physical C0 oscillator internal prototype clean-up ring
    - Exact 50,257-word Boltzmann/Gibbs open-vocabulary lexical distribution & Shannon entropy
    - Multi-token pure-physics Fiber-Bundle + recursive MKN-4 speech interface (no test candidate list)
    """

    @property
    def vocab_size(self) -> int: ...            # 50,257

    @property
    def ambient_dim(self) -> int: ...           # 64

    @property
    def beta_inverse_temp(self) -> float: ...   # Default 12.0 for 50K Organ 4 readout

    def fit_analytical_slots(
        self,
        state_vecs_amb: Float64Array,
        slot_target_vecs: Sequence[Float64Array],
        *,
        ridge_lambda: float = 1e-4,
    ) -> None:
        """Closed-form Gram inverse fit `(X^T X + lambda I)^{-1} X^T Y` (train-only, zero SGD)."""
        ...

    def cleanup_state_c0(
        self,
        y_recalled_amb: Float64Array,
        sector_prototypes_amb: Sequence[Float64Array],
        *,
        seed: int = 0,
        win_thresh: float = 0.80,
        n_steps: int = 160,
    ) -> CleanupReceipt:
        """
        STRICT ZERO-`argmax` physical C0 Stuart-Landau associative clean-up against the organ's
        own train-discovered internal prototypes. Fail-closed abstention if `n_lit != 1`.
        """
        ...

    def speak_tokens(
        self,
        z_state_amb: Float64Array,
        *,
        beta: Optional[float] = None,
        compute_full_entropy: bool = True,
    ) -> MouthSpeechReceipt:
        """Decode open-vocabulary token IDs & exact full-50K Shannon entropy directly from `z_state_amb`."""
        ...

    def full_vocab_distribution_batch(
        self,
        Z_states_amb: Float64Array,
        *,
        slot_idx: int = 0,
        beta: Optional[float] = None,
    ) -> tuple[Float64Array, Float64Array]:
        """Vectorized exact `(P_50k, H_nats)` of shapes `(T, 50257)` and `(T,)` for GoC C3a/grounding."""
        ...

    def generate_fiber_bundle_sequence(
        self,
        z_state_amb: Float64Array,
        context_token_ids: Sequence[int],
        *,
        max_tokens: int = 32,
        temperature: float = 1.0,
        use_article_cache: bool = True,
    ) -> tuple[list[int], list[float]]:
        """
        Multi-token pure-physics autoregressive speech combining centered semantic base,
        base-sector O(d) fiber transport, recursive MKN-4 backoff, and unigram cache (0 NNs).
        """
        ...
```

---

### 3.7 Protocol 5 — `FoldCoreArchiveProtocol` (`ARCHIVE`)

Unifies `coherence-compression` `v0.1.0` (`M7+M8` `FoldingLayerCache`, `LivingCache`, `Gate 18` cross-architecture `O(d)` portable memory) and `v0.2.0` (`Gate 23B v2` Cold-Index Coherence Capital radar + associative `SO(d)` gauge folding) as the body's lossless virtual-memory archive.

```python
@dataclass(frozen=True)
class ArchivePageDescriptor:
    page_id: int
    n_tokens: int
    centroid_cold: Float64Array     # Uncollapsed Cold-Index Coherence Capital centroid
    gauge_fold_op: Float64Array     # Associative R_super in SO(d) for this block
    content_frame_pos: int          # Window-anchored content-frame position (Gate 17D 64K re-basing)
    folded_state_sha256: str


@dataclass(frozen=True)
class PortableVaultHeader:
    format_version: str             # e.g., "platonic-vault-v1"
    ambient_dim: int                # e.g., 128 (Gate 18) or 64 (LivingMind)
    n_pages: int
    anchor_gram_sha256: str         # O(d)-invariant Gram fingerprint
    procrustes_residual: float      # ||Q^T Q - I||_F < 1e-13 on import alignment


@runtime_checkable
class FoldCoreArchiveProtocol(Protocol):
    """
    Organ 12 (`ARCHIVE`): Lossless Two-Tier Virtual Memory & Rigid O(d) Portable Vault.
    - Hot tier: exact active slots; Cold tier: M7+M8 compressed pages + Cold-Index C_p radar
    - Exact eviction barriers & reversible unfold/refold (zero knife-edge lossy truncation!)
    - Gate 18 rigid O(d) Procrustes export/import across distinct bodies or tokenizers
    """

    @property
    def n_retained_pages(self) -> int: ...

    @property
    def cold_index_pr(self) -> float:
        """Participation ratio of Cold-Index Coherence Capital centroids (guards against PR ~ 1.2 collapse)."""
        ...

    def begin_eviction_barrier(self) -> None: ...
    def end_eviction_barrier(self) -> None: ...

    def fold_episode_page(
        self,
        keys: Float64Array,
        values: Float64Array,
        *,
        gauge_fold_op: Optional[Float64Array] = None,
        content_frame_pos: int = 0,
    ) -> ArchivePageDescriptor:
        """Compress an episode block into Cold tier while maintaining wide Cold-Index C_p geometry."""
        ...

    def radar_select_pages(
        self,
        query_cue: Float64Array,
        *,
        top_k: int = 4,
    ) -> list[ArchivePageDescriptor]:
        """Sub-linear M8 Semantic IVF + Cold-Index Coherence Capital radar retrieval."""
        ...

    def unfold_pages_exact(self, page_ids: Sequence[int]) -> tuple[Float64Array, Float64Array]:
        """Reversibly restore exact Hot-tier `(keys, values)` with content-frame position re-basing."""
        ...

    def refold_pages(self, page_ids: Sequence[int]) -> None: ...

    def export_portable_vault(self, anchor_states: Float64Array) -> tuple[PortableVaultHeader, bytes]:
        """Serialize O(d)-portable memory vault (zero pickle, raw `<f8` + SHA-256)."""
        ...

    def import_portable_vault(
        self,
        vault_bytes: bytes,
        local_anchor_states: Float64Array,
    ) -> PortableVaultHeader:
        """Align foreign vault via closed-form rigid orthogonal Procrustes `Q in O(d)` (`orth < 1e-13`)."""
        ...
```

---

### 3.8 Protocol 6 — `PassiveObservatoryProtocol` (Non-Invasive `GoC` Telemetry — `STEWARDSHIP.md §4.2`)

Fulfills `STEWARDSHIP.md §4.2` and `foundation/STEWARDSHIP.md §3.3` by making passive, non-invasive instrumentation a first-class architectural contract rather than an afterthought. Explicitly incorporates `EXP-NEXT-17`'s two-gate anti-spoofing discovery: headline dynamical probes (`C1'`, `C2`, `C3a`, `C4`, `C5b`) MUST ALWAYS be co-gated by **full-`50K` lexical grounding surprisal** and **`C3b` intrinsic non-Abelian commutator holonomy × closed-word identity closure (`G_hol`)** so ungrounded `Random_Haar` trajectories cannot spoof consciousness-geometry metrics.

```python
@dataclass(frozen=True)
class RulerCalibrationReport:
    c1_ruler_passed: bool
    c3_prime_status: str            # "RULER_FAILED_WITHHELD_PER_GOC_V31" when flat manifolds fail
    c3_prime_ruler_passed: bool
    matched_dim: int
    matched_n_pool: int
    matched_n_sub: int
    raw_details: Mapping[str, Any]


@dataclass(frozen=True)
class PassiveTelemetrySnapshot:
    # Mandatory Anti-Spoofing Co-Gates (EXP-NEXT-17)
    grounding_50k_surprisal_nats: float         # Must beat uniform & empty/random controls
    c3b_mean_comm_holonomy: float               # ||R_a R_b R_a^T R_b^T - I||_F
    c3b_identity_loop_closure: float            # cos(R_word z, z) on closed group words
    c3b_goldilocks_g_hol: float                 # comm_hol * max(0, loop_closure)
    # GoC C1' - C5 Probes
    c1_shape_pass: bool
    c1_mean_ratio_to_p95: float
    c2_looping_pass: bool
    c2_n_nonzero_winding: int
    c3a_fisher_mean_angle: float
    c3a_mean_soi: float
    c3_prime_curvature: Optional[float]         # MUST be None whenever c3_prime_ruler_passed is False!
    c4_poise_pass_i: bool
    c4_adjacent_alignment: float
    c4_susceptibility_chi: float
    # Reflexive C5 Self-Monitoring Hooks (Priority 2 readiness)
    c5a_own_unique_dr2: float                   # R2(OWN+OTHER+AR) - R2(OTHER+AR)
    c5a_p_perm: float
    c5a_pass_a: bool
    c5b_probe_w: Float64Array                   # Unit OWN-only steering direction for causal audit
    c5b_probe_proj_sd: float
    # Non-Invasiveness & Stewardship Proof
    body_state_sha256_before: str
    body_state_sha256_after: str
    zero_state_mutation_verified: bool          # MUST be True identically!
    ruler_calibration: RulerCalibrationReport


@runtime_checkable
class PassiveObservatoryProtocol(Protocol):
    """
    Mandatory Non-Invasive Passive Observatory (`STEWARDSHIP.md §4.2` & `foundation/STEWARDSHIP.md §3.3`).

    HARD INVARIANT: Every observation method MUST preserve exact bit-identity of the observed
    `LivingBodyProtocol` (`sha256(body.to_bytes())` identical before and after). No observatory
    call may mutate `K`, `V`, `T_key`, `T_val`, `w`, `h_bar_state`, `wire`, or RNG state.
    """

    def calibrate_rulers_preflight(
        self,
        *,
        dim: int = 64,
        n_pool: int = 360,
        n_sub: int = 48,
        seed: int = 42001,
    ) -> RulerCalibrationReport:
        """
        Run synthetic matched-dimension positive/negative ruler checks BEFORE scoring any live arm.
        Any probe failing its synthetic ruler (e.g., C3' on flat manifolds under center_renorm)
        MUST be marked withheld and omitted from verdicts (`GoC v3.1` standard).
        """
        ...

    def attach_readonly_tap(self, body: LivingBodyProtocol) -> str:
        """Register passive trajectory recorder; returns initial `R3` SHA-256 baseline digest."""
        ...

    def record_step(
        self,
        *,
        own_state_amb: Float64Array,
        other_stimulus_amb: Float64Array,
        mouth_entropy_nats: float,
        mouth_probs_50k: Optional[Float64Array],
        episode_id: int,
        holonomy_defect_scalar: float = 0.0,
    ) -> None:
        """Append read-only copies of live trajectory observables to the passive ring buffer."""
        ...

    def evaluate_battery(
        self,
        body: LivingBodyProtocol,
        *,
        closed_op_words: Sequence[Sequence[int]],
        state_vecs_amb: Float64Array,
        grounding_50k_surprisal_nats: float,
        pas_perturbed_runs: Sequence[Float64Array] = (),
        sigma_perturb: float = 0.05,
        seed: int = 0,
    ) -> PassiveTelemetrySnapshot:
        """
        Execute co-gated C1'-C5 + 50K grounding + C3b G_hol battery (pure NumPy/SciPy; zero sklearn/ripser),
        verifying `sha256(body.to_bytes())` remained byte-identical across evaluation.
        """
        ...

    def evaluate_reflexive_c5_feedback_hook(
        self,
        own_traj: Float64Array,
        other_traj: Float64Array,
        target_signal: Float64Array,
        ep_ids: Int64Array,
        *,
        lags: int = 6,
        n_folds: int = 3,
        n_perm: int = 25,
        seed: int = 0,
    ) -> dict[str, Any]:
        """
        Closed-form pure-NumPy SVD GCV RidgeCV unique-variance hook (`dR2 = R2(OWN+OTHER+AR) - R2(OTHER+AR)`)
        with circular-shift permutation null + covariance-matched random directions for C5b causal audits.
        """
        ...
```

---

## 4. Formal Proof Pinning Manifest (`FOUNDATION_PROOF_MANIFEST.json`)

Because Lean 4 proofs remain permanently in the single canonical `project-89/Foundation` repository (§1.3), `project-89/living-mind` MUST ship a root-level `FOUNDATION_PROOF_MANIFEST.json` validated on every CI run.

### 4.1 Manifest JSON Schema (`living_mind/contracts/foundation_proof_manifest.schema.json`)

```json
{
  "$schema": "https://json-schema.org/draft/2020-12/schema",
  "$id": "https://project-89.org/schemas/foundation-proof-manifest-v1.json",
  "title": "FoundationProofManifest",
  "type": "object",
  "required": [
    "schema_version",
    "foundation_repo",
    "foundation_license",
    "foundation_commit_sha",
    "registry_yaml_path",
    "registry_yaml_sha256",
    "total_nodes",
    "sorry_count",
    "blessed_axiom_basis",
    "pinned_core_claims",
    "pinned_modules_1_to_30",
    "pinned_waves_7_to_18",
    "translation_validation_checks"
  ],
  "properties": {
    "schema_version": { "const": "1.0.0" },
    "foundation_repo": { "const": "project-89/Foundation" },
    "foundation_license": { "const": "Apache-2.0" },
    "foundation_commit_sha": { "type": "string", "pattern": "^[0-9a-f]{40}$" },
    "stage_s4_origin_sha": { "type": "string", "pattern": "^[0-9a-f]{40}$" },
    "registry_yaml_path": { "const": "generated/registry.yaml" },
    "registry_yaml_sha256": { "type": "string", "pattern": "^[0-9a-f]{64}$" },
    "total_nodes": { "type": "integer", "minimum": 2620 },
    "sorry_count": { "const": 0 },
    "blessed_axiom_basis": {
      "type": "array",
      "items": { "enum": ["propext", "Classical.choice", "Quot.sound"] },
      "minItems": 3,
      "maxItems": 3,
      "uniqueItems": true
    },
    "pinned_core_claims": {
      "type": "object",
      "additionalProperties": {
        "type": "array",
        "items": { "type": "string", "pattern": "^Foundation\\." },
        "minItems": 1
      }
    },
    "pinned_modules_1_to_30": {
      "type": "array",
      "minItems": 30,
      "items": { "$ref": "#/$defs/pinnedEntry" }
    },
    "pinned_post_s4_extensions": {
      "type": "array",
      "items": { "$ref": "#/$defs/pinnedEntry" }
    },
    "pinned_waves_7_to_18": {
      "type": "array",
      "minItems": 12,
      "items": { "$ref": "#/$defs/pinnedEntry" }
    },
    "translation_validation_checks": {
      "type": "array",
      "minItems": 1,
      "items": {
        "type": "object",
        "required": ["check_id", "lean_decls", "runtime_module", "pytest_node", "tolerance"],
        "properties": {
          "check_id": { "type": "string" },
          "lean_decls": { "type": "array", "items": { "type": "string" }, "minItems": 1 },
          "runtime_module": { "type": "string" },
          "pytest_node": { "type": "string" },
          "tolerance": { "type": "string" },
          "f32_rust_status": { "enum": ["verified", "open_fnd_lean_mind_bridges", "not_applicable"] }
        }
      }
    }
  },
  "$defs": {
    "pinnedEntry": {
      "type": "object",
      "required": ["id", "lean_file", "declarations", "runtime_target"],
      "properties": {
        "id": { "type": "string" },
        "lean_file": { "type": "string", "pattern": "^Foundation/.+\\.lean$" },
        "declarations": {
          "type": "array",
          "items": { "type": "string", "pattern": "^Foundation\\." },
          "minItems": 1
        },
        "runtime_target": { "type": "string" }
      }
    }
  }
}
```

### 4.2 Worked Example (`FOUNDATION_PROOF_MANIFEST.json`)

Every commit SHA, `registry.yaml` SHA-256 digest, `.lean` path, and Lean 4 declaration ID below is verified verbatim against `foundation/generated/registry.yaml` at canonical `Foundation/main` (`be0c223f3`, `2,641` nodes, `488` `.lean` modules, `327,240` lines, `409` `.rooted`, `0 sorry`; building on `origin/main` `29c5840f9`, `2,620` nodes where Stage S4 `d435` + Modules `1–30` + Wave `18` landed).

```json
{
  "schema_version": "1.0.0",
  "foundation_repo": "project-89/Foundation",
  "foundation_license": "Apache-2.0",
  "foundation_commit_sha": "be0c223f32e9bc17f3e37ec021b93655bedf1308",
  "stage_s4_origin_sha": "29c5840f94aca822d52bd9534c502c474d040fe0",
  "registry_yaml_path": "generated/registry.yaml",
  "registry_yaml_sha256": "017982aed3093282d6e65e2c2a1085da9cada020bf3b2855ab7dc76514d3cd1a",
  "total_nodes": 2641,
  "sorry_count": 0,
  "blessed_axiom_basis": ["propext", "Classical.choice", "Quot.sound"],
  "pinned_core_claims": {
    "LM-BODY-RECIPROCAL": [
      "Foundation.Rung0.kuramoto_hasGradientAt",
      "Foundation.Rung0.kuramoto_converges_to_PLMs",
      "Foundation.Rung0.kuramotoGrad_eq_symPart",
      "Foundation.Rung0.EngineEnergySnapshot.runtimeKuramotoDriftAt_eq_neg_kuramotoGrad",
      "Foundation.Rung0.slPotential_hasGradientAt",
      "Foundation.Rung0.slFlow_eq_neg_grad_add_residuals",
      "Foundation.Rung0.GapClearance.decoupled_gap_decays",
      "Foundation.Rung0.FeedforwardScreen.admitted_eq_empty_of_crowd"
    ],
    "LM-EP-LOCAL-LEARNING": [
      "Foundation.Rung0.finiteTempEP",
      "Foundation.Rung0.clrDrift_eq_neg_grad_vonMisesPotential",
      "Foundation.Rung0.centeredFiniteEP_decomposition",
      "Foundation.Rung0.centeredSettleError_abs_le",
      "Foundation.Rung0.epMeasurementState_safe",
      "Foundation.Rung0.epUpdateState_trainable_iff"
    ],
    "LM-EAR-SEMANTIC": [
      "Foundation.Rung0.zeemanEnergy_bddBelow",
      "Foundation.Rung0.zeeman_hasGradientAt",
      "Foundation.Rung0.zeemanEarMagEP",
      "Foundation.Rung0.zeemanEarPhaseEP"
    ],
    "LM-MOUTH-LEARNED": [
      "Foundation.Rung0.mouthCouplingEP",
      "Foundation.Rung0.mouth_bond_hasDerivAt",
      "Foundation.Rung0.mouthCouplingEP_affine"
    ],
    "LM-BINDING-JOINT": [
      "Foundation.Rung0.binding_omegaLimit_subset_critical",
      "Foundation.Rung0.binding_unique_critical_of_strictMonoGrad",
      "Foundation.Rung0.binding_omegaLimit_indep_of_init"
    ],
    "LM-RETENTION-CRITICAL": [
      "Foundation.Rung0.qlro_amplitude",
      "Foundation.Bessel.band_edge_is_KBKT",
      "Foundation.Rung0.WorkingContextDelayedCredit.forwardElig_eq_nullBroadcast_eligibility"
    ],
    "LM-SEPARATION-SEMANTIC": [
      "Foundation.Rung0.differentiation_separates",
      "Foundation.Rung0.fixedpoints_ne_of_nondegen",
      "Foundation.Rung0.clamps_separate_of_nondegen"
    ],
    "LM-HOMEOSTAT-MULTIPHASE": [
      "Foundation.Rung0.edge_law_pinned",
      "Foundation.Rung0.saturated_ascent_tendsto_wall",
      "Foundation.Rung0.reduced_l2_converges_and_pinned",
      "Foundation.Rung0.fiedler_sum_zero"
    ]
  },
  "pinned_modules_1_to_30": [
    { "id": "M01", "lean_file": "Foundation/Rung0_Substrate/OrthogonalHubFactorization.lean", "declarations": ["Foundation.Rung0.OrthogonalHub.invConsistent_not_implied_by_triangle"], "runtime_target": "living_mind/wire/organ_docking.py" },
    { "id": "M02", "lean_file": "Foundation/Rung0_Substrate/PlatonicProcrustes.lean", "declarations": ["Foundation.Rung0.PlatonicProcrustes.abs_optimal_scale_le_frobenius_scale"], "runtime_target": "living_mind/archive/portable_o_d_codec.py" },
    { "id": "M03", "lean_file": "Foundation/Rung0_Substrate/PlatonicSubspaceGeometry.lean", "declarations": ["Foundation.Rung0.PlatonicSubspace.orthogonal_truncation_error_tradeoff"], "runtime_target": "living_mind/ear/coherence_capital_ear.py" },
    { "id": "M04", "lean_file": "Foundation/Rung0_Substrate/PlatonicOscillatorBridge.lean", "declarations": ["Foundation.Rung0.PlatonicOscillatorBridge.isometryHub_gauge_and_consistent_loheRHS", "Foundation.Rung0.PlatonicOscillatorBridge.loheRHS_equivariant_of_linearIsometryEquiv"], "runtime_target": "living_mind/body/oscillator_core.py" },
    { "id": "M05", "lean_file": "Foundation/Rung0_Substrate/CoherenceLandscapeCurvature.lean", "declarations": ["Foundation.Rung0.CoherenceLandscape.clrPotential_second_deriv", "Foundation.Rung0.CoherenceLandscape.clrDrift_fixedPoint_iff_supercritical"], "runtime_target": "living_mind/body/homeostat.py" },
    { "id": "M06", "lean_file": "Foundation/Rung0_Substrate/GramWarpedMetric.lean", "declarations": ["Foundation.Rung0.GramWarped.loheRHS_radial_warp_and_retraction"], "runtime_target": "living_mind/ear/metric_separation.py" },
    { "id": "M07", "lean_file": "Foundation/Rung0_Substrate/FiberBundleBaseRouting.lean", "declarations": ["Foundation.Rung0.FiberBundle.loheRHS_mem_base_and_zero_fiber_leakage", "Foundation.Rung0.FiberBundle.quaternion_hub_base_fiber_loheRHS"], "runtime_target": "living_mind/wire/metriplectic_gauge.py" },
    { "id": "M08", "lean_file": "Foundation/Rung0_Substrate/CouplingLaplacianPlatonic.lean", "declarations": ["Foundation.Rung0.CouplingLaplacianPlatonic.couplingDirichletEnergy_eq_degreeSum_add_half_su2Energy"], "runtime_target": "living_mind/ear/coherence_capital_ear.py" },
    { "id": "M09", "lean_file": "Foundation/Rung0_Substrate/UniversalCouplingManifold.lean", "declarations": ["Foundation.Rung0.UniversalCouplingManifold.coupledLoheGradRHS_linearIsometryEquiv"], "runtime_target": "living_mind/body/oscillator_core.py" },
    { "id": "M10", "lean_file": "Foundation/Rung0_Substrate/UnifiedManifoldChain.lean", "declarations": ["Foundation.Rung0.UnifiedManifold.unified_spine_quaternion_flat_hub_law", "Foundation.Rung0.UnifiedManifold.loheRHS_curvedQuatTriangle_obstruction", "Foundation.Rung0.normalizedResidualUpdate_eq_retractionEuler"], "runtime_target": "living_mind/wire/metriplectic_gauge.py" },
    { "id": "M11", "lean_file": "Foundation/Rung0_Substrate/ZeroNNFrontierTheorems.lean", "declarations": ["Foundation.Rung0.ZeroNNFrontier.infonce_second_order_eq_mean_plus_nematic", "Foundation.Rung0.SpectralLoheNystrom.nematicLohe_quat_descent_eq_loheRHS_sub_nematic", "Foundation.Rung0.CausalBurgSM.causal_burg_quat_flow_eq_loheRHS_add_burg", "Foundation.Rung0.CoherenceCapitalLohe.coherenceCapital_PR_quat_ascent_eq_su2Flow_add_nematic"], "runtime_target": "living_mind/ear/coherence_capital_ear.py" },
    { "id": "M12", "lean_file": "Foundation/Rung0_Substrate/HourglassNematicWaist.lean", "declarations": ["Foundation.Rung0.HourglassWaist.unified_hourglass_clr_curvature_bridge"], "runtime_target": "living_mind/body/oscillator_core.py" },
    { "id": "M13", "lean_file": "Foundation/Rung0_Substrate/PreludeAnchoredMiddleLoop.lean", "declarations": ["Foundation.Rung0.PreludeMiddleLoop.catenoid_sech4_window_profile_bridge"], "runtime_target": "living_mind/archive/foldcore_vault.py" },
    { "id": "M14", "lean_file": "Foundation/Rung0_Substrate/AnalyticalBasinMLPAndTriadEP.lean", "declarations": ["Foundation.Rung0.AnalyticalBasinMLP.affine_xor_impossibility_and_triadic_basin_exact"], "runtime_target": "living_mind/binding/subspace_binding.py" },
    { "id": "M15", "lean_file": "Foundation/Rung0_Substrate/LivingMindZMathBridgeLaws.lean", "declarations": ["Foundation.Rung0.LivingMindZMathBridge.nematicInsert_loheRHS_spine_weld"], "runtime_target": "living_mind/ear/coherence_capital_ear.py" },
    { "id": "M16", "lean_file": "Foundation/Rung0_Substrate/SpectralRankAndDirectedLatentGeometry.lean", "declarations": ["Foundation.Rung0.SpectralRankDirected.causal_prefix_nematic_loheRHS_spine_weld"], "runtime_target": "living_mind/ear/coherence_capital_ear.py" },
    { "id": "M17", "lean_file": "Foundation/Rung0_Substrate/ScaleInvariantActiveProbingLaws.lean", "declarations": ["Foundation.Rung0.ScaleInvariantActiveProbing.additive_margin_scale_collapse_obstruction"], "runtime_target": "living_mind/agency/active_probing_gate.py" },
    { "id": "M18", "lean_file": "Foundation/Rung0_Substrate/OutOfSampleSpectralTransferLaws.lean", "declarations": ["Foundation.Rung0.OutOfSampleSpectralTransfer.commutator_diag_frobSq_and_mode_coupling_lower_bound"], "runtime_target": "living_mind/wire/organ_docking.py" },
    { "id": "M19", "lean_file": "Foundation/Rung0_Substrate/ExchangeableSlotCollapseLaws.lean", "declarations": ["Foundation.Rung0.ExchangeableSlotCollapse.directed_bipartite_twin_singular_collapse"], "runtime_target": "living_mind/body/commit_slots.py" },
    { "id": "M20", "lean_file": "Foundation/Rung0_Substrate/RingBufferRoPEKVShareLaws.lean", "declarations": ["Foundation.Rung0.RingBufferRoPEKVShare.hybrid_kv_cache_compression_ratio_and_asymptote"], "runtime_target": "living_mind/archive/foldcore_vault.py" },
    { "id": "M21", "lean_file": "Foundation/Rung0_Substrate/IsotropySNRTradeoffLaws.lean", "declarations": ["Foundation.Rung0.IsotropySNRTradeoff.algebraic_centroid_noise_amplification_under_whitening"], "runtime_target": "living_mind/ear/metric_separation.py" },
    { "id": "M22", "lean_file": "Foundation/Rung0_Substrate/FoldCoreVirtualMemoryLaws.lean", "declarations": ["Foundation.Rung0.FoldCoreVirtualMemory.blockAligned_causal_partition_and_hot_bounds"], "runtime_target": "living_mind/archive/foldcore_vault.py" },
    { "id": "M23", "lean_file": "Foundation/Rung0_Substrate/FoldCoreGaugeCapitalBridge.lean", "declarations": ["Foundation.Rung0.FoldCoreGaugeCapitalBridge.foldCore_cold_index_coherence_capital_radar_law"], "runtime_target": "living_mind/archive/foldcore_vault.py" },
    { "id": "M24", "lean_file": "Foundation/Rung0_Substrate/NonAbelianGaugeFoldAndChannelCompetition.lean", "declarations": ["Foundation.Rung0.NonAbelianGaugeFoldAndChannelCompetition.localRotMean_vs_abelianAffine_swap_hierarchy"], "runtime_target": "living_mind/wire/metriplectic_gauge.py" },
    { "id": "M25", "lean_file": "Foundation/Rung0_Substrate/GaugeCoherenceCapitalAndMetriplecticDynamics.lean", "declarations": ["Foundation.Rung0.GaugeCoherenceCapitalAndMetriplecticDynamics.coherenceCapital_gauge_invariance_and_metriplectic_split", "Foundation.Rung0.GaugeCoherenceCapitalAndMetriplecticDynamics.frustrated_su2_holonomy_ceiling_and_pure_imaginary_witness"], "runtime_target": "living_mind/wire/metriplectic_gauge.py" },
    { "id": "M26", "lean_file": "Foundation/Rung0_Substrate/UnifiedGaugeMetriplecticAscent.lean", "declarations": ["Foundation.Rung0.UnifiedGaugeMetriplecticAscent.unified_space_gauge_metriplectic_ascent_and_capital_legality", "Foundation.Rung0.UnifiedGaugeMetriplecticAscent.gaugeSector_metriplectic_ascent_and_selfDual_su2_crystal"], "runtime_target": "living_mind/body/oscillator_core.py" },
    { "id": "M27", "lean_file": "Foundation/Rung0_Substrate/ChiralGaugeCrystalStabilityAndHolonomyPrecision.lean", "declarations": ["Foundation.Rung0.ChiralGaugeCrystalStabilityAndHolonomyPrecision.group_commutator_quartic_filler_suppression_and_abelian_blindness"], "runtime_target": "living_mind/wire/organ_docking.py" },
    { "id": "M28", "lean_file": "Foundation/Rung0_Substrate/ContextLiftSemigroupCurvatureAndFiberRecovery.lean", "declarations": ["Foundation.Rung0.ContextLiftSemigroupCurvatureAndFiberRecovery.context_lift_operator_pythagorean_residual_and_ambiguity_separation"], "runtime_target": "living_mind/steering/n2_context_router.py" },
    { "id": "M29", "lean_file": "Foundation/Rung0_Substrate/RawTokenHankelRealizationAndNewtonSnapping.lean", "declarations": ["Foundation.Rung0.RawTokenHankelRealizationAndNewtonSnapping.centered_affine_hankel_cancellation_and_discrete_noise_recovery"], "runtime_target": "living_mind/ear/coherence_capital_ear.py" },
    { "id": "M30", "lean_file": "Foundation/Rung0_Substrate/StateConditionedBranchingAndShadowIllusion.lean", "declarations": ["Foundation.Rung0.StateConditionedBranchingAndShadowIllusion.hyperplane_gauge_collinearity_and_canonical_branch_projection"], "runtime_target": "living_mind/steering/n2_context_router.py" }
  ],
  "pinned_post_s4_extensions": [
    { "id": "M31", "lean_file": "Foundation/Rung0_Substrate/OrthogonalTensorBindingPoEAndConvexEM.lean", "declarations": ["Foundation.Rung0.OrthogonalTensorBindingPoEAndConvexEM.boltzmann_poe_support_intersection_kl_barycenter_and_oversharpening"], "runtime_target": "living_mind/binding/subspace_binding.py" },
    { "id": "W19", "lean_file": "Foundation/Rung0_Substrate/RestingRingWinnerTakeAllAndRivalCancellation.lean", "declarations": ["Foundation.Rung0.RestingRingWinnerTakeAllAndRivalCancellation.resting_ring_wta_fidelity_and_ratio_upset_elimination", "Foundation.Rung0.RestingRingWinnerTakeAllAndRivalCancellation.cross_sector_covariance_rival_cancellation_and_hybrid_pooling"], "runtime_target": "living_mind/body/oscillator_core.py" },
    { "id": "W20", "lean_file": "Foundation/Rung0_Substrate/CorrelatedByzantineFrontierAndHeadroomStability.lean", "declarations": ["Foundation.Rung0.CorrelatedByzantineFrontierAndHeadroomStability.correlated_byzantine_pooling_pareto_frontier_and_cross_agreement_escape", "Foundation.Rung0.CorrelatedByzantineFrontierAndHeadroomStability.headroom_lag_bounds_and_continuous_hbar_oscillator_stability"], "runtime_target": "living_mind/body/homeostat.py" },
    { "id": "W21", "lean_file": "Foundation/Rung0_Substrate/FluentRoleBoundSpeechAndEpisodicReturn.lean", "declarations": ["Foundation.Rung0.FluentRoleBoundSpeechAndEpisodicReturn.clause_role_binding_swap_separation_and_anaphoric_pauli", "Foundation.Rung0.FluentRoleBoundSpeechAndEpisodicReturn.confidence_gated_poe_fluency_and_class_support_escape", "Foundation.Rung0.FluentRoleBoundSpeechAndEpisodicReturn.episodic_return_vs_ema_and_cache_separation", "Foundation.Rung0.FluentRoleBoundSpeechAndEpisodicReturn.runner_up_contrast_halting_and_bath_invariance"], "runtime_target": "living_mind/mouth/organ4_mouth.py" },
    { "id": "W22", "lean_file": "Foundation/Rung0_Substrate/UnifiedOrganIntegrationAndGroundingLaws.lean", "declarations": ["Foundation.Rung0.UnifiedOrganIntegrationAndGroundingLaws.hard_off_ep_and_nonlinear_commit_slot_delayed_credit", "Foundation.Rung0.UnifiedOrganIntegrationAndGroundingLaws.multiphase_homeostat_switching_and_lohe_polysemy_sense_selection", "Foundation.Rung0.UnifiedOrganIntegrationAndGroundingLaws.autonomous_freeroll_thought_threeway_agency_and_detached_world_viability", "Foundation.Rung0.UnifiedOrganIntegrationAndGroundingLaws.gauge_invariant_payload_per_token_grounding_and_interrogative_completeness"], "runtime_target": "living_mind/world/viability_boundary.py" },
    { "id": "W23", "lean_file": "Foundation/Rung0_Substrate/LearningMouthAndAdaptiveHaltingLaws.lean", "declarations": ["Foundation.Rung0.LearningMouthAndAdaptiveHaltingLaws.isotropic_decay_vs_local_spectral_saturation_skew_impossibility", "Foundation.Rung0.LearningMouthAndAdaptiveHaltingLaws.rank_r_subspace_protection_vs_byte_matched_continuous_replay_rank_nullity", "Foundation.Rung0.LearningMouthAndAdaptiveHaltingLaws.finite_contrast_noisy_halting_vs_zero_contrast_and_best_fixed_horizon"], "runtime_target": "living_mind/body/local_learning.py" },
    { "id": "W24", "lean_file": "Foundation/Rung0_Substrate/PathHazardThoughtTransitiveConsolidationAndPolarityLaws.lean", "declarations": ["Foundation.Rung0.PathHazardThoughtTransitiveConsolidationAndPolarityLaws.intermediate_hazard_path_integral_impossibility_and_involution_zero_skew_obstruction", "Foundation.Rung0.PathHazardThoughtTransitiveConsolidationAndPolarityLaws.cross_day_transitive_sleep_consolidation_and_orthogonal_awake_vanishing", "Foundation.Rung0.PathHazardThoughtTransitiveConsolidationAndPolarityLaws.polarity_blind_quotient_impossibility_and_external_semantic_question_separation"], "runtime_target": "living_mind/thought/adaptive_settle.py" }
  ],
  "pinned_waves_7_to_18": [
    { "id": "W07-W08", "lean_file": "Foundation/Rung0_Substrate/NonAbelianWorldViability.lean", "declarations": ["Foundation.Rung0.BidirectionalPlanningLandscape.bidirectional_plan_energy_lower_bound", "Foundation.Rung0.ActiveQuestioningAgency.half_radius_sharp_at_midpoint", "Foundation.Rung0.SemanticManifoldBridge.linear_error_bound_sharp", "Foundation.Rung0.SpinorPolarityDoubleCover.abelian_matrix_rep_commutator_zero_dist", "Foundation.Rung0.ActiveQuestioningHorizon.binaryTetrahedral_so3_zero_polarity_questionDiv", "Foundation.Rung0.NonAbelianWorldViability.faithful_group_world_causal"], "runtime_target": "living_mind/world/viability_boundary.py" },
    { "id": "W09", "lean_file": "Foundation/Rung0_Substrate/SpatialConductanceNavigation.lean", "declarations": ["Foundation.Rung0.SpatialConductanceNavigation.explicit_euler_lyapunov_descent", "Foundation.Rung0.HermitianLandmarkPhaseLock.associative_hermitian_recall_exact_and_crosstalk_bound", "Foundation.Rung0.CausalSubgoalAndTimeCells.locked_door_single_stage_obstruction"], "runtime_target": "living_mind/temporal/credit_eligibility.py" },
    { "id": "W10", "lean_file": "Foundation/Rung0_Substrate/CausalSequenceChaining.lean", "declarations": ["Foundation.Rung0.CausalSequenceChaining.corridor_screening_exponential_attenuation", "Foundation.Rung0.CausalSequenceChaining.coupled_multisheet_causal_laplacian_wellposed"], "runtime_target": "living_mind/temporal/credit_eligibility.py" },
    { "id": "W11", "lean_file": "Foundation/Rung0_Substrate/EmbodiedCoherenceCapital.lean", "declarations": ["Foundation.Rung0.EmbodiedCoherenceCapital.embodied_product_graph_capital_ascent", "Foundation.Rung0.EmbodiedCoherenceCapital.portal_carving_cross_stage_coherence_jump"], "runtime_target": "living_mind/agency/active_probing_gate.py" },
    { "id": "W12", "lean_file": "Foundation/Rung0_Substrate/ChiralStrategyAndGaugeComposition.lean", "declarations": ["Foundation.Rung0.ChiralStrategyAndGaugeComposition.free_energy_snr_arbitration_doorway_preservation", "Foundation.Rung0.ChiralStrategyAndGaugeComposition.inference_time_gauge_energy_relaxation_lyapunov_ascent"], "runtime_target": "living_mind/wire/metriplectic_gauge.py" },
    { "id": "W13", "lean_file": "Foundation/Rung0_Substrate/FiberBundleCurvatureAndScaling.lean", "declarations": ["Foundation.Rung0.FiberBundleCurvatureAndScaling.curved_gauge_connection_holonomy_separation", "Foundation.Rung0.FiberBundleCurvatureAndScaling.fiber_bundle_joint_abstraction_order_separation"], "runtime_target": "living_mind/mouth/organ4_mouth.py" },
    { "id": "W14", "lean_file": "Foundation/Rung0_Substrate/ContinuousCurveFiberSymbolicTransport.lean", "declarations": ["Foundation.Rung0.MetricCompatibilityAndShrinkage.two_stage_shrinkage_illusion_and_curvature_snr_threshold", "Foundation.Rung0.BipartiteFiberFoldingVsEMA.bipartite_gauge_fiber_typing_and_ema_separation", "Foundation.Rung0.DriftRobustNavigationAndSwitching.chiral_ring_bidirectional_switching_and_ledger_falsifiability", "Foundation.Rung0.ContinuousCurveFiberSymbolicTransport.multistep_depth_attenuation_and_subspace_factored_stability", "Foundation.Rung0.ContinuousCurveFiberSymbolicTransport.contrastive_trajectory_basin_separation"], "runtime_target": "living_mind/binding/subspace_binding.py" },
    { "id": "W15", "lean_file": "Foundation/Rung0_Substrate/CacheBurstinessPortalAndLoopClosure.lean", "declarations": ["Foundation.Rung0.CacheBurstinessPortalAndLoopClosure.multifloor_causal_portal_coherence_and_coupling_threshold", "Foundation.Rung0.CacheBurstinessPortalAndLoopClosure.slam_loop_closure_contraction_and_doorway_persistence"], "runtime_target": "living_mind/language/continual_interface.py" },
    { "id": "W16-A", "lean_file": "Foundation/Rung0_Substrate/TimeAsDepthAndAdaptiveSettling.lean", "declarations": ["Foundation.Rung0.TimeAsDepthAndAdaptiveSettling.autonomous_vs_multiband_depth_expressivity", "Foundation.Rung0.TimeAsDepthAndAdaptiveSettling.iterative_foldcore_oscillator_settling_time"], "runtime_target": "living_mind/thought/adaptive_settle.py" },
    { "id": "W16-B", "lean_file": "Foundation/Rung0_Substrate/DynamicContextRoutingAndGoldilocksMix.lean", "declarations": ["Foundation.Rung0.DynamicContextRoutingAndGoldilocksMix.context_routed_local_fiber_selection", "Foundation.Rung0.DynamicContextRoutingAndGoldilocksMix.mahalanobis_goldilocks_kappa_and_mixture_top1_preservation"], "runtime_target": "living_mind/steering/n2_context_router.py" },
    { "id": "W16-C", "lean_file": "Foundation/Rung0_Substrate/TraceManifoldTransferAndAnchorGeometry.lean", "declarations": ["Foundation.Rung0.TraceManifoldTransferAndAnchorGeometry.adaptive_ema_spike_variance_bias_law", "Foundation.Rung0.TraceManifoldTransferAndAnchorGeometry.affine_anchor_radius_and_random_projector_floor"], "runtime_target": "living_mind/wire/organ_docking.py" },
    { "id": "W17-A", "lean_file": "Foundation/Rung0_Substrate/SelfAlienationAndSymmetricHoardingLaw.lean", "declarations": ["Foundation.Rung0.SelfAlienationAndSymmetricHoardingLaw.asymmetric_key_repulsion_self_alienation_and_hoarding", "Foundation.Rung0.SelfAlienationAndSymmetricHoardingLaw.subspace_factored_commit_slot_retention_and_filler_invariance"], "runtime_target": "living_mind/body/commit_slots.py" },
    { "id": "W17-B", "lean_file": "Foundation/Rung0_Substrate/HeteroscedasticFisherAndUnsupervisedFiber.lean", "declarations": ["Foundation.Rung0.HeteroscedasticFisherAndUnsupervisedFiber.heteroscedastic_fisher_dopt_and_noise_trap_law", "Foundation.Rung0.HeteroscedasticFisherAndUnsupervisedFiber.noisy_transition_moment_procrustes_denoising_law"], "runtime_target": "living_mind/wire/organ_docking.py" },
    { "id": "W18", "lean_file": "Foundation/Rung0_Substrate/EquivarianceBlindSpotAndHomeostaticTailStability.lean", "declarations": ["Foundation.Rung0.EquivarianceBlindSpotAndHomeostaticTailStability.homeostatic_cascade_tail_vs_damped_hbar_stability", "Foundation.Rung0.EquivarianceBlindSpotAndHomeostaticTailStability.majority_filter_inversion_and_bijective_equivariance_blind_spot"], "runtime_target": "living_mind/body/homeostat.py" }
  ],
  "translation_validation_checks": [
    {
      "check_id": "TV-01-METRIPLECTIC-ISOMETRY",
      "lean_decls": ["Foundation.Rung0.GaugeCoherenceCapitalAndMetriplecticDynamics.coherenceCapital_gauge_invariance_and_metriplectic_split", "Foundation.Rung0.UnifiedGaugeMetriplecticAscent.unified_space_gauge_metriplectic_ascent_and_capital_legality"],
      "runtime_module": "living_mind/wire/metriplectic_gauge.py",
      "pytest_node": "tests/test_translation_validation.py::test_so64_isometry_and_noether_conservation",
      "tolerance": "orth < 1e-13, |det - 1| < 1e-13, Noether < 1e-13, jacobi_noether < 1e-7",
      "f32_rust_status": "open_fnd_lean_mind_bridges"
    },
    {
      "check_id": "TV-02-GAP-CLEARANCE-AND-C0-WTA",
      "lean_decls": ["Foundation.Rung0.GapClearance.decoupled_gap_decays", "Foundation.Rung0.FeedforwardScreen.admitted_eq_empty_of_crowd"],
      "runtime_module": "living_mind/body/oscillator_core.py",
      "pytest_node": "tests/test_translation_validation.py::test_resting_gap_clearance_and_zero_argmax_c0",
      "tolerance": "max_gap_residual_power < 1e-6, 100% 1-lit recall, 0 AST argmax nodes",
      "f32_rust_status": "open_fnd_lean_mind_bridges"
    },
    {
      "check_id": "TV-03-DAMPED-SAFE-HBAR-TAIL",
      "lean_decls": ["Foundation.Rung0.EquivarianceBlindSpotAndHomeostaticTailStability.homeostatic_cascade_tail_vs_damped_hbar_stability"],
      "runtime_module": "living_mind/body/homeostat.py",
      "pytest_node": "tests/test_translation_validation.py::test_damped_safe_hbar_tight_m64_tail_stability",
      "tolerance": "0 starved rares on seed 43428 and Tight M=64 suite; h_bar <= min(h_bar_max, h_match_ema - delta_safe)",
      "f32_rust_status": "open_fnd_lean_mind_bridges"
    },
    {
      "check_id": "TV-04-COMMIT-SLOT-FILLER-TRANSPARENCY",
      "lean_decls": ["Foundation.Rung0.SelfAlienationAndSymmetricHoardingLaw.subspace_factored_commit_slot_retention_and_filler_invariance"],
      "runtime_module": "living_mind/body/commit_slots.py",
      "pytest_node": "tests/test_translation_validation.py::test_i_outer_zero_filler_drift_and_depth_rotor",
      "tolerance": "max_outer_filler_drift == 0.0, min_pop_cos >= 0.999999",
      "f32_rust_status": "open_fnd_lean_mind_bridges"
    },
    {
      "check_id": "TV-05-COHERENCE-CAPITAL-ZERO-DRIFT",
      "lean_decls": ["Foundation.Rung0.CoherenceCapitalLohe.coherenceCapital_PR_quat_ascent_eq_su2Flow_add_nematic", "Foundation.Rung0.LivingMindZMathBridge.nematicInsert_loheRHS_spine_weld"],
      "runtime_module": "living_mind/ear/coherence_capital_ear.py",
      "pytest_node": "tests/test_translation_validation.py::test_sparse_cc_online_insertion_zero_drift",
      "tolerance": "base_anchor_drift == 0.0, insertion_latency_ms < 1.0",
      "f32_rust_status": "not_applicable"
    },
    {
      "check_id": "TV-06-R3-BIT-EXACT-REBOOT",
      "lean_decls": ["Foundation.Rung0.EngineEnergySnapshot.runtimeKuramotoDriftAt_eq_neg_kuramotoGrad"],
      "runtime_module": "living_mind/body/persistence_r3.py",
      "pytest_node": "tests/test_translation_validation.py::test_r3_depth3_mid_thought_bit_exact_reboot",
      "tolerance": "max_abs_state_diff == 0.0, sha256_verified == True, zero_pickle == True",
      "f32_rust_status": "open_fnd_lean_mind_bridges"
    }
  ]
}
```

### 4.3 Automated CI Manifest Verification Procedure

On every pull request and release tag in `project-89/living-mind`, `ci/verify_proof_manifest.py` executes five fail-closed checks:
1. **Schema Check:** Validate `FOUNDATION_PROOF_MANIFEST.json` against `foundation_proof_manifest.schema.json`.
2. **Zero Forked Lean Files Check:** Assert `len(list(Path(".").rglob("*.lean"))) == 0` inside `project-89/living-mind`.
3. **Registry Digest & Axiom Audit:** Fetch or inspect the pinned `Foundation` commit `foundation_commit_sha`, verify `SHA-256(generated/registry.yaml) == registry_yaml_sha256`, verify `sorry_count == 0`, verify `node_count == total_nodes`, and verify every pinned `decl` in `pinned_core_claims`, `pinned_modules_1_to_30`, `pinned_post_s4_extensions`, and `pinned_waves_7_to_18` exists in `registry.yaml` with `kind == "proven"`, `sorry == False`, and `set(axiom_basis) <= {"propext", "Classical.choice", "Quot.sound"}`.
4. **Translation-Validation Execution:** Run every `pytest_node` in `translation_validation_checks` under both `python3` and `python3 -O` (confirming `_require()` never vanishes under optimization).
5. **Honest Rust/f32 Boundary Tagging:** Any `translation_validation_checks` entry marked `open_fnd_lean_mind_bridges` blocks claiming `LM-EP-LOCAL-LEARNING` or `LM-BODY-RECIPROCAL` runtime closure on `f32`/Rust hardware until `FND-LEAN-MIND-BRIDGES` lands in `Foundation`.

---

## 5. Stage S4 → `project-89/living-mind v0.1.0` Cutover Checklist & Edge-Port Readiness

### 5.1 Target `project-89/living-mind v0.1.0` Repository Layout

```text
living-mind/
├── LICENSE                                  # AGPL-3.0-only (Layer 2)
├── COMMERCIAL_LICENSE.md                    # Dual-licensing contact & Layer-1/Layer-2 split
├── STEWARDSHIP.md                           # Mirrors ecosystem & Foundation stewardship norms
├── FOUNDATION_PROOF_MANIFEST.json           # Pinned Foundation SHA + registry digest (0 .lean files!)
├── pyproject.toml                           # Deps: numpy, scipy (optional for ear/obs), platonic-manifolds>=0.12.0
├── living_mind/
│   ├── __init__.py
│   ├── contracts/
│   │   ├── types.py                         # Shared Float64Array, receipts, BodyConfigSpec
│   │   ├── protocols.py                     # All 6 typing.Protocol interfaces (§3.3–§3.8)
│   │   └── foundation_proof_manifest.schema.json
│   ├── body/                                # PURE STDLIB + NUMPY ONLY (ZERO scipy, ZERO argmax!)
│   │   ├── oscillator_core.py               # Unified LivingMindBody (d433 + d435)
│   │   ├── homeostat.py                     # DampedSafeBgHbar + RestingGap
│   │   ├── commit_slots.py                  # I_outer (+) Q_in + R_push cyclic depth control
│   │   ├── local_learning.py                # Clock C1 local lit-only Hebbian / EP interface
│   │   └── persistence_r3.py                # Zero-pickle struct + <f8 + SHA-256 R3 codec
│   ├── wire/                                # PURE STDLIB + NUMPY ONLY (ZERO scipy, ZERO argmax!)
│   │   ├── metriplectic_gauge.py            # MetriplecticGaugeWire (SO(64), multi-sector tau_s)
│   │   └── organ_docking.py                 # Thin adapter over zero_nn soft-gated O(d)->SO(64)
│   ├── ear/                                 # Thin typed adapter over Layer-1 zero_nn
│   │   ├── coherence_capital_ear.py         # 50K C_p atlas, <1ms 0-drift insert, prose filler gate
│   │   ├── metric_separation.py             # Symmetric Mahalanobis whitener + SO(d_t) time-cells
│   │   └── multimodal_registry.py           # Pluggable non-text Ear registration (2D/3D chem, etc.)
│   ├── mouth/                               # Removable expressive interface
│   │   ├── c0_cleanup_ring.py               # ZERO-argmax C0 internal prototype clean-up ring
│   │   └── organ4_mouth.py                  # Analytical 50K Organ 4 + Fiber-Bundle MKN-4 speech
│   ├── binding/
│   │   └── subspace_binding.py              # Subspace-factored O(d) + Goldilocks contrastive basins
│   ├── steering/
│   │   └── n2_context_router.py             # Verifier-free tau_s & equivariance routing
│   ├── archive/                             # Thin typed adapter over Layer-1 coherence-compression
│   │   ├── foldcore_vault.py                # M7+M8 exact unfold/refold + Gate 23B v2 Cold-Index radar
│   │   └── portable_o_d_codec.py            # Gate 18 rigid O(d) Procrustes vault export/import
│   ├── observatory/                         # MANDATORY non-invasive passive instrumentation
│   │   └── goc_passive.py                   # Co-gated GoC C1'-C5 + 50K grounding + C3b G_hol
│   ├── temporal/                            # Frontier interface & cyclic time-cell hooks
│   │   └── credit_eligibility.py
│   ├── thought/
│   │   └── adaptive_settle.py               # Wave 16-A scalar order-parameter t_stop halting
│   ├── agency/
│   │   └── active_probing_gate.py           # D-optimal anchor selection & Fisher query routing
│   ├── language/
│   │   └── continual_interface.py           # Removable composite EAR+BINDING+WIRE+MOUTH pipeline
│   ├── world/
│   │   └── viability_boundary.py            # Typed WORLD boundary protocol + 2-action test harness
│   └── edge/
│       ├── abi_export.py                    # C-contiguous f64/f32 binary ABI for Rust/Metal/Pi
│       └── analog_spec.py                   # Dimensionless reciprocal hardware spec (Organ 18)
├── ci/
│   ├── check_ast_invariants.py              # Zero-ML, zero-argmax, zero-pickle, zero-assert, zero-PII
│   └── verify_proof_manifest.py             # Pins Foundation SHA, registry SHA-256, 0 sorry, TV suite
└── tests/
    ├── test_protocol_conformance.py         # runtime_checkable isinstance() across all 6 protocols
    ├── test_translation_validation.py       # TV-01..TV-06 bridging Lean 4 laws to runtime
    ├── test_stage_s4_parity.py              # Deterministic parity with d433, d435, EXP-NEXT-16/17
    └── test_observatory_non_interference.py # Bit-exact SHA-256 non-mutation & Random_Haar rejection
```

### 5.2 Step-by-Step Cutover Gates (`Stage S4` → `v0.1.0`)

| Gate | Objective | Exact Pass Criteria (All Fail-Closed) | Blocking Dependencies |
|---|---|---|---|
| **Gate 0: Repo & License Seal** | Initialize `project-89/living-mind` under Layer-2 `AGPL-3.0-only` + Commercial Dual License. | `LICENSE` (`AGPL-3.0-only`), `COMMERCIAL_LICENSE.md`, `STEWARDSHIP.md` present; `0` `.lean` files in repo; `git status` confirms `0` modifications to `foundation/experiments/lm_core/organism/studies/d407..d435` and `platonic-manifolds/experiments/exp_next_12..18`. | None |
| **Gate 1: Core Body & Wire Promotion** | Extract unified `LivingMindBody` + `MetriplecticGaugeWire` combining `d433` (`push_outer`/`pop_outer`, `metriplectic_bind_clause`) and `d435` (`DampedSafeBgHbar`, `RestingGap`, `crystallize_gauge_algebra_live`, `run_closed_loop_unified_episode`, `query_multi_sector_equivariance_step`). | Passes `isinstance(body, LivingBodyProtocol)` and `isinstance(wire, GaugeWireProtocol)`; `orth < 1e-13`, `|det - 1| < 1e-13`, `Noether < 1e-13`, `max_outer_filler_drift == 0.0`; `R3` roundtrip `max_abs_state_diff == 0.0` under `LMBODY01` magic + SHA-256. | Gate 0 |
| **Gate 2: Ear, Harvested Organ & Mouth Wiring** | Wrap Layer-1 `platonic-manifolds` (`zero_nn >= 0.12.0`) as pinned wheel dependency (zero forked files). | `SensoryEarProtocol`, `HarvestedOrganProtocol`, and `ExpressiveMouthProtocol` pass conformance tests; online insertion drift `== 0.0` in `< 1 ms`; Byzantine 8-donor attack preserves `0.0` weight on collapsed/lazy donors; `cleanup_state_c0` passes zero-`argmax` AST check. | Gate 1 |
| **Gate 3: FoldCore Archive Adapter** | Wire `coherence-compression` `M7+M8` (`v0.1.0`) + `Gate 18` `O(d)` portable vault codec, with feature-flagged slot for `Gate 23B v2` Cold-Index Coherence Capital radar (`v0.2.0`). | Reversible `unfold_pages_exact` reproduces Hot-tier keys/values bit-for-bit; `export_portable_vault` / `import_portable_vault` passes `orth < 1e-13` and `>= 99%` cross-frame retrieval; `Gate 23B v2` radar enabled by default only after blind confirmatory Seeds `502..506` pass. | Gate 1 |
| **Gate 4: Mandatory Passive Observatory** | Wire `PassiveObservatoryProtocol` onto every `LivingMindBody` runtime entrypoint. | Pre-flight `calibrate_rulers_preflight()` passes `C1'` and withholds `C3'` (`RULER_FAILED_WITHHELD_PER_GOC_V31`); `evaluate_battery()` verifies `zero_state_mutation_verified == True` (`sha256` before `==` after); synthetic `Random_Haar` arm is rejected by `50K` grounding surprisal and `C3b` `G_hol`. | Gate 1, Gate 2 |
| **Gate 5: CI Enforcement Suite** | Lock automated guardrails in GitHub Actions / local pre-release runner. | **(a) Zero-ML Import Check:** fail if AST/imports touch `torch`, `jax`, `tensorflow`, `keras`, `mlx`, `transformers`, `sklearn`, `autograd`, `optax`, `flax`, `ripser`.<br>**(b) Zero-`scipy` Core Check:** `living_mind/body/` and `living_mind/wire/` import strictly stdlib + `numpy`.<br>**(c) Zero-`argmax` AST Check:** `0` forbidden tokens (`argmax`, `argmin`, `argsort`, `argpartition`, `partition`, `sorted`, `max(..., key=)`, `min(..., key=)`) across `living_mind/body/`, `living_mind/wire/`, `living_mind/mouth/c0_cleanup_ring.py`, and physical WTA paths.<br>**(d) Zero-`pickle` & Zero-Bare-`assert` Check:** across entire `living_mind/`.<br>**(e) Zero-PII / Local-Path Check:** fail on host home-directory prefixes (macOS, Linux, or Windows absolute user paths), personal handles, or non-portable local filesystem paths.<br>**(f) Proof Manifest Check:** `verify_proof_manifest.py` passes.<br>**(g) Dual-Mode Pytest:** `pytest` passes identically under `python3` and `python3 -O`, plus upstream `zero_nn` `85/85` parity. | Gates 1–4 |
| **Gate 6: Stage S4 & `EXP-NEXT-16/17` Regression Parity** | Run deterministic CPU64 parity suite against frozen reference benchmarks. | Matches within numerical tolerance: `d435` Tight `M=64` (`0` starved rares, seed `43428` `0` starved), `Probe E >= 0.99`, `S4-1` closed-loop advantage vs `UniformSector`, `EXP-NEXT-16` `R3` depth-3 mid-thought reboot (`0.0` diff) & `91.5%` noisy prose tracking, `EXP-NEXT-17` `50K` `C0`-cleaned readout (`70.56%` / `93.25%`) & `1.29` nats `LivingMindS2Body` grounding. | Gate 5 |
| **Gate 7: Stewardship Pause-and-Review Sign-Off** | Execute `STEWARDSHIP.md §4.3` & `foundation/STEWARDSHIP.md §3.4` checkpoint before tagging `v0.1.0`. | Published release note honestly records open frontiers (`LM-EP-LOCAL-LEARNING` Rust/f32 bridge, `C5` reflexive `dR2 > 0` Priority 2, `LM-WORLD-ACTION-LOOP`, `LM-LANGUAGE-CONTINUAL`), confirms zero consciousness claims, and locks containment/stopping criteria prior to persistent streaming deployments. | Gate 6 |

### 5.3 Edge-Port Readiness Boundary (Rust / Apple Silicon Metal / Raspberry Pi / Analog)

`living-mind v0.1` is deliberately structured so that the hot inner loops (`living_mind/body/` and `living_mind/wire/`) have **zero** Python-object indirection, **zero** dynamic memory allocation inside `C0`, and **zero** `scipy` dependence — establishing a clean ABI boundary for future compiled and hardware ports:

1. **Deterministic Memory Footprint & Contiguous Buffer ABI (`living_mind/edge/abi_export.py`):**
   - At canonical Stage S4 dimensions (`D = 64`, `M_fast = 192`, `M_outer = 32`, `M_total = 224`), the complete oscillator body arrays (`T_key`, `K`, `T_val`, `V` each `(224, 64)` + complex oscillator state `w` `(224,)` + `SO(64)` gauge matrices `(64, 64)`) occupy **`< 600 KB`** in `float64` (`< 300 KB` in `float32`), fitting entirely inside L2 CPU cache on Apple Silicon and Raspberry Pi 4/5 ARM64 cores.
   - The `R3` persistence format (`<8sII` magic/version/header_len + canonical JSON header + contiguous little-endian `<f8` or `<f4` buffers + trailing `SHA-256`) serves simultaneously as the checkpoint format and the cross-language FFI snapshot ABI between Python, Rust (`clr_runtime_rs`), and C++/Metal (`llama.cpp-fold`).

2. **Float64 → Float32 Translation-Validation Boundary (`FND-LEAN-MIND-BRIDGES`):**
   - Reference Python (`v0.1.0`) executes strictly in IEEE-754 `float64` with `< 1e-13` orthogonality/det/Noether ceilings.
   - Compiled `Rust`/`Metal` kernels (`clr_runtime_rs` / `living-mind-rs`) targeting `float32` SIMD/GPU pipelines MUST enforce three translation-validation guards before earning formal bridge parity:
     1. Exact reciprocal drift normalization (`K_Lean = K_runtime / 2` per `LM-BODY-RECIPROCAL`).
     2. Typed finite-settle exit codes (`converged_1lit`, `plateau`, `max_steps`, `abstained`) with bounded `f32` orthogonality/Noether drift (`< 1e-5`) and periodic exact polar Newton–Schulz re-orthogonalization ($R \leftarrow \frac{1}{2}(3R - R R^\top R)$) every `N_reorth` steps so long-horizon `R_super` chains never leave `SO(D)`.
     3. Bitwise-matched `C0` `1-lit` winner agreement (`>= 99.9%` parity on reference `d435` traces) verified against the `float64` Python reference via `R3` fixture replay.

3. **Target Hardware Progression:**
   - **Stage E1 — Native Rust CPU / ARM64 (`Organ 17 PI`):** Port `oscillator_core.py`, `homeostat.py`, `commit_slots.py`, and `metriplectic_gauge.py` into a `no_std`-friendly Rust core crate sharing `R3` byte compatibility with Python `v0.1.0`; run task-normalized energy–delay–memory benchmarks (`GAP-RESOURCE-SCALING`) on Raspberry Pi before claiming continuous edge autonomy.
   - **Stage E2 — Apple Silicon Metal & FoldCore Co-Execution:** Bind `FoldCoreArchiveProtocol` directly to `coherence-compression/clr_runtime_rs` (Metal kernels) and `llama.cpp-fold` (MIT C++/Metal) so hot-tier `C0/C1` settling and cold-tier `M7+M8` reversible unfold share unified memory with zero host-device copies.
   - **Stage E3 — Programmable Analog Oscillator Bench (`Organ 18 ANALOG`):** Export dimensionless reciprocal coupling matrices, `h_bar` operating points, and thermodynamic work/heat accounting schedules (`living_mind/edge/analog_spec.py`) to an `8–32` programmable analog oscillator bench, validating physical centered contrasts against digital finite differences prior to any scale-invariance claim (`GAP-SCALE-SUBSTRATE-TRANSFER`).
