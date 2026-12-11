# Shared Platonic Manifold Atlas & Modular `FoldCore` Cartridge ABI (`v2.0.0`)

**Canonical Home:** `project-89/platonic-manifolds/atlases/`  
**Consumers:** `living-mind` (Wave 14B/15+ `score_wave14b_unified_substrate_next_token`, `LivingMindChatSession`), `platonic-manifolds` (Zero-NN Procrustes steering & `<1 ms` online settling), `coherence-llm`, and downstream experiments.  
**Core Principle:** *No AI, No Neural Networks, All Physics / Math / Geometry.* Every atlas is a single-pass streaming, living-lattice (`dK/dt ≠ 0`) geometric equilibrium—never a trained neural checkpoint.

---

## 1. Architectural Separation of Concerns

To simultaneously drive conversational perplexity (PPL) down, scale semantic resolution across `1B–10B+` tokens, and enable continuous autobiographical learning without catastrophic drift, every deployment separates **three physical layers**:

1. **Global Platonic Coordinate Atlas (`platonic-manifolds/atlases/<atlas_id>/`)**
   - **Role:** Universal hyperspherical coordinate system `S^{D-1}` + Dualistic Amari 4-lag syntax/semantic operators (`m`-flat Fisher–Rao + `e`-flat shifted-PMI) + unigram chemical potential `p1`.
   - **Footprint:** **Constant on disk (`~0.4–1.7 GB`) regardless of corpus scale (`300M`, `1B`, `10B`, or `100B` tokens)** because every matrix is `V × D` (`V = 50,257` GPT-2 BPE).
   - **Hygiene:** Explicitly stripped of RLHF `"As an AI assistant"` / `"As a language model"` boilerplate so the first-person `"I"` neighborhood stays geometrically uncorrupted for emergent `L2` Witness self-crystallization.

2. **Modular `FoldCoreArchive` Knowledge & Episodic Vaults (`platonic-manifolds/atlases/<atlas_id>/vaults/`)**
   - **Role:** Explicit world knowledge, long-range passages, Lean 4 verified proof traces, physics derivations, literary dialogue, and autobiographical episodes—folded onto the **exact `S^{D-1}` coordinates of the parent atlas** as resonant attractors carrying lossless local conditional transition structure (`1g–4g`, `g13`, `g124` shells + sparse IDF signatures).
   - **Modularity:** Multiple domain cartridges (`wiki_facts`, `physics_math`, `lean4_proofs`, `literature_dialogue`, plus the organism's personal `LMBODY02` autobiographical vault) dock simultaneously onto the *same* atlas and combine via **Wave 30 Inverse-Entropy Amari `e`-flat PoE**.
   - **Online Growth:** New passages, conversations, or Lean-verified proofs drop into the active vault in **`< 1 ms`** behind the frozen atlas coordinate frame (`0.0` drift to all existing anchors).

3. **Living Organism State (`living-mind`: `LMBODY02` + `CliffordCLR` + `SO(12)_self` + `L2 Witness`)**
   - **Role:** Active working trajectory (`dK/dt ≠ 0`), within-document `C1` Hebbian binding, `ReafferentCut`-protected reflexive questioning, and the organism's own self-crystallized `"I"` attractor (`< 10 MB`).

---

## 2. Directory Layout & Exact Tensor Contract

Binary arrays (`.npz`, `.npy`, `.fca`, `.parquet`) are git-ignored; `manifest.json` and build recipes are tracked in Git with full SHA-256 locks.

```text
platonic-manifolds/atlases/<atlas_id>/
  manifest.json                 # Tracked: exact diet mix, token counts, SHA-256 locks, receipts
  atlas_highdim_v2.npz          # Drop-in compatible with living-mind Wave 14A/14B/15
  atlas_manifold_v2.npz         # Platonic Manifold coordinates + Coherence Capital bath (for steering & <1ms drop-in)
  vaults/
    vault_<domain>_L256.npz     # Modular FoldCore / ResonantEpisodeVault cartridges
    vault_<domain>_L512.npz
    vault_<domain>_L1024.npz
```

### 2.1 `atlas_highdim_v2.npz` (100% Drop-In Compatible with `living-mind` Wave 14A/14B)

Matches the exact verified schema of `wave14a_nonwiki200m_highdim_atlas_v1.npz` so `living-mind` requires **zero adapter boilerplate**:

| Key | Shape | Dtype | Physical Meaning |
|---|---|---|---|
| `schema_tag` | `()` | `<U64` | `"platonic_atlas_highdim_v2_wave14b_compat"` |
| `train_sha256` | `()` | `<U64` | SHA-256 of deterministic token stream manifest |
| `p1` | `(50257,)` | `float64` | Empirical unigram Boltzmann chemical potential (`sum = 1`) |
| `hk_eigvals` | `(256,)` | `float64` | Top-256 singular/eigenvalues of normalized window-5 coupling |
| `hk_topic` | `(50257, 256)` | `float32` | Heat-Kernel / Diffusion-Nyström unit-sphere topic coordinates `S^{255}` |
| `u1_fr`, `w1_fr` | `(50257, D1)` | `float16` | Lag-1 `m`-flat Fisher–Rao / Hellinger spectral Markov charts (`D1 ∈ {512, 1024, 2048}`) |
| `u1_pmi`, `w1_pmi` | `(50257, D1)` | `float16` | Lag-1 `e`-flat shifted-PPMI Boltzmann charts |
| `u2_fr`, `w2_fr`, `u2_pmi`, `w2_pmi` | `(50257, D2)` | `float16` | Lag-2 Dualistic Amari charts (`D2 ∈ {256, 512, 1024}`) |
| `u3_fr`, `w3_fr`, `u3_pmi`, `w3_pmi` | `(50257, D3)` | `float16` | Lag-3 Dualistic Amari charts (`D3 ∈ {128, 256, 512}`) |
| `u4_fr`, `w4_fr`, `u4_pmi`, `w4_pmi` | `(50257, D4)` | `float16` | Lag-4 Dualistic Amari charts (`D4 ∈ {96, 256, 512}`) |

*(Compact profile: `(512, 256, 128, 96)` = `~410 MB` fp16; Full Wave 14A profile: `(2048, 1024, 512, 512)` = `~1.70 GB` fp16.)*

### 2.2 `atlas_manifold_v2.npz` (Platonic Alignment, LLM Steering & `<1 ms` Settling)

| Key | Shape | Dtype | Physical Meaning |
|---|---|---|---|
| `z_spec_d512` | `(50257, 512)` | `float16` | Directed product-sphere Diffusion-Nyström coordinates (`[U_{256} s^{1/2} \|\| V_{256} s^{1/2}]`) |
| `z_spec_d768` | `(50257, 768)` | `float16` | Full 768-D directed product-sphere coordinates (beats 335M neural embedders on 5-LLM alignment) |
| `z_cc_d512` | `(50257, 512)` | `float16` | Pure Zero-SVD **Coherence Capital** (`C_{1/2} = I_\phi \cdot \mathrm{PR}^{1/2}`) settled oscillator sphere |
| `cc_cov_d512` | `(512, 512)` | `float32` | Frozen bath covariance `C_cov` enabling exact `<1 ms` zero-drift online insertion |
| `cc_meta_json` | `()` | `<U` | JSON scalar constants (`gamma_self`, `I_phi`, `pr_jw`, `monotone_legal`, `denoising_mode`) |

### 2.3 Modular `FoldCore` Cartridge (`vault_<domain>_L{256,512,1024}.npz`)

Exact match to `living-mind` Wave 8–14B `ResonantEpisodeVault`:

| Key | Shape | Dtype | Physical Meaning |
|---|---|---|---|
| `ep_keys` | `(M_ep, D_hk)` | `float32` | Unit-norm passage signatures on parent atlas `hk_topic` sphere (`D_hk = 128` or `256`) |
| `ep_len` | `()` | `int64` | Passage window length (`256`, `512`, or `1024` tokens) |
| `ep_sig_ids` | `(M_ep, 32)` | `int32` | Top-32 sparse IDF content-word token IDs per episode |
| `ep_sig_w` | `(M_ep, 32)` | `float32` | Normalized sparse IDF weights (strictly `O(D)`-invariant resonance) |
| `ep_tokens` | `(M_ep, ep_len)` | `uint16` | Self-contained raw token blocks (`51 MB` for `100K × 256`) enabling lossless local `1g–4g` unfolding without storing the raw `1B–10B` corpus |
| `ep_domain_ids` | `(M_ep,)` | `uint8` | Domain provenance tag (`0=web`, `1=wiki`, `2=physics_math`, `3=lean4`, `4=lit_story`, `5=self_ep`) |
| `ep_trust_c` | `(M_ep,)` | `float32` | Optional physical coherence trust weight (`1.0` for Lean-kernel verified `0 sorry` proofs) |

---

## 3. Canonical Multi-Domain Diet Specification (`v2_multidomain`)

Designed for streaming `1B → 5B → 10B` GPT-2 BPE tokens with zero raw-corpus hoarding:

| Pillar | Share | Target Open Streams | Hygiene Rule |
|---|---:|---|---|
| **1. Clean Web & Culture** | `30%` | `commoncrawl/atlantic-cc-v1.0` + `HuggingFaceFW/fineweb-edu` | Strip RLHF assistant templates (`As an AI`, `language model`) & boilerplate SEO |
| **2. World Facts & Encyclopedia** | `15%` | `wikimedia/wikipedia` (optional `0%`-Wiki ablation flag removes this slice) + StackExchange | Deduplicated clean prose |
| **3. Physics, Math & Sciences** | `20%` | `open-web-math/open-web-math`, arXiv STEM, OpenStax/SciQ, `Lean4PHYS` (`PhysLib`) | Preserve equations & derivation steps |
| **4. Lean 4 Proofs & Reasoning Traces** | `15%` | `nvidia/Nemotron-Math-Proofs-v1`, `AI-MO/NuminaMath-LEAN`, DeepMind `Formal Papers` (`PaperLib`), `Foundation` (`3,203` nodes) | Pair informal reasoning + Lean 4 tactic states in the same contiguous stream |
| **5. Literature, Essays & Stories** | `15%` | `PG-19`, clean short fiction, long-form essays & natural human dialogue | Maximizes long-range narrative coherence & lowers conversational PPL |
| **6. Uncorrupted Reflective Prose** | `5%` | Public-domain scientific notebooks, philosophical meditations, letters (NO persona scripting!) | Keeps first-person grammar rich without imposing an identity—actual `"I"` crystallizes live in `living-mind` |

---

## 4. `manifest.json` Schema

Every atlas directory includes a Git-tracked `manifest.json` recording:
- `atlas_id`, `abi_version` (`"2.0.0"`), `created_utc`, `tokenizer` (`"gpt2"`, `V = 50257`),
- `total_tokens`, `domain_mix_tokens` (exact token counts per pillar + source dataset revisions),
- `boilerplate_filter_hits` (count of dropped AI-assistant spans),
- `denoising_mode` (`"static_ppmi"` or `"mode_l2_clifford_clr"` with exact `Mod 76/77` parameters),
- `files` map of `{filename: {size_bytes, sha256}}`,
- `benchmarks` (inductive `GPT-2`, `OpenAI-3-large`, `5-LLM` alignment + sealed `Non-Wiki 200M` val PPL receipts).
