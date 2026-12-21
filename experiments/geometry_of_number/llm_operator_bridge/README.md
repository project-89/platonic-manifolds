# Experiment R-J3 — The Platonic Operator Bridge (Panels 1 & 2A)

> **No Neural Networks Trained · All Physics, Math & Geometry · Always a Living Lattice (`dK/dt ≠ 0`).**

Experiment **R-J3** tests whether six independently pretrained frozen open-weights language models from six labs (`OLMo-2-7B`, `Qwen2.5-7B`, `Llama-3.1-8B`, `Mistral-7B-v0.3`, plus two brand-new unseen holdout families `Falcon3-7B-Base` and `Gemma-2-9B`) encode **non-commuting arithmetic operator geometry** (`+1` shift vs `×2` / `×3` dilation obeying the exact Affine Weyl law $2(n+1) = 2n+2 \neq 2n+1$), whether that operator algebra aligns across all `15` model pairs even after removing all nonlinear last-two-digit interactions (`Q_dec_pair10`, annihilating `mod 4` to `~1e-15`), and whether coupling non-commuting operators into zero-clamp living `CliffordCLR` (`dK/dt ≠ 0`, matched `K_init = 0.60`) sharpens rival cauterization and alignment recovery over matched static and point-only controls.

## Bundle Contents

- [`PROTOCOL.md`](PROTOCOL.md) — Pre-registered 4-gate specification, 6-model pinned roster, and strict falsification thresholds.
- [`REPLAY.md`](REPLAY.md) — Reproducible extraction, production, and bit-exact `-B -O` replay instructions.
- [`extract_extra.py`](extract_extra.py) — Cryptographic SHA-256 verification of the 4 locked R-J2 `.npz` archives + zero-padding extraction of `Falcon3-7B-Base` and `Gemma-2-9B` on `201..999`.
- [`operators.py`](operators.py) — Nonlinear `Q_dec_pair10` control, vertex-disjoint 99/50-pentuple Affine Weyl clash, `so(16)` Lie-algebra commutant rigidity, and design-aware 15-pair operator conjugation.
- [`physics.py`](physics.py) — Zero-clamp living `CliffordCLR` joint point + operator-transport + label-free operator-conjugation integrator, RK2/Simpson first-law audit (`live` & `frozen`), and `O(D)` (`det = ±1`) two-path equivariance audit.
- [`score.py`](score.py) — Strict pre-registered 4-gate scorer with exact Holm-Bonferroni adjustment.
- [`run.py`](run.py) — Deterministic production driver and bit-exact replay verifier.
- [`test_llm_operator_bridge.py`](test_llm_operator_bridge.py) — Offline unit-test suite runnable under `-B` and `-B -O`.
- [`../llm_operator_bridge_proof/PlatonicOperatorBridge.lean`](../llm_operator_bridge_proof/PlatonicOperatorBridge.lean) — Machine-checked 13-theorem Lean 4 companion (`0 sorry`, standard axioms only).
