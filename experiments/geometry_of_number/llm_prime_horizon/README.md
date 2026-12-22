# Experiment R-J4 — The Memorization Horizon of Prime Geometry Across Six Frozen Language Models

> **No Neural Networks Trained · All Physics, Math & Geometry · Zero Probes, Zero Weight Updates.**

Experiment **R-J4** settles the central unexplained mystery left open by `R-J2` and `R-J3`: whether the near-perfect 3-digit prime separation found inside independently trained frozen 7B–9B language models (`Falcon3-7B-Base 0.9994`, `Qwen2.5-7B 0.9968`, `Llama-3.1-8B 0.8834`, `Gemma-2-9B 0.6647`) reflects **scale-invariant live divisibility computation** or a **finite corpus-driven memorization horizon (plus landmark-prefix priming)**.

## Bundle Contents

- [`PROTOCOL.md`](PROTOCOL.md) — Pre-registered 4-gate specification, sealed `N = 2,097` narrow-bin magnitude-matched factorial design (`D = 3, 4, 5, 6`), and 3 mandatory baselines.
- [`REPLAY.md`](REPLAY.md) — Exact extraction, production, and bit-exact `-B -O` replay commands.
- [`dataset.py`](dataset.py) — Deterministic hash-sealed `SEALED_POOL` generator (`0` overlap with DEV scouts), quartile-stratified `D = 4`, balanced `D = 5, 6`, programmatic `P_famous / C_famous_near`, and `Q_surf` orthonormal basis.
- [`extract.py`](extract.py) — Zero-padding 6-model extractor across 9 evenly spaced float32 depths under `"The integer is {n}"` and `"Is {n} a prime number? Answer:"` (+ native `" Yes"`/`" No"` logits).
- [`analysis.py`](analysis.py) — Pure analytical Mann–Whitney AUROC, fold-matched Freedman–Lane permutations, composites-only divisor clustering, within-`D = 4` quartile cliff tests, cross-model `O(16)` Procrustes alignment, and analytical classical oracles.
- [`score.py`](score.py) — Symmetric 4-gate diagnostic scorer.
- [`run.py`](run.py) — Clean-tree production runner and `-B -O` bit-exact replay verifier.
- [`test_llm_prime_horizon.py`](test_llm_prime_horizon.py) — Offline unit-test suite runnable under `-B` and `-B -O`.
- [`../llm_prime_horizon_proof/PlatonicPrimeHorizon.lean`](../llm_prime_horizon_proof/PlatonicPrimeHorizon.lean) — Machine-checked 10-theorem Lean 4 formal companion (`0 sorry`, standard axioms only).

*Confirmatory status: Pre-PIN build and audit in progress.*
