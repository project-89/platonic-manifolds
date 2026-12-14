# Pre-run scientific review · M2D-02

[Protocol](PROTOCOL.md) SHA-256 `35bfdfa59f0ae17333553dfc0069cbf8f68269f7f33e1e93e3c4d8fed8bc45d0`.

## Initial decision · Verbatim

R1 pre-run decision ACCEPT for PRELIMINARY / EXPLORATORY, 0 P0 / 0 P1. I checked all 15 archived partitions for distinct training rows and disjoint component and connectivity IDs. Protocol, staged readouts, query-only controls and paired fixed-prediction statistics align. One optional P2 is to state that top-25 graph cutoff ties inherit NumPy argpartition from M2D-01, while the final 10-NN vote is stable. Discrete fingerprints can produce equally scored candidate edges. No rerun or lock delay needed.

## Full report · Verbatim

### Story Emerging from the Data

The design can locate where the chosen readout changes which classes win. The query law can reweight existing edges, but it cannot add missing neighbors. Comparing live updates with fixed, gain-matched and shuffled controls can distinguish several explanations for a score change. Reusing M2D-01 limits the result to exploratory evidence.

**R1 decision — ACCEPT for PRELIMINARY / EXPLORATORY. 0 P0, 0 P1.** Proceed to lock.

- Verified seven input hashes, 36 parent receipts and all 15 archived partitions. Each contains 768 distinct training rows and no shared component or connectivity ID across the split.
- Training-only normalization, shared references, paired scoring and fixed-prediction resampling agree with the protocol. The uncertainty ranges omit refitting and simultaneous coverage.
- All four regression tests passed with RDKit 2025.09.1. The Lean checker verified 25 local declarations in three modules against the recorded dependencies. This establishes the mathematical statements under their premises. Runtime behavior and predictive performance remain empirical.
- **P2** — Document that `representations.py:101` inherits NumPy `argpartition` for top-25 cutoff ties. Discrete fingerprints can produce tied candidate edges, and selection may vary across NumPy versions. The final 10-NN vote uses stable ordering.

Read-only review. No measurement launched.
