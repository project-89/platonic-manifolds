# Experiment MS-1 (`adaptive_scale_handoff`) — Bidirectional Living Adaptive Scale-Coupling

> **Status:** **`MEASURED (Audited)`** (`PASS: 4/4` strict gates, `44/44` checks, `11/11` unanimous zero-loss Holm–Bonferroni sign tests across `69` unseen sealed worlds + `1` formal spot panel) · **Formal Companion:** **`PROVEN (Lean 4)`** (`12/12` declarations verified, `0 sorry`, standard axioms only) · **Independent Audit:** `AUDIT PASSED WITH GUARDRAILS` (`0 P0 / 0 P1 / 0 P2`) by Astra (`codex / gpt-6.3-astra`).

---

## Conceptual Story

Physical lattices rarely need uniform microscopic resolution everywhere at once. Quiet, well-aligned domains behave like single collective meta-oscillators, whereas moving topological defects, propagating fluxons, and non-local rewiring shortcuts break local homogeneity and demand fine-grained microscopic degrees of freedom.

Experiment `MS-1` tests whether a **living coupled-oscillator lattice** (where bond couplings evolve continuously under `CliffordCLR` rather than staying frozen) can:
1. **Verify its own first-law foundations** across all `10` formal multiscale laws and autonomous joint Free-Capital ascent without artificial clamping (`Gate 1`),
2. **Discover hidden coherent domains purely from live bond geometry even when spatial coordinates are randomly scrambled** and `25%` of clean edges are overlaid with stronger misleading cross-links, starving those lies to recover the independent uncorrupted physical trajectory at `9×` compression (`Gate 2`),
3. **Breathe dynamically (`Coarse <-> Fine`) around moving vortices and propagating topological fluxons**, smoothly zooming in ahead via arithmetic-zero-mode-conserving Kirchhoff harmonic lifting and re-condensing the healed wake behind (`Gate 3`), and
4. **Self-diagnose the locality-to-expander horizon** via Module 92 internal dispersion alone, staying `16×` compressed on local crystals, selectively refining small-world highways, and gracefully returning to fine resolution on random expanders with zero silent failure (`Gate 4`).

All four gates passed on the locked unseen confirmatory split, with one important physical nuance surfaced cleanly by our matched controls: Kirchhoff harmonic lifting cuts immediate split-handoff reconstruction error by `65.4%` (`24W/0L`) and saves substantial live-bond nonlinear XY energy on every single split event, while under overdamped parabolic relaxation the simpler rigid lift catches up by the final endpoint (`0.1557` vs. `0.1622` matched native RMS).

---

## Quick Results Summary (`SEALED_CONFIRM`, `70` Evaluations)

| Gate | Verdict | Checks | Headline Audited Result |
|---|---|---:|---|
| **Gate 1** — Formal Witnesses & Autonomous Living ODE | `PASS` | `12/12` | `work_auto = 0.0`, `k_min >= 0.4156 > 0` (zero clamps), `min_df >= 0.0269`, `bal_prod <= 7.20e-5`, RK2 `0.198`, `restore_diff = 0.0` |
| **Gate 2** — Coordinate-Scrambled Intrinsic Organogenesis (`24` worlds, `9×` comp.) | `PASS` | `10/10` | `AUROC = 0.9900`, `adv_ratio = 0.0267` (vs. leaky `0.2822`, frozen `1.0312`), `ARI = 1.000`, clean-twin RMS `0.0503` vs. `0.2781 / 0.8646 / 0.9775` (`24W/0L`, `p_holm = 1.79e-7`) |
| **Gate 3** — Bidirectional Moving Vortices & Fluxons (`24` worlds, `32×32`, `b=4`) | `PASS` | `12/12` | Matched-event split RMS `0.0439` vs. rigid CF `0.1267` (`-65.4%`, `24W/0L`); native endpoint RMS `0.1622` vs. static `0.7249` & coarse `0.8757` (`24W/0L`) and rigid `0.1557`; bond `K` err `0.0609` vs. frozen `0.3380` (`24W/0L`); `max_kkt = 1.15e-15`; min event XY saving `+0.2216`; `mean_dof = 0.442`, `peak = 0.648`, `min_dwell = 216`, `mean_cfc = 3.333`, `100%` endpoint winding retention |
| **Gate 4** — Locality-to-Expander Phase Diagram (`18` worlds × `6` rewiring levels) | `PASS` | `10/10` | Monotone dispersion `0.00505 → 0.04452`; post-probe active DOF `0.0625 → 0.452 → 0.999`; `uniform_coarse` explodes `0.131 → 0.458` while adaptive drops to `0.0025`/`0.0068` (`18W/0L`, `p_holm = 1.53e-5` at `p = 0.25, 1.00`); zero silent failures (`max_world_err <= 0.1651`) |

---

## Key Files & Provenance

- Protocol & Equations: [`PROTOCOL.md`](PROTOCOL.md)
- Deterministic Replay Guide: [`REPLAY.md`](REPLAY.md)
- Pre-Run 3-Round Review Ledger: [`REVIEW.md`](REVIEW.md) (`APPROVED FOR PIN`, `0 P0 / 0 P1 / 0 P2`)
- Post-Run Independent Audit Ledger & Guardrails: [`POST_RUN_REVIEW.md`](POST_RUN_REVIEW.md) (`AUDIT PASSED WITH GUARDRAILS`, `0 P0 / 0 P1 / 0 P2`)
- Formal Lean 4 Companion (`12/12` decls, `0 sorry`): [`../adaptive_scale_handoff_proof/AdaptiveScaleHandoff.lean`](../adaptive_scale_handoff_proof/AdaptiveScaleHandoff.lean)
- Immutable Archived Receipts (`ARCHIVE = 8161b5c2b0dd1df8b02123ca2d120eca94380dad`, `PIN = affb68d83b9197ccdb54a5e7601f7625881e5df1`):
  - [`../../../results/multiscale_living_coupling/adaptive_scale_handoff/summary.json`](../../../results/multiscale_living_coupling/adaptive_scale_handoff/summary.json)
  - [`../../../results/multiscale_living_coupling/adaptive_scale_handoff/per_world.jsonl`](../../../results/multiscale_living_coupling/adaptive_scale_handoff/per_world.jsonl)
  - [`../../../results/multiscale_living_coupling/adaptive_scale_handoff/receipts.sha256`](../../../results/multiscale_living_coupling/adaptive_scale_handoff/receipts.sha256)
  - [`../../../results/multiscale_living_coupling/adaptive_scale_handoff/comparison.html`](../../../results/multiscale_living_coupling/adaptive_scale_handoff/comparison.html)
