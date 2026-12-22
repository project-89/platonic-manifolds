**Plain-English Take**

This exploratory supplement leaves the closed single-pulse null intact, but sharpens its meaning. Widening the search moved only the living and stopped-feedback rules off the old tuning boundary into an interior choice, while all rival families stayed unchanged. That cut the living rule's strong-pulse error sharply and erased much of its deficit against fixed springs, showing part of the original penalty came from forcing overly fast softening.

Even without that boundary penalty, the core hypothesis did not win. Memoryless softening still beat the living rule overall, stopping updates at release still helped slightly, and wiping out every spatial bond difference to hold one uniform average gave the best forecasts of all. Mechanically, slower adaptation acted only as uniform pulse-strength softening across the whole ring, not local memory or useful quiet-time refinement.

Stop tuning this single-pulse setup. In the next two-pulse test, separate uniform stiffness from genuine local memory by driving one localized sector first, probing the same versus opposite sector after a quiet gap, and requiring the living ring to beat a uniform shared-stiffness adaptive ring plus edge-averaged and shuffled controls between pulses.

**Technical Details & Receipts**

- **Tier & provenance (`PRELIMINARY / EXPLORATORY`):** Audited `HONEST NULL` stands; no new confirmatory gate. PIN `03ae06f0` -> archive `60382ca8` adds only 8 files in `results/geometry_of_number/living_wave/sensitivity/`. Verified `receipts.sha256` (7/7), `sensitivity.sha256` (4/4), `pre_run_bundle_sha256` (`b05018af...`), disjoint seeds (`376/376`), `restore==live`, `quiet_work==0`, residuals (`<=5.04e-7`).
- **Independent check (`forecasts.npz`, `traces.npz` vs `rows.json`/`means.json`, `0.0` max diff, `n=128`):** `wider__live` (`k0=1.0, drag=0.15, tau=24`) cut loss `-21.80%` vs `original__live` (`0.11998` vs `0.15344`, `85W/40L`; strong `0.11227` vs `0.19096`), edging `wider__frozen` (`0.12409`, `78W/48L`) and `wider__kalman` (`0.14764`), yet trailed `wider__elastic` (`0.11565`), `wider__cut` (`0.11891`, `28W/47L`), `wider__shuffle` (`0.11788`), `wider__uniform` (`0.11686`), `wider__mean_path` (`0.11537`), and `wider__cut_uniform` (`0.11504`).
