### Conceptual Story

This study tested whether a living ring of coupled springs can use unexpected motion in past sensor readings to decide *whether* and *where* to soften. Earlier work showed that the push alone tells a spring where stress occurred, but only the ring's motion can tell whether the material actually softened locally, softened everywhere at once, or stayed purely elastic. The proposed rule watches past motion through an elastic reference filter and opens a per-spring softening gate only when those readings look like a local stiffness loss.

The independent verdict is a clean, trustworthy **HONEST NULL**. Every provenance check, causal boundary, energy balance, and integration-step check held up, so the result can be taken at face value. The story is genuinely split: the surprise gate *does* recognize the material, but coupling that gate to the living spring rule fails to beat simpler gated springs, fails to improve local forecasts over ungated springs, fails at long waits, and loses heavily to a direct multi-model filter bank.

Mechanically, four concrete effects explain why the system behaved this way:

1. **The gate works, mainly by stopping false alarms.** Swapping *only* the gate signal between matched materials while keeping each ring's own motion tracking untouched destroys forecast accuracy, proving the gate carries real, causal material-recognition signal. On the control materials, the gate shuts down false softening cleanly.
2. **Waiting for proof misses the push.** Because the gate starts nearly closed and waits until the second half of the push to open, it misses roughly a third to two-fifths of the stretching window on genuinely softened rings. As a result, it underwrites the real local softening—making local forecasts *worse* than an ungated spring that writes from the beginning. Almost all of its gain in telling materials apart comes from suppressing the control rings rather than predicting the softened ring better.
3. **Unmodeled mechanical carryover creates a heavy failure tail.** On a small handful of rings where lingering post-push oscillation strongly interferes with the true spring's strain-softening during the probe, the living spring still predicts the *memory-only* response accurately, but its gentler sine spring is far too linear to track the real nonlinear oscillation carryover. Those few extreme outliers inflate the living spring's average errors so sharply that it fails mean-error checks even on comparisons where it won the vast majority of individual rings—including against a weighted ring-wide scalar gate and against rational-gain springs.
4. **Slow recovery overshoots fast-healing rings, and a simpler gated spring wins.** Tuning chose a slow recovery clock to compensate for late gate opening; on fast-healing rings, predicted softening lingers well after the real ring has recovered, making long-wait forecasts worse than predicting zero. Meanwhile, feeding the exact same surprise gate to an ordinary leaky strain spring avoids the extreme carryover tail and beats the living spring cleanly on average across every main metric, while the full three-law filter bank beats the living spring by a wide margin.

What this tells us to try next is straightforward: before tuning another spring-update law, test whether the surprise gate itself still works when stripped of its external true-law elastic reference model. Right now, the only piece that clearly passed is an external filter that already knows the true elastic physics and ring symmetry—not a self-contained living ring.

---

## Technical Details & Receipts

### Verdict & Provenance
- **Independent verdict:** **HONEST NULL** (`MEASURED (Audited)` — pre-registered held-out confirmation; `0` protocol violations, `0` step-sensitivity shifts).
- **Git & archive integrity:**
  - `PIN` `0d6f7d1831018665ab02d0f568d56b5089dbbd54` → `ARCHIVE` `8088220571ddcfda9fd19df44a4227f064a384d0`. Diff outside `results/geometry_of_number/wave_innovation` is empty (`0` code or protocol changes).
  - `lock.sha256` (`23/23` OK; bundle digest `0e059053841cd9155520a67a8a0d5db3baaf93d4314a77d99e4059ce1e38b55f`), `descriptive.sha256` (`7/7` OK), and `receipts.sha256` (`92/92` OK) all verified.
  - `study.py verify` passed (`92` digests, splits, grids, physical checks, losses, decisions). `check_pairs.py` independently verified `128` paired devices, `29` arms, and all `62` Holm-adjusted comparisons at both `base` and `fine` resolutions. Full reversed `study.py replay` is being run separately by the author.
- **Forecast isolation & causality:**
  - Verified disjoint `seed`, `device_sha256`, `pulse_sha256`, `noise_sha256`, and `observed_sha256` across `practice` (`24`, site `3`), `dev` (`48`, site `1`), and `test` (`128`, site `7`), with identical draws between `base` and `fine` (`subsequent_observations = 0`).
  - `study.py` seals all forecasts and traces before `d.measure` advances the test device past release.
  - Recomputed `base_q.npz` bit-for-bit from `base_alignment.npz` and `base_power.npz` via `expit(-2 + cumsum(delta[:-1]))` with `q[0] = expit(-2) = 0.1192` strictly causal (`s < t`).
- **Physics & step refinement:**
  - `base` / `fine`: `max_device_residual = 2.85e-9` / `2.02e-10` (limit `2e-6`), `max_writer_residual = 8.74e-9` / `8.01e-10` (limit `1e-5`), `quiet_work = 0.0`, `max_absorbed_work_gap = 0.0`, `restored = True`.
  - `base` vs `fine`: `0/62` changed win counts or pass outcomes; `max_forecast_shift = 7.25e-7`; max mean-score shift `1.04e-4`.

### Group Outcomes (62 Holm-Adjusted Paired Checks, $n = 128$, $\alpha = 0.05$)
- **Passed (6/11 confirmatory + context `reference`):**
  - `device` (`3/3`): `shared` (`121/128`) and `instant` (`125/128`) below `local`, `motion_below_reset` (`119/128`); medians `local = 0.00618`, `reset_delta = 0.00801` (`> 0.002`).
  - `tracking` (`2/2`): `128/128` on `wave` and `probe` vs `zero`.
  - `gate_exchange` (`2/2`): `swap_gate_shared` `125/128` (`0.3116` vs `0.8200`, $p_H = 5.75\times 10^{-32}$); `swap_gate_instant` `124/128` (`0.3664` vs `0.8419`, $p_H = 1.72\times 10^{-30}$).
  - `sensor_exchange` (`2/2`): `127/128` (`0.3116` vs `0.9594`) and `125/128` (`0.3664` vs `1.0153`).
  - `discrimination` (`8/8`): `guided` beats `zero` (`f = 0.75`: `118/128` on both `difference_shared` `0.4011` vs `0.9608` and `difference_instant` `0.5624` vs `0.9570`) and beats `matched_strain`, `strain`, `bounded_off` (`113–121/128`).
  - `controls` (`4/4`): false-response RMS ratios `0.195` (`shared`), `0.155` (`instant`), late `0.203` (`shared`), `0.181` (`instant`) — all `< 0.5` with `117–124/128` wins.
  - `reference` (`6/6`, context): `bank` beats `zero` (`120–123/128`) and `equal_bank` (`122–128/128`).
- **Failed (5/11 confirmatory):**
  - `local` (`2/6`): beats `zero` (`118/128`) and `bounded_off` (`119/128`), but **fails** vs `matched_strain` (`45/128`, mean `0.6163` vs `0.8435`), `strain` (`62/128`, `0.6163` vs `0.4406`), `force_only` (`45/128`, `0.6163` vs `0.5358`), and `blind` (`43/128`, `0.6163` vs `0.4855`).
  - `locality` (`7/9`): beats `frozen_match`, `uniform`, `swapped`, and `mean_gate` on all checks (`118–126/128`), and beats `scalar` on `difference_shared` (`110/128`, `0.4011` vs `0.4313`), but **fails** vs `scalar` on `side` (`107/128`, $p_H = 4.03\times 10^{-14}$, **mean `0.6163` > `0.5157`**) and `difference_instant` (`107/128`, $p_H = 4.03\times 10^{-14}$, **mean `0.5624` > `0.4888`**).
  - `late` (`0/2`): `gap120` fails vs `zero` (`84/128`, $p_H = 3.10\times 10^{-3}$, **mean `0.7935` > `0.4854`**) and vs `strain` (`46/128`, `0.7935` vs `0.4628`).
  - `specific` (`5/15`): beats `relax` (`3/3`) and `rational`/`matched_rational` on `difference_shared` (`2/2`), but **fails** vs `simple` (`63/128`, `72/128`, `67/128`, means `0.616/0.401/0.562` vs `0.401/0.322/0.374`), vs `tangent` (`87/128`, `92/128`, `86/128` — all 3 fail mean check), and vs `rational`/`matched_rational` on `side` and `difference_instant` (`111/128`, $p_H = 5.32\times 10^{-17}$ — fail mean check).
  - `direct` (`0/3`): loses overwhelmingly to `bank` (`27/128`, `26/128`, `24/128`; means `0.616/0.401/0.562` vs `0.169/0.141/0.155`).

### Raw Distributions, Tails & Mechanistic Breakdown (`base`)
- **Development selection (`development.json`, 12 grid points each):** `guided = (0.55, 6.0)` (`11/12` feasible, obj `0.7264`), `simple = (0.75, 6.0)` (`12/12`, obj `0.6511`), `bank = (0.435, 4.5)` (`12/12`, obj `0.2093`), `rational = (0.55, 6.0)`, `strain = (0.45, 6.0)` (`0/12` feasible), `blind = (0.55, 4.0)` (`0/12`).
- **Means vs medians vs tails (selected arms):**

| Arm | `side` mean / med / p95 / max | `diff_shared` mean / med / max | `diff_instant` mean / med / max | `gap120` mean / med / max |
|---|---|---|---|---|
| `guided` | `0.616 / 0.218 / 3.890 / 9.320` | `0.401 / 0.221 / 6.206` | `0.562 / 0.216 / 12.622` | `0.794 / 0.238 / 16.576` |
| `scalar` | `0.516 / 0.365 / 1.413 / 5.142` | `0.431 / 0.387 / 2.974` | `0.489 / 0.384 / 4.820` | `0.429 / 0.269 / 3.633` |
| `mean_gate` | `0.775 / 0.771 / 0.994 / 1.166` | `0.880 / 0.886 / 1.067` | `0.873 / 0.878 / 1.127` | `0.411 / 0.395 / 1.030` |
| `matched_strain` | `0.844 / 0.100 / 5.708 / 15.079` | `0.673 / 0.715 / 1.196` | `0.651 / 0.675 / 1.767` | `1.448 / 0.192 / 26.818` |
| `strain` | `0.441 / 0.219 / 1.717 / 6.093` | `0.807 / 0.838 / 0.936` | `0.782 / 0.807 / 1.114` | `0.463 / 0.169 / 3.940` |
| `simple` | `0.401 / 0.302 / 1.066 / 2.667` | `0.322 / 0.275 / 2.158` | `0.374 / 0.281 / 3.572` | `0.480 / 0.249 / 10.408` |
| `bank` | `0.169 / 0.065 / 0.686 / 3.329` | `0.141 / 0.063 / 1.432` | `0.155 / 0.062 / 1.717` | `0.266 / 0.201 / 1.450` |

- **Diagnostic cause of the tail (`8` devices with `guided.side > 1.5`: seeds `533047, 533058, 533071, 533087, 533088, 533098, 533103, 533104`):**
  - On these `8` devices, mechanical carryover dominates the intact target (`carry_error / reset_delta = 0.82–1.22`, mean `1.056`, vs `0.359` on the other `120`; mean `corr(T_free, T_rest) = +0.017` vs `+0.927`).
  - Against the memory-only target `T_rest`, `guided` performs **better** on these `8` devices (`mean loss = 0.128`, `corr = +0.93 to +1.00`) than on the rest (`0.259` overall), yet blows up against intact `T_free` (`mean = 6.110`; excluding them drops `guided.side` from `0.616` to `0.250`, beating `scalar` `0.363`, `simple` `0.334`, and `rational` `0.448`).
  - Mechanism: `guided`'s `sin(0.55 d)/0.55` has cubic softening `-0.050 d^3` — `9×` weaker than the true spring's `-0.45 d^3` (`alpha ~ 0.9`), whereas `simple`'s `arctan(sqrt(1.25) d)/sqrt(1.25)` (`-0.417 d^3`) and `bank` match it. Orthogonal to `T_rest`, median `cos(p_perp, carry_perp)` on those `8` devices is `-0.438` (`guided`) vs `+0.385` (`simple`) and `+0.952` (`bank`).
- **Why `scalar` beat `guided` on means despite losing `107/128`:** On `local`, `scalar`'s `R(K)(1 - cos B phi)`-weighted average dilutes the driven-edge gate (`0.947 → 0.738` at tick `80`; `0.991 → 0.406` at tick `119`) as undriven edges take up `25–69%` of the weight, shrinking `guided`'s local slope (`0.593 → 0.397`) and halving the `bad8` blow-up (`6.11 → 2.81`). By contrast, `mean_gate` dilutes `q` down to `0.22–0.25` and collapses.
- **Write–evidence phase mismatch & attribution (`base_timing.json`, `profiles.py`):**
  - On `local`, `mean_gate` stays near `0.119` through tick `40`, reaches `0.373` at tick `60` (when `31.1%` of write opportunity has elapsed), and `0.947` at tick `80`; total `write_fraction = 0.611`, cutting local `slope` from `0.983` (`matched_strain`) to `0.593` (`guided`).
  - Exact `from_matched_strain` attribution: on `difference_shared` (`+0.272` mean, `+0.468` med), local change is `-0.343` (`12/128` positive) while control suppression is `+0.615` (`116/128` positive); on `difference_instant` (`+0.088` mean, `+0.423` med), local is `-0.268` (`14/128`) vs control `+0.357` (`114/128`).
- **Late-gap (`gap120`) $\tau$ mismatch:** With `guided` locked at `tau = 6.0`, devices with true `tau in [3,4)` (`n = 29`) have median `|P_guided|/|T_free| = 3.13` and mean `gap120 = 2.083` (`4/29` wins vs `zero = 0.209`), whereas `tau in [6,7)` (`n = 29`) gets `0.204` (`29/29` wins vs `zero = 0.787`).

### What We Can and Cannot Say
- **Can say:** In this synthetic 8-site ring at noise `0.015`, the causal elastic-reference tangent score carries genuine per-edge material-recognition information (`gate_exchange` `125/128` & `124/128`, `controls` `< 0.21`), enabling a gated spring to discriminate local softening from both uniform softening and purely elastic motion far better than ungated CLR. We can also say cleanly that this gated CLR rule **does not** outperform simpler gated relaxation (`simple`) or direct multi-model EKF averaging (`bank`), nor improve local or late-gap forecasts over ungated baselines.
- **Cannot say:** We cannot claim a self-contained living ring discovered the material (the gate uses an external true-law elastic EKF with pairing prior), cannot claim any special advantage of CLR over ordinary leaky softening, cannot dismiss the `bad8` carryover failure as noise (it is a genuine physical mismatch of intact motion), and cannot extrapolate to real materials or other noise/geometry regimes.

### Strongest Scientific Objection
The positive gates (`gate_exchange`, `discrimination`, `controls`) rely on an **external model-aware elastic EKF** that knows the exact instantaneous spring law (`d/sqrt(1 + alpha d^2)`), opposite-edge pairing symmetry, and prior parameter variances (`estimator.py`). Once that external innovation channel is handed to an ordinary leaky spring (`simple`), `simple` beats `guided` on every main mean (`0.401 / 0.322 / 0.374` vs `0.616 / 0.401 / 0.562`) with half the control false-alarm ratio (`0.105 / 0.086` vs `0.195 / 0.155`), while the full 3-law `bank` achieves `0.169 / 0.141 / 0.155` (`98.4%` local posterior accuracy). Thus, R-J5c validates the external EKF tangent score—not CLR dynamics.

### Single Smallest Useful Next Falsification
On this exact 8-site ring and protocol, **strip the true elastic-law and opposite-edge-pairing prior from the gate**—computing the causal softening score strictly from a ring-internal, model-agnostic frozen-coupling reference (the living ring's own uniform-stiffness sine observer, with no knowledge of `d/sqrt(1 + alpha d^2)` or paired stiffness)—and test whether `gate_exchange` and `controls` still pass. If they fail (because ordinary heterogeneity and instantaneous strain softening mimic local memory to a model-free ring), no tuning of the writing law can make a self-contained living ring identify the material; if they pass, it establishes genuine self-contained material sensing worth pairing with a nonlinearly matched mechanical substrate.
