# Experiment R-X12 Independent Post-Run Audit

**Independent Cold Auditor:** `gpt-6.3-astra` (`reasoningEffort = xhigh`, strictly read-only audit after clean archive commit and full `-B -O` bit-exact deterministic replay).  
**Verdict:** **`ARCHIVE VERIFIED`** (`0 P0 · 0 P1 · 1 P2` non-blocking qualification).  
**Scientific Verdict:** **`4/6` gates `PASS` · `79/83` checks `PASS` · Overall `FAIL`, faithfully preserved.**

---

## Story Emerging from the Audit

The experiment asked whether gradually cooling an adaptive lattice could help it discover hidden arithmetic structure while preserving what it had already learned.

The answer is mixed, and the archive reports that outcome honestly. The lattice successfully recovered number-line structure, preserved inherited geometry through expansion, and demonstrated that its evolving bonds carry useful memory. The cooling strategy still struggled to distinguish certain individual numbers when their geometric representations became nearly identical.

Independent replay reproduced that failure directly. In one particularly revealing world (`500098`), the system achieved almost perfect alignment (`0.99999985` target cosine) while repeatedly selecting the wrong number (`3/20`) because competing answers occupied almost indistinguishable positions (`min wrong-vs-true cosine = 0.99999925`, `0` exact ties).

The strongest next experiment would investigate how to keep those representations distinct while preserving the successful memory mechanism. Simply increasing alignment leaves the observed failure unresolved.

---

## Technical Verification Summary

| Audit Check | Verified Result | Status |
|---|---|---|
| Execution pin (`PIN`) | `e88cc1ea6f27dd2d9c049ab7933366273d368239` | PASS |
| Immutable raw archive (`ARCHIVE`) | `8aa78e9acd97021b76e5b948d3340dda557f4341` (`ARCHIVE^ == PIN`) | PASS |
| Foundation pin | `18f6765b378fb3f6eda61cf53f9e10a4984bac7b` (clean) | PASS |
| Bundle drift (`PIN..ARCHIVE`) | `0` code/proof diffs across all `10` bundle files; exactly `7` result files added | PASS |
| `pre_run_bundle_sha256` | `88253c44075aaaceb2b1805fd4d16597f202dbf830086212a412e4771aa9ee80` | PASS |
| `receipts.sha256` & `manifest.json` | `5/5` sidecar digests + `10` source + `4` artifact digests byte-exact | PASS |
| Lean 4 kernel (`-B -O` stdin) | `17/17` public declarations, `0 sorry`, `0` warnings, `[propext, Classical.choice, Quot.sound]` only, byte-exact `receipt.json` | PASS |
| Seed & RNG custody | `111` unique production seeds (`500001..500111`), `0` overlaps with DEV or R-X11, `220/220` distinct SHA-256 sub-seeds, `2,077` held-out keys checked | PASS |
| Data finiteness & NPZ archive | `4,270` floats + `195` ints + `40` bools finite; `80/80` NPZ arrays (`3,760` Float64 entries) finite, byte-identical (`49,062` bytes) | PASS |
| Independent recomputation | `83/83` checks, `26/26` confirmatory Holm tests, `21/21` exploratory tests, `61` summary metrics, `23` worst-case metrics; byte-exact `verdict.json` (`33,563` B) & `summary.json` (`3,105` B) | PASS |
| Independent execution spot-checks | Gate 1 spawn `500004` (`18` fields), Gate 6 joint `500096` (`37` fields), all `20` Gate 4 live runs (`80` arrays + `200` scalars), Gate 6 failure diagnostic `500098`, and all `20` classical IRLS controls reproduced bit-exact | PASS |
| Local path leaks | `0` across all `21` tracked files and `80` unpacked NPZ members | PASS |

### Bimodal Collapse Diagnostic Confirmed (`PRELIMINARY / EXPLORATORY`)

| World Group | Count | Max Distinct-Vertex Cosine in $SO(8)$ |
|---|---:|---|
| Gate 2 corrupted, perfect predictions (`100%`) | `10` | `0.500276 – 0.656127` |
| Gate 2 corrupted, imperfect predictions (`50–83%`) | `10` | `0.785882 – 0.999814` |
| Gate 6 finite, perfect predictions (`100%`) | `10` | `0.487766 – 0.725450` |
| Gate 6 finite, imperfect predictions (`15–70%`) | `6` | `0.999998936 – 0.999999999999936` |

### Non-Blocking Finding (`P2-1`)

- **Scope the no-clipping statement to live dynamics:** All living-lattice bonds (`min K = 8.10e-5` in archived NPZ, down to `3.99e-7` in Gate 1 compact, `1.2e-17` in adelic finite-place probes) and live conformal scales (`peak |λ| = 2.090 < 20`) ran strictly positive and unclipped. The classical non-ODE affine IRLS baseline (`baselines.py:409`) explicitly clips fitted slopes into `[0.1, 20.0]` (`65` lower-bound hits across `16` worlds). Reports therefore state no-clipping specifically for the living bond and conformal-scale substrate.

### Verified Artifact Digests (`SHA-256`)

```text
pre_run_bundle_sha256  88253c44075aaaceb2b1805fd4d16597f202dbf830086212a412e4771aa9ee80
PrimeTowerAnneal.lean  9b40c4a90925eade400820b1754f2b6e524f1cd34d0e8f2ace051c47a05a7529
receipt.json (Lean)    755f6782cf729eb27ed8b16edcbaab250f77f333974a1ea645c475d157551434
raw_results.json       135c2673521e059245cebb10c88c1916e5c77aeb80a63f3c02460863b868d5e6
verdict.json           793c26dcbb5736d674f871301e39ee0d518b5a023714e3f2e12a07a4b553bdad
summary.json           c494923cc75966c60b10e9a64c4dfdc5c2d21594170c8ee7afd3af3e22adc4db
raw_arrays.npz         07d79b1add97b00b38ffafce687b58312a5d49bc44fdc72451a43a7c49a79753
manifest.json          759da7e0df4e7a08b77a136e9088f6516c35d956a031bc644048ae6cd74bec4a
receipts.sha256        6de0c745269216acf448a8cbe061e534232385f873313c11be8a1280aab4b716
runtime_telemetry.json 0ffc749ef773558eab92e7ea41d86674dd5ffe077effba1db360ff2a91610a13
```
