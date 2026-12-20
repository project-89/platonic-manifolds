# M3D-22 (`stereo3d01`) — Post-Run Independent Scientific & Custody Audit

- **Reviewer:** Independent Astra (`codex` / `gpt-6.3-astra`, `reasoningEffort: xhigh`, strictly read-only throughout)
- **Thread:** [Astra Post-Run Independent Audit of M3D-22 (stereo3d01)](t3-thread://v2/ca1e0d6c-caa5-40a8-bc9c-c907a214af4f/thread:delegated-task:command%3Amcp%3A5e0a799e-4611-4a2d-86db-e0b860ac3185%3Adelegate-task%3Am3d22-astra-postrun-audit-001)
- **Post-Run Integrity Verdict:** **`PASS`** (zero reachable scientific or custody blockers)
- **Scientific Outcome:** **`3/6` Holm-6 confirmatory gates PASSED (`G1`, `G3`, `G6`); `3/6` HONEST FAIL (`G2`, `G4`, `G5`)**
- **Evidence Ceiling:** **`PRELIMINARY / EXPLORATORY`**

---

## Plain-English Summary (Astra Verbatim)

The study asked whether molecular shape could guide unfamiliar descriptions of spatial relationships, and whether that ability would carry over to a different family of molecules.

The answer is mixed. The geometry successfully distinguished the alkene arrangements and guided both language models toward appropriate descriptions. The adaptive method also improved prediction against its designated controls, although a simpler fixed combination performed slightly better.

The transfer to rings failed for two reasons. The molecular measurements tended to place both members of a ring pair on the same side of the decision boundary, and the language models struggled even when explicitly given the correct arrangement in text.

The next experiment should separate these problems by establishing a reliable ring-language benchmark and testing whether a more transferable geometric measurement resolves the molecular bias. The original negative result should remain intact.

---

## Independently Verified Gate Decisions

All six raw probabilities and Holm-6 adjusted probabilities were independently reproduced directly from the archived raw arrays (using a separate Burg factorization, equivalent individual-molecule ridge formulation, structural-component bootstrap, and direct dose-curve scoring):

| Gate | Verified Primary Endpoint | Raw $p$ | Holm-6 $p$ | Verdict |
|---|---|---:|---:|---|
| `G1` | Molecular individual `73.6667%`, paired `96.3333%`, exact blind null (`0.0`) | `0.0001` | `0.0006` | **PASS** |
| `G2` | Qwen immediate `54.6389%`, branch `71.0625%`; OLMo-2 immediate `67.4167%`, branch `72.6875%` | `0.6832` | `1.0000` | **FAIL** |
| `G3` | Qwen individual `64.0417%`, paired `78.8750%`, rev `+29.65 pp`, fdiv `+0.0474` (`6/8`); OLMo-2 individual `66.0625%`, paired `81.2708%`, rev `+31.44 pp`, fdiv `+0.0656` (`7/8`) | `0.0001` | `0.0006` | **PASS** |
| `G4` | Dynamic routing gain `+1.2917 pp` Qwen (`[-0.197, +2.798]`), `+1.8333 pp` OLMo-2 (`[+0.761, +2.875]`) | `0.8174` | `1.0000` | **FAIL** |
| `G5` | Qwen individual `49.0278%`, paired `50.6944%`; OLMo-2 individual `51.3889%`, paired `51.3889%` | `1.0000` | `1.0000` | **FAIL** |
| `G6` | Living MSE `0.3792626025` vs `static_unif_all5` (`0.4307533516`), `static_gamma_matched` (`0.4073845378`, `lam*=0.1`), `shadow_initial_gradient` (`0.4916136719`) | `0.0005` | `0.0020` | **PASS** |

---

## Independently Verified Custody, Zero-Crossing Fix & Numerical Checks

- **Git custody:** Commit 1 (`c53ba9f873a1ec99c2efc719b526f6b76de49668`) is a direct ancestor of Commit 2 (`69bd304b34adeea199975b8b6b4d9484ac6a5c6d`); `0` tracked working-tree/staged diffs against Commit 2; `19/19` original input digests, `9/9` amendment digests, `4/4` dev-shard + `25/25` scanned-shard digests, `7/7` result receipts, and all preserved R1–R3 outcome-blind archives verified; `0` workstation path leaks.
- **Byte-exact offline verification:** `python3 -B -O -m experiments.molecular_3d_reconstructed.stereo3d_analyze --verify` exited `0` (`VERIFY PASS: summary.json, comparison.html, and all receipts.sha256 entries match byte-for-byte!`).
- **Custody qualification (preserved verbatim):** Tracked source and index are clean against Commit 2. `raw/gpu_meta.json` does not independently record the remote Colab checkout's Git tree or execution-time cleanliness, so historical remote GPU source equality relies on the execution log's remote SHA-256 verification (`3/3` files matched). Locally `.npz` files (including `cohort_bundle.npz` and raw GPU `.npz` files) are Git-ignored and remain preserved on disk with their SHA-256 digests sealed in `cohort_lock.json` and `receipts.sha256`.
- **Round 3 surgical fix independently confirmed across all 4,700 retained molecules:**
  - All `3,600` anchor identities were reconstructed from source shards and matched all `21` split hashes; `0` raw crossings and `0` standardized-parent crossings across all `4` development shards (`4,275,222` unique dev keys, SHA-256 `53853a34432e69f93387b8b9218fd02bacd480ea9deafdbadab73816b1500d42`; positive control recovered all `31` offending dev records in superseded R3 and `0` in final).
  - All `1,704` constituent heavy-atom fragments from the `314` unparseable raw rows + `464` unresolved parent conversions were separately screened; `0` matched any retained structure.
  - `0/0/0/0` historical raw/parent/flat/multiring intersections (`127,493` keys, `16,824` flat SMILES, `78,972` multiring scaffolds); `21/21` cross-split ECFP4 maxima reproduced (`max = 0.397059`); `3,458` joint components (`0` cross-split); `16/16` exact `0.0` symmetry residuals; `0/0` Cohort B motifs in A cal/anchors; all `1,440` Cohort B conformers independently regenerated (`0.0` max feature diff, min projection `0.150089 > 0.15`).
- **GPU & causal controls:** `914/914` finite arrays per model; `0.0` preflight parity/causal errors and `0.0` global tile spread; `0/249` dynamic fallbacks (`const_post_fallback = False`); all `546` dose curves per model match zero-dose baselines and shared-prefix-only first-divergence curves identically; `within_pair_exchange_check` complementary sums equal `1.0` across all 4 entries.
- **G6 dual ODE re-integration:** Independent vectorized grouped-deletion integration matched archived endpoints to `1.393e-14` (living) and `6.328e-16` (shadow); both trajectories certified over `T = 128` at `<= 1.11e-15` simplex conservation.

---

## Verified Final Receipts

| Artifact | Verified SHA-256 |
|---|---|
| `results/molecular_3d_reconstructed/stereo3d01/cohort_lock.json` | `d86809608d4dd74730249e9228b8b81fce68cc961ba014f6ef71038e7bc841ec` |
| `results/molecular_3d_reconstructed/stereo3d01/cohort_bundle.npz` | `fcbeac8ebb05f3404bd5a349312f805d22776e20f45a2fc6cdb8e619d7ee1371` |
| `results/molecular_3d_reconstructed/stereo3d01/exclusion_universe.json.gz` | `24d1d47fc28dff5e154685568c328ca6b265c378252f3c30bafa1b49b7bba7d1` |
| `results/molecular_3d_reconstructed/stereo3d01/raw/gpu_meta.json` | `29c7de238768ac2a11f02c344411cd8730e1ca3d73f34d3dafa0d347aceeae7f` |
| `results/molecular_3d_reconstructed/stereo3d01/raw/raw_gpu_qwen.npz` | `5d9d11e2716c2775db9a231c4c5400dc70f213b3215de55ef9f8b2bc8cabc780` |
| `results/molecular_3d_reconstructed/stereo3d01/raw/raw_gpu_olmo2.npz` | `d14fdeb3da3e1b60c63a79241a954969bd1c594d01a670397cdd10eaa2228468` |
| `results/molecular_3d_reconstructed/stereo3d01/summary.json` | `74971c6c4c1b2ee1b84c5dc84033d6c0e7aebb2dfce558c4d75f17fdb43a05c4` |
| `results/molecular_3d_reconstructed/stereo3d01/comparison.html` | `b3e41806dc0855ff399f393a143615f347374c533a31fc0e844d7811a3ddab0e` |
| `results/molecular_3d_reconstructed/stereo3d01/receipts.sha256` | `25d500caef9a5b53fec4eac7ee5853629bc3bfe357f9018a10296b7318c1188a` |

All 15 required scientific caveats from Astra's post-run audit are preserved in full in `experiments/molecular_3d_reconstructed/STEREO3D_RESULTS.md`.
