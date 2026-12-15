# M3D-05 · Does older coupling history help once we know the approach?

**HYPOTHESIS · Local preregistration · 15 December 2026**

**PRELIMINARY / EXPLORATORY** is the ceiling. [M3D-04](READOUT_RESULTS.md)
showed that more forecasts could distinguish opposite approaches while
their squared error increased. Here we give the simpler estimator the
direction of approach explicitly. If retaining K over several intervals
helps, replacing that history with just the last interval should cost
accuracy. Two distinct comparisons ask whether that happens and whether
ZeroNN settling adds predictive value.

## Inputs, endpoints and custody

Use only the [pinned inputs](transition_inputs.sha256). The six LP096
intrinsic reaction coordinate paths are exposed development data. No other
complete paths were available. Copy no external data. Keep every interior
image in both directions, 120 pairs and 240 rows. Hold out R1, R2, R3+R6,
R4 and R5 in that order with seeds 20261215 through 20261219. Exclude
both directions of the entire family from scaling, solving and voting.
No training feedback from a query, its partner or other queries.

For image i and traversal d in {+1,−1} score

    y = (v[i+d] − v[i]) / |s[i+d] − s[i]|.

- **Primary** v = archived g_norm, the Euclidean norm of the Cartesian
  energy gradient across all nuclei (Hartree/bohr). This gives the signed
  change in force magnitude per mass-weighted distance (bohr √u).
- **Secondary** v = total Born–Oppenheimer energy in Hartree as before.
  Repeat the same comparisons. This endpoint cannot rescue the primary.

The gradient norm is new to this series as an endpoint. The electronic
solver supplied it independently of the diagnostic K integration, but the
solver also constructed the paths. These are not independent trajectories
or independent measures of generalization. We give no p-values.
Neither outcome, past values of these outcomes, centered derivatives,
future spacing, signed path position, direction flag, saddle, index,
path name nor partner prediction enters the estimator.

## State and intervention

Use only the observed prefix in traversal order. Compute P, the vector
of all unique interatomic distances from xyz_bohr (bohr), using consistent
atom order over each path. Put h = |s_now − s_prev|. The same 12 slots
describe each of two unordered channel records, break and form.

1. Current r, overlap alignment c, Wiberg index, equilibrium K*, RMS(P).
2. Incoming (r_now−r_prev)/h, mean and RMS of (P_now−P_prev)/h, and h.
3. Previous c and previous K*.
4. One memory value per channel.

Whole-molecule scalars repeat in both channels. All differences use the
incoming interval only. The distance summaries ignore global rigid motion
and consistent atom relabeling. They discard detail and chirality. They
approximate geometric approach, not a measured velocity. Spacing can
carry solver or family information. All matched approaches receive it.

Use [M3D-03 dynamics](NATIVE_PROTOCOL.md) unchanged. Per channel,
R = I₁(K)/I₀(K), K′ = c R − K/3. Initialize at endpoint K*. Each
interval gets linear c, 80 RK4 substeps, Δt = 500 h and LP096's external
0.02 seed above c = 2/3. For smooth positive K, free capital F = cK−U(K)
with U′ = K/(3R) has derivative R(c−U′)² + K c′. The drive and seeding
are external. There is no force feedback or calibrated physical time.
Check carried values against the sealed M3D-03 trajectories to 10⁻¹²
and the LP096 forward archive to 10⁻⁹. Verify the first interval agrees
with a fresh equilibrium start. The [Lean results](lean/Transition.lean)
isolate the incoming state for a shared last drive. No contraction,
monotone joint capital or software refinement is assumed.

## Arms fixed before scoring

Use a fixed-width, zero-padded record except for the historic comparator.

| Arm | Content |
|---|---|
| snapshot | Group 1 |
| motion | Groups 1–2 |
| last | Groups 1–3 with an empty memory slot |
| one | Groups 1–3 and one interval of CLR from previous K* |
| live | **Primary** groups 1–3 and K from the entire prefix |
| clamp | Live references, scales and anchors. Replace only query K with one |
| frozen | Groups 1–3 and K* held at the starting endpoint |
| uniform | Groups 1–3 and fixed K = 3, must reproduce last |
| mean | Groups 1–3 and the channel mean of live K in both slots |
| swap | Live references. Exchange only query K slots and check inverse restoration |
| shuffle | Groups 1–3 and reintegrated K after permuting older interior c pairs |
| previous | Exact original five fields r, c, Wiberg, K*, previous c |

For shuffle keep spacing, endpoint, penultimate and current observations
fixed. Permute indices 1 through prefix length minus 3 inclusive together
for both channels with default_rng seeded by [20261215, reaction number,
direction index (0 forward), prefix length]. No future donor. This changes
only earlier drive. The query interventions can create unfamiliar states.
The one arm also rebuilds references, so a clamp effect alone is insufficient.

## Common predictor and error

Use [native affinity and settling](native_atlas.py). Pool population SD
over training rows and channels per field with unit scale below 10⁻¹².
Use the smaller mean squared standardized difference under both whole
channel assignments and affinity 1/(1+D). Score direct affinity, fixed
query insertion, and the **primary atlas** with eight query-edge updates
K′ = cosine R(K) − 2K/25 over one dimensionless unit. Hold the training
bath fixed after its 16D spectral-capital solve ⟨A,ZZᵀ⟩√PR on the
symmetrically degree-normalized graph. Use p=0.5, 200 steps and tolerance
10⁻⁶. Save gradients, stops, capital, PR and query motion. Reaching the
step limit is allowed. Require legal ascent checks and moving live edges.
Use [M3D-04 continuous weights](readout.py), effective concentration 10
for each query separately. Share weights across targets. Check previous
energy predictions against M3D-04 to 10⁻¹². No tuning, new clocks or
alternative votes. A capped row on any arm vetoes a positive verdict.

Report MSE divided within each path by mean(((y+−y−)/2)²), the oracle
floor for a shared answer at one geometry. Average paths within family
and the five families equally. Split loss into pair mean and directional
half-difference as [proved previously](lean/NativeAtlas.lean). Also score
a zero-change forecast. Margins are control minus primary loss. For each
endpoint require strict gains above 10⁻¹⁰ with no rounding.

1. **Older history.** Live atlas must lower total loss versus last and
   one overall and in at least four families **each**, lower overall
   directional error versus both, and beat motion, clamp, frozen, uniform,
   mean, swap and shuffle atlas on overall total loss. Require no caps.
2. **Atlas transfer.** Require the older-history pass, loss below 1
   overall and in at least four families, and a win overall against
   snapshot and previous atlas, all direct and fixed-query variants,
   and zero. Otherwise record HONEST NULL for the respective decision.

Report how often live and one differ by more than 10⁻¹² in either K
channel and in same-bath forecasts (live vs clamp). Separate effects
on unchanged inputs from those due to refitting the reference atlas.
Show all losses, including direct live vs simpler inputs, regardless of
decision. A null retires the respective advantage on this test.

## Verification and limits

Lock reviewed sources on clean study paths in shared main. Preserve
input hashes, full states, folds, coordinates for query interventions,
predictions, weights for live atlas, compute and abstentions. Fail on
split, finiteness, shape, replay or parity errors. Use one CPU worker,
one BLAS thread and no accelerators. Test synthetic prefix isolation in
both directions, rigid-motion invariance, matching and scoring. Recompute
the summary from raw rows, replay with reversed arm order and obtain an
independent post-run check. No claims about spontaneous assembly, new
chemistry, language or causal physical memory. No broad run authorized.
