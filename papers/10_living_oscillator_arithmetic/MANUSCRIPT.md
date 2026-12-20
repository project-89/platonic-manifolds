# How Numbers Become a Living Oscillator Lattice: Non-Abelian Gauge Geometry, Self-Starving Lies, Emergent Logarithms, and the Ramanujan–Cyclotomic Horizon

**Authors:** Michael Sharpe (Project 89 / Coherence Lattice)  
**Date:** December 19, 2026  
**Version:** `0.2.0` (Draft integrating audited studies `R-X9 → R-X15` after 3-Seat Council Review)  
**Evidence Tiers:** `PROVEN (Lean 4)` · `ALGEBRAIC IDENTITY` · `MEASURED (Audited)` · `PRELIMINARY / EXPLORATORY` · `HYPOTHESIS` · `FALSIFIED / RETIRED`  
**Formal Spine:** `179` kernel-verified Lean 4 declarations (`0 sorry`—zero skipped proof steps—standard mathematical axioms only)  
**Empirical Archive:** `916` disjoint confirmatory and production worlds across `7` independently audited suites (`R-X9–R-X15`)  
**Reproducer:** `python3 -B papers/10_living_oscillator_arithmetic/reproduce.py`

> **One-Sentence Plain-English Hook:** Hand a living lattice of compasses, shared dials, and self-adjusting springs a bag of unlabeled arithmetic facts mixed with outright lies—with zero neural networks, zero training labels, and zero supplied number line—and watch it starve the lies, discover the natural logarithms of the primes, absorb new primes without forgetting the old, and break past the geometric traffic jam of four-prime arithmetic.

---

## Abstract

Can arithmetic precipitate from continuous physics without neural networks, numeric labels, ordering clues, or lie detectors? Across 179 zero-sorry Lean 4 declarations and 916 independently audited confirmatory worlds (R-X9 through R-X15), we study a living coupled-oscillator lattice whose site arrows Q, shared gauge operators R, and plastic bonds K (dK/dt ≠ 0) jointly ascend Free Coherence Capital with Boltzmann self-distinguishability (InfoNCE). Five structural laws emerge. (1) Non-Abelian twist and immune bonds: the clash M_p ∘ S = S^p ∘ M_p collapses flat circles SO(2), while non-Abelian SO(D) twists recover modular arithmetic (96.60% vs 9.12% Abelian; bond-scramble fork 94.81% vs 36.82%) and starve lies below the 4/r threshold. (2) Quotient immunity: bulk spread PR(G) is provably blind to m-to-1 collapses, whereas InfoNCE charges a per-site log m tax; a zero-work degree-scaled equilibrium cuts ladder collapse from up to 87.5% to 0/312 across core cohorts (1/348 overall). (3) Emergent logarithms and adelic healing: conformal maps Aff+(R) algebraically force λ_S = 0, λ_p = log p, and hidden zero u_0, recovered under 25% lies (98.82% held-out; causal fork 100.0% vs 8.53%), while shared living bonds rescue the real line by +9.93 pp (379× cleaner shared weights). (4) Non-destructive growth: InfoNCE detects arriving primes on 20/20 worlds (0/20 bulk spread); parity-lifted product bundles reach 95.28% accuracy with 96.53% retention. (5) Multiplicative horizons: Ramanujan–cyclotomic tensor spheres cap crowding at ≤ 1/2 for any k ≥ 2 primes, yielding 100% recovery on Z_70, Z_105, and Z_210 (98.4% vs 3.1% single-run capture on Z_210; +18.0 pp causal expansion vs matched jolt on Z_70). All seven strict conjunctions remained mixed (2/5–4/6 gates), with zero claim toward the Prime Number Theorem, Riemann Hypothesis, or zeta zeros.

---

## Reader's Epistemic Guide

Every claim in this paper carries one explicit evidence label so mathematical proof, exact algebra, audited measurement, exploratory forensics, and open hypothesis are never confused:

| Label | Exact Meaning in This Paper |
|---|---|
| **`PROVEN (Lean 4)`** | Machine-checked by the Lean 4 theorem prover (`0 sorry`—zero skipped proof steps—relying strictly on standard mathematical foundations `[propext, Classical.choice, Quot.sound]`). Certifies the theorem under its stated premises, not finite-step numerical convergence from random initial guesses. |
| **`ALGEBRAIC IDENTITY`** | Exact closed-form mathematical identity with zero analytic error (checked to full double-precision floating-point accuracy in `reproduce.py`). |
| **`MEASURED (Audited)`** | Reproducible empirical outcome from a pre-registered, version-locked suite (`R-X11–R-X15`) on fresh disjoint random worlds, verified by full bit-exact replay and an independent cold-start audit. |
| **`PRELIMINARY / EXPLORATORY`** | Reproducible early empirical study (`R-X9`, `R-X10`, where audited replay covered spot-check trajectories rather than every archive file) or post-run diagnostic forensics (such as wave-spectrum checks) not pre-registered as a primary endpoint. |
| **`HYPOTHESIS`** | Falsifiable theoretical frontier not yet solved—specifically Gap 4 (oscillatory wave operators and critical-strip duality), which remains strictly deferred. |
| **`FALSIFIED / RETIRED`** | Ideas, controls, or protocols tested and honestly refuted (such as flat circular rotations, bulk-spread shadow protection, and temporary repulsion cooling), kept permanently in public view. |

---

## 1. The Puzzle: Can Physics Discover Arithmetic From Scrambled, Lying Facts?

Imagine someone hands you a heavy wooden box filled with unlabeled clay tokens. Each token is stamped with a meaningless icon—a diamond, a circle, a triangle, a square, a star—thirty tokens in all. Nobody tells you that these tokens are secretly the numbers `0, 1, 2, ..., 29` (or `1, 2, ..., 30`). You are given no number line, no ruler, no hint of "bigger" or "smaller," and no names for any operations.

Instead, the box contains a messy pile of index cards. Each card records a single bare observation about two anonymous mechanical rules called **Rule A** and **Rule B**:

- *"When I applied Rule A to diamond, out came circle."*
- *"When I applied Rule B to circle, out came triangle."*
- *"When I applied Rule A to triangle, out came square."*

To make the puzzle genuinely hostile, we mix in **20–25% outright lies** (measured relative to the honest cards, so roughly one in five or six cards in the shuffled deck is fake): someone scribbled a random wrong destination, shuffled those false cards into the pile, and threw away the key. Then the box-maker holds back a **sealed envelope of unseen test questions**—*"What happens if you apply Rule A to square, and then Rule B to whatever comes out?"*—and asks whether you can discover the hidden shape of arithmetic purely from the surviving physical consistency of the deck.

At first glance, that sounds like a job for a neural network trained via gradient backpropagation over thousands of labeled examples, or a discrete logic engine handed the textbook axioms of arithmetic. **We use neither.** There are zero neural networks, zero backpropagation passes, zero training labels, zero discrete logic solvers, and zero built-in knowledge of what addition, multiplication, primes, or logarithms are. Our question is strictly physical and geometric:

> **Can a living coupled-oscillator lattice—governed by one continuous-time law of Coherence Ascent—precipitate the natural geometry of arithmetic straight out of scrambled, lie-corrupted observations?**

Before we build the instrument, notice a subtle trap that makes this puzzle surprisingly deep. Suppose the box only contained *multiplication* cards (no addition). Earlier formal proofs in this program (`PrimeSymmetry.lean`, `PROVEN (Lean 4)`) showed that pure multiplication suffers from **prime amnesia**: swap every appearance of `2` and `3` (which automatically swaps `4` and `9`, `8` and `27`, while keeping `6` fixed), and *every single multiplication fact in the universe remains completely true*. Multiplication alone cannot tell which prime is smaller—nor can any fixed finite-dimensional space hold infinitely many symmetric primes without collapsing them (`FiniteDimension.lean`, `PROVEN (Lean 4)`).

What shatters prime amnesia is the simplest childhood clash in all of mathematics: **addition and multiplication do not commute.** Start at `5`. Step forward by one (`+1`) and *then* double (`×2`), and you land on `12`. Double *first* and *then* step forward by one, and you land on `11`. To reach `12` along the second path, you have to take **one extra step**. Try tripling instead of doubling: stepping first and tripling lands two steps ahead of tripling first and stepping after. Writing $S$ for the unit step ($x \mapsto x+1$) and $M_p$ for multiplication by $p$ ($x \mapsto px$), and reading composition `∘` right-to-left ($M_p \circ S$ means *"step first, then multiply"* while $S^p$ means *"take $p$ steps in a row"*):

$$M_p \circ S \;=\; S^p \circ M_p.$$

That single non-commuting equation (`Operations.lean`, `PROVEN (Lean 4)`) acts like an invisible tuning fork hidden inside the index cards. Even when every token's name is erased, counting how many extra Rule-A steps separate `Rule B after Rule A` from `Rule A after Rule B` uniquely pins the exact numerical value of the multiplier $p$. The rest of this paper tells the story—both the mathematical breakthroughs and the stubborn failures—of turning that tuning fork into a living physical lattice.

---

## 2. How Numbers Become a Living Oscillator Lattice

If you have never encountered a "living oscillator lattice," the phrase can sound formidable. In reality, the entire machine is built out of **four everyday mechanical pieces** (shown step by step in **Figure 1**). Once you can picture those four pieces moving together, every equation that follows becomes transparent.

![Figure 1: Four-step pipeline turning anonymous symbols and lie-corrupted facts into a living oscillator lattice.](figures/fig1_living_lattice_mechanism.png)

*Figure 1. **Turning unlabeled numbers into a living physical lattice.** Step 1 feeds scrambled anonymous transition cards (mixed with 20–25% planted lies relative to true edges) into the lattice. Step 2 assigns every token a movable compass arrow $Q$, every rule one shared gauge dial $R$, every observed card a living Coherence Learning Rule (CLR) spring $K$, and every pair of arrows exponential personal space (`InfoNCE`). Step 3 plots the exact Bessel drift law at coordination $r = 5$: true edges ($c > 4/r = 0.80$) climb to a stable positive resting bond ($K^*(c = 0.98) \approx 1.39$; $K^*(c = 1) \approx 1.474$), while planted lies ($c < 4/r$) experience strictly negative drift everywhere and starve toward zero. Step 4 previews the emergent non-commuting twist, logarithmic stretching, nearest-arrow readout, and multi-prime horizon laws developed across Sections 3–7.*

### 2.1 The Four Physical Pieces (Plain-English Picture)

1. **Every anonymous number becomes a movable compass arrow (`Q` — Site States).**  
   Take each unlabeled token from the box and give it a unit-length needle $Q_i$ resting on the unit sphere in $D$-dimensional space, $S^{D-1} \subset \mathbb{R}^D$ (just as the 2D surface of an ordinary 3D ball is the 2-sphere $S^2$, the surface of a $D$-dimensional ball is $S^{D-1}$). When we break out of finite remainder clocks onto the open number line in Section 5, each token instead gets a free bead $z_i = (x_i, y_i)$ on a flat 2D tabletop ($\mathbb{R}^2$). At time $t = 0$, every arrow starts pointing in a completely random direction. Nobody tells the arrows where `0` is, where `1` is, or who sits next to whom.

2. **Every anonymous rule becomes one shared mechanical dial (`R` — Gauge Operators).**  
   Give **Rule A** one shared smooth rotation $R_A \in SO(D)$ and **Rule B** one shared smooth rotation $R_B \in SO(D)$—where **$SO(D)$** means rigid rotations *without* mirror flips (as opposed to **$O(D)$**, which also permits mirror reflections turning a left glove into a right glove). On the open plane in Section 5, each rule instead gets a shared stretch-and-shift dial $g_a(z) = e^{\lambda_a} z + (b_a, 0)$. The decisive constraint is that **one single dial turns every arrow in the room simultaneously.** If Rule A really means "add 1," then turning dial $R_A$ must carry `0`'s arrow to `1`'s arrow, `1`'s to `2`'s, and `2`'s to `3`'s all at once. A single lie ("Rule A carries `2` to `19`") immediately fights the consensus of every honest card sharing dial $R_A$.

3. **Every observed fact becomes a living self-adjusting bond (`K` — Coherence Learning Rule, $dK/dt \neq 0$).**  
   Whenever an index card says *"Rule $a$ carried token $u$ to token $v$,"* we wire a living bond of positive strength $K_e(t) > 0$ connecting the dial-rotated arrow $R_a Q_u$ to the destination arrow $Q_v$. At fixed $K$, this bond pulls the two arrows together like an elastic spring; unlike a passive metal spring, however, its strength continuously evolves over time ($dK/dt \neq 0$) under Foundation's **Coherence Learning Rule (`CLR`)**. Every bond measures how closely its endpoints agree using their **dot product** (the cosine of the angle between unit arrows):
   $$c_e \;=\; \langle Q_v, R_a Q_u \rangle \in [-1, 1],$$
   where $+1$ means pointing in the exact same direction ($0^\circ$ apart), $0$ means perpendicular ($90^\circ$), and $-1$ means directly opposite ($180^\circ$). The bond compares that alignment against an automatic metabolic upkeep tax. When the card fits the emerging crystal, the bond drinks coherence and grows strong; when the card is a lie fighting the shared dial, it cannot pay its upkeep and **starves itself toward zero**. Nobody ever labels a card as a lie; lies starve inside the physics.

4. **Every number gets personal space (`V_InfoNCE` — Boltzmann Self-Distinguishability).**  
   Without one final force, the bonds would discover an embarrassing cheat: crush *every single arrow* onto the exact same point on the sphere and set every dial to "do nothing" ($R_a = I$). Every bond would report 100% alignment ($c_e = 1$), yet every distinction between numbers would be erased! Even worse, as Section 4 reveals, ordinary "spread the cloud out" forces still allow multiple distinct numbers to pile onto identical spots in a symmetrical shadow. To forbid collisions, every pair of arrows feels a smooth, rotation-invariant exponential push (`InfoNCE`, borrowed from statistical mechanics' Boltzmann weights $e^{\beta\langle Q_i, Q_j\rangle}$) that strongly repels near-identical arrows while barely disturbing well-separated ones.

> **How the lattice actually answers a sealed-envelope question (`B(A(◆)) = ?`):**  
> Once the arrows, dials, and living bonds finish settling, we open a held-out test card and read the answer directly from the geometry. Take diamond's settled compass arrow $Q_\blacklozenge$, spin it with Rule A's settled dial ($R_A Q_\blacklozenge$), then spin the result with Rule B's settled dial ($R_B R_A Q_\blacklozenge$). **Whichever token's settled arrow points closest to that landing spot** (highest cosine overlap) is the lattice's answer! On the open plane in Section 5, we apply $g_A$ then $g_B$ to diamond's bead and pick the nearest bead. Throughout this paper, a **"world"** is one independent scrambled puzzle box, a **"replicate"** is one random initial arrow toss on that box, a **"gate"** is an all-or-nothing bundle of pre-registered checks, and **`pp`** means percentage points.

### 2.2 Putting the Four Pieces Into One Unified Law

All four pieces—arrows $Q$, shared dials $R$, living bonds $K$, and personal space $V_{\mathrm{InfoNCE}}$—are governed by **one single height function (scalar landscape)**, the $O(D)$-invariant **Faithful Free Coherence Capital** (`FaithfulGaugeCoherenceCapital.lean`, `PROVEN (Lean 4)`):

$$F_{\mathrm{faithful}}(Q, R, K) \;=\; \underbrace{\sum_{e=1}^{E} \Big( K_e \langle Q_{\mathrm{dst}(e)}, R_{\mathrm{op}(e)} Q_{\mathrm{src}(e)} \rangle \;-\; U_r(K_e) \Big)}_{\text{Living bonds (alignment payoff minus upkeep tax)}} \;-\; \underbrace{\frac{\gamma_1}{2}\Big\|\sum_{i=1}^{N} Q_i\Big\|^2 \;-\; \frac{\gamma_2}{4}\frac{N^2}{\mathrm{PR}(G(Q))}}_{\text{Bulk centering \& directional spread}} \;-\; \underbrace{\frac{\gamma_d}{\beta}\sum_{i=1}^{N}\log\!\left(\frac{1}{N}\sum_{j=1}^{N} e^{\beta \langle Q_i, Q_j \rangle}\right)}_{\text{Personal space } V_{\mathrm{InfoNCE}} \text{ (forbids collisions)}}.$$

Here each observed card $e$ carries source token $\mathrm{src}(e)$, destination $\mathrm{dst}(e)$, and rule $\mathrm{op}(e)$; $G(Q)_{ij} = \langle Q_i, Q_j \rangle$ is the **Gram matrix** collecting all pairwise arrow overlaps; $\mathrm{PR}(G) = (\mathrm{Tr}\,G)^2 / \mathrm{Tr}(G^2) = N^2 / \sum_{i,j} \langle Q_i, Q_j \rangle^2$ is the **participation ratio** (effectively counting how many independent directions the cloud spans); $\gamma_1, \gamma_2, \gamma_d$ weight centering, bulk spread, and personal space; and $\beta > 0$ sets the **sharpness** (inverse temperature) of personal space. The bond upkeep potential $U_r(K)$ is defined by its exact derivative

$$U_r'(K) \;=\; \frac{2 K / r}{R_0(K)}, \qquad R_0(K) \;=\; \frac{I_1(K)}{I_0(K)},$$

where $R_0(K)$—the ratio of modified Bessel functions of the first kind—is simply a smooth S-shaped curve rising from $0$ at $K = 0$ toward $1$ at large $K$, and $r > 4$ is the lattice's coordination parameter (e.g., $r = 5$ sets the immune threshold at $4/r = 0.80$).

We then let all three sectors **climb this single landscape smoothly over time** (an ordinary differential equation, or smooth motion law). In plain words: each arrow nudges uphill along the sphere, each dial twists in the direction its weighted bonds pull, and each bond grows or starves depending on whether its alignment beats the upkeep curve:

- **Site arrows ($Q$):** $\dot Q_i = \Pi_{T_{Q_i} S^{D-1}}\!\left(\nabla_{Q_i} F_{\mathrm{faithful}}\right)$ (tangent uphill step on the sphere).
- **Shared gauge dials ($R$):** $\dot R_a = \eta_R \Omega_a R_a$, where $\Omega_a = \tfrac{1}{2}(M_a R_a^\top - R_a M_a^\top)$ is the skew-symmetric rotation torque from the bond-weighted cross-covariance $M_a = \sum_{e:\,\mathrm{op}(e)=a} K_e Q_{\mathrm{dst}(e)} Q_{\mathrm{src}(e)}^\top$.
- **Living CLR bonds ($K$):** $\dot K_e = \eta_K R_0(K_e)\big(c_e - U_r'(K_e)\big) = \eta_K \big(c_e R_0(K_e) - 2 K_e / r\big)$.

Two machine-checked theorems in `Foundation/Rung0_Substrate/FaithfulGaugeCoherenceCapital.lean` (`PROVEN (Lean 4)`) anchor this continuous-time system:

1. **Exact Three-Sector Monotone Ascent with Automatic Positivity (`faithful_gauge_clr_ascent_pointwise`, `faithful_gauge_clr_ascent_on_interval`):** Starting from positive bonds $K_e(0) > 0$, every bond stays strictly positive on any finite horizon $[0, T]$ (discharged automatically via $|c_e| \le 1$ and `JointCoherenceAscent.clr_coupling_pos`), and Free Coherence Capital never drops:
   $$\frac{d F_{\mathrm{faithful}}}{dt} \;=\; \sum_{i=1}^{N} \|v_{Q_i}\|^2 \;+\; \sum_{a=1}^{M_{\mathrm{op}}} \eta_R \|\Omega_a\|_F^2 \;+\; \sum_{e=1}^{E} \eta_K R_0(K_e)\big(U_r'(K_e) - c_e\big)^2 \;\ge\; 0.$$
   At $D = 2, M_{\mathrm{op}} = 1, R \equiv I, \gamma = 0$, $F_{\mathrm{faithful}}$ reduces identically to the original $U(1)$ circle law `JointCoherenceAscent.freeCapital` (`faithfulGaugeCapital_u1_eq_freeCapital`).
2. **Built-In Immune Threshold (`faithful_betrayal_cauterization_and_resting_threshold`):** Because $\lim_{K \to 0^+} U_r'(K) = 4/r$ and $U_r'(K)$ rises strictly for $K > 0$, any bond with alignment $c_e < 4/r$ has strictly negative drift $\dot K_e < 0$ at **every** bond strength $K_e > 0$ (**Figure 1, Step 3**). Conversely, any aligned bond with $c_e > 4/r$ relaxes to a unique positive resting strength $K^*(r, c_e)$ (at $r = 5$: $K^*(c = 1) \approx 1.47427$; $K^*(c = 0.98) \approx 1.39$).

> **Honest Bridge Between Continuous Proof and Finite-Step Simulation:** The Lean theorems govern smooth continuous-time trajectories; numerical simulations integrate them via second-order midpoint steps (`RK2`) and exact orthogonal Cayley updates (retaining small numerical bond floors `1e-9`/`1e-12` in early studies `R-X9–R-X11` and running strictly unclamped with positivity assertions across `R-X12–R-X15`, with documented Nematic scaling and additive maintenance-reference offset). Crucially, ascending capital does **not** automatically prove that random initial guesses will find faithful arithmetic—so every empirical claim below is tested out-of-sample across seven pre-registered, independently audited suites.

---

## 3. The Non-Commutative Clash and Self-Starving Lies

Our first study (`R-X9`, `124` confirmatory worlds across modular prime clocks $\mathbb{F}_{13}, \mathbb{F}_{19}, \mathbb{F}_{17}, \mathbb{F}_7$ and composite 15-hour clock $\mathbb{Z}_{15}$, backed by `39` verified Lean 4 declarations in `ArithClash.lean`) tested whether the living three-sector lattice could uncover the non-commuting twist of clock arithmetic from scrambled, lie-corrupted cards.

### Why a Flat Clock Face Breaks Instantly (`PROVEN (Lean 4)`)

Suppose you try to host both addition ($+1$) and multiplication ($\times g$) on an ordinary 2D circle—a flat clock face rotated by $SO(2)$. Every 2D rotation commutes with every other 2D rotation: turning $30^\circ$ then $45^\circ$ equals turning $45^\circ$ then $30^\circ$. Plug $R_\times R_+ = R_+ R_\times$ into the clash law $R_\times R_+ = R_+^g R_\times$, cancel $R_\times$, and you get

$$R_+^{\,g-1} \;=\; I.$$

On any prime clock $\mathbb{F}_p$ with multiplier $g \not\equiv 1 \pmod p$, $p$ shares no common divisor with $g - 1$, forcing $R_+ = I$ identically (`abelian_prime_field_collapse`, `so2_gauge_collapse`, `PROVEN (Lean 4)`). **Flat circular geometry cannot represent addition and multiplication simultaneously** without crushing the entire clock to a single motionless dot.

How does a higher-dimensional sphere escape that trap? **Picture a 7-hour clock ($\mathbb{F}_7$) with doubling ($\times 2$):** give each number a dashboard of **three flat wristwatches** ticking at speeds `1×`, `2×`, and `4×` (3 watches × 2 coordinates = 6 coordinates, placing each arrow on the unit sphere $S^5 \subset \mathbb{R}^6$, rotated by $SO(6)$). Token `1` reads `(1, 2, 4)`. Stepping forward by `+1` ticks the three watches by `+1, +2, +4` (mod 7), turning `(1, 2, 4)` into `(2, 4, 1)`—token `2`. Now look at **doubling (`×2`)**: it does **not** tick a single watch hand! It simply **slides the three watches one slot to the left**, carrying `(1, 2, 4)` straight to `(2, 4, 1)`! Because shuffling watches changes which speed each arrow rides on, $R_\times R_+ R_\times^\top = R_+^g$ holds *exactly* (`so6_galois_exact_witness`, `so6_nonabelian_curvature`, `PROVEN (Lean 4)`), and the gauge twist uniquely identifies the hidden multiplier $g$ (`multiplier_unique_from_gauge_conjugation`).

### What Happened When We Turned the Lattice On (`PRELIMINARY / EXPLORATORY`, Audited)

Starting from random arrows, random rotations, and uniform bonds on lie-corrupted prime clocks ($\mathbb{F}_{13}$ and $\mathbb{F}_{19}$, `n = 60`), the living $SO(6)$ lattice discovered the non-Abelian twist and outperformed all `11` registered controls:

- **Arithmetic discovery under lies:** Live $SO(6)$ reached **`96.60%`** held-out and unseen-composition accuracy and **`95.0%`** exact multiplier recovery, compared with **`4.70%`** for flat living oscillators (no gauge dials), **`9.12%`** (`0%` multiplier recovery) for flat circular $SO(2)$, **`56.75%`** for frozen bonds (`frozen_k`), **`66.55%`** for ungated CLR, **`11.82%`** for spectral Procrustes, and **`64.68%`** for Huber IRLS (all `11/11` paired Holm-adjusted tests $p_{\mathrm{Holm}} \le 1.1 \times 10^{-4}$).
- **Self-starving lies and causal bond memory:** Without a single lie label, the living springs ranked honest cards vs. planted lies at **`AUROC = 0.9886`** (where `0.50` is a coin flip and `1.00` is perfect separation) and starved the lie-to-true bond weight ratio down to **`0.0476`**. Even more decisively, when we paused mid-run, froze the springs, and **scrambled the exact same set of spring weights onto different cards** (same histogram, bit-identical sorted weights per rule), accuracy plunged from **`94.81%`** (preserved placement) to **`36.82%`** (scrambled placement, **`57/60` wins** [`57W / 2L / 1T` across `n = 60` worlds; `60/60` byte-identical fork custody], $p_{\mathrm{Holm}} = 3.0 \times 10^{-5}$). The *locations* of the living springs store real causal memory.
- **Mirror-twist parity and anonymous multipliers ($\mathbb{F}_7$, `n = 32`):** When all three prime multipliers `{×2, ×3, ×5}` acted simultaneously on anonymous $\mathbb{F}_7$ in $SO(6)$, `×2` hit **`100.0%`** while `×3` and `×5` fell to **`18.75%`**. Why? Algebraically, `×2` cycles the three clock planes while preserving every clock's spin direction ($\det = +1 \in SO(6)$), whereas `×3` and `×5` also reverse the spin direction of an odd number of clocks—making them **orientation-reversing mirror twists** ($\det = -1 \notin SO(6)$)! Granting the sphere **one spare parity axis** ($SO(6) \to SO(7)$, `crt_neg_det_lifts_to_SO`, `PROVEN (Lean 4)`) gave those mirror twists an extra axis to flip simultaneously, lifting exact anonymous `{×2, ×3, ×5}` recovery from **`26/32`** to **`32/32 (100.0%)`** ($p_{\mathrm{Holm}} = 2.79 \times 10^{-9}$ vs. $SO(2)$ `0/32`; numerical ordering then follows directly from the decoded multiplier identities on tested $\mathbb{F}_7$, without claiming general primality discovery).

### Two Honest Failures That Propelled the Next Breakthrough (`FALSIFIED / RETIRED`)

`R-X9`'s strict six-gate conjunction honestly **failed** (`4/6` gates passed):
1. **Memoryless robust flows narrowed lookup accuracy (Gate 3):** A continuous Huber gauge flow slightly edged live top-1 lookup accuracy (`97.54% vs 96.60%`, secondary $p = 0.707$) and Tukey flow missed the accuracy cutoff ($p_{\mathrm{Holm}} = 0.0108$ due to two $\mathbb{F}_{19}$ reversals)—even though Huber left lies **`4.9×` stronger** (`0.232` vs `0.048`) and suffered **`2.4×` mean / `14.1×` median worse commutator error** ($p_{\mathrm{Holm}} = 5.56 \times 10^{-3}$). Living CLR excelled at geometric fidelity and lie starvation, not universal top-1 lookup over robust flows.
2. **Composite shadow collapse on $\mathbb{Z}_{15}$ (Gate 5):** On the composite 15-hour clock $\mathbb{Z}_{15} = \mathbb{Z}_3 \times \mathbb{Z}_5$, live $SO(6)$ averaged only `75.76%` (below its `80%` floor). Post-run Fourier forensics (`PRELIMINARY / EXPLORATORY`) revealed three endpoint families: `10/16` spotless `100%` Chinese Remainder Theorem (CRT) crystals, `3/16` frustrated 6D states (`54.4%`), and **`3/16` mod-5 or near-mod-5 shadows (`16.3%`)** that packed `99.9996%` of their wave energy onto a 5-hour ring—satisfying every visible equation by collapsing each triple `{x, x+5, x+10}` onto one arrow while silently erasing the prime factor `3`.

That composite failure posed the next decisive question: **why did our coherence law allow three distinct numbers to pile onto one spot without protesting?**

---

## 4. Why Ordinary Coherence Goes Blind to Collapse — And the One-Law Cure

### 4.1 The Stacked-Chairs Illusion (Why Bulk Spread Goes Blind, `PROVEN (Lean 4)`)

Imagine seating five people evenly around a circular dining table so the room looks completely balanced. Now stack **three people onto every chair**—fifteen people in total, squeezed onto only five chairs. If you measure only the *center of mass* (dipole centering) and the *overall directional balance* (the nematic covariance matrix and its participation ratio $\mathrm{PR}(G)$), can you tell the collapsed five-chair pile apart from a genuinely spaced fifteen-chair table?

**No—not by a single decimal place.** In `Foundation/Rung0_Substrate/FaithfulGaugeCoherenceCapital.lean` (`PROVEN (Lean 4)`), theorem `nematic_participationRatio_and_quotient_blindness` proves that for **every** regular $m$-to-$1$ quotient collapse $Q_{\mathrm{sh}} = Q_0 \circ f$, the mean vector, the nematic covariance, and the participation ratio remain **strictly identical**:

$$\mathrm{PR}\big(G(Q_{\mathrm{sh}})\big) \;=\; \mathrm{PR}\big(G(Q_0)\big).$$

That explains `R-X9`'s mod-5 collapse completely: bulk directional spread ($\mathrm{PR}(G)$) and older spectral capital $C_p = A \cdot \mathrm{PR}(G)^p$ assign **zero penalty** to collapsing a composite clock onto one of its factors!

Now compare that with full log-sum-exp Boltzmann self-distinguishability (`V_InfoNCE`). When $m$ distinct numbers sit on the same arrow, each one sees $m$ identical self-matches ($e^{\beta \cdot 1}$) instead of just $1$. Theorem `infonce_shadow_gap_and_log_factor_erasure_law` (`PROVEN (Lean 4)`) proves that relative to any faithful crystal with distinct-number overlap $\le c_{\max} < 1$, collapsing $m$-to-$1$ charges a strict per-site erasure tax:

$$\Delta V_{\mathrm{InfoNCE}} \;\ge\; N \frac{\gamma_d}{\beta}\Big(\log m \;-\; \log\!\big(1 + (N - 1)e^{\beta(c_{\max} - 1)}\big)\Big).$$

At sharp personal-space inverse temperature $\beta$, the second term vanishes exponentially and the per-site erasure tax becomes simply **$\frac{\gamma_d}{\beta} \log m$**. Along a primorial tower $P_k = \prod_{j=1}^k p_j$, erasing prime factors one by one adds strictly via unique factorization (`PrimeTower.lean`, `primorial_tower_chebyshev_infonce_law` for the single-step $p\cdot P$ bound and $\log 30 = \log 2 + \log 3 + \log 5$, iterating Foundation's pairwise $\log(q_1 q_2) = \log q_1 + \log q_2$ law to Chebyshev's $\vartheta(p_k) = \sum_{j \le k}\log p_j$—explicitly an elementary logarithm identity, **not** a proof of the Prime Number Theorem).

### 4.2 First Victory and the Hidden Cold-Floor Trap

Adding `V_InfoNCE` to the living lattice in `R-X10` (`160` confirmatory worlds, `33` Lean declarations in `FaithfulCrystal.lean`, `3/6` gates passed, `PRELIMINARY / EXPLORATORY` audited) immediately broke the shadow-collapse barrier:

- **Shadow elimination on 3D symmetries and composites:** Across the non-arithmetic 3D symmetry groups of a tetrahedron ($A_4$, 12 rotations) and a cube ($S_4$, 24 rotations tested in $SO(6)$ on three partial group relations; `n = 40`), ordinary Nematic repulsion collapsed **`38/40 (95.0%)`** of worlds into primary quotient shadows (on $A_4$, `344/560` Nematic queries had top-two margins below `1e-8`, making answers numerically indistinguishable!), whereas living `InfoNCE` logged **`0/40 (0%)`** primary shadows ($p_{\mathrm{Holm}} = 8.73 \times 10^{-11}$; `97.15% vs 86.04%` accuracy; secondary all-observation shadow rate `0/40` in both arms because rejected lies depress raw alignment). On clean composite $\mathbb{Z}_{15} + \mathbb{Z}_{21}$, `InfoNCE` cut primary shadows from `3/40` to **`0/40`** (`95.16%` accuracy).
- **Corrupted primes, curvature jolts, betrayals, and 3D causal memory:** Living `InfoNCE` hit **`100.0%` (`32/32`)** on corrupted $\mathbb{F}_{13}/\mathbb{F}_{19}$ (`11.1×` lower mean commutator error and `31.5×` lower lie retention than Huber flow). On online perturbations (Gate 4, `8/8` tests passed across `2` kick + `6` betrayal checks), it snapped functionally back from violent curvature kicks up to gauge freedom (`81.50% → 100.0%`, commutator error `2.17 → 1.96e-6`) and cauterized online betrayals of previously trusted bonds (`98.20%` accuracy, betrayed-to-true bond ratio `0.092` vs. Huber `0.347`, honestly noting two imperfect $\mathbb{F}_{13}$ worlds—world 0 at `43.59%` with one surviving betrayed bond `0.851`, plus world 10). On 3D symmetry, mid-run bond scrambling again dropped accuracy from **`95.10%`** preserved to **`57.07%`** scrambled ($p_{\mathrm{Holm}} = 3.0 \times 10^{-5}$; ordinary living endpoint `AUROC = 0.9983`, `preserved_k_held = 0.9943`, `live_fork = 0.9963`).

Yet when we scaled up to denser three-prime clocks ($\mathbb{Z}_{30} = 2\cdot 3\cdot 5$ in 8D) in `R-X11` and `R-X12`, **quotient collapse returned!** In `R-X12`, temporarily boosting `InfoNCE` repulsion and cooling it back down to a shallow constant floor ($\gamma_{d,\mathrm{cold}} = 0.50$) produced a stark bimodal split on the coupled finite clock: `10/16` worlds hit a spotless `100%` (worst distinct-number overlap $\le 0.725$), while **`6/16` worlds collapsed to overlap $\ge 0.999999$**—two distinct numbers squeezed within $0.08^\circ$ of each other! In one revealing world (seed `500098`), target alignment hit `0.99999985` while picking the wrong number `17/20` times.

Why did `InfoNCE` give way once it cooled to $\gamma_d = 0.50$? The energy tug-of-war was plain: **the attractive pull of the springs grows linearly with average graph degree $\bar{d}$ (how many springs tug on each symbol) and with the resting spring strength $K^*(r)$, whereas a fixed constant $\gamma_d = 0.50$ does not.** When more operations and corrupted cards pull on every symbol, a shallow flat push loses the tug-of-war—making a five-fold shadow cheaper in capital than rejecting the lies.

### 4.3 The One-Law Autonomous Equilibrium Cure (`MEASURED (Audited)`)

In `R-X13` (`PrimeTowerEquilibrium.lean`, `15` declarations, `137` worlds) and `R-X14` (`PrimeLadderPhase.lean`, `21` declarations, `193` worlds), we retired temporary compact repulsion cooling (`FALSIFIED / RETIRED`) and replaced it with **one constant, zero-work equilibrium law** (no mid-run knob-turning, $\dot W \equiv 0$, with living CLR active from $t = 0$):

$$\gamma_{d,\mathrm{eq}} \;=\; \alpha_{\mathrm{eq}} \cdot \bar{d} \cdot K^*(r), \qquad \alpha_{\mathrm{eq}} = 0.25, \quad \beta = 12, \quad r = 5.$$

Our Lean 4 packets (`PROVEN (Lean 4)`) proved conditional global quotient dominance on `Foundation.faithfulGaugeCapital` (over ideal aligned witnesses with resting/starved bonds and $\ge m$ coincident sites per shadow site): extensive size $N$ cancels out of the degree-scaled balance, while each composite clock's **intrinsic geometric crowding $c^*(N)$** (the worst-case overlap of its stacked prime rings) sets an exact monotone susceptibility order across the four-step composite ladder:

$$c^*(30) = \tfrac{29}{59} \;(0.492) \;<\; c^*(42) = \tfrac{43}{85} \;(0.506) \;<\; c^*(66) = \tfrac{71}{137} \;(0.518) \;<\; c^*(70) = \tfrac{81}{151} \;(0.536).$$

Notice a sharp geometric test baked into the top two rungs: $\mathbb{Z}_{70} = 2\cdot 5\cdot 7$ lives in **fewer** dimensions (`12D`, using $\sum(p_j - 1) + 1$ with one spare parity axis—Section 7.1 explains this `+1` dimension) than $\mathbb{Z}_{66} = 2\cdot 3\cdot 11$ (`14D`), yet its crowding $c^*(70) = 81/151$ is **higher** because `5` and `7` are closer together than `3` and `11`. If collapse follows our formal crowding law rather than raw dimension count, the old shallow push ($\gamma_d = 0.50$) should break down *even harder* on $\mathbb{Z}_{70}$ than on $\mathbb{Z}_{66}$.

**Figure 2A** displays the audited result across all `64` ladder worlds (`R-X14` Gate 3, `MEASURED (Audited)`):

- Under the **fixed shallow push ($\gamma_d = 0.50$)**, operational collapse (two distinct numbers squeezed within $18^\circ$, i.e., maximum overlap $\ge 0.95$) climbed in **strict formal $c^*(N)$ order—right across the `14D → 12D` inversion**:
  $$\mathbb{Z}_{30}: \mathbf{43.8\%}\;(7/16) \;\longrightarrow\; \mathbb{Z}_{42}: \mathbf{75.0\%}\;(12/16) \;\longrightarrow\; \mathbb{Z}_{66}: \mathbf{81.2\%}\;(13/16) \;\longrightarrow\; \mathbb{Z}_{70}: \mathbf{87.5\%}\;(14/16),$$
  totalling **`46/64 (71.9%)`** collapsed worlds.
- Under the **degree-scaled autonomous law ($\alpha_{\mathrm{eq}} = 0.25$)**, collapse dropped to **`0/64 (0%)`** across the entire ladder (pooled held-out gain **`+49.79 pp`**, $p_{\mathrm{Holm}} = 1.28 \times 10^{-13}$; collapse reduction **`-71.88 pp`**, $p_{\mathrm{Holm}} = 1.28 \times 10^{-13}$; outperforming bulk Nematic by **`+93.92 pp`** and circular Abelian by **`+36.23 pp`**).
- Sweeping $\alpha_{\mathrm{eq}} \in \{0.03, 0.08, 0.15, 0.25, 0.45\}$ (`R-X14` Gate 4, `n = 24`) mapped the empirical transition region directly: collapse fell smoothly from **`66.7% → 8.3% → 0% → 0% → 0%`** on $\mathbb{Z}_{42}$ and **`75.0% → 16.7% → 8.3% → 0% → 0%`** on $\mathbb{Z}_{70}$ (with exploratory $\alpha = 0.45$ vs. $0.25$ held accuracy identical at `0.00 pp`, noting an empirical transition region rather than a proven sharp critical point).
- Across dedicated confirmation batches, the single equilibrium law closed `R-X12`'s compact failure (`98.26%` clean, `97.22%` corrupt, lie-to-true spring ratio `0.0272`, `6/6` wins $p_{\mathrm{Holm}} \le 2.29 \times 10^{-5}$), hit **`100.0%`** held-out and unseen-composition accuracy on all `32/32` high-degree $\mathbb{Z}_{30}$ (`8D`) and $\mathbb{Z}_{42}$ (`10D`) worlds (`+46.04 pp` vs. Fixed `0.50` on $\mathbb{Z}_{42}$, `0/16` vs. `10/16` collapses), and closed the remaining $\mathbb{Z}_{30}$ tail contrast on `48` fresh worlds (`98.33%` held-out, **`0/48` vs. `19/48 (39.6%)`** Fixed collapses, `+21.83 pp`, $p_{\mathrm{Holm}} = 1.91 \times 10^{-6}$).

Across all **`312`** core high-degree, composite-ladder, coupled adelic, and cyclotomic-horizon primary worlds at $\alpha_{\mathrm{eq}} = 0.25$ (`R-X13` Gates 3 & 6: `0/32 + 0/20`; `R-X14` Gates 2–5: `0/184`, max overlap $\le 0.9172$; `R-X15` Gates 2–5: `0/76`, max overlap $\le 0.9144$), collapse occurred **`0/312` times**. Including `R-X13`'s sparser 3-operation Gate 2 (`0/16` clean; `1/20` corrupted world, seed `600040`, reached max overlap `0.9632` with `66.7%` held-out accuracy) gives **`1/348 (0.29%)`** across every degree-scaled compact/adelic cohort (full scope caveats consolidated in Section 8.2). Yet keeping all `70` numbers cleanly separated on $\mathbb{Z}_{70}$ was not the whole story—a subtler geometric wall was quietly waiting at the top of that ladder, which we confront in Section 7.

![Figure 2: Composite-ladder collapse cliff, cross-scale adelic rescue, and non-destructive online fiber growth.](figures/fig2_collapse_and_adelic_healing.png)

*Figure 2. **Collapse immunity, cross-scale healing, and non-destructive growth (loaded directly from archived receipts).** **(A)** Across the four-modulus composite ladder (`R-X14` Gate 3, $n = 64$), the fixed shallow push ($\gamma_d = 0.50$) collapses in strict formal crowding order $c^*(N)$—rising from `43.8%` to `87.5%` right across the `14D → 12D` inversion—while the zero-work degree-scaled law ($\alpha_{\mathrm{eq}} = 0.25$) logs `0/64` collapses. **(B)** On `48` fresh coupled adelic worlds (`R-X14` Gate 5), sharing living springs across scales rescues the lie-corrupted real line by `+9.93 pp` over decoupled crystals (`94.7% vs 84.8%`, `379×` cleaner shared weights) while holding `98.8%` finite-clock accuracy with `0/48` collapses (noting honestly that `R-X12` anneal slightly edges the real line at `97.3%` while collapsing on `10/48` finite clocks). **(C)** Online growth when prime $p = 5$ arrives on a settled $\mathbb{Z}_6$ crystal (`R-X11 → R-X12 → R-X13`): parity-lifted product-bundle growth with degree-scaled equilibrium moves straight into the ideal upper-right corner (`96.5%` inherited retention, `95.3%` new held-out accuracy, `1.67 pp` behind a fresh `9D` restart).*

---

## 5. Breaking Out of Clocks: Open Numbers, Emergent Logarithms, and Cross-Scale Adelic Healing

Everything so far lived on **finite remainder clocks** ($\mathbb{Z}_N$), where stepping forward eventually wraps back around to zero. What about the **open, infinite number line** $\{1, 2, 3, \dots\}$ where numbers never wrap around?

### 5.1 Why Spheres Cannot Stretch — And How Plane Stretches Force Exact $\log p$ (`PROVEN (Lean 4)`)

Every rigid rotation matrix $R \in O(D)$ preserves volume: $|\det R| = 1$, so $\log|\det R| = 0$ identically (`compact_ortho_zero_log_det_obstruction` in `PrimeTower.lean`, `PROVEN (Lean 4)`). **A rigid sphere can spin, but it cannot stretch.** Multiplication on the open number line is not a spin—it is a **scaling stretch** whose natural logarithmic step size is $\log p$.

To break out of clocks, we move each token from a sphere onto a flat 2D tabletop $z_i = (x_i, y_i) \in \mathbb{R}^2$, and replace each rotation dial with an orientation-preserving stretch-and-shift dial (the affine group $\mathrm{Aff}^+(\mathbb{R}) \subset PSL(2,\mathbb{R})$):

$$g_a(z) \;=\; e^{\lambda_a} z \;+\; (b_a, 0).$$

Why does the clash $g_{M_p} \circ g_S = g_S^p \circ g_{M_p}$ on these stretching dials force exact logarithms? You can watch the entire proof happen in three lines of elementary algebra (for $p = 2$, writing $s_a = e^{\lambda_a} > 0$ for the zoom factor):
1. **Match the total zoom** of *"step then double"* ($s_2 s_S$) against *"double then step twice"* ($s_S^2 s_2$): canceling leaves $s_S = 1$, so **$\lambda_S = \log 1 = 0$** (stepping must be a pure shift!).
2. **Match the total shift**: $s_2(z + b_S) + b_2 = s_2 z + s_2 b_S + b_2$ must equal $(s_2 z + b_2) + 2 b_S$. Whenever $b_S \neq 0$, canceling forces **$s_2 = 2 \implies \lambda_2 = \log 2$**—and for any prime $p$, **$\lambda_p = \log p$** (`affine_clash_forces_exact_log_prime`, `affine_full_gauge_invariance_of_log_scale`, `PROVEN (Lean 4)`) with **zero supplied ordering clues, zero supplied logarithms, and zero free scale constant**.
3. **Pin the hidden origin (`0`):** Every stretch $z \mapsto p z + b_p$ zooms radially outward from one single unmoving center point $u_0 = -b_p / (p - 1)$. Requiring two prime multipliers to commute ($g_{M_p} g_{M_q} = g_{M_q} g_{M_p}$) forces them to share that exact unmoving center—uniquely pinning **the number zero itself** (`affine_commuting_primes_unique_zero_and_number_line`) even when `0` never appears anywhere in the observation box!

### 5.2 Recovering `{1, ..., 30}`, $\log p$, and Causal Bond Memory Under `25%` Lies (`MEASURED (Audited)`)

We dropped this non-compact living lattice onto the unlabeled open integer window $\{1, \dots, 30\}$ (shared stepping $+1$, prime multipliers $\times 2, \times 3, \times 5$, zero labels, zero ordering clues, and `25%` planted lies relative to true edges = `24` lies mixed into `98` true edges). Because we gave the beads a full **2D tabletop `(x, y)`** instead of cheating with a pre-built 1D ruler, the transverse spread $\max |y|$ directly tests whether the beads spontaneously flattened onto a razor-straight 1D number line!

| Study Stage | Open `{1..30}` Corrupted Held-Out | Integer Order | Log-Scale Error ($\lambda$) | Transverse Flatness ($\max |y|$) | Key Finding & Control Contrast (`MEASURED (Audited)`) |
|---|---:|---:|---:|---:|---|
| **`R-X11`** (fixed scale width, `28` unique worlds: `8` clean + `20` corrupt reused in fork) | `90.3%` | `99.0%` | `0.198` | `0.0277` (clean `0.0158`) | Outperformed all `8/8` controls (`Frozen-K` `15.9%`, `Mult-Only` `23.0%`, `Compact SO(8)` `52.1%`/`21.0%`, `IRLS` `7.1%`, $p_{\mathrm{Holm}} \le 4.01 \times 10^{-5}$); missed 1 clean flatness check due to isolated boundary prime `29` folding sideways in 1 of 8 clean worlds. |
| **`R-X12`** (broad-to-sharp width cooling, `30` worlds: `10` clean + `20` corrupt) | `97.06%` | `99.97%` | `0.133` | `0.0065` (clean `3.34e-7`) | Cleared all `21/21` checks; clean `10/10` reached `100.0%` (matching uncooled `R-X11` clean parity `2.39e-7`, $p = 0.945$), while cooling significantly sharpened **corrupted transverse flatness $\max|y|$** (`0.00651` vs `0.01516`, `19/20`, exploratory $p = 2.00 \times 10^{-5}$; accuracy `97.06% vs 95.59%`, `4W/1L/15T`, $p = 0.188$; scale error `0.133 vs 0.157`, $p = 0.412$). Living ODE ran unclamped (classical non-ODE `IRLS` clips slopes to `[0.1, 20.0]`). |
| **`R-X13`** (unified suite, `20` unique corrupted open worlds reused in fork) | **`98.82%`** | **`99.68%`** | **`0.119`** | **`0.00068`** | Hit `90.71%` on unseen multi-step composites and `0.137`-unit hidden-zero spread; matched mid-run frozen-bond causal fork reached **`100.00%` preserved vs. `8.53%` scrambled** (`20/20`, $p_{\mathrm{Holm}} = 7.63 \times 10^{-6}$; log-scale error `0.0509` vs `0.6660`, replicating `R-X11`'s `93.82% vs 15.59%` and `R-X12`'s `97.65% vs 9.12%`). |

### 5.3 Cross-Scale Adelic Healing: Two Isolated Rooms Rescuing Each Other (`MEASURED (Audited)`)

In number theory, the **adelic** viewpoint examines an integer simultaneously at the ordinary real number line (the **Archimedean** place, measuring size) and at every finite prime clock ($\mathbb{Z}_p$, measuring remainders). Picture **two completely isolated rooms**: Room 1 holds beads on a 2D tabletop trying to build the open number line $\{1, \dots, 30\}$; Room 2 holds compass arrows on an 8D sphere trying to build the 30-hour clock $\mathbb{Z}_{30}$. The two rooms **never see each other's positions**—they share **only one living CLR spring $K_e(t)$ per index card**, whose upkeep responds to the joint alignment across both rooms (`PrimeTowerEquilibrium.lean` exact factor-of-2 shared-bond first law, `PROVEN (Lean 4)`).

After `R-X13` (`n = 20`) showed promising directional real-line rescue (`96.47% vs 84.12%`, `10W/0L/10T`, exploratory $p = 9.77 \times 10^{-4}$), a fresh `48`-world confirmatory batch (`R-X14` Gate 5, `14/14` checks passed, **Figure 2B**) locked down the mechanism:

- **Confirmatory Cross-Scale Real-Line Rescue:** Sharing living springs with the compact prime clock lifted the lie-corrupted real line by **`+9.93 pp`** over an identical decoupled real-line lattice (**`94.73%` vs. `84.80%`**, `22W / 1L / 25T`, $p_{\mathrm{Holm}} = 8.58 \times 10^{-6}$; outperforming Frozen-$K$ `43.26%` by `+51.47 pp`, $p_{\mathrm{Holm}} = 1.71 \times 10^{-12}$).
- **`379×` Cleaner Shared Springs:** Lies that briefly slipped past one room clashed sharply in the other, slashing the shared lie-to-true bond ratio **`379×`** (`379.18×`) from `0.04977` (decoupled) down to **`0.0001312`** (exploratory $p = 1.74 \times 10^{-13}$), with log-scale error `0.1053`, ordering `98.58%`, and local-to-real-line log-ratio consistency `0.202` (`286/288` valid pairs).
- **Finite-Place Closure & Honest Tradeoffs:** On the compact $\mathbb{Z}_{30}$ side, the coupled crystal reached **`98.75%`** held-out accuracy (alignment `0.9909`, **`0/48` collapses** vs. `10/48` under `R-X12` anneal, `+12.60 pp`, $p_{\mathrm{Holm}} = 0.00586$). Preserving full balance, two small exploratory tradeoffs remained: `R-X12` anneal slightly edged `R-X14` on the real line (`97.30% vs 94.73%`, `-2.57 pp`), the decoupled equilibrium clock slightly edged the coupled clock (`98.96% vs 98.75%`, `-0.21 pp`), and the real-line cooling schedule performs nonzero external work prior to entering post-cooling autonomous ascent.

---

## 6. Growing Fresh Dimensions Without Forgetting

So far, every lattice knew the size of its room before the experiment began. What if an organism does not know how many primes exist in advance? Suppose a living crystal starts life on a small 6-hour clock ($\mathbb{Z}_6 = \mathbb{Z}_2 \times \mathbb{Z}_3$) inside 4-dimensional space (unit sphere $S^3 \subset \mathbb{R}^4$, rotated by $SO(4)$—using $(2-1)+(3-1)+1 = 4$ dimensions including one parity axis) and settles peacefully. Then, mid-life, a brand-new prime factor **$p = 5$** enters the card stream, expanding the hidden world fivefold from $\mathbb{Z}_6$ to $\mathbb{Z}_{30}$.

### 6.1 Detecting an Unseen Prime: `20/20` InfoNCE vs. `0/20` Bulk Spread (`MEASURED (Audited)`)

The instant $p = 5$ arrives, five new symbols map onto each previously settled $\mathbb{Z}_6$ arrow—creating an exact regular $5$-to-$1$ quotient collision. Our Section 4 theorem predicts a stark experimental split:
- **Bulk spread ($\mathrm{PR}(G)$) sensor:** Completely blind—maximum shift $\le 1.78 \times 10^{-15}$ (floating-point rounding dust), firing on **`0/20` worlds** across `R-X11`, `R-X12`, and `R-X13`.
- **Full `InfoNCE` sensor:** Jumps by **exact $(\gamma_d/\beta)\log 5$ to 16 digits** (maximum discrepancy $\le 5.00 \times 10^{-16}$), firing cleanly on **`20/20` worlds** in every single study!

### 6.2 The Mirror-Reflection Obstruction and Parity-Lifted Product Bundles (`PROVEN (Lean 4)` + `MEASURED (Audited)`)

Sensing the new prime, however, was only half the battle. When `R-X11` simply bolted 4 fresh perpendicular dimensions onto the settled 4D crystal (`4D → 8D`), it preserved the inherited $\mathbb{Z}_6$ geometry remarkably well (`95.36%` retention vs. `2.91%` for a cold 8D restart) and beat staying frozen in 4D (`57.22% vs 23.89%`, `19/20`), yet trailed a cold 8D restart (`97.50%`) by an enormous **`40.3 pp` plasticity gap**!

Why did the newly grown 8D crystal seize up? `PrimeTowerAnneal.lean` (`PROVEN (Lean 4)`) proved a clean topological obstruction (`z5_doubling_matrix_orth_and_det_neg_one`, `block_direct_sum_det_obstruction_d8`): **doubling on the 4-dimensional $\mathbb{Z}_5$ fiber has determinant $-1$**—it is an improper mirror reflection! Because smooth rotations in $SO(8)$ cannot execute a single mirror flip, the only way a dial in $SO(8)$ could double the new $\mathbb{Z}_5$ wing was to *simultaneously mirror-flip the old $\mathbb{Z}_6$ wing* (two flips make one smooth rotation!), tearing apart old memories to learn the new prime.

The formal cure added two geometric pieces (evaluated conditionally on the explicitly declared developmental lineage map linking each new $\mathbb{Z}_{30}$ token to its parent $\mathbb{Z}_6$ slot, with zero-work release handoff verified to `7.11e-15`):
1. **One private parity axis** ($O(4) \hookrightarrow SO(5)$, $SO(4) \times O(4) \hookrightarrow SO(9)$), growing from `4D` to **`9D`** so the new $\mathbb{Z}_5$ wing has its own spare coin to flip without touching the old $\mathbb{Z}_6$ frame.
2. **Protected product-sphere geometry** ($S^3 \times S^4 \subset S^8$) during early growth, keeping the squared arrow lengths on the old and new wings separately balanced before releasing smoothly onto the full unit sphere.

**Figure 2C** charts the exact progression across `R-X11 → R-X12 → R-X13` (`MEASURED (Audited)`):
- **`R-X11` (`4D → 8D`):** `95.36%` retention, `57.22%` new held-out (`40.3 pp` gap to cold restart).
- **`R-X12` (parity-lifted product bundle `4D → 9D`):** **`96.96%`** retention (`+87.6 pp` vs. `9.35%` fresh 9D restart; `+22.9 pp` vs. `74.03%` unprotected direct 9D growth, `19/20`, exploratory $p = 2.0 \times 10^{-5}$) AND **`92.22%`** new held-out (`+30.3 pp` vs. matched `R-X11` 8D, $p_{\mathrm{Holm}} = 0.00377$), shrinking the plasticity gap to **`4.44 pp`**.
- **`R-X13` (product bundle + degree-scaled equilibrium):** **`96.53%`** retention (vs. `7.43%` fresh 9D, `71.40%` unprotected direct 9D) AND **`95.28%`** new held-out (`+29.4 pp` vs. matched `R-X11` 8D), closing the plasticity gap to fresh 9D (`96.94%`) down to just **`1.67 pp`**.

---

## 7. Shattering the Stacked-Ring Horizon: Ramanujan–Cyclotomic Geometry and Causal Dimension Rescue

Now return to the puzzle we left foreshadowed at the top of Section 4's composite ladder. On $\mathbb{Z}_{70} = 2\cdot 5\cdot 7$ inside 12-dimensional space (`SO(12)`), the degree-scaled equilibrium law kept all `70` numbers cleanly separated (`0/16` collapses), yet unseen-composition accuracy sagged to **`82.86%`** (below its `90%` bar) and held-out alignment dropped to **`0.9490`** (`< 0.96`).

Post-run trajectory forensics (`PRELIMINARY / EXPLORATORY`) caught a striking physical split inside the four worst $\mathbb{Z}_{70}$ worlds (`88.0%` of composition errors): every single one hit **`70/70` perfection** on all three additive stepping rules AND on the fast multiplier `×11` (which loops back to `1` in only 3 multiplications, order `3`)—while the living CLR springs had quietly starved `25–45/63` **genuine** links of the slow multiplier `×3` (which takes 12 multiplications to loop back, order `12`) below `0.1`! (A fifth world showed a distinct `+35 mod 70` parity ambiguity.) **Keeping numbers separated and keeping every arithmetic rule alive turned out to be two distinct physical jobs.**

### 7.1 Two Deeper Geometric Walls — And One Multiplicative Breakthrough (`PROVEN (Lean 4)`)

Before touching a single line of the ODE, we asked *why* `×3` stalled inside `SO(12)`. Formalizing the geometry uncovered **two hard walls**:

1. **Wall 1 — Galois Orbit Closure (`PrimeCyclotomicHorizon.lean`, `galois_orbit_closure_lower_bound`, `z70_galois_orbit_dichotomy`):** Return to Section 3's wristwatch dashboard. To execute `×3` by shuffling watches on a 70-hour clock, installing a `1×` watch forces you to also install `3×, 9×, 27×, ...` (and their negative partners) until the speeds loop back modulo `70`. That closed loop of required watch speeds is a **Galois orbit** ($\pm H \cdot k_0$). Under the small-orbit pair $\langle \times 29, \times 11 \rangle$, **every** watch speed on $\mathbb{Z}_{70}$ fits in an orbit of size $\le 12$—fitting comfortably inside `12D`. Under `R-X14`'s full-orbit pair $\langle \times 3, \times 11 \rangle$, however, **`48/68` nonzero non-involution characters (`24` primitive order-`70` + `24` order-`35`) form closed loops of size `24 > 12`**! A 12-dimensional room is literally too cramped to close those high-order symmetry loops (while still mathematically permitting lower-order faithful realizations such as `order-10 ⊕ order-14` in `10D ⊂ 12D`). Whenever a random start lands on one of those high-order wave modes in `12D`, `×3` jams, its alignment stays below $4/r$, and CLR rationally starves its genuine springs as if they were lies!
2. **Wall 2 — The Stacked-Ring Crowding Horizon (`PrimeLadderPhase.lean`, `beta12_horizon_separation_rx14_ladder_vs_210`; re-verified in `PrimeCyclotomicHorizon.lean`):** Every compact crystal through `R-X14` stacked prime rings **side-by-side** (a **direct sum** $\bigoplus_j \mathbb{R}^{p_j - 1}$ with one spare parity axis, explaining our ambient dimensions $\sum(p_j - 1) + 1 = 8, 10, 12, 14$ for $\mathbb{Z}_{30}, \mathbb{Z}_{42}, \mathbb{Z}_{70}, \mathbb{Z}_{210}$). In a stacked representation, per-clock overlaps **average**: agree on three of four clocks for four-prime $\mathbb{Z}_{210} = 2\cdot 3\cdot 5\cdot 7$, and two distinct numbers still share almost all their coordinates! Their worst-case overlap climbs steadily toward `1` (`29/59` on $\mathbb{Z}_{30}$, `81/151` on $\mathbb{Z}_{70}$, and **`383/593 = 0.646` on $\mathbb{Z}_{210}$**), demanding minimum sharpness $\beta_{\min} \approx 15.086 > 12$ and **crossing strictly outside the $\beta = 12$ separation horizon** (**Figure 3A**).

**The Breakthrough — Multiply the Spheres Instead of Stacking Them:** Instead of laying prime coordinates side-by-side (adding dimensions), **multiply** them together via a **tensor product** $\bigotimes_j \mathbb{R}^{p_j - 1}$ (forming every pairwise product of coordinates, so unit vectors live on $S^{\varphi(N)-1}$ in dimension $\prod_j (p_j - 1) = \varphi(N)$, Euler's totient). In plain intuition, prime overlaps no longer *average*—they **multiply like tumblers on a combination lock**: matching a prime gives `+1`, while disagreeing modulo prime $p$ gives $-1/(p - 1)$. Disagree on just one prime and the total overlap flips *negative* (actively pushing the two numbers apart!); to stay positive at all, two distinct numbers must disagree on at least two primes, capping their overlap no matter how many primes are combined!

Three exact theorems in `PrimeCyclotomicHorizon.lean` (`14` declarations, `0 sorry`, `PROVEN (Lean 4)`) lock this geometry down:

- **Exact Ramanujan–Möbius Gram Law & Universal Ceiling (`ramanujan_cyclotomic_tensor_realization_and_exact_gram`, `ramanujan_universal_crowding_ceiling_and_attainment`):** Pairwise overlaps equal exact normalized **Ramanujan sums**, $\langle Q_x, Q_y \rangle = \prod_j \chi_{p_j}(x - y) = c_N(x - y) / \varphi(N)$. For **any** squarefree product of $k \ge 2$ distinct primes $p_0 < p_1 < \dots < p_{k-1}$ (and trivially $-1/(p_0 - 1) < 0 \le 1/2$ for $k = 1$), worst-case distinct overlap is universally bounded by
  $$\max_{x \neq y} \langle Q_x, Q_y \rangle \;=\; \frac{1}{(p_0 - 1)(p_1 - 1)} \;\le\; \frac{1}{2},$$
  **independent of how many primes you combine!** Exact ceilings drop to **`1/4`** on $\mathbb{Z}_{70}$ ($\beta_{\min} \approx 5.645$), **`1/8`** on $\mathbb{Z}_{105}$ ($\beta_{\min} \approx 5.308$), and **`1/2`** on $\mathbb{Z}_{210}$ ($\beta_{\min} \approx 10.685 < 12$; plus a `32D` composite witness $\mathbb{Z}_{30} \oplus \mathbb{Z}_{70}$ at `3/7`, $\beta_{\min} \approx 9.349$), **shattering the $\beta = 12$ horizon** (`ramanujan_shatters_beta12_horizon_on_z210`).
- **Automatic Orientation-Free `SO(φ(N))` Gift (`kronecker_even_orthogonal_automatic_so`):** Whenever $N$ has $\ge 2$ distinct odd prime factors, the Kronecker tensor product $A \otimes_K B$ of even-dimensional orthogonal blocks automatically has $\det = +1$—even if every individual factor is a mirror reflection! The spare parity axis needed in Sections 3 and 6 vanishes automatically.
- **Exact Zero-Work Isometric Dimension Lift (`zero_work_isometric_dimension_lift`):** Zero-padding a settled crystal from $SO(D_1)$ into $SO(D_1 + D_2)$ preserves `Foundation.faithfulGaugeCapital`, Gram matrices, and alignments identically ($\Delta F = 0, \Delta G = 0$).

### 7.2 Unchanged Physics, Spacious Spheres, and Causal Room Rescue (`R-X15`, `MEASURED (Audited)`)

In `R-X15` (`85` disjoint production worlds), we changed **not a single parameter or equation** of the autonomous zero-work ODE ($\alpha_{\mathrm{eq}} = 0.25, \beta = 12, r = 5, \dot W \equiv 0$, active CLR). We simply tested ambient room size, multiplier orbit size, and mid-run dimension rescue (**Figure 3**):

![Figure 3: Formal crowding ceilings, ambient-dimension breakthroughs on Z70, Z105, and Z210, and step-1200 causal fork vs matched jolt.](figures/fig3_ramanujan_horizon_and_fork.png)

*Figure 3. **Shattering the stacked-ring horizon with unchanged living physics (`R-X15`).** **(A)** Exact Lean 4 crowding ceilings: stacked prime rings climb steadily across $\mathbb{Z}_{30} \to \mathbb{Z}_{210}$ (`383/593`, crossing past the $\beta = 12$ separation limit), whereas multiplicative Ramanujan–cyclotomic spheres stay universally $\le 1/2$ for any $k \ge 2$ primes (`1/4` on $\mathbb{Z}_{70}$, `1/8` on $\mathbb{Z}_{105}$, `1/2` on $\mathbb{Z}_{210}$). **(B)** Single-start perfect capture under the exact same ODE jumps dramatically when given spacious spheres (`84.9% vs 14.6%` on $\mathbb{Z}_{70}$, `89.1% vs 21.9%` on $\mathbb{Z}_{105}$, and `98.4% vs 3.1%` on $\mathbb{Z}_{210}$), with `100%` selected held-out and unseen-composition accuracy and `0` collapses across all three clocks. **(C)** On `20` $\mathbb{Z}_{70}$ worlds forked at step `1200`, expanding to `32D` while reviving only starved springs (`65.9%` mean unseen-combo accuracy across all 8 starts) decisively outperforms a matched-energy angular jolt inside `12D` (`47.9%`, `+18.0 pp`, $p_{\mathrm{Holm}} = 7.6 \times 10^{-5}$) and expanding without reviving springs (`53.9%`, `+12.0 pp`), while leaving a remaining gap to a fresh `32D` start (`97.9%`, dotted line).*

1. **Ambient Space vs. Orbit Size on $\mathbb{Z}_{70}$ (`n = 24`, `15/16` checks):**
   - Giving the exact same ODE unrestricted **`32D` (`SO(32)`)** closed `R-X14`'s failure completely: **`100.0%` held-out, `100.0%` unseen `×33` composition, `0.999996` held-out alignment, `0.2739` worst distinct overlap, `0.0011` lie-to-true spring ratio, `0/24` collapses**, and **`84.9%` single-start perfect capture vs. `14.6%` in `12D`** (`+70.3 pp`, `24/0/0`, $p_{\mathrm{Holm}} = 4.17 \times 10^{-7}$; `24D` also hit `100.0%` held/comp and `41.7%` perfect starts; exploratory primitive Fourier power `0.828`).
   - Confirming the Galois-orbit mechanism independently, switching inside cramped `12D` from full-orbit `(×3, ×11)` to small-orbit `(×29, ×11)` **doubled single-start perfect capture (`29.2% vs 14.6%`, `15/1/8`, $p_{\mathrm{Holm}} = 5.19 \times 10^{-4}$)** and lifted unseen composition accuracy to `99.0%`.
2. **Room to Breathe vs. Shaking Harder (`n = 20`, `13/14` checks):**
   - When a $\mathbb{Z}_{70}$ trajectory gets stuck inside cramped `12D` at step `1200` (with its frustrated `×3` bonds starved by CLR), what genuinely rescues it? We tested a five-arm causal fork comparing doing nothing (`46.0%` mean unseen-combo accuracy across all 8 starts), reviving starved bonds inside `12D` (`48.2%`), delivering a **matched-energy random angular jolt inside `12D`** plus reviving starved bonds (`47.9%`), opening `32D` space while leaving starved bonds dead (`53.9%`), and **both opening `32D` space and gently reviving only depleted bonds on the most frustrated rule (`K ← max(K, 0.8)`, zero healthy bonds weakened): `65.9%`** (best selected replicate: `97.9%` held-out, `96.6%` unseen comp, `0.986` alignment, `0.010` lie ratio, `0/20` collapses).
   - Expanding and reviving outperformed untouched `12D` (`+19.9 pp`, `18/0/2`, $p_{\mathrm{Holm}} = 1.91 \times 10^{-5}$), revive-only (`+17.7 pp`), **matched `12D` angular jolt (`+18.0 pp`, `18/1/1`, $p_{\mathrm{Holm}} = 7.63 \times 10^{-5}$)**, and expand-without-revive (`+12.0 pp`, `18/0/2`, $p_{\mathrm{Holm}} = 1.91 \times 10^{-5}$). Unlike Gate 1's exact zero-work lift ($\Delta F = 0$), this mid-run policy is an explicit **discontinuous step-1200 intervention** (20-world mean capital jumps including untriggered seed `800049`: `-146.13` for expand+revive vs. `-146.43` for matched jolt+revive; Gram jumps `0.698` vs. `0.999`, followed by autonomous zero-work settling). **Room to close symmetry outperforms shaking harder inside a cramped room**, and reviving starved links is jointly essential once space opens.
3. **Past the Four-Prime Horizon: Odd 3-Prime $\mathbb{Z}_{105}$ (`n = 16`, `11/11` PASS) and 4-Prime $\mathbb{Z}_{210}$ (`n = 16`, `12/13`):**
   - On odd three-prime $\mathbb{Z}_{105} = 3\cdot 5\cdot 7$, unrestricted **`48D` (`SO(48)`)** swept every pre-registered check: **`100.0%` held-out, `100.0%` unseen `×22` composition, `0.9976` alignment, `0.4270` worst distinct overlap, `0.0027` lie ratio, `0/16` collapses**, and **`89.1%` single-start perfect capture vs. `21.9%` in unrestricted `14D`** (`+67.2 pp`, `15/0/1`, $p_{\mathrm{Holm}} = 9.16 \times 10^{-5}$; exploratory multi-prime spectral power `0.774`).
   - On four-prime primorial $\mathbb{Z}_{210} = 2\cdot 3\cdot 5\cdot 7$—strictly past the stacked-ring $\beta = 12$ horizon—unrestricted **`48D` (`SO(48)`)** reached **`100.0%` held-out, `100.0%` unseen `×143` composition, `0.999999` alignment, `0.5019 <= 0.55` worst distinct overlap, `0.0016` lie ratio, `0/16` collapses**, and a striking **`98.4%` (`63/64`) single-start perfect capture vs. `3.1%` (`2/64`) in unrestricted `14D`** (`+95.3 pp`, `16/0/0`, $p_{\mathrm{Holm}} = 1.07 \times 10^{-4}$; composition `+35.1 pp`; crowding `-0.206`; exploratory multi-prime power `0.925`).

---

## 8. Honest Boundaries, Narrow Misses, and Scope of the Program

Scientific credibility lives in what you refuse to hide. **Figure 4** puts our entire `R-X9 → R-X15` formal spine, empirical scale, strict all-or-nothing tallies, and explicit non-claims side by side.

![Figure 4: Complete R-X9 through R-X15 formal spine, audited world counts, strict tallies, preserved misses, and explicit number-theory boundary.](figures/fig4_program_scoreboard_and_boundaries.png)

*Figure 4. **Complete formal and empirical scoreboard (`R-X9 → R-X15`).** **(A)** Machine-checked Lean 4 formal spine growing to `179` verified declarations (`8` upstream Foundation + `171` across `R-X9–R-X15`, zero skipped proof steps, standard axioms only). **(B)** Disjoint confirmatory and production worlds (`916` total: `42` Gate 1 numerical-integrity/refinement worlds across `R-X11–R-X15` + `874` Gates 2–6 evaluation worlds) with literal strict gate and check pass counts; because each gate is an all-or-nothing bundle, even one narrow check miss fails that gate. **(C)** Side-by-side record of each suite's main breakthrough alongside its preserved strict misses, anchored by the explicit non-claim boundary regarding the Prime Number Theorem, the Riemann Hypothesis, nontrivial zeta zeros, and Gap 4 (`R-G6`).*

### 8.1 Complete Ledger of Every Strict Miss Across `R-X9 → R-X15`

Across all seven pre-registered suites, **zero suites passed their monolithic all-or-nothing conjunction (`overall_pass = False` on `7/7`)**—even as check pass rates reached `89/91 (97.8%)` in `R-X13`, `90/93 (96.8%)` in `R-X14`, and `80/83 (96.4%)` in `R-X15`. Sorting those misses exposes **two fundamentally different lessons**:

1. **Genuine Physical Failure Modes (Which Drove Real Discoveries):**
   - `R-X9` Gate 5 ($\mathbb{Z}_{15}$ mod-5 shadow collapses) $\longrightarrow$ yielded the Lean 4 quotient-blindness theorem and `InfoNCE` (`R-X10`).
   - `R-X10` Gates 2, 3, 5 (zero-lie clean `frozen_k` null `p = 0.877`; `huber_irls_procrustes` accuracy margin on corrupted primes `100.0% vs 93.32%`, `7W/0L/25T`, $p_{\mathrm{Holm}} = 0.0604$; `3` imperfect $S_4$ worlds where `tukey_flow` accuracy missed at $p_{\mathrm{Holm}} = 0.283$ and `huber_flow` relation error missed at `37W/3L`, $p_{\mathrm{Holm}} = 0.0310$) $\longrightarrow$ clarified when adaptive bonds earn their keep and exposed early-pruning sensitivity.
   - `R-X11` Gate 3 (`40.3 pp` growth plasticity gap) & Gate 4 (clean prime-`29` sideways fold) $\longrightarrow$ drove parity-lifted product-bundle growth and conformal width cooling (`R-X12`).
   - `R-X11`/`R-X12` Gates 2 & 6 (bimodal compact collapse at $\gamma_{d,\mathrm{cold}} = 0.50$) $\longrightarrow$ drove the zero-work degree-scaled equilibrium law (`R-X13`, `R-X14`).
   - `R-X14` Gate 3 ($\mathbb{Z}_{70}$ slow `×3` pruning in `12D`) $\longrightarrow$ drove the Galois orbit-closure theorem and Ramanujan–cyclotomic horizon breakthrough (`R-X15`).
2. **Design & Tie-Compression Artifacts Inside Monolithic `65–93`-Check AND-Gates:**
   - **Spacious-sphere discrete-tie paradox (`R-X15` Gates 2 & 5):** In cramped spheres (`R-X14`), the shallow flat floor `fixed_gd05` collapsed `44%–88%` of worlds. Inside spacious `32D` and `48D` spheres, the extra room cushioned `fixed_gd05` down to `16.7%` (`4/24`) and `18.8%` (`3/16`) collapse rates—leaving `20/24` and `13/16` discrete lookup ties. Consequently, discrete held-out accuracy vs. `fixed_gd05` missed strict sign-test cutoffs on both $\mathbb{Z}_{70}$ (`+11.55 pp`, `4/0/20`, $p_{\mathrm{raw}} = p_{\mathrm{Holm}} = 0.0625 \ge 0.05$) and $\mathbb{Z}_{210}$ (`+11.88 pp < 15.0 pp`, `3/0/13`, CI `[0.00, +25.64] pp`, $p_{\mathrm{raw}} = p_{\mathrm{Holm}} = 0.125 \ge 0.05$), **even while continuous worst-case crowding beat `fixed_gd05` decisively on both (`22/2/0`, $p_{\mathrm{Holm}} = 5.38 \times 10^{-5}$; `15/1/0`, $p_{\mathrm{Holm}} = 5.19 \times 10^{-4}$)**. The exact same tie-sparsity effect caused `R-X13`'s two misses (`z30_vs_fixed_gd05` `2/0/14`, $p = 0.25$; `fin_vs_rx12_anneal` `6/1/13`, sign $p = 0.0625$ vs. Wilcoxon $p = 0.0156$), both subsequently closed at $n = 48$ in `R-X14`.
   - **Ultra-strict cutoff misses despite strong directional effects:** `R-X15` Gate 3's single-snapshot stress alarm fired more than twice as often on full-orbit than small-orbit $\mathbb{Z}_{70}$ (`51.25% vs 21.25%`, `+30.0 pp`, `16/3/1`) yet missed its $p < 0.001$ cutoff at $p_{\mathrm{raw}} = p_{\mathrm{Holm}} = 0.00221$. Similarly, `R-X14` Gate 4's $\alpha = 0.45$ vs. $0.08$ crowding contrast cleared its mean (`+0.1287 >= 0.06`, `19W/5L`) yet missed $p < 0.001$ at $p_{\mathrm{raw}} = p_{\mathrm{Holm}} = 0.00331$ (auxiliary Wilcoxon $p = 6.35 \times 10^{-5}$).
   - **Super-convergence bootstrap instability (`R-X10` Gate 2):** Studentized resampling blew up when `18–19/20` worlds hit near-identical symmetric optima (`SE ~ 1e-14`), prompting our switch to degenerate-safe exact sign tests and bootstrap confidence intervals from `R-X11` onward.

**Protocol Lesson:** Locking `80–93` checks behind one binary AND-gate kept statistical discipline spotless—and we never relax verdicts retroactively—but future protocols should pair discrete nearest-arrow lookup with continuous geometric margins and evaluate per-mechanism gate families cleanly.

### 8.2 Scope of the Formal Proofs, Empirical Controls, and Open Frontier

1. **Formal witnesses vs. unrestricted ODE trajectories:** `PROVEN (Lean 4)` certifies our analytic Gram constructions, universal crowding bounds, automatic $\det = +1$ Kronecker orientation, Galois orbit lower bounds, zero-padded lift, and conditional ideal-witness dominance/ascent. It does **not** prove global convergence of the unrestricted finite-step ODE from random starts to any particular analytic witness. Unrestricted `14D` (`SO(14)`) matches direct-sum dimension without enforcing direct-sum Fourier support, and Fourier divisor-spectrum metrics (`0.828`, `0.774`, `0.925`) remain **`PRELIMINARY / EXPLORATORY`**.
2. **Conditional bounds and finite coverage:** Our empirical working constant $\alpha_{\mathrm{eq}} = 0.25$ sits strictly below every conservative worst-case formal sufficient bound (`0.378–0.525` in `R-X14`, with conservative $\mathbb{Z}_{42}$ $\alpha = 0.45$ bound requiring bond slack $0 < \varepsilon < 0.01729175$; `0.3514 / 0.3471 / 0.8705 / 0.4854` in `R-X15`). Observing `0/312` (`1/348` including sparse `R-X13` Gate 2 seed `600040`) and `0/76` selected collapses does **not** prove zero population collapse risk.
3. **Exact control boundaries:**
   - **Frozen bonds (`frozen_k`):** On zero-lie clean composites (`R-X10` Gate 2, `95.16% vs 95.06%`, $p = 0.877$), frozen bonds tied living bonds—confirming adaptive plasticity earns its keep under corruption and drift. Likewise, inside spacious `R-X15` spheres (Gates 2, 4, 5), `frozen_k_eq` tied discrete selected held-out accuracy (`100%`) while losing decisively on continuous held-out alignment (`1.000 vs 0.893`, `0.998 vs 0.900`, `1.000 vs 0.939`, $p_{\mathrm{Holm}} \le 1.07 \times 10^{-4}$), establishing that living CLR sharpens continuous geometric margin rather than being necessary for discrete nearest-neighbor lookup alone in spacious rooms.
   - **Flat repulsion control (`fixed_gd05`):** The fixed $\gamma_d = 0.50$ comparator varies repulsion *magnitude* alongside *degree scaling* (`0.50` vs. `3.83–4.15` in `R-X14`); separating pure degree scaling from overall magnitude requires a matched-mean control.
   - **Memoryless robust flows (`R-X9, R-X10`):** Continuous `huber_flow` matched or slightly edged discrete lookup on `R-X9` Gate 3 (`97.54% vs 96.60%`, at `4.9×` higher lie weight and `2.4×` mean / `14.1×` median worse commutator error) and `R-X10` Gate 5 (`99.25% vs 97.15%` across `3` imperfect $S_4$ worlds, at `12.8×` higher lie weight and `3.5×` worse mean partial relation error); on `R-X10` Gate 3 live beat `huber_flow` (`100.0% vs 98.28%`, `31.5×` lower lie weight, `11.1×` lower commutator error). Meanwhile `huber_irls_procrustes` trailed sharply on `R-X9` Gate 3 (`64.68%`) and `R-X10` Gate 5 (`81.70%`), and stayed non-significantly behind on `R-X10` Gate 3 (`93.32% vs 100.0%`, $p_{\mathrm{Holm}} = 0.0604$).
   - **Composition overlap (`R-X9, R-X10`):** On `R-X9` Split A (`1,372/1,920`) and `R-X10` (`3,878/5,472 = 70.87%`), both constituent transitions of a composed query were individually observed (with the composed operation itself withheld); genuine unseen-constituent extrapolation was confirmed separately on `351/375` clean composite, `298/298` corrupted prime, and `478/504` symmetry queries (`R-X10` exploratory diagnostic).
   - **Lineage & NPZ custody notes:** Online product-bundle growth (`R-X12`, `R-X13`) is conditional on the explicitly declared developmental lineage map `q_map`. On `R-X15` Gate 3 archived NPZ seed `800034`, the highest-capital replicate was untriggered, so its saved `g3_spawn_reaw_Q` state is `12D` and byte-identical to untouched `12D`—and must not be presented as an expanded `32D` trajectory.
4. **Hard Number-Theory Boundary (`Gap 4 / R-G6` — `HYPOTHESIS`, Strictly Deferred):**  
   We make **zero claim** toward the Prime Number Theorem, the Riemann Hypothesis, nontrivial zeros of the Riemann zeta function $\zeta(s)$, or a global adelic product formula across all places. Every dynamical law proven and measured here is a **dissipative gradient flow** ($\dot F \ge 0$) relaxing to real geometric equilibria. Even a complete thermal realization of the Euler product for $\beta > 1$ does not enter the critical strip $0 < \mathrm{Re}(s) < 1$: reaching oscillatory critical-strip resonances requires a separate energy-conserving unitary or symplectic wave/transfer operator living *on* the settled manifold paired with a Poisson/Mellin duality ($s \leftrightarrow 1 - s$). That frontier (`Gap 4 / R-G6`) remains strictly open and deferred.

### 8.3 Immediate Next Step (`R-X16`) & Closing Perspective

Two sharp, concrete questions follow directly from `R-X15` for follow-up **`R-X16`**—without modifying our core equilibrium physics or leaping prematurely to Gap 4: (1) replacing the single-snapshot stress alarm (`p = 0.00221`) with a **time-integrated frustration sensor** tracking persistent per-operator bond starvation, and (2) replacing Gate 3's discontinuous step-1200 jump with **smooth, continuous orthogonal fiber recruitment** to close the remaining `65.9% → 97.9%` gap to a fresh spacious start while preserving developmental memory.

Return one last time to Section 1's wooden box of unlabeled clay tokens and lie-corrupted index cards. Without a single neural network, without backpropagation, without numeric names, and without anyone whispering which facts are lies, one continuous physical law—compass arrows, shared dials, self-starving Coherence Learning Rule bonds, and Boltzmann personal space—has now proven that it can starve lies on its own, discover non-Abelian rotation twists, force the exact natural logarithms of the primes and hidden zero from stretching geometry, heal the real number line through shared adelic springs, absorb a new prime without erasing old memory, and break past the four-prime crowding horizon on multiplicative Ramanujan–cyclotomic spheres. Just as important, every time that living instrument hit a wall—on $\mathbb{Z}_{15}$ shadows, on cold-floor collapse, on $\mathbb{Z}_5$ mirror reflections, and on $\mathbb{Z}_{70}$ Galois orbits—refusing to hide the failure turned the wall into a machine-checked theorem and the next geometric leap. That loop between formal proof, honest failure, and living physics is the real engine of this program.

---

## 9. Formal Verification, Bit-Exact Reproducibility, and Complete Provenance Ledger

### 9.1 Machine-Checked Lean 4 Formal Spine (`179` Declarations, `0 sorry`, Standard Axioms Only)

All `179` declarations below were verified by the Lean 4 kernel (`leanprover/lean4:v4.31.0-rc1`, Mathlib `d568c8c09630de097a046763c17b9ea99f95f950`) with `0 sorry` and dependencies strictly inside `[propext, Classical.choice, Quot.sound]`:

| Packet / Module | Scope (`PROVEN (Lean 4)`) | Decls | Foundation Pin | File SHA-256 (prefix) |
|---|---|---:|---|---|
| `Foundation/Rung0_Substrate/FaithfulGaugeCoherenceCapital.lean` | $O(D)$ invariance, exact $U(1)$ reduction, $\mathrm{PR}(G)$ quotient blindness, InfoNCE $\log m$ erasure & composite additivity, 3-sector `[0, T]` ascent with discharged $K_e > 0$, $4/r$ cauterization, $A_4/S_4$ collapse + $SO(3)$ witness | `8` | `18f6765b378f` | `e619853a1eb8fe43` |
| `arith_clash_proof/ArithClash.lean` (`R-X9`) | Affine commutation clash, Abelian/$SO(2)$ prime-field collapse, unique multiplier from conjugation, $SO(6)$ Galois witness, parity-axis determinant lift, Cayley orthogonality, 3-sector ascent, $4/r$ death line | `39` | `8ba896d6a1a0` | `961af24b2189d500` |
| `faithful_crystal_proof/FaithfulCrystal.lean` (`R-X10`) | $O(D)$-invariant full InfoNCE gradient & collision-vs-antipodal separation, shadow-site gap, 3-sector InfoNCE ascent, betrayal negative drift, $A_4$ Abelian collapse & $SO(3)$ witness | `33` | `9cc45d6908cb` | `24c60a078af967e2` |
| `prime_tower_proof/PrimeTower.lean` (`R-X11`) | $\mathrm{Aff}^+(\mathbb{R})$ clash $\implies \lambda_S=0, \lambda_p=\log p$, full affine gauge invariance (`affine_full_gauge_invariance_of_log_scale`), unique hidden zero $u_0$, compact $\log|\det R|=0$ obstruction, single-step primorial Chebyshev InfoNCE law, $O(8)$ $\mathbb{Z}_{30}$ witness, conformal $SL(2,\mathbb{R})$ `[0, T]` scheduled ascent | `32` | `18f6765b378f` | `b558fdb2545b9d7b` |
| `prime_tower_anneal_proof/PrimeTowerAnneal.lean` (`R-X12`) | Sufficient quadratic fiber destabilization, compact/conformal open-system cooling first laws, $\mathbb{Z}_5$ doubling $\det=-1$ obstruction, parity-lifted $SO(4)\times O(4) \hookrightarrow SO(9)$, product-sphere norm invariance & release handoff | `17` | `18f6765b378f` | `9b40c4a90925eade` |
| `prime_tower_equilibrium_proof/PrimeTowerEquilibrium.lean` (`R-X13`) | Unique CLR resting bond $K^*(r)$, relative resting surplus bound, conditional degree-scaled global quotient dominance, zero-work `[0, T]` ascent, $\mathbb{Z}_{30}$ ($S^7$) & $\mathbb{Z}_{42}$ ($S^9$, $SO(10)$) witnesses, coupled Adelic factor-of-2 shared-bond first law | `15` | `18f6765b378f` | `182a31482926ea4d` |
| `prime_ladder_phase_proof/PrimeLadderPhase.lean` (`R-X14`) | Squarefree direct-sum character minimax family (`29/59, 43/85, 71/137, 81/151, 383/593`), constructive `d = ∑(p_j-1)` realization, $\beta=12$ horizon separation (`beta12_horizon_separation_rx14_ladder_vs_210`), monotone susceptibility in $N$ & $c_{\max}$, conditional dominance & ascent | `21` | `18f6765b378f` | `b6bbc693205fbabc` |
| `prime_cyclotomic_horizon_proof/PrimeCyclotomicHorizon.lean` (`R-X15`) | Multiplicative Ramanujan–cyclotomic tensor realization in $\varphi(N)$ with exact Möbius–Euler Gram & universal ceiling $\le 1/((p_0-1)(p_1-1)) \le 1/2$ ($k \ge 2$), automatic $\det=+1$ Kronecker $SO(\varphi(N))$, `32D` $\mathbb{Z}_{210}$ witness (`3/7`), $\beta=12$ horizon breakthrough (`ramanujan_shatters_beta12_horizon_on_z210`), Galois orbit-closure lower bound & $\mathbb{Z}_{70}$ dichotomy, zero-work isometric lift, conditional dominance & ascent | `14` | `18f6765b378f` | `1947eeadbd761247` |
| **Total Formal Spine** | **8 Modules · 0 `sorry` · Standard Axioms Only** | **`179`** | — | — |

### 9.2 Complete Empirical Provenance Ledger (`916` Confirmatory / Production Worlds)

Every study below was pre-registered, Git-locked (`PIN`), executed on strictly disjoint seeds, archived immutably (`ARCHIVE`, descending from `PIN` with zero scoped code diff; direct child `ARCHIVE^ == PIN` for `R-X10–R-X15`), and independently cold-audited (`gpt-6.3-astra`, `reasoningEffort: xhigh`). Across `R-X9–R-X15`, the `916` total confirmatory/production worlds comprise **`42` Gate 1 numerical-integrity/refinement worlds** (`6 + 9 + 9 + 9 + 9` in `R-X11–R-X15`) plus **`874` Gates 2–6 evaluation worlds** (excluding `44` dev-selection worlds in `R-X9/R-X10`, which bring total worlds to `960`):

| Suite | Confirmatory Worlds (Seeds) | Locked `PIN` | Immutable `ARCHIVE` | `pre_run_bundle_sha256` (prefix) | Gates / Checks (`overall_pass`) | Replay & Independent Audit |
|---|---:|---|---|---|---|---|
| **R-X9** (`arith_clash`, `PRELIMINARY / EXPLORATORY`) | `124` (`+20` dev) | `58f047e87d1c` | `d9edc9a05417` | `575ea19c5b62072f` | `4/6` gates (`FAIL`) | Locked `--check` + independent DOP853/RK2 + `734/734` metrics exact · `VERIFIED WITH CAVEATS` |
| **R-X10** (`faithful_crystal`, `PRELIMINARY / EXPLORATORY`) | `160` (`+24` dev) | `c1c547582d22` | `eb320615f008` | `9fd8084665235ab1` | `3/6` gates (`FAIL`) | Locked `--check` + `16/16` bit-exact trajectories + `2,293` summaries exact · `VERIFIED WITH CAVEATS` |
| **R-X11** (`prime_tower`, `MEASURED (Audited)`) | `106` (`400001..400106`) | `ed6207d06333` | `775d1a25c5ad` | `77eb034bcb6f9b86` | `3/6` gates · `61/65` (`FAIL`) | Full `-B -O` bit-exact (`511.8s`) + `80/80` NPZ exact · `ARCHIVE VERIFIED (0 P0/0 P1/0 P2)` |
| **R-X12** (`prime_tower_anneal`, `MEASURED (Audited)`) | `111` (`500001..500111`) | `e88cc1ea6f27` | `8aa78e9acd97` | `88253c44075aaace` | `4/6` gates · `79/83` (`FAIL`) | Full `-B -O` bit-exact (`606.3s`) + `80/80` NPZ exact · `ARCHIVE VERIFIED (0 P0/0 P1/1 P2)` |
| **R-X13** (`prime_tower_equilibrium`, `MEASURED (Audited)`) | `137` (`600001..600137`) | `6a92c9f730d7` | `a74c25729199` | `4f704f12c13befe2` | `4/6` gates · `89/91` (`FAIL`) | Full `-B -O` bit-exact (`772.0s`) + `14`-world audit replay exact · `VERIFIED — READY TO PUBLISH` |
| **R-X14** (`prime_ladder_phase`, `MEASURED (Audited)`) | `193` (`700001..700193`) | `6e8b603c4dae` | `02aaab967e73` | `b3a5957fd85b43f5` | `3/5` gates · `90/93` (`FAIL`) | Full `-B -O` bit-exact (`1513.9s`) + `10`-world / `61,478`-byte NPZ exact · `VERIFIED — READY TO PUBLISH` |
| **R-X15** (`prime_cyclotomic_horizon`, `MEASURED (Audited)`) | `85` (`800001..800085`) | `4435d60b6f8c` | `39c85bf0364b` | `cb0c0785a38d946c` | `2/5` gates · `80/83` (`FAIL`) | Full `-B -O` bit-exact (`2516.1s`) + `7`-worker / `489,022`-byte NPZ exact · `VERIFIED FOR ARCHIVAL & PUBLICATION` |
| **Total** | **`916`** (`960` incl. dev) | — | — | — | **All 7 honestly preserved** | **100% independently audited** |

### 9.3 Fast Self-Contained Verification (`< 2 s` CPU)

Anyone with a checkout of `platonic-manifolds` on branch `research/faithful-gauge-coherence-capital` can verify every algebraic law, every SHA-256 receipt across all 7 experiments, every headline statistic cited in this manuscript, and regenerate all four figures directly from the archived JSON files:

```bash
# 1. Verify live algebraic/Lean identities, 26 SHA-256 receipts, exact headlines, and figures (< 2 s)
python3 -B papers/10_living_oscillator_arithmetic/reproduce.py

# 2. Deterministically regenerate all 4 PNG + SVG figures from archived JSON receipts
python3 -B papers/10_living_oscillator_arithmetic/generate_figures.py
```

Full bit-exact per-suite replays and Lean 4 kernel re-checks are documented in each experiment's `REPLAY.md` and `*_proof/check.py` under `experiments/geometry_of_number/`.
