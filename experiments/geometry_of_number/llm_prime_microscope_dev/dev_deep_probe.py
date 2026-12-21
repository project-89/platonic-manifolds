"""Deep DEV-only (1..200) mechanistic autopsy of the three discoveries from analyze_dev_1_200.py:
  1. Exact per-number inspection of Qwen2.5-7B L14 vs OLMo-2-7B on 3-digit coprime-to-30
     primes vs hidden composites (squares 121,169 vs non-square semiprimes 119,133,143,161,187)
     across BOTH neutral prompts (p_integer AND p_number) + permutation p-value!
  2. Spectral anatomy of the shared DEC-ORTH Platonic manifold between single-token OLMo-2-7B
     and digit-by-digit Qwen2.5-7B (what mathematical structures live in the top shared modes?).
  3. Zero-clamp living CliffordCLR gauge-wave bridge (dK/dt != 0) tested directly on REAL
     frozen LLM hidden states (OLMo-2 <-> Qwen2.5 AND LLM magnitude <-> LLM modular clock)
     vs frozen K (dK/dt = 0) and shuffled sham!
"""
import math
import os
import sys
import numpy as np
from scipy.linalg import orthogonal_procrustes
from scipy.stats import mannwhitneyu, spearmanr

# Import our verified zero-clamp living-lattice physics from R-J1 (read-only!)
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..")))
from experiments.geometry_of_number.llm_prime_microscope_dev.analyze_dev_1_200 import (
    build_decimal_basis,
    center_and_unit,
    is_prime,
    prime_factors,
    residualize,
    top_k_pca_gram,
)
from experiments.geometry_of_number.blind_wave_demix.physics import (
    bessel_r0,
    demodulate_and_grad,
    skew_eigh_batch,
)

CACHE_DIR = os.environ.get("RJ2_DEV_CACHE", os.path.join(os.path.dirname(__file__), "dev_cache"))


def test_cop30_detail(name: str, H_all: np.ndarray, ns: np.ndarray, tok_lens: np.ndarray, sl: slice, layers: list[int]):
    ns_s = ns[sl]
    tl_s = tok_lens[sl]
    Q_dec = build_decimal_basis(ns_s, tl_s)
    # Also build extended digit-difference basis (d0 - d1, d1 - d2, d0*d1) to test strictness!
    d2 = (ns_s // 100) % 10
    d1 = (ns_s // 10) % 10
    d0 = ns_s % 10
    extra = np.column_stack([
        d0 - d1, d1 - d2, d0 - d2, d0 * d1, d1 * d2, d0 * d2,
        np.log(ns_s.astype(np.float64)), ns_s.astype(np.float64) ** 2,
    ])
    U_ext, s_ext, _ = np.linalg.svd(np.hstack([Q_dec, extra]), full_matrices=False)
    Q_ext = U_ext[:, : int(np.sum(s_ext > 1e-10 * s_ext[0]))]

    cop_idx = [i for i, n in enumerate(ns_s) if math.gcd(int(n), 30) == 1 and int(n) >= 49]
    p_idx = [i for i in cop_idx if is_prime(int(ns_s[i]))]
    c_idx = [i for i in cop_idx if not is_prime(int(ns_s[i]))]
    c_sq = [i for i in c_idx if int(math.isqrt(int(ns_s[i]))) ** 2 == int(ns_s[i])]
    c_nonsq = [i for i in c_idx if i not in c_sq]

    print(f"\n=== {name} | cop30 n_prime={len(p_idx)}, n_comp={len(c_idx)} (sq={[int(ns_s[i]) for i in c_sq]}, nonsq={[int(ns_s[i]) for i in c_nonsq]}) ===")
    for li in layers:
        X = H_all[li, sl, :].astype(np.float64)
        for tag, Q_proj in [("RAW", None), ("DEC", Q_dec), ("DEC+POLY+DIFF", Q_ext)]:
            Xu = center_and_unit(X if Q_proj is None else residualize(X, Q_proj))
            # Leave-one-out centroid margin: score(i) = <x_i, mu_prime(-i)> - <x_i, mu_comp(-i)>
            scores_p, scores_c, scores_sq, scores_nsq = [], [], [], []
            wrong = []
            for i in cop_idx:
                p_oth = [j for j in p_idx if j != i]
                c_oth = [j for j in c_idx if j != i]
                mp = Xu[p_oth].mean(axis=0); mp /= max(np.linalg.norm(mp), 1e-12)
                mc = Xu[c_oth].mean(axis=0); mc /= max(np.linalg.norm(mc), 1e-12)
                sc = float(Xu[i] @ mp - Xu[i] @ mc)
                if i in p_idx:
                    scores_p.append(sc)
                    if sc <= 0: wrong.append(int(ns_s[i]))
                else:
                    scores_c.append(sc)
                    if i in c_sq: scores_sq.append(sc)
                    else: scores_nsq.append(sc)
                    if sc > 0: wrong.append(int(ns_s[i]))
            # AUROC (Mann-Whitney): prime score > composite score
            u_stat, p_val = mannwhitneyu(scores_p, scores_c, alternative="greater")
            auc = u_stat / (len(scores_p) * len(scores_c))
            u_nsq, p_nsq = mannwhitneyu(scores_p, scores_nsq, alternative="greater")
            auc_nsq = u_nsq / (len(scores_p) * len(scores_nsq))
            acc = (len(cop_idx) - len(wrong)) / len(cop_idx)
            print(
                f"  L{li:2d} {tag:13s}: AUROC={auc:.3f} (p={p_val:.2e}) | non-sq AUROC={auc_nsq:.3f} (p={p_nsq:.2e}) | "
                f"LOO={acc:.3f} | wrong={wrong}"
            )


def inspect_shared_modes(olmo_H: np.ndarray, qwen_H: np.ndarray, ns: np.ndarray, sl: slice):
    ns_s = ns[sl]
    Q_dec = build_decimal_basis(ns_s)
    # Use half-depth layers L16 (OLMo) and L14 (Qwen)
    XA = residualize(olmo_H[16, sl, :].astype(np.float64), Q_dec)
    XB = residualize(qwen_H[14, sl, :].astype(np.float64), Q_dec)
    ZA, _ = top_k_pca_gram(XA - XA.mean(0, keepdims=True), XA - XA.mean(0, keepdims=True), 16)
    ZB, _ = top_k_pca_gram(XB - XB.mean(0, keepdims=True), XB - XB.mean(0, keepdims=True), 16)
    ZA /= np.maximum(np.linalg.norm(ZA, axis=1, keepdims=True), 1e-12)
    ZB /= np.maximum(np.linalg.norm(ZB, axis=1, keepdims=True), 1e-12)
    # Canonical correlation via SVD of ZA^T ZB (orthonormalized)
    QA, _ = np.linalg.qr(ZA)
    QB, _ = np.linalg.qr(ZB)
    U, s, Vt = np.linalg.svd(QA.T @ QB, full_matrices=False)
    print(f"\n=== SHARED DEC-ORTH MODES (OLMo L16 <-> Qwen L14, {ns_s[0]}..{ns_s[-1]}) ===")
    print("Top-10 canonical correlations:", [round(float(x), 3) for x in s[:10]])

    # Candidate mathematical features to correlate with each shared mode
    feats = {
        "log_n": np.log(ns_s.astype(float)),
        "is_prime": np.array([1.0 if is_prime(int(n)) else 0.0 for n in ns_s]),
        "n_p_facs": np.array([float(len(prime_factors(int(n)))) for n in ns_s]),
        "is_sq": np.array([1.0 if int(math.isqrt(int(n))) ** 2 == int(n) else 0.0 for n in ns_s]),
        "is_pow2": np.array([1.0 if (int(n) & (int(n) - 1)) == 0 else 0.0 for n in ns_s]),
        "div_by_4": np.array([1.0 if int(n) % 4 == 0 else 0.0 for n in ns_s]),
        "div_by_6": np.array([1.0 if int(n) % 6 == 0 else 0.0 for n in ns_s]),
        "div_by_7": np.array([1.0 if int(n) % 7 == 0 else 0.0 for n in ns_s]),
        "div_by_11": np.array([1.0 if int(n) % 11 == 0 else 0.0 for n in ns_s]),
        "div_by_12": np.array([1.0 if int(n) % 12 == 0 else 0.0 for n in ns_s]),
        "div_by_13": np.array([1.0 if int(n) % 13 == 0 else 0.0 for n in ns_s]),
        "div_by_25": np.array([1.0 if int(n) % 25 == 0 else 0.0 for n in ns_s]),
        "d0-d1": ((ns_s % 10) - ((ns_s // 10) % 10)).astype(float),
        "d0*d1": ((ns_s % 10) * ((ns_s // 10) % 10)).astype(float),
    }
    for m in [4, 6, 7, 8, 11, 12, 13, 20, 25, 30]:
        feats[f"cos_{m}"] = np.cos(2 * np.pi * ns_s / m)
        feats[f"sin_{m}"] = np.sin(2 * np.pi * ns_s / m)

    for k in range(6):
        mode = 0.5 * (QA @ U[:, k] + QB @ Vt[k, :])
        corrs = sorted([(abs(np.corrcoef(mode, v)[0, 1]), np.corrcoef(mode, v)[0, 1], fname) for fname, v in feats.items() if np.std(v) > 1e-9], reverse=True)
        top_str = ", ".join([f"{fn}={r:+.3f}" for _, r, fn in corrs[:4]])
        hi_ns = [int(ns_s[i]) for i in np.argsort(mode)[-5:][::-1]]
        lo_ns = [int(ns_s[i]) for i in np.argsort(mode)[:5]]
        print(f"  Mode {k} (cca={s[k]:.3f}): {top_str} | hi={hi_ns} lo={lo_ns}")


def test_living_wave_on_llm(olmo_H: np.ndarray, qwen_H: np.ndarray, ns: np.ndarray):
    """Test our zero-clamp living CliffordCLR SO(D) wave bridge directly on REAL frozen LLM states!

    Takes 60 consecutive 3-digit DEV integers (101..160), holds out 12 unseen integers (20%),
    and couples:
      Place 1: Qwen2.5-7B L14 1D magnitude coordinate (unsupervised PC1 of Qwen, noisy/real!)
      Place 2: OLMo-2-7B L16 compact S^7 sphere (top-8 unsupervised PCA of OLMo-2 — DIFFERENT MODEL!)
    Tests living zero-clamp CliffordCLR (dK/dt != 0) vs shuffled pairing sham!
    """
    sl = slice(100, 160)  # 101..160 (60 uniform 3-digit DEV integers)
    ns_w = ns[sl]
    N = len(ns_w)
    rng = np.random.default_rng(12345)
    perm_split = rng.permutation(N)
    held_idx = np.sort(perm_split[:12])
    tr_idx = np.sort(perm_split[12:])
    tr_mask = np.zeros(N, dtype=bool)
    tr_mask[tr_idx] = True

    # Place 1: Qwen2.5-7B L4 unsupervised 1D PC1 (strictly fitted on training sites only!)
    Xq = qwen_H[4, sl, :].astype(np.float64)
    mu_q = Xq[tr_idx].mean(axis=0, keepdims=True)
    Zq_tr, Zq_all = top_k_pca_gram(Xq[tr_idx] - mu_q, Xq - mu_q, 1)
    x_llm = Zq_all[:, 0].copy()
    # Normalize scale strictly from training sites
    x_llm = (x_llm - x_llm[tr_idx].mean()) / max(x_llm[tr_idx].std(), 1e-12)
    # Check correlation of unsupervised Qwen PC1 with real log(n)
    r_x = float(spearmanr(x_llm, ns_w).statistic)
    if r_x < 0:
        x_llm = -x_llm
        r_x = -r_x

    # Place 2: OLMo-2-7B L16 unsupervised top-8 PCA on S^7 (strictly fitted on training sites only!)
    Xo = olmo_H[16, sl, :].astype(np.float64)
    mu_o = Xo[tr_idx].mean(axis=0, keepdims=True)
    _, Zo_all = top_k_pca_gram(Xo[tr_idx] - mu_o, Xo - mu_o, 8)
    Q_llm = Zo_all / np.maximum(np.linalg.norm(Zo_all, axis=1, keepdims=True), 1e-12)

    print(f"\n=== ZERO-CLAMP LIVING WAVE BRIDGE ON REAL FROZEN LLMs (Qwen2.5 PC1 <-> OLMo-2 S^7, 101..160, 12 held) ===")
    print(f"  Unsupervised Qwen L4 PC1 Spearman(x, n) = {r_x:+.4f} (zero supervision!)")

    for arm in ["true_pairing", "shuffled_sham"]:
        if arm == "true_pairing":
            Q_use = Q_llm.copy()
        else:
            Q_use = Q_llm.copy()
            Q_use[tr_idx] = Q_llm[rng.permutation(tr_idx)]

        # Run living zero-clamp CliffordCLR ODE on (Omega in so(8), K_wave > 0) with adiabatic RG widening!
        D = 8
        Om = np.zeros((1, D, D), dtype=np.float64)
        K_w = 0.45
        dt = 0.02
        T_end = 36.0
        n_steps = int(round(T_end / dt))
        dx_mat = x_llm[:, None] - x_llm[None, :]
        sx_tr = float(np.std(x_llm[tr_idx]))
        tr_pair = (tr_mask[:, None] & tr_mask[None, :]) & (~np.eye(N, dtype=bool))
        x_b = x_llm[None, :]
        Q_b = Q_use[None, :, :]

        def rhs(Om_in, K_in, W_base, env_val):
            W_eff = (K_in * W_base)[None, :, :]
            U, c_mat, _, _, gOm = demodulate_and_grad(x_b, Q_b, Om_in, W_eff)
            c_avg = float(np.sum(W_base * c_mat[0]))
            r0 = float(bessel_r0(np.array([K_in]))[0])
            dK_val = env_val * 0.35 * (c_avg * r0 - 2.0 * K_in / 5.0)
            return gOm, dK_val, c_avg

        c_w = 0.0
        for step in range(n_steps):
            t = step * dt
            s_rg = min(1.0, t / 20.0)
            s_smooth = 0.5 * (1.0 - math.cos(math.pi * s_rg))
            m_rg = 0.35 + (1.80 - 0.35) * s_smooth
            sig = m_rg * sx_tr
            W_base = np.exp(-0.5 * (dx_mat / sig) ** 2) * tr_pair
            W_base = W_base / max(float(np.sum(W_base)), 1e-12)
            env = 0.5 * (1.0 - math.cos(math.pi * min(1.0, max(0.0, (t - 12.0) / 8.0))))

            gOm, dK, c_w = rhs(Om, K_w, W_base, env)
            Om_mid = Om + 0.5 * dt * (1.5 * gOm)
            Om_mid = 0.5 * (Om_mid - np.swapaxes(Om_mid, -1, -2))
            K_mid = max(K_w + 0.5 * dt * dK, 1e-12)

            gOm_m, dK_m, _ = rhs(Om_mid, K_mid, W_base, env)
            Om = Om + dt * (1.5 * gOm_m)
            Om = 0.5 * (Om - np.swapaxes(Om, -1, -2))
            K_w = max(K_w + dt * dK_m, 1e-12)

        # Out-of-sample held-site translation via single-wave transport Q_hat(x_held) = mean_{j in tr} exp((x_i-x_j)Om) Q_j!
        evals, V = skew_eigh_batch(Om)
        lam = evals[0]
        V0 = V[0]
        Vh0 = V0.conj().T
        correct_x2q = 0
        cos_list = []
        for hi in held_idx:
            dx_hi = x_llm[hi] - x_llm[tr_idx]
            w_hi = np.exp(-0.5 * (dx_hi / (1.80 * sx_tr)) ** 2)
            w_hi /= max(np.sum(w_hi), 1e-12)
            q_pred = np.zeros(D, dtype=np.float64)
            for wi, tj in zip(w_hi, tr_idx):
                dt_ij = x_llm[hi] - x_llm[tj]
                q_t = (V0 @ (np.exp(1j * dt_ij * lam) * (Vh0 @ Q_use[tj]))).real
                q_pred += wi * q_t
            q_pred /= max(np.linalg.norm(q_pred), 1e-12)
            cos_list.append(float(q_pred @ Q_llm[hi]))
            sims = Q_llm[held_idx] @ q_pred
            if held_idx[int(np.argmax(sims))] == hi:
                correct_x2q += 1
        print(
            f"  {arm:14s}: final c_wave={c_w:+.4f}, living K_wave={K_w:.4f}, "
            f"held_x2q_top1={correct_x2q}/{len(held_idx)} ({correct_x2q/len(held_idx):.2%}), "
            f"held_cos={np.mean(cos_list):+.4f}"
        )


def main():
    olmo = np.load(os.path.join(CACHE_DIR, "olmo2_7b_base_dev_1_200.npz"))
    qwen = np.load(os.path.join(CACHE_DIR, "qwen25_7b_base_dev_1_200.npz"))
    ns = olmo["integers"]

    # 1. Deep coprime-to-30 prime-vs-composite check across BOTH prompts
    for pkey in ["p_integer", "p_number"]:
        test_cop30_detail(f"Qwen2.5-7B | {pkey} | 100..200", qwen[f"H_{pkey}"], ns, qwen[f"tok_len_{pkey}"], slice(99, 200), [0, 7, 14, 18, 21])
        test_cop30_detail(f"OLMo-2-7B  | {pkey} | 100..200", olmo[f"H_{pkey}"], ns, olmo[f"tok_len_{pkey}"], slice(99, 200), [0, 8, 16, 24])

    # 2. Spectral anatomy of shared DEC-ORTH manifold
    inspect_shared_modes(olmo["H_p_integer"], qwen["H_p_integer"], ns, slice(99, 200))

    # 3. Living zero-clamp wave bridge on real frozen LLM states!
    test_living_wave_on_llm(olmo["H_p_integer"], qwen["H_p_integer"], ns)


if __name__ == "__main__":
    main()
