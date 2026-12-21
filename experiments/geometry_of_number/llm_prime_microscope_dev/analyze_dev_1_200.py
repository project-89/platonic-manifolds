"""DEV-ONLY (n = 1..200) Pure-Physics & Analytical Geometry Scout for Milestone 2 (R-J2).

ZERO neural network training, ZERO trained MLP probes, ZERO weight updates.
Strictly analyzes DEV integers n = 1..200 extracted from frozen allenai/OLMo-2-1124-7B
(single-token integers) and Qwen/Qwen2.5-7B (digit-by-digit tokenization) under two
neutral prompts. Confirmatory integers 201..999 are NEVER touched.
"""
import json
import math
import os
import sys
import numpy as np
from scipy.linalg import orthogonal_procrustes
from scipy.stats import spearmanr, mannwhitneyu

CACHE_DIR = os.environ.get("RJ2_DEV_CACHE", os.path.join(os.path.dirname(__file__), "dev_cache"))


def is_prime(n: int) -> bool:
    if n < 2:
        return False
    for d in range(2, int(math.isqrt(n)) + 1):
        if n % d == 0:
            return False
    return True


def prime_factors(n: int) -> list[int]:
    f = []
    d = 2
    x = n
    while d * d <= x:
        if x % d == 0:
            f.append(d)
            while x % d == 0:
                x //= d
        d += 1
    if x > 1:
        f.append(x)
    return f


def build_decimal_basis(ns: np.ndarray, tok_lens: np.ndarray | None = None) -> np.ndarray:
    """Exact decimal-spelling & token-length confound basis for orthogonal projection.

    Includes intercept, one-hot hundreds/tens/ones digits, digit count, digit sum,
    digit-sum mod 3 & mod 9 indicators, repdigit indicators (d1==d0, d2==d1, d2==d0),
    and token length.
    """
    N = len(ns)
    cols = [np.ones(N, dtype=np.float64)]
    d2 = (ns // 100) % 10
    d1 = (ns // 10) % 10
    d0 = ns % 10
    for digits in [d2, d1, d0]:
        for d in range(10):
            cols.append((digits == d).astype(np.float64))
    # Repdigit / palindromic digit-equality indicators (catches 11, 22, ..., 101, 111, 121!)
    cols.append(((ns >= 10) & (d1 == d0)).astype(np.float64))
    cols.append(((ns >= 100) & (d2 == d1)).astype(np.float64))
    cols.append(((ns >= 100) & (d2 == d0)).astype(np.float64))
    ndig = np.array([len(str(int(n))) for n in ns], dtype=np.float64)
    for k in [1, 2, 3]:
        cols.append((ndig == k).astype(np.float64))
    dsum = np.array([sum(int(c) for c in str(int(n))) for n in ns], dtype=np.float64)
    cols.append(dsum)
    for r in range(3):
        cols.append(((dsum.astype(int) % 3) == r).astype(np.float64))
    for r in range(9):
        cols.append(((dsum.astype(int) % 9) == r).astype(np.float64))
    if tok_lens is not None:
        for tl in sorted(set(int(x) for x in tok_lens)):
            cols.append((tok_lens == tl).astype(np.float64))
    B = np.column_stack(cols)
    # Orthonormalize via Gram eigh (100% numerically stable)
    U, s, _ = np.linalg.svd(B, full_matrices=False)
    rank = int(np.sum(s > 1e-10 * s[0]))
    return U[:, :rank]


def residualize(X: np.ndarray, Q_basis: np.ndarray) -> np.ndarray:
    return X - Q_basis @ (Q_basis.T @ X)


def center_and_unit(X: np.ndarray) -> np.ndarray:
    Xc = X - X.mean(axis=0, keepdims=True)
    norms = np.linalg.norm(Xc, axis=1, keepdims=True)
    return Xc / np.maximum(norms, 1e-12)


def upper_tri_corr(G: np.ndarray, K: np.ndarray) -> float:
    iu = np.triu_indices(G.shape[0], k=1)
    g = G[iu]
    k = K[iu]
    sg = np.std(g)
    sk = np.std(k)
    if sg < 1e-12 or sk < 1e-12:
        return 0.0
    return float(np.corrcoef(g, k)[0, 1])


def top_k_pca_gram(Xtr: np.ndarray, Xte: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    """Exact top-k PCA coordinates via symmetric Gram eigh (fast & immune to SVD nonconvergence)."""
    Ktr = Xtr @ Xtr.T
    evals, evecs = np.linalg.eigh(Ktr)
    order = np.argsort(evals)[::-1]
    evals = evals[order]
    evecs = evecs[:, order]
    pos = evals > max(1e-12 * max(evals[0], 1e-12), 1e-14)
    kk = min(k, int(np.sum(pos)))
    if kk == 0:
        return np.zeros((Xtr.shape[0], 1)), np.zeros((Xte.shape[0], 1))
    s = np.sqrt(evals[:kk])
    U = evecs[:, :kk]
    # V = Xtr^T U / s => Ztr = U * s, Zte = Xte @ V = (Xte @ Xtr^T) @ U / s
    Ztr = U * s[None, :]
    Zte = (Xte @ Xtr.T) @ (U / s[None, :])
    return Ztr, Zte


def oos_pca_r2(X: np.ndarray, y: np.ndarray, k: int = 16, n_folds: int = 5) -> float:
    """Strictly out-of-sample analytical PCA projection R^2 (k << N_train, zero training)."""
    N = len(y)
    idx = np.arange(N)
    preds = np.zeros_like(y, dtype=np.float64)
    for fold in range(n_folds):
        te = (idx % n_folds) == fold
        tr = ~te
        mu_x = X[tr].mean(axis=0, keepdims=True)
        Ztr, Zte = top_k_pca_gram(X[tr] - mu_x, X[te] - mu_x, k)
        mu_y = y[tr].mean(axis=0, keepdims=True) if y.ndim == 2 else y[tr].mean()
        w, *_ = np.linalg.lstsq(Ztr, y[tr] - mu_y, rcond=None)
        preds[te] = Zte @ w + mu_y
    ss_res = float(np.sum((y - preds) ** 2))
    ss_tot = float(np.sum((y - y.mean(axis=0, keepdims=True)) ** 2)) if y.ndim == 2 else float(np.sum((y - y.mean()) ** 2))
    return 1.0 - ss_res / max(ss_tot, 1e-12)


def cross_model_procrustes(XA: np.ndarray, XB: np.ndarray, k: int = 16, seed: int = 0) -> dict:
    """Unsupervised top-k PCA + strictly held-out rigid orthogonal Procrustes O(k)."""
    N = XA.shape[0]
    rng = np.random.default_rng(seed)
    perm = rng.permutation(N)
    tr = perm[: N // 2]
    te = perm[N // 2 :]

    def embed_train_test(X):
        mu = X[tr].mean(axis=0, keepdims=True)
        Ztr, Zte = top_k_pca_gram(X[tr] - mu, X[te] - mu, k)
        Ztr = Ztr / np.maximum(np.linalg.norm(Ztr, axis=1, keepdims=True), 1e-12)
        Zte = Zte / np.maximum(np.linalg.norm(Zte, axis=1, keepdims=True), 1e-12)
        return Ztr, Zte

    ZA_tr, ZA_te = embed_train_test(XA)
    ZB_tr, ZB_te = embed_train_test(XB)
    kk = min(ZA_tr.shape[1], ZB_tr.shape[1])
    ZA_tr, ZA_te = ZA_tr[:, :kk], ZA_te[:, :kk]
    ZB_tr, ZB_te = ZB_tr[:, :kk], ZB_te[:, :kk]
    ZA_tr /= np.maximum(np.linalg.norm(ZA_tr, axis=1, keepdims=True), 1e-12)
    ZA_te /= np.maximum(np.linalg.norm(ZA_te, axis=1, keepdims=True), 1e-12)
    ZB_tr /= np.maximum(np.linalg.norm(ZB_tr, axis=1, keepdims=True), 1e-12)
    ZB_te /= np.maximum(np.linalg.norm(ZB_te, axis=1, keepdims=True), 1e-12)

    Q, _ = orthogonal_procrustes(ZA_tr, ZB_tr)
    pred_te = ZA_te @ Q
    cos_diag = np.sum(pred_te * ZB_te, axis=1)
    sim = pred_te @ ZB_te.T
    ranks = np.argsort(-sim, axis=1)
    top1 = float(np.mean(ranks[:, 0] == np.arange(len(te))))
    top5 = float(np.mean([i in ranks[i, :5] for i in range(len(te))]))

    # Shuffled-train null control
    shuf_tr = rng.permutation(len(tr))
    Q_shuf, _ = orthogonal_procrustes(ZA_tr[shuf_tr], ZB_tr)
    pred_shuf = ZA_te @ Q_shuf
    cos_shuf = float(np.mean(np.sum(pred_shuf * ZB_te, axis=1)))
    sim_shuf = pred_shuf @ ZB_te.T
    top1_shuf = float(np.mean(np.argmax(sim_shuf, axis=1) == np.arange(len(te))))

    return {
        "cos_held": float(np.mean(cos_diag)),
        "top1_held": top1,
        "top5_held": top5,
        "cos_shuf": cos_shuf,
        "top1_shuf": top1_shuf,
    }


def wave_sieve_probes(X_unit: np.ndarray, ns: np.ndarray) -> dict:
    """Zero-parameter wave-sieve subharmonic alignment & coprime-to-30 prime-vs-composite probes."""
    G = X_unit @ X_unit.T  # N x N cosine matrix
    n_to_idx = {int(n): i for i, n in enumerate(ns)}

    # 1. Divisor subharmonic cosine vs size-matched non-divisor control
    div_cos = []
    nondiv_cos = []
    for i, n in enumerate(ns):
        n_int = int(n)
        divs = [d for d in range(2, n_int) if n_int % d == 0 and d in n_to_idx]
        if not divs:
            continue
        for d in divs:
            j = n_to_idx[d]
            div_cos.append(G[i, j])
            # Nearest non-divisor to d in ns (excluding n itself)
            cands = [d + delta for delta in [-1, 1, -2, 2, -3, 3] if (d + delta) in n_to_idx and (d + delta) != n_int and n_int % (d + delta) != 0 and (d + delta) >= 2]
            if cands:
                nondiv_cos.append(G[i, n_to_idx[cands[0]]])

    # 2. Coprime-to-30 primes vs composites (ZERO mod 2, mod 3, mod 5 decimal clues!)
    cop30_p = [i for i, n in enumerate(ns) if math.gcd(int(n), 30) == 1 and int(n) >= 7 and is_prime(int(n))]
    cop30_c = [i for i, n in enumerate(ns) if math.gcd(int(n), 30) == 1 and int(n) >= 7 and not is_prime(int(n))]

    # Mean cosine to all other numbers (isolation test: do primes stand alone?)
    np.fill_diagonal(G, np.nan)
    mean_sim = np.nanmean(G, axis=1)
    # InfoNCE local density at beta=8
    G_clean = np.where(np.isnan(G), -1e9, G)
    lse = np.log(np.mean(np.exp(8.0 * (G_clean - np.max(G_clean, axis=1, keepdims=True))), axis=1)) + 8.0 * np.max(G_clean, axis=1)
    lse /= 8.0

    # Prime-prime vs prime-composite cosine within coprime-to-30
    if len(cop30_p) >= 3 and len(cop30_c) >= 3:
        p_idx = np.array(cop30_p)
        c_idx = np.array(cop30_c)
        pp_vals = G[np.ix_(p_idx, p_idx)]
        cc_vals = G[np.ix_(c_idx, c_idx)]
        pc_vals = G[np.ix_(p_idx, c_idx)]
        pp_mean = float(np.nanmean(pp_vals))
        cc_mean = float(np.nanmean(cc_vals))
        pc_mean = float(np.nanmean(pc_vals))
        # Log-matched subset: restrict primes to n >= 49 (same scale as cop30 composites 49..187)
        p_hi = [i for i in cop30_p if int(ns[i]) >= 49]
        p_iso = float(np.mean(lse[p_hi]))
        c_iso = float(np.mean(lse[c_idx]))
        _, p_mwu_iso = mannwhitneyu(lse[p_hi], lse[c_idx], alternative="two-sided")
        # Centroid separation (leave-one-out cosine to prime centroid vs composite centroid)
        all_hi = p_hi + cop30_c
        correct_loo = 0
        for i in all_hi:
            is_p = i in p_hi
            p_other = [j for j in p_hi if j != i]
            c_other = [j for j in cop30_c if j != i]
            mu_p = X_unit[p_other].mean(axis=0)
            mu_c = X_unit[c_other].mean(axis=0)
            mu_p /= max(np.linalg.norm(mu_p), 1e-12)
            mu_c /= max(np.linalg.norm(mu_c), 1e-12)
            pred_p = float(X_unit[i] @ mu_p) > float(X_unit[i] @ mu_c)
            if pred_p == is_p:
                correct_loo += 1
        loo_acc = correct_loo / len(all_hi)
    else:
        pp_mean = cc_mean = pc_mean = p_iso = c_iso = p_mwu_iso = loo_acc = float("nan")

    return {
        "n_div_pairs": len(div_cos),
        "div_cos_mean": float(np.mean(div_cos)) if div_cos else float("nan"),
        "nondiv_cos_mean": float(np.mean(nondiv_cos)) if nondiv_cos else float("nan"),
        "div_minus_nondiv": float(np.mean(div_cos) - np.mean(nondiv_cos)) if div_cos and nondiv_cos else float("nan"),
        "n_cop30_p_hi": len([i for i in cop30_p if int(ns[i]) >= 49]),
        "n_cop30_c": len(cop30_c),
        "cop30_pp_minus_pc": pp_mean - pc_mean,
        "cop30_cc_minus_pc": cc_mean - pc_mean,
        "cop30_p_infonce_density": p_iso,
        "cop30_c_infonce_density": c_iso,
        "cop30_iso_mwu_p": float(p_mwu_iso),
        "cop30_loo_centroid_acc": float(loo_acc),
    }


def analyze_slice(name: str, H_all: np.ndarray, ns: np.ndarray, tok_lens: np.ndarray, sl: slice):
    ns_s = ns[sl]
    tl_s = tok_lens[sl]
    Q_dec = build_decimal_basis(ns_s, tl_s)
    log_n = np.log(ns_s.astype(np.float64))
    lin_n = ns_s.astype(np.float64)

    K_log = -np.abs(log_n[:, None] - log_n[None, :])
    K_lin = -np.abs(lin_n[:, None] - lin_n[None, :])
    moduli = [2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 30]
    K_mods = {m: np.cos(2.0 * np.pi * (ns_s[:, None] - ns_s[None, :]) / m) for m in moduli}
    Y_mods = {m: np.column_stack([np.cos(2.0 * np.pi * ns_s / m), np.sin(2.0 * np.pi * ns_s / m)]) for m in moduli}

    n_layers = H_all.shape[0]
    probe_layers = sorted(set([0, 1, 2, 4, 8, 12, 16, 20, 24, n_layers - 4, n_layers - 2, n_layers - 1]))
    probe_layers = [l for l in probe_layers if 0 <= l < n_layers]

    print(f"\n==================== {name} (N={len(ns_s)}, dec_rank={Q_dec.shape[1]}) ====================")
    print("Layer | raw_log  raw_lin | dec_log  dec_lin | OOS_log(raw/dec) | Gram mod:  2     3     5     7    11    13    30 | dec-orth mod:  7    11    13  | OOS_m7(dec) OOS_m11(dec)")
    best_layer = 0
    best_score = -1e9
    for li in probe_layers:
        X = H_all[li, sl, :].astype(np.float64)
        X_raw_u = center_and_unit(X)
        X_dec = residualize(X, Q_dec)
        X_dec_u = center_and_unit(X_dec)

        G_raw = X_raw_u @ X_raw_u.T
        G_dec = X_dec_u @ X_dec_u.T

        r_log_raw = upper_tri_corr(G_raw, K_log)
        r_lin_raw = upper_tri_corr(G_raw, K_lin)
        r_log_dec = upper_tri_corr(G_dec, K_log)
        r_lin_dec = upper_tri_corr(G_dec, K_lin)

        r2_log_raw = oos_pca_r2(X_raw_u, log_n, k=16)
        r2_log_dec = oos_pca_r2(X_dec_u, log_n, k=16)

        gm = {m: upper_tri_corr(G_raw, K_mods[m]) for m in [2, 3, 5, 7, 11, 13, 30]}
        gmd = {m: upper_tri_corr(G_dec, K_mods[m]) for m in [7, 11, 13]}
        r2_m7_dec = oos_pca_r2(X_dec_u, Y_mods[7], k=16)
        r2_m11_dec = oos_pca_r2(X_dec_u, Y_mods[11], k=16)

        print(
            f" L{li:2d}  | {r_log_raw:+.4f}  {r_lin_raw:+.4f} | {r_log_dec:+.4f}  {r_lin_dec:+.4f} | "
            f"{r2_log_raw:+.3f} / {r2_log_dec:+.3f}   | "
            f"{gm[2]:+.3f} {gm[3]:+.3f} {gm[5]:+.3f} {gm[7]:+.3f} {gm[11]:+.3f} {gm[13]:+.3f} {gm[30]:+.3f} | "
            f"        {gmd[7]:+.3f} {gmd[11]:+.3f} {gmd[13]:+.3f} | "
            f"  {r2_m7_dec:+.3f}       {r2_m11_dec:+.3f}"
        )
        if r_log_raw > best_score and li > 0:
            best_score = r_log_raw
            best_layer = li

    # Detailed wave-sieve probe at early/mid/late layers
    print(f"--- Wave-Sieve & Coprime-30 Prime Probes ({name}) ---")
    for li in sorted(set([0, n_layers // 4, n_layers // 2, (3 * n_layers) // 4, n_layers - 1, best_layer])):
        X = H_all[li, sl, :].astype(np.float64)
        ws_raw = wave_sieve_probes(center_and_unit(X), ns_s)
        ws_dec = wave_sieve_probes(center_and_unit(residualize(X, Q_dec)), ns_s)
        print(
            f"  L{li:2d} RAW: div-nondiv={ws_raw['div_minus_nondiv']:+.4f} | cop30(p={ws_raw['n_cop30_p_hi']},c={ws_raw['n_cop30_c']}): "
            f"pp-pc={ws_raw['cop30_pp_minus_pc']:+.4f}, cc-pc={ws_raw['cop30_cc_minus_pc']:+.4f}, "
            f"iso(p/c)={ws_raw['cop30_p_infonce_density']:.3f}/{ws_raw['cop30_c_infonce_density']:.3f} (p={ws_raw['cop30_iso_mwu_p']:.3g}), "
            f"LOO={ws_raw['cop30_loo_centroid_acc']:.3f}"
        )
        print(
            f"  L{li:2d} DEC: div-nondiv={ws_dec['div_minus_nondiv']:+.4f} | cop30: "
            f"pp-pc={ws_dec['cop30_pp_minus_pc']:+.4f}, cc-pc={ws_dec['cop30_cc_minus_pc']:+.4f}, "
            f"iso(p/c)={ws_dec['cop30_p_infonce_density']:.3f}/{ws_dec['cop30_c_infonce_density']:.3f} (p={ws_dec['cop30_iso_mwu_p']:.3g}), "
            f"LOO={ws_dec['cop30_loo_centroid_acc']:.3f}"
        )
    return best_layer


def main():
    meta = json.load(open(os.path.join(CACHE_DIR, "dev_meta.json")))
    print("DEV meta:", {k: v for k, v in meta.items() if k != "dev_models"})

    olmo = np.load(os.path.join(CACHE_DIR, "olmo2_7b_base_dev_1_200.npz"))
    qwen = np.load(os.path.join(CACHE_DIR, "qwen25_7b_base_dev_1_200.npz"))
    ns = olmo["integers"]

    # Analyze full 1..200 AND uniform 3-digit 100..200
    b_olmo = analyze_slice("OLMo-2-7B | p_integer | 1..200", olmo["H_p_integer"], ns, olmo["tok_len_p_integer"], slice(0, 200))
    b_qwen = analyze_slice("Qwen2.5-7B | p_integer | 1..200", qwen["H_p_integer"], ns, qwen["tok_len_p_integer"], slice(0, 200))
    analyze_slice("OLMo-2-7B | p_integer | 100..200 (3-digit)", olmo["H_p_integer"], ns, olmo["tok_len_p_integer"], slice(99, 200))
    analyze_slice("Qwen2.5-7B | p_integer | 100..200 (3-digit)", qwen["H_p_integer"], ns, qwen["tok_len_p_integer"], slice(99, 200))

    # Cross-model Rigid O(k) Procrustes Alignment: single-token OLMo-2 vs digit-by-digit Qwen2.5!
    print("\n==================== CROSS-MODEL RIGID O(k) PROCRUSTES (OLMo-2 <-> Qwen2.5) ====================")
    for slice_name, sl in [("1..200", slice(0, 200)), ("100..200 (3-digit)", slice(99, 200))]:
        ns_s = ns[sl]
        Q_dec = build_decimal_basis(ns_s)
        for frac in [0.0, 0.25, 0.5, 0.75, 1.0]:
            lo = min(int(round(frac * (olmo["H_p_integer"].shape[0] - 1))), olmo["H_p_integer"].shape[0] - 1)
            lq = min(int(round(frac * (qwen["H_p_integer"].shape[0] - 1))), qwen["H_p_integer"].shape[0] - 1)
            XA = olmo["H_p_integer"][lo, sl, :].astype(np.float64)
            XB = qwen["H_p_integer"][lq, sl, :].astype(np.float64)
            res_raw = cross_model_procrustes(XA, XB, k=16, seed=42)
            res_dec = cross_model_procrustes(residualize(XA, Q_dec), residualize(XB, Q_dec), k=16, seed=42)
            # Also prompt-invariance within OLMo-2 and within Qwen2.5
            XA2 = olmo["H_p_number"][lo, sl, :].astype(np.float64)
            res_prompt = cross_model_procrustes(XA, XA2, k=16, seed=42)
            print(
                f"  {slice_name:18s} depth={frac:.2f} (L{lo:2d}/L{lq:2d}) | "
                f"RAW cos={res_raw['cos_held']:+.3f} (shuf {res_raw['cos_shuf']:+.3f}) top1={res_raw['top1_held']:.2f} top5={res_raw['top5_held']:.2f} | "
                f"DEC-ORTH cos={res_dec['cos_held']:+.3f} (shuf {res_dec['cos_shuf']:+.3f}) top1={res_dec['top1_held']:.2f} top5={res_dec['top5_held']:.2f} | "
                f"prompt-inv={res_prompt['cos_held']:+.3f}"
            )


if __name__ == "__main__":
    main()
