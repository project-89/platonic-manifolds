"""Strictly DEV-only multi-scale (D=3,4,5,6) prime memorization vs. computation scout.

Uses ONLY DEV_POOL integers (`sha256('rj4_dev_seal_v1:{n}') % 5 == 0`) — 100% disjoint
from the future sealed confirmatory pool (`% 5 != 0`). Probes ONLY `qwen25_7b_base`
and `falcon3_7b_base` on MPS to measure:
  1. All-layer (l = 0..L) extraction wall time and float32 memory.
  2. Exact surface-basis (`Q_surf`) rank, mod-4 annihilation, and Layer-0 null calibration.
  3. DEV exploratory layer curves across:
     - P_obscure vs C_small (coprime to 30, spf in {7, 11, 13}, non-square)
     - P_obscure vs C_hard  (coprime to 30, large-factor semiprimes / large spf, non-square)
     - C_small   vs C_hard  (pure small-divisor detection without primality!)
     - P_famous  vs C_near  (memorization/familiarity anchor on DEV famous primes)
     - Zero-shot D=3 prime axis transferred with ZERO refitting onto D=4,5,6!
     - Mod-7, mod-11, mod-13, mod-17 divisor clustering across all layers 0..L!
"""
from __future__ import annotations

import gc
import hashlib
import math
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from experiments.geometry_of_number.llm_operator_bridge.extract_extra import CONFIRMATORY_SIX_MODELS
from experiments.geometry_of_number.llm_prime_microscope.extract import resolve_model_source


def is_dev(n: int) -> bool:
    return int(hashlib.sha256(f"rj4_dev_seal_v1:{n}".encode()).hexdigest(), 16) % 5 == 0


def smallest_prime_factor(n: int) -> int:
    if n < 2:
        return n
    if n % 2 == 0:
        return 2
    d = 3
    while d * d <= n:
        if n % d == 0:
            return d
        d += 2
    return n


def is_prime(n: int) -> bool:
    return n >= 2 and smallest_prime_factor(n) == n


def is_square(n: int) -> bool:
    r = math.isqrt(n)
    return r * r == n


def hash_order(tag: str, n: int) -> str:
    return hashlib.sha256(f"{tag}:{n}".encode()).hexdigest()


def is_notable_digit_pattern(n: int) -> bool:
    s = str(n)
    if s == s[::-1]:  # palindrome
        return True
    if len(set(s)) <= 2:  # repunit / 2-digit pattern like 10007, 99991
        return True
    if 1900 <= n <= 2099:  # calendar years
        return True
    # near powers of 2 or 10
    for k in range(3, 21):
        if abs(n - (1 << k)) <= 32:
            return True
    for k in range(3, 7):
        if abs(n - (10 ** k)) <= 100:
            return True
    return False


def build_dev_dataset() -> Tuple[List[int], Dict[str, np.ndarray]]:
    """Build strictly DEV_POOL balanced factorial dataset across D = 3, 4, 5, 6."""
    items: List[Tuple[int, int, str]] = []  # (n, D, cls)
    seen = set()

    def add_item(n: int, D: int, cls: str):
        assert is_dev(n), f"LEAK: {n} not in DEV_POOL!"
        if n not in seen:
            seen.add(n)
            items.append((n, D, cls))

    # D = 3 DEV anchor (strictly from 201..999 DEV_POOL, coprime to 30, non-square)
    d3_cands = [n for n in range(201, 1000) if n % 2 and n % 3 and n % 5 and not is_square(n) and is_dev(n)]
    for n in d3_cands:
        if is_prime(n):
            add_item(n, 3, "P_obscure")
        elif smallest_prime_factor(n) in (7, 11, 13):
            add_item(n, 3, "C_small")
        else:
            add_item(n, 3, "C_hard")

    # D = 4, 5, 6 DEV balanced sampling (60 per class per scale)
    hard_spf_min = {4: 31, 5: 101, 6: 317}
    for D in (4, 5, 6):
        lo, hi = 10 ** (D - 1) + 1, 10 ** D
        rng = np.random.default_rng(4000 + D)
        # deterministic scan over hash-ordered candidates
        # For D=6, scanning all 900k takes ~0.5s; sampling via rng on coprime-to-30 DEV is instant
        P_obs, C_sm, C_hd = [], [], []
        if D <= 5:
            pool = [n for n in range(lo, hi, 2) if n % 3 and n % 5 and not is_square(n) and is_dev(n)]
            rng.shuffle(pool)
        else:
            # Generate 40k random 6-digit coprime-to-30 DEV candidates deterministically
            pool_set = set()
            pool = []
            while len(pool) < 25000:
                cand = int(rng.integers(lo, hi))
                if cand % 2 and cand % 3 and cand % 5 and not is_square(cand) and is_dev(cand) and cand not in pool_set:
                    pool_set.add(cand)
                    pool.append(cand)
        for n in pool:
            if len(P_obs) >= 60 and len(C_sm) >= 60 and len(C_hd) >= 60:
                break
            if is_notable_digit_pattern(n):
                continue
            spf = smallest_prime_factor(n)
            if spf == n:
                if len(P_obs) < 60:
                    P_obs.append(n)
            elif spf in (7, 11, 13):
                if len(C_sm) < 60:
                    C_sm.append(n)
            elif spf >= hard_spf_min[D]:
                if len(C_hd) < 60:
                    C_hd.append(n)
        for n in P_obs:
            add_item(n, D, "P_obscure")
        for n in C_sm:
            add_item(n, D, "C_small")
        for n in C_hd:
            add_item(n, D, "C_hard")

    # Famous DEV primes (strictly those in DEV_POOL) + matched nearest coprime-to-30 composite
    famous_candidates = [
        # Years
        *[y for y in range(1901, 2099) if is_prime(y)],
        # Near powers of 2 & 10, palindromic primes, Mersenne/Fermat/classic primes
        1009, 1013, 1021, 1237, 1331, 1499, 1601, 1721, 1723, 1777, 1801, 2047, 2053,
        3001, 3137, 4093, 4099, 5003, 6007, 7001, 7919, 8191, 9001, 9973,
        10007, 10009, 10037, 12347, 16381, 31337, 32749, 32771, 65521, 65537, 99991,
        100003, 100019, 100043, 131071, 262139, 524287, 999983,
    ]
    fam_dev_primes = [n for n in sorted(set(famous_candidates)) if n >= 1000 and is_prime(n) and is_dev(n)]
    for p in fam_dev_primes:
        D = len(str(p))
        add_item(p, D, "P_famous")
        # find nearest DEV coprime-to-30 composite within +-60
        for delta in range(2, 120, 2):
            for cand in (p + delta, p - delta):
                if len(str(cand)) == D and cand % 2 and cand % 3 and cand % 5 and not is_prime(cand) and not is_square(cand) and is_dev(cand) and cand not in seen:
                    add_item(cand, D, "C_famous_near")
                    break
            else:
                continue
            break

    items.sort(key=lambda x: (x[1], x[0]))
    ns = [x[0] for x in items]
    meta = {
        "integers": np.array(ns, dtype=np.int64),
        "digits": np.array([x[1] for x in items], dtype=np.int32),
        "cls": np.array([x[2] for x in items]),
        "spf": np.array([smallest_prime_factor(x[0]) for x in items], dtype=np.int64),
    }
    return ns, meta


def build_surface_basis(ns: np.ndarray, D: int) -> np.ndarray:
    """Orthonormal basis spanning all single-digit one-hots, nonlinear last-2-digit (d1,d0),
    leading-2-digit (d_{D-1}, d_{D-2}), and smooth magnitude (1, log n, n, n^2)."""
    n_int = ns.astype(np.int64)
    N = len(n_int)
    cols: List[np.ndarray] = [np.ones(N, dtype=np.float64)]
    # Smooth magnitude
    logn = np.log(n_int.astype(np.float64))
    logn = (logn - logn.mean()) / (logn.std() + 1e-12)
    nf = (n_int.astype(np.float64) - n_int.mean()) / (n_int.std() + 1e-12)
    cols.extend([logn, nf, nf ** 2])
    # Extract digits d_{D-1}..d_0
    digs = np.zeros((N, D), dtype=np.int32)
    tmp = n_int.copy()
    for pos in range(D - 1, -1, -1):
        digs[:, pos] = tmp % 10
        tmp //= 10
    # All single-digit one-hots
    for pos in range(D):
        for v in range(10):
            c = (digs[:, pos] == v).astype(np.float64)
            if c.sum() > 0:
                cols.append(c)
    # Full nonlinear last-2-digit interaction (d1, d0) -> annihilates mod 4, mod 20, mod 25, mod 100!
    last2 = n_int % 100
    for v in sorted(set(last2.tolist())):
        cols.append((last2 == v).astype(np.float64))
    # Leading-2-digit interaction (d_{D-1}, d_{D-2})
    if D >= 3:
        lead2 = digs[:, 0] * 10 + digs[:, 1]
        for v in sorted(set(lead2.tolist())):
            cols.append((lead2 == v).astype(np.float64))
    M = np.column_stack(cols)
    U, s, _ = np.linalg.svd(M, full_matrices=False)
    rank = int(np.sum(s > 1e-10 * s[0]))
    return U[:, :rank]


def auroc_exact(y_true: np.ndarray, scores: np.ndarray) -> float:
    pos = scores[y_true == 1]
    neg = scores[y_true == 0]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    # exact Mann-Whitney U
    diff = pos[:, None] - neg[None, :]
    return float((np.sum(diff > 0) + 0.5 * np.sum(diff == 0)) / (len(pos) * len(neg)))


def cv_centroid_auroc(X: np.ndarray, Q_surf: np.ndarray, y: np.ndarray, n_folds: int = 5) -> float:
    """Zero-NN analytical centroid difference on strictly train-only Q_surf-residualized unit vectors."""
    N = len(y)
    # Deterministic stratified folds
    pos_idx = np.where(y == 1)[0]
    neg_idx = np.where(y == 0)[0]
    oof = np.zeros(N, dtype=np.float64)
    for f in range(n_folds):
        te = np.concatenate([pos_idx[f::n_folds], neg_idx[f::n_folds]])
        mask = np.ones(N, dtype=bool)
        mask[te] = False
        tr = np.where(mask)[0]
        # Train-only projection out of Q_surf
        Q_tr = Q_surf[tr]
        beta, *_ = np.linalg.lstsq(Q_tr, X[tr], rcond=None)
        R_tr = X[tr] - Q_tr @ beta
        R_te = X[te] - Q_surf[te] @ beta
        # Unit-normalize residual vectors (skip tiny zero-norm vectors safely -> score 0)
        ntr = np.linalg.norm(R_tr, axis=1, keepdims=True)
        nte = np.linalg.norm(R_te, axis=1, keepdims=True)
        if float(np.max(ntr)) < 1e-11:
            oof[te] = 0.0
            continue
        U_tr = R_tr / np.maximum(ntr, 1e-12)
        U_te = R_te / np.maximum(nte, 1e-12)
        y_tr = y[tr]
        w = U_tr[y_tr == 1].mean(axis=0) - U_tr[y_tr == 0].mean(axis=0)
        wn = np.linalg.norm(w)
        if wn < 1e-12:
            oof[te] = 0.0
        else:
            oof[te] = U_te @ (w / wn)
    return auroc_exact(y, oof)


def divisor_cluster_delta(X: np.ndarray, Q_surf: np.ndarray, ns: np.ndarray, mod: int) -> float:
    """Mean cosine difference: within mult-of-mod vs cross mult/non-mult on residualized unit states."""
    R = X - Q_surf @ (Q_surf.T @ X)
    nr = np.linalg.norm(R, axis=1, keepdims=True)
    if float(np.max(nr)) < 1e-11:
        return 0.0
    U = R / np.maximum(nr, 1e-12)
    m = (ns % mod == 0)
    if m.sum() < 4 or (~m).sum() < 4:
        return float("nan")
    G = U @ U.T
    idx_m = np.where(m)[0]
    idx_n = np.where(~m)[0]
    sub_mm = G[np.ix_(idx_m, idx_m)]
    within = (sub_mm.sum() - len(idx_m)) / (len(idx_m) * (len(idx_m) - 1))
    cross = float(G[np.ix_(idx_m, idx_n)].mean())
    return float(within - cross)


def extract_all_layers(spec: Dict[str, str], ns: List[int], hf_cache: str, device: str = "mps", batch_size: int = 32):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    src, rev = resolve_model_source(spec["repo"], spec["revision"], hf_cache, local_only=True)
    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(src, local_files_only=True)
    dtype = torch.bfloat16 if device in ("cuda", "mps") else torch.float32
    model = AutoModelForCausalLM.from_pretrained(src, dtype=dtype, local_files_only=True)
    model.to(device)
    model.eval()
    n_layers = int(model.config.num_hidden_layers)
    hidden = int(model.config.hidden_size)
    texts = [f"The integer is {n}" for n in ns]
    encoded = [tok.encode(t, add_special_tokens=True) for t in texts]
    H = np.zeros((n_layers + 1, len(ns), hidden), dtype=np.float32)

    by_len: Dict[int, List[int]] = {}
    for i, ids in enumerate(encoded):
        by_len.setdefault(len(ids), []).append(i)

    with torch.no_grad():
        for _, idxs in sorted(by_len.items()):
            for s in range(0, len(idxs), batch_size):
                chunk = idxs[s : s + batch_size]
                x = torch.tensor([encoded[i] for i in chunk], dtype=torch.long, device=device)
                out = model(input_ids=x, output_hidden_states=True, use_cache=False)
                for l in range(n_layers + 1):
                    vals = out.hidden_states[l][:, -1, :].float().cpu().numpy()
                    for ci, orig in enumerate(chunk):
                        H[l, orig] = vals[ci]
    wall = time.time() - t0
    del model
    gc.collect()
    if device == "mps":
        torch.mps.empty_cache()
    print(f"[{spec['tag']}] Extracted ALL {n_layers+1} layers x {len(ns)} ints x {hidden}d in {wall:.2f}s", flush=True)
    return H


def main():
    ns, meta = build_dev_dataset()
    print("=== DEV DATASET COUNTS ===")
    for D in (3, 4, 5, 6):
        m = meta["digits"] == D
        vals, cnts = np.unique(meta["cls"][m], return_counts=True)
        print(f"  D={D} (N={m.sum()}): {dict(zip(vals.tolist(), cnts.tolist()))}")

    # Quick Q_surf diagnostic check on mod 4, 7, 11, 13
    for D in (3, 4, 5, 6):
        m = meta["digits"] == D
        n_sub = meta["integers"][m]
        Q = build_surface_basis(n_sub, D)
        res = {}
        for mod in (4, 7, 11, 13):
            y = (n_sub % mod == 0).astype(np.float64)
            y = y - y.mean()
            r = np.linalg.norm(y - Q @ (Q.T @ y)) / (np.linalg.norm(y) + 1e-12)
            res[f"mod{mod}"] = round(float(r), 4)
        print(f"  Q_surf D={D}: N={len(n_sub)}, rank={Q.shape[1]}, residuals={res}")

    targets = [m for m in CONFIRMATORY_SIX_MODELS if m["tag"] in ("qwen25_7b_base", "falcon3_7b_base")]
    hf_cache = os.environ.get("HF_HOME", "")
    for spec in targets:
        H = extract_all_layers(spec, ns, hf_cache=hf_cache, device="mps", batch_size=32)
        nL = H.shape[0]
        # Precompute D=3 prime direction at every layer (for zero-shot cross-scale transfer!)
        m3 = meta["digits"] == 3
        n3 = meta["integers"][m3]
        Q3 = build_surface_basis(n3, 3)
        y3 = (meta["cls"][m3] == "P_obscure").astype(int)

        print(f"\n================ {spec['tag']} (ALL LAYERS DEV SCOUT) ================")
        for D in (3, 4, 5, 6):
            mD = meta["digits"] == D
            nD = meta["integers"][mD]
            clsD = meta["cls"][mD]
            QD = build_surface_basis(nD, D)

            # Subsets for pairwise tests
            idx_ps = np.where(np.isin(clsD, ["P_obscure", "C_small"]))[0]
            y_ps = (clsD[idx_ps] == "P_obscure").astype(int)

            idx_ph = np.where(np.isin(clsD, ["P_obscure", "C_hard"]))[0]
            y_ph = (clsD[idx_ph] == "P_obscure").astype(int)

            idx_sh = np.where(np.isin(clsD, ["C_small", "C_hard"]))[0]
            y_sh = (clsD[idx_sh] == "C_hard").astype(int)

            idx_all = np.where(np.isin(clsD, ["P_obscure", "C_small", "C_hard"]))[0]
            y_all = (clsD[idx_all] == "P_obscure").astype(int)

            print(f"\n--- D={D} (N_all={len(idx_all)}, P={y_all.sum()}, C_sm={(clsD=='C_small').sum()}, C_hd={(clsD=='C_hard').sum()}) ---")
            print("  L | P vs C_sm | P vs C_hd | C_hd vs C_sm | ZShot(D3->D) P/sm | ZShot P/hd | mod7   | mod11  | mod13")
            for l in [0, 4, 8, 12, 14, 16, 18, 20, 22, 24, nL - 1]:
                if l >= nL:
                    continue
                XD = H[l, mD].astype(np.float64)
                a_ps = cv_centroid_auroc(XD[idx_ps], QD[idx_ps], y_ps)
                a_ph = cv_centroid_auroc(XD[idx_ph], QD[idx_ph], y_ph) if len(idx_ph) >= 10 else float("nan")
                a_sh = cv_centroid_auroc(XD[idx_sh], QD[idx_sh], y_sh) if len(idx_sh) >= 10 else float("nan")

                # Zero-shot transfer of D=3 prime unit axis (fit strictly on D=3!)
                X3 = H[l, m3].astype(np.float64)
                R3 = X3 - Q3 @ (Q3.T @ X3)
                if np.max(np.linalg.norm(R3, axis=1)) > 1e-11:
                    U3 = R3 / np.maximum(np.linalg.norm(R3, axis=1, keepdims=True), 1e-12)
                    w3 = U3[y3 == 1].mean(axis=0) - U3[y3 == 0].mean(axis=0)
                    w3 = w3 / (np.linalg.norm(w3) + 1e-12)
                    RD = XD - QD @ (QD.T @ XD)
                    UD = RD / np.maximum(np.linalg.norm(RD, axis=1, keepdims=True), 1e-12)
                    sD = UD @ w3
                    zs_ps = auroc_exact(y_ps, sD[idx_ps])
                    zs_ph = auroc_exact(y_ph, sD[idx_ph]) if len(idx_ph) >= 10 else float("nan")
                else:
                    zs_ps = zs_ph = 0.5

                d7 = divisor_cluster_delta(XD[idx_all], QD[idx_all], nD[idx_all], 7)
                d11 = divisor_cluster_delta(XD[idx_all], QD[idx_all], nD[idx_all], 11)
                d13 = divisor_cluster_delta(XD[idx_all], QD[idx_all], nD[idx_all], 13)
                print(f" {l:2d} |   {a_ps:6.3f}  |   {a_ph:6.3f}  |    {a_sh:6.3f}    |      {zs_ps:6.3f}       |   {zs_ph:6.3f}   | {d7:+.3f} | {d11:+.3f} | {d13:+.3f}")

        # Famous vs Near on DEV (pooled across D=4,5,6 using zero-shot D=3 prime axis!)
        m_fam = np.isin(meta["cls"], ["P_famous", "C_famous_near"])
        y_fam = (meta["cls"][m_fam] == "P_famous").astype(int)
        print(f"\n--- FAMOUS vs NEAR (DEV N={m_fam.sum()}, P_fam={y_fam.sum()}) via Zero-Shot D=3 axis ---")
        for l in [0, 8, 12, 16, 20, 24, nL - 1]:
            X3 = H[l, m3].astype(np.float64)
            R3 = X3 - Q3 @ (Q3.T @ X3)
            if np.max(np.linalg.norm(R3, axis=1)) > 1e-11:
                U3 = R3 / np.maximum(np.linalg.norm(R3, axis=1, keepdims=True), 1e-12)
                w3 = U3[y3 == 1].mean(axis=0) - U3[y3 == 0].mean(axis=0)
                w3 = w3 / (np.linalg.norm(w3) + 1e-12)
                Xf = H[l, m_fam].astype(np.float64)
                Uf = Xf / np.maximum(np.linalg.norm(Xf, axis=1, keepdims=True), 1e-12)
                af = auroc_exact(y_fam, Uf @ w3)
            else:
                af = 0.5
            print(f"  L={l:2d}: Famous vs Near ZShot(D3) AUROC = {af:.3f}")


if __name__ == "__main__":
    main()
