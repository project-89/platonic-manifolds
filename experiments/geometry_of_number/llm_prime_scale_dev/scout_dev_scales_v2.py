"""Clean strictly-DEV-only multi-scale scout (v2) saving DEV activations for fast iteration.

Fixes two calibration lessons from v1:
  1. Drops `lead2` bloat from Q_surf (keeping 1, log n, n, n^2 + all single-digit one-hots
     + full nonlinear last-2-digit (d1, d0) -> rank <= 82, well below N_tr >= 192).
  2. Uses float32-safe relative residual floor (||R||_F / ||X||_F < 1e-4 -> annihilated),
     eliminating float32 roundoff amplification at Layer 0 on digit-by-digit models.
  3. Uses strictly DEV_POOL (`sha256('rj4_dev_seal_v1:{n}') % 5 == 0`) with 120/class at
     D = 4, 5, 6 (100% disjoint from SEALED_POOL `% 5 != 0`).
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


def is_notable_digit_pattern(n: int) -> bool:
    s = str(n)
    if s == s[::-1]:
        return True
    if len(set(s)) <= 2:
        return True
    if 1900 <= n <= 2099:
        return True
    for k in range(3, 21):
        if abs(n - (1 << k)) <= 32:
            return True
    for k in range(3, 7):
        if abs(n - (10 ** k)) <= 100:
            return True
    return False


def build_dev_dataset() -> Tuple[List[int], Dict[str, np.ndarray]]:
    items: List[Tuple[int, int, str]] = []
    seen = set()

    def add_item(n: int, D: int, cls: str):
        assert is_dev(n), f"LEAK: {n} not in DEV_POOL!"
        if n not in seen:
            seen.add(n)
            items.append((n, D, cls))

    # D = 3 DEV anchor: 101..999 coprime to 30, non-square, DEV_POOL (~48 items)
    for n in range(101, 1000, 2):
        if n % 3 and n % 5 and not is_square(n) and is_dev(n):
            spf = smallest_prime_factor(n)
            if spf == n:
                add_item(n, 3, "P_obscure")
            elif spf in (7, 11, 13):
                add_item(n, 3, "C_small")
            else:
                add_item(n, 3, "C_hard")

    hard_spf_min = {4: 31, 5: 101, 6: 317}
    per_cls = 120
    for D in (4, 5, 6):
        lo, hi = 10 ** (D - 1) + 1, 10 ** D
        rng = np.random.default_rng(4200 + D)
        P_obs, C_sm, C_hd = [], [], []
        if D <= 5:
            pool = [n for n in range(lo, hi, 2) if n % 3 and n % 5 and not is_square(n) and is_dev(n)]
            rng.shuffle(pool)
        else:
            pool_set = set()
            pool = []
            while len(pool) < 12000:
                cand = int(rng.integers(lo, hi))
                if cand % 2 and cand % 3 and cand % 5 and not is_square(cand) and is_dev(cand) and cand not in pool_set:
                    pool_set.add(cand)
                    pool.append(cand)
        for n in pool:
            if len(P_obs) >= per_cls and len(C_sm) >= per_cls and len(C_hd) >= per_cls:
                break
            if is_notable_digit_pattern(n):
                continue
            spf = smallest_prime_factor(n)
            if spf == n:
                if len(P_obs) < per_cls:
                    P_obs.append(n)
            elif spf in (7, 11, 13):
                if len(C_sm) < per_cls:
                    C_sm.append(n)
            elif spf >= hard_spf_min[D]:
                if len(C_hd) < per_cls:
                    C_hd.append(n)
        for n in P_obs:
            add_item(n, D, "P_obscure")
        for n in C_sm:
            add_item(n, D, "C_small")
        for n in C_hd:
            add_item(n, D, "C_hard")

    # Programmatic famous DEV primes (years + near powers of 2/10 + palindromes + classics)
    famous_set = set()
    for y in range(1901, 2099):
        if is_prime(y):
            famous_set.add(y)
    for k in range(10, 20):
        base = 1 << k
        for d in range(-64, 65):
            if 1000 <= base + d < 1000000 and is_prime(base + d):
                famous_set.add(base + d)
    for k in (3, 4, 5, 6):
        base = 10 ** k
        for d in range(-60, 61):
            if 1000 <= base + d < 1000000 and is_prime(base + d):
                famous_set.add(base + d)
    famous_set.update([1237, 1499, 1721, 1723, 1777, 3137, 7919, 31337, 12347, 131071, 524287])
    fam_dev = sorted(n for n in famous_set if n >= 1000 and is_prime(n) and is_dev(n))
    for p in fam_dev:
        D = len(str(p))
        add_item(p, D, "P_famous")
        for delta in range(2, 120, 2):
            found = False
            for cand in (p + delta, p - delta):
                if len(str(cand)) == D and cand % 2 and cand % 3 and cand % 5 and not is_prime(cand) and not is_square(cand) and is_dev(cand) and cand not in seen:
                    add_item(cand, D, "C_famous_near")
                    found = True
                    break
            if found:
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


def build_surface_basis(ns: np.ndarray, D: int, include_last2: bool = True) -> np.ndarray:
    """Clean low-rank surface basis: 1, log n, n, n^2 + all single-digit one-hots + optional last-2-digit (d1, d0)."""
    n_int = ns.astype(np.int64)
    N = len(n_int)
    cols: List[np.ndarray] = [np.ones(N, dtype=np.float64)]
    logn = np.log(n_int.astype(np.float64))
    logn = (logn - logn.mean()) / (logn.std() + 1e-12)
    nf = (n_int.astype(np.float64) - n_int.mean()) / (n_int.std() + 1e-12)
    cols.extend([logn, nf, nf ** 2])
    digs = np.zeros((N, D), dtype=np.int32)
    tmp = n_int.copy()
    for pos in range(D - 1, -1, -1):
        digs[:, pos] = tmp % 10
        tmp //= 10
    for pos in range(D):
        for v in range(10):
            c = (digs[:, pos] == v).astype(np.float64)
            if c.sum() > 0:
                cols.append(c)
    if include_last2:
        last2 = n_int % 100
        for v in sorted(set(last2.tolist())):
            cols.append((last2 == v).astype(np.float64))
    M = np.column_stack(cols)
    U, s, _ = np.linalg.svd(M, full_matrices=False)
    rank = int(np.sum(s > 1e-10 * s[0]))
    return U[:, :rank]


def auroc_exact(y_true: np.ndarray, scores: np.ndarray) -> float:
    pos = scores[y_true == 1]
    neg = scores[y_true == 0]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    diff = pos[:, None] - neg[None, :]
    return float((np.sum(diff > 0) + 0.5 * np.sum(diff == 0)) / (len(pos) * len(neg)))


def residualize_checked(X_tr: np.ndarray, Q_tr: np.ndarray, X_te: np.ndarray, Q_te: np.ndarray) -> Tuple[np.ndarray, np.ndarray, float]:
    """Train-only OLS projection out of Q with float32-safe relative-residual check."""
    beta, *_ = np.linalg.lstsq(Q_tr, X_tr, rcond=None)
    R_tr = X_tr - Q_tr @ beta
    R_te = X_te - Q_te @ beta
    rel = float(np.linalg.norm(R_tr) / (np.linalg.norm(X_tr) + 1e-12))
    return R_tr, R_te, rel


def cv_auroc(X: np.ndarray, Q_surf: np.ndarray | None, y: np.ndarray, mode: str = "centroid", n_folds: int = 5) -> float:
    """Zero-NN analytical centroid or closed-form Ridge (in Gram space) AUROC, train-only residualized."""
    N = len(y)
    pos_idx = np.where(y == 1)[0]
    neg_idx = np.where(y == 0)[0]
    oof = np.zeros(N, dtype=np.float64)
    for f in range(n_folds):
        te = np.concatenate([pos_idx[f::n_folds], neg_idx[f::n_folds]])
        mask = np.ones(N, dtype=bool)
        mask[te] = False
        tr = np.where(mask)[0]
        if Q_surf is not None:
            R_tr, R_te, rel = residualize_checked(X[tr], Q_surf[tr], X[te], Q_surf[te])
            if rel < 1e-4:
                oof[te] = 0.0
                continue
        else:
            R_tr, R_te = X[tr], X[te]
        mu = R_tr.mean(axis=0, keepdims=True)
        R_tr = R_tr - mu
        R_te = R_te - mu
        ntr = np.linalg.norm(R_tr, axis=1, keepdims=True)
        nte = np.linalg.norm(R_te, axis=1, keepdims=True)
        U_tr = R_tr / np.maximum(ntr, 1e-12)
        U_te = R_te / np.maximum(nte, 1e-12)
        y_tr = y[tr]
        if mode == "centroid":
            w = U_tr[y_tr == 1].mean(axis=0) - U_tr[y_tr == 0].mean(axis=0)
            wn = np.linalg.norm(w)
            oof[te] = 0.0 if wn < 1e-12 else (U_te @ (w / wn))
        elif mode == "ridge":
            # Exact dual Ridge: alpha = (K + lam I)^{-1} y_centered
            yc = (y_tr * 2.0 - 1.0)
            yc = yc - yc.mean()
            K_tr = U_tr @ U_tr.T
            lam = 1.0
            alpha = np.linalg.solve(K_tr + lam * np.eye(len(tr)), yc)
            oof[te] = (U_te @ U_tr.T) @ alpha
    return auroc_exact(y, oof)


def divisor_cluster_delta(X: np.ndarray, Q_surf: np.ndarray, ns: np.ndarray, mod: int) -> float:
    R = X - Q_surf @ (Q_surf.T @ X)
    rel = float(np.linalg.norm(R) / (np.linalg.norm(X) + 1e-12))
    if rel < 1e-4:
        return 0.0
    U = R / np.maximum(np.linalg.norm(R, axis=1, keepdims=True), 1e-12)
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


def extract_or_load(spec: Dict[str, str], ns: List[int], hf_cache: str, cache_dir: Path, device: str = "mps", batch_size: int = 32):
    cache_dir.mkdir(parents=True, exist_ok=True)
    out_npz = cache_dir / f"{spec['tag']}_dev_v2.npz"
    if out_npz.exists():
        d = np.load(out_npz)
        if np.array_equal(d["integers"], np.array(ns, dtype=np.int64)):
            print(f"[{spec['tag']}] Loaded cached DEV activations {d['H'].shape}", flush=True)
            return d["H"]

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    src, _ = resolve_model_source(spec["repo"], spec["revision"], hf_cache, local_only=True)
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
    np.savez(out_npz, integers=np.array(ns, dtype=np.int64), H=H)
    del model
    gc.collect()
    if device == "mps":
        torch.mps.empty_cache()
    print(f"[{spec['tag']}] Extracted & cached ALL {n_layers+1} layers x {len(ns)} ints x {hidden}d in {wall:.2f}s", flush=True)
    return H


def main():
    ns, meta = build_dev_dataset()
    print("=== DEV v2 DATASET COUNTS ===")
    for D in (3, 4, 5, 6):
        m = meta["digits"] == D
        vals, cnts = np.unique(meta["cls"][m], return_counts=True)
        print(f"  D={D} (N={m.sum()}): {dict(zip(vals.tolist(), cnts.tolist()))}")
        n_sub = meta["integers"][m]
        Q = build_surface_basis(n_sub, D, include_last2=(D >= 4))
        res = {}
        for mod in (4, 7, 11, 13):
            y = (n_sub % mod == 0).astype(np.float64)
            y = y - y.mean()
            r = np.linalg.norm(y - Q @ (Q.T @ y)) / (np.linalg.norm(y) + 1e-12)
            res[f"mod{mod}"] = round(float(r), 4)
        print(f"    Q_surf D={D}: N={len(n_sub)}, rank={Q.shape[1]}, residuals={res}")

    targets = [m for m in CONFIRMATORY_SIX_MODELS if m["tag"] in ("qwen25_7b_base", "falcon3_7b_base")]
    hf_cache = os.environ.get("HF_HOME", "")
    cache_dir = Path(os.environ.get("RJ4_DEV_CACHE", "rj4_dev_scout"))
    rj3_dir = Path(os.environ.get("RJ3_CACHE", "rj3_confirm_201_999"))

    for spec in targets:
        H = extract_or_load(spec, ns, hf_cache=hf_cache, cache_dir=cache_dir, device="mps", batch_size=32)
        nL = H.shape[0]
        # D=3 DEV prime axis (using clean linear Q_surf so rank < N_D3)
        m3 = meta["digits"] == 3
        n3 = meta["integers"][m3]
        Q3 = build_surface_basis(n3, 3, include_last2=False)
        y3 = (meta["cls"][m3] == "P_obscure").astype(int)

        print(f"\n================ {spec['tag']} (DEV v2 ALL LAYERS) ================")
        for D in (3, 4, 5, 6):
            mD = meta["digits"] == D
            nD = meta["integers"][mD]
            clsD = meta["cls"][mD]
            QD = build_surface_basis(nD, D, include_last2=(D >= 4))

            idx_ps = np.where(np.isin(clsD, ["P_obscure", "C_small"]))[0]
            y_ps = (clsD[idx_ps] == "P_obscure").astype(int)

            idx_ph = np.where(np.isin(clsD, ["P_obscure", "C_hard"]))[0]
            y_ph = (clsD[idx_ph] == "P_obscure").astype(int)

            idx_sh = np.where(np.isin(clsD, ["C_small", "C_hard"]))[0]
            y_sh = (clsD[idx_sh] == "C_hard").astype(int)

            idx_all = np.where(np.isin(clsD, ["P_obscure", "C_small", "C_hard"]))[0]

            print(f"\n--- D={D} (P={(clsD=='P_obscure').sum()}, C_sm={(clsD=='C_small').sum()}, C_hd={(clsD=='C_hard').sum()}, rank={QD.shape[1]}) ---")
            print("  L | cent P/sm | cent P/hd | cent hd/sm | ridg P/sm | ridg P/hd | ZShot(D3) P/sm | ZShot P/hd | mod7   | mod11  | mod13")
            for l in [0, 4, 8, 12, 14, 16, 18, 20, 22, 24, 26, nL - 1]:
                if l >= nL:
                    continue
                XD = H[l, mD].astype(np.float64)
                c_ps = cv_auroc(XD[idx_ps], QD[idx_ps], y_ps, "centroid")
                c_ph = cv_auroc(XD[idx_ph], QD[idx_ph], y_ph, "centroid") if len(idx_ph) >= 12 else float("nan")
                c_sh = cv_auroc(XD[idx_sh], QD[idx_sh], y_sh, "centroid") if len(idx_sh) >= 12 else float("nan")
                r_ps = cv_auroc(XD[idx_ps], QD[idx_ps], y_ps, "ridge")
                r_ph = cv_auroc(XD[idx_ph], QD[idx_ph], y_ph, "ridge") if len(idx_ph) >= 12 else float("nan")

                # Zero-shot D=3 prime unit direction applied to D (ZERO refitting!)
                X3 = H[l, m3].astype(np.float64)
                R3 = X3 - Q3 @ (Q3.T @ X3)
                rel3 = float(np.linalg.norm(R3) / (np.linalg.norm(X3) + 1e-12))
                RD = XD - QD @ (QD.T @ XD)
                relD = float(np.linalg.norm(RD) / (np.linalg.norm(XD) + 1e-12))
                if rel3 >= 1e-4 and relD >= 1e-4:
                    U3 = R3 / np.maximum(np.linalg.norm(R3, axis=1, keepdims=True), 1e-12)
                    w3 = U3[y3 == 1].mean(axis=0) - U3[y3 == 0].mean(axis=0)
                    w3 /= np.linalg.norm(w3) + 1e-12
                    UD = RD / np.maximum(np.linalg.norm(RD, axis=1, keepdims=True), 1e-12)
                    sD = UD @ w3
                    zs_ps = auroc_exact(y_ps, sD[idx_ps])
                    zs_ph = auroc_exact(y_ph, sD[idx_ph]) if len(idx_ph) >= 12 else float("nan")
                else:
                    zs_ps = zs_ph = 0.5

                d7 = divisor_cluster_delta(XD[idx_all], QD[idx_all], nD[idx_all], 7)
                d11 = divisor_cluster_delta(XD[idx_all], QD[idx_all], nD[idx_all], 11)
                d13 = divisor_cluster_delta(XD[idx_all], QD[idx_all], nD[idx_all], 13)
                print(
                    f" {l:2d} |   {c_ps:6.3f}  |   {c_ph:6.3f}  |   {c_sh:6.3f}   |   {r_ps:6.3f}  |   {r_ph:6.3f}  |"
                    f"     {zs_ps:6.3f}     |   {zs_ph:6.3f}   | {d7:+.3f} | {d11:+.3f} | {d13:+.3f}"
                )

        # Famous vs Near on DEV (pooled across D=4,5,6 using zero-shot D=3 prime axis AND RAW)
        m_fam = np.isin(meta["cls"], ["P_famous", "C_famous_near"])
        y_fam = (meta["cls"][m_fam] == "P_famous").astype(int)
        print(f"\n--- FAMOUS vs NEAR (DEV N={m_fam.sum()}, P_fam={y_fam.sum()}) via Zero-Shot D=3 axis ---")
        for l in [0, 8, 12, 14, 16, 18, 20, 24, nL - 1]:
            X3 = H[l, m3].astype(np.float64)
            R3 = X3 - Q3 @ (Q3.T @ X3)
            rel3 = float(np.linalg.norm(R3) / (np.linalg.norm(X3) + 1e-12))
            if rel3 >= 1e-4:
                U3 = R3 / np.maximum(np.linalg.norm(R3, axis=1, keepdims=True), 1e-12)
                w3 = U3[y3 == 1].mean(axis=0) - U3[y3 == 0].mean(axis=0)
                w3 /= np.linalg.norm(w3) + 1e-12
                Xf = H[l, m_fam].astype(np.float64)
                Xf_c = Xf - Xf.mean(axis=0, keepdims=True)
                Uf = Xf_c / np.maximum(np.linalg.norm(Xf_c, axis=1, keepdims=True), 1e-12)
                af = auroc_exact(y_fam, Uf @ w3)
            else:
                af = 0.5
            print(f"  L={l:2d}: Famous vs Near ZShot(D3) AUROC = {af:.3f}")


if __name__ == "__main__":
    main()
