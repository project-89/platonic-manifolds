"""Build pure-physics 2D Topological Distance + Graph-Laplacian Effective-Resistance Coherence Capital manifold.

Zero 3D conformers, zero neural networks, zero text, zero L9 leakage into anchors or standardization.
Settles 4,095 L8 anchors with knob-free Coherence Capital Riemannian L-BFGS and inductively inserts
L8 960 pairs and L9 900 pairs both statically (dK/dt = 0) and under living CLR plasticity (dK/dt != 0).
"""
from __future__ import annotations

import argparse
from hashlib import file_digest
import json
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
from rdkit import Chem
from rdkit.Chem import rdFingerprintGenerator, rdmolops
from scipy.linalg import eigh
from scipy.optimize import minimize
from scipy.special import i0e, i1e

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
DIM = 256
K_NN = 25
CLR_STEPS = 8
CLR_ETA = 0.125
LBFGS_STEPS = 40
SEED = 892301


def digest(path: Path) -> str:
    with path.open("rb") as f:
        return file_digest(f, "sha256").hexdigest()


def verify_manifest(folder: Path) -> None:
    manifest = json.loads((folder / "manifest.json").read_bytes())
    for name, expected in manifest.items():
        if digest(folder / name) != expected:
            raise ValueError(f"SHA-256 mismatch in {folder}: {name}")


def git_head_clean(repo: Path = ROOT) -> str:
    status = subprocess.check_output(
        ["git", "status", "--porcelain", "--untracked-files=no"], cwd=repo, text=True
    ).strip()
    if status:
        raise RuntimeError(f"Dirty tracked working tree:\n{status}")
    return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo, text=True).strip()


def extract_topo_features(smiles_list: list[str]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute pure 2D graph features from SMILES: AtomPair bits (2048), halogen path hist (12), topo/resist moments (10)."""
    ap_gen = rdFingerprintGenerator.GetAtomPairGenerator(fpSize=2048)
    n = len(smiles_list)
    ap_mat = np.zeros((n, 2048), dtype=np.float32)
    path_hist = np.zeros((n, 12), dtype=np.float64)
    moments = np.zeros((n, 10), dtype=np.float64)
    bins_d = np.arange(1, 14)

    for idx, smi in enumerate(smiles_list):
        m = Chem.MolFromSmiles(smi)
        if m is None:
            raise ValueError(f"RDKit failed to parse SMILES at {idx}: {smi!r}")
        ap_mat[idx] = ap_gen.GetFingerprintAsNumPy(m).astype(np.float32)

        D = rdmolops.GetDistanceMatrix(m)
        A = rdmolops.GetAdjacencyMatrix(m).astype(np.float64)
        L = np.diag(A.sum(axis=1)) - A
        Lp = np.linalg.pinv(L)
        dLp = np.diag(Lp)
        R = dLp[:, None] + dLp[None, :] - 2.0 * Lp

        z = np.array([a.GetAtomicNum() for a in m.GetAtoms()], dtype=np.int32)
        hal_mask = np.isin(z, [9, 17, 35, 53])
        if not hal_mask.any():
            raise ValueError(f"No halogen atom found at {idx}: {smi!r}")
        het_mask = (~np.isin(z, [6, 1])) & (~hal_mask)

        d_hal_all = D[hal_mask].ravel()
        h_d, _ = np.histogram(d_hal_all, bins=bins_d)
        path_hist[idx] = h_d.astype(np.float64)

        r_hal_all = R[hal_mask].ravel()
        d_hal_het = D[hal_mask][:, het_mask].ravel() if het_mask.any() else np.array([], dtype=np.float64)
        r_hal_het = R[hal_mask][:, het_mask].ravel() if het_mask.any() else np.array([], dtype=np.float64)
        triu = np.triu_indices(len(z), 1)

        moments[idx] = np.array(
            [
                float(d_hal_all.mean()),
                float(d_hal_all.std()),
                float(np.percentile(d_hal_all, 25)),
                float(np.percentile(d_hal_all, 75)),
                float(r_hal_all.mean()),
                float(r_hal_all.std()),
                float(d_hal_het.mean()) if len(d_hal_het) else 0.0,
                float(r_hal_het.mean()) if len(r_hal_het) else 0.0,
                float(D[triu].sum()) / max(len(z), 1),
                float(R[triu].sum()) / max(len(z), 1),
            ],
            dtype=np.float64,
        )

    return ap_mat, path_hist, moments


def compute_similarity_block(
    ap_q: np.ndarray,
    ph_q: np.ndarray,
    mo_q: np.ndarray,
    ap_a: np.ndarray,
    ph_a: np.ndarray,
    mo_a: np.ndarray,
    scale_ph: float,
    scale_mo: float,
) -> np.ndarray:
    """Compute exact pure-physics K_topo = 0.50*T_ap + 0.30*S_path + 0.20*S_resist between query and anchor rows."""
    # Exact Tanimoto on binary AtomPair matrix
    dot = ap_q @ ap_a.T  # float32 (Nq, Na)
    norm_q = ap_q.sum(axis=1, keepdims=True)
    norm_a = ap_a.sum(axis=1, keepdims=True).T
    denom = np.maximum(norm_q + norm_a - dot, 1e-12)
    t_ap = (dot / denom).astype(np.float64)

    # Exact squared Euclidean RBF on anchor-standardized shortest-path & resistance features
    ph_q2 = (ph_q * ph_q).sum(axis=1, keepdims=True)
    ph_a2 = (ph_a * ph_a).sum(axis=1, keepdims=True).T
    d2_ph = np.maximum(ph_q2 + ph_a2 - 2.0 * (ph_q @ ph_a.T), 0.0)
    s_ph = np.exp(-d2_ph / scale_ph)

    mo_q2 = (mo_q * mo_q).sum(axis=1, keepdims=True)
    mo_a2 = (mo_a * mo_a).sum(axis=1, keepdims=True).T
    d2_mo = np.maximum(mo_q2 + mo_a2 - 2.0 * (mo_q @ mo_a.T), 0.0)
    s_mo = np.exp(-d2_mo / scale_mo)

    return 0.50 * t_ap + 0.30 * s_ph + 0.20 * s_mo


def settle_anchors_coherence_capital(K_norm: np.ndarray, dim: int = DIM, maxiter: int = LBFGS_STEPS) -> tuple[np.ndarray, dict]:
    """Settle N anchors onto S^{dim-1} maximizing knob-free Coherence Capital C(Z) = I_phi(Z) * sqrt(PR(Z))."""
    n = K_norm.shape[0]
    # Spectral warm start from top-dim eigenvectors of symmetric normalized coupling K_norm
    evals, evecs = eigh(K_norm, subset_by_index=[max(0, n - dim), n - 1])
    Z0 = evecs[:, ::-1].copy()
    Z0 /= np.maximum(np.linalg.norm(Z0, axis=1, keepdims=True), 1e-12)

    def _capital_and_grad(z_flat: np.ndarray) -> tuple[float, np.ndarray]:
        Z = z_flat.reshape(n, dim)
        norms = np.maximum(np.linalg.norm(Z, axis=1, keepdims=True), 1e-12)
        U = Z / norms  # unit rows on S^{dim-1}
        KU = K_norm @ U
        I_phi = float(np.sum(U * KU)) / n  # in [-1, 1]
        G = U.T @ U  # (dim, dim)
        frob2 = float(np.sum(G * G))
        sqrt_pr = n / np.sqrt(max(frob2, 1e-12))
        cap = I_phi * sqrt_pr

        # Exact Euclidean gradient w.r.t. U, then chain through row normalization U = Z / ||Z||
        dI_dU = (2.0 / n) * KU
        dsqrt_pr_dU = -(2.0 * n / (max(frob2, 1e-12) ** 1.5)) * (U @ G)
        dC_dU = sqrt_pr * dI_dU + I_phi * dsqrt_pr_dU
        # Project onto tangent space of S^{dim-1} and divide by norm
        radial = np.sum(U * dC_dU, axis=1, keepdims=True)
        dC_dZ = (dC_dU - radial * U) / norms
        return -cap, (-dC_dZ).ravel()

    cap0, _ = _capital_and_grad(Z0.ravel())
    res = minimize(
        _capital_and_grad,
        Z0.ravel(),
        method="L-BFGS-B",
        jac=True,
        options={"maxiter": maxiter, "ftol": 1e-12, "gtol": 1e-8},
    )
    Z_final = res.x.reshape(n, dim)
    Z_final /= np.maximum(np.linalg.norm(Z_final, axis=1, keepdims=True), 1e-12)
    cap_final, _ = _capital_and_grad(Z_final.ravel())

    G_f = Z_final.T @ Z_final
    pr_final = float((n * n) / max(np.sum(G_f * G_f), 1e-12))
    I_final = float(np.sum(Z_final * (K_norm @ Z_final)) / n)
    info = {
        "capital_init": float(-cap0),
        "capital_final": float(-cap_final),
        "monotone_gain": bool((-cap_final) >= (-cap0) - 1e-12),
        "I_phi_final": I_final,
        "pr_final": pr_final,
        "nit": int(res.nit),
    }
    return Z_final, info


def solve_unit_sphere_quadratic(b: np.ndarray, evals: np.ndarray, evecs: np.ndarray) -> np.ndarray:
    """Solve max_{||u||=1} b^T u - (1/2) u^T C u via secular equation in anchor covariance eigenbasis."""
    # Transform b into eigenbasis of C = (Z_a^T Z_a) / N_a
    # Note: maximizing b^T u - 0.5 u^T C u -> (C + mu I) u = b => u_j = b_j / (lam_j + mu), ||u|| = 1
    b_e = evecs.T @ b
    b2 = b_e * b_e
    if float(b2.sum()) <= 1e-24:
        out = np.zeros_like(b)
        out[0] = 1.0
        return out
    lam_min = float(evals.min())
    lo = -lam_min + 1e-12
    # Bracket root of sum(b2 / (evals + mu)^2) == 1 over mu > -lam_min (allowing negative mu when lam_min > 0)
    hi = max(lo + 1.0, float(np.sqrt(b2.sum())) - lam_min + 1.0)
    while float(np.sum(b2 / ((evals + hi) ** 2))) > 1.0:
        hi = lo + 2.0 * (hi - lo)
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        val = float(np.sum(b2 / ((evals + mid) ** 2)))
        if val > 1.0:
            lo = mid
        else:
            hi = mid
    mu = 0.5 * (lo + hi)
    u_e = b_e / (evals + mu)
    u = evecs @ u_e
    nrm = float(np.linalg.norm(u))
    if not np.isfinite(nrm) or abs(nrm - 1.0) > 1e-6:
        raise ValueError(f"Secular sphere solver failed to reach unit norm: {nrm}")
    return u / nrm


def insert_queries_inductive(
    sim_qa: np.ndarray,
    Z_anchor: np.ndarray,
    k_nn: int = K_NN,
    clr_steps: int = CLR_STEPS,
    clr_eta: float = CLR_ETA,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Inductively settle queries against frozen anchor bath: both static (dK/dt=0) and living CLR (dK/dt!=0)."""
    n_q = sim_qa.shape[0]
    n_a, dim = Z_anchor.shape
    C_a = (Z_anchor.T @ Z_anchor) / float(n_a)
    evals, evecs = eigh(C_a)
    # Scale covariance spectrum so isotropic repulsion stays matched to unit neighbor pull (~0.25)
    lam_scaled = evals * (0.25 / max(float(evals.mean()), 1e-12))

    Z_fixed = np.empty((n_q, dim), dtype=np.float64)
    Z_live = np.empty((n_q, dim), dtype=np.float64)
    rel_motions = np.empty(n_q, dtype=np.float64)

    for qi in range(n_q):
        row = sim_qa[qi]
        top_idx = np.argpartition(row, -k_nn)[-k_nn:]
        w0 = np.maximum(row[top_idx].astype(np.float64), 1e-6)
        w0_norm = w0 / w0.sum()
        Z_nb = Z_anchor[top_idx]  # (k_nn, dim)

        # Static fixed-edge settlement (dK/dt = 0)
        b0 = w0_norm @ Z_nb
        u_fix = solve_unit_sphere_quadratic(b0, lam_scaled, evecs)
        Z_fixed[qi] = u_fix

        # Living CLR edge plasticity (dK/dt != 0): exact alignment-coupled Bessel update on query edges!
        # K_e <- K_e + eta * (c_e * I_1(K_e)/I_0(K_e) - 2*K_e / k_nn), preserving anchors frozen.
        w = w0.copy()
        u = u_fix.copy()
        for _ in range(clr_steps):
            cos_e = Z_nb @ u  # (k_nn,)
            r_g = i1e(w) / np.maximum(i0e(w), 1e-12)
            dw = clr_eta * (cos_e * r_g - (2.0 * w / float(k_nn)))
            w = np.clip(w + dw, 1e-6, 50.0)
            w_n = w / w.sum()
            u = solve_unit_sphere_quadratic(w_n @ Z_nb, lam_scaled, evecs)
        Z_live[qi] = u
        rel_motions[qi] = float(np.linalg.norm(w - w0) / max(float(np.linalg.norm(w0)), 1e-12))

    return Z_live, Z_fixed, float(rel_motions.mean())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("l8_panel", type=Path)
    ap.add_argument("l9_panel", type=Path)
    ap.add_argument("out_dir", type=Path)
    ap.add_argument("--allow-dirty", action="store_true")
    args = ap.parse_args()

    t0 = time.monotonic()
    commit = (
        subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
        if args.allow_dirty
        else git_head_clean(ROOT)
    )
    verify_manifest(args.l8_panel)
    verify_manifest(args.l9_panel)

    refs = json.loads((args.l8_panel / "references.json").read_bytes())
    l8_pairs = json.loads((args.l8_panel / "pairs.json").read_bytes())
    l9_pairs = json.loads((args.l9_panel / "pairs.json").read_bytes())

    # Strict disjointness check across all 5,955 scaffolds & 7,815 connectivity keys
    all_scaffolds = [r["scaffold"] for r in refs] + [p["scaffold"] for p in l8_pairs + l9_pairs]
    if len(set(all_scaffolds)) != len(all_scaffolds):
        raise ValueError("Scaffold overlap detected")
    all_keys = [r["key"] for r in refs] + [k for p in l8_pairs + l9_pairs for k in p["key"]]
    if len(set(all_keys)) != len(all_keys):
        raise ValueError("Connectivity key overlap detected")

    ref_smiles = [r["smiles"] for r in refs]
    l8_pair_smiles = [s for p in l8_pairs for s in p["smiles"]]
    l9_pair_smiles = [s for p in l9_pairs for s in p["smiles"]]

    print(f"Extracting pure 2D topological & resistance features for {len(ref_smiles)+len(l8_pair_smiles)+len(l9_pair_smiles)} molecules...", flush=True)
    ap_ref, ph_ref, mo_ref = extract_topo_features(ref_smiles)
    ap_l8p, ph_l8p, mo_l8p = extract_topo_features(l8_pair_smiles)
    ap_l9p, ph_l9p, mo_l9p = extract_topo_features(l9_pair_smiles)

    # Fit standardization STRICTLY on L8 4,095 anchors (zero L9 leakage!)
    ph_mu, ph_sd = ph_ref.mean(axis=0), np.maximum(ph_ref.std(axis=0), 1e-12)
    mo_mu, mo_sd = mo_ref.mean(axis=0), np.maximum(mo_ref.std(axis=0), 1e-12)
    ph_ref_s = (ph_ref - ph_mu) / ph_sd
    ph_l8p_s = (ph_l8p - ph_mu) / ph_sd
    ph_l9p_s = (ph_l9p - ph_mu) / ph_sd
    mo_ref_s = (mo_ref - mo_mu) / mo_sd
    mo_l8p_s = (mo_l8p - mo_mu) / mo_sd
    mo_l9p_s = (mo_l9p - mo_mu) / mo_sd

    # Median-scale RBF bandwidths strictly from anchor feature dimensions (2*d)
    scale_ph = float(2.0 * ph_ref_s.shape[1])
    scale_mo = float(2.0 * mo_ref_s.shape[1])

    print("Building L8 4,095-anchor pure-physics topological coupling matrix...", flush=True)
    S_aa = compute_similarity_block(ap_ref, ph_ref_s, mo_ref_s, ap_ref, ph_ref_s, mo_ref_s, scale_ph, scale_mo)
    np.fill_diagonal(S_aa, -np.inf)
    n_a = S_aa.shape[0]
    W_aa = np.zeros((n_a, n_a), dtype=np.float64)
    for i in range(n_a):
        top = np.argpartition(S_aa[i], -K_NN)[-K_NN:]
        W_aa[i, top] = np.maximum(S_aa[i, top], 1e-6)
    W_aa = np.maximum(W_aa, W_aa.T)
    deg = np.maximum(W_aa.sum(axis=1), 1e-12)
    inv_sqrt_d = 1.0 / np.sqrt(deg)
    K_norm = (W_aa * inv_sqrt_d[:, None]) * inv_sqrt_d[None, :]

    print(f"Settling {n_a} anchors into {DIM}D Coherence Capital manifold...", flush=True)
    Z_anchor, anchor_info = settle_anchors_coherence_capital(K_norm, dim=DIM, maxiter=LBFGS_STEPS)
    anchor_snapshot = Z_anchor.copy()
    print(f"Anchor settlement done: {anchor_info}", flush=True)

    print("Inductively settling L8 960 pairs and L9 900 pairs (static dK/dt=0 vs living CLR dK/dt!=0)...", flush=True)
    S_l8p = compute_similarity_block(ap_l8p, ph_l8p_s, mo_l8p_s, ap_ref, ph_ref_s, mo_ref_s, scale_ph, scale_mo)
    S_l9p = compute_similarity_block(ap_l9p, ph_l9p_s, mo_l9p_s, ap_ref, ph_ref_s, mo_ref_s, scale_ph, scale_mo)

    l8p_live, l8p_fixed, l8p_clr_motion = insert_queries_inductive(S_l8p, Z_anchor)
    l9p_live, l9p_fixed, l9p_clr_motion = insert_queries_inductive(S_l9p, Z_anchor)

    anchor_drift = float(np.max(np.abs(Z_anchor - anchor_snapshot)))
    if anchor_drift != 0.0:
        raise RuntimeError(f"Nonzero anchor drift detected: {anchor_drift}")

    args.out_dir.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(
        args.out_dir / "topo_manifold.npz",
        ref_live=Z_anchor.astype(np.float32),
        ref_fixed=Z_anchor.astype(np.float32),
        l8_pair_live=l8p_live.astype(np.float32),
        l8_pair_fixed=l8p_fixed.astype(np.float32),
        l9_pair_live=l9p_live.astype(np.float32),
        l9_pair_fixed=l9p_fixed.astype(np.float32),
    )
    meta = {
        "commit": commit,
        "dim": DIM,
        "k_nn": K_NN,
        "clr_steps": CLR_STEPS,
        "clr_eta": CLR_ETA,
        "anchor_info": anchor_info,
        "anchor_drift": anchor_drift,
        "l8_pair_clr_motion": l8p_clr_motion,
        "l9_pair_clr_motion": l9p_clr_motion,
        "scale_ph": scale_ph,
        "scale_mo": scale_mo,
        "l8_panel_manifest_sha256": digest(args.l8_panel / "manifest.json"),
        "l9_panel_manifest_sha256": digest(args.l9_panel / "manifest.json"),
        "elapsed_s": time.monotonic() - t0,
    }
    with (args.out_dir / "meta.json").open("x") as f:
        json.dump(meta, f, sort_keys=True, indent=1, allow_nan=False)
        f.write("\n")
    manifest = {p.name: digest(p) for p in sorted(args.out_dir.iterdir()) if p.is_file()}
    with (args.out_dir / "manifest.json").open("x") as f:
        json.dump(manifest, f, sort_keys=True, indent=1, allow_nan=False)
        f.write("\n")
    print(f"=== Pure-physics 2D topological Coherence Capital manifold built in {meta['elapsed_s']:.1f}s ===", flush=True)


if __name__ == "__main__":
    main()
