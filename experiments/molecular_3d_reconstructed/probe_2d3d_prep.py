"""Prepare pure-physics 2D + 3D inputs for the multi-frontier diagnostic screen (M3D-27 pre-design).

Strictly exploratory & zero-leakage:
  1. Splits `results/molecular_2d_cross_generalization/fresh_pairs.json` (900 halogen-benzene pairs)
     into strictly scaffold-disjoint calibration (300 pairs = 100/group) and test (180 pairs = 60/group,
     120 molecules each of ortho, meta, para) sets, computes pure-physics `K_topo_ring_spectral`
     (zero NNs, zero words), and fits paired-difference 2D unit-circle directions `u_2d_live` & `u_2d_swap`.
  2. Exports sealed Cremer-Pople ring puckering amplitudes `Q` from M3D-26 `cohort_bundle.npz`
     for qualitative 3-tier graded 3D diagnostic checks.
"""
from __future__ import annotations

from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.molecular_2d_broader_scaffolds.prepare import extract_ring_spectral_features
from experiments.molecular_2d_compositional_atlas.prepare import (
    canonicalize_smiles_list,
    _rbf_sim,
)

SITES = np.array([[0, 1], [0, 2], [1, 2]], dtype=np.int32)
GROUP_TO_IDX = {"2-3": 0, "2-4": 1, "3-4": 2}
Y3_UNIT = np.array(
    [[np.cos(a), np.sin(a)] for a in (0.0, 2.0 * np.pi / 3.0, 4.0 * np.pi / 3.0)],
    dtype=np.float64,
)  # 0=ortho, 1=meta, 2=para


def _tanimoto_sqrt_counts(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    As = np.sqrt(np.maximum(A.astype(np.float64), 0.0))
    Bs = np.sqrt(np.maximum(B.astype(np.float64), 0.0))
    dot = As @ Bs.T
    na = np.sum(As ** 2, axis=1, keepdims=True)
    nb = np.sum(Bs ** 2, axis=1, keepdims=True).T
    return dot / np.maximum(na + nb - dot, 1e-12)


def build_k_topo_ring_spectral(cal_smis: list[str], tst_smis: list[str]) -> tuple[np.ndarray, np.ndarray]:
    all_c = canonicalize_smiles_list(cal_smis)
    all_t = canonicalize_smiles_list(tst_smis)
    ap_c, tt_c, gl_c, rs_c = extract_ring_spectral_features(all_c)
    ap_t, tt_t, gl_t, rs_t = extract_ring_spectral_features(all_t)

    k_ap_cc = _tanimoto_sqrt_counts(ap_c, ap_c)
    k_ap_tc = _tanimoto_sqrt_counts(ap_t, ap_c)
    k_tt_cc = _tanimoto_sqrt_counts(tt_c, tt_c)
    k_tt_tc = _tanimoto_sqrt_counts(tt_t, tt_c)

    # Standardize global & ring-spectral strictly on calibration stats
    def _std_rbf(Xc: np.ndarray, Xt: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        mu = Xc.mean(axis=0, keepdims=True)
        sd = np.maximum(Xc.std(axis=0, keepdims=True), 1e-8)
        Zc = (Xc - mu) / sd
        Zt = (Xt - mu) / sd
        d2 = np.maximum(np.sum(Zc ** 2, 1, keepdims=True) + np.sum(Zc ** 2, 1, keepdims=True).T - 2 * Zc @ Zc.T, 0.0)
        sc = max(float(np.sqrt(np.median(d2[d2 > 0]))), 1.0)
        return _rbf_sim(Zc, Zc, sc), _rbf_sim(Zt, Zc, sc)

    k_gl_cc, k_gl_tc = _std_rbf(gl_c, gl_t)
    k_rs_cc, k_rs_tc = _std_rbf(rs_c, rs_t)

    K_cc = 0.25 * (k_ap_cc + k_tt_cc + k_gl_cc + k_rs_cc)
    K_tc = 0.25 * (k_ap_tc + k_tt_tc + k_gl_tc + k_rs_tc)
    return 0.5 * (K_cc + K_cc.T), K_tc


def main() -> None:
    out_dir = ROOT / "results/molecular_3d_reconstructed/frontiers_probe"
    out_dir.mkdir(parents=True, exist_ok=True)

    pairs = json.loads((ROOT / "results/molecular_2d_cross_generalization/fresh_pairs.json").read_text())
    # Group by contrast ("2-3", "2-4", "3-4") and split strictly by disjoint scaffold
    by_g: dict[int, list[dict]] = {0: [], 1: [], 2: []}
    for p in pairs:
        by_g[GROUP_TO_IDX[p["group"]]].append(p)

    cal_pairs: list[dict] = []
    tst_pairs: list[dict] = []
    used_scaffolds: set[str] = set()
    for gi in (0, 1, 2):
        got_cal = []
        got_tst = []
        for p in by_g[gi]:
            sc = p["scaffold"]
            if sc in used_scaffolds:
                continue
            if len(got_cal) < 100:
                got_cal.append(p)
                used_scaffolds.add(sc)
            elif len(got_tst) < 60:
                got_tst.append(p)
                used_scaffolds.add(sc)
            if len(got_cal) == 100 and len(got_tst) == 60:
                break
        assert len(got_cal) == 100 and len(got_tst) == 60
        cal_pairs.extend(got_cal)
        tst_pairs.extend(got_tst)

    cal_scaf = {p["scaffold"] for p in cal_pairs}
    tst_scaf = {p["scaffold"] for p in tst_pairs}
    assert not (cal_scaf & tst_scaf), "Scaffold overlap!"

    cal_smis = [s for p in cal_pairs for s in p["smiles"]]
    tst_smis = [s for p in tst_pairs for s in p["smiles"]]
    cal_g = np.array([GROUP_TO_IDX[p["group"]] for p in cal_pairs], dtype=np.int32)
    tst_g = np.array([GROUP_TO_IDX[p["group"]] for p in tst_pairs], dtype=np.int32)

    print(f"[prep] Computing pure-physics K_topo_ring_spectral on {len(cal_pairs)} cal + {len(tst_pairs)} test pairs...", flush=True)
    K_cc, K_tc = build_k_topo_ring_spectral(cal_smis, tst_smis)

    # Spectral coordinates (top 128D) strictly from calibration kernel
    evals, evecs = np.linalg.eigh(K_cc)
    idx = np.argsort(evals)[::-1][:128]
    ev_pos = np.maximum(evals[idx], 1e-8)
    Z_cal = evecs[:, idx] * np.sqrt(ev_pos)[None, :]
    Z_tst = (K_tc @ evecs[:, idx]) / np.sqrt(ev_pos)[None, :]
    mu_cal = Z_cal.mean(axis=0, keepdims=True)

    # Pair-difference ridge into canonical Y3_UNIT (0=ortho, 1=meta, 2=para)
    def fit_u(site_perm: np.ndarray | None = None, lam: float = 0.05) -> np.ndarray:
        xp = Z_cal.reshape(len(cal_g), 2, -1)
        dx = xp[:, 0] - xp[:, 1]
        a_i = SITES[cal_g, 0]
        b_i = SITES[cal_g, 1]
        if site_perm is not None:
            a_i = site_perm[a_i]
            b_i = site_perm[b_i]
        dy = Y3_UNIT[a_i] - Y3_UNIT[b_i]
        cov = (dx.T @ dx) / float(len(dx)) + lam * np.eye(dx.shape[1])
        rhs = (dx.T @ dy) / float(len(dx))
        M = np.linalg.solve(cov, rhs)
        raw = (Z_tst - mu_cal) @ M
        nrm = np.maximum(np.linalg.norm(raw, axis=1, keepdims=True), 1e-12)
        return (raw / nrm).astype(np.float32)

    u_live = fit_u(None)
    # Contrast-conditioned swap (matching M2D-L19A)
    u_swap = np.empty_like(u_live)
    u_swap_p = u_swap.reshape(len(tst_g), 2, 2)
    for gi, (sa, sb) in enumerate(SITES):
        sp = np.array([0, 1, 2], dtype=np.int32)
        sp[sa], sp[sb] = sb, sa
        u_sp = fit_u(sp).reshape(len(tst_g), 2, 2)
        u_swap_p[tst_g == gi] = u_sp[tst_g == gi]

    # Quick offline 2D separability sanity check (on canonical triangle)
    tst_sites = np.empty(2 * len(tst_g), dtype=np.int32)
    tst_sites[0::2] = SITES[tst_g, 0]
    tst_sites[1::2] = SITES[tst_g, 1]
    dots = u_live @ Y3_UNIT.T
    pred_site = np.argmax(dots, axis=1)
    exact3_offline = float(np.mean(pred_site == tst_sites))
    # Paired contrast accuracy
    p_acc = []
    for i, gi in enumerate(tst_g):
        sa, sb = SITES[gi]
        d = Y3_UNIT[sa] - Y3_UNIT[sb]
        p_acc.append(float((u_live[2 * i] @ d) > (u_live[2 * i + 1] @ d)))
    print(f"[prep] Offline 2D K_topo_ring_spectral test separability: exact3={exact3_offline*100:.2f}%, pair_acc={np.mean(p_acc)*100:.2f}%", flush=True)

    # Also grab M3D-26 B_test puckering Q values for optional Frontier 3 real-molecule check
    cb3 = np.load(ROOT / "results/molecular_3d_reconstructed/tare3d01/cohort_bundle.npz")
    q_b = cb3["B_test__cremer_pople_Q"].astype(np.float32)
    cell_b = cb3["B_test__cell_id"].astype(np.int32)

    out_path = out_dir / "probe_inputs.npz"
    np.savez_compressed(
        out_path,
        u_2d_live=u_live,
        u_2d_swap=u_swap,
        tst_g=tst_g,
        tst_sites=tst_sites,
        b_test_Q=q_b,
        b_test_cell_idx=cell_b,
    )
    h = sha256(out_path.read_bytes()).hexdigest()
    print(f"[DONE] Wrote {out_path} ({out_path.stat().st_size} bytes, sha256={h[:16]}...)", flush=True)


if __name__ == "__main__":
    main()
