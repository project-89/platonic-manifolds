"""Exploratory verification of n_wave_held=8, shuffled vs frozen_kw_sham, and full-window RK2 refinement."""
from __future__ import annotations

import os
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

from dataclasses import replace
from concurrent.futures import ProcessPoolExecutor
import sys
import time
from pathlib import Path
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import math
from experiments.geometry_of_number.one_wave_bridge.physics import make_init_bundle, skew_eigh_batch
from experiments.geometry_of_number.one_wave_bridge.worlds import (
    make_disjoint_z30_world,
    make_disjoint_z42_world,
)
from experiments.geometry_of_number.one_wave_bridge.run import (
    STATE_KEYS,
    _eval_metrics,
    _sub_seed,
    _unique_argmax,
    _unique_argmin,
)


def _pred_agree(r1, r2, w):
    agree = 0
    for s, _d, o in w.ar_held:
        o_i = int(o)
        p1 = _unique_argmin(np.abs(r1["x"] - (math.exp(float(r1["lam"][o_i])) * float(r1["x"][int(s)]) + float(r1["b"][o_i]))))
        p2 = _unique_argmin(np.abs(r2["x"] - (math.exp(float(r2["lam"][o_i])) * float(r2["x"][int(s)]) + float(r2["b"][o_i]))))
        if p1 != -1 and p1 == p2:
            agree += 1
    for s, _d, o in w.fi_held:
        p1 = _unique_argmax(r1["Q"] @ (r1["R"][int(o)] @ r1["Q"][int(s)]))
        p2 = _unique_argmax(r2["Q"] @ (r2["R"][int(o)] @ r2["Q"][int(s)]))
        if p1 != -1 and p1 == p2:
            agree += 1
    def _x2q(r):
        ev, V = skew_eigh_batch(r["Omega"][None, :, :])
        ev, V = ev[0], V[0]
        Vh = V.conj().T
        U = ((np.exp(-1j * r["x"][:, None] * ev[None, :]) * (r["Q"] @ V.conj())) @ V.T).real
        qs = np.sum(U[np.flatnonzero(w.wave_train_mask)], axis=0)
        nrm = float(np.linalg.norm(qs))
        if nrm <= 1e-12:
            return [-1] * len(w.wave_held_sites)
        qb = qs / nrm
        psi = ((np.exp(1j * r["x"][:, None] * ev[None, :]) * (Vh @ qb)[None, :]) @ V.T).real
        return [_unique_argmax(r["Q"] @ psi[int(idx)]) for idx in w.wave_held_sites]
    for p1, p2 in zip(_x2q(r1), _x2q(r2)):
        if p1 != -1 and p1 == p2:
            agree += 1
    return agree / max(1, len(w.ar_held) + len(w.fi_held) + len(w.wave_held_sites))
from experiments.geometry_of_number.one_wave_bridge_pilot.diag_rx17_cures import run_cured_wave_system
from experiments.geometry_of_number.one_wave_bridge_pilot.diag_rx17_adiabatic_rg import AdiabaticRGParams


def _make_held8_mask(W: int, seed: int):
    rng = np.random.default_rng(seed ^ 0x88888888)
    held = np.sort(rng.choice(W, size=8, replace=False)).astype(np.int64)
    mask = np.ones(W, dtype=bool)
    mask[held] = False
    return mask, held


def _worker(args):
    kind, seed = args
    p = AdiabaticRGParams()
    if kind == "refine_z42":
        w = make_disjoint_z42_world(seed, 0.25, 0.25)
        m8, h8 = _make_held8_mask(w.W, seed)
        w = replace(w, wave_train_mask=m8, wave_held_sites=h8)
        rng_init = np.random.default_rng(_sub_seed(seed, "ref_z42_h8", "init"))
        ib = make_init_bundle(rng_init, 2, w.W, w.D_compact, w.M_ar, w.M_fi, len(w.ar_edges), len(w.fi_edges), p)
        dt0 = p.dt_for(w.W)
        # Coarse full run
        rc = run_cured_wave_system(
            w.W, w.D_compact, w.M_ar, w.M_fi, w.ar_edges, w.fi_edges, p,
            mode="one_wave_reaw", init_bundle=ib, dt_override=dt0,
            n_steps=p.steps_for(w.W), record_audit=True, wave_site_mask=w.wave_train_mask,
        )
        # Fine full run (dt/2) on winning replicate from t=0 to T_end!
        # Find best idx
        b_idx = 0
        bb = {k: ib[k][b_idx : b_idx + 1].copy() for k in STATE_KEYS}
        rc1 = run_cured_wave_system(
            w.W, w.D_compact, w.M_ar, w.M_fi, w.ar_edges, w.fi_edges, p,
            mode="one_wave_reaw", init_bundle=bb, dt_override=dt0,
            n_steps=p.steps_for(w.W), record_audit=True, wave_site_mask=w.wave_train_mask,
        )
        rf1 = run_cured_wave_system(
            w.W, w.D_compact, w.M_ar, w.M_fi, w.ar_edges, w.fi_edges, p,
            mode="one_wave_reaw", init_bundle=bb, dt_override=0.5 * dt0,
            n_steps=2 * p.steps_for(w.W), record_audit=True, wave_site_mask=w.wave_train_mask,
        )
        agree = _pred_agree(rc1, rf1, w)
        return ("refine_z42", seed, rc1["audit"], rf1["audit"], agree, float(rc1["mean_c_wave"]), float(rf1["mean_c_wave"]))

    if kind == "z30":
        w = make_disjoint_z30_world(seed, 0.25, 0.25)
    else:
        w = make_disjoint_z42_world(seed, 0.25, 0.25)
    m8, h8 = _make_held8_mask(w.W, seed)
    w = replace(w, wave_train_mask=m8, wave_held_sites=h8)
    rng_init = np.random.default_rng(_sub_seed(seed, f"h8_{kind}", "init"))
    ib = make_init_bundle(rng_init, p.R_batch, w.W, w.D_compact, w.M_ar, w.M_fi, len(w.ar_edges), len(w.fi_edges), p)
    shuf_seed = _sub_seed(seed, f"h8_{kind}", "shuf")
    out = {}
    for mode, key in (("decoupled_reaw", "dec"), ("one_wave_reaw", "ow"), ("shuffled_reaw", "sh"), ("frozen_kw_sham", "fr")):
        res = run_cured_wave_system(
            w.W, w.D_compact, w.M_ar, w.M_fi, w.ar_edges, w.fi_edges, p,
            mode=mode, seed=shuf_seed, init_bundle=ib, wave_site_mask=w.wave_train_mask,
        )
        out[key] = _eval_metrics(
            w.W, w.M_ar, w.perm, w.lam_targets, w.ar_held, w.fi_held,
            w.ar_is_lie, w.fi_is_lie, res, has_wave=True,
            wave_train_mask=w.wave_train_mask, wave_held_sites=w.wave_held_sites,
        )
    return (kind, seed, out)


if __name__ == "__main__":
    t0 = time.time()
    tasks = (
        [("refine_z42", s) for s in (991501, 991502, 991503)]
        + [("z30", s) for s in range(991301, 991305)]
        + [("z42", s) for s in range(991401, 991405)]
    )
    with ProcessPoolExecutor(max_workers=8) as ex:
        rows = list(ex.map(_worker, tasks))
    print(f"Done in {time.time() - t0:.1f}s")
    print("\n=== FULL-HORIZON Z_42 RK2 REFINEMENT (dt=0.005 vs 0.0025, fresh seeds) ===")
    for r in rows:
        if r[0] == "refine_z42":
            _, s, auc, auf, agree, cwc, cwf = r
            print(f"  s={s}: bal_c={auc['balance_err']:.2e} min_dF_c={auc['min_dF_post']:+.2e} | bal_f={auf['balance_err']:.2e} | pred_agree={agree:.4f} | c_w={cwc:.3f}/{cwf:.3f}")
    for kind in ("z30", "z42"):
        sub = [r for r in rows if r[0] == kind]
        print(f"\n=== {kind.upper()} n_wave_held=8 (4 fresh seeds) ===")
        for _, s, o in sub:
            a, d, sh, fr = o["ow"], o["dec"], o["sh"], o["fr"]
            print(
                f"  s={s} | c_w={a['c_wave']:.3f} K_w={a['K_wave']:.2f}(sh={sh['K_wave']:.3f}) "
                f"x2q={a['x2q_held']:.3f} q2x={a['q2x_held']:.3f} | "
                f"lam: ow={a['lam_err']:.4f} dec={d['lam_err']:.4f} sh={sh['lam_err']:.4f} fr={fr['lam_err']:.4f}"
            )
        print(
            "  MEANS:",
            "c_w=", round(float(np.mean([o["ow"]["c_wave"] for _, _, o in sub])), 3),
            "x2q=", round(float(np.mean([o["ow"]["x2q_held"] for _, _, o in sub])), 3),
            "q2x=", round(float(np.mean([o["ow"]["q2x_held"] for _, _, o in sub])), 3),
            "lam_ow=", round(float(np.mean([o["ow"]["lam_err"] for _, _, o in sub])), 4),
            "lam_dec=", round(float(np.mean([o["dec"]["lam_err"] for _, _, o in sub])), 4),
            "lam_sh=", round(float(np.mean([o["sh"]["lam_err"] for _, _, o in sub])), 4),
            "lam_fr=", round(float(np.mean([o["fr"]["lam_err"] for _, _, o in sub])), 4),
        )
