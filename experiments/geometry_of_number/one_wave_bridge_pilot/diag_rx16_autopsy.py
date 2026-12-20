"""Exploratory post-hoc autopsy of R-X16 Gate 1 Z_42 stiffness & fresh-seed Z_42 partial-locking dynamics.

Strictly exploratory (lives in one_wave_bridge_pilot/; leaves R-X16 locked files untouched).
"""
from __future__ import annotations

import os
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

from concurrent.futures import ProcessPoolExecutor
import math
import sys
from pathlib import Path
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from experiments.geometry_of_number.one_wave_bridge.physics import (
    OneWaveBridgeParams,
    make_init_bundle,
    run_one_wave_system,
    skew_eigh_batch,
)
from experiments.geometry_of_number.one_wave_bridge.worlds import make_disjoint_z42_world
from experiments.geometry_of_number.one_wave_bridge.run import _sub_seed, _eval_metrics


def _eval_world(res, w):
    return _eval_metrics(
        w.W, w.M_ar, w.perm, w.lam_targets, w.ar_held, w.fi_held,
        w.ar_is_lie, w.fi_is_lie, res, has_wave=True,
        wave_train_mask=w.wave_train_mask, wave_held_sites=w.wave_held_sites,
    )


def _autopsy_g1_seed(args):
    seed, dt_ov = args
    params = OneWaveBridgeParams()
    w = make_disjoint_z42_world(seed, 0.25, 0.25)
    rng_init = np.random.default_rng(_sub_seed(seed, "g1_z42", "init"))
    ib = make_init_bundle(
        rng_init, params.R_batch, w.W, w.D_compact, w.M_ar, w.M_fi,
        len(w.ar_edges), len(w.fi_edges), params,
    )
    res = run_one_wave_system(
        w.W, w.D_compact, w.M_ar, w.M_fi, w.ar_edges, w.fi_edges,
        params, mode="one_wave_reaw", init_bundle=ib,
        dt_override=dt_ov, n_steps=int(round(params.T_end / dt_ov)),
        record_audit=True, wave_site_mask=w.wave_train_mask,
    )
    au = res["audit"]
    ev, _ = skew_eigh_batch(res["Omega"][None, :, :])
    pos_ev = np.sort(ev[0][ev[0] > 1e-6])
    # Per-replicate max |lam| and final F
    lam_max_per_rep = [round(float(np.max(np.abs(res["lam_all"][b]))), 4) for b in range(params.R_batch)]
    m = _eval_world(res, w)
    return {
        "seed": seed, "dt": dt_ov,
        "bal": au["balance_err"], "min_dF": au["min_dF_post"],
        "max_abs_lam": au["max_abs_lam"], "lam_reps": lam_max_per_rep,
        "c_wave": res["mean_c_wave"], "K_wave": res["mean_K_wave"],
        "arch": m["arch_held"], "fin": m["fin_held"], "ord": m["ord"],
        "lam_err": m["lam_err"], "x2q_h": m["x2q_held"], "q2x_h": m["q2x_held"],
        "best": res["best_idx"], "F_fin": au["F_final"],
        "om_deg": [round(float(v * 180.0 / math.pi), 1) for v in pos_ev],
    }


def _find_ringing_sector(seed: int = 900005):
    """Run s=900005 at dt=0.005 up to t=62, then step through [62, 85] recording exact per-sector oscillations."""
    params = OneWaveBridgeParams()
    w = make_disjoint_z42_world(seed, 0.25, 0.25)
    rng_init = np.random.default_rng(_sub_seed(seed, "g1_z42", "init"))
    ib = make_init_bundle(
        rng_init, params.R_batch, w.W, w.D_compact, w.M_ar, w.M_fi,
        len(w.ar_edges), len(w.fi_edges), params,
    )
    dt = params.dt_for(w.W)
    n_to_auto = int(round(params.t_auto() / dt))
    # First get state at t=62 for all 6 reps
    res62 = run_one_wave_system(
        w.W, w.D_compact, w.M_ar, w.M_fi, w.ar_edges, w.fi_edges,
        params, mode="one_wave_reaw", init_bundle=ib,
        start_time=0.0, n_steps=n_to_auto, dt_override=dt,
        wave_site_mask=w.wave_train_mask,
    )
    # Check each replicate individually over [62, 85] to isolate which replicate rings!
    rep_stats = []
    for b in range(params.R_batch):
        b1 = {k: res62[f"{k}_all"][b : b + 1].copy() for k in ("x", "y", "lam", "bt", "Q", "R", "Omega", "K_ar", "K_fi", "K_wave")}
        r_b = run_one_wave_system(
            w.W, w.D_compact, w.M_ar, w.M_fi, w.ar_edges, w.fi_edges,
            params, mode="one_wave_reaw", init_bundle=b1,
            start_time=params.t_auto(), n_steps=int(round((params.T_end - params.t_auto()) / dt)),
            dt_override=dt, record_audit=True, wave_site_mask=w.wave_train_mask,
        )
        au = r_b["audit"]
        rep_stats.append((b, au["balance_err"], au["min_dF_post"], float(np.max(np.abs(r_b["lam"]))), r_b["mean_c_wave"], r_b["mean_K_wave"]))
    # Find worst ringing replicate and inspect its 1-step changes around the worst dF drop
    worst_b = max(rep_stats, key=lambda t: t[1])[0]
    b1 = {k: res62[f"{k}_all"][worst_b : worst_b + 1].copy() for k in ("x", "y", "lam", "bt", "Q", "R", "Omega", "K_ar", "K_fi", "K_wave")}
    # Sample every 100 steps (dt=0.5) to find where min_dF occurs
    cur = b1
    t_cur = params.t_auto()
    worst_window = None
    worst_dF = 1e9
    for chunk in range(46):  # 46 * 0.5 = 23.0
        r_c = run_one_wave_system(
            w.W, w.D_compact, w.M_ar, w.M_fi, w.ar_edges, w.fi_edges,
            params, mode="one_wave_reaw", init_bundle=cur,
            start_time=t_cur, n_steps=100, dt_override=dt,
            record_audit=True, wave_site_mask=w.wave_train_mask,
        )
        if r_c["audit"]["min_dF_post"] < worst_dF:
            worst_dF = r_c["audit"]["min_dF_post"]
            worst_window = (t_cur, {k: v.copy() for k, v in cur.items()})
        cur = {k: r_c[f"{k}_all"].copy() for k in ("x", "y", "lam", "bt", "Q", "R", "Omega", "K_ar", "K_fi", "K_wave")}
        t_cur += 0.5

    # Now take 2 consecutive single steps at worst_window and compute cosine between step1 and step2 per sector!
    t0, st0 = worst_window
    r1 = run_one_wave_system(
        w.W, w.D_compact, w.M_ar, w.M_fi, w.ar_edges, w.fi_edges,
        params, mode="one_wave_reaw", init_bundle=st0,
        start_time=t0, n_steps=1, dt_override=dt, wave_site_mask=w.wave_train_mask,
    )
    st1 = {k: r1[f"{k}_all"].copy() for k in st0}
    r2 = run_one_wave_system(
        w.W, w.D_compact, w.M_ar, w.M_fi, w.ar_edges, w.fi_edges,
        params, mode="one_wave_reaw", init_bundle=st1,
        start_time=t0 + dt, n_steps=1, dt_override=dt, wave_site_mask=w.wave_train_mask,
    )
    st2 = {k: r2[f"{k}_all"].copy() for k in st0}
    sector_diag = {}
    for k in ("x", "y", "lam", "bt", "Q", "R", "Omega", "K_ar", "K_fi", "K_wave"):
        d1 = (st1[k] - st0[k]).ravel()
        d2 = (st2[k] - st1[k]).ravel()
        n1, n2 = float(np.linalg.norm(d1)), float(np.linalg.norm(d2))
        cos12 = float(np.dot(d1, d2) / max(n1 * n2, 1e-30))
        sector_diag[k] = (round(n1, 6), round(n2, 6), round(cos12, 4))
    return {
        "seed": seed, "worst_b": worst_b, "rep_stats": rep_stats,
        "worst_t": t0, "worst_dF": worst_dF, "sector_diag": sector_diag,
        "lam_at_t0": [round(float(v), 4) for v in st0["lam"][0]],
    }


def _trace_fresh_z42(seed: int):
    """Trace a fresh exploratory Z_42 world (seed 991001..) across key time checkpoints."""
    params = OneWaveBridgeParams()
    w = make_disjoint_z42_world(seed, 0.15, 0.15)
    rng_init = np.random.default_rng(_sub_seed(seed, "expl_z42", "init"))
    ib = make_init_bundle(
        rng_init, params.R_batch, w.W, w.D_compact, w.M_ar, w.M_fi,
        len(w.ar_edges), len(w.fi_edges), params,
    )
    dt = params.dt_for(w.W)
    checkpoints = [48.0, 56.0, 59.0, 62.0, 70.0, 85.0]
    cur = ib
    t_prev = 0.0
    trace = []
    for t_next in checkpoints:
        n_st = int(round((t_next - t_prev) / dt))
        res = run_one_wave_system(
            w.W, w.D_compact, w.M_ar, w.M_fi, w.ar_edges, w.fi_edges,
            params, mode="one_wave_reaw", init_bundle=cur,
            start_time=t_prev, n_steps=n_st, dt_override=dt,
            wave_site_mask=w.wave_train_mask,
        )
        m = _eval_world(res, w)
        ev, _ = skew_eigh_batch(res["Omega"][None, :, :])
        pos_ev = np.sort(ev[0][ev[0] > 1e-6])
        # Also report c_wave across ALL 6 replicates at this checkpoint!
        cur = {k: res[f"{k}_all"].copy() for k in ("x", "y", "lam", "bt", "Q", "R", "Omega", "K_ar", "K_fi", "K_wave")}
        trace.append({
            "t": t_next, "c_w": round(res["mean_c_wave"], 3), "K_w": round(res["mean_K_wave"], 2),
            "arch": round(m["arch_held"], 3), "fin": round(m["fin_held"], 3), "ord": round(m["ord"], 3),
            "lam_err": round(m["lam_err"], 4), "x2q_h": round(m["x2q_held"], 2), "q2x_h": round(m["q2x_held"], 2),
            "om_deg": [round(float(v * 180.0 / math.pi), 1) for v in pos_ev],
            "best": int(res["best_idx"]),
        })
        t_prev = t_next
    return {"seed": seed, "trace": trace}


if __name__ == "__main__":
    print("=== 1. GATE 1 Z_42 dt=0.005 vs dt=0.0025 AUTOPSY ===")
    g1_tasks = [(s, dt) for s in (900004, 900005, 900006) for dt in (0.005, 0.0025)]
    with ProcessPoolExecutor(max_workers=6) as ex:
        f_g1 = [ex.submit(_autopsy_g1_seed, t) for t in g1_tasks]
        f_ring5 = ex.submit(_find_ringing_sector, 900005)
        f_ring6 = ex.submit(_find_ringing_sector, 900006)
        f_tr = [ex.submit(_trace_fresh_z42, s) for s in (991001, 991002, 991003, 991004)]

        for f in f_g1:
            r = f.result()
            print(
                f"s={r['seed']} dt={r['dt']:.4f} | bal={r['bal']:.3e} min_dF={r['min_dF']:.3e} "
                f"max|l|={r['max_abs_lam']:.3f} | c_w={r['c_wave']:.3f} K_w={r['K_wave']:.2f} "
                f"arch={r['arch']:.3f} fin={r['fin']:.3f} lam_err={r['lam_err']:.4f} "
                f"x2q={r['x2q_h']:.2f} q2x={r['q2x_h']:.2f} om_deg={r['om_deg']}"
            )

        print("\n=== 2. EXACT RINGING-SECTOR DETECTION ON s=900005 & s=900006 ===")
        for fr in (f_ring5, f_ring6):
            rg = fr.result()
            print(f"\nSeed {rg['seed']} | worst_rep={rg['worst_b']} | worst_t={rg['worst_t']} | worst_dF={rg['worst_dF']:.4e}")
            print("  Per-rep (b, bal, min_dF, max|lam|, c_w, K_w):")
            for row in rg["rep_stats"]:
                print(f"    rep {row[0]}: bal={row[1]:.3e} min_dF={row[2]:.3e} max|lam|={row[3]:.4f} c_w={row[4]:.3f} K_w={row[5]:.2f}")
            print(f"  lam at worst_t: {rg['lam_at_t0']}")
            print("  Sector (||step1||, ||step2||, cos(step1, step2)) [cos ~ -1.0 = period-2 RK2 ringing!]:")
            for k, v in rg["sector_diag"].items():
                print(f"    {k:7s}: norm1={v[0]:.6f} norm2={v[1]:.6f} cos12={v[2]:+.4f}")

        print("\n=== 3. FRESH EXPLORATORY Z_42 TIME TRACES (991001..991004) ===")
        for f in f_tr:
            tr = f.result()
            print(f"\nFresh Z_42 seed={tr['seed']}:")
            for row in tr["trace"]:
                print(
                    f"  t={row['t']:4.1f} (rep {row['best']}) | arch={row['arch']:.3f} fin={row['fin']:.3f} "
                    f"ord={row['ord']:.3f} lam_err={row['lam_err']:.4f} | c_w={row['c_w']:.3f} K_w={row['K_w']:.2f} "
                    f"x2q={row['x2q_h']:.2f} q2x={row['q2x_h']:.2f} | om_deg={row['om_deg']}"
                )
