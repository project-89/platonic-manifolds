"""Fast 90-second check on fresh R-J1 DEV seeds (1190001..1190010):
1. Compare G2 (Z_30 35%) zero-clamp decoupled vs one_wave (with exact val_w = K*c - Phi_r(K)) across ALL 10 DEV seeds.
2. Check why decoupled at 15% lies folded on 2 of 4 DEV seeds (test T_k_ar_start=26 vs 22 and R_batch=8 vs 12,
   ALL strictly zero-clamp!).
"""
from __future__ import annotations

import os
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys
import time
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from experiments.geometry_of_number.blind_wave_demix.physics import (
    ZeroClampBridgeParams,
    make_init_bundle,
    run_zero_clamp_bridge,
)
from experiments.geometry_of_number.blind_wave_demix.run import _eval_bridge_metrics, _sub_seed
from experiments.geometry_of_number.blind_wave_demix.worlds import DEV_SEEDS, make_disjoint_z30_world


def _w(seed: int):
    p = ZeroClampBridgeParams()
    # Gate 2: Z_30 35%
    w35 = make_disjoint_z30_world(seed, 0.35, 0.25)
    ib35 = make_init_bundle(np.random.default_rng(_sub_seed(seed, "g2", "init")), p.R_batch, w35.W, w35.D_compact, w35.M_ar, w35.M_fi, len(w35.ar_edges), len(w35.fi_edges), p)
    rd35 = run_zero_clamp_bridge(w35.W, w35.D_compact, w35.M_ar, w35.M_fi, w35.ar_edges, w35.fi_edges, p, mode="decoupled", init_bundle=ib35, wave_site_mask=w35.wave_train_mask)
    rw35 = run_zero_clamp_bridge(w35.W, w35.D_compact, w35.M_ar, w35.M_fi, w35.ar_edges, w35.fi_edges, p, mode="one_wave", init_bundle=ib35, wave_site_mask=w35.wave_train_mask)
    md35 = _eval_bridge_metrics(w35.W, w35.M_ar, w35.perm, w35.lam_targets, w35.ar_held, w35.fi_held, w35.ar_is_lie, w35.fi_is_lie, rd35, w35.wave_train_mask, w35.wave_held_sites)
    mw35 = _eval_bridge_metrics(w35.W, w35.M_ar, w35.perm, w35.lam_targets, w35.ar_held, w35.fi_held, w35.ar_is_lie, w35.fi_is_lie, rw35, w35.wave_train_mask, w35.wave_held_sites)

    # Gate 3/4 baseline: Z_30 15% with T_k_ar_start=26 (R=8) vs T_k_ar_start=24 (R=12) vs T_k_ar_start=26 (R=16)
    w15 = make_disjoint_z30_world(seed, 0.15, 0.15)
    p16 = ZeroClampBridgeParams(R_batch=16)
    ib16 = make_init_bundle(np.random.default_rng(_sub_seed(seed, "g3", "init")), p16.R_batch, w15.W, w15.D_compact, w15.M_ar, w15.M_fi, len(w15.ar_edges), len(w15.fi_edges), p16)
    ib8 = {k: v[:8].copy() for k, v in ib16.items()}
    rd15_8 = run_zero_clamp_bridge(w15.W, w15.D_compact, w15.M_ar, w15.M_fi, w15.ar_edges, w15.fi_edges, p, mode="decoupled", init_bundle=ib8)
    rd15_16 = run_zero_clamp_bridge(w15.W, w15.D_compact, w15.M_ar, w15.M_fi, w15.ar_edges, w15.fi_edges, p16, mode="decoupled", init_bundle=ib16)
    m15_8 = _eval_bridge_metrics(w15.W, w15.M_ar, w15.perm, w15.lam_targets, w15.ar_held, w15.fi_held, w15.ar_is_lie, w15.fi_is_lie, rd15_8, w15.wave_train_mask, w15.wave_held_sites)
    m15_16 = _eval_bridge_metrics(w15.W, w15.M_ar, w15.perm, w15.lam_targets, w15.ar_held, w15.fi_held, w15.ar_is_lie, w15.fi_is_lie, rd15_16, w15.wave_train_mask, w15.wave_held_sites)
    return {"seed": seed, "d35": md35, "w35": mw35, "d15_8": m15_8, "d15_16": m15_16}


def main():
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=8) as ex:
        rows = list(ex.map(_w, list(DEV_SEEDS)))
    print("=== FRESH DEV-10 (1190001..1190010) GATE 2 Z_30 35% (ZERO-CLAMP) ===")
    lam_w = ae_w = 0
    for r in rows:
        d, w = r["d35"], r["w35"]
        lw = w["lam_err"] < d["lam_err"]
        aw = w["med_ae"] < d["med_ae"]
        lam_w += int(lw)
        ae_w += int(aw)
        print(f"  {r['seed']} | dec: arch={d['arch_held']:.2f} fin={d['fin_held']:.2f} lam={d['lam_err']:.4f} mae={d['med_ae']:.4f} | wav: arch={w['arch_held']:.2f} fin={w['fin_held']:.2f} lam={w['lam_err']:.4f} mae={w['med_ae']:.4f} cw={w['c_wave']:.3f} ht={w['held_trans']:.2f} | lw={int(lw)} aw={int(aw)}")
    print(f"  SUMMARY G2 (n=10): dec(arch={np.mean([r['d35']['arch_held'] for r in rows]):.3f}, lam_med={np.median([r['d35']['lam_err'] for r in rows]):.4f}, ae_med={np.median([r['d35']['med_ae'] for r in rows]):.4f})")
    print(f"                     wav(arch={np.mean([r['w35']['arch_held'] for r in rows]):.3f}, lam_med={np.median([r['w35']['lam_err'] for r in rows]):.4f}, ae_med={np.median([r['w35']['med_ae'] for r in rows]):.4f}, cw={np.mean([r['w35']['c_wave'] for r in rows]):.3f}, ht={np.mean([r['w35']['held_trans'] for r in rows]):.3f})")
    print(f"                     wins: lam_err={lam_w}/10 | med_ae={ae_w}/10")

    print("\n=== FRESH DEV-10 BASELINE Z_30 15% (R=8 vs R=16) ===")
    for tag in ("d15_8", "d15_16"):
        maes = [r[tag]["med_ae"] for r in rows]
        archs = [r[tag]["arch_held"] for r in rows]
        print(f"  {tag:6s}: straight(med_ae<0.1)={sum(m < 0.1 for m in maes)}/10 | mean_arch={np.mean(archs):.3f} | med_ae={[round(m, 3) for m in maes]}")
    print(f"\nDone in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
