"""Exploratory test of Adiabatic Co-Evolving RG + Post-Window Living CLR on fresh exploratory seeds.

Tests the exact Phase-Coherence RG hypothesis:
  1. Stiffness-safe eta_u_for(W) = eta_u * (30/W) (exact RK2 stability on Z_42 at dt=0.005).
  2. Clean open-line pre-wave settling post-reawakening (T_reaw=34 -> T_wave_on=54, T_lock_end=62).
  3. Co-evolving adiabatic RG widening + gate ramp [62, 78] (16 units = 3.5x slower than R-X16's 4.5 units!)
     so w_gate strengthens smoothly from 0.05 -> 1.0 AS the Gaussian reach widens 1 -> 2 -> 4 -> 8 -> 16 -> W,
     progressively ironing out x ahead of the widening window so high harmonics never hit a >pi phase scramble!
  4. Living K_wave CLR starts ONLY at T_kw_start = T_win_open_end = 78.0 (once env === 1.0 everywhere!),
     reaching full rate at T_auto = 82.0, followed by 20 units strictly autonomous zero-work Lyapunov settling [82, 102].
     If a wave is shuffled or stalled at t=78, CLR immediately starves K_wave -> 0.01 over [78, 86], leaving
     16 full autonomous units for x to snap right back to decoupled without degradation!
"""
from __future__ import annotations

import os
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
import sys
import time
from pathlib import Path
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from experiments.geometry_of_number.one_wave_bridge.physics import (
    _smooth_step,
    make_init_bundle,
)
from experiments.geometry_of_number.one_wave_bridge.worlds import (
    make_disjoint_z30_world,
    make_disjoint_z42_world,
)
from experiments.geometry_of_number.one_wave_bridge.run import _sub_seed, _eval_metrics
from experiments.geometry_of_number.one_wave_bridge_pilot.diag_rx17_cures import (
    CuredWaveParams,
    run_cured_wave_system,
)


@dataclass(frozen=True)
class AdiabaticRGParams(CuredWaveParams):
    """Co-evolving adiabatic RG + w_gate ramp [62, 78], followed by post-window CLR [78, 82] and autonomous [82, 102]."""
    T_reaw: float = 34.0
    T_wave_on: float = 54.0
    T_lock_end: float = 62.0
    T_win_open_end: float = 78.0     # 16 units total: 12 units log-RG widening + 4 units smooth blend -> env === 1.0
    T_gate_open_start: float = 62.0  # w_gate ramps 0.05 -> 1.0 CO-EVOLVING with RG widening [62, 78]!
    T_gate_open_end: float = 78.0
    T_kw_start: float = 78.0         # Living K_wave CLR starts ONLY once env === 1.0 everywhere!
    T_kw_span: float = 4.0           # T_auto = 82.0
    T_end: float = 102.0             # 20 units strictly autonomous zero-work Lyapunov settling [82, 102]!
    R_batch: int = 8


def _run_world_task(args):
    kind, seed = args
    p = AdiabaticRGParams()
    if kind == "g1_z42":
        w = make_disjoint_z42_world(seed, 0.25, 0.25)
        rng_init = np.random.default_rng(_sub_seed(seed, "g1_z42_rg", "init"))
        ib = make_init_bundle(rng_init, p.R_batch, w.W, w.D_compact, w.M_ar, w.M_fi, len(w.ar_edges), len(w.fi_edges), p)
        res = run_cured_wave_system(w.W, w.D_compact, w.M_ar, w.M_fi, w.ar_edges, w.fi_edges, p, mode="one_wave_reaw", init_bundle=ib, record_audit=True, wave_site_mask=w.wave_train_mask)
        m = _eval_metrics(w.W, w.M_ar, w.perm, w.lam_targets, w.ar_held, w.fi_held, w.ar_is_lie, w.fi_is_lie, res, has_wave=True, wave_train_mask=w.wave_train_mask, wave_held_sites=w.wave_held_sites)
        return ("g1_z42", seed, res["audit"], m)
    elif kind == "z42_25":
        w = make_disjoint_z42_world(seed, 0.25, 0.25)
    elif kind == "z30_35":
        w = make_disjoint_z30_world(seed, 0.35, 0.25)
    else:
        w = make_disjoint_z30_world(seed, 0.25, 0.25)

    rng_init = np.random.default_rng(_sub_seed(seed, f"v2_{kind}", "init"))
    ib = make_init_bundle(rng_init, p.R_batch, w.W, w.D_compact, w.M_ar, w.M_fi, len(w.ar_edges), len(w.fi_edges), p)
    shuf_seed = _sub_seed(seed, f"v2_{kind}", "shuf")
    out = {}
    for mode, key in (("decoupled_reaw", "dec"), ("one_wave_reaw", "ow"), ("shuffled_reaw", "sh")):
        res = run_cured_wave_system(w.W, w.D_compact, w.M_ar, w.M_fi, w.ar_edges, w.fi_edges, p, mode=mode, seed=shuf_seed, init_bundle=ib, wave_site_mask=w.wave_train_mask)
        out[key] = _eval_metrics(w.W, w.M_ar, w.perm, w.lam_targets, w.ar_held, w.fi_held, w.ar_is_lie, w.fi_is_lie, res, has_wave=True, wave_train_mask=w.wave_train_mask, wave_held_sites=w.wave_held_sites)
    return (kind, seed, out)


if __name__ == "__main__":
    t0 = time.time()
    tasks = (
        [("g1_z42", s) for s in (900004, 900005, 900006)]
        + [("z42_25", s) for s in range(991001, 991009)]
        + [("z30_35", s) for s in range(991101, 991109)]
        + [("z30_25", s) for s in range(991201, 991209)]
    )
    with ProcessPoolExecutor(max_workers=8) as ex:
        results = list(ex.map(_run_world_task, tasks))

    print(f"COMPLETED {len(tasks)} Adiabatic-RG diagnostic worlds in {time.time() - t0:.1f}s\n")
    print("=== 1. GATE 1 Z_42 STIFFNESS CHECK (Adiabatic RG + eta_u_for(42)) ===")
    for item in results:
        if item[0] == "g1_z42":
            _, s, au, m = item
            print(f"  s={s}: bal={au['balance_err']:.3e} min_dF={au['min_dF_post']:+.3e} max|l|={au['max_abs_lam']:.3f} | c_w={m['c_wave']:.3f} K_w={m['K_wave']:.2f} x2q={m['x2q_held']:.2f} q2x={m['q2x_held']:.2f} lam_err={m['lam_err']:.4f}")

    for kind, title in (
        ("z30_25", "FRESH Z_30 (25% lies, 991201..991208)"),
        ("z30_35", "FRESH Z_30 (35% lies, 991101..991108)"),
        ("z42_25", "FRESH Z_42 SO(12) (25% lies, 991001..991008)"),
    ):
        rows = [item for item in results if item[0] == kind]
        print(f"\n=== {title} ===")
        for _, s, o in rows:
            a, d, sh = o["ow"], o["dec"], o["sh"]
            print(
                f"  s={s} | c_w={a['c_wave']:.3f}(sh={sh['c_wave']:.3f}) K_w={a['K_wave']:.2f}(sh={sh['K_wave']:.2f}) "
                f"x2q={a['x2q_held']:.2f} q2x={a['q2x_held']:.2f} | "
                f"arch={a['arch_held']:.3f}(dec={d['arch_held']:.3f}) fin={a['fin_held']:.3f} | "
                f"lam={a['lam_err']:.4f}(dec={d['lam_err']:.4f}) med={a['med_ae']:.3f}(dec={d['med_ae']:.3f})"
            )
        ow_cw = np.mean([o["ow"]["c_wave"] for _, _, o in rows])
        ow_kw = np.mean([o["ow"]["K_wave"] for _, _, o in rows])
        sh_kw = np.mean([o["sh"]["K_wave"] for _, _, o in rows])
        ow_x2q = np.mean([o["ow"]["x2q_held"] for _, _, o in rows])
        ow_q2x = np.mean([o["ow"]["q2x_held"] for _, _, o in rows])
        ow_lam = np.mean([o["ow"]["lam_err"] for _, _, o in rows])
        dec_lam = np.mean([o["dec"]["lam_err"] for _, _, o in rows])
        lam_wins = sum(o["ow"]["lam_err"] < o["dec"]["lam_err"] for _, _, o in rows)
        med_wins = sum(o["ow"]["med_ae"] < o["dec"]["med_ae"] for _, _, o in rows)
        ow_med = np.mean([o["ow"]["med_ae"] for _, _, o in rows])
        dec_med = np.mean([o["dec"]["med_ae"] for _, _, o in rows])
        print(
            f"  >> MEAN: c_w={ow_cw:.3f} K_w={ow_kw:.2f}(sh={sh_kw:.3f}) x2q={ow_x2q:.3f} q2x={ow_q2x:.3f} | "
            f"lam={ow_lam:.4f} vs dec={dec_lam:.4f} ({lam_wins}/{len(rows)} wins) | "
            f"med={ow_med:.3f} vs dec={dec_med:.3f} ({med_wins}/{len(rows)} wins)"
        )
