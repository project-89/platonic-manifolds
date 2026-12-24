"""15-Second Verification v21: Check R1 fixes ((1-mu)^6 self-ignition + pure single-factor open_loop_no_backaction_clr) across all 24 DEV worlds."""
from __future__ import annotations

import os
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"

from concurrent.futures import ProcessPoolExecutor
import pickle
import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.geometry_of_number.warp_gated_wave_sieve_dev.scout_rj8_v7 import CACHE_PATH
from experiments.geometry_of_number.warp_gated_wave_sieve.worlds import make_e2e_unordered_cloud_world
from experiments.geometry_of_number.warp_gated_wave_sieve.physics import (
    LogDirichletCavityParams,
    WarpGatedWaveCrystalParams,
    emit_crystal_overtone_wavetrain,
    eval_cavity_euler_on_graph,
    eval_log_dirichlet_chi2_sieve,
    eval_unordered_euler_readout,
    evolve_log_dirichlet_cavity,
    filter_pulses_at_locked_carrier,
    lock_carrier_wave,
    settle_warp_gated_wave_crystal,
    verify_first_laws,
)
from experiments.geometry_of_number.warp_gated_wave_sieve.score import paired_test


def _w(it):
    sd, wg, xb0, yb0, lb0, bb0, Kb0 = it
    s1 = (xb0, yb0, lb0, bb0, Kb0)
    cp = WarpGatedWaveCrystalParams()
    cav = LogDirichletCavityParams()

    c_wg = settle_warp_gated_wave_crystal(wg.W, wg.M_op, wg.obs_edges, "warp_gated_wave_clr", sd, cp, s1_state=s1)
    c_ol = settle_warp_gated_wave_crystal(wg.W, wg.M_op, wg.obs_edges, "open_loop_no_backaction_clr", sd, cp, s1_state=s1)
    c_ug = settle_warp_gated_wave_crystal(wg.W, wg.M_op, wg.obs_edges, "ungated_washboard_clr", sd, cp, s1_state=s1)

    sv_wg = eval_log_dirichlet_chi2_sieve(c_wg["r_wave"], wg.perm, wg.true_int)
    sv_ol = eval_log_dirichlet_chi2_sieve(c_ol["r_wave"], wg.perm, wg.true_int)
    sv_ug = eval_log_dirichlet_chi2_sieve(c_ug["r_wave"], wg.perm, wg.true_int)

    wc = make_e2e_unordered_cloud_world(sd, d_max=53, n_defects=248)
    om_c, _ = lock_carrier_wave(wc.tubes, "clr", cav)
    lam_c = (2.0 * np.pi) / om_c

    def _e2e(rw):
        p = emit_crystal_overtone_wavetrain(rw, lam_c, wc.lam_rival, sd)
        pk = filter_pulses_at_locked_carrier(p, om_c, "clr", cav)
        kv, _ = evolve_log_dirichlet_cavity(wc.tubes, p, pk, om_c, "clr", True, None, cav)
        ev = eval_unordered_euler_readout(
            wc.tubes, kv, om_c, wc.is_prime_tube, 53,
            wc.prime_4d_pulses, wc.smooth53_4d_pulses, wc.hard53_4d_pulses, params=cav,
        )
        gp = eval_cavity_euler_on_graph(wc.tubes, kv, om_c, rw, wg.perm, 25, cav)
        sc = 0.5 * (ev["selectivity"] + 0.5 * (ev["euler_4d_hard_auroc"] + gp))
        return sc, ev["ap_purity"], ev["basis_f1"], ev["zeta_rel_err"]

    e_wg = _e2e(c_wg["r_wave"])
    e_ol = _e2e(c_ol["r_wave"])
    return (
        sv_wg["log_prime_auroc"], sv_wg["log_factor_acc"], sv_wg["med_dr"], c_wg["G_cap_final"], c_wg["t_ignite"], float(np.mean(c_wg["Kw"])),
        sv_ol["log_prime_auroc"], sv_ol["med_dr"],
        sv_ug["log_prime_auroc"],
        e_wg[0], e_wg[1], e_wg[2], e_wg[3],
        e_ol[0], e_ol[1], e_ol[2], e_ol[3],
    )


def main():
    fl = verify_first_laws(1200001)
    print(f"First laws prod lam_cap=0.0005: E_mult23={fl['warp_mult23_energy']:.2e}, err={fl['warp_gate_err']:.2e}")
    with CACHE_PATH.open("rb") as f:
        s1 = pickle.load(f)
    with ProcessPoolExecutor(max_workers=8) as ex:
        rows = list(ex.map(_w, s1))
    (
        w_auc, w_fac, w_dr, w_gc, w_ti, w_kw,
        o_auc, o_dr,
        u_auc,
        ew_sc, ew_pur, ew_f1, ew_z,
        eo_sc, eo_pur, eo_f1, eo_z,
    ) = zip(*rows)
    ig_pos = [t for t in w_ti if t > 0]
    print(
        f"G2 (1-mu)^6 WarpGated (n=24): auc={np.mean(w_auc):.4f} (1.0={sum(x==1.0 for x in w_auc)}/24), "
        f"fac={np.mean(w_fac):.4f}, med_dr={np.median(w_dr):.6f}, G_cap={np.mean(w_gc):.5f}, "
        f"Kw={np.mean(w_kw):.3f}, ignited={len(ig_pos)}/24 (mean_t={np.mean(ig_pos) if ig_pos else -1:.2f}s)"
    )
    print(f"G2 pure OpenLoop (n=24): auc={np.mean(o_auc):.4f}, med_dr={np.median(o_dr):.6f} | Ungated auc={np.mean(u_auc):.4f}")
    t_g2_auc = paired_test(np.array(w_auc), np.array(o_auc), "g2_auc_ol", True)
    t_g2_dr = paired_test(np.array(w_dr), np.array(o_dr), "g2_dr_ol", False, "median")
    t_g3_sc = paired_test(np.array(ew_sc), np.array(eo_sc), "g3_sc_ol", True)
    t_g3_z = paired_test(np.array(ew_z), np.array(eo_z), "g3_z_ol", False)
    print(f"  G2 vs pure OpenLoop: auc={t_g2_auc['wins']}W/{t_g2_auc['losses']}L/{t_g2_auc['ties']}T (p={t_g2_auc['p_sign']:.2e}) | med_dr={t_g2_dr['wins']}W/{t_g2_dr['losses']}L/{t_g2_dr['ties']}T (p={t_g2_dr['p_sign']:.2e})")
    print(f"  G3 vs pure OpenLoop: e2e_score={np.mean(ew_sc):.5f} vs {np.mean(eo_sc):.5f} ({t_g3_sc['wins']}W/{t_g3_sc['losses']}L/{t_g3_sc['ties']}T, p={t_g3_sc['p_sign']:.2e}) | zeta_err={np.mean(ew_z):.5f} vs {np.mean(eo_z):.5f} ({t_g3_z['wins']}W/{t_g3_z['losses']}L/{t_g3_z['ties']}T, p={t_g3_z['p_sign']:.2e})")


if __name__ == "__main__":
    main()
