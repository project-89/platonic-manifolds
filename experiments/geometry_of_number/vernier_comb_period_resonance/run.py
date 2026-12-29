"""Master driver, provenance bundler, and bit-exact replay verifier for Experiment R-J12."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
from typing import Any, Dict, List, Tuple

import numpy as np

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[2]
RESULTS_DIR = REPO_ROOT / "results" / "geometry_of_number" / "vernier_comb_period_resonance"
PROOF_DIR = REPO_ROOT / "experiments" / "geometry_of_number" / "vernier_comb_period_resonance_proof"

if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from physics import (  # noqa: E402
    VERNIER_MODULI,
    clr_drift,
    clr_rest_bond,
    crt_solve_subset,
    estimate_pilot_timing_error,
    run_hierarchical_comb_zoom,
    run_jm_metriplectic_ode,
    run_multirhythm_cavity,
    solve_classical_fft_matched_budget,
    solve_single_comb_living_clr,
    solve_vernier_byzantine_consensus,
    track_clock_stretch_airy,
    verify_first_laws_gate1,
)
from score import auroc_binary, evaluate_all_gates, match_peaks_f1_and_err  # noqa: E402
from worlds import (  # noqa: E402
    CONFIRM_GATE1_SEEDS,
    CONFIRM_GATE2_SEEDS,
    CONFIRM_GATE3_SEEDS,
    CONFIRM_GATE4_SEEDS,
    DEV_GATE1_SEEDS,
    DEV_GATE2_SEEDS,
    DEV_GATE3_SEEDS,
    DEV_GATE4_SEEDS,
    generate_multirhythm_stretch_world,
    generate_resolution_wall_world,
    generate_vernier_byzantine_world,
)

BUNDLE_FILES: Tuple[str, ...] = (
    "experiments/geometry_of_number/vernier_comb_period_resonance/PROTOCOL.md",
    "experiments/geometry_of_number/vernier_comb_period_resonance/REPLAY.md",
    "experiments/geometry_of_number/vernier_comb_period_resonance/__init__.py",
    "experiments/geometry_of_number/vernier_comb_period_resonance/physics.py",
    "experiments/geometry_of_number/vernier_comb_period_resonance/worlds.py",
    "experiments/geometry_of_number/vernier_comb_period_resonance/score.py",
    "experiments/geometry_of_number/vernier_comb_period_resonance/run.py",
    "experiments/geometry_of_number/vernier_comb_period_resonance/test_vernier_comb_period_resonance.py",
    "experiments/geometry_of_number/vernier_comb_period_resonance_proof/VernierCombPeriodResonance.lean",
    "experiments/geometry_of_number/vernier_comb_period_resonance_proof/check.py",
    "experiments/geometry_of_number/vernier_comb_period_resonance_proof/README.md",
    "experiments/geometry_of_number/vernier_comb_period_resonance_proof/receipt.json",
)


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def compute_bundle_digests() -> Dict[str, Any]:
    files = {}
    h = hashlib.sha256()
    for rel in sorted(BUNDLE_FILES):
        p = REPO_ROOT / rel
        d = sha256_file(p)
        files[rel] = d
        h.update(f"{rel}:{d}\n".encode("utf-8"))
    return {"files": files, "pre_run_bundle_sha256": h.hexdigest()}


def get_git_state() -> Tuple[str, bool]:
    head = subprocess.check_output(["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"]).decode().strip()
    porcelain = subprocess.check_output(["git", "-C", str(REPO_ROOT), "status", "--porcelain"]).decode().strip()
    return head, (len(porcelain) == 0)


# ---------------------------------------------------------------------------
# Per-World Workers
# ---------------------------------------------------------------------------

def run_gate1(seeds: Tuple[int, ...]) -> Dict[str, Any]:
    fl = verify_first_laws_gate1()
    scales = (11, 23, 31)
    ode_scales = []
    for m_teeth, s in zip(scales, seeds[1:]):
        r_prod = run_jm_metriplectic_ode(m_teeth, s, dt=0.05, n_steps=80)
        r_half = run_jm_metriplectic_ode(m_teeth, s, dt=0.025, n_steps=160)
        r_quar = run_jm_metriplectic_ode(m_teeth, s, dt=0.0125, n_steps=320)
        r_eigh = run_jm_metriplectic_ode(m_teeth, s, dt=0.00625, n_steps=640)
        err_half = float(np.max(np.abs(r_half["k_final"] - r_eigh["k_final"])))
        err_quar = float(np.max(np.abs(r_quar["k_final"] - r_eigh["k_final"])))
        refine_ratio = err_quar / max(err_half, 1e-15)
        ode_scales.append(
            {
                "seed": int(s),
                "m_teeth": int(m_teeth),
                "work_auto": r_prod["work_auto"],
                "ej_ode_drift": max(r_prod["ej_ode_drift"], r_quar["ej_ode_drift"]),
                "k_min": min(r_prod["k_min"], r_quar["k_min"]),
                "min_df_m": min(r_prod["min_df_m"], r_quar["min_df_m"]),
                "bal_prod": r_prod["bal_err"],
                "bal_quarter": r_quar["bal_err"],
                "refine_ratio": float(refine_ratio),
                "restore_diff": r_prod["restore_diff"],
            }
        )
    return {"first_laws": fl, "ode_scales": ode_scales}


def _eval_gate2_world(seed: int) -> Tuple[Dict[str, Any], Dict[str, np.ndarray]]:
    w = generate_vernier_byzantine_world(seed)
    L = len(w.moduli)

    def run_arm(comb_mode: str, cons_mode: str) -> Dict[str, Any]:
        residues: List[int] = []
        glitch_aurocs: List[float] = []
        tooth_purities: List[float] = []
        for l_i, m in enumerate(w.moduli):
            out = solve_single_comb_living_clr(m, w.k_ticks[l_i], w.y_obs[l_i], mode=comb_mode)
            best_q = int(out["best_q"])
            residues.append(best_q)
            kt = np.asarray(out["k_tooth"], dtype=np.float64)
            if l_i != w.jammed_comb:
                glitch_aurocs.append(auroc_binary(np.asarray(out["w_best"]), ~w.is_glitch[l_i]))
                tooth_purities.append(float(kt[best_q] / max(float(np.sum(kt)), 1e-12)))
        cons = solve_vernier_byzantine_consensus(w.moduli, residues, mode=cons_mode)
        exact = 1.0 if int(cons["n_pred"]) == w.n_true else 0.0
        jam_det = 1.0 if int(cons["jammed_pred"]) == w.jammed_comb else 0.0
        g_auroc = float(np.mean(glitch_aurocs))
        bond_purity = 0.5 * (float(np.mean(tooth_purities)) + float(cons["cons_purity"]))
        comp = 0.40 * exact + 0.15 * jam_det + 0.15 * g_auroc + 0.30 * bond_purity
        return {
            "n_pred": int(cons["n_pred"]),
            "exact": exact,
            "jammed_pred": int(cons["jammed_pred"]),
            "jammed_detect": jam_det,
            "glitch_auroc": g_auroc,
            "bond_purity": float(bond_purity),
            "bond_ratio": float(cons["bond_ratio"]),
            "composite_score": float(comp),
            "k_cons": np.asarray(cons["k_cons"], dtype=np.float64),
            "residues": residues,
        }

    living = run_arm("living_clr", "living_clr")
    frozen = run_arm("frozen_k", "frozen_k")
    leaky = run_arm("simple_leaky", "simple_leaky")

    # Classical matched-budget FFT (143 linear frequencies -> cannot unfold N* >= 100,000)
    # All non-Byzantine arms use the identical Gate-2 composite formula with jam_det=0, g_auroc=0.5 (chance), bond_purity=0
    n_fft = solve_classical_fft_matched_budget(w.t_direct, w.y_direct, n_budget=sum(w.moduli))
    fft_exact = 1.0 if n_fft == w.n_true else 0.0
    fft_arm = {"n_pred": n_fft, "exact": fft_exact, "bond_purity": 0.0, "composite_score": 0.40 * fft_exact + 0.15 * 0.5}

    # Single-comb control (largest single comb m=31 only -> aliased modulo 31)
    single_n = int(living["residues"][-1])
    single_exact = 1.0 if single_n == w.n_true else 0.0
    single_arm = {"n_pred": single_n, "exact": single_exact, "bond_purity": 0.0, "composite_score": 0.40 * single_exact + 0.15 * 0.5}

    # Non-Byzantine naive 7-comb CRT (feeds all 7 residues including the jammed comb directly into CRT)
    n_naive, _ = crt_solve_subset(w.moduli, tuple(living["residues"]))
    naive_exact = 1.0 if n_naive == w.n_true else 0.0
    naive_arm = {"n_pred": int(n_naive), "exact": naive_exact, "bond_purity": 0.0, "composite_score": 0.40 * naive_exact + 0.15 * 0.5}

    row = {
        "seed": int(seed),
        "n_true": int(w.n_true),
        "jammed_comb": int(w.jammed_comb),
        "living_vernier_airy_clr": {k: v for k, v in living.items() if k not in ("k_cons", "residues")},
        "frozen_k_comb": {k: v for k, v in frozen.items() if k not in ("k_cons", "residues")},
        "simple_leaky_comb": {k: v for k, v in leaky.items() if k not in ("k_cons", "residues")},
        "classical_fft_direct": fft_arm,
        "single_comb_no_vernier": single_arm,
        "non_byzantine_full_crt": naive_arm,
    }
    arrays = {
        f"g2_{seed}_k_cons_living": living["k_cons"],
        f"g2_{seed}_k_cons_leaky": leaky["k_cons"],
    }
    return row, arrays


def _eval_gate3_world(seed: int) -> Tuple[Dict[str, Any], Dict[str, np.ndarray]]:
    w = generate_multirhythm_stretch_world(seed)

    def eval_multi(mode: str) -> Dict[str, Any]:
        out = run_multirhythm_cavity(w.t_multi, w.y_multi, w.f_grid, mode=mode)
        f1, rel_err = match_peaks_f1_and_err(out["peaks"], w.f_true, tol_abs=0.025)
        k_final = np.asarray(out["k_final"], dtype=np.float64)
        # Overtone extinction purity: fraction of active bond energy near true fundamentals (within 0.035)
        near_true = np.zeros(len(w.f_grid), dtype=bool)
        for ft in w.f_true:
            near_true |= np.abs(w.f_grid - ft) <= 0.035
        tot_k = float(np.sum(k_final))
        purity = float(np.sum(k_final[near_true]) / max(tot_k, 1e-12))
        return {
            "f1": float(f1),
            "purity": float(purity),
            "freq_rel_err": float(rel_err),
            "n_peaks": int(len(out["peaks"])),
            "k_final": k_final,
        }

    m_living = eval_multi("living_multibounce_airy_clr")
    m_noinh = eval_multi("no_overtone_inhibition_clr")
    m_frozen = eval_multi("frozen_k_multirhythm")
    m_leaky = eval_multi("simple_leaky_multirhythm")
    m_lomb = eval_multi("classical_lomb_scargle")

    # Sub-panel 3B: 1.37x abrupt medium stretch on 7-comb million-scale Vernier
    s_hat = track_clock_stretch_airy(w.t_pilot, w.y_pilot, f_pilot_nom=1.0, gamma=0.94)
    clock_rel_err = abs(s_hat - w.stretch_true) / w.stretch_true

    def eval_stretch(s_used: float) -> Dict[str, Any]:
        residues = []
        for l_i, m in enumerate(VERNIER_MODULI):
            # Reconstructed strobe indices using estimated stretch clock s_used
            k_eff = w.t_strobe_ep2[l_i] * float(m) / s_used
            out = solve_single_comb_living_clr(m, k_eff, w.y_strobe_ep2[l_i], mode="living_clr")
            residues.append(int(out["best_q"]))
        cons = solve_vernier_byzantine_consensus(VERNIER_MODULI, residues, mode="living_clr")
        return {
            "s_used": float(s_used),
            "clock_rel_err": float(abs(s_used - w.stretch_true) / w.stretch_true),
            "n_pred": int(cons["n_pred"]),
            "exact": 1.0 if int(cons["n_pred"]) == w.n_true_ep2 else 0.0,
        }

    st_tracked = eval_stretch(s_hat)
    st_untracked = eval_stretch(1.0)

    row = {
        "seed": int(seed),
        "f_true": list(w.f_true),
        "n_true_ep2": int(w.n_true_ep2),
        "living_multibounce_airy_clr": {k: v for k, v in m_living.items() if k != "k_final"},
        "no_overtone_inhibition_clr": {k: v for k, v in m_noinh.items() if k != "k_final"},
        "frozen_k_multirhythm": {k: v for k, v in m_frozen.items() if k != "k_final"},
        "simple_leaky_multirhythm": {k: v for k, v in m_leaky.items() if k != "k_final"},
        "classical_lomb_scargle": {k: v for k, v in m_lomb.items() if k != "k_final"},
        "living_clock_track_vernier": st_tracked,
        "untracked_clock_stretch_vernier": st_untracked,
    }
    arrays = {
        f"g3_{seed}_k_living": m_living["k_final"],
        f"g3_{seed}_k_noinh": m_noinh["k_final"],
    }
    return row, arrays


def _eval_dw_comb_arm(
    moduli: Tuple[int, ...],
    k_ticks: Dict[int, np.ndarray],
    y_map: Dict[int, np.ndarray],
    n_true: int,
    r_dw: float,
    frozen: bool = False,
) -> Dict[str, float | int]:
    """Direct Debye-Waller tooth-bond CLR arm at exact Lean coordination r_dw = 6.92."""
    residues: List[int] = []
    k_wins: List[float] = []
    selectivities: List[float] = []
    k_star = clr_rest_bond(r_dw)

    for l_i, m in enumerate(moduli):
        ks = k_ticks[l_i].astype(np.float64)
        ys = y_map[l_i]
        qs = np.arange(m, dtype=np.float64)
        # Unitary J-sector demodulation: coherent mean magnitude = Debye-Waller factor on true tooth!
        rot = np.exp(-1j * (2.0 * np.pi / float(m)) * np.outer(qs, ks))
        coh = np.abs(np.mean(rot * ys[None, :], axis=1))
        if frozen:
            best_q = int(np.argmax(coh))
            # Data-dependent frozen linear demodulation selectivity (no living CLR amplification/starvation)
            sel = float(coh[best_q] / max(float(np.sum(coh)), 1e-12))
            residues.append(best_q)
            k_wins.append(float(coh[best_q]))
            selectivities.append(sel)
        else:
            # Pure Foundation clrDrift at exact r_dw = 6.92 (4/r_dw = 0.578035)
            k_t = np.full(m, 0.50, dtype=np.float64)
            dt = 0.35
            for _ in range(95):
                dk1 = clr_drift(0.55, r_dw, coh, k_t)
                kp = np.maximum(k_t + dt * dk1, 1e-12)
                dk2 = clr_drift(0.55, r_dw, coh, kp)
                k_t = np.maximum(k_t + 0.5 * dt * (dk1 + dk2), 1e-12)
            best_q = int(np.argmax(k_t))
            k_w = float(k_t[best_q])
            sel = float(k_w / max(float(np.sum(k_t)), 1e-12))
            residues.append(best_q)
            k_wins.append(k_w)
            selectivities.append(sel)

    k_win_mean = float(np.mean(k_wins))
    # Require genuine living lock (mean winning bond > 0.15 * k_star) to emit a global unfolding!
    if (not frozen) and (k_win_mean < 0.15 * k_star):
        n_pred = -1
    else:
        n_pred, _ = crt_solve_subset(moduli, tuple(residues))
    return {
        "n_pred": int(n_pred),
        "exact": 1.0 if int(n_pred) == int(n_true) else 0.0,
        "k_win_mean": k_win_mean,
        "k_selectivity": float(np.mean(selectivities)),
    }


def _eval_gate4_world(seed: int) -> Tuple[Dict[str, Any], Dict[str, np.ndarray]]:
    w = generate_resolution_wall_world(seed)

    # Sub-panel 4A: Debye-Waller timing-jitter wall with genuine blind closed-loop pilot controller
    # Open-loop raw arm uses dt_actuation = 0 on the exact same common-mode timing realization
    y_super_raw = {
        l_i: w.sample_super_comb(l_i, w.dt_super_common_tot[l_i], np.zeros_like(w.dt_super_common_tot[l_i]))
        for l_i in range(len(w.moduli))
    }
    # Identical blind closed-loop pilot timing-jitter controller run on BOTH common-mode and uncorrelated white arms
    y_super_active = {
        l_i: w.sample_super_comb(
            l_i,
            w.dt_super_common_tot[l_i],
            estimate_pilot_timing_error(w.y_pilot_common[l_i], w.f_pilot_ref),
        )
        for l_i in range(len(w.moduli))
    }
    y_super_white = {
        l_i: w.sample_super_comb(
            l_i,
            w.dt_super_white_tot[l_i],
            estimate_pilot_timing_error(w.y_pilot_white[l_i], w.f_pilot_ref),
        )
        for l_i in range(len(w.moduli))
    }

    sub_arm = _eval_dw_comb_arm(w.moduli, w.k_ticks, w.y_sub, w.n_sub, w.r_dw, frozen=False)
    sup_arm = _eval_dw_comb_arm(w.moduli, w.k_ticks, y_super_raw, w.n_super, w.r_dw, frozen=False)
    act_arm = _eval_dw_comb_arm(w.moduli, w.k_ticks, y_super_active, w.n_super, w.r_dw, frozen=False)
    frz_arm = _eval_dw_comb_arm(w.moduli, w.k_ticks, y_super_active, w.n_super, w.r_dw, frozen=True)
    whi_arm = _eval_dw_comb_arm(w.moduli, w.k_ticks, y_super_white, w.n_super, w.r_dw, frozen=False)

    # Sub-panel 4B: Rayleigh time-bandwidth blur & hierarchical coarse-to-fine comb zoom
    true_pair = (w.f1, w.f2)
    z_short = run_hierarchical_comb_zoom(w.t_short, w.y_short, do_zoom=True)
    z_coarse = run_hierarchical_comb_zoom(w.t_long, w.y_long, do_zoom=False)
    z_zoom = run_hierarchical_comb_zoom(w.t_long, w.y_long, do_zoom=True)

    f1_short, err_short = match_peaks_f1_and_err(z_short["peaks"], true_pair, tol_abs=0.004)
    f1_coarse, err_coarse = match_peaks_f1_and_err(z_coarse["peaks"], true_pair, tol_abs=0.004)
    f1_zoom, err_zoom = match_peaks_f1_and_err(z_zoom["peaks"], true_pair, tol_abs=0.004)

    row = {
        "seed": int(seed),
        "n_max_theory": float(w.n_max_theory),
        "n_sub": int(w.n_sub),
        "n_super": int(w.n_super),
        "sub_horizon": sub_arm,
        "super_horizon": sup_arm,
        "active_rescue": act_arm,
        "frozen_k_active_rescue": frz_arm,
        "white_jitter_control": whi_arm,
        "sub_rayleigh_short": {
            "resolved": 1.0 if f1_short >= 0.99 else 0.0,
            "f1": float(f1_short),
            "freq_rel_err": float(err_short),
            "n_osc": int(z_short["n_osc"]),
        },
        "coarse_only_unzoomed": {
            "resolved": 1.0 if f1_coarse >= 0.99 else 0.0,
            "f1": float(f1_coarse),
            "freq_rel_err": float(err_coarse),
            "n_osc": int(z_coarse["n_osc"]),
        },
        "hierarchical_zoom": {
            "resolved": 1.0 if f1_zoom >= 0.99 else 0.0,
            "f1": float(f1_zoom),
            "freq_rel_err": float(err_zoom),
            "n_osc": int(z_zoom["n_osc"]),
        },
    }
    arrays = {
        f"g4_{seed}_dw_k_means": np.array(
            [sub_arm["k_win_mean"], sup_arm["k_win_mean"], act_arm["k_win_mean"], whi_arm["k_win_mean"]],
            dtype=np.float64,
        )
    }
    return row, arrays


def execute_suite(smoke: bool, workers: int) -> Tuple[Dict[str, Any], Dict[str, Any], Dict[str, Any], Dict[str, np.ndarray]]:
    g1_seeds = DEV_GATE1_SEEDS if smoke else CONFIRM_GATE1_SEEDS
    g2_seeds = DEV_GATE2_SEEDS if smoke else CONFIRM_GATE2_SEEDS
    g3_seeds = DEV_GATE3_SEEDS if smoke else CONFIRM_GATE3_SEEDS
    g4_seeds = DEV_GATE4_SEEDS if smoke else CONFIRM_GATE4_SEEDS

    all_seeds = list(g1_seeds) + list(g2_seeds) + list(g3_seeds) + list(g4_seeds)
    if len(set(all_seeds)) != len(all_seeds):
        raise RuntimeError("Duplicate seeds detected across gates")
    if smoke and any(s >= 1900000 for s in all_seeds):
        raise RuntimeError("Sealed confirmatory seed leaked into --smoke run")
    if (not smoke) and any(s < 1900000 for s in all_seeds):
        raise RuntimeError("DEV seed leaked into confirmatory run")

    gate1_audit = run_gate1(g1_seeds)
    arrays: Dict[str, np.ndarray] = {}

    if workers <= 1:
        g2_out = [_eval_gate2_world(s) for s in g2_seeds]
        g3_out = [_eval_gate3_world(s) for s in g3_seeds]
        g4_out = [_eval_gate4_world(s) for s in g4_seeds]
    else:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            g2_out = list(ex.map(_eval_gate2_world, g2_seeds))
            g3_out = list(ex.map(_eval_gate3_world, g3_seeds))
            g4_out = list(ex.map(_eval_gate4_world, g4_seeds))

    g2_rows = [r for r, _ in g2_out]
    g3_rows = [r for r, _ in g3_out]
    g4_rows = [r for r, _ in g4_out]
    for _, a in g2_out + g3_out + g4_out:
        arrays.update(a)

    verdict = evaluate_all_gates(gate1_audit, g2_rows, g3_rows, g4_rows, smoke=smoke)
    per_world = {"gate2": g2_rows, "gate3": g3_rows, "gate4": g4_rows}
    return verdict, gate1_audit, per_world, arrays


def write_deterministic_archive(
    out_dir: Path,
    verdict: Dict[str, Any],
    gate1_audit: Dict[str, Any],
    per_world: Dict[str, Any],
    arrays: Dict[str, np.ndarray],
) -> Dict[str, str]:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "verdict.json").write_text(json.dumps(verdict, indent=2, sort_keys=True) + "\n")
    (out_dir / "gate1_audit.json").write_text(json.dumps(gate1_audit, indent=2, sort_keys=True) + "\n")
    (out_dir / "per_world.json").write_text(json.dumps(per_world, indent=2, sort_keys=True) + "\n")
    np.savez(out_dir / "raw_arrays.npz", **{k: arrays[k] for k in sorted(arrays.keys())})
    digests = {}
    lines = []
    for name in ("verdict.json", "gate1_audit.json", "per_world.json", "raw_arrays.npz"):
        d = sha256_file(out_dir / name)
        digests[name] = d
        lines.append(f"{d}  {name}\n")
    (out_dir / "receipts.sha256").write_text("".join(lines))
    return digests


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--print-bundle-sha", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--confirm", action="store_true")
    ap.add_argument("--verify-replay", action="store_true")
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    bundle = compute_bundle_digests()
    if args.print_bundle_sha:
        print(json.dumps(bundle, indent=2, sort_keys=True))
        return

    t0 = time.monotonic()
    if args.smoke:
        verdict, g1, pw, _ = execute_suite(smoke=True, workers=args.workers)
        elapsed = time.monotonic() - t0
        print(
            f"[SMOKE] verdict={verdict['overall_verdict']} "
            f"checks={verdict['checks_passed']}/{verdict['checks_total']} "
            f"gates={verdict['gates_passed']}/4 elapsed={elapsed:.1f}s"
        )
        for k, v in verdict["checks"].items():
            if not v:
                print(f"  FAIL: {k}")
        print(json.dumps({
            "gate2": {k: v for k, v in verdict["gate2_summary"].items() if k != "holm"},
            "gate3": {k: v for k, v in verdict["gate3_summary"].items() if k != "holm"},
            "gate4": {k: v for k, v in verdict["gate4_summary"].items() if k != "holm"},
        }, indent=2, sort_keys=True))
        if verdict["overall_verdict"] != "PASS":
            sys.exit(1)
        return

    if args.confirm:
        git_head, git_clean = get_git_state()
        if not git_clean:
            raise RuntimeError("Refusing confirmatory run on dirty git tree; commit PIN first!")
        verdict, g1, pw, arrays = execute_suite(smoke=False, workers=args.workers)
        verdict["provenance"] = {
            "git_head_at_run": git_head,
            "git_clean_at_run": git_clean,
            "pre_run_bundle_sha256": bundle["pre_run_bundle_sha256"],
            "bundle_files": bundle["files"],
            "python_optimize": int(sys.flags.optimize),
        }
        write_deterministic_archive(RESULTS_DIR, verdict, g1, pw, arrays)
        elapsed = time.monotonic() - t0
        print(
            f"[CONFIRMATORY COMPLETE] verdict={verdict['overall_verdict']} "
            f"({verdict['gates_passed']}/4 gates, {verdict['checks_passed']}/{verdict['checks_total']} checks, "
            f"elapsed={elapsed:.1f}s)"
        )
        return

    if args.verify_replay:
        archived_verdict = json.loads((RESULTS_DIR / "verdict.json").read_text())
        prov = archived_verdict["provenance"]
        if prov["pre_run_bundle_sha256"] != bundle["pre_run_bundle_sha256"]:
            raise RuntimeError("pre_run_bundle_sha256 mismatch during replay!")
        verdict, g1, pw, arrays = execute_suite(smoke=False, workers=args.workers)
        verdict["provenance"] = prov
        with tempfile.TemporaryDirectory() as tmp:
            rep_digests = write_deterministic_archive(Path(tmp), verdict, g1, pw, arrays)
        for name, d_rep in rep_digests.items():
            d_arc = sha256_file(RESULTS_DIR / name)
            if d_rep != d_arc:
                raise RuntimeError(f"Replay SHA-256 mismatch on {name}: {d_rep} != {d_arc}")
        elapsed = time.monotonic() - t0
        print(
            f"[REPLAY VERIFIED BIT-EXACT] 4/4 archive artifacts match SHA-256 "
            f"(bundle={bundle['pre_run_bundle_sha256'][:16]}..., elapsed={elapsed:.1f}s)"
        )
        return

    ap.print_help()


if __name__ == "__main__":
    main()
