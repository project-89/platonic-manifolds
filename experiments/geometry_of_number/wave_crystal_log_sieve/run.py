"""Confirmatory runner and bit-exact deterministic replay verifier for Experiment R-J7
(wave_crystal_log_sieve: Closed-Loop Wave-Crystal Co-Evolution & Logarithmic Dirichlet Scale-Wave Interference)."""
from __future__ import annotations

import os
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import io
import json
import math
from pathlib import Path
import subprocess
import sys
import time
from typing import Any, Dict, List, Tuple
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from experiments.geometry_of_number.wave_crystal_log_sieve.physics import (
    ClosedLoopWaveCrystalParams,
    LogDirichletCavityParams,
    audit_log_dirichlet_ode,
    audit_wave_crystal_closed_loop_ode,
    eval_log_dirichlet_chi2_sieve,
    eval_unordered_euler_readout,
    evolve_log_dirichlet_cavity,
    evolve_spatial_cascade_baseline,
    lock_carrier_wave,
    settle_closed_loop_wave_crystal,
    verify_first_laws,
)
from experiments.geometry_of_number.wave_crystal_log_sieve.score import evaluate_all_gates
from experiments.geometry_of_number.wave_crystal_log_sieve.worlds import (
    DEV_SEEDS,
    GATE1_ANALYTIC_SEED,
    GATE1_LOG_CAVITY_SEEDS,
    GATE1_WAVE_CRYSTAL_SEEDS,
    GATE2_MANYBODY_SEEDS,
    GATE3_UNORDERED_CAVITY_SEEDS,
    GATE4_EULER_SHIFT_SEEDS,
    assert_disjoint_splits,
    make_manybody_anonymous_world,
    make_unordered_log_cavity_world,
    make_unordered_medium_shift_world,
)

RESULTS_DIR = REPO_ROOT / "results" / "geometry_of_number" / "wave_crystal_log_sieve"

BUNDLE_FILES: Tuple[str, ...] = (
    "experiments/geometry_of_number/wave_crystal_log_sieve/PROTOCOL.md",
    "experiments/geometry_of_number/wave_crystal_log_sieve/REPLAY.md",
    "experiments/geometry_of_number/wave_crystal_log_sieve/__init__.py",
    "experiments/geometry_of_number/wave_crystal_log_sieve/worlds.py",
    "experiments/geometry_of_number/wave_crystal_log_sieve/physics.py",
    "experiments/geometry_of_number/wave_crystal_log_sieve/score.py",
    "experiments/geometry_of_number/wave_crystal_log_sieve/run.py",
    "experiments/geometry_of_number/wave_crystal_log_sieve/test_wave_crystal_log_sieve.py",
    "experiments/geometry_of_number/wave_crystal_log_sieve_proof/WaveCrystalLogSieve.lean",
    "experiments/geometry_of_number/wave_crystal_log_sieve_proof/README.md",
    "experiments/geometry_of_number/wave_crystal_log_sieve_proof/check.py",
    "experiments/geometry_of_number/wave_crystal_log_sieve_proof/receipt.json",
)


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: Path) -> str:
    return _sha256_bytes(path.read_bytes())


def compute_bundle_digests(repo_root: Path = REPO_ROOT) -> Tuple[Dict[str, str], str]:
    per_file: Dict[str, str] = {}
    h = hashlib.sha256()
    for rel in BUNDLE_FILES:
        p = repo_root / rel
        if not p.exists():
            raise FileNotFoundError(f"Missing bundle file: {rel}")
        d = _sha256_file(p)
        per_file[rel] = d
        h.update(f"{rel}:{d}\n".encode("utf-8"))
    return per_file, h.hexdigest()


def _git_status(repo_root: Path = REPO_ROOT) -> Tuple[str, bool]:
    head = subprocess.check_output(["git", "-C", str(repo_root), "rev-parse", "HEAD"]).decode().strip()
    porcelain = subprocess.check_output(["git", "-C", str(repo_root), "status", "--porcelain"]).decode().strip()
    return head, (len(porcelain) == 0)


def _sub_seed(seed: int, gate: str, tag: str) -> int:
    digest = hashlib.sha256(f"RJ7:{gate}:{seed}:{tag}".encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "little") % (2 ** 31 - 1)


def _auroc_pos_neg(pos: np.ndarray, neg: np.ndarray) -> float:
    wins = sum(float(np.sum(p > neg)) + 0.5 * float(np.sum(p == neg)) for p in pos)
    return float(wins / max(1, len(pos) * len(neg)))


def _eval_held_edges(x: np.ndarray, lam: np.ndarray, bt: np.ndarray, held_edges: np.ndarray) -> float:
    if len(held_edges) == 0:
        return 1.0
    b_phys = np.exp(0.5 * lam) * bt
    hits = 0
    for s, d, o in held_edges:
        pred = math.exp(float(lam[int(o)])) * float(x[int(s)]) + float(b_phys[int(o)])
        dists = np.abs(x - pred)
        order = np.argsort(dists, kind="mergesort")
        best = int(order[0])
        if len(dists) > 1 and float(dists[int(order[1])] - dists[best]) > 1e-12 and best == int(d):
            hits += 1
    return float(hits / len(held_edges))


def _run_gate1_wc_worker(seed: int) -> Dict[str, Any]:
    w = make_manybody_anonymous_world(seed, W=56, frac_lie=0.25, holdout_frac=0.06)
    res = audit_wave_crystal_closed_loop_ode(
        w.W, w.M_op, w.obs_edges, _sub_seed(seed, "G1WC", "audit"), ClosedLoopWaveCrystalParams()
    )
    res["seed"] = int(seed)
    return res


def _run_gate1_ld_worker(seed: int) -> Dict[str, Any]:
    w = make_unordered_log_cavity_world(seed, d_max=53)
    res = audit_log_dirichlet_ode(w.tubes, w.train_pulses, w.omega_true, LogDirichletCavityParams())
    res["seed"] = int(seed)
    return res


def _run_gate2_worker(seed: int) -> Tuple[Dict[str, Any], Dict[str, np.ndarray]]:
    w = make_manybody_anonymous_world(seed, W=56, frac_lie=0.25, holdout_frac=0.06)
    params = ClosedLoopWaveCrystalParams()
    row: Dict[str, Any] = {
        "seed": int(seed),
        "W": int(w.W),
        "E_obs": int(len(w.obs_edges)),
        "E_held": int(len(w.held_edges)),
    }
    arrays: Dict[str, np.ndarray] = {}

    ode_seed = _sub_seed(seed, "G2", "ode_init")
    arms = (
        "closed_loop_wave_clr",
        "open_loop_no_backaction_clr",
        "frozen_k",
        "simple_leaky_pos",
        "simple_leaky_ac",
        "repelled_irls_aff",
        "scrambled_k",
    )
    for arm in arms:
        res = settle_closed_loop_wave_crystal(w.W, w.M_op, w.obs_edges, arm, ode_seed, params)
        k_vec = res["K"]
        r_wave = res["r_wave"]
        sieve = eval_log_dirichlet_chi2_sieve(r_wave, w.perm, w.true_int)
        l_auc = 0.5 if arm == "frozen_k" else _auroc_pos_neg(k_vec[~w.is_lie], k_vec[w.is_lie])
        held_acc = _eval_held_edges(res["x"], res["lam"], res["bt"], w.held_edges)

        row[f"{arm}_lie_auroc"] = float(l_auc)
        row[f"{arm}_held_edge_acc"] = float(held_acc)
        row[f"{arm}_n_mult"] = float(res["n_mult"])
        row[f"{arm}_max_add_lam"] = float(res["max_add_lam"])
        for k, v in sieve.items():
            row[f"{arm}_{k}"] = float(v)
        if arm == "closed_loop_wave_clr":
            arrays[f"g2_{seed}_closed_r_wave"] = r_wave
            arrays[f"g2_{seed}_closed_K_edge"] = k_vec
        elif arm == "open_loop_no_backaction_clr":
            arrays[f"g2_{seed}_open_r_wave"] = r_wave

    return row, arrays


def _run_gate3_worker(seed: int) -> Tuple[Dict[str, Any], Dict[str, np.ndarray]]:
    w = make_unordered_log_cavity_world(seed, d_max=53)
    params = LogDirichletCavityParams()
    row: Dict[str, Any] = {"seed": int(seed), "lam0": float(w.lam0), "omega_true": float(w.omega_true)}

    carrier_cache: Dict[str, Tuple[float, np.ndarray]] = {}
    for cm in ("clr", "simple", "rational"):
        carrier_cache[cm] = lock_carrier_wave(w.train_pulses, mode=cm, params=params)

    w_clr, kc_clr = carrier_cache["clr"]
    row["carrier_rel_err"] = float(abs(w_clr - w.omega_true) / w.omega_true)

    k_log_clr, psi_max = evolve_log_dirichlet_cavity(w.tubes, w.train_pulses, kc_clr, w_clr, "clr", True, None, params)
    row["log_dirichlet_clr_max_psi_abs"] = float(psi_max)
    k_no_mb, _ = evolve_log_dirichlet_cavity(w.tubes, w.train_pulses, kc_clr, w_clr, "clr", False, None, params)
    k_frz, _ = evolve_log_dirichlet_cavity(w.tubes, w.train_pulses, kc_clr, w_clr, "frozen", True, None, params)

    w_sim, kc_sim = carrier_cache["simple"]
    k_spos, _ = evolve_log_dirichlet_cavity(w.tubes, w.train_pulses, kc_sim, w_sim, "simple_pos", True, None, params)
    k_sac, _ = evolve_log_dirichlet_cavity(w.tubes, w.train_pulses, kc_sim, w_sim, "simple_ac", True, None, params)

    w_rat, kc_rat = carrier_cache["rational"]
    k_rat, _ = evolve_log_dirichlet_cavity(w.tubes, w.train_pulses, kc_rat, w_rat, "rational", True, None, params)

    k_spat_shuf = evolve_spatial_cascade_baseline(w.tubes, w.train_pulses, kc_clr, w_clr, pre_sort_oracle=False, params=params)
    k_spat_sort = evolve_spatial_cascade_baseline(w.tubes, w.train_pulses, kc_clr, w_clr, pre_sort_oracle=True, params=params)

    arm_outputs = (
        ("log_dirichlet_clr", w_clr, k_log_clr),
        ("shuffled_spatial_waveguide_clr", w_clr, k_spat_shuf),
        ("sorted_spatial_waveguide_clr", w_clr, k_spat_sort),
        ("no_multibounce_log_clr", w_clr, k_no_mb),
        ("log_simple_leaky_pos", w_sim, k_spos),
        ("log_frozen_uniform", w_clr, k_frz),
        ("log_simple_leaky_ac", w_sim, k_sac),
        ("log_rational_pade", w_rat, k_rat),
    )
    for name, w_est, kv in arm_outputs:
        ev = eval_unordered_euler_readout(
            w.tubes, kv, w_est, w.is_prime_tube, w.d_max,
            w.prime_pulses, w.smooth_comp_pulses, w.hard_smooth_pulses,
            w.rough_horizon_pulses, w.high_prime_pulses, params=params,
        )
        for k, v in ev.items():
            row[f"{name}_{k}"] = float(v)

    return row, {
        f"g3_{seed}_log_clr_K": k_log_clr,
        f"g3_{seed}_spat_shuf_K": k_spat_shuf,
    }


def _run_gate4_worker(seed: int) -> Tuple[Dict[str, Any], Dict[str, np.ndarray]]:
    w = make_unordered_medium_shift_world(seed, d_max=45)
    params = LogDirichletCavityParams()
    row: Dict[str, Any] = {"seed": int(seed), "lam1": float(w.lam1), "lam2": float(w.lam2)}

    w1_clr, kc1_clr = lock_carrier_wave(w.ep1_pulses, mode="clr", params=params)
    w2_clr, kc2_clr = lock_carrier_wave(w.ep2_pulses, mode="clr", params=params)

    # Epoch-1 settled unordered logarithmic Dirichlet cavity
    k_ep1_sh, _ = evolve_log_dirichlet_cavity(
        w.tubes, w.ep1_pulses, kc1_clr, w1_clr, mode="clr", multibounce=True,
        params=params, steps_override=params.steps_shift_ep1,
    )
    ap_ep1 = 1.0 - np.exp(-params.alpha_abs * np.maximum(k_ep1_sh, 0.0))
    ep1_isp = np.array([
        bool(1.95 <= L / w.lam1 <= w.d_max + 0.05 and abs(L / w.lam1 - round(L / w.lam1)) < 0.005 and int(round(L / w.lam1)) in (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43))
        for L in w.tubes
    ], dtype=bool)
    row["ep1_ap_purity"] = float(np.sum(ap_ep1[ep1_isp]) / max(float(np.sum(ap_ep1)), 1e-30))

    k_ep2_sh, _ = evolve_log_dirichlet_cavity(
        w.tubes, w.ep2_pulses, kc2_clr, w2_clr, mode="clr", multibounce=True,
        k_init=k_ep1_sh, params=params, steps_override=params.steps_shift_ep2,
    )

    k_ep1_un, _ = evolve_log_dirichlet_cavity(
        w.tubes, w.ep1_pulses, kc1_clr, w1_clr, mode="clr_unshifted", multibounce=True,
        params=params, steps_override=params.steps_shift_ep1,
    )
    k_ep2_un, _ = evolve_log_dirichlet_cavity(
        w.tubes, w.ep2_pulses, kc2_clr, w2_clr, mode="clr_unshifted", multibounce=True,
        k_init=k_ep1_un, params=params, steps_override=params.steps_shift_ep2,
    )

    # R-J6 spatial cascade on the exact same unordered medium-shift resonator cloud with matched dt & physical horizons
    k_ep1_spat = evolve_spatial_cascade_baseline(
        w.tubes, w.ep1_pulses, kc1_clr, w1_clr, pre_sort_oracle=False, params=params,
        dt_override=params.dt_cav, steps_override=params.steps_shift_ep1,
    )
    k_ep2_spat = evolve_spatial_cascade_baseline(
        w.tubes, w.ep2_pulses, kc2_clr, w2_clr, pre_sort_oracle=False, k_init=k_ep1_spat, params=params,
        dt_override=params.dt_cav, steps_override=params.steps_shift_ep2,
    )

    w1_sim, kc1_sim = lock_carrier_wave(w.ep1_pulses, mode="simple", params=params)
    w2_sim, kc2_sim = lock_carrier_wave(w.ep2_pulses, mode="simple", params=params)
    k_ep1_sp, _ = evolve_log_dirichlet_cavity(
        w.tubes, w.ep1_pulses, kc1_sim, w1_sim, mode="simple_pos", multibounce=True,
        params=params, steps_override=params.steps_shift_ep1,
    )
    k_ep2_sp, _ = evolve_log_dirichlet_cavity(
        w.tubes, w.ep2_pulses, kc2_sim, w2_sim, mode="simple_pos", multibounce=True,
        k_init=k_ep1_sp, params=params, steps_override=params.steps_shift_ep2,
    )

    arm_outputs = (
        ("log_dirichlet_clr", w2_clr, k_ep2_sh),
        ("log_dirichlet_unshifted_clr", w2_clr, k_ep2_un),
        ("frozen_after_epoch1", w1_clr, k_ep1_sh),
        ("shuffled_spatial_shift_clr", w2_clr, k_ep2_spat),
        ("online_log_simple_pos", w2_sim, k_ep2_sp),
    )
    for name, w_used, kv in arm_outputs:
        ev = eval_unordered_euler_readout(
            w.tubes, kv, w_used, w.is_ep2_prime, w.d_max,
            w.prime_pulses, w.smooth_comp_pulses, w.hard_smooth_pulses, params=params,
        )
        row[f"{name}_ep2_ap_purity"] = float(ev["ap_purity"])
        row[f"{name}_ep2_basis_f1"] = float(ev["basis_f1"])
        row[f"{name}_ep2_euler_smooth_auroc"] = float(ev["euler_4d_smooth_auroc"])
        row[f"{name}_ep2_euler_hard_auroc"] = float(ev["euler_4d_hard_auroc"])

    return row, {
        f"g4_{seed}_shifted_K": k_ep2_sh,
        f"g4_{seed}_unshifted_K": k_ep2_un,
    }


def _pack_deterministic_npz(arrays: Dict[str, np.ndarray]) -> bytes:
    buf = io.BytesIO()
    sorted_arrays = {k: arrays[k] for k in sorted(arrays.keys())}
    np.savez(buf, **sorted_arrays)
    return buf.getvalue()


def execute_experiment(
    workers: int = 8,
    smoke: bool = False,
) -> Tuple[Dict[str, Any], Dict[str, Any], Dict[str, Any], bytes]:
    assert_disjoint_splits()
    per_file_sha, bundle_sha = compute_bundle_digests()
    git_head, git_clean = _git_status()

    # Strictly preserve sealed 1400xxx confirmatory worlds unopened during --smoke!
    analytic_seed = DEV_SEEDS[0] if smoke else GATE1_ANALYTIC_SEED
    g1_wc_seeds = DEV_SEEDS[1:2] if smoke else GATE1_WAVE_CRYSTAL_SEEDS
    g1_ld_seeds = DEV_SEEDS[2:3] if smoke else GATE1_LOG_CAVITY_SEEDS
    g2_seeds = DEV_SEEDS[:8] if smoke else GATE2_MANYBODY_SEEDS
    g3_seeds = DEV_SEEDS[8:16] if smoke else GATE3_UNORDERED_CAVITY_SEEDS
    g4_seeds = DEV_SEEDS[16:24] if smoke else GATE4_EULER_SHIFT_SEEDS

    first_laws = verify_first_laws(analytic_seed)

    if workers > 1:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            g1_wc = list(ex.map(_run_gate1_wc_worker, g1_wc_seeds))
            g1_ld = list(ex.map(_run_gate1_ld_worker, g1_ld_seeds))
            g2_out = list(ex.map(_run_gate2_worker, g2_seeds))
            g3_out = list(ex.map(_run_gate3_worker, g3_seeds))
            g4_out = list(ex.map(_run_gate4_worker, g4_seeds))
    else:
        g1_wc = [_run_gate1_wc_worker(s) for s in g1_wc_seeds]
        g1_ld = [_run_gate1_ld_worker(s) for s in g1_ld_seeds]
        g2_out = [_run_gate2_worker(s) for s in g2_seeds]
        g3_out = [_run_gate3_worker(s) for s in g3_seeds]
        g4_out = [_run_gate4_worker(s) for s in g4_seeds]

    g1_wc.sort(key=lambda r: r["seed"])
    g1_ld.sort(key=lambda r: r["seed"])
    g2_out.sort(key=lambda t: t[0]["seed"])
    g3_out.sort(key=lambda t: t[0]["seed"])
    g4_out.sort(key=lambda t: t[0]["seed"])

    g2_rows = [t[0] for t in g2_out]
    g3_rows = [t[0] for t in g3_out]
    g4_rows = [t[0] for t in g4_out]

    all_arrays: Dict[str, np.ndarray] = {}
    for seq in (g2_out, g3_out, g4_out):
        for _, arr_d in seq:
            all_arrays.update(arr_d)
    npz_bytes = _pack_deterministic_npz(all_arrays)

    gate1_raw = {
        "first_laws": first_laws,
        "wave_crystal_ode": g1_wc,
        "log_dirichlet_ode": g1_ld,
    }
    raw_bundle = {
        "gate1": gate1_raw,
        "gate2": g2_rows,
        "gate3": g3_rows,
        "gate4": g4_rows,
    }
    verdict_part, summary_part = evaluate_all_gates(raw_bundle)

    verdict_doc = {
        "experiment": "R-J7",
        "slug": "wave_crystal_log_sieve",
        "title": "Closed-Loop Wave-Crystal Co-Evolution & Logarithmic Dirichlet Scale-Wave Interference",
        "mode": "smoke" if smoke else "confirmatory",
        "git_head_at_run": git_head,
        "git_clean_at_run": git_clean,
        "pre_run_bundle_sha256": bundle_sha,
        "bundle_file_sha256": per_file_sha,
        "raw_arrays_npz_sha256": _sha256_bytes(npz_bytes),
        "verdict": verdict_part["overall_verdict"],
        **verdict_part,
        "summary": summary_part,
    }
    per_world_doc = {
        "gate2_closed_loop_wave_crystal": g2_rows,
        "gate3_unordered_log_dirichlet": g3_rows,
        "gate4_euler_medium_shift": g4_rows,
    }
    return verdict_doc, gate1_raw, per_world_doc, npz_bytes


def _encode_json(doc: Dict[str, Any]) -> bytes:
    return (json.dumps(doc, indent=2, sort_keys=True) + "\n").encode("utf-8")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--confirm", action="store_true", help="Execute full locked confirmatory batch (requires clean Git HEAD)")
    ap.add_argument("--verify-replay", action="store_true", help="Re-run confirmatory batch and verify bit-exact SHA-256 match against archived receipts")
    ap.add_argument("--smoke", action="store_true", help="Run DEV_SEEDS dry-run smoke test without writing results/")
    ap.add_argument("--print-bundle-sha", action="store_true", help="Print pre_run_bundle_sha256 and exit")
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    if args.print_bundle_sha:
        per_file, bundle_sha = compute_bundle_digests()
        print(json.dumps({"pre_run_bundle_sha256": bundle_sha, "files": per_file}, indent=2, sort_keys=True))
        return

    t0 = time.time()
    if args.smoke:
        verdict_doc, _, _, _ = execute_experiment(workers=args.workers, smoke=True)
        for gname, gres in verdict_doc["gates"].items():
            failed = [k for k, ok in gres["checks"].items() if not ok]
            print(f"  {gname}: pass={gres['pass']} failed_checks={failed}")
        print(
            f"[SMOKE] checks={verdict_doc['checks_passed']}/{verdict_doc['checks_total']} "
            f"gates={verdict_doc['gates_passed']}/{verdict_doc['gates_total']} "
            f"elapsed={time.time() - t0:.1f}s"
        )
        return

    if not (args.confirm or args.verify_replay):
        raise SystemExit("Specify one of --confirm, --verify-replay, --smoke, or --print-bundle-sha")

    git_head, git_clean = _git_status()
    if args.confirm and not git_clean:
        raise RuntimeError("Refusing --confirm on dirty Git working tree; commit clean PIN first!")

    verdict_doc, gate1_raw, per_world_doc, npz_bytes = execute_experiment(workers=args.workers, smoke=False)

    if args.verify_replay:
        archived_verdict = json.loads((RESULTS_DIR / "verdict.json").read_text())
        verdict_cmp = dict(verdict_doc)
        verdict_cmp["git_head_at_run"] = archived_verdict["git_head_at_run"]
        verdict_cmp["git_clean_at_run"] = archived_verdict["git_clean_at_run"]
        expected = {
            "verdict.json": _sha256_bytes(_encode_json(verdict_cmp)),
            "gate1_audit.json": _sha256_bytes(_encode_json(gate1_raw)),
            "per_world.json": _sha256_bytes(_encode_json(per_world_doc)),
            "raw_arrays.npz": _sha256_bytes(npz_bytes),
        }
        for fname, exp_sha in expected.items():
            act_sha = _sha256_file(RESULTS_DIR / fname)
            if act_sha != exp_sha:
                raise RuntimeError(f"Replay SHA-256 mismatch on {fname}: {act_sha} != {exp_sha}")
        if archived_verdict["pre_run_bundle_sha256"] != verdict_doc["pre_run_bundle_sha256"]:
            raise RuntimeError("Locked bundle SHA-256 drifted since confirmatory run!")
        print(
            f"[REPLAY VERIFIED BIT-EXACT] 4/4 archive artifacts match SHA-256 "
            f"(bundle={verdict_doc['pre_run_bundle_sha256'][:16]}..., elapsed={time.time() - t0:.1f}s)"
        )
        return

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    files_to_write = {
        "verdict.json": _encode_json(verdict_doc),
        "gate1_audit.json": _encode_json(gate1_raw),
        "per_world.json": _encode_json(per_world_doc),
        "raw_arrays.npz": npz_bytes,
    }
    manifest_lines: List[str] = []
    for fname in ("verdict.json", "gate1_audit.json", "per_world.json", "raw_arrays.npz"):
        payload = files_to_write[fname]
        (RESULTS_DIR / fname).write_bytes(payload)
        manifest_lines.append(f"{_sha256_bytes(payload)}  {fname}")
    (RESULTS_DIR / "receipts.sha256").write_text("\n".join(manifest_lines) + "\n")
    print(
        f"[CONFIRMATORY COMPLETE] verdict={verdict_doc['verdict']} "
        f"({verdict_doc['gates_passed']}/{verdict_doc['gates_total']} gates, "
        f"{verdict_doc['checks_passed']}/{verdict_doc['checks_total']} checks, "
        f"elapsed={time.time() - t0:.1f}s)"
    )


if __name__ == "__main__":
    main()
