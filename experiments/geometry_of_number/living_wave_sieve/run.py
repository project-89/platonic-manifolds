"""Confirmatory runner and bit-exact deterministic replay verifier for Experiment R-J6 (living_wave_sieve)."""
from __future__ import annotations

import os
# Pin single-threaded BLAS BEFORE importing NumPy/SciPy for bit-exact deterministic replay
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

from experiments.geometry_of_number.living_wave_sieve.physics import (
    ManyBodyConformalParams,
    WaveguideSieveParams,
    audit_manybody_autonomous_and_rk2,
    audit_waveguide_ode,
    eval_symplectic_sieve_on_ruler,
    eval_waveguide_readout,
    evolve_waveguide_irises,
    lock_carrier_wave,
    settle_manybody_arm,
    solve_schur_hookean_collective_mode,
    verify_first_laws,
)
from experiments.geometry_of_number.living_wave_sieve.score import evaluate_all_gates
from experiments.geometry_of_number.living_wave_sieve.worlds import (
    DEV_SEEDS,
    GATE1_ANALYTIC_SEED,
    GATE1_CONFORMAL_SEEDS,
    GATE1_WAVEGUIDE_SEEDS,
    GATE2_MANYBODY_SEEDS,
    GATE3_WAVEGUIDE_SEEDS,
    GATE4_SHIFT_SEEDS,
    assert_disjoint_splits,
    make_manybody_anonymous_world,
    make_medium_shift_world,
    make_waveguide_device_world,
)

RESULTS_DIR = REPO_ROOT / "results" / "geometry_of_number" / "living_wave_sieve"

BUNDLE_FILES: Tuple[str, ...] = (
    "experiments/geometry_of_number/living_wave_sieve/PROTOCOL.md",
    "experiments/geometry_of_number/living_wave_sieve/REPLAY.md",
    "experiments/geometry_of_number/living_wave_sieve/__init__.py",
    "experiments/geometry_of_number/living_wave_sieve/worlds.py",
    "experiments/geometry_of_number/living_wave_sieve/physics.py",
    "experiments/geometry_of_number/living_wave_sieve/score.py",
    "experiments/geometry_of_number/living_wave_sieve/run.py",
    "experiments/geometry_of_number/living_wave_sieve/test_living_wave_sieve.py",
    "experiments/geometry_of_number/living_wave_sieve_proof/LivingWaveSieve.lean",
    "experiments/geometry_of_number/living_wave_sieve_proof/README.md",
    "experiments/geometry_of_number/living_wave_sieve_proof/check.py",
    "experiments/geometry_of_number/living_wave_sieve_proof/receipt.json",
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
    digest = hashlib.sha256(f"RJ6:{gate}:{seed}:{tag}".encode("utf-8")).digest()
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


def _run_gate1_conformal_worker(seed: int) -> Dict[str, Any]:
    w = make_manybody_anonymous_world(seed, W=56, frac_lie=0.25, holdout_frac=0.06)
    res = audit_manybody_autonomous_and_rk2(w.W, w.M_op, w.obs_edges, _sub_seed(seed, "G1C", "audit"), ManyBodyConformalParams())
    res["seed"] = int(seed)
    return res


def _run_gate1_waveguide_worker(seed: int) -> Dict[str, Any]:
    w = make_waveguide_device_world(seed, d_max=53)
    res = audit_waveguide_ode(w.tubes, w.train_pulses, w.omega_true, WaveguideSieveParams())
    res["seed"] = int(seed)
    return res


def _run_gate2_worker(seed: int) -> Tuple[Dict[str, Any], Dict[str, np.ndarray]]:
    w = make_manybody_anonymous_world(seed, W=56, frac_lie=0.25, holdout_frac=0.06)
    params = ManyBodyConformalParams()
    row: Dict[str, Any] = {"seed": int(seed), "W": int(w.W), "E_obs": int(len(w.obs_edges)), "E_held": int(len(w.held_edges))}
    arrays: Dict[str, np.ndarray] = {}

    # Shared deterministic ODE seed per world across all ODE arms so initialization is identical!
    ode_seed = _sub_seed(seed, "G2", "ode_init")
    settled_clr: Dict[str, np.ndarray] = {}
    for arm in ("living_clr", "frozen_k", "simple_leaky_pos", "simple_leaky_ac", "huber_flow", "irls_aff"):
        res = settle_manybody_arm(w.W, w.M_op, w.obs_edges, arm, ode_seed, params)
        k_vec = res["K"]
        r_all = solve_schur_hookean_collective_mode(w.W, w.M_op, w.obs_edges, res["x"], res["lam"], k_vec, n_iter=400)
        sieve = eval_symplectic_sieve_on_ruler(r_all, w.perm, w.true_int, gamma=params.gamma_sieve)
        l_auc = 0.5 if arm == "frozen_k" else _auroc_pos_neg(k_vec[~w.is_lie], k_vec[w.is_lie])
        held_acc = _eval_held_edges(res["x"], res["lam"], res["bt"], w.held_edges)

        row[f"{arm}_lie_auroc"] = float(l_auc)
        row[f"{arm}_held_edge_acc"] = float(held_acc)
        for k, v in sieve.items():
            row[f"{arm}_{k}"] = float(v)
        if arm == "living_clr":
            settled_clr = res
            arrays[f"g2_{seed}_living_r"] = r_all
            arrays[f"g2_{seed}_living_K"] = k_vec

    # Causal bond-permutation fork: same settled x & lam, permuted K across edges!
    rng_scr = np.random.default_rng(_sub_seed(seed, "G2", "scramble_k"))
    k_scram = rng_scr.permutation(settled_clr["K"])
    r_scram = solve_schur_hookean_collective_mode(w.W, w.M_op, w.obs_edges, settled_clr["x"], settled_clr["lam"], k_scram, n_iter=400)
    sieve_scr = eval_symplectic_sieve_on_ruler(r_scram, w.perm, w.true_int, gamma=params.gamma_sieve)
    row["scrambled_k_lie_auroc"] = float(_auroc_pos_neg(k_scram[~w.is_lie], k_scram[w.is_lie]))
    row["scrambled_k_held_edge_acc"] = float(row["living_clr_held_edge_acc"])
    for k, v in sieve_scr.items():
        row[f"scrambled_k_{k}"] = float(v)

    return row, arrays


def _run_gate3_worker(seed: int) -> Tuple[Dict[str, Any], Dict[str, np.ndarray]]:
    w = make_waveguide_device_world(seed, d_max=53)
    params = WaveguideSieveParams()
    row: Dict[str, Any] = {"seed": int(seed), "lam0": float(w.lam0), "omega_true": float(w.omega_true)}

    carrier_cache: Dict[str, Tuple[float, np.ndarray]] = {}
    for cm in ("clr", "simple", "fft", "rational"):
        carrier_cache[cm] = lock_carrier_wave(w.train_pulses, mode=cm, params=params)

    arm_specs = (
        ("living_clr", "clr", "clr", True),
        ("no_cascade_clr", "clr", "clr", False),
        ("frozen_uniform", "clr", "frozen", True),
        ("simple_leaky_pos", "simple", "simple_pos", True),
        ("simple_leaky_ac", "simple", "simple_ac", True),
        ("fft_plus_simple_pos", "fft", "simple_pos", True),
        ("rational_pade_twin", "rational", "rational", True),
    )
    k_living: np.ndarray = np.empty(0, dtype=np.float64)
    for name, car_m, cav_m, casc in arm_specs:
        w_est, kc = carrier_cache[car_m]
        kv = evolve_waveguide_irises(w.tubes, w.train_pulses, kc, w_est, mode=cav_m, cascade=casc, params=params)
        if name == "living_clr":
            k_living = kv.copy()
        ev = eval_waveguide_readout(
            w.tubes, kv, w.is_prime_tube, w.tube_int_label,
            w.prime_pulses, w.chard_pulses, w.cgen_pulses, w.cgen_ints, w.d_max, params=params,
        )
        row[f"{name}_carrier_rel_err"] = float(abs(w_est - w.omega_true) / w.omega_true)
        for k, v in ev.items():
            row[f"{name}_{k}"] = float(v)

    rng_scr = np.random.default_rng(_sub_seed(seed, "G3", "scramble_irises"))
    k_scr = rng_scr.permutation(k_living)
    ev_scr = eval_waveguide_readout(
        w.tubes, k_scr, w.is_prime_tube, w.tube_int_label,
        w.prime_pulses, w.chard_pulses, w.cgen_pulses, w.cgen_ints, w.d_max, params=params,
    )
    row["scrambled_irises_carrier_rel_err"] = float(row["living_clr_carrier_rel_err"])
    for k, v in ev_scr.items():
        row[f"scrambled_irises_{k}"] = float(v)

    return row, {f"g3_{seed}_living_K": k_living}


def _run_gate4_worker(seed: int) -> Tuple[Dict[str, Any], Dict[str, np.ndarray]]:
    w = make_medium_shift_world(seed, d_max=45)
    params = WaveguideSieveParams()
    row: Dict[str, Any] = {"seed": int(seed), "lam1": float(w.lam1), "lam2": float(w.lam2)}

    w1_clr, kc1_clr = lock_carrier_wave(w.ep1_pulses, mode="clr", params=params)
    w2_clr, kc2_clr = lock_carrier_wave(w.ep2_pulses, mode="clr", params=params)

    k_ep1_sh = evolve_waveguide_irises(
        w.tubes, w.ep1_pulses, kc1_clr, w1_clr, mode="clr", cascade=True, params=params,
        steps_override=params.steps_shift_ep1,
    )
    k_ep2_sh = evolve_waveguide_irises(
        w.tubes, w.ep2_pulses, kc2_clr, w2_clr, mode="clr", cascade=True, k_init=k_ep1_sh, params=params,
        steps_override=params.steps_shift_ep2,
    )

    k_ep1_un = evolve_waveguide_irises(
        w.tubes, w.ep1_pulses, kc1_clr, w1_clr, mode="clr_unshifted", cascade=True, params=params,
        steps_override=params.steps_shift_ep1,
    )
    k_ep2_un = evolve_waveguide_irises(
        w.tubes, w.ep2_pulses, kc2_clr, w2_clr, mode="clr_unshifted", cascade=True, k_init=k_ep1_un, params=params,
        steps_override=params.steps_shift_ep2,
    )

    p_pooled = np.concatenate([w.ep1_pulses, w.ep2_pulses])
    w_pool, kc_pool = lock_carrier_wave(p_pooled, mode="fft", params=params)
    k_pool_fft = evolve_waveguide_irises(
        w.tubes, p_pooled, kc_pool, w_pool, mode="simple_pos", cascade=True, params=params,
        steps_override=params.steps_shift_ep1 + params.steps_shift_ep2,
    )

    w1_sim, kc1_sim = lock_carrier_wave(w.ep1_pulses, mode="simple", params=params)
    w2_sim, kc2_sim = lock_carrier_wave(w.ep2_pulses, mode="simple", params=params)
    k_ep1_sp = evolve_waveguide_irises(
        w.tubes, w.ep1_pulses, kc1_sim, w1_sim, mode="simple_pos", cascade=True, params=params,
        steps_override=params.steps_shift_ep1,
    )
    k_ep2_sp = evolve_waveguide_irises(
        w.tubes, w.ep2_pulses, kc2_sim, w2_sim, mode="simple_pos", cascade=True, k_init=k_ep1_sp, params=params,
        steps_override=params.steps_shift_ep2,
    )

    k_ep1_sa = evolve_waveguide_irises(
        w.tubes, w.ep1_pulses, kc1_sim, w1_sim, mode="simple_ac", cascade=True, params=params,
        steps_override=params.steps_shift_ep1,
    )
    k_ep2_sa = evolve_waveguide_irises(
        w.tubes, w.ep2_pulses, kc2_sim, w2_sim, mode="simple_ac", cascade=True, k_init=k_ep1_sa, params=params,
        steps_override=params.steps_shift_ep2,
    )

    arm_outputs = (
        ("living_clr_shifted", w2_clr, k_ep2_sh),
        ("living_clr_unshifted", w2_clr, k_ep2_un),
        ("frozen_after_epoch1", w1_clr, k_ep1_sh),
        ("batch_fft_pooled", w_pool, k_pool_fft),
        ("online_simple_pos", w2_sim, k_ep2_sp),
        ("online_simple_ac", w2_sim, k_ep2_sa),
    )
    for name, w_used, kv in arm_outputs:
        ev = eval_waveguide_readout(
            w.tubes, kv, w.is_ep2_prime, w.ep2_int_label,
            w.prime_pulses, w.chard_pulses, w.cgen_pulses, w.cgen_ints, w.d_max, params=params,
        )
        row[f"{name}_carrier_rel_err"] = float(abs(w_used - w.omega2_true) / w.omega2_true)
        for k, v in ev.items():
            row[f"{name}_{k}"] = float(v)

    return row, {f"g4_{seed}_shifted_K": k_ep2_sh, f"g4_{seed}_unshifted_K": k_ep2_un}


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

    # Strictly preserve sealed 1300xxx confirmatory worlds unopened during --smoke!
    analytic_seed = DEV_SEEDS[0] if smoke else GATE1_ANALYTIC_SEED
    g1_conf_seeds = DEV_SEEDS[:1] if smoke else GATE1_CONFORMAL_SEEDS
    g1_wave_seeds = DEV_SEEDS[2:3] if smoke else GATE1_WAVEGUIDE_SEEDS
    g2_seeds = DEV_SEEDS[:2] if smoke else GATE2_MANYBODY_SEEDS
    g3_seeds = DEV_SEEDS[4:6] if smoke else GATE3_WAVEGUIDE_SEEDS
    g4_seeds = DEV_SEEDS[6:8] if smoke else GATE4_SHIFT_SEEDS

    first_laws = verify_first_laws(analytic_seed)

    if workers > 1:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            g1_conf = list(ex.map(_run_gate1_conformal_worker, g1_conf_seeds))
            g1_wave = list(ex.map(_run_gate1_waveguide_worker, g1_wave_seeds))
            g2_out = list(ex.map(_run_gate2_worker, g2_seeds))
            g3_out = list(ex.map(_run_gate3_worker, g3_seeds))
            g4_out = list(ex.map(_run_gate4_worker, g4_seeds))
    else:
        g1_conf = [_run_gate1_conformal_worker(s) for s in g1_conf_seeds]
        g1_wave = [_run_gate1_waveguide_worker(s) for s in g1_wave_seeds]
        g2_out = [_run_gate2_worker(s) for s in g2_seeds]
        g3_out = [_run_gate3_worker(s) for s in g3_seeds]
        g4_out = [_run_gate4_worker(s) for s in g4_seeds]

    g1_conf.sort(key=lambda r: r["seed"])
    g1_wave.sort(key=lambda r: r["seed"])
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
        "conformal_ode": g1_conf,
        "waveguide_ode": g1_wave,
    }
    eval_res = evaluate_all_gates(gate1_raw, g2_rows, g3_rows, g4_rows)

    verdict_doc = {
        "experiment": "R-J6",
        "slug": "living_wave_sieve",
        "title": "The Living Harmonic Wave Sieve: Subharmonic Prime Isolation, Symplectic Wave Resonance, and Waveguide Cascade Extinction",
        "mode": "smoke" if smoke else "confirmatory",
        "git_head_at_run": git_head,
        "git_clean_at_run": git_clean,
        "pre_run_bundle_sha256": bundle_sha,
        "bundle_file_sha256": per_file_sha,
        "raw_arrays_npz_sha256": _sha256_bytes(npz_bytes),
        **eval_res,
    }
    per_world_doc = {
        "gate2_manybody": g2_rows,
        "gate3_waveguide": g3_rows,
        "gate4_medium_shift": g4_rows,
    }
    return verdict_doc, gate1_raw, per_world_doc, npz_bytes


def _encode_json(doc: Dict[str, Any]) -> bytes:
    return (json.dumps(doc, indent=2, sort_keys=True) + "\n").encode("utf-8")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--confirm", action="store_true", help="Execute full locked confirmatory batch (requires clean Git HEAD)")
    ap.add_argument("--verify-replay", action="store_true", help="Re-run confirmatory batch and verify bit-exact SHA-256 match against archived receipts")
    ap.add_argument("--smoke", action="store_true", help="Run 2-seed dry-run smoke test without writing results/")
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
        # Preserve original PIN commit metadata when replaying from ARCHIVE/DOCS commits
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
