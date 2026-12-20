"""Parallel runner for the One-Wave Bridge Exploratory Pilot (PRELIMINARY / EXPLORATORY).

Tests two regimes strictly on disjoint dev seeds (890001..890032):
  - Regime A (R-X14 Adelic world, K_sh tie severed):
      decoupled vs hand_wired_rx14 vs one_wave_bridge vs shuffled_wave
  - Regime B (Zero Shared Clues world: independent open-line clues & independent
      modular Z_30 clues with wraparound, zero shared edges):
      decoupled vs one_wave_bridge vs shuffled_wave

Preserves all per-world raw metrics and summary JSON cleanly under
results/geometry_of_number/one_wave_bridge_pilot/.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import math
import os
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Tuple
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from experiments.geometry_of_number.one_wave_bridge_pilot.pilot_one_wave_bridge import (
    OneWaveParams,
    run_one_wave_crystal,
    skew_eigh_batch,
    verify_frechet_gradients,
)
from experiments.geometry_of_number.prime_ladder_phase.physics import (
    AdelicEqParams,
    run_adelic_crystal,
)
from experiments.geometry_of_number.prime_ladder_phase.worlds import (
    AdelicWorld,
    _plant_lies,
    make_adelic_world,
)

# Strictly disjoint from R-X11..R-X15 (which use 400xxx..800xxx ranges)
PILOT_SEEDS_A: Tuple[int, ...] = tuple(range(890001, 890017))
PILOT_SEEDS_B: Tuple[int, ...] = tuple(range(890101, 890117))


def make_disjoint_clues_world(
    seed: int,
    W: int = 30,
    frac_lie_ar: float = 0.35,
    frac_lie_fi: float = 0.25,
    holdout_frac: float = 0.15,
) -> Dict[str, Any]:
    """Regime B: ZERO shared clue cards between open line and modular clock!
    - Open line Aff+(R): (+1, +2, +3, *2, *3, *5) on {1..W}, independent holdout & independent frac_lie_ar lies.
    - Compact clock SO(8): (+1, +2, +3, *7, *11) MOD W (with wraparound!), independent holdout & independent frac_lie_fi lies.
    Only the anonymous symbol IDs perm[0..W-1] are shared — zero shared edge IDs!
    """
    rng = np.random.default_rng(seed)
    perm = rng.permutation(W).astype(np.int64)

    # Open-line ground-truth edges (NO wraparound)
    ar_true: List[Tuple[int, int, int]] = []
    for o, a in enumerate((1, 2, 3)):
        for n in range(1, W - a + 1):
            ar_true.append((int(perm[n - 1]), int(perm[n + a - 1]), o))
    for k, p in enumerate((2, 3, 5)):
        for n in range(1, W // p + 1):
            ar_true.append((int(perm[n - 1]), int(perm[p * n - 1]), 3 + k))

    # Modular Z_W ground-truth edges (WITH wraparound, independent!)
    fi_true: List[Tuple[int, int, int]] = []
    for o, a in enumerate((1, 2, 3)):
        for n in range(1, W + 1):
            m = ((n - 1 + a) % W) + 1
            fi_true.append((int(perm[n - 1]), int(perm[m - 1]), o))
    for k, p in enumerate((7, 11)):
        for n in range(1, W + 1):
            m = ((p * n - 1) % W) + 1
            fi_true.append((int(perm[n - 1]), int(perm[m - 1]), 3 + k))

    def _split_corrupt(el: List[Tuple[int, int, int]], ops: Tuple[int, ...], frac_lie: float):
        obs_t: List[Tuple[int, int, int]] = []
        held_t: List[Tuple[int, int, int]] = []
        for o in ops:
            oe = [e for e in el if e[2] == o]
            idx = rng.permutation(len(oe))
            nh = max(1, int(round(len(oe) * holdout_frac))) if len(oe) >= 4 else 0
            for j, pos in enumerate(idx):
                if j < nh:
                    held_t.append(oe[int(pos)])
                else:
                    obs_t.append(oe[int(pos)])
        lies = _plant_lies(rng, obs_t, W, frac_lie)
        all_o = np.array(obs_t + lies, dtype=np.int64)
        mask = np.array([False] * len(obs_t) + [True] * len(lies), dtype=bool)
        order = rng.permutation(len(all_o))
        return all_o[order], mask[order], np.array(held_t, dtype=np.int64)

    ar_edges, ar_is_lie, ar_held = _split_corrupt(ar_true, (0, 1, 2, 3, 4, 5), frac_lie_ar)
    fi_edges, fi_is_lie, fi_held = _split_corrupt(fi_true, (0, 1, 2, 3, 4), frac_lie_fi)

    return {
        "seed": seed,
        "W": W,
        "perm": perm,
        "ar_edges": ar_edges,
        "ar_is_lie": ar_is_lie,
        "ar_held": ar_held,
        "fi_edges": fi_edges,
        "fi_is_lie": fi_is_lie,
        "fi_held": fi_held,
        "lam_targets": np.array([0.0, 0.0, 0.0, math.log(2.0), math.log(3.0), math.log(5.0)], dtype=np.float64),
    }


def _eval_wr(K: np.ndarray, is_lie: np.ndarray) -> float:
    m_true = float(np.mean(K[~is_lie]))
    m_lie = float(np.mean(K[is_lie]))
    return m_lie / max(1e-12, m_true)


def eval_crystal(
    W: int,
    perm: np.ndarray,
    ar_held: np.ndarray,
    fi_held: np.ndarray,
    lam_targets: np.ndarray,
    ar_is_lie: np.ndarray,
    fi_is_lie: np.ndarray,
    res: Dict[str, np.ndarray],
) -> Dict[str, Any]:
    x, lam, b = res["x"], res["lam"], res["b"]
    Q, R = res["Q"], res["R"]
    ar_ok = sum(
        1 for s, d, o in ar_held
        if int(np.argmin(np.abs(x - (math.exp(float(lam[int(o)])) * float(x[int(s)]) + float(b[int(o)]))))) == int(d)
    )
    u0s = [-float(b[k]) / (math.exp(float(lam[k])) - 1.0) for k in range(3, 6) if abs(math.exp(float(lam[k])) - 1.0) > 1e-2]
    u0 = float(np.median(u0s)) if u0s else 0.0
    step_b = float(b[0]) if abs(float(b[0])) > 1e-6 else 1.0
    n_hat = (x[perm] - u0) / step_b
    ord_ok = sum(1 for i in range(W) for j in range(i + 1, W) if n_hat[i] < n_hat[j]) / (W * (W - 1) // 2)
    fi_ok = sum(1 for s, d, o in fi_held if int(np.argmax(Q @ (R[int(o)] @ Q[int(s)]))) == int(d))
    fi_cos = float(np.mean([float(Q[int(d)] @ (R[int(o)] @ Q[int(s)])) for s, d, o in fi_held]))
    G = Q @ Q.T
    np.fill_diagonal(G, -2.0)
    lam_err = float(np.max(np.abs(lam - lam_targets)))

    out: Dict[str, Any] = {
        "arch_held": float(ar_ok / len(ar_held)),
        "ord": float(ord_ok),
        "lam_err": lam_err,
        "fin_held": float(fi_ok / len(fi_held)),
        "fin_cos": fi_cos,
        "max_cos": float(np.max(G)),
    }
    if "K_ar" in res and len(res["K_ar"]) == len(ar_is_lie):
        out["wr_ar"] = _eval_wr(res["K_ar"], ar_is_lie)
    if "K_fi" in res and len(res["K_fi"]) == len(fi_is_lie):
        out["wr_fi"] = _eval_wr(res["K_fi"], fi_is_lie)

    if "Omega" in res:
        evals1, V1 = skew_eigh_batch(res["Omega"][None, :, :])
        V = V1[0]
        ev = evals1[0]
        Vh = V.conj().T
        # Discovered positive eigen-angles of |step_b| * Omega (folded to [0, 180] deg)
        raw_angs = [abs(float(v) * step_b) * 180.0 / math.pi for v in ev if v > 0]
        folded_angs = sorted(min(a % 360.0, 360.0 - (a % 360.0)) for a in raw_angs)
        # Theoretical Z_30 primitive watch angles: {12, 84, 132, 156} deg
        target_angs = [12.0, 84.0, 132.0, 156.0]
        spec_err = float(np.mean([abs(a - t) for a, t in zip(folded_angs, target_angs)])) if len(folded_angs) == 4 else float("nan")

        # Leave-one-out zero-shot cross-place translation:
        #   x -> Q: from x_i and other (x_j, Q_j), predict Q_i = exp(x_i Omega) q_hat_{-i}
        #   Q -> x: from Q_i and other (x_j, Q_j), find x_k maximizing <Q_i, exp(x_k Omega) q_hat_{-i}>
        Qt = Q @ Vh.T
        U = (np.exp(-1j * x[:, None] * ev[None, :]) * Qt) @ V.T
        U = U.real
        q_sum = np.sum(U, axis=0)
        x2q_ok = 0
        q2x_ok = 0
        # Precompute exp(x_k Omega) applied to unit vectors efficiently
        ph_pos = np.exp(1j * x[:, None] * ev[None, :])  # (W, D)
        for i in range(W):
            qh = q_sum - U[i]
            qh /= max(1e-12, float(np.linalg.norm(qh)))
            qh_t = Vh @ qh  # (D,)
            # Wave trajectory at all candidate x_k: Psi[k] = exp(x_k Omega) qh
            Psi = (ph_pos * qh_t[None, :]) @ V.T
            Psi = Psi.real  # (W, D)
            if int(np.argmax(Q @ Psi[i])) == i:
                x2q_ok += 1
            if int(np.argmax(Psi @ Q[i])) == i:
                q2x_ok += 1

        out["mean_c_wave"] = float(res["mean_c_wave"])
        out["mean_K_wave"] = float(res["mean_K_wave"])
        out["min_dF_post"] = float(res["min_dF_post"]) if math.isfinite(res["min_dF_post"]) else None
        out["wave_angs_deg"] = [round(a, 2) for a in folded_angs]
        out["wave_spec_mae_deg"] = spec_err
        out["x2q_acc"] = float(x2q_ok / W)
        out["q2x_acc"] = float(q2x_ok / W)
    return out


def _worker_regime_a(args: Tuple[int, str, OneWaveParams]) -> Tuple[int, str, float, Dict[str, Any], Dict[str, np.ndarray]]:
    seed, arm, wp = args
    world = make_adelic_world(seed=seed, frac_lie=0.25)
    all_ar = np.concatenate([world.sh_edges, world.ar_edges], axis=0)
    all_fi = np.concatenate([world.sh_edges, world.fi_edges], axis=0)
    ar_held = np.concatenate([world.sh_held, world.ar_held], axis=0)
    fi_held = np.concatenate([world.sh_held, world.fi_held], axis=0)
    ar_lie = np.concatenate([world.sh_is_lie, world.ar_is_lie], axis=0)
    fi_lie = np.concatenate([world.sh_is_lie, world.fi_is_lie], axis=0)
    t0 = time.time()
    s_init = seed + 10000
    if arm == "hand_wired_rx14":
        res = run_adelic_crystal(
            world.W, world.sh_edges, world.ar_edges, world.fi_edges,
            wp.base, mode="live_adelic_eq", seed=s_init,
        )
    else:
        res = run_one_wave_crystal(
            world.W, all_ar, all_fi, wp, mode=arm, seed=s_init,
            record_audit=(arm == "one_wave_bridge" and seed == PILOT_SEEDS_A[0]),
        )
    m = eval_crystal(world.W, world.perm, ar_held, fi_held, world.lam_targets, ar_lie, fi_lie, res)
    arrs: Dict[str, np.ndarray] = {}
    if seed == PILOT_SEEDS_A[0] and arm in ("decoupled", "one_wave_bridge", "shuffled_wave"):
        for k in ("x", "y", "lam", "b", "Q", "R", "Omega", "K_wave"):
            if k in res:
                arrs[f"regA_s{seed}_{arm}_{k}"] = res[k]
        arrs[f"regA_s{seed}_perm"] = world.perm
    return seed, arm, time.time() - t0, m, arrs


def _worker_regime_b(args: Tuple[int, str, OneWaveParams, float]) -> Tuple[int, str, float, Dict[str, Any], Dict[str, np.ndarray]]:
    seed, arm, wp, frac_lie_ar = args
    w = make_disjoint_clues_world(seed=seed, frac_lie_ar=frac_lie_ar, frac_lie_fi=0.25)
    t0 = time.time()
    s_init = seed + 10000
    res = run_one_wave_crystal(
        w["W"], w["ar_edges"], w["fi_edges"], wp, mode=arm, seed=s_init,
        record_audit=(arm == "one_wave_bridge" and seed == PILOT_SEEDS_B[0]),
    )
    m = eval_crystal(
        w["W"], w["perm"], w["ar_held"], w["fi_held"], w["lam_targets"],
        w["ar_is_lie"], w["fi_is_lie"], res,
    )
    arrs: Dict[str, np.ndarray] = {}
    if seed == PILOT_SEEDS_B[0] and arm in ("decoupled", "one_wave_bridge", "shuffled_wave"):
        for k in ("x", "y", "lam", "b", "Q", "R", "Omega", "K_wave"):
            if k in res:
                arrs[f"regB_s{seed}_{arm}_{k}"] = res[k]
        arrs[f"regB_s{seed}_perm"] = w["perm"]
    return seed, arm, time.time() - t0, m, arrs


def _summarize_regime(rows: List[Tuple[int, str, float, Dict[str, Any], Dict[str, np.ndarray]]], arms: Tuple[str, ...]) -> Dict[str, Dict[str, float]]:
    out: Dict[str, Dict[str, float]] = {}
    for arm in arms:
        sub = [m for _, a, _, m, _ in rows if a == arm]
        keys = [k for k in sub[0].keys() if isinstance(sub[0][k], (int, float)) or any(isinstance(r.get(k), (int, float)) for r in sub)]
        arm_s: Dict[str, float] = {}
        for k in keys:
            vals = [float(r[k]) for r in sub if isinstance(r.get(k), (int, float)) and math.isfinite(float(r[k]))]
            if vals:
                arm_s[k] = float(np.mean(vals))
        arm_s["n"] = len(sub)
        out[arm] = arm_s
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-seeds", type=int, default=8)
    ap.add_argument("--frac-lie-b-ar", type=float, default=0.25)
    ap.add_argument("--workers", type=int, default=min(6, os.cpu_count() or 4))
    ap.add_argument("--w-scale", type=float, default=0.015)
    ap.add_argument("--eta-om-local-unit", type=float, default=4000.0)
    ap.add_argument("--eta-om-global", type=float, default=2.0)
    ap.add_argument("--ell-mult", type=float, default=0.95)
    ap.add_argument("--steps", type=int, default=8000)
    ap.add_argument("--r-batch", type=int, default=8)
    ap.add_argument("--out-tag", type=str, default="pilot_v5_final")
    args = ap.parse_args()

    errs = verify_frechet_gradients()
    assert max(errs.values()) < 1e-8, f"Gradient verification failed: {errs}"
    print(f"Frechet gradients verified: {errs}")

    wp = OneWaveParams(
        base=AdelicEqParams(steps=args.steps, R_batch=args.r_batch),
        w_scale=args.w_scale,
        eta_Om_local_unit=args.eta_om_local_unit,
        eta_Om_global=args.eta_om_global,
        ell_mult=args.ell_mult,
    )

    seeds_a = PILOT_SEEDS_A[: args.n_seeds]
    seeds_b = PILOT_SEEDS_B[: args.n_seeds]
    arms_a = ("decoupled", "hand_wired_rx14", "one_wave_bridge", "shuffled_wave")
    arms_b = ("decoupled", "one_wave_bridge", "shuffled_wave")

    jobs_a = [(s, a, wp) for s in seeds_a for a in arms_a]
    jobs_b = [(s, a, wp, args.frac_lie_b_ar) for s in seeds_b for a in arms_b]

    t0 = time.time()
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        rows_a = list(ex.map(_worker_regime_a, jobs_a))
        rows_b = list(ex.map(_worker_regime_b, jobs_b))
    wall = time.time() - t0

    sum_a = _summarize_regime(rows_a, arms_a)
    sum_b = _summarize_regime(rows_b, arms_b)

    print(f"\n=== COMPLETED {len(jobs_a)+len(jobs_b)} runs in {wall:.1f}s (n_seeds={args.n_seeds}) ===")
    print("\n--- REGIME A: R-X14 Adelic World (ZERO K_sh tie for one_wave_bridge) ---")
    for arm in arms_a:
        s = sum_a[arm]
        extra = ""
        if "mean_c_wave" in s:
            extra = (
                f" | c_wave={s['mean_c_wave']:.3f} K_wave={s['mean_K_wave']:.3f}"
                f" | x2q={s['x2q_acc']:.3f} q2x={s['q2x_acc']:.3f}"
                f" | spec_err={s['wave_spec_mae_deg']:.2f}deg"
            )
        print(
            f"  {arm:16s}: arch_held={s['arch_held']:.4f} ord={s['ord']:.4f}"
            f" lam_err={s['lam_err']:.4f} fin_held={s['fin_held']:.4f}{extra}"
        )

    print("\n--- REGIME B: ZERO Shared Clues World (independent open + modular Z_30) ---")
    for arm in arms_b:
        s = sum_b[arm]
        extra = ""
        if "mean_c_wave" in s:
            extra = (
                f" | c_wave={s['mean_c_wave']:.3f} K_wave={s['mean_K_wave']:.3f}"
                f" | x2q={s['x2q_acc']:.3f} q2x={s['q2x_acc']:.3f}"
                f" | spec_err={s['wave_spec_mae_deg']:.2f}deg"
            )
        print(
            f"  {arm:16s}: arch_held={s['arch_held']:.4f} ord={s['ord']:.4f}"
            f" lam_err={s['lam_err']:.4f} fin_held={s['fin_held']:.4f}{extra}"
        )

    print("\n--- Per-world detail (one_wave_bridge) ---")
    for tag, rows in (("Regime A", rows_a), ("Regime B", rows_b)):
        for seed, arm, dt, m, _ in rows:
            if arm == "one_wave_bridge":
                print(
                    f"  [{tag} s={seed}] arch={m['arch_held']:.3f} ord={m['ord']:.3f} lam={m['lam_err']:.4f} "
                    f"fin={m['fin_held']:.3f} c_w={m['mean_c_wave']:.3f} K_w={m['mean_K_wave']:.3f} "
                    f"x2q={m['x2q_acc']:.3f} q2x={m['q2x_acc']:.3f} "
                    f"angs={m['wave_angs_deg']} min_dF={m['min_dF_post']}"
                )

    out_dir = REPO_ROOT / "results" / "geometry_of_number" / "one_wave_bridge_pilot"
    out_dir.mkdir(parents=True, exist_ok=True)
    saved_arrs: Dict[str, np.ndarray] = {}
    for rows in (rows_a, rows_b):
        for _, _, _, _, arrs in rows:
            saved_arrs.update(arrs)
    if saved_arrs:
        np.savez(out_dir / f"{args.out_tag}_arrays.npz", **saved_arrs)

    payload = {
        "epistemic_tier": "PRELIMINARY / EXPLORATORY",
        "out_tag": args.out_tag,
        "wall_seconds": wall,
        "gradient_check": errs,
        "params": {
            "n_seeds": args.n_seeds,
            "frac_lie_b_ar": args.frac_lie_b_ar,
            "steps": args.steps,
            "r_batch": args.r_batch,
            "w_scale": args.w_scale,
            "eta_om_local_unit": args.eta_om_local_unit,
            "eta_om_global": args.eta_om_global,
            "ell_mult": args.ell_mult,
        },
        "summary_regime_a": sum_a,
        "summary_regime_b": sum_b,
        "rows_regime_a": [{"seed": s, "arm": a, "wall_s": dt, **m} for s, a, dt, m, _ in rows_a],
        "rows_regime_b": [{"seed": s, "arm": a, "wall_s": dt, **m} for s, a, dt, m, _ in rows_b],
    }
    out_path = out_dir / f"{args.out_tag}.json"
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved raw exploratory receipt: {out_path.relative_to(REPO_ROOT)}")


if __name__ == "__main__":
    main()
