"""M3D-17 Transfer. Shared 2D bath + parameter-free Schur KPCA for Gate A, Gate B & Yukawa."""

import json
import numpy as np

from experiments.molecular_2d_alignment.align import frame, project, rotate, score
from experiments.molecular_2d_alignment.language import unit
from experiments.molecular_2d_geometry import representations
from experiments.molecular_2d_scaling import sweep

from .adapter import require
from .coverage import v1
from .geometry_summary import POOLS
from .geometry_transfer import BASE, N, WIDTH, candidate_axes, check_parity
from .living3d_transfer import kpca_frame, schur_kernels
from .schur3d_physics import ALL_ARMS

SCHUR_ARMS = tuple("schur_" + a for a in (*ALL_ARMS, "safe_sham"))
ONLY_ARMS = ("only_safe_3d", "only_safe_graph", "only_coh_live_3d",
             "only_coh_frozen_3d", "only_coh_live_graph")
SHUFFLE_ARMS = ("live_2d", "schur_safe_3d", "schur_safe_graph",
                "schur_coh_live_3d", "schur_coh_frozen_3d")


def residualize_all(features, nuisance, tr, te, seed):
    """Reference-only 9-covariate residualization for every block plus matched safe_sham."""
    rows = np.r_[tr, te]
    blocks = {}
    for arm in ALL_ARMS:
        model = v1.TrainOnly2DSizeResidualizer().fit(features[arm][tr], nuisance[tr])
        blocks[arm] = unit(model.transform(features[arm][rows], nuisance[rows]))
    cycle = np.random.default_rng([seed, 302]).permutation(len(tr))
    sham = blocks["safe_3d"].copy()
    sham[cycle] = blocks["safe_3d"][np.roll(cycle, 1)]
    blocks["safe_sham"] = sham
    return blocks


def trial(data, fold, draw):
    """Execute one locked fold/draw split reusing ONE 256D 2D Coherence Capital bath."""
    meta, matrices, names, targets, features, nuisance = data
    old = json.loads((BASE / f"fold{fold}_draw{draw}.json").read_bytes())
    tr, te, seed = np.array(old["train"][:N]), np.array(old["test"]), old["seed"]
    y, g = np.asarray(meta["labels"]), np.asarray(meta["groups"])
    ij = sweep.pairs(y[te], g[te])
    require(np.column_stack((te[ij[0]], te[ij[1]])).tolist() == old["pairs"], "Pair order mismatch")

    # Single 2D Coherence Capital bath per split (exact M2D-01 / M3D-02 trajectory)
    dense = representations.kernel(matrices, "e7c", tr, te)
    kt, _, cross = representations.blocks(dense)
    z2d, q2d, diag_2d = sweep.capital(kt, cross, WIDTH, seed)
    q_live = q2d["live"]

    blocks = residualize_all(features, nuisance, tr, te, seed)
    charts, ranks, classes = {}, {}, {}

    def add_linear(name, mat_tr, mat_te, width=WIDTH):
        fit = project(mat_tr, mat_te)
        ranks[name] = fit[2]
        require(fit[2] >= width, f"Short chart rank {name}: {fit[2]}")
        charts[name] = frame(fit, width)

    def add_classes(name, sim_qt):
        classes[name] = {key: sweep.predict(sim_qt[:, :m], y[tr[:m]]).tolist()
                         for key, m in POOLS.items()}

    # Baselines + privileged spelling
    add_linear("live_2d", z2d, q_live)
    add_classes("live_2d", q_live @ z2d.T)
    add_linear("fixed_2d", z2d, q2d["fixed"])
    add_classes("fixed_2d", q2d["fixed"] @ z2d.T)
    add_linear("raw_2d", dense[:N], dense[N:])
    add_classes("raw_2d", dense[N:])
    spell = names[np.ix_(np.r_[tr, te], tr)]
    add_linear("spelling", spell[:N], spell[N:])

    # All Gate A, Gate B, and Yukawa parameter-free Schur-product arms
    for arm in (*ALL_ARMS, "safe_sham"):
        k_tt, k_qt = schur_kernels(z2d, q_live, blocks[arm])
        a_f, b_f, r_f = kpca_frame(k_tt, k_qt, width=WIDTH)
        key = "schur_" + arm
        charts[key] = (a_f, b_f)
        ranks[key] = r_f
        add_classes(key, k_qt)

    # Standalone 32D block-only probes
    for arm in ("safe_3d", "safe_graph", "coh_live_3d", "coh_frozen_3d", "coh_live_graph"):
        b_all = blocks[arm]
        key = "only_" + arm
        add_linear(key, b_all[:N], b_all[N:], width=32)
        add_classes(key, b_all[N:] @ b_all[:N].T)

    # Orthogonal Procrustes language alignment on Qwen L14 & ZeroNN (references only)
    scores = {name: {} for name in charts}
    perm = np.random.default_rng([seed, 303]).permutation(N)
    for target_name, matrix in targets.items():
        x_tr = matrix[tr]
        t_fit = project(x_tr, matrix[te])
        ranks[target_name] = t_fit[2]
        require(t_fit[2] >= WIDTH, f"Short target chart {target_name}")
        centered = matrix[te] - x_tr.mean(0)
        radius = np.linalg.norm(x_tr - x_tr.mean(0), axis=1).mean()
        coeffs = t_fit[1][:, :WIDTH]
        c_full = frame(t_fit, WIDTH)[0]
        a_sp, b_sp = charts["spelling"]
        correction = radius * (b_sp @ rotate(a_sp, c_full))
        full_axes = candidate_axes(centered, coeffs)
        resid_axes = candidate_axes(centered, coeffs, correction)
        for name, (a_src, b_src) in charts.items():
            r_w = a_src.shape[1]
            c_ref = c_full if r_w == WIDTH else frame(t_fit, r_w)[0]
            pred = b_src @ rotate(a_src, c_ref)
            scores[name][target_name] = score(pred, full_axes[:, :r_w], ij)
            if name in SHUFFLE_ARMS:
                scores[name][target_name + "_shuffle"] = score(b_src @ rotate(a_src, c_ref[perm]),
                                                               full_axes, ij)
                scores[name][target_name + "_residual"] = score(pred, resid_axes, ij)

    # Exact parity against archived M2D-01 / M3D-02 live_2d decisions
    check_parity(old, scores, classes)
    return dict(
        fold=fold,
        draw=draw,
        seed=seed,
        train=tr.tolist(),
        test=te.tolist(),
        pairs=old["pairs"],
        diagnostics=diag_2d,
        ranks=ranks,
        scores=scores,
        classes=classes,
        parity=dict(class_pools=True, qwen_top10=True, zeronn_top10=True),
    )
