"""M3D-16 Gate A (Schur-product living 3D fusion) & Gate B (nonlinear supercritical CLR)."""

import json
import numpy as np
from scipy.optimize import brentq
from scipy.special import i0e, i1e

from experiments.molecular_2d_alignment.align import frame, project, rotate, score
from experiments.molecular_2d_alignment.language import unit
from experiments.molecular_2d_geometry import representations
from experiments.molecular_2d_scaling import sweep
from zero_nn.coherence_capital import insert_online_coherence_capital as insert
from zero_nn.coherence_capital import solve_coherence_capital_lohe

from .adapter import require
from .coverage import v1
from .geometry_summary import POOLS
from .geometry_transfer import BASE, N, WIDTH, candidate_axes, check_parity, inputs
from .living3d_physics import ARMS as MOL_ARMS

# Locked Gate B Scale-2 constants (see LIVING3D_PROTOCOL.md §3)
KNN = 25
NL_HORIZON = 4.0
NL_STEPS = 16
NL_REFINE_STEPS = 32
K_STAR = float(brentq(lambda x: i1e(x) / i0e(x) - 2.0 * x / KNN, 1e-6, KNN / 2.0))

GATE_A_SCHUR = tuple("schur_" + a for a in (*MOL_ARMS, "sham"))
GATE_A_ONLY = ("only_live_3d", "only_frozen_3d", "only_live_2d_topo", "only_uniform_3d")
GATE_A_ADD = ("add_live_3d", "add_live_2d_topo")
GATE_B_TRACK1 = ("nl_live", "nl_frozen", "nl_gain", "nl_saturated",
                 "nl_linear_clr", "nl_rank_matched", "nl_no_feedback")
GATE_B_TRACK2 = ("fused_live3d_nl_live", "fused_live3d_nl_frozen",
                 "fused_live3d_nl_gain", "fused_live3d_nl_rank_matched",
                 "fused_topo_nl_live", "fused_topo_nl_frozen")
SHUFFLE_ARMS = ("live_2d", "schur_live_3d", "schur_live_2d_topo", "nl_live", "nl_frozen")


def residualize_blocks(features, nuisance, tr, te, seed):
    """Fit train-only 9-covariate residualizers for every molecular block."""
    rows = np.r_[tr, te]
    blocks = {}
    for arm in MOL_ARMS:
        model = v1.TrainOnly2DSizeResidualizer().fit(features[arm][tr], nuisance[tr])
        blocks[arm] = unit(model.transform(features[arm][rows], nuisance[rows]))
    cycle = np.random.default_rng([seed, 302]).permutation(len(tr))
    sham = blocks["live_3d"].copy()
    sham[cycle] = blocks["live_3d"][np.roll(cycle, 1)]
    blocks["sham"] = sham
    return blocks


def kpca_frame(k_tt, k_qt, width=WIDTH):
    """Reference-centered Kernel PCA returning unit-normalized (train, test) frames and rank."""
    n = len(k_tt)
    col_mean = k_tt.mean(axis=0, keepdims=True)
    grand = float(k_tt.mean())
    k_tt_c = k_tt - col_mean.T - col_mean + grand
    k_tt_c = 0.5 * (k_tt_c + k_tt_c.T)
    q_mean = k_qt.mean(axis=1, keepdims=True)
    k_qt_c = k_qt - q_mean - col_mean + grand

    evals, evecs = np.linalg.eigh(k_tt_c)
    evals = evals[::-1]
    evecs = evecs[:, ::-1]
    require(evals[0] > 0.0, "Degenerate centered kernel")
    tol = n * np.finfo(float).eps * evals[0]
    rank = int(np.sum(evals > tol))
    require(rank >= width and evals[width - 1] > tol, f"Short kernel rank {rank} < {width}")

    ev = evecs[:, :width].copy()
    # Deterministic column sign convention (largest-magnitude entry positive)
    max_idx = np.argmax(np.abs(ev), axis=0)
    signs = np.where(ev[max_idx, np.arange(width)] >= 0.0, 1.0, -1.0)
    ev *= signs[None, :]
    lam = evals[:width]
    a_raw = ev * np.sqrt(lam)[None, :]
    b_raw = (k_qt_c @ ev) / np.sqrt(lam)[None, :]
    return unit(a_raw), unit(b_raw), rank


def schur_kernels(z_tr, z_te, b_all):
    """Parameter-free PSD Schur product (Z Z^T) * (1 + B B^T) / 2."""
    n = len(z_tr)
    b_tr, b_te = b_all[:n], b_all[n:]
    k_tt = (z_tr @ z_tr.T) * (0.5 * (1.0 + b_tr @ b_tr.T))
    k_tt = 0.5 * (k_tt + k_tt.T)
    k_qt = (z_te @ z_tr.T) * (0.5 * (1.0 + b_te @ b_tr.T))
    return k_tt, k_qt


def rank_matched_edges(x0, x_live, mask):
    """Reassign each query row's live weight multiset in initial similarity rank order."""
    out = np.zeros_like(x_live)
    for i in range(len(x0)):
        idx = np.flatnonzero(mask[i])
        order0 = idx[np.lexsort((idx, -x0[i, idx]))]
        vals = np.sort(x_live[i, idx])[::-1]
        out[i, order0] = vals
    return out


def evolve_query_clr(cross_q, bath, scale_a, *, mode="live",
                     horizon=NL_HORIZON, steps=NL_STEPS):
    """Nonlinear supercritical query CLR (midpoint) and matched controls on fixed support."""
    mask = cross_q > 0.0
    x0 = scale_a * cross_q
    if mode == "frozen":
        return x0, dict(rel_motion=0.0, grow_frac=0.0, nonlin_med=0.0, reordered=0)
    if mode == "saturated":
        x_sat = np.where(mask, K_STAR, 0.0)
        return x_sat, dict(rel_motion=float(np.linalg.norm(x_sat - x0) / np.linalg.norm(x0)),
                           grow_frac=float(np.mean(x_sat[mask] > x0[mask])),
                           nonlin_med=0.0, reordered=0)

    dt = horizon / steps
    x = x0.copy()
    anchors_t = bath.Z_anchors.T
    c_fixed = (insert(cross_q, bath) @ anchors_t) if mode == "no_feedback" else None

    def drift(x_cur):
        c = c_fixed if mode == "no_feedback" else (insert(x_cur / scale_a, bath) @ anchors_t)
        xm = x_cur[mask]
        if mode == "linear_clr":
            r_val = 0.5 * xm
        else:
            r_val = i1e(xm) / i0e(xm)
        dx = np.zeros_like(x_cur)
        dx[mask] = c[mask] * r_val - 2.0 * xm / KNN
        return dx

    for _ in range(steps):
        dx1 = drift(x)
        x_mid = np.where(mask, np.maximum(x + 0.5 * dt * dx1, 1e-12), 0.0)
        dx2 = drift(x_mid)
        x = np.where(mask, np.maximum(x + dt * dx2, 1e-12), 0.0)

    require(np.isfinite(x).all() and np.all(x[mask] > 0.0) and np.all(x[~mask] == 0.0),
            f"Invalid query CLR trajectory ({mode})")
    xm_f = x[mask]
    xm_0 = x0[mask]
    nonlin = float(np.median(1.0 - (i1e(xm_f) / i0e(xm_f)) / (0.5 * xm_f)))
    reordered = 0
    for i in range(len(x0)):
        idx = np.flatnonzero(mask[i])
        ord0 = idx[np.lexsort((idx, -x0[i, idx]))]
        ord1 = idx[np.lexsort((idx, -x[i, idx]))]
        if not np.array_equal(ord0, ord1):
            reordered += 1
    diag = dict(
        rel_motion=float(np.linalg.norm(x - x0) / np.linalg.norm(x0)),
        grow_frac=float(np.mean(xm_f > xm_0)),
        atten_half=float(np.mean(xm_f < 0.5 * xm_0)),
        x_min=float(xm_f.min()),
        x_med=float(np.median(xm_f)),
        x_max=float(xm_f.max()),
        nonlin_med=nonlin,
        reordered=reordered,
        total_queries=len(x0),
    )
    return x, diag


def run_nl_suite(cross_tr, cross_q, bath, *, full_controls=True, check_refine=False):
    """Run supercritical nonlinear query CLR and its matched controls on one bath."""
    pos_ref = cross_tr[cross_tr > 0.0]
    scale_a = 2.0 / float(np.median(pos_ref))
    mask = cross_q > 0.0
    x0 = scale_a * cross_q

    x_live, live_diag = evolve_query_clr(cross_q, bath, scale_a, mode="live")
    live_diag["scale_a"] = scale_a
    if check_refine:
        x_ref, _ = evolve_query_clr(cross_q, bath, scale_a, mode="live", steps=NL_REFINE_STEPS)
        live_diag["refine_max_dx_16v32"] = float(np.max(np.abs(x_live - x_ref)))
        q_16 = insert(x_live / scale_a, bath)
        q_32 = insert(x_ref / scale_a, bath)
        live_diag["refine_max_dq_16v32"] = float(np.max(np.abs(q_16 - q_32)))

    gain_row = np.linalg.norm(x_live, axis=1) / np.linalg.norm(x0, axis=1)
    x_gain = x0 * gain_row[:, None]
    x_rank = rank_matched_edges(x0, x_live, mask)

    arms_x = dict(live=x_live, frozen=x0)
    if full_controls:
        x_sat, _ = evolve_query_clr(cross_q, bath, scale_a, mode="saturated")
        x_lin, _ = evolve_query_clr(cross_q, bath, scale_a, mode="linear_clr")
        x_nofb, _ = evolve_query_clr(cross_q, bath, scale_a, mode="no_feedback")
        arms_x.update(gain=x_gain, saturated=x_sat, linear_clr=x_lin,
                      rank_matched=x_rank, no_feedback=x_nofb)
    else:
        arms_x.update(gain=x_gain, rank_matched=x_rank)

    queries = {name: insert(cross_q if name == "frozen" else (x_mat / scale_a), bath)
               for name, x_mat in arms_x.items()}
    return queries, live_diag


def settle_bath(kt, cross, seed, steps=400):
    """Exact M2D-01 256D Coherence Capital bath."""
    init = np.random.default_rng(seed).standard_normal((len(kt), WIDTH))
    _, bath = solve_coherence_capital_lohe(kt, dim=WIDTH, p=0.5, steps=steps, seed=seed, Z_init=init)
    require(bath.monotone_legal, "Non-monotone Capital bath")
    z = insert(cross[:len(kt)], bath)
    info = dict(pr=float(bath.pr), steps=int(bath.n_accepted_steps),
                converged=bool(bath.converged), stop=bath.stop_reason,
                relative_gradient=float(bath.final_rel_grad))
    return z, bath, info


def trial(data, fold, draw):
    """Execute one complete locked fold/draw split covering Gate A, Track B1, and Track B2."""
    meta, matrices, names, targets, features, nuisance = data
    old = json.loads((BASE / f"fold{fold}_draw{draw}.json").read_bytes())
    tr, te, seed = np.array(old["train"][:N]), np.array(old["test"]), old["seed"]
    y, g = np.asarray(meta["labels"]), np.asarray(meta["groups"])
    ij = sweep.pairs(y[te], g[te])
    require(np.column_stack((te[ij[0]], te[ij[1]])).tolist() == old["pairs"], "Pair order mismatch")

    # 1. Exact archived M2D-01 / M3D-02 2D Coherence Capital bath (parity-checked below)
    dense = representations.kernel(matrices, "e7c", tr, te)
    kt, _, cross = representations.blocks(dense)
    z2d, q2d_legacy, diag_2d = sweep.capital(kt, cross, WIDTH, seed)
    # Reconstruct identical bath object for Gate B Track B1 (exact same seed & init!)
    z2d_check, bath2d, _ = settle_bath(kt, cross, seed, steps=400)
    require(np.max(np.abs(z2d_check - z2d)) < 1e-12, "2D bath reconstruction drift")

    # 2. Train-only residualization of all 8 molecular blocks + sham placebo
    blocks = residualize_blocks(features, nuisance, tr, te, seed)
    q_live_2d = q2d_legacy["live"]

    # Collect (train_frame, test_frame) charts and class similarity matrices
    charts = {}
    ranks = {}
    classes = {}

    def add_linear(name, mat_tr, mat_te, width=WIDTH):
        fit = project(mat_tr, mat_te)
        ranks[name] = fit[2]
        require(fit[2] >= width, f"Short chart rank {name}: {fit[2]}")
        charts[name] = frame(fit, width)

    def add_classes(name, sim_qt):
        classes[name] = {key: sweep.predict(sim_qt[:, :m], y[tr[:m]]).tolist()
                         for key, m in POOLS.items()}

    # Baseline 2D & raw_2d & spelling
    add_linear("live_2d", z2d, q_live_2d)
    add_classes("live_2d", q_live_2d @ z2d.T)
    add_linear("fixed_2d", z2d, q2d_legacy["fixed"])
    add_classes("fixed_2d", q2d_legacy["fixed"] @ z2d.T)
    add_linear("raw_2d", dense[:N], dense[N:])
    add_classes("raw_2d", dense[N:])
    spell = names[np.ix_(np.r_[tr, te], tr)]
    add_linear("spelling", spell[:N], spell[N:])

    # 3. Gate A: Parameter-free Schur-product fusion (primary) + standalone + additive 16:7
    for arm in (*MOL_ARMS, "sham"):
        k_tt, k_qt = schur_kernels(z2d, q_live_2d, blocks[arm])
        a_f, b_f, r_f = kpca_frame(k_tt, k_qt, width=WIDTH)
        key = "schur_" + arm
        charts[key] = (a_f, b_f)
        ranks[key] = r_f
        add_classes(key, k_qt)

    for arm in ("live_3d", "frozen_3d", "live_2d_topo", "uniform_3d"):
        b_all = blocks[arm]
        key = "only_" + arm
        add_linear(key, b_all[:N], b_all[N:], width=32)
        add_classes(key, b_all[N:] @ b_all[:N].T)

    for arm in ("live_3d", "live_2d_topo"):
        b_all = blocks[arm]
        base_all = np.vstack((z2d, q_live_2d))
        cat = unit(np.hstack((16.0 * base_all, 7.0 * b_all)))
        key = "add_" + arm
        add_linear(key, cat[:N], cat[N:], width=WIDTH)
        add_classes(key, cat[N:] @ cat[:N].T)

    # 4. Gate B Track B1: Nonlinear supercritical query CLR on exact 2D bath (all 5 controls)
    b1_queries, diag_b1 = run_nl_suite(cross[:N], cross[N:], bath2d,
                                       full_controls=True, check_refine=(fold == 0 and draw == 0))
    for sub, q_mat in b1_queries.items():
        key = "nl_" + sub
        add_linear(key, z2d, q_mat, width=WIDTH)
        add_classes(key, q_mat @ z2d.T)

    # 5. Gate B Track B2: Fused 2D * Living 3D (and matched Living 2D_topo) baths entering query CLR
    diag_b2 = {}
    for prefix, arm, full_ctrl in (("fused_live3d", "live_3d", True),
                                   ("fused_topo", "live_2d_topo", False)):
        b_all = blocks[arm]
        s_fuse = dense * (0.5 * (1.0 + b_all @ b_all[:N].T))
        np.fill_diagonal(s_fuse[:N], 0.0)
        kt_f, _, cross_f = representations.blocks(s_fuse)
        z_f, bath_f, bath_info = settle_bath(kt_f, cross_f, seed, steps=400)
        q_suite, nl_info = run_nl_suite(cross_f[:N], cross_f[N:], bath_f,
                                        full_controls=False, check_refine=False)
        diag_b2[prefix] = dict(bath=bath_info, nl=nl_info)
        keep_subs = ("live", "frozen", "gain", "rank_matched") if full_ctrl else ("live", "frozen")
        for sub in keep_subs:
            q_mat = q_suite[sub]
            key = f"{prefix}_nl_{sub}"
            add_linear(key, z_f, q_mat, width=WIDTH)
            add_classes(key, q_mat @ z_f.T)

    # 6. Orthogonal Procrustes language alignment on Qwen L14 & ZeroNN (references only)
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

    # Exact parity gate against archived M2D-01 / M3D-02 live_2d decisions
    check_parity(old, scores, classes)
    return dict(
        fold=fold,
        draw=draw,
        seed=seed,
        train=tr.tolist(),
        test=te.tolist(),
        pairs=old["pairs"],
        diagnostics=dict(bath_2d=diag_2d, track_b1=diag_b1, track_b2=diag_b2),
        ranks=ranks,
        scores=scores,
        classes=classes,
        parity=dict(class_pools=True, qwen_top10=True, zeronn_top10=True),
    )
