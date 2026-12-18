"""Classical non-oscillator baselines and strictly dev-only hyperparameter selection for R-X9.

All solvers receive ONLY `public_obs` (N, n_ops, world_ids, obs_edges) — never ground-truth
permutations, lie masks, held-out edges, or multiplier identities.
"""
import numpy as np
from scipy.linalg import svd

from .world import require


def procrustes_so(M):
    """Exact closed-form Kabsch/Procrustes projection onto connected SO(D)."""
    U, _, Vt = svd(M)
    R = U @ Vt
    if np.linalg.det(R) < 0.0:
        U[:, -1] *= -1.0
        R = U @ Vt
    return R


def rand_so(rng, D):
    """Uniform Haar-like random matrix in connected SO(D)."""
    A = rng.normal(size=(D, D))
    Q, R = np.linalg.qr(A)
    signs = np.sign(np.diag(R))
    signs = np.where(signs == 0.0, 1.0, signs)
    Q = Q * signs[None, :]
    if np.linalg.det(Q) < 0.0:
        Q[:, 0] *= -1.0
    return Q


def huber_loss_and_weights(res, delta):
    loss = np.where(res <= delta, 0.5 * res * res, delta * (res - 0.5 * delta))
    w = np.where(res <= delta, 1.0, delta / np.maximum(res, 1e-12))
    return loss, w


def tukey_loss_and_weights(res, delta):
    u = res / delta
    inside = u < 1.0
    loss = np.where(inside, (delta * delta / 6.0) * (1.0 - (1.0 - u * u) ** 3), delta * delta / 6.0)
    w = np.where(inside, (1.0 - u * u) ** 2, 0.0)
    return loss, w


def _init_rng(seed_tag, world_id, restart_idx):
    return np.random.default_rng([9901, int(seed_tag), int(world_id), int(restart_idx)])


def run_transition_table(public_obs):
    """Empirical frequency-table lookup baseline (no continuous geometry, no oscillators).

    Returns row-normalized empirical transition matrices P (W, n_ops, N, N) and
    inferred discrete multiplier powers via matrix commutator fit.
    """
    N = int(public_obs["N"])
    edges = public_obs["obs_edges"]
    W, n_ops, _, _ = edges.shape
    P = np.zeros((W, n_ops, N, N), dtype=np.float64)
    for w in range(W):
        for op in range(n_ops):
            counts = np.zeros((N, N), dtype=np.float64)
            for u, v in edges[w, op]:
                counts[int(u), int(v)] += 1.0
            row_sum = counts.sum(axis=1, keepdims=True)
            P[w, op] = np.where(row_sum > 0.0, counts / np.maximum(row_sum, 1.0), 1.0 / N)
    return dict(P=P)


def run_spectral_procrustes(public_obs, D):
    """Non-oscillator spectral baseline: top-D normalized Laplacian eigenvectors + SO(D) SVD Procrustes."""
    N = int(public_obs["N"])
    edges = public_obs["obs_edges"]
    W, n_ops, M_obs, _ = edges.shape
    require(D < N, f"Spectral Laplacian requires D < N (got D={D}, N={N})")

    Q_all = np.empty((W, N, D), dtype=np.float64)
    R_all = np.empty((W, n_ops, D, D), dtype=np.float64)
    W_all = np.ones((W, n_ops, M_obs), dtype=np.float64)

    for w in range(W):
        A = np.zeros((N, N), dtype=np.float64)
        for op in range(n_ops):
            for u, v in edges[w, op]:
                A[int(u), int(v)] += 1.0
                A[int(v), int(u)] += 1.0
        deg = np.maximum(A.sum(axis=1), 1e-12)
        L_sym = np.eye(N, dtype=np.float64) - A / np.sqrt(deg[:, None] * deg[None, :])
        _, vecs = np.linalg.eigh(L_sym)
        Q = vecs[:, 1:D + 1].copy()
        norms = np.linalg.norm(Q, axis=1, keepdims=True)
        Q = np.where(norms > 1e-12, Q / np.maximum(norms, 1e-12), 1.0 / np.sqrt(D))
        Q_all[w] = Q
        for op in range(n_ops):
            e = edges[w, op]
            M = Q[e[:, 1]].T @ Q[e[:, 0]]
            R_all[w, op] = procrustes_so(M)
    return dict(Q=Q_all, R=R_all, W=W_all)


def _alt_procrustes_one(N, edges_w, D, weight_mode, delta, iters, rng):
    n_ops, M_obs, _ = edges_w.shape
    Q = rng.normal(size=(N, D))
    Q /= np.linalg.norm(Q, axis=1, keepdims=True)
    Rs = [rand_so(rng, D) for _ in range(n_ops)]
    Ws = [np.ones(M_obs, dtype=np.float64) for _ in range(n_ops)]

    for it in range(iters):
        for op in range(n_ops):
            e = edges_w[op]
            M = (Ws[op][:, None] * Q[e[:, 1]]).T @ Q[e[:, 0]]
            Rs[op] = procrustes_so(M)
        Q_new = np.zeros_like(Q)
        for op in range(n_ops):
            e = edges_w[op]
            u, v = e[:, 0], e[:, 1]
            np.add.at(Q_new, v, Ws[op][:, None] * (Q[u] @ Rs[op].T))
            np.add.at(Q_new, u, Ws[op][:, None] * (Q[v] @ Rs[op]))
        Q_new -= 0.2 * Q.sum(axis=0, keepdims=True)
        U, _, Vt = svd(Q_new, full_matrices=False)
        Q = U @ Vt
        norms = np.linalg.norm(Q, axis=1, keepdims=True)
        Q = np.where(norms > 1e-12, Q / np.maximum(norms, 1e-12), 1.0 / np.sqrt(D))

        if weight_mode != "fixed" and it >= 15:
            for op in range(n_ops):
                e = edges_w[op]
                res = np.linalg.norm(Q[e[:, 1]] - Q[e[:, 0]] @ Rs[op].T, axis=1)
                if weight_mode == "huber":
                    _, Ws[op] = huber_loss_and_weights(res, delta)
                elif weight_mode == "tukey":
                    _, w_raw = tukey_loss_and_weights(res, delta)
                    Ws[op] = np.maximum(w_raw, 1e-8)
                else:
                    raise ValueError(f"Unknown weight_mode: {weight_mode}")

    # Compute exact unsupervised internal objective (higher = better) for symmetric restart selection
    obj = 0.0
    final_Ws = []
    for op in range(n_ops):
        e = edges_w[op]
        diff = Q[e[:, 1]] - Q[e[:, 0]] @ Rs[op].T
        res = np.linalg.norm(diff, axis=1)
        if weight_mode == "fixed":
            obj -= 0.5 * float(np.sum(res * res))
            final_Ws.append(np.ones(M_obs, dtype=np.float64))
        elif weight_mode == "huber":
            loss, w = huber_loss_and_weights(res, delta)
            obj -= float(np.sum(loss))
            final_Ws.append(w)
        else:
            loss, w = tukey_loss_and_weights(res, delta)
            obj -= float(np.sum(loss))
            final_Ws.append(w)
    return obj, Q, np.stack(Rs, axis=0), np.stack(final_Ws, axis=0)


def run_alt_procrustes(public_obs, D, weight_mode="fixed", delta=0.5, iters=250, n_restarts=3, seed_tag=300):
    """Alternating SO(D) SVD Procrustes with uniform, IRLS Huber, or IRLS Tukey weights."""
    N = int(public_obs["N"])
    edges = public_obs["obs_edges"]
    world_ids = public_obs["world_ids"]
    W, n_ops, M_obs, _ = edges.shape

    Q_all = np.empty((W, N, D), dtype=np.float64)
    R_all = np.empty((W, n_ops, D, D), dtype=np.float64)
    W_all = np.empty((W, n_ops, M_obs), dtype=np.float64)
    obj_all = np.empty(W, dtype=np.float64)

    for w in range(W):
        best = None
        for r_idx in range(n_restarts):
            rng = _init_rng(seed_tag, int(world_ids[w]), r_idx)
            cand = _alt_procrustes_one(N, edges[w], D, weight_mode, delta, iters, rng)
            if best is None or cand[0] > best[0]:
                best = cand
        obj_all[w], Q_all[w], R_all[w], W_all[w] = best
    return dict(Q=Q_all, R=R_all, W=W_all, obj=obj_all)


def select_dev_hyperparameters(dev_splits, physics_mod, score_mod):
    """Tune ONLY rival/control hyperparameters strictly on disjoint `dev` split (F_13 + F_19).

    `live` physics parameters are locked in advance in `physics.LOCKED_PARAMS` and are NEVER
    selected here. All continuous-time flows run at the exact same evaluation horizon and
    symmetric 3-restart budget during dev selection to prevent horizon mismatch.
    """
    dev_f13_pub, dev_f13_ans = dev_splits["dev_f13"]
    dev_f19_pub, dev_f19_ans = dev_splits["dev_f19"]

    def mean_dev_arith(res_f13, res_f19):
        m13 = score_mod.score_continuous_batch(res_f13, dev_f13_pub, dev_f13_ans)["arith_acc"]
        m19 = score_mod.score_continuous_batch(res_f19, dev_f19_pub, dev_f19_ans)["arith_acc"]
        return float(0.5 * (np.mean(m13) + np.mean(m19)))

    selected = {}

    # 1. ungated_clr: constant mean-field alignment drive c_drive
    c_grid = [0.75, 0.85, 0.90, 0.95]
    best_ung = None
    ung_hist = []
    for c_drv in c_grid:
        r13 = physics_mod.run_split_a_arm(dev_f13_pub, mode="ungated_clr", ungated_c_drive=c_drv)
        r19 = physics_mod.run_split_a_arm(dev_f19_pub, mode="ungated_clr", ungated_c_drive=c_drv)
        val = mean_dev_arith(r13, r19)
        ung_hist.append(dict(ungated_c_drive=c_drv, dev_arith_acc=val))
        if best_ung is None or val > best_ung[0]:
            best_ung = (val, dict(ungated_c_drive=c_drv))
    selected["ungated_clr"] = dict(params=best_ung[1], dev_arith_acc=best_ung[0], grid=ung_hist)

    # 2. huber_flow: continuous-time Riemannian Huber M-estimator threshold delta
    hf_grid = [0.25, 0.35, 0.50, 0.70]
    best_hf = None
    hf_hist = []
    for d in hf_grid:
        r13 = physics_mod.run_split_a_arm(dev_f13_pub, mode="huber_flow", m_delta=d)
        r19 = physics_mod.run_split_a_arm(dev_f19_pub, mode="huber_flow", m_delta=d)
        val = mean_dev_arith(r13, r19)
        hf_hist.append(dict(m_delta=d, dev_arith_acc=val))
        if best_hf is None or val > best_hf[0]:
            best_hf = (val, dict(m_delta=d))
    selected["huber_flow"] = dict(params=best_hf[1], dev_arith_acc=best_hf[0], grid=hf_hist)

    # 3. tukey_flow: continuous-time Riemannian Tukey biweight cutoff delta
    tf_grid = [0.80, 1.00, 1.30, 1.60]
    best_tf = None
    tf_hist = []
    for d in tf_grid:
        r13 = physics_mod.run_split_a_arm(dev_f13_pub, mode="tukey_flow", m_delta=d)
        r19 = physics_mod.run_split_a_arm(dev_f19_pub, mode="tukey_flow", m_delta=d)
        val = mean_dev_arith(r13, r19)
        tf_hist.append(dict(m_delta=d, dev_arith_acc=val))
        if best_tf is None or val > best_tf[0]:
            best_tf = (val, dict(m_delta=d))
    selected["tukey_flow"] = dict(params=best_tf[1], dev_arith_acc=best_tf[0], grid=tf_hist)

    # 4. huber_irls_procrustes: classical alternating SVD Procrustes + Huber IRLS delta
    n_res = physics_mod.LOCKED_PARAMS["split_a"]["n_restarts"]
    hi_grid = [0.30, 0.50, 0.80]
    best_hi = None
    hi_hist = []
    for d in hi_grid:
        r13 = run_alt_procrustes(dev_f13_pub, D=6, weight_mode="huber", delta=d, n_restarts=n_res, seed_tag=310)
        r19 = run_alt_procrustes(dev_f19_pub, D=6, weight_mode="huber", delta=d, n_restarts=n_res, seed_tag=311)
        val = mean_dev_arith(r13, r19)
        hi_hist.append(dict(delta=d, dev_arith_acc=val))
        if best_hi is None or val > best_hi[0]:
            best_hi = (val, dict(delta=d))
    selected["huber_irls_procrustes"] = dict(params=best_hi[1], dev_arith_acc=best_hi[0], grid=hi_hist)

    # 5. tukey_irls_procrustes: classical alternating SVD Procrustes + Tukey biweight IRLS delta
    ti_grid = [0.80, 1.10, 1.50]
    best_ti = None
    ti_hist = []
    for d in ti_grid:
        r13 = run_alt_procrustes(dev_f13_pub, D=6, weight_mode="tukey", delta=d, n_restarts=n_res, seed_tag=320)
        r19 = run_alt_procrustes(dev_f19_pub, D=6, weight_mode="tukey", delta=d, n_restarts=n_res, seed_tag=321)
        val = mean_dev_arith(r13, r19)
        ti_hist.append(dict(delta=d, dev_arith_acc=val))
        if best_ti is None or val > best_ti[0]:
            best_ti = (val, dict(delta=d))
    selected["tukey_irls_procrustes"] = dict(params=best_ti[1], dev_arith_acc=best_ti[0], grid=ti_hist)

    return selected
