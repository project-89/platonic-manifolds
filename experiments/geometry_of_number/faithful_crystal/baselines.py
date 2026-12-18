"""Classical non-oscillator baselines and symmetric dev hyperparameter selection for R-X10."""
import numpy as np

from . import physics


def run_transition_table(public_obs, smooth=0.05):
    """Empirical smoothed frequency transition matrices (zero continuous geometry)."""
    N = int(public_obs["N"])
    obs = public_obs["obs_edges"]
    W, n_ops, _, _ = obs.shape
    P = np.full((W, n_ops, N, N), float(smooth), dtype=np.float64)
    for w in range(W):
        for op in range(n_ops):
            for u, v in obs[w, op]:
                P[w, op, int(u), int(v)] += 1.0
            P[w, op] /= np.sum(P[w, op], axis=1, keepdims=True)
    return dict(P=P)


def _procrustes_so(M):
    """Exact orthogonal Procrustes projection onto SO(D): argmax_{R in SO(D)} Tr(R^T M)."""
    U, _, Vt = np.linalg.svd(M)
    R = U @ Vt
    if np.linalg.det(R) < 0.0:
        U[:, -1] *= -1.0
        R = U @ Vt
    return R


def _irls_objective_and_weights(Q, Rs, obs_w, weight_mode, delta, gamma1, gamma2):
    """Evaluate ONE single consistent regularized IRLS objective J_IRLS(Q, R) and its exact weights.

    J_IRLS(Q, R) = -sum_{a,e} rho_delta(||q_v - R_a q_u||_2)
                   - (gamma1 / 2) ||sum_i q_i||_2^2
                   - (gamma2 / (4 N)) ||Q^T Q||_F^2
    """
    N = Q.shape[0]
    n_ops = len(Rs)
    loss_tot = 0.0
    Ws = []
    for op in range(n_ops):
        u = obs_w[op, :, 0]
        v = obs_w[op, :, 1]
        res = np.linalg.norm(Q[v] - (Q[u] @ Rs[op].T), axis=1)
        if weight_mode == "huber":
            loss, w_op = physics.huber_loss_and_weights(res, delta)
        elif weight_mode == "tukey":
            loss, w_op = physics.tukey_loss_and_weights(res, delta)
        else:
            loss = 0.5 * res * res
            w_op = np.ones_like(res)
        loss_tot += float(np.sum(loss))
        Ws.append(w_op)
    ms = Q.sum(axis=0)
    dip = 0.5 * gamma1 * float(np.dot(ms, ms))
    QtQ = Q.T @ Q
    nem = 0.25 * (gamma2 / N) * float(np.sum(QtQ * QtQ))
    return -loss_tot - dip - nem, Ws


def _irls_site_grad(Q, Rs, Ws, obs_w, gamma1, gamma2):
    """Exact Riemannian tangent gradient of J_IRLS(Q, R) on (S^(D-1))^N."""
    N = Q.shape[0]
    gQ = np.zeros_like(Q)
    for op in range(len(Rs)):
        u = obs_w[op, :, 0]
        v = obs_w[op, :, 1]
        Ru = Q[u] @ Rs[op].T
        Rtv = Q[v] @ Rs[op]
        np.add.at(gQ, v, Ws[op][:, None] * Ru)
        np.add.at(gQ, u, Ws[op][:, None] * Rtv)
    if gamma1 != 0.0:
        gQ -= gamma1 * Q.sum(axis=0, keepdims=True)
    if gamma2 != 0.0:
        QtQ = Q.T @ Q
        gQ -= (gamma2 / N) * (Q @ QtQ)
    return gQ - np.sum(Q * gQ, axis=1, keepdims=True) * Q


def run_alt_procrustes(
    public_obs, D, weight_mode="huber", delta=0.5, n_iters=60, n_restarts=5, seed_tag=300,
    gamma1=0.2, gamma2=1.5, return_trace=False,
):
    """Consistent monotone alternating IRLS Orthogonal Procrustes baseline on (S^(D-1))^N x SO(D)^n_ops.

    Maximizes a single regularized objective J_IRLS(Q, R) via:
      1. Exact Majorization-Minimization weighted SO(D) Procrustes operator updates,
      2. Damped Riemannian tangent gradient ascent on Q with monotone backtracking acceptance,
      3. Final Procrustes operator + IRLS weight refit and strict best-iterate custody.
    """
    N = int(public_obs["N"])
    obs = public_obs["obs_edges"]
    wids = public_obs["world_ids"]
    W, n_ops, M_obs, _ = obs.shape
    step_sizes = (0.20, 0.10, 0.05, 0.025, 0.0125, 0.005, 0.002)

    Q_best = np.empty((W, N, D), dtype=np.float64)
    R_best = np.empty((W, n_ops, D, D), dtype=np.float64)
    W_best = np.empty((W, n_ops, M_obs), dtype=np.float64)
    obj_best = np.full(W, -np.inf, dtype=np.float64)
    traces = [] if return_trace else None

    for w in range(W):
        wid = int(wids[w])
        obs_w = obs[w]
        w_traces = []
        for r_idx in range(n_restarts):
            rng = np.random.default_rng([int(seed_tag), wid, r_idx, int(D)])
            Q = rng.normal(size=(N, D))
            Q /= np.linalg.norm(Q, axis=1, keepdims=True)
            Rs = [physics._rand_so_single(rng, D) for _ in range(n_ops)]

            cur_obj, Ws = _irls_objective_and_weights(Q, Rs, obs_w, weight_mode, delta, gamma1, gamma2)
            best_it_obj = cur_obj
            best_it_Q = Q.copy()
            best_it_Rs = [R.copy() for R in Rs]
            best_it_Ws = [wt.copy() for wt in Ws]
            trace = [cur_obj] if return_trace else None

            for _ in range(n_iters):
                # 1. Exact MM weighted SO(D) Procrustes operator update (guaranteed non-decreasing J_IRLS)
                R_prop = []
                for op in range(n_ops):
                    u = obs_w[op, :, 0]
                    v = obs_w[op, :, 1]
                    M = (Ws[op][:, None] * Q[v]).T @ Q[u]
                    R_prop.append(_procrustes_so(M))
                prop_obj, prop_Ws = _irls_objective_and_weights(Q, R_prop, obs_w, weight_mode, delta, gamma1, gamma2)
                if prop_obj >= cur_obj - 1e-14:
                    Rs = R_prop
                    cur_obj = prop_obj
                    Ws = prop_Ws

                # 2. Damped Riemannian tangent gradient ascent on Q with monotone backtracking
                for _inner in range(3):
                    vQ = _irls_site_grad(Q, Rs, Ws, obs_w, gamma1, gamma2)
                    if float(np.max(np.abs(vQ))) <= 1e-12:
                        break
                    accepted = False
                    for alpha in step_sizes:
                        Q_cand = Q + alpha * vQ
                        nrm = np.linalg.norm(Q_cand, axis=1, keepdims=True)
                        Q_cand = Q_cand / np.maximum(nrm, 1e-15)
                        cand_obj, cand_Ws = _irls_objective_and_weights(
                            Q_cand, Rs, obs_w, weight_mode, delta, gamma1, gamma2
                        )
                        if cand_obj >= cur_obj - 1e-14:
                            Q = Q_cand
                            cur_obj = cand_obj
                            Ws = cand_Ws
                            accepted = True
                            break
                    if not accepted:
                        break

                if cur_obj > best_it_obj:
                    best_it_obj = cur_obj
                    best_it_Q = Q.copy()
                    best_it_Rs = [R.copy() for R in Rs]
                    best_it_Ws = [wt.copy() for wt in Ws]
                if return_trace:
                    trace.append(cur_obj)

            # 3. Final exact Procrustes operator refit + IRLS weight consistency at best iterate
            Q = best_it_Q
            Rs = best_it_Rs
            Ws = best_it_Ws
            cur_obj = best_it_obj
            for _refit in range(3):
                R_new = []
                for op in range(n_ops):
                    u = obs_w[op, :, 0]
                    v = obs_w[op, :, 1]
                    M = (Ws[op][:, None] * Q[v]).T @ Q[u]
                    R_new.append(_procrustes_so(M))
                refit_obj, refit_Ws = _irls_objective_and_weights(
                    Q, R_new, obs_w, weight_mode, delta, gamma1, gamma2
                )
                if refit_obj >= cur_obj - 1e-14:
                    Rs = R_new
                    Ws = refit_Ws
                    cur_obj = refit_obj
                else:
                    break
            if return_trace:
                trace.append(cur_obj)
                w_traces.append(trace)

            if cur_obj > obj_best[w]:
                obj_best[w] = cur_obj
                Q_best[w] = Q
                for op in range(n_ops):
                    R_best[w, op] = Rs[op]
                    W_best[w, op] = Ws[op]
        if return_trace:
            traces.append(w_traces)

    out = dict(Q=Q_best, R=R_best, W=W_best, obj=obj_best)
    if return_trace:
        out["traces"] = traces
    return out


def select_dev_hyperparameters(splits, score_mod):
    """Symmetric dev hyperparameter selection strictly on disjoint dev_f13 + dev_f19 + dev_a4."""
    dev_specs = (
        ("dev_f13", 6, "ring", 1.5, 1.5),
        ("dev_f19", 6, "ring", 1.5, 1.5),
        ("dev_a4", 3, "group", 1.5, 2.0),
    )

    def eval_config(fn_builder):
        accs = []
        for key, D, kind, g2, gd in dev_specs:
            pub, ans = splits[key]
            res = fn_builder(pub, D, g2, gd)
            if kind == "ring":
                m = score_mod.score_ring_batch(res, pub, ans)
                accs.append(float(np.mean(m["arith_acc"])))
            else:
                m = score_mod.score_group_batch(res, pub, ans)
                accs.append(float(np.mean(m["group_acc"])))
        return float(np.mean(accs))

    out = {}

    # 1. huber_flow_infonce
    grid_h = []
    for md in (0.20, 0.25, 0.35, 0.50):
        val = eval_config(
            lambda p, D, g2, gd, d=md: physics.simulate_batch(
                p, D=D, mode="huber_flow", steps=2500, gamma2=g2, gamma_d=gd,
                r_clr=4.6, n_restarts=5, init_seed_tag=210, m_delta=d,
            )
        )
        grid_h.append(dict(m_delta=md, dev_acc=val))
    best_h = max(grid_h, key=lambda x: x["dev_acc"])
    out["huber_flow_infonce"] = dict(params=dict(m_delta=best_h["m_delta"]), dev_acc=best_h["dev_acc"], grid=grid_h)

    # 2. tukey_flow_infonce
    grid_t = []
    for md in (1.00, 1.30, 1.60, 2.00):
        val = eval_config(
            lambda p, D, g2, gd, d=md: physics.simulate_batch(
                p, D=D, mode="tukey_flow", steps=2500, gamma2=g2, gamma_d=gd,
                r_clr=4.6, n_restarts=5, init_seed_tag=220, m_delta=d,
            )
        )
        grid_t.append(dict(m_delta=md, dev_acc=val))
    best_t = max(grid_t, key=lambda x: x["dev_acc"])
    out["tukey_flow_infonce"] = dict(params=dict(m_delta=best_t["m_delta"]), dev_acc=best_t["dev_acc"], grid=grid_t)

    # 3. ungated_clr_infonce
    grid_u = []
    for cd in (0.75, 0.85, 0.90, 0.95):
        val = eval_config(
            lambda p, D, g2, gd, c=cd: physics.simulate_batch(
                p, D=D, mode="ungated_clr", steps=2500, gamma2=g2, gamma_d=gd,
                r_clr=4.6, n_restarts=5, init_seed_tag=230, ungated_c_drive=c,
            )
        )
        grid_u.append(dict(ungated_c_drive=cd, dev_acc=val))
    best_u = max(grid_u, key=lambda x: x["dev_acc"])
    out["ungated_clr_infonce"] = dict(
        params=dict(ungated_c_drive=best_u["ungated_c_drive"]), dev_acc=best_u["dev_acc"], grid=grid_u
    )

    # 4. huber_irls_procrustes
    grid_hi = []
    for dl in (0.30, 0.50, 0.80):
        val = eval_config(
            lambda p, D, g2, gd, d=dl: run_alt_procrustes(
                p, D=D, weight_mode="huber", delta=d, n_restarts=5, seed_tag=240
            )
        )
        grid_hi.append(dict(delta=dl, dev_acc=val))
    best_hi = max(grid_hi, key=lambda x: x["dev_acc"])
    out["huber_irls_procrustes"] = dict(params=dict(delta=best_hi["delta"]), dev_acc=best_hi["dev_acc"], grid=grid_hi)

    # 5. tukey_irls_procrustes
    grid_ti = []
    for dl in (0.80, 1.10, 1.50):
        val = eval_config(
            lambda p, D, g2, gd, d=dl: run_alt_procrustes(
                p, D=D, weight_mode="tukey", delta=d, n_restarts=5, seed_tag=250
            )
        )
        grid_ti.append(dict(delta=dl, dev_acc=val))
    best_ti = max(grid_ti, key=lambda x: x["dev_acc"])
    out["tukey_irls_procrustes"] = dict(params=dict(delta=best_ti["delta"]), dev_acc=best_ti["dev_acc"], grid=grid_ti)

    return out
