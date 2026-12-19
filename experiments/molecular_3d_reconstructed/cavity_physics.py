"""M3D-21 Physics. Projected-Precision Onsager Cavity Free Capital, Conserved-Resource CLR, & Causal Controls."""

import numpy as np
from scipy.linalg import LinAlgError, cho_factor, cho_solve, eigvalsh
from scipy.optimize import minimize_scalar

from .adapter import require
from .reciprocal_physics import bessel_r0

CHANNEL_NAMES = (
    "ECFP2",
    "ECFP4",
    "ECFP6",
    "FCFP4",
    "MACCS",
    "Elec_TPSA",
    "HBond",
    "LogP_Fsp3",
    "Size_Arom",
    "Topo_Flex",
)
ALL_CHANNEL_NAMES = ("Noise_g", *CHANNEL_NAMES)
N_CHEM = len(CHANNEL_NAMES)
N_CHANNELS = len(ALL_CHANNEL_NAMES)

WEIGHTS = np.array([1.0] + [1.0 / float(N_CHEM)] * N_CHEM, dtype=np.float64)
BUDGET = 2.0
AMP_INIT = 1.0
ETA = 1.0
HORIZON = 256.0
STEPS = 256
REFINE_STEPS = 512
SWITCH_CHECKPOINTS = (0, 64, 128, 192, 256)

MAX_BISECT = 12
AMP_MIN_TOL = 1e-10
BUDGET_TOL = 1e-11
ASCENT_TOL = 1e-12
LOCAL_STEP_TOL = 3e-5
LOCAL_REL_TOL = 2e-3
COND_MAX = 1e12
REFINE_X_TOL = 1e-4
REFINE_E_TOL = 1e-7
N_SHAMS = 16

DESC_GROUPS = (
    ("Elec_TPSA", (0, 1, 2)),
    ("HBond", (3, 4, 5)),
    ("LogP_Fsp3", (6, 7)),
    ("Size_Arom", (8, 9, 10, 11)),
    ("Topo_Flex", (12, 13, 14)),
)
DESC_NAMES = (
    "TPSA",
    "MolMR",
    "CalcLabuteASA",
    "CalcNumHBD",
    "CalcNumHBA",
    "CalcNumHeteroatoms",
    "MolLogP",
    "FractionCSP3",
    "MolWt",
    "HeavyAtoms",
    "CalcNumRings",
    "CalcNumAromaticRings",
    "CalcNumRotatableBonds",
    "BertzCT",
    "BalabanJ",
)


def compute_10_channel_raw(smiles_list):
    """Compute 5 full-cohort Tanimoto matrices (ECFP2/4/6, FCFP4, MACCS) and 15 RDKit descriptors."""
    from rdkit import Chem, DataStructs, RDLogger
    from rdkit.Chem import AllChem, Crippen, Descriptors, GraphDescriptors, MACCSkeys, rdMolDescriptors

    RDLogger.DisableLog("rdApp.*")
    n = len(smiles_list)
    mols = [Chem.MolFromSmiles(s) for s in smiles_list]
    require(all(m is not None for m in mols), "Invalid SMILES in 10-channel builder")

    fp2 = [AllChem.GetMorganFingerprintAsBitVect(m, radius=1, nBits=2048) for m in mols]
    fp4 = [AllChem.GetMorganFingerprintAsBitVect(m, radius=2, nBits=2048) for m in mols]
    fp6 = [AllChem.GetMorganFingerprintAsBitVect(m, radius=3, nBits=2048) for m in mols]
    fcfp4 = [AllChem.GetMorganFingerprintAsBitVect(m, radius=2, nBits=2048, useFeatures=True) for m in mols]
    maccs = [MACCSkeys.GenMACCSKeys(m) for m in mols]

    for tag, fps in (("ECFP2", fp2), ("ECFP4", fp4), ("ECFP6", fp6), ("FCFP4", fcfp4), ("MACCS", maccs)):
        empty = sum(1 for f in fps if f.GetNumOnBits() == 0)
        require(empty == 0, f"Found {empty} empty {tag} fingerprints")

    def sim_mat(fps):
        m = np.array([DataStructs.BulkTanimotoSimilarity(f, fps) for f in fps], dtype=np.float64)
        m = 0.5 * (m + m.T)
        np.fill_diagonal(m, 1.0)
        return m

    desc = np.empty((n, 15), dtype=np.float64)
    for i, m in enumerate(mols):
        desc[i] = [
            float(rdMolDescriptors.CalcTPSA(m)),
            float(Crippen.MolMR(m)),
            float(rdMolDescriptors.CalcLabuteASA(m)),
            float(rdMolDescriptors.CalcNumHBD(m)),
            float(rdMolDescriptors.CalcNumHBA(m)),
            float(rdMolDescriptors.CalcNumHeteroatoms(m)),
            float(Crippen.MolLogP(m)),
            float(rdMolDescriptors.CalcFractionCSP3(m)),
            float(Descriptors.MolWt(m)),
            float(m.GetNumHeavyAtoms()),
            float(rdMolDescriptors.CalcNumRings(m)),
            float(rdMolDescriptors.CalcNumAromaticRings(m)),
            float(rdMolDescriptors.CalcNumRotatableBonds(m)),
            float(GraphDescriptors.BertzCT(m)),
            float(GraphDescriptors.BalabanJ(m)),
        ]
    require(np.isfinite(desc).all(), "Nonfinite 15 RDKit descriptors in 10-channel builder")

    return dict(
        ECFP2=sim_mat(fp2),
        ECFP4=sim_mat(fp4),
        ECFP6=sim_mat(fp6),
        FCFP4=sim_mat(fcfp4),
        MACCS=sim_mat(maccs),
        desc=desc,
    )


def build_split_10_channels(raw, tr, te):
    """Build reference-only standardized 10 PSD unit-diagonal channels B_tt (10, N_tr, N_tr) and B_qt (10, N_te, N_tr)."""
    tr = np.asarray(tr, dtype=int)
    te = np.asarray(te, dtype=int)
    n_tr, n_te = len(tr), len(te)
    idx_tt = np.ix_(tr, tr)
    idx_qt = np.ix_(te, tr)

    b_tt = np.empty((N_CHEM, n_tr, n_tr), dtype=np.float64)
    b_qt = np.empty((N_CHEM, n_te, n_tr), dtype=np.float64)

    for l, name in enumerate(("ECFP2", "ECFP4", "ECFP6", "FCFP4", "MACCS")):
        m_tt = 0.5 * (raw[name][idx_tt] + raw[name][idx_tt].T)
        np.fill_diagonal(m_tt, 1.0)
        b_tt[l] = m_tt
        b_qt[l] = raw[name][idx_qt]

    desc_tr = raw["desc"][tr]
    desc_te = raw["desc"][te]
    for offset, (_, cols) in enumerate(DESC_GROUPS):
        l = 5 + offset
        x_tr = desc_tr[:, cols]
        x_te = desc_te[:, cols]
        mu = np.mean(x_tr, axis=0, keepdims=True)
        sd = np.std(x_tr, axis=0, ddof=0, keepdims=True)
        sd_safe = np.where(sd > 1e-12, sd, 1.0)
        z_tr = (x_tr - mu) / sd_safe
        z_te = (x_te - mu) / sd_safe
        dg = float(len(cols))

        diff_tt = z_tr[:, None, :] - z_tr[None, :, :]
        d2_tt = np.sum(diff_tt * diff_tt, axis=2)
        k_tt = np.exp(-d2_tt / (2.0 * dg))
        k_tt = 0.5 * (k_tt + k_tt.T)
        np.fill_diagonal(k_tt, 1.0)

        diff_qt = z_te[:, None, :] - z_tr[None, :, :]
        d2_qt = np.sum(diff_qt * diff_qt, axis=2)
        k_qt = np.exp(-d2_qt / (2.0 * dg))

        b_tt[l] = k_tt
        b_qt[l] = k_qt

    require(np.isfinite(b_tt).all() and np.isfinite(b_qt).all(), "Nonfinite 10-channel matrices")
    min_eigs = []
    for l in range(N_CHEM):
        ev0 = float(eigvalsh(b_tt[l])[0])
        require(ev0 >= -1e-9, f"Channel {CHANNEL_NAMES[l]} failed PSD check: min_eig={ev0}")
        min_eigs.append(ev0)
    return b_tt, b_qt, dict(min_eigs=min_eigs)


def normalize_target_field(y_tr):
    """Center and globally unit-mean-square normalize reference field (strictly O(D)-invariant)."""
    arr = np.asarray(y_tr, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr[:, None]
    require(arr.ndim == 2 and arr.shape[0] >= 2 and np.isfinite(arr).all(), "Invalid target field")
    yc = arr - np.mean(arr, axis=0, keepdims=True)
    sy = float(np.sqrt(np.sum(yc * yc) / float(arr.shape[0])))
    require(np.isfinite(sy) and sy > 1e-12, f"Degenerate target field scale s_Y={sy}")
    return yc / sy, sy


def _prepare_b_flat(b_tt):
    return np.ascontiguousarray(b_tt.reshape(N_CHEM, -1), dtype=np.float64)


def _prepare_target_gram(y_tilde):
    """Return exact target Gram G_Y = y_tilde @ y_tilde.T when D > N for exact O(N^3) evaluation."""
    if y_tilde.shape[1] > y_tilde.shape[0]:
        g_y = y_tilde @ y_tilde.T
        return 0.5 * (g_y + g_y.T)
    return None


def eval_projected_cavity(x, b_tt, y_tilde, *, b_flat=None, g_y=None, need_grad=True, check_cond=True):
    """Evaluate exact projected precision P, Onsager Cavity Free Capital E_cav, local drives c_l, and diagnostics."""
    x = np.asarray(x, dtype=np.float64)
    if not np.all(np.isfinite(x)) or np.any(x <= AMP_MIN_TOL):
        return dict(ok=False, reason="non_interior_amp")
    n = b_tt.shape[1]
    k_mat = np.tensordot(WEIGHTS[1:] * x[1:], b_tt, axes=(0, 0))
    k_mat = 0.5 * (k_mat + k_mat.T)
    m_mat = k_mat.copy()
    m_mat.flat[:: n + 1] += x[0]

    cond2 = None
    if check_cond:
        ev = eigvalsh(m_mat)
        lam_min = float(ev[0])
        lam_max = float(ev[-1])
        if not np.isfinite(lam_min) or not np.isfinite(lam_max) or lam_min <= 0.0:
            return dict(ok=False, reason="non_spd")
        cond2 = lam_max / lam_min
        if cond2 >= COND_MAX:
            return dict(ok=False, reason="ill_conditioned", cond2=cond2)

    try:
        cf = cho_factor(m_mat, lower=True, check_finite=False)
        q_mat = cho_solve(cf, np.eye(n, dtype=np.float64), check_finite=False)
    except LinAlgError:
        return dict(ok=False, reason="cholesky_failed", cond2=cond2)

    q_mat = 0.5 * (q_mat + q_mat.T)
    q1 = np.sum(q_mat, axis=1)
    s_ones = float(np.sum(q1))
    if not np.isfinite(s_ones) or s_ones <= 0.0:
        return dict(ok=False, reason="degenerate_inv_ones", cond2=cond2)

    p_mat = q_mat - np.outer(q1, q1) / s_ones
    p_mat = 0.5 * (p_mat + p_mat.T)
    d = np.diag(p_mat)
    if not np.all(np.isfinite(d)) or np.any(d <= 0.0):
        return dict(ok=False, reason="nonpositive_cavity_diag", cond2=cond2)

    inv_d2 = 1.0 / (d * d)
    if g_y is not None:
        pgp = p_mat @ (g_y @ p_mat)
        pgp = 0.5 * (pgp + pgp.T)
        u_sq = np.diag(pgp)
    else:
        u_mat = p_mat @ y_tilde
        u_sq = np.sum(u_mat * u_mat, axis=1)

    e_cav = -0.5 * float(np.mean(u_sq * inv_d2))
    if not np.isfinite(e_cav):
        return dict(ok=False, reason="nonfinite_capital", cond2=cond2)

    out = dict(
        ok=True,
        E=e_cav,
        P=p_mat,
        Q=q_mat,
        q1=q1,
        s_ones=s_ones,
        d_min=float(np.min(d)),
        cond2=cond2,
        K=k_mat,
    )
    if need_grad:
        # Shared symmetrized cavity response R = (1/N) (sym(P D P G_Y P) - P W P)
        if g_y is not None:
            t1 = p_mat @ (inv_d2[:, None] * pgp)
        else:
            p_du = p_mat @ (u_mat * inv_d2[:, None])
            t1 = p_du @ u_mat.T
        t1 = 0.5 * (t1 + t1.T)
        w = u_sq * inv_d2 / d
        t2 = (p_mat * w[None, :]) @ p_mat
        t2 = 0.5 * (t2 + t2.T)
        r_mat = (t1 - t2) / float(n)
        flat = _prepare_b_flat(b_tt) if b_flat is None else b_flat
        c = np.empty(N_CHANNELS, dtype=np.float64)
        c[0] = float(np.trace(r_mat))
        c[1:] = flat @ r_mat.ravel()
        if not np.all(np.isfinite(c)):
            return dict(ok=False, reason="nonfinite_drive", cond2=cond2)
        out["c"] = c
        out["euler_res"] = float(np.dot(WEIGHTS * x, c))
    return out


def eval_single_kernel_cavity(k_tt, lam, y_tilde, *, g_y=None):
    """Evaluate exact normalized projected PRESS = -2 * E_cav(K + lam I, y_tilde) for a single PSD kernel."""
    n = k_tt.shape[0]
    m_mat = 0.5 * (k_tt + k_tt.T)
    m_mat = m_mat.copy()
    m_mat.flat[:: n + 1] += float(lam)
    cf = cho_factor(m_mat, lower=True, check_finite=False)
    q_mat = cho_solve(cf, np.eye(n, dtype=np.float64), check_finite=False)
    q_mat = 0.5 * (q_mat + q_mat.T)
    q1 = np.sum(q_mat, axis=1)
    s_ones = float(np.sum(q1))
    p_mat = q_mat - np.outer(q1, q1) / s_ones
    p_mat = 0.5 * (p_mat + p_mat.T)
    d = np.diag(p_mat)
    require(np.all(d > 0.0), f"Nonpositive cavity diag in single-kernel eval at lam={lam}")
    if g_y is not None:
        u_sq = np.einsum("ij,jk,ki->i", p_mat, g_y, p_mat)
    else:
        u_mat = p_mat @ y_tilde
        u_sq = np.sum(u_mat * u_mat, axis=1)
    press = float(np.mean(u_sq / (d * d)))
    return press, -0.5 * press


def predict_single_kernel_readout(k_tt, k_qt, lam, y_tr):
    """Exact projected unpenalized-intercept readout b + k_qt P y_tr and charge (K_tt P, K_qt P) for one kernel."""
    n = k_tt.shape[0]
    k_sym = 0.5 * (k_tt + k_tt.T)
    m_mat = k_sym.copy()
    m_mat.flat[:: n + 1] += float(lam)
    cf = cho_factor(m_mat, lower=True, check_finite=False)
    q_mat = cho_solve(cf, np.eye(n, dtype=np.float64), check_finite=False)
    q_mat = 0.5 * (q_mat + q_mat.T)
    q1 = np.sum(q_mat, axis=1)
    s_ones = float(np.sum(q1))
    p_mat = q_mat - np.outer(q1, q1) / s_ones
    p_mat = 0.5 * (p_mat + p_mat.T)

    y_arr = np.asarray(y_tr, dtype=np.float64)
    is_1d = y_arr.ndim == 1
    y2 = y_arr[:, None] if is_1d else y_arr
    b = (q1 @ y2) / s_ones
    alpha = p_mat @ y2
    pred = b[None, :] + k_qt @ alpha
    u_ref = k_sym @ p_mat
    u_q = k_qt @ p_mat
    return (pred[:, 0] if is_1d else pred), u_ref, u_q


def predict_cavity_readout(x, b_tt, b_qt, y_tr):
    """Exact evolved projected-precision readout b + k_q(x) P(x) Y and screened charge (K_tt(x) P(x), K_qt(x) P(x))."""
    x = np.asarray(x, dtype=np.float64)
    require(np.all(np.isfinite(x)) and np.all(x > AMP_MIN_TOL), "Invalid state in predict_cavity_readout")
    k_tt = np.tensordot(WEIGHTS[1:] * x[1:], b_tt, axes=(0, 0))
    k_tt = 0.5 * (k_tt + k_tt.T)
    k_qt = np.tensordot(WEIGHTS[1:] * x[1:], b_qt, axes=(0, 0))
    return predict_single_kernel_readout(k_tt, k_qt, x[0], y_tr)


def _clr_rhs(x, c, eta=ETA):
    r0 = bessel_r0(x)
    wr0 = WEIGHTS * r0
    mu = float(np.dot(wr0, c) / np.sum(wr0))
    dx = eta * r0 * (c - mu)
    return dx, mu


def _gamma_only_state(u, p_fixed):
    x = np.empty(N_CHANNELS, dtype=np.float64)
    x[0] = float(u)
    x[1:] = (BUDGET - float(u)) * p_fixed / WEIGHTS[1:]
    return x


def _gamma_only_rhs(u, c, p_fixed, eta=ETA):
    x = _gamma_only_state(u, p_fixed)
    r0 = bessel_r0(x)
    delta_c = float(c[0] - np.dot(p_fixed, c[1:]))
    denom = float(1.0 / r0[0] + np.sum((p_fixed * p_fixed) / (WEIGHTS[1:] * r0[1:])))
    return float(eta * delta_c / denom)


def _mix_only_rhs(x, c, eta=ETA):
    r0_c = bessel_r0(x[1:])
    wr0 = WEIGHTS[1:] * r0_c
    mu = float(np.dot(wr0, c[1:]) / np.sum(wr0))
    dx = np.zeros(N_CHANNELS, dtype=np.float64)
    dx[1:] = eta * r0_c * (c[1:] - mu)
    return dx, mu


def _integrate_segment_core(
    x_start,
    b_tt,
    y_tilde,
    *,
    mode="live",
    horizon=HORIZON,
    steps=STEPS,
    eta=ETA,
    checkpoints=None,
    p_fixed=None,
    c_frozen=None,
    check_cond=True,
):
    """Deterministic explicit midpoint integrator with certified step-bisection (zero clamping/renormalization)."""
    x = np.asarray(x_start, dtype=np.float64).copy()
    b_flat = _prepare_b_flat(b_tt)
    g_y = _prepare_target_gram(y_tilde)
    require(np.all(x > AMP_MIN_TOL), f"Non-interior start state for mode={mode}")
    require(abs(float(np.dot(WEIGHTS, x)) - BUDGET) <= BUDGET_TOL, "Start budget mismatch")

    if mode == "gamma_only":
        require(p_fixed is not None and abs(float(np.sum(p_fixed)) - 1.0) <= 1e-12, "Invalid p_fixed")

    st = eval_projected_cavity(x, b_tt, y_tilde, b_flat=b_flat, g_y=g_y, need_grad=True, check_cond=check_cond)
    require(st["ok"], f"Start evaluation failed for mode={mode}: {st.get('reason')}")
    c_start = st["c"].copy() if c_frozen is None else np.asarray(c_frozen, dtype=np.float64).copy()

    def potential_val(x_vec, ev_st):
        if mode == "shadow":
            return float(np.dot(WEIGHTS * x_vec, c_start))
        return float(ev_st["E"])

    def velocity(x_vec, ev_st):
        if mode == "live":
            dx, _ = _clr_rhs(x_vec, ev_st["c"], eta=eta)
            return dx
        if mode == "shadow":
            dx, _ = _clr_rhs(x_vec, c_start, eta=eta)
            return dx
        if mode == "mix_only":
            dx, _ = _mix_only_rhs(x_vec, ev_st["c"], eta=eta)
            return dx
        if mode == "gamma_only":
            du = _gamma_only_rhs(float(x_vec[0]), ev_st["c"], p_fixed, eta=eta)
            dx = np.empty(N_CHANNELS, dtype=np.float64)
            dx[0] = du
            dx[1:] = -du * p_fixed / WEIGHTS[1:]
            return dx
        raise ValueError(f"Unknown mode: {mode}")

    cur_pot = potential_val(x, st)
    cur_E = float(st["E"])
    dt_nom = float(horizon) / float(steps)

    ckpt_set = set(checkpoints) if checkpoints is not None else set()
    ckpt_states = {}
    if 0 in ckpt_set:
        ckpt_states[0] = dict(t=0.0, x=x.copy(), E=cur_E, pot=cur_pot)

    # Diagnostic trackers
    max_budget_err = abs(float(np.dot(WEIGHTS, x)) - BUDGET)
    min_amp = float(np.min(x))
    min_d = float(st["d_min"])
    max_cond = float(st["cond2"]) if st["cond2"] is not None else 0.0
    max_euler_res = abs(float(st["euler_res"]))
    min_pot_step = 0.0
    total_substeps = 0
    total_bisections = 0
    certified = True
    fail_reason = None

    def advance_substep(x_cur, st_cur, pot_cur, h, depth):
        nonlocal total_substeps, total_bisections, max_budget_err, min_amp, min_d, max_cond, max_euler_res, min_pot_step
        # Explicit midpoint step of size h
        v0 = velocity(x_cur, st_cur)
        x_mid = x_cur + 0.5 * h * v0
        ok_mid = (
            np.all(np.isfinite(x_mid))
            and np.all(x_mid > AMP_MIN_TOL)
            and abs(float(np.dot(WEIGHTS, x_mid)) - BUDGET) <= BUDGET_TOL
        )
        st_mid = None
        if ok_mid:
            if mode == "shadow":
                v_mid = velocity(x_mid, st_cur)
                x_nxt = x_cur + h * v_mid
            else:
                st_mid = eval_projected_cavity(
                    x_mid, b_tt, y_tilde, b_flat=b_flat, g_y=g_y, need_grad=True, check_cond=False
                )
                ok_mid = bool(st_mid["ok"])
                if ok_mid:
                    v_mid = velocity(x_mid, st_mid)
                    x_nxt = x_cur + h * v_mid
        if (
            ok_mid
            and float(np.max(np.abs(h * (v_mid - v0)))) <= LOCAL_STEP_TOL
            and float(np.max(np.abs(h * (v_mid - v0)) / x_cur)) <= LOCAL_REL_TOL
        ):
            ok_nxt = (
                np.all(np.isfinite(x_nxt))
                and np.all(x_nxt > AMP_MIN_TOL)
                and abs(float(np.dot(WEIGHTS, x_nxt)) - BUDGET) <= BUDGET_TOL
            )
            if ok_nxt:
                st_nxt = eval_projected_cavity(
                    x_nxt, b_tt, y_tilde, b_flat=b_flat, g_y=g_y, need_grad=(mode != "shadow"), check_cond=check_cond
                )
                if st_nxt["ok"]:
                    pot_nxt = potential_val(x_nxt, st_nxt)
                    if pot_nxt >= pot_cur - ASCENT_TOL:
                        total_substeps += 1
                        dpot_sub = float(pot_nxt - pot_cur)
                        max_budget_err = max(max_budget_err, abs(float(np.dot(WEIGHTS, x_nxt)) - BUDGET))
                        min_amp = min(min_amp, float(np.min(x_nxt)))
                        min_d = min(min_d, float(st_nxt["d_min"]))
                        if st_nxt["cond2"] is not None:
                            max_cond = max(max_cond, float(st_nxt["cond2"]))
                        if "euler_res" in st_nxt:
                            max_euler_res = max(max_euler_res, abs(float(st_nxt["euler_res"])))
                        min_pot_step = min(min_pot_step, dpot_sub)
                        return True, x_nxt, st_nxt, pot_nxt, dpot_sub
        if depth >= MAX_BISECT:
            return False, x_cur, st_cur, pot_cur, 0.0
        total_bisections += 1
        ok1, x1, st1, pot1, dp1 = advance_substep(x_cur, st_cur, pot_cur, 0.5 * h, depth + 1)
        if not ok1:
            return False, x1, st1, pot1, dp1
        ok2, x2, st2, pot2, dp2 = advance_substep(x1, st1, pot1, 0.5 * h, depth + 1)
        return ok2, x2, st2, pot2, min(dp1, dp2)

    t_cur = 0.0
    for step_idx in range(1, int(steps) + 1):
        ok, x, st, cur_pot, _ = advance_substep(x, st, cur_pot, dt_nom, 0)
        if not ok:
            certified = False
            fail_reason = f"bisection_exhausted_at_step_{step_idx}"
            break
        t_cur = float(step_idx) * dt_nom
        cur_E = float(st["E"])

        # Check integer checkpoint time match (exact when horizon == steps or multiples)
        t_round = int(round(t_cur))
        if abs(t_cur - float(t_round)) <= 1e-9 and t_round in ckpt_set:
            ckpt_states[t_round] = dict(t=t_cur, x=x.copy(), E=cur_E, pot=cur_pot)

    # Final full gradient evaluation for shadow mode too
    if certified and mode == "shadow":
        st_end = eval_projected_cavity(x, b_tt, y_tilde, b_flat=b_flat, g_y=g_y, need_grad=True, check_cond=check_cond)
        if not st_end["ok"]:
            certified = False
            fail_reason = f"shadow_end_invalid_{st_end.get('reason')}"
        else:
            st = st_end
            max_euler_res = max(max_euler_res, abs(float(st["euler_res"])))

    s_chem = float(BUDGET - x[0])
    lam = float(x[0] / s_chem)
    p_comp = (WEIGHTS[1:] * x[1:]) / s_chem

    return dict(
        mode=mode,
        certified=bool(certified),
        fail_reason=fail_reason,
        x_start=np.asarray(x_start, dtype=np.float64).copy(),
        x_end=x.copy(),
        p_end=p_comp,
        lambda_end=lam,
        E_start=float(
            eval_projected_cavity(x_start, b_tt, y_tilde, b_flat=b_flat, g_y=g_y, need_grad=False, check_cond=False)["E"]
        ),
        E_end=float(cur_E),
        pot_end=float(cur_pot),
        c_start=c_start,
        checkpoints=ckpt_states,
        steps_nominal=int(steps),
        total_substeps=int(total_substeps),
        total_bisections=int(total_bisections),
        max_budget_err=float(max_budget_err),
        min_amp=float(min_amp),
        min_cavity_diag=float(min_d),
        max_cond2=float(max_cond),
        max_euler_res=float(max_euler_res),
        min_pot_step=float(min_pot_step),
    )


def evolve_cavity_clr(
    b_tt,
    y_tr,
    *,
    mode="live",
    x_start=None,
    horizon=HORIZON,
    steps=STEPS,
    refine=True,
    refine_steps=REFINE_STEPS,
    checkpoints=None,
    p_fixed=None,
    check_cond=True,
):
    """Run certified Onsager Cavity CLR (live, gamma_only, mix_only, or shadow) with optional 2x step refinement."""
    y_tilde, sy = normalize_target_field(y_tr)
    if x_start is None:
        x0 = np.full(N_CHANNELS, AMP_INIT, dtype=np.float64)
    else:
        x0 = np.asarray(x_start, dtype=np.float64).copy()

    if mode == "gamma_only" and p_fixed is None:
        s0 = float(BUDGET - x0[0])
        p_fixed = (WEIGHTS[1:] * x0[1:]) / s0

    nom = _integrate_segment_core(
        x0,
        b_tt,
        y_tilde,
        mode=mode,
        horizon=horizon,
        steps=steps,
        checkpoints=checkpoints,
        p_fixed=p_fixed,
        check_cond=check_cond,
    )
    nom["target_scale"] = float(sy)
    nom["refine_checked"] = False
    nom["refine_dx_inf"] = None
    nom["refine_dE"] = None
    nom["refine_dpot"] = None

    if refine and nom["certified"]:
        ref = _integrate_segment_core(
            x0,
            b_tt,
            y_tilde,
            mode=mode,
            horizon=horizon,
            steps=refine_steps,
            checkpoints=None,
            p_fixed=p_fixed,
            c_frozen=nom["c_start"] if mode == "shadow" else None,
            check_cond=check_cond,
        )
        nom["refine_checked"] = True
        dx_inf = float(np.max(np.abs(ref["x_end"] - nom["x_end"])))
        dE = float(abs(ref["E_end"] - nom["E_end"]))
        dpot = float(abs(ref["pot_end"] - nom["pot_end"]))
        nom["refine_dx_inf"] = dx_inf
        nom["refine_dE"] = dE
        nom["refine_dpot"] = dpot
        if (not ref["certified"]) or (dx_inf > REFINE_X_TOL) or (dE > REFINE_E_TOL):
            nom["certified"] = False
            nom["fail_reason"] = (
                f"refinement_failed(ref_ok={ref['certified']},dx={dx_inf:.2e},dE={dE:.2e})"
            )
    return nom


def run_sham_trajectories(
    b_tt,
    y_tr,
    seed,
    *,
    n_shams=N_SHAMS,
    x_start=None,
    horizon=HORIZON,
    steps=STEPS,
    refine=True,
    refine_steps=REFINE_STEPS,
    checkpoints=None,
    check_cond=True,
):
    """Run n_shams deterministic reference-row-permuted cavity CLR trajectories (restoring true y_tr only at readout)."""
    n_tr = b_tt.shape[1]
    rng = np.random.default_rng(int(seed))
    y_arr = np.asarray(y_tr, dtype=np.float64)
    runs = []
    for k in range(int(n_shams)):
        perm = rng.permutation(n_tr)
        # Ensure non-identity permutation
        if np.array_equal(perm, np.arange(n_tr)):
            perm = np.roll(perm, 1)
        y_perm = y_arr[perm]
        res = evolve_cavity_clr(
            b_tt,
            y_perm,
            mode="live",
            x_start=x_start,
            horizon=horizon,
            steps=steps,
            refine=refine,
            refine_steps=refine_steps,
            checkpoints=checkpoints,
            check_cond=check_cond,
        )
        require(
            res["certified"] and ((not refine) or res["refine_checked"]),
            f"Sham trajectory {k} failed certification: {res.get('fail_reason')}",
        )
        runs.append(res)
    return runs


def _mean_zero_basis(n):
    """Exact explicit orthonormal basis Q_orth (N, N - 1) of 1^perp via Householder reflection of e_0 -> -1/sqrt(N)."""
    u1 = np.full(n, 1.0 / np.sqrt(float(n)), dtype=np.float64)
    w = u1.copy()
    w[0] += 1.0
    beta = 2.0 / float(np.dot(w, w))
    h_mat = np.eye(n, dtype=np.float64) - beta * np.outer(w, w)
    return np.ascontiguousarray(h_mat[:, 1:], dtype=np.float64)


def fit_kridge_loocv(k_tt, y_tr, *, log10_lo=-6.0, log10_hi=6.0, n_grid=241):
    """Deterministic global 1D minimization of exact normalized projected PRESS over log10(lam) in [-6, 6].

    Diagonalizes K strictly inside an explicit Householder orthonormal basis of 1^perp (valid even for
    rank-deficient PSD kernels with multi-dimensional nullspace), then verifies exact Float64 Cholesky parity at lam*.
    """
    from scipy.linalg import eigh

    y_tilde, _ = normalize_target_field(y_tr)
    n = k_tt.shape[0]
    k_sym = 0.5 * (k_tt + k_tt.T)

    q_orth = _mean_zero_basis(n)  # (N, N - 1), exact Q^T Q = I, 1^T Q = 0
    k_sub = q_orth.T @ (k_sym @ q_orth)
    k_sub = 0.5 * (k_sub + k_sub.T)
    ev_sub, u_sub = eigh(k_sub)
    sig = np.maximum(ev_sub, 0.0)
    v_sub = q_orth @ u_sub  # (N, N - 1)
    v_sub_sq = v_sub * v_sub

    # Precompute projected target representation Z = V^T y_tilde (or reduced square root of G_Y when D > N)
    g_y = _prepare_target_gram(y_tilde)
    if g_y is not None:
        # Exact spectral square root of V^T G_Y V -> (N - 1, N - 1)
        g_sub = v_sub.T @ (g_y @ v_sub)
        g_sub = 0.5 * (g_sub + g_sub.T)
        ev_g, vec_g = eigh(g_sub)
        z_sub = vec_g * np.sqrt(np.maximum(ev_g, 0.0))[None, :]
    else:
        z_sub = v_sub.T @ y_tilde  # (N - 1, D)

    def obj(log_lam):
        lam = 10.0 ** float(log_lam)
        inv_s = 1.0 / (sig + lam)
        d = v_sub_sq @ inv_s
        u = v_sub @ (inv_s[:, None] * z_sub)
        u_sq = np.sum(u * u, axis=1)
        return float(np.mean(u_sq / (d * d)))

    grid = np.linspace(float(log10_lo), float(log10_hi), int(n_grid), dtype=np.float64)
    vals = np.array([obj(g) for g in grid], dtype=np.float64)

    candidates = [(float(grid[i]), float(vals[i])) for i in range(len(grid))]
    for i in range(1, len(grid) - 1):
        if vals[i] <= vals[i - 1] + 1e-12 and vals[i] <= vals[i + 1] + 1e-12:
            res = minimize_scalar(
                obj,
                bounds=(float(grid[i - 1]), float(grid[i + 1])),
                method="bounded",
                options={"xatol": 1e-7, "maxiter": 60},
            )
            candidates.append((float(res.x), float(res.fun)))
    if vals[0] <= vals[1] + 1e-12:
        res = minimize_scalar(obj, bounds=(float(grid[0]), float(grid[1])), method="bounded", options={"xatol": 1e-7})
        candidates.append((float(res.x), float(res.fun)))
    if vals[-1] <= vals[-2] + 1e-12:
        res = minimize_scalar(obj, bounds=(float(grid[-2]), float(grid[-1])), method="bounded", options={"xatol": 1e-7})
        candidates.append((float(res.x), float(res.fun)))

    best_press = min(v for _, v in candidates)
    near_best = [(lg, v) for lg, v in candidates if v <= best_press + 1e-12]
    best_log, best_v = min(near_best, key=lambda pair: (abs(pair[0]), pair[0]))
    lam_star = float(10.0 ** best_log)

    # Exact Float64 Cholesky parity verification at lam*
    press_chol, e_chol = eval_single_kernel_cavity(k_sym, lam_star, y_tilde, g_y=g_y)
    require(abs(press_chol - best_v) <= 1e-8 * max(1.0, abs(press_chol)),
            f"fit_kridge_loocv spectral/Cholesky mismatch: {press_chol} vs {best_v}")
    return dict(
        lam=lam_star,
        log10_lam=float(best_log),
        press=float(press_chol),
        E_cav=float(e_chol),
    )


def fit_kta_static(b_tt, b_qt, y_tr):
    """Reference-only centered KTA mixture p_l proportional to max(0, <H B_l H, H G_Y H>_F / norms) + own LOO-CV lam*."""
    y_tilde, _ = normalize_target_field(y_tr)
    # y_tilde is already centered, so H G_Y H = y_tilde @ y_tilde.T
    g_y = y_tilde @ y_tilde.T
    g_norm = float(np.linalg.norm(g_y, ord="fro"))
    require(g_norm > 1e-12, "Degenerate target Gram in fit_kta_static")

    scores = np.zeros(N_CHEM, dtype=np.float64)
    for l in range(N_CHEM):
        b = b_tt[l]
        r_m = np.mean(b, axis=1, keepdims=True)
        c_m = np.mean(b, axis=0, keepdims=True)
        g_m = float(np.mean(b))
        bc = b - r_m - c_m + g_m
        b_norm = float(np.linalg.norm(bc, ord="fro"))
        if b_norm > 1e-12:
            # <H B_l H, H G_Y H>_F = Tr(bc @ y_tilde @ y_tilde.T) = sum((bc @ y_tilde) * y_tilde)
            ip = float(np.sum((bc @ y_tilde) * y_tilde))
            scores[l] = max(0.0, ip / (b_norm * g_norm))

    s_sum = float(np.sum(scores))
    if s_sum > 1e-12:
        p = scores / s_sum
    else:
        p = np.full(N_CHEM, 1.0 / float(N_CHEM), dtype=np.float64)

    k_tt = np.tensordot(p, b_tt, axes=(0, 0))
    k_tt = 0.5 * (k_tt + k_tt.T)
    k_qt = np.tensordot(p, b_qt, axes=(0, 0))
    loocv = fit_kridge_loocv(k_tt, y_tr)
    return dict(
        p=p,
        kta_scores=scores,
        k_tt=k_tt,
        k_qt=k_qt,
        lam=loocv["lam"],
        log10_lam=loocv["log10_lam"],
        press=loocv["press"],
        E_cav=loocv["E_cav"],
    )


def summarize_trajectory(traj):
    """Compact JSON-serializable summary of a certified Onsager Cavity CLR trajectory."""
    return dict(
        mode=traj["mode"],
        certified=bool(traj["certified"]),
        fail_reason=traj["fail_reason"],
        x_end=[float(v) for v in traj["x_end"]],
        p_end=[float(v) for v in traj["p_end"]],
        lambda_end=float(traj["lambda_end"]),
        E_start=float(traj["E_start"]),
        E_end=float(traj["E_end"]),
        pot_end=float(traj["pot_end"]),
        steps_nominal=int(traj["steps_nominal"]),
        total_substeps=int(traj["total_substeps"]),
        total_bisections=int(traj["total_bisections"]),
        max_budget_err=float(traj["max_budget_err"]),
        min_amp=float(traj["min_amp"]),
        min_cavity_diag=float(traj["min_cavity_diag"]),
        max_cond2=float(traj["max_cond2"]),
        max_euler_res=float(traj["max_euler_res"]),
        min_pot_step=float(traj["min_pot_step"]),
        refine_checked=bool(traj["refine_checked"]),
        refine_dx_inf=None if traj["refine_dx_inf"] is None else float(traj["refine_dx_inf"]),
        refine_dE=None if traj["refine_dE"] is None else float(traj["refine_dE"]),
    )
