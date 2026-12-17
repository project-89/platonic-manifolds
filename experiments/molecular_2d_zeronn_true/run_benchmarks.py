"""Execute M2D-L12 benchmarks B1-B5 across true Coherence Capital + Gauge + Fiber-Bundle ZeroNN manifolds.

Zero neural networks, zero SGD, zero LLM weights. Pure NumPy/SciPy on CPU.
"""
from __future__ import annotations

import argparse
from hashlib import file_digest
import json
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
from scipy.linalg import svd
from tokenizers import Tokenizer

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.molecular_2d_llm_positions.prepare import (
    CELLS,
    ELEMENTS,
    GROUPS,
    L9_PRIMARY,
    L10_SETS,
    POSITIONS,
    WORDS,
    git_head_clean,
    make_position_variants,
    verify_manifest,
)
from experiments.molecular_2d_llm_positions.run_gpu import (
    AXES,
    N_PERM,
    SITES,
    TOL,
    credit,
    fit_procrustes,
    pca_chart,
    ring_metric_distances,
    score_margins,
    site_axes,
    unit,
    within_element_shuffle,
)
from zero_nn.fiber_bundle_lm import build_centered_semantic_atlas
from zero_nn.procrustes_gauge import (
    relax_spherical_nematic_batch_diagnostics,
    transport_sentence_bidirectional_gauge,
)
from zero_nn.sparse_coherence_capital import embed_sentence_coherence_capital

TIER = "PRELIMINARY / EXPLORATORY"
SEED = 892201
ALPHA_GAUGE = 0.45
GAMMA_NEM_RELAX = 0.25
RELAX_STEPS = 6
N_RANDOM_TABLES = 16


def digest(path: Path) -> str:
    with path.open("rb") as f:
        return file_digest(f, "sha256").hexdigest()


def sif_weights_from_freq(freq: np.ndarray, a: float = 1e-4) -> np.ndarray:
    p = (freq.astype(np.float64) + 0.5) / (float(freq.sum()) + 0.5 * len(freq))
    return a / (a + p)


def encode_sentences_gpt2(tok: Tokenizer, sentences: list[str]) -> list[list[int]]:
    # Exact L8/L9/L10 leading-space GPT-2 ByteLevel convention.
    return [tok.encode(" " + s, add_special_tokens=False).ids for s in sentences]


def build_raw_l8_full_sentences() -> tuple[list[str], dict[str, np.ndarray]]:
    """Build exact Figure-1 / L8 same-multiset full sentences (forward & reversed clause orders)."""
    sents = []
    idx_map = {}
    for g_idx, g in enumerate(GROUPS):
        a_pos, b_pos = (int(k) for k in g.split("-"))
        wa, wb = WORDS[a_pos], WORDS[b_pos]
        # Order 0 (forward): present at X and absent from Y.
        f0 = f"The halogen is present at the {wa} position and absent from the {wb} position."
        f1 = f"The halogen is present at the {wb} position and absent from the {wa} position."
        # Order 1 (reversed): absent from Y and present at X.
        r0 = f"The halogen is absent from the {wb} position and present at the {wa} position."
        r1 = f"The halogen is absent from the {wa} position and present at the {wb} position."
        base = len(sents)
        sents.extend([f0, f1, r0, r1])
        idx_map[g] = np.array([base, base + 1, base + 2, base + 3], dtype=np.int32)
    return sents, idx_map


def embed_batch_all_modes(
    token_id_lists: list[list[int]],
    atlas_npz: dict[str, np.ndarray],
    w_sif: np.ndarray,
    modes: list[str],
) -> tuple[dict[str, np.ndarray], dict[str, dict]]:
    """Compute all pure-physics ZeroNN sentence representations on one CC_dirJW + Gauge atlas.

    Uses exact full active concatenated covariance C_act = (Z_act^T Z_act) / N_act (trace == 1.0,
    preserving U-W cross-covariances) matching atlas_v2_1b_multidomain's cc_cov convention.
    """
    Z = atlas_npz["Z_concat"].astype(np.float64, copy=False)
    U = atlas_npz["U_out"].astype(np.float64, copy=False)
    W = atlas_npz["W_in"].astype(np.float64, copy=False)
    d_fib = U.shape[1]

    act_mask = np.asarray(atlas_npz["has_out"], dtype=bool) | np.asarray(atlas_npz["has_in"], dtype=bool)
    Z_act = Z[act_mask]
    if len(Z_act) == 0:
        raise ValueError("No active rows in Z_concat")
    C_act = (Z_act.T @ Z_act) / float(len(Z_act))

    # Centered semantic base atlas (Paper 4 §5.1 build_centered_semantic_atlas).
    freq = atlas_npz["freq"].astype(np.float64)
    U_sem, _, _ = build_centered_semantic_atlas(U, freq)
    W_sem, _, _ = build_centered_semantic_atlas(W, freq)
    Z_sem = np.hstack([U_sem.astype(np.float64), W_sem.astype(np.float64)]) / np.sqrt(2.0)

    tok_to_slot = atlas_npz["tok_to_slot"]
    R_fp, R_bp = atlas_npz["R_fwd_proc"], atlas_npz["R_bwd_proc"]
    R_fa, R_ba = atlas_npz["R_fwd_ab"], atlas_npz["R_bwd_ab"]
    R_fm, R_bm = atlas_npz["R_fwd_perm"], atlas_npz["R_bwd_perm"]

    n = len(token_id_lists)
    out: dict[str, np.ndarray] = {}
    relax_diag: dict[str, dict] = {"C_act_trace": float(np.trace(C_act)), "n_active_rows": int(len(Z_act))}

    def _base_topic_vecs() -> np.ndarray:
        arr = np.empty((n, 2 * d_fib), dtype=np.float64)
        for i, ids in enumerate(token_id_lists):
            arr[i] = embed_sentence_coherence_capital(ids, Z_sem, tok_weights=w_sif, mode="sif_consensus")
        return arr

    base_topic = _base_topic_vecs() if any(m.startswith("cc_fiber_bundle") for m in modes) else None

    for mode in modes:
        if mode == "cc_dirjw_sif":
            vecs = np.stack(
                [embed_sentence_coherence_capital(ids, Z, tok_weights=w_sif, mode="sif_consensus") for ids in token_id_lists],
                axis=0,
            )
            out[mode] = vecs
        elif mode == "cc_dirjw_frozen_bath":
            vecs = np.stack(
                [
                    embed_sentence_coherence_capital(
                        ids,
                        Z,
                        tok_weights=w_sif,
                        mode="frozen_bath",
                        bath_cov=C_act,
                        bath_rep_scale=0.5,
                        query_steps=20,
                    )
                    for ids in token_id_lists
                ],
                axis=0,
            )
            out[mode] = vecs
            if "cc_dirjw_sif" in out:
                disp = np.linalg.norm(vecs - out["cc_dirjw_sif"], axis=1)
                relax_diag[mode] = {
                    "mean_l2_disp_from_sif": float(disp.mean()),
                    "min_l2_disp_from_sif": float(disp.min()),
                    "frac_moved": float(np.mean(disp > 1e-9)),
                }
        elif mode == "cc_dirjw_ordered_uv":
            vecs = np.stack(
                [
                    embed_sentence_coherence_capital(
                        ids,
                        Z,
                        tok_weights=w_sif,
                        mode="ordered_uv_phase",
                        bath_cov=C_act,
                        bath_rep_scale=0.25,
                        query_steps=10,
                        order_weight=0.5,
                    )
                    for ids in token_id_lists
                ],
                axis=0,
            )
            out[mode] = vecs
        elif mode == "cc_dirjw_ordered_causal":
            vecs = np.stack(
                [
                    embed_sentence_coherence_capital(
                        ids,
                        Z,
                        tok_weights=w_sif,
                        mode="ordered_causal",
                        bath_cov=C_act,
                        bath_rep_scale=0.25,
                        query_steps=10,
                        U_out=U,
                        W_in=W,
                        order_weight=0.5,
                    )
                    for ids in token_id_lists
                ],
                axis=0,
            )
            out[mode] = vecs
        elif mode in (
            "cc_procrustes_gauge_relax",
            "cc_fiber_bundle",
            "cc_fiber_bundle_abelian",
            "cc_fiber_bundle_identity",
            "cc_fiber_bundle_permuted",
        ):
            if mode in ("cc_procrustes_gauge_relax", "cc_fiber_bundle"):
                rf, rb, id_mode = R_fp, R_bp, False
            elif mode == "cc_fiber_bundle_abelian":
                rf, rb, id_mode = R_fa, R_ba, False
            elif mode == "cc_fiber_bundle_identity":
                rf, rb, id_mode = None, None, True
            else:
                rf, rb, id_mode = R_fm, R_bm, False

            g_raw = np.stack(
                [
                    transport_sentence_bidirectional_gauge(
                        ids,
                        U,
                        W,
                        tok_to_slot,
                        rf,
                        rb,
                        alpha_gauge=ALPHA_GAUGE,
                        pool="mean",
                        identity_mode=id_mode,
                    )
                    for ids in token_id_lists
                ],
                axis=0,
            )
            # Active backtracking spherical nematic relaxation on the gauge field.
            rel = relax_spherical_nematic_batch_diagnostics(
                g_raw, C_act, gamma_nem=GAMMA_NEM_RELAX, steps=RELAX_STEPS
            )
            if rel["n_energy_increases"] != 0:
                raise RuntimeError(f"Spherical relaxation increased energy: {rel}")
            g_rel = rel["Z"]
            relax_diag[mode] = {
                "mean_displacement": rel["mean_displacement"],
                "mean_energy_drop": rel["mean_energy_drop"],
                "frac_rows_moved": rel["frac_rows_moved"],
                "n_energy_increases": rel["n_energy_increases"],
            }
            if mode == "cc_procrustes_gauge_relax":
                out[mode] = g_rel
            else:
                # Fiber-Bundle B (+) F on S^{4d-1}.
                out[mode] = unit(np.hstack([base_topic, g_rel]))
        else:
            raise ValueError(f"Unknown mode: {mode}")
    return out, relax_diag


def embed_1b_atlas(
    token_id_lists: list[list[int]],
    atlas_1b_path: Path,
) -> tuple[dict[str, np.ndarray], dict[str, dict]]:
    """Embed sentences using the locked 1B multi-domain Coherence Capital atlas (z_cc_d512, 0 SVD).

    NOTE: cc_cov_d512 already stores Z^T Z / V (trace ~1.0); pass directly without dividing again.
    """
    with np.load(atlas_1b_path) as z:
        Z_cc = z["z_cc_d512"].astype(np.float64)
        C_cc = z["cc_cov_d512"].astype(np.float64)
        p1 = z["p1"].astype(np.float64)
    w_sif = 1e-4 / (1e-4 + p1)
    d = Z_cc.shape[1] // 2
    u_raw = Z_cc[:, :d]
    w_raw = Z_cc[:, d:]
    u_nrm = np.linalg.norm(u_raw, axis=1, keepdims=True)
    w_nrm = np.linalg.norm(w_raw, axis=1, keepdims=True)
    U_out = np.where(u_nrm > 1e-12, u_raw / np.maximum(u_nrm, 1e-12), 0.0)
    W_in = np.where(w_nrm > 1e-12, w_raw / np.maximum(w_nrm, 1e-12), 0.0)

    out = {}
    diag = {"cc_cov_trace": float(np.trace(C_cc))}
    for mode in ("sif_consensus", "frozen_bath", "ordered_uv_phase", "ordered_causal"):
        vecs = np.stack(
            [
                embed_sentence_coherence_capital(
                    ids,
                    Z_cc,
                    tok_weights=w_sif,
                    mode=mode,
                    bath_cov=C_cc,
                    bath_rep_scale=0.5 if mode == "frozen_bath" else 0.25,
                    query_steps=20 if mode == "frozen_bath" else 10,
                    U_out=U_out if mode == "ordered_causal" else None,
                    W_in=W_in if mode == "ordered_causal" else None,
                    order_weight=0.5,
                )
                for ids in token_id_lists
            ],
            axis=0,
        )
        out[f"1b_cc_{mode}"] = vecs
    disp_fb = np.linalg.norm(out["1b_cc_frozen_bath"] - out["1b_cc_sif_consensus"], axis=1)
    diag["1b_cc_frozen_bath"] = {
        "mean_l2_disp_from_sif": float(disp_fb.mean()),
        "min_l2_disp_from_sif": float(disp_fb.min()),
        "frac_moved": float(np.mean(disp_fb > 1e-9)),
    }
    if float(disp_fb.mean()) <= 1e-9:
        raise RuntimeError(f"1B frozen_bath relaxation produced zero displacement: {diag}")
    return out, diag


def load_historical_l4_sif_weights(l4_banks_dir: Path) -> np.ndarray:
    """Exact L4/L8/L9/L10 pooled frequency weights from 20ab_{chemistry,general,physics}.npz."""
    freq = np.zeros(50257, dtype=np.float64)
    for dom in ("chemistry", "general", "physics"):
        p = l4_banks_dir / f"20ab_{dom}.npz"
        if not p.exists():
            raise FileNotFoundError(f"Required historical L4 frequency bank missing: {p}")
        with np.load(p) as z:
            freq += z["freq"].astype(np.float64)
    prob = (freq + 0.5) / (float(freq.sum()) + 0.5 * 50257)
    return 1e-4 / (1e-4 + prob)


def load_historical_l9_ref_support(l9_pack_dir: Path) -> set[int]:
    """Exact set of token IDs retained in the historical L8/L9 reference support filter (79 tokens)."""
    w_path = l9_pack_dir / "weights.npz"
    if not w_path.exists():
        raise FileNotFoundError(f"Required historical L9 pack weights missing: {w_path}")
    with np.load(w_path) as z:
        x_refs = z["x"][:4095]
        ids = z["ids"]
    active = np.any(x_refs != 0.0, axis=0)
    return {int(t) for t in ids[active]}


def embed_old_svd_bow(
    token_id_lists: list[list[int]],
    bank_npz_path: Path,
    w_sif: np.ndarray,
    *,
    ref_count: int = 0,
    ref_support: set[int] | None = None,
) -> np.ndarray:
    """Historical L9/L10 static shifted-PMI SVD (4096D) + SIF BOW baseline."""
    if not bank_npz_path.exists():
        raise FileNotFoundError(f"Required historical SVD bank missing: {bank_npz_path}")
    with np.load(bank_npz_path) as src:
        ids_arr = src["ids"]
        code = src["code"].astype(np.float64)
    h1, h2 = np.hsplit(code, 2)
    h1 = h1 / np.maximum(np.linalg.norm(h1, axis=1, keepdims=True), 1e-12)
    h2 = h2 / np.maximum(np.linalg.norm(h2, axis=1, keepdims=True), 1e-12)
    tab = np.hstack([h1, h2]) / np.sqrt(2.0)
    full = np.zeros((50257, 4096), dtype=np.float64)
    full[ids_arr] = tab
    out = np.empty((len(token_id_lists), 4096), dtype=np.float64)
    for i, seq in enumerate(token_id_lists):
        if ref_support is not None and i < ref_count:
            use = [t for t in seq if t in ref_support]
        else:
            use = seq
        v = np.sum(w_sif[use, None] * full[use], axis=0)
        n = float(np.linalg.norm(v))
        out[i] = v / n if n > 1e-12 else 0.0
    return out


def embed_weighted_counts(
    token_id_lists: list[list[int]],
    w_sif: np.ndarray,
    vocab_ids: np.ndarray,
    *,
    ref_count: int = 0,
    ref_support: set[int] | None = None,
) -> np.ndarray:
    pos = {int(t): i for i, t in enumerate(vocab_ids)}
    mat = np.zeros((len(token_id_lists), len(vocab_ids)), dtype=np.float64)
    for i, seq in enumerate(token_id_lists):
        use = [t for t in seq if t in ref_support] if (ref_support is not None and i < ref_count) else seq
        for tid in use:
            mat[i, pos[tid]] += w_sif[tid]
    return unit(mat)


def embed_random_bow(token_id_lists: list[list[int]], w_sif: np.ndarray, seed: int, dim: int = 256) -> np.ndarray:
    rng = np.random.default_rng(seed)
    used = sorted({tid for seq in token_id_lists for tid in seq})
    table = {tid: unit(rng.standard_normal((1, dim)))[0] for tid in used}
    out = np.empty((len(token_id_lists), dim), dtype=np.float64)
    for i, seq in enumerate(token_id_lists):
        v = np.sum([w_sif[tid] * table[tid] for tid in seq], axis=0)
        out[i] = v / max(float(np.linalg.norm(v)), 1e-12)
    return out


def eval_b1_raw_sentences(
    ref_vecs: np.ndarray,
    raw_sent_vecs: np.ndarray,   # (12, D): 3 groups x [f0, f1, r0, r1]
    l8_mol_ref: np.ndarray,
    l8_mol_test: np.ndarray,     # (768*2, 512)
    l8_mol_fixed: np.ndarray,
    l8_test_group: np.ndarray,   # (768,)
    ref_elem: np.ndarray,
    seed: int = SEED,
) -> dict:
    """B1b: Score RAW same-multiset full sentences (forward & reversed clause orders) with zero role hacks."""
    tr_m, q_m, _, _, _ = pca_chart(l8_mol_ref, l8_mol_test, AXES)
    _, q_f, _, _, _ = pca_chart(l8_mol_ref, l8_mol_fixed, AXES)
    tr_mu, q_mu, q_fu = unit(tr_m), unit(q_m), unit(q_f)

    y_tr, y_pr, y_n, _, _ = pca_chart(ref_vecs, raw_sent_vecs, AXES)
    y_tru = unit(y_tr)
    y_proj = y_pr / y_n  # (12, 32) -> (3, 4, 32)
    y_g = y_proj.reshape(3, 4, AXES)

    # Axis for forward clause order (f0 - f1) and reversed clause order (r0 - r1).
    ax_fwd = (y_g[:, 0, :] - y_g[:, 1, :])[None, :, :]  # (1, 3, 32)
    ax_rev = (y_g[:, 2, :] - y_g[:, 3, :])[None, :, :]  # (1, 3, 32)

    q_real = fit_procrustes(tr_mu, y_tru)
    shuf = within_element_shuffle(np.random.default_rng(seed), ref_elem)
    q_shuf = fit_procrustes(tr_mu, y_tru[shuf])

    # Raw sentence cosine separation (cos(f0, f1) and cos(r0, r1) in full space).
    rs = unit(raw_sent_vecs).reshape(3, 4, -1)
    cos_fwd = float(np.mean(np.sum(rs[:, 0] * rs[:, 1], axis=-1)))
    cos_rev = float(np.mean(np.sum(rs[:, 2] * rs[:, 3], axis=-1)))

    return {
        "cos_fwd_same_multiset": cos_fwd,
        "cos_rev_same_multiset": cos_rev,
        "margins_fwd_live": score_margins(q_mu @ q_real, ax_fwd, l8_test_group)[0].astype(np.float32),
        "margins_rev_live": score_margins(q_mu @ q_real, ax_rev, l8_test_group)[0].astype(np.float32),
        "margins_fwd_fixed": score_margins(q_fu @ q_real, ax_fwd, l8_test_group)[0].astype(np.float32),
        "margins_fwd_shuffle": score_margins(q_mu @ q_shuf, ax_fwd, l8_test_group)[0].astype(np.float32),
    }


def eval_b2_wording(
    ref_vecs_3: np.ndarray,    # (4095, 3, D) for pos variants [2, 3, 4]
    probe_vecs: np.ndarray,    # (75, D): [l9_primary(24), example(3), familiar(3), l10(45)]
    mol: dict[str, np.ndarray],
    run_perms: bool = False,
) -> dict:
    """B2: Molecular -> ZeroNN familiar & unfamiliar wording on 900 fresh L9 pairs."""
    ref_pos = mol["ref_pos"] - 2
    ref_elem = mol["ref_elem"]
    l9_group = mol["l9_group"]
    row_idx = np.arange(len(ref_pos))

    tr_m, q_m, _, _, _ = pca_chart(mol["ref_live"], mol["q_live"], AXES)
    _, q_f, _, _, _ = pca_chart(mol["ref_live"], mol["q_fixed"], AXES)
    tr_mu, q_mu, q_fu = unit(tr_m), unit(q_m), unit(q_f)

    # Registered 15-descriptor control (standardized & rank-matched strictly on L8 refs).
    d_std = mol["ref_desc"].std(axis=0)
    keep_d = d_std > 1e-12
    tr_desc_raw = (mol["ref_desc"][:, keep_d] - mol["ref_desc"][:, keep_d].mean(0)) / d_std[keep_d]
    q_desc_raw = (mol["q_desc"][:, keep_d] - mol["ref_desc"][:, keep_d].mean(0)) / d_std[keep_d]
    _, sd_vals, _ = svd(tr_desc_raw, full_matrices=False)
    k_desc = int(np.sum(sd_vals > sd_vals[0] * 1e-10))
    tr_dp, q_dp, _, _, _ = pca_chart(tr_desc_raw, q_desc_raw, k_desc)
    tr_du, q_du = unit(tr_dp), unit(q_dp)

    ref_true = ref_vecs_3[row_idx, ref_pos]
    y_tr, y_pr, y_n, _, _ = pca_chart(ref_true, probe_vecs, AXES)
    y_tru = unit(y_tr)
    ax_proj = site_axes(y_pr / y_n)  # (25, 3, 32)

    y_tr_d, y_pr_d, y_nd, _, _ = pca_chart(ref_true, probe_vecs, k_desc)
    q_desc_rot = fit_procrustes(tr_du, unit(y_tr_d))
    ax_desc = site_axes(y_pr_d / y_nd)

    q_real = fit_procrustes(tr_mu, y_tru)
    q_shuf = fit_procrustes(tr_mu, y_tru[within_element_shuffle(np.random.default_rng(SEED), ref_elem)])

    # Contrast-specific causal label swaps.
    swap_m = np.empty((25, len(l9_group), 2), dtype=np.float64)
    for g_idx, (a, b) in enumerate(SITES):
        sw_pos = ref_pos.copy()
        sw_pos[ref_pos == a] = b
        sw_pos[ref_pos == b] = a
        ys_tr, ys_pr, ys_n, _, _ = pca_chart(ref_vecs_3[row_idx, sw_pos], probe_vecs, AXES)
        q_sw = fit_procrustes(tr_mu, unit(ys_tr))
        m_sw = score_margins(q_mu @ q_sw, site_axes(ys_pr / ys_n), l9_group)
        swap_m[:, l9_group == g_idx, :] = m_sw[:, l9_group == g_idx, :]

    m_live = score_margins(q_mu @ q_real, ax_proj, l9_group)
    m_fixed = score_margins(q_fu @ q_real, ax_proj, l9_group)
    m_shuf = score_margins(q_mu @ q_shuf, ax_proj, l9_group)
    m_desc = score_margins(q_du @ q_desc_rot, ax_desc, l9_group)

    full_ax = site_axes(unit(probe_vecs))
    def _cos_to_fam(ax: np.ndarray) -> np.ndarray:
        fam = unit(ax[9])
        return (unit(ax) * fam[None]).sum(axis=-1)

    pred_live = q_mu @ q_real
    pair_sites = np.array([SITES[g] for g in l9_group]).reshape(-1)
    mol_cent = np.stack([pred_live[pair_sites == s].mean(axis=0) for s in range(3)], axis=0)

    out = {
        "margins_live": m_live.astype(np.float32),
        "margins_fixed": m_fixed.astype(np.float32),
        "margins_desc": m_desc.astype(np.float32),
        "margins_shuffle": m_shuf.astype(np.float32),
        "margins_swap": swap_m.astype(np.float32),
        "text_cos_full": _cos_to_fam(full_ax).astype(np.float32),
        "text_cos_proj": _cos_to_fam(ax_proj).astype(np.float32),
        "ring_metric_mol_pred": ring_metric_distances(mol_cent),
        "k_desc": k_desc,
    }
    if run_perms:
        rng_p = np.random.default_rng(SEED + 1)
        null_l9 = np.empty((N_PERM, len(l9_group)), dtype=np.uint16)
        ax_l9 = ax_proj[:8]
        for pi in range(N_PERM):
            q_p = fit_procrustes(tr_mu, y_tru[within_element_shuffle(rng_p, ref_elem)])
            null_l9[pi] = np.rint(2.0 * credit(score_margins(q_mu @ q_p, ax_l9, l9_group)).sum(axis=(0, 2))).astype(np.uint16)
        out["null_l9_twice"] = null_l9
    return out


def eval_b3_text_only(probe_83: np.ndarray) -> dict:
    """Exact M2D-L10 text-only scoring on 83 probe vectors [l9(24), ex(3), fam(3), l10(45), ctrl(3), bare(3), bin(2)]."""
    u = unit(probe_83)
    y_l9 = u[0:24].reshape(8, 3, -1)
    y_ex = u[24:27].reshape(1, 3, -1)
    q = u[27:30]
    y_l10 = u[30:75].reshape(15, 3, -1)
    y_ctrl = u[75:78].reshape(1, 3, -1)
    bare = u[78:81]
    binary = u[81:83]

    def _c3(x: np.ndarray) -> np.ndarray:
        return unit(x - x.mean(axis=-2, keepdims=True))

    # Leave-writer-and-family-out supervised centroids on L10 15 triplets.
    fams = ("a1 a3 b1 b5 c1 c4", "a2 a4 b2 b4 c2 c5", "a5 b3 c3")
    fmap = {k: i for i, g in enumerate(fams) for k in g.split()}
    sup = [[j for j, y in enumerate(L10_SETS) if x[0] != y[0] and fmap[x] != fmap[y]] for x in L10_SETS]
    protos = unit(np.stack([y_l10[take].mean(axis=0) for take in sup], axis=0))

    return {
        "primary_sim": (q[None] @ y_l10.swapaxes(-2, -1)).astype(np.float64),
        "centered_sim": (_c3(q)[None] @ _c3(y_l10).swapaxes(-2, -1)).astype(np.float64),
        "bare_sim": (bare[None] @ y_l10.swapaxes(-2, -1)).astype(np.float64),
        "control_sim": (q[None] @ y_ctrl.swapaxes(-2, -1)).astype(np.float64),
        "supervised_sim": (protos @ y_l10.swapaxes(-2, -1)).astype(np.float64),
        "l9_sim": (q[None] @ y_l9.swapaxes(-2, -1)).astype(np.float64),
        "example_sim": (q[None] @ y_ex.swapaxes(-2, -1)).astype(np.float64),
        "binary_sim": (bare[[0, 2]] @ binary.T).astype(np.float64),
        "ring_metric_familiar": ring_metric_distances(q),
        "ring_metric_bare": ring_metric_distances(bare),
        "ring_metric_l10_mean": ring_metric_distances(y_l10.mean(axis=0)),
        "ring_metric_l9_mean": ring_metric_distances(y_l9.mean(axis=0)),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("atlas_dir", type=Path, help="Output of build_atlas.py")
    ap.add_argument("l8_panel", type=Path)
    ap.add_argument("l9_panel", type=Path)
    ap.add_argument("old_banks_dir", type=Path, help="Restored L9 4096D SVD banks dir (required)")
    ap.add_argument("l4_banks_dir", type=Path, help="Historical L4 20ab frequency banks dir (required)")
    ap.add_argument("l9_pack_dir", type=Path, help="Historical L9 pack dir with weights.npz (required)")
    ap.add_argument("atlas_1b", type=Path, help="atlas_v2_1b_multidomain/atlas_manifold_v2.npz")
    ap.add_argument("tok_path", type=Path)
    ap.add_argument("out_dir", type=Path)
    ap.add_argument("--allow-dirty", action="store_true")
    args = ap.parse_args()

    t_start = time.monotonic()
    commit = (
        subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
        if args.allow_dirty
        else git_head_clean(ROOT)
    )
    for folder in (args.atlas_dir, args.l8_panel, args.l9_panel, args.l9_pack_dir):
        verify_manifest(folder)
    w_hist = load_historical_l4_sif_weights(args.l4_banks_dir)
    l9_ref_support = load_historical_l9_ref_support(args.l9_pack_dir)

    tok = Tokenizer.from_file(str(args.tok_path))
    refs = json.loads((args.l8_panel / "references.json").read_bytes())
    l8_pairs = json.loads((args.l8_panel / "pairs.json").read_bytes())
    l9_pairs = json.loads((args.l9_panel / "pairs.json").read_bytes())

    # Strict disjointness check.
    scaffolds = [r["scaffold"] for r in refs] + [p["scaffold"] for p in l8_pairs + l9_pairs]
    assert len(set(scaffolds)) == len(scaffolds), "Scaffold overlap!"

    l8_split = np.array([p["split"] for p in l8_pairs])
    l8_test_idx = np.flatnonzero(l8_split == "test")
    l8_test_group = np.array([GROUPS.index(l8_pairs[i]["group"]) for i in l8_test_idx], dtype=np.int32)
    l8_test_cell = np.array(
        [CELLS.index((l8_pairs[i]["group"], l8_pairs[i]["element"])) for i in l8_test_idx], dtype=np.int32
    )

    ref_pos = np.array([int(r["position"]) for r in refs], dtype=np.int32)
    ref_elem = np.array([ELEMENTS.index(r["element"]) for r in refs], dtype=np.int32)
    l9_group = np.array([GROUPS.index(p["group"]) for p in l9_pairs], dtype=np.int32)
    l9_cell = np.array([CELLS.index((p["group"], p["element"])) for p in l9_pairs], dtype=np.int32)

    with np.load(args.l8_panel / "physical.npz") as z8, np.load(args.l9_panel / "physical.npz") as z9:
        n_ref = len(refs)
        l8_pair_live = z8["live"][n_ref:].reshape(len(l8_pairs), 2, 512)[l8_test_idx].reshape(-1, 512)
        l8_pair_fixed = z8["fixed"][n_ref:].reshape(len(l8_pairs), 2, 512)[l8_test_idx].reshape(-1, 512)
        mol = {
            "ref_live": z8["live"][:n_ref].astype(np.float32),
            "ref_fixed": z8["fixed"][:n_ref].astype(np.float32),
            "ref_desc": z8["desc"][:n_ref].astype(np.float64),
            "ref_pos": ref_pos,
            "ref_elem": ref_elem,
            "q_live": z9["live"].astype(np.float32),
            "q_fixed": z9["fixed"].astype(np.float32),
            "q_desc": z9["desc"].astype(np.float64),
            "l9_group": l9_group,
            "l9_cell": l9_cell,
        }

    # B4 pure molecular ring-metric geometry (before any language enters!), including desc control.
    l9_sites = np.array([SITES[g] for g in l9_group]).reshape(-1)
    d_std_b4 = mol["ref_desc"].std(axis=0)
    keep_b4 = d_std_b4 > 1e-12
    q_desc_std = (mol["q_desc"][:, keep_b4] - mol["ref_desc"][:, keep_b4].mean(0)) / d_std_b4[keep_b4]
    r_desc_std = (mol["ref_desc"][:, keep_b4] - mol["ref_desc"][:, keep_b4].mean(0)) / d_std_b4[keep_b4]
    mol_ring_metric = {
        "l9_live_512d": ring_metric_distances(np.stack([mol["q_live"][l9_sites == s].mean(0) for s in range(3)])),
        "l9_fixed_512d": ring_metric_distances(np.stack([mol["q_fixed"][l9_sites == s].mean(0) for s in range(3)])),
        "l9_desc_std": ring_metric_distances(np.stack([q_desc_std[l9_sites == s].mean(0) for s in range(3)])),
        "l8_refs_live_512d": ring_metric_distances(
            np.stack([mol["ref_live"][(ref_pos - 2) == s].mean(0) for s in range(3)])
        ),
        "l8_refs_desc_std": ring_metric_distances(
            np.stack([r_desc_std[(ref_pos - 2) == s].mean(0) for s in range(3)])
        ),
    }

    # Prepare all sentence lists once.
    ref_variants = [make_position_variants(r["prose"], int(r["position"])) for r in refs]
    ref_flat = [s for trio in ref_variants for s in trio]  # 4095 * 3 = 12285
    raw_l8_sents, _ = build_raw_l8_full_sentences()        # 12

    l9_prompts = json.loads((ROOT / "experiments/molecular_2d_wording/prompts.json").read_bytes())
    l10_prompts = json.loads((ROOT / "experiments/molecular_2d_text_only/prompts.json").read_bytes())
    probes_83 = (
        [s for k in L9_PRIMARY for s in l9_prompts[k]]
        + l9_prompts["example"]
        + [f"The halogen is present at the {WORDS[p]} position." for p in POSITIONS]
        + [s for k in L10_SETS for s in l10_prompts[k]]
        + [f"The groups are in the {WORDS[p]} position." for p in POSITIONS]
        + [WORDS[p] for p in POSITIONS]
        + ["adjacent", "opposite"]
    )
    assert len(probes_83) == 83

    sanity_sents = [
        "The cat chased the dog.",
        "The dog chased the cat.",
        "The molecule contains fluorine and lacks chlorine.",
        "The molecule contains chlorine and lacks fluorine.",
    ]

    all_sents = ref_flat + raw_l8_sents + probes_83 + sanity_sents
    all_ids = encode_sentences_gpt2(tok, all_sents)
    n_ref3 = len(ref_flat)
    n_raw12 = len(raw_l8_sents)
    i_raw = slice(n_ref3, n_ref3 + n_raw12)
    i_pr83 = slice(n_ref3 + n_raw12, n_ref3 + n_raw12 + 83)
    i_san = slice(n_ref3 + n_raw12 + 83, len(all_sents))

    # Verify exact token-multiset identity on raw L8 full sentences and cat/dog sanity sentences!
    for g_i in range(3):
        b = n_ref3 + 4 * g_i
        assert sorted(all_ids[b]) == sorted(all_ids[b + 1]) == sorted(all_ids[b + 2]) == sorted(all_ids[b + 3])
    assert sorted(all_ids[i_san.start]) == sorted(all_ids[i_san.start + 1])
    assert sorted(all_ids[i_san.start + 2]) == sorted(all_ids[i_san.start + 3])

    args.out_dir.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(
        args.out_dir / "layout.npz",
        l8_test_group=l8_test_group,
        l8_test_cell=l8_test_cell,
        l9_group=l9_group,
        l9_cell=l9_cell,
    )

    modes = [
        "cc_dirjw_sif",
        "cc_dirjw_frozen_bath",
        "cc_dirjw_ordered_uv",
        "cc_dirjw_ordered_causal",
        "cc_procrustes_gauge_relax",
        "cc_fiber_bundle",
        "cc_fiber_bundle_abelian",
        "cc_fiber_bundle_identity",
        "cc_fiber_bundle_permuted",
    ]
    draws = ["100a_chemistry", "100b_chemistry", "100a_general", "100b_general"]

    b1_arrays, b2_arrays, b3_arrays = {}, {}, {}
    b1_sanity = {}
    b2_meta, b3_meta, b5_meta = {}, {}, {}
    b5_arrays = {}
    relax_diagnostics = {}

    row_idx_ref = np.arange(n_ref)

    def _run_suite_for_vecs(tag: str, vecs_all: np.ndarray, run_perms: bool = False) -> None:
        v_ref3 = vecs_all[:n_ref3].reshape(n_ref, 3, -1)
        v_ref_true = v_ref3[row_idx_ref, ref_pos - 2]
        v_raw12 = vecs_all[i_raw]
        v_pr83 = vecs_all[i_pr83]
        v_san = unit(vecs_all[i_san])

        b1_sanity[tag] = {
            "cos_cat_dog": float(np.dot(v_san[0], v_san[1])),
            "cos_fig1_fluorine_chlorine": float(np.dot(v_san[2], v_san[3])),
        }

        r1 = eval_b1_raw_sentences(
            v_ref_true, v_raw12, mol["ref_live"], l8_pair_live, l8_pair_fixed, l8_test_group, ref_elem
        )
        b1_sanity[tag]["cos_l8_fwd"] = r1["cos_fwd_same_multiset"]
        b1_sanity[tag]["cos_l8_rev"] = r1["cos_rev_same_multiset"]
        for k in ("margins_fwd_live", "margins_rev_live", "margins_fwd_fixed", "margins_fwd_shuffle"):
            b1_arrays[f"{tag}__{k}"] = r1[k]

        r2 = eval_b2_wording(v_ref3, v_pr83[:75], mol, run_perms=run_perms)
        b2_meta[tag] = {"ring_metric_mol_pred": r2["ring_metric_mol_pred"], "k_desc": r2["k_desc"]}
        for k, v in r2.items():
            if isinstance(v, np.ndarray):
                b2_arrays[f"{tag}__{k}"] = v

        r3 = eval_b3_text_only(v_pr83)
        b3_meta[tag] = {k: v for k, v in r3.items() if isinstance(v, dict)}
        for k, v in r3.items():
            if isinstance(v, np.ndarray):
                b3_arrays[f"{tag}__{k}"] = v

    # Run all 4 100M draws (exact historical L9/L10 SVD BOW + full-vocab SVD diag + all 9 true ZeroNN modes + B5).
    for draw_key in draws:
        atlas_path = args.atlas_dir / f"{draw_key}_cc_atlas.npz"
        with np.load(atlas_path) as z:
            atlas_npz = {k: z[k] for k in z.files}
        w_sif_draw = sif_weights_from_freq(atlas_npz["freq"], a=1e-4)

        # Historical L9/L10 static SVD BOW comparator (required; exact L4 pooled weights + L9 ref support!).
        old_bank = args.old_banks_dir / f"{draw_key}.npz"
        v_old_hist = embed_old_svd_bow(all_ids, old_bank, w_hist, ref_count=n_ref3, ref_support=l9_ref_support)
        _run_suite_for_vecs(f"{draw_key}__old_svd_bow", v_old_hist, run_perms=False)
        v_old_full = embed_old_svd_bow(all_ids, old_bank, w_sif_draw)
        _run_suite_for_vecs(f"{draw_key}__old_svd_bow_full_vocab", v_old_full, run_perms=False)
        print(f"  [{draw_key}] old_svd_bow (historical + full_vocab) done", flush=True)

        # All 9 true ZeroNN pure-physics modes!
        vecs_by_mode, rdiag = embed_batch_all_modes(all_ids, atlas_npz, w_sif_draw, modes)
        relax_diagnostics[draw_key] = rdiag
        for m in modes:
            run_p = draw_key.endswith("chemistry") and m in ("cc_fiber_bundle", "cc_procrustes_gauge_relax")
            _run_suite_for_vecs(f"{draw_key}__{m}", vecs_by_mode[m], run_perms=run_p)
            print(f"  [{draw_key}] {m} done", flush=True)

        # B5: Context-settled sense disambiguation on chemistry draws (BOTH frozen-coupling & living CLR!).
        if "b5_z_ring_frozen" in atlas_npz:
            v_pr83_sif = vecs_by_mode["cc_dirjw_sif"][i_pr83]
            y_l10 = unit(v_pr83_sif[30:75]).reshape(15, 3, -1)
            z_ring_f = unit(atlas_npz["b5_z_ring_frozen"])
            z_ring_c = unit(atlas_npz["b5_z_ring_clr"])
            z_rand_f = unit(atlas_npz["b5_z_rand_frozen"])
            z_rand_c = unit(atlas_npz["b5_z_rand_clr"])
            b5_arrays[f"{draw_key}__ring_frozen_sim"] = (z_ring_f[None] @ y_l10.swapaxes(-2, -1)).astype(np.float64)
            b5_arrays[f"{draw_key}__ring_clr_sim"] = (z_ring_c[None] @ y_l10.swapaxes(-2, -1)).astype(np.float64)
            b5_arrays[f"{draw_key}__rand_frozen_sim"] = np.stack(
                [(z_rand_f[s][None] @ y_l10.swapaxes(-2, -1)) for s in range(len(z_rand_f))], axis=0
            )
            b5_arrays[f"{draw_key}__rand_clr_sim"] = np.stack(
                [(z_rand_c[s][None] @ y_l10.swapaxes(-2, -1)) for s in range(len(z_rand_c))], axis=0
            )
            draw_meta = json.loads((args.atlas_dir / f"{draw_key}_meta.json").read_bytes())
            b5_meta[draw_key] = {
                "counts": draw_meta.get("b5_counts", {}),
                "clr_rel_motion_ring": draw_meta.get("b5_clr_rel_motion_ring"),
                "clr_rel_motion_rand_mean": draw_meta.get("b5_clr_rel_motion_rand_mean"),
                "ring_metric_frozen": ring_metric_distances(z_ring_f),
                "ring_metric_clr": ring_metric_distances(z_ring_c),
                "ring_metric_rand_frozen_between_frac": float(
                    np.mean([ring_metric_distances(z_rand_f[s])["meta_strictly_between"] for s in range(len(z_rand_f))])
                ),
                "ring_metric_rand_clr_between_frac": float(
                    np.mean([ring_metric_distances(z_rand_c[s])["meta_strictly_between"] for s in range(len(z_rand_c))])
                ),
            }

    # Suite 2: Existing locked 1B multi-domain Coherence Capital atlas (z_cc_d512, 0 SVD)!
    vecs_1b, rdiag_1b = embed_1b_atlas(all_ids, args.atlas_1b)
    relax_diagnostics["atlas_1b"] = rdiag_1b
    for k1b, v1b in vecs_1b.items():
        _run_suite_for_vecs(k1b, v1b, run_perms=(k1b == "1b_cc_ordered_uv_phase"))
        print(f"  [1B] {k1b} done", flush=True)

    # Baselines: weighted_counts and random_tokens (16 seeds) using exact historical L4 pooled weights!
    used_vocab = np.array(sorted({tid for seq in all_ids for tid in seq}), dtype=np.int32)
    v_counts = embed_weighted_counts(all_ids, w_hist, used_vocab, ref_count=n_ref3, ref_support=l9_ref_support)
    _run_suite_for_vecs("baseline__weighted_counts", v_counts, run_perms=False)
    print("  [baseline] weighted_counts (historical L4 weights + L9 ref support) done", flush=True)

    # Random token vectors (16 seeds) on B3 text-only + 1st seed on B1/B2.
    rand_b3_sims = []
    for si in range(N_RANDOM_TABLES):
        vr = embed_random_bow(all_ids, w_hist, SEED + 500 + si, dim=256)
        if si == 0:
            _run_suite_for_vecs("baseline__random_seed0", vr, run_perms=False)
        r3_s = eval_b3_text_only(vr[i_pr83])
        rand_b3_sims.append(r3_s["primary_sim"])
    b3_arrays["baseline__random16_primary_sim"] = np.stack(rand_b3_sims, axis=0)

    np.savez_compressed(args.out_dir / "b1_raw.npz", **b1_arrays)
    np.savez_compressed(args.out_dir / "b2_wording.npz", **b2_arrays)
    np.savez_compressed(args.out_dir / "b3_text.npz", **b3_arrays)
    np.savez_compressed(args.out_dir / "b5_context.npz", **b5_arrays)

    meta = {
        "tier": TIER,
        "commit": commit,
        "protocol_sha256": digest(HERE / "PROTOCOL.md"),
        "atlas_manifest_sha256": digest(args.atlas_dir / "manifest.json"),
        "l8_panel_sha256": digest(args.l8_panel / "manifest.json"),
        "l9_panel_sha256": digest(args.l9_panel / "manifest.json"),
        "l9_pack_sha256": digest(args.l9_pack_dir / "manifest.json"),
        "l9_ref_support_size": len(l9_ref_support),
        "atlas_1b_sha256": digest(args.atlas_1b),
        "alpha_gauge": ALPHA_GAUGE,
        "gamma_nem_relax": GAMMA_NEM_RELAX,
        "relax_steps": RELAX_STEPS,
        "relax_diagnostics": relax_diagnostics,
        "mol_ring_metric": mol_ring_metric,
        "b1_sanity": b1_sanity,
        "b2_meta": b2_meta,
        "b3_meta": b3_meta,
        "b5_meta": b5_meta,
        "elapsed_s": time.monotonic() - t_start,
    }
    with (args.out_dir / "run_meta.json").open("x") as f:
        json.dump(meta, f, sort_keys=True, indent=1, allow_nan=False)
        f.write("\n")
    manifest = {p.name: digest(p) for p in sorted(args.out_dir.iterdir()) if p.is_file()}
    with (args.out_dir / "manifest.json").open("x") as f:
        json.dump(manifest, f, sort_keys=True, indent=1, allow_nan=False)
        f.write("\n")
    print(f"=== M2D-L12 COMPLETE in {meta['elapsed_s']:.1f}s ===", flush=True)


if __name__ == "__main__":
    main()
