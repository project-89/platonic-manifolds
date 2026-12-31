"""Unified production GPU engine for M3D-27 (joint3d01) shared identically by Commit-1a screen and Commit-2 evaluation.

Contains:
  1. Track A 4-axis strictly-neutral single-axis atlas builder (`build_1d_chat_atlas_flex`)
     and complete subspace geometry analyzer (rank-1 angles, rank-3 local contrast SVD angles,
     held-out per-token Gram eigenvalues & cosines, matched isotropic random reference).
  2. Track A cached late-layer 8-way joint 2D+3D compositional forced-choice engine
     (`precompute_joint8_cache`, `score_joint8_cached_tail`) supporting `unpatched`, `stack_add`,
     `stack_cr`, `stack_ortho`, and `stack_cr_ortho` with exact `BATCH_SIZE = 60` tiles and
     symmetric Lowdin orthogonalization `Q = V_n (V_n^T V_n)^{-1/2}` + norm restoration.
  3. Track B 2D simplex atlas builder (`build_2d_simplex_atlas`) supporting exact equilateral
     Procrustes PCA (`F_m^eq = r_m B_m`), exact affine barycentric interpolation
     (`F_m^aff = (2/3) H_m^T Y`, satisfying `F_m^aff Y^T = H_m^T`), and same-history
     displacement-norm-matched affine (`affine_norm_matched`), plus unified KV-cached `B = 60`
     production decoder (`generate_2d_simplex_doses`) and deterministic Commit-1a 2D tare selector.
  4. Optional 3D vector-tare closed-loop structured free-gen decoder & 27-center feasibility screen.
"""
from __future__ import annotations

from collections import Counter
import math
import time
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

try:
    from .joint3d_prompts import (
        JOINT3D_FG_PROMPT,
        JOINT_AXES_3,
        JOINT_COMBOS_8,
        SITE_NAMES_2D,
        build_joint_candidate,
        parse_2d_label,
        parse_joint3d_fg,
    )
    from .speak3d_gpu import _capture_pre_cut, _forward_tail
    from .speak3d_oracle_screen import (
        BATCH_SIZE,
        GAMMA_MAX,
        RADIUS_FLOOR,
        TAU_PRIMARY,
        encode_continuation_checked,
        extract_seq_states,
        get_eos_token_ids,
        render_chat_prefix,
        unit_or_zero,
    )
except ImportError:
    from joint3d_prompts import (
        JOINT3D_FG_PROMPT,
        JOINT_AXES_3,
        JOINT_COMBOS_8,
        SITE_NAMES_2D,
        build_joint_candidate,
        parse_2d_label,
        parse_joint3d_fg,
    )
    from speak3d_gpu import _capture_pre_cut, _forward_tail
    from speak3d_oracle_screen import (
        BATCH_SIZE,
        GAMMA_MAX,
        RADIUS_FLOOR,
        TAU_PRIMARY,
        encode_continuation_checked,
        extract_seq_states,
        get_eos_token_ids,
        render_chat_prefix,
        unit_or_zero,
    )

# ---------------------------------------------------------------------------
# Locked M3D-27 Constants
# ---------------------------------------------------------------------------
JOINT_FC_ALPHA = 0.75
LOWDIN_EIG_FLOOR = 1e-6
TARE2D_ALPHA_PRIMARY = 0.75
TARE2D_CENTER_LINF_MAX = 1.1875
TARE2D_PERTURB_STEP = 0.0625
TARE2D_MAX_NEW_TOKENS = 22
TARE3D_FG_MAX_NEW_TOKENS = 24
TARE3D_ALPHA_PRIMARY = 0.85
TARE3D_ALPHA_STABILITY = (0.75, 0.95)
OLMO2_LOCKED_EQ_TARE = (0.5625, -0.1875)

# Canonical centered equilateral simplex vertices Y in R^{3 x 2}: Y^T Y = (3/2) I_2
Y3_UNIT = np.array(
    [[math.cos(a), math.sin(a)] for a in (0.0, 2.0 * math.pi / 3.0, 4.0 * math.pi / 3.0)],
    dtype=np.float64,
)

# ---------------------------------------------------------------------------
# Pure NumPy Geometry Helpers (unit-tested on CPU & verified in Lean 4)
# ---------------------------------------------------------------------------
def principal_angles_deg(A: np.ndarray, B: np.ndarray) -> List[float]:
    """Principal angles (degrees) between column spaces of A (D, r1) and B (D, r2)."""
    Qa, _ = np.linalg.qr(np.asarray(A, dtype=np.float64))
    Qb, _ = np.linalg.qr(np.asarray(B, dtype=np.float64))
    sv = np.linalg.svd(Qa.T @ Qb, compute_uv=False)
    sv = np.clip(sv, 0.0, 1.0)
    return [float(np.degrees(np.arccos(x))) for x in sv]


def symmetric_lowdin_np(V: np.ndarray, eig_floor: float = LOWDIN_EIG_FLOOR) -> Tuple[np.ndarray, float, int]:
    """Symmetric Lowdin orthogonalization of columns V (D, K) preserving original column norms."""
    V64 = np.asarray(V, dtype=np.float64)
    norms = np.maximum(np.linalg.norm(V64, axis=0, keepdims=True), 1e-8)
    Vn = V64 / norms
    G = Vn.T @ Vn
    G = 0.5 * (G + G.T)
    evals, evecs = np.linalg.eigh(G)
    min_eig = float(np.min(evals))
    n_floor = int(np.sum(evals < eig_floor))
    inv_sqrt = 1.0 / np.sqrt(np.maximum(evals, eig_floor))
    G_isq = (evecs * inv_sqrt[None, :]) @ evecs.T
    Q = Vn @ G_isq
    return Q * norms, min_eig, n_floor


def pca_plane_3_equilateral(h_fam3: np.ndarray) -> Dict[str, object]:
    """Build BOTH equilateral Procrustes PCA map F_eq and exact affine barycentric map F_aff."""
    h64 = np.asarray(h_fam3, dtype=np.float64)
    if h64.shape[0] != 3:
        raise ValueError(f"Expected 3 class states, got {h64.shape}")
    mu = h64.mean(axis=0)
    hc = h64 - mu[None, :]  # (3, D) centered rows
    _, s, vt = np.linalg.svd(hc, full_matrices=False)
    if len(s) < 2 or s[0] <= 1e-12 or s[1] <= s[0] * 1e-4:
        return {"valid": False, "s": [float(x) for x in s]}
    basis = vt[:2].T  # (D, 2)
    coords = hc @ basis  # (3, 2)
    # Orient basis canonically to Y3_UNIT via 2x2 orthogonal Procrustes
    U_p, _, Vt_p = np.linalg.svd(coords.T @ Y3_UNIT)
    R = U_p @ Vt_p  # (2, 2)
    basis_eq = basis @ R
    coords_eq = coords @ R
    v_norms = np.linalg.norm(hc, axis=1)  # (3,) exact vertex norms
    rad = float(np.mean(v_norms))
    if rad <= RADIUS_FLOOR:
        return {"valid": False, "s": [float(x) for x in s]}

    F_eq = basis_eq * rad  # (D, 2)
    # Exact affine barycentric map: F_aff = (2/3) H_c^T Y  =>  F_aff Y^T = H_c^T identically!
    F_aff = (2.0 / 3.0) * (hc.T @ Y3_UNIT)  # (D, 2)
    interp_err = float(np.max(np.abs((F_aff @ Y3_UNIT.T) - hc.T)))
    return {
        "valid": True,
        "mu": mu,
        "hc": hc,
        "F_eq": F_eq,
        "F_aff": F_aff,
        "rad": rad,
        "s1": float(s[0]),
        "s2": float(s[1]),
        "cond": float(s[0] / max(s[1], 1e-12)),
        "vertex_norms": [float(x) for x in v_norms],
        "coords_eq": coords_eq,
        "interp_err": interp_err,
    }


# ---------------------------------------------------------------------------
# Track A: Single-Axis Neutral Calibration Atlas Builder & Subspace Geometry
# ---------------------------------------------------------------------------
def build_1d_chat_atlas_flex(
    model,
    tok,
    system_prompt: str,
    cal_neu_user: str,
    cal_neg_user: str,
    cal_pos_user: str,
    generic_clauses: Sequence[str],
    layer: int,
    device: str,
) -> Dict[str, object]:
    """Post-header-only 1D chat frame atlas (identical math to M3D-26, flexible neg/pos prefix lengths)."""
    p_neu, id_neu = render_chat_prefix(tok, system_prompt, cal_neu_user)
    p_neg, id_neg = render_chat_prefix(tok, system_prompt, cal_neg_user)
    p_pos, id_pos = render_chat_prefix(tok, system_prompt, cal_pos_user)

    h_neu_list: List[np.ndarray] = []
    delta_list: List[np.ndarray] = []
    is_post_list: List[bool] = []
    labels: List[str] = []

    hn0 = extract_seq_states(model, tok, id_neu, layer, device)[-1]
    hneg0 = extract_seq_states(model, tok, id_neg, layer, device)[-1]
    hpos0 = extract_seq_states(model, tok, id_pos, layer, device)[-1]
    h_neu_list.append(hn0)
    delta_list.append(0.5 * (hpos0 - hneg0))
    is_post_list.append(False)
    labels.append("HEADER::END")

    for ci, clause in enumerate(generic_clauses):
        c_ids = encode_continuation_checked(tok, p_neu, id_neu, clause, f"atlas_neu[{ci}]")
        c_neg = encode_continuation_checked(tok, p_neg, id_neg, clause, f"atlas_neg[{ci}]")
        c_pos = encode_continuation_checked(tok, p_pos, id_pos, clause, f"atlas_pos[{ci}]")
        if c_neg != c_ids or c_pos != c_ids:
            raise ValueError(f"Continuation token sequence drift on clause {ci}: {clause!r}")
        hn = extract_seq_states(model, tok, id_neu + c_ids, layer, device)[len(id_neu) :]
        hneg = extract_seq_states(model, tok, id_neg + c_ids, layer, device)[len(id_neg) :]
        hpos = extract_seq_states(model, tok, id_pos + c_ids, layer, device)[len(id_pos) :]
        for ti, tid in enumerate(c_ids):
            h_neu_list.append(hn[ti])
            delta_list.append(0.5 * (hpos[ti] - hneg[ti]))
            is_post_list.append(True)
            labels.append(f"c{ci}:{ti}:{tok.decode([tid])!r}")

    h_neu_raw = np.stack(h_neu_list, axis=0).astype(np.float64)
    delta_raw = np.stack(delta_list, axis=0).astype(np.float64)
    rad_raw = np.linalg.norm(delta_raw, axis=-1)

    valid = [m for m in range(len(h_neu_list)) if rad_raw[m] > RADIUS_FLOOR]
    is_post_v = np.array([is_post_list[m] for m in valid], dtype=bool)
    if int(is_post_v.sum()) < 8:
        raise RuntimeError(f"Too few valid post-header 1D atlas entries: {int(is_post_v.sum())}")

    h_neu_v = h_neu_raw[valid]
    delta_v = delta_raw[valid]
    rad_v = rad_raw[valid]
    h_neu_mean = h_neu_v[is_post_v].mean(axis=0)
    keys_unit = unit_or_zero(h_neu_v - h_neu_mean[None, :])
    if np.any(np.linalg.norm(keys_unit[is_post_v], axis=-1) <= 1e-6):
        raise RuntimeError("Degenerate post-header routing key in 1D atlas")

    mean_post_delta = delta_v[is_post_v].mean(axis=0)
    const_dir_unit = unit_or_zero(mean_post_delta)
    return {
        "n_raw": len(h_neu_list),
        "n_valid": len(valid),
        "n_post_valid": int(is_post_v.sum()),
        "header_rad": float(rad_raw[0]),
        "mean_post_rad": float(rad_v[is_post_v].mean()),
        "min_post_rad": float(rad_v[is_post_v].min()),
        "is_post_header": is_post_v,
        "h_neu_post_raw": h_neu_v[is_post_v],
        "h_neu_mean": h_neu_mean,
        "keys_unit": keys_unit,
        "delta_all": delta_v,
        "rad_all": rad_v,
        "const_dir_unit": const_dir_unit,
        "labels": [labels[m] for m in valid],
    }


def analyze_4axis_subspace_geometry(
    atlases_4: Dict[str, Dict[str, object]],
    heldout_local_grams: Sequence[np.ndarray],
    seed: int = 20260327,
) -> Dict[str, object]:
    """Measure rank-1 mean angles, rank-3 local contrast SVD angles, held-out local Gram stats, and random reference."""
    anames = ("pol", "chem", "ring3d", "chiral3d")
    mean_dirs: Dict[str, np.ndarray] = {}
    rank3_bases: Dict[str, np.ndarray] = {}
    svd_info: Dict[str, Dict[str, object]] = {}

    D = int(np.asarray(atlases_4["pol"]["const_dir_unit"]).shape[0])
    for ax in anames:
        atl = atlases_4[ax]
        d_m = np.asarray(atl["const_dir_unit"], dtype=np.float64)
        mean_dirs[ax] = d_m / max(float(np.linalg.norm(d_m)), 1e-12)
        mask_p = np.asarray(atl["is_post_header"], dtype=bool)
        deltas = np.asarray(atl["delta_all"], dtype=np.float64)[mask_p]  # (M_a, D)
        _, sv, vt = np.linalg.svd(deltas, full_matrices=False)
        num_rank = int(np.sum(sv > sv[0] * 1e-3)) if len(sv) > 0 and sv[0] > 0 else 0
        k_use = min(3, max(1, num_rank))
        rank3_bases[ax] = vt[:k_use].T  # (D, k_use)
        svd_info[ax] = {
            "n_post": int(deltas.shape[0]),
            "mean_post_rad": float(atl["mean_post_rad"]),
            "numerical_rank": num_rank,
            "top6_sv": [round(float(x), 4) for x in sv[:6]],
            "top3_energy_frac": round(float(np.sum(sv[:3] ** 2) / max(float(np.sum(sv ** 2)), 1e-12)), 4),
        }

    rank1_pairs: Dict[str, Dict[str, float]] = {}
    rank3_pairs: Dict[str, Dict[str, object]] = {}
    for i in range(len(anames)):
        for j in range(i + 1, len(anames)):
            a1, a2 = anames[i], anames[j]
            ang1 = principal_angles_deg(mean_dirs[a1][:, None], mean_dirs[a2][:, None])[0]
            cos1 = float(np.dot(mean_dirs[a1], mean_dirs[a2]))
            rank1_pairs[f"{a1}_vs_{a2}"] = {"angle_deg": round(ang1, 2), "cos": round(cos1, 4)}
            angs3 = principal_angles_deg(rank3_bases[a1], rank3_bases[a2])
            rank3_pairs[f"{a1}_vs_{a2}"] = {
                "angles_deg": [round(a, 2) for a in angs3],
                "min_angle_deg": round(float(min(angs3)), 2),
                "mean_angle_deg": round(float(np.mean(angs3)), 2),
            }

    # Held-out local per-token Gram matrix statistics across actual unmodified candidate histories
    local_stats: Dict[str, object] = {}
    if heldout_local_grams:
        grams = np.concatenate(heldout_local_grams, axis=0)  # (N_tok, 3, 3)
        off_pc = np.abs(grams[:, 0, 1])
        off_ps = np.abs(grams[:, 0, 2])
        off_cs = np.abs(grams[:, 1, 2])
        eigs = np.linalg.eigvalsh(grams)  # (N_tok, 3)
        min_eigs = eigs[:, 0]
        local_stats = {
            "n_tokens": int(grams.shape[0]),
            "abs_cos_pol_chem": {
                "median": round(float(np.median(off_pc)), 4),
                "p90": round(float(np.quantile(off_pc, 0.90)), 4),
                "max": round(float(np.max(off_pc)), 4),
            },
            "abs_cos_pol_ring3d": {
                "median": round(float(np.median(off_ps)), 4),
                "p90": round(float(np.quantile(off_ps, 0.90)), 4),
                "max": round(float(np.max(off_ps)), 4),
            },
            "abs_cos_chem_ring3d": {
                "median": round(float(np.median(off_cs)), 4),
                "p90": round(float(np.quantile(off_cs, 0.90)), 4),
                "max": round(float(np.max(off_cs)), 4),
            },
            "gram_min_eig": {
                "min": round(float(np.min(min_eigs)), 4),
                "p05": round(float(np.quantile(min_eigs, 0.05)), 4),
                "median": round(float(np.median(min_eigs)), 4),
            },
            "n_floor_lt_1e6": int(np.sum(min_eigs < LOWDIN_EIG_FLOOR)),
        }

    # Matched random-direction reference distribution in R^D
    rng = np.random.default_rng(seed)
    u1 = rng.standard_normal((1000, D))
    u2 = rng.standard_normal((1000, D))
    u1 /= np.linalg.norm(u1, axis=1, keepdims=True)
    u2 /= np.linalg.norm(u2, axis=1, keepdims=True)
    r_cos = np.abs(np.sum(u1 * u2, axis=1))
    r_ang1 = np.degrees(np.arccos(np.clip(r_cos, 0.0, 1.0)))

    r_ang3_min = []
    for _ in range(100):
        A_r, _ = np.linalg.qr(rng.standard_normal((D, 3)))
        B_r, _ = np.linalg.qr(rng.standard_normal((D, 3)))
        r_ang3_min.append(min(principal_angles_deg(A_r, B_r)))
    r_ang3_arr = np.array(r_ang3_min, dtype=np.float64)

    return {
        "hidden_dim": D,
        "axis_svd": svd_info,
        "rank1_mean_angles": rank1_pairs,
        "rank3_local_subspace_angles": rank3_pairs,
        "heldout_local_gram": local_stats,
        "random_reference": {
            "rank1_angle_deg_p05_p50_p95": [round(float(x), 2) for x in np.quantile(r_ang1, [0.05, 0.50, 0.95])],
            "rank3_min_angle_deg_p05_p50_p95": [round(float(x), 2) for x in np.quantile(r_ang3_arr, [0.05, 0.50, 0.95])],
        },
    }


# ---------------------------------------------------------------------------
# Track A: Cached Late-Layer 8-Way Joint 2D+3D Forced-Choice Engine
# ---------------------------------------------------------------------------
def _expand_layer_kwargs_batch(kw_1: dict, batch_size: int) -> dict:
    """Safely expand any batch-dim=1 tensors inside pre-cut layer kwargs to `batch_size`."""
    import torch

    out = {}
    for k, v in kw_1.items():
        if isinstance(v, torch.Tensor):
            if v.ndim >= 2 and v.shape[0] == 1 and k in ("attention_mask", "position_ids"):
                out[k] = v.expand(batch_size, *v.shape[1:])
            else:
                out[k] = v
        elif isinstance(v, tuple):
            # e.g., rotary position_embeddings = (cos, sin) with shape (1, T, head_dim)
            out[k] = tuple(
                t.expand(batch_size, *t.shape[1:]) if (isinstance(t, torch.Tensor) and t.ndim >= 2 and t.shape[0] == 1) else t
                for t in v
            )
        else:
            out[k] = v
    return out


def _build_unified_clause_router(atlases_3: Dict[str, Dict[str, object]], device: str) -> Dict[str, object]:
    """Exact M2D-L20 unified multi-axis balanced clause router on ONE shared `mu_all` origin."""
    import torch

    raw_list = []
    log_priors = []
    slices = {}
    ofs = 0
    for ax in JOINT_AXES_3:
        k_raw = np.asarray(atlases_3[ax]["h_neu_post_raw"], dtype=np.float64)
        n_a = int(k_raw.shape[0])
        raw_list.append(k_raw)
        log_priors.append(np.full(n_a, -math.log(float(n_a)), dtype=np.float64))
        slices[ax] = (ofs, ofs + n_a)
        ofs += n_a
    all_raw = np.concatenate(raw_list, axis=0)
    mu_all = all_raw.mean(axis=0)
    k_unit = unit_or_zero(all_raw - mu_all[None, :])
    return {
        "mu_all": torch.tensor(mu_all, dtype=torch.float32, device=device),
        "k_unit": torch.tensor(k_unit, dtype=torch.float32, device=device),
        "log_prior": torch.tensor(np.concatenate(log_priors, axis=0), dtype=torch.float32, device=device),
        "slices": slices,
    }


def _compute_unified_cr_gates(h_sub, router: Dict[str, object]):
    """Compute balanced unified clause-routing gates `G_cr` (..., 3) summing to 3.0 per token."""
    import torch

    hc = h_sub - router["mu_all"]
    hc = hc / torch.clamp(torch.linalg.norm(hc, dim=-1, keepdim=True), min=1e-12)
    lg_all = torch.matmul(hc, router["k_unit"].T) * TAU_PRIMARY + router["log_prior"]
    w_all = torch.softmax(lg_all, dim=-1)
    gates = [w_all[..., router["slices"][ax][0] : router["slices"][ax][1]].sum(dim=-1) for ax in JOINT_AXES_3]
    return torch.stack(gates, dim=-1) * 3.0


def _get_kv_layer(cache_obj, li: int):
    """Access `(keys, values)` for layer `li` across both transformers 5.x (`.layers`) and 4.x (`.key_cache`)."""
    if hasattr(cache_obj, "layers"):
        return cache_obj.layers[li].keys, cache_obj.layers[li].values
    return cache_obj.key_cache[li], cache_obj.value_cache[li]


def _clone_expand_kv(cache_1, batch_size: int, start_layer: int = 0):
    """Expand a batch-1 DynamicCache to `batch_size` from `start_layer` onward with contiguous storage."""
    from transformers.cache_utils import DynamicCache

    dc = DynamicCache()
    n_l = len(cache_1.layers) if hasattr(cache_1, "layers") else len(cache_1.key_cache)
    for li in range(start_layer, n_l):
        k, v = _get_kv_layer(cache_1, li)
        dc.update(
            k.expand(batch_size, -1, -1, -1).contiguous(),
            v.expand(batch_size, -1, -1, -1).contiguous(),
            li,
        )
    return dc


def _forward_tail_kv(
    model,
    h_cont_b,
    pref_kv_1,
    pref_last_h_1,
    layer: int,
    mask_cont,
    pos_cont,
    cache_pos,
    rot_cont,
    field_cont=None,
):
    """Run ONLY continuation tokens `[assist_start:]` through tail layers `layer..L-1` against frozen prefix KV cache.

    Because causal steering is strictly zero on `[0:assist_start]`, prefix KVs are exact constants.
    Returns post-norm hidden states `(B, c_len, D)` aligned to predict continuation tokens `[assist_start:]`.
    """
    import torch

    B = int(h_cont_b.shape[0])
    dc_tail = _clone_expand_kv(pref_kv_1, B, start_layer=layer)
    if field_cont is None:
        x = h_cont_b.contiguous()
    else:
        x = (h_cont_b.float() + field_cont).to(h_cont_b.dtype).contiguous()
    for li in range(layer, len(model.model.layers)):
        out_l = model.model.layers[li](
            x,
            attention_mask=mask_cont,
            position_ids=pos_cont,
            past_key_values=dc_tail,
            use_cache=True,
            cache_position=cache_pos,
            position_embeddings=rot_cont,
        )
        x = out_l[0] if isinstance(out_l, tuple) else out_l
    x = model.model.norm(x)
    return torch.cat([pref_last_h_1.expand(B, -1, -1), x[:, :-1, :]], dim=1)


def _chunked_mean_target_lp(lm_head, h_pred, cids_t, chunk_b: int = 10):
    """Compute exact per-row mean target token log-prob in small row chunks (avoids 3.3 GB float32 vocab spike on MPS)."""
    import torch
    import torch.nn.functional as F

    B, c_len, _ = h_pred.shape
    out = []
    for s0 in range(0, B, chunk_b):
        s1 = min(s0 + chunk_b, B)
        logits = lm_head(h_pred[s0:s1]).float()  # (bc, c_len, V)
        lsm = F.log_softmax(logits, dim=-1)
        g = lsm.gather(dim=-1, index=cids_t[None, :, None].expand(s1 - s0, -1, 1)).squeeze(-1)
        out.append(g.mean(dim=-1))
        del logits, lsm, g
    return torch.cat(out, dim=0)


def precompute_joint8_cache(
    model,
    tok,
    system_prompt: str,
    user_prompt: str,
    family: str,
    order: Tuple[str, str, str],
    layer: int,
    atlases_3: Dict[str, Dict[str, object]],
    device: str,
    check_zero_parity: bool = False,
) -> Dict[str, object]:
    """Precompute shared B=1 unsteered prefix KV cache + continuation hidden states + per-token 3-axis local fields."""
    import torch
    import torch.nn.functional as F

    p_str, p_ids = render_chat_prefix(tok, system_prompt, user_prompt)
    ast = len(p_ids)
    router = _build_unified_clause_router(atlases_3, device)

    ax_t = {}
    for ax in JOINT_AXES_3:
        atl = atlases_3[ax]
        mask_p = np.asarray(atl["is_post_header"], dtype=bool)
        ax_t[ax] = {
            "km": torch.tensor(np.asarray(atl["h_neu_mean"], dtype=np.float64), dtype=torch.float32, device=device),
            "ku": torch.tensor(np.asarray(atl["keys_unit"], dtype=np.float64)[mask_p], dtype=torch.float32, device=device),
            "dv": torch.tensor(np.asarray(atl["delta_all"], dtype=np.float64)[mask_p], dtype=torch.float32, device=device),
            "r": torch.tensor(np.asarray(atl["rad_all"], dtype=np.float64)[mask_p], dtype=torch.float32, device=device),
            "n": int(mask_p.sum()),
        }

    cands = [build_joint_candidate(family, order, p, c, s) for p, c, s in JOINT_COMBOS_8]
    c_ids_list = [
        encode_continuation_checked(tok, p_str, p_ids, ct, f"j8:{family}:{order}:{ci}")
        for ci, ct in enumerate(cands)
    ]

    specs = []
    grams_list = []
    max_zero_parity_err = 0.0
    max_u0_self_parity_err = 0.0
    total_eig_floor_hits = 0

    with torch.inference_mode():
        # Precompute frozen prefix KV cache + last prefix hidden state ONCE across all 8 candidates!
        p_ids_1 = torch.tensor(p_ids, dtype=torch.long, device=device).unsqueeze(0)
        o_pref = model.model(
            input_ids=p_ids_1,
            attention_mask=torch.ones_like(p_ids_1),
            use_cache=True,
            return_dict=True,
        )
        pref_kv_1 = o_pref.past_key_values
        pref_last_h_1 = o_pref.last_hidden_state[:, -1:, :].contiguous()

        for ci, cids in enumerate(c_ids_list):
            c_len = len(cids)
            full_ids = p_ids + cids
            ids_1 = torch.tensor(full_ids, dtype=torch.long, device=device).unsqueeze(0)
            attn_1 = torch.ones_like(ids_1)
            h_pre_1, _ = _capture_pre_cut(model, ids_1, attn_1, layer)
            h_cont_1 = h_pre_1[:, ast:, :].contiguous()

            pos_cont = torch.arange(ast, ast + c_len, dtype=torch.long, device=device).unsqueeze(0)
            cache_pos = torch.arange(ast, ast + c_len, dtype=torch.long, device=device)
            rot_cont = model.model.rotary_emb(h_cont_1, pos_cont)
            mask_cont = torch.zeros((1, 1, c_len, ast + c_len), dtype=h_cont_1.dtype, device=device)
            triu = torch.triu(torch.ones((c_len, c_len), dtype=torch.bool, device=device), diagonal=1)
            mask_cont[:, :, :, ast:] = torch.where(
                triu,
                torch.finfo(h_cont_1.dtype).min,
                torch.tensor(0.0, dtype=h_cont_1.dtype, device=device),
            )

            # Exact unmodified baseline log-prob computed at the EXACT SAME BATCH_SIZE=60 tile width
            # (eliminates any BF16 GEMM-vs-GEMV baseline offset between B=1 and B=60!)
            h_pred0_b = _forward_tail_kv(
                model, h_cont_1.expand(BATCH_SIZE, -1, -1), pref_kv_1, pref_last_h_1, layer,
                mask_cont, pos_cont, cache_pos, rot_cont, None,
            )
            cids_t = torch.tensor(cids, dtype=torch.long, device=device)
            lp_b0 = _chunked_mean_target_lp(model.lm_head, h_pred0_b, cids_t, chunk_b=10)
            base_lp = float(lp_b0[0].item())
            max_u0_self_parity_err = max(max_u0_self_parity_err, float((lp_b0 - base_lp).abs().max().item()))
            del h_pred0_b, lp_b0

            if check_zero_parity:
                # 1. Exact u=0 batch-width tile self-parity with explicit zero field (must be 0.00e+00)
                zeros_f = torch.zeros((BATCH_SIZE, c_len, h_cont_1.shape[-1]), dtype=torch.float32, device=device)
                h_pred_b = _forward_tail_kv(
                    model, h_cont_1.expand(BATCH_SIZE, -1, -1), pref_kv_1, pref_last_h_1, layer,
                    mask_cont, pos_cont, cache_pos, rot_cont, zeros_f,
                )
                lp_b = _chunked_mean_target_lp(model.lm_head, h_pred_b, cids_t, chunk_b=10)
                max_u0_self_parity_err = max(max_u0_self_parity_err, float((lp_b - base_lp).abs().max().item()))
                del zeros_f, h_pred_b, lp_b

                # 2. Full uncached B=1 forward sanity check (BF16 GEMM-vs-GEMV & SDPA tiling tolerance < 0.05)
                h_full = model.model(input_ids=ids_1, attention_mask=attn_1, use_cache=False, return_dict=True).last_hidden_state
                logits_f = model.lm_head(h_full[0, ast - 1 : ast - 1 + c_len, :]).float()
                lsm_f = F.log_softmax(logits_f, dim=-1)
                full_lp = float(lsm_f.gather(-1, cids_t[:, None]).mean().item())
                max_zero_parity_err = max(max_zero_parity_err, abs(base_lp - full_lp))

            # Precompute local per-token basis matrices on unmodified h_sub (S, D)
            h_sub = h_cont_1[0].float()  # (S, D)
            v_axes = []
            for ax in JOINT_AXES_3:
                at = ax_t[ax]
                hc = h_sub - at["km"][None, :]
                hc = hc / torch.clamp(torch.linalg.norm(hc, dim=-1, keepdim=True), min=1e-12)
                lg = torch.matmul(hc, at["ku"].T) * TAU_PRIMARY  # (S, M_a)
                w = torch.softmax(lg, dim=-1)
                r_bar = torch.matmul(w, at["r"])
                v_blend = torch.matmul(w, at["dv"])  # (S, D)
                r_hat = torch.clamp(torch.linalg.norm(v_blend, dim=-1), min=1e-8)
                gamma = torch.clamp(r_bar / r_hat, max=GAMMA_MAX)
                v_axes.append(v_blend * gamma[:, None])

            V_add = torch.stack(v_axes, dim=-1)  # (S, D, 3)
            norms = torch.clamp(torch.linalg.norm(V_add, dim=1, keepdim=True), min=1e-8)
            Vn = V_add / norms
            G_gram = torch.matmul(Vn.transpose(1, 2), Vn)  # (S, 3, 3)
            G_gram = 0.5 * (G_gram + G_gram.transpose(1, 2))
            evals_g, evecs_g = torch.linalg.eigh(G_gram)
            n_fl = int((evals_g < LOWDIN_EIG_FLOOR).sum().item())
            total_eig_floor_hits += n_fl
            inv_sqrt = torch.clamp(evals_g, min=LOWDIN_EIG_FLOOR).rsqrt()
            G_isq = torch.matmul(evecs_g * inv_sqrt[:, None, :], evecs_g.transpose(1, 2))
            V_ortho = torch.matmul(Vn, G_isq) * norms

            G_cr = _compute_unified_cr_gates(h_sub, router)  # (S, 3)
            V_cr = V_add * G_cr[:, None, :]
            V_cr_ortho = V_ortho * G_cr[:, None, :]

            grams_list.append(G_gram.detach().cpu().numpy().astype(np.float64))
            specs.append({
                "combo_idx": ci,
                "c_ids": cids,
                "c_text": cands[ci],
                "base_lp": base_lp,
                "h_cont_1": h_cont_1,
                "pos_cont": pos_cont,
                "cache_pos": cache_pos,
                "rot_cont": rot_cont,
                "mask_cont": mask_cont,
                "V_modes": {
                    "stack_add": V_add,
                    "stack_cr": V_cr,
                    "stack_ortho": V_ortho,
                    "stack_cr_ortho": V_cr_ortho,
                },
            })

    return {
        "family": family,
        "order": order,
        "assist_start": ast,
        "prefix_ids": p_ids,
        "pref_kv_1": pref_kv_1,
        "pref_last_h_1": pref_last_h_1,
        "specs": specs,
        "base_lps": np.array([s["base_lp"] for s in specs], dtype=np.float64),
        "grams": np.concatenate(grams_list, axis=0),
        "n_eig_floor_hits": total_eig_floor_hits,
        "max_zero_parity_err": float(max_zero_parity_err),
        "max_u0_self_parity_err": float(max_u0_self_parity_err),
    }


def score_joint8_cached_tail(
    model,
    cache: Dict[str, object],
    layer: int,
    *,
    mode: str,
    u_mat: Optional[np.ndarray],
    alpha: float = JOINT_FC_ALPHA,
    device: str = "cuda",
) -> Dict[str, np.ndarray]:
    """Batch-score `u_mat (N, 3)` across all 8 cached candidates strictly through prefix-KV tail layers `layer .. L-1`."""
    import torch
    import torch.nn.functional as F

    specs = cache["specs"]
    pref_kv_1 = cache["pref_kv_1"]
    pref_last_h_1 = cache["pref_last_h_1"]
    base_lps = cache["base_lps"]

    if mode == "unpatched" or u_mat is None:
        n_rows = 1 if u_mat is None else int(len(u_mat))
        raw = np.tile(base_lps[None, :], (n_rows, 1))
        return {"delta_lp": np.zeros_like(raw), "raw_lp": raw}

    u_arr = np.asarray(u_mat, dtype=np.float32)
    if u_arr.ndim != 2 or u_arr.shape[1] != 3:
        raise ValueError(f"Expected u_mat shape (N, 3), got {u_arr.shape}")
    N = int(u_arr.shape[0])
    pad = (BATCH_SIZE - (N % BATCH_SIZE)) % BATCH_SIZE
    u_pad = np.vstack([u_arr, np.zeros((pad, 3), dtype=np.float32)]) if pad > 0 else u_arr
    n_tiles = len(u_pad) // BATCH_SIZE

    raw_out = np.empty((len(u_pad), 8), dtype=np.float64)
    delta_out = np.empty((len(u_pad), 8), dtype=np.float64)

    with torch.inference_mode():
        for ci, sp in enumerate(specs):
            V_use = sp["V_modes"][mode]  # (S, D, 3) float32
            cids = sp["c_ids"]
            cids_t = torch.tensor(cids, dtype=torch.long, device=device)  # (c_len,)
            h_cont_b = sp["h_cont_1"].expand(BATCH_SIZE, -1, -1)
            blp = float(sp["base_lp"])

            for ti in range(n_tiles):
                s0 = ti * BATCH_SIZE
                u_t = torch.tensor(u_pad[s0 : s0 + BATCH_SIZE], dtype=torch.float32, device=device)  # (B, 3)
                field = float(alpha) * torch.einsum("sdk,bk->bsd", V_use, u_t)  # (B, S, D)
                h_pred = _forward_tail_kv(
                    model, h_cont_b, pref_kv_1, pref_last_h_1, layer,
                    sp["mask_cont"], sp["pos_cont"], sp["cache_pos"], sp["rot_cont"], field,
                )
                lp_tile = _chunked_mean_target_lp(model.lm_head, h_pred, cids_t, chunk_b=10).cpu().numpy().astype(np.float64)
                del field, h_pred
                raw_out[s0 : s0 + BATCH_SIZE, ci] = lp_tile
                delta_out[s0 : s0 + BATCH_SIZE, ci] = lp_tile - blp

    return {
        "delta_lp": delta_out[:N],
        "raw_lp": raw_out[:N],
    }


def summarize_joint8_scores(score_mat: np.ndarray, true_combos: Sequence[Tuple[int, int, int]]) -> Dict[str, float]:
    preds = np.argmax(score_mat, axis=1)
    n = len(true_combos)
    j_ok = sum(1 for i in range(n) if JOINT_COMBOS_8[int(preds[i])] == tuple(true_combos[i]))
    p_ok = sum(1 for i in range(n) if JOINT_COMBOS_8[int(preds[i])][0] == true_combos[i][0])
    c_ok = sum(1 for i in range(n) if JOINT_COMBOS_8[int(preds[i])][1] == true_combos[i][1])
    s_ok = sum(1 for i in range(n) if JOINT_COMBOS_8[int(preds[i])][2] == true_combos[i][2])
    return {
        "joint8": j_ok / max(n, 1),
        "pol": p_ok / max(n, 1),
        "chem": c_ok / max(n, 1),
        "ring3d": s_ok / max(n, 1),
    }


# ---------------------------------------------------------------------------
# Track B: 2D Simplex Atlas (Equilateral + Affine Barycentric + Norm-Matched)
# ---------------------------------------------------------------------------
def build_2d_simplex_atlas(
    model,
    tok,
    system_prompt: str,
    cal_neu: str,
    cal_fam3: Sequence[str],
    generic_clauses: Sequence[str],
    layer: int,
    device: str,
) -> Dict[str, object]:
    """Build unified post-header 2D simplex atlas containing BOTH equilateral F_eq and exact affine F_aff."""
    p_neu, pb_ids = render_chat_prefix(tok, system_prompt, cal_neu)
    fams = [render_chat_prefix(tok, system_prompt, fu) for fu in cal_fam3]

    keys, F_eqs, F_affs, rads, Hcs = [], [], [], [], []
    s1s, s2s, conds, vnorms_all, interp_errs = [], [], [], [], []

    for ci, clause in enumerate(generic_clauses):
        c_ids = encode_continuation_checked(tok, p_neu, pb_ids, clause, f"m2d_c{ci}")
        for fi, (pf, fids) in enumerate(fams):
            c_f = encode_continuation_checked(tok, pf, fids, clause, f"m2d_c{ci}_f{fi}")
            if c_f != c_ids:
                raise ValueError(f"2D calibration continuation drift on clause {ci}, fam {fi}")
        hn = extract_seq_states(model, tok, pb_ids + c_ids, layer, device)[len(pb_ids) :]
        hfs = [extract_seq_states(model, tok, fids + c_ids, layer, device)[len(fids) :] for _, fids in fams]
        for ti in range(len(c_ids)):
            hf_tok = np.stack([hf[ti] for hf in hfs], axis=0)  # (3, D)
            info = pca_plane_3_equilateral(hf_tok)
            if not info["valid"]:
                continue
            keys.append(hn[ti])
            F_eqs.append(info["F_eq"])
            F_affs.append(info["F_aff"])
            rads.append(info["rad"])
            Hcs.append(info["hc"])
            s1s.append(info["s1"])
            s2s.append(info["s2"])
            conds.append(info["cond"])
            vnorms_all.append(info["vertex_norms"])
            interp_errs.append(info["interp_err"])

    if len(keys) < 8:
        raise RuntimeError(f"Too few valid 2D simplex post-header entries: {len(keys)}")

    keys_arr = np.stack(keys, axis=0).astype(np.float64)
    key_mean = keys_arr.mean(axis=0)
    kc = unit_or_zero(keys_arr - key_mean[None, :])
    vn_arr = np.asarray(vnorms_all, dtype=np.float64)  # (M, 3)

    return {
        "key_mean": key_mean.astype(np.float32),
        "keys_unit": kc.astype(np.float32),
        "F_eq": np.stack(F_eqs, axis=0).astype(np.float32),    # (M, D, 2)
        "F_aff": np.stack(F_affs, axis=0).astype(np.float32),  # (M, D, 2)
        "rads": np.array(rads, dtype=np.float32),              # (M,)
        "Hc": np.stack(Hcs, axis=0).astype(np.float32),        # (M, 3, D)
        "n_post": len(keys),
        "triangle_geometry": {
            "mean_rad": round(float(np.mean(rads)), 4),
            "mean_s1": round(float(np.mean(s1s)), 4),
            "mean_s2": round(float(np.mean(s2s)), 4),
            "median_cond": round(float(np.median(conds)), 4),
            "max_cond": round(float(np.max(conds)), 4),
            "mean_vertex_norms": {
                "ortho": round(float(np.mean(vn_arr[:, 0])), 4),
                "meta": round(float(np.mean(vn_arr[:, 1])), 4),
                "para": round(float(np.mean(vn_arr[:, 2])), 4),
            },
            "vertex_norm_ratio_meta_to_mean_op": round(
                float(np.mean(vn_arr[:, 1]) / max(0.5 * (np.mean(vn_arr[:, 0]) + np.mean(vn_arr[:, 2])), 1e-12)),
                4,
            ),
            "max_affine_interp_err": float(np.max(interp_errs)),
        },
    }


def generate_2d_simplex_doses(
    model,
    tok,
    prompt_ids: Sequence[int],
    assist_start: int,
    layer: int,
    atlas_2d: Dict[str, object],
    *,
    u_vecs: Optional[np.ndarray],
    map_mode: str = "equilateral",  # "equilateral" | "affine" | "affine_norm_matched"
    device: str = "cuda",
    use_cache: bool = True,
    max_new_tokens: int = TARE2D_MAX_NEW_TOKENS,
) -> Dict[str, object]:
    """Unified production `BATCH_SIZE = 60` KV-cached greedy decoder for 2D simplex steering."""
    import torch

    if map_mode not in ("equilateral", "affine", "affine_norm_matched"):
        raise ValueError(f"Unknown 2D map_mode: {map_mode!r}")

    eos_ids, pad_eos_id = get_eos_token_ids(model, tok)
    eos_tensor = torch.tensor(sorted(eos_ids), dtype=torch.long, device=device)

    km_t = torch.tensor(atlas_2d["key_mean"], dtype=torch.float32, device=device)
    ku_t = torch.tensor(atlas_2d["keys_unit"], dtype=torch.float32, device=device)
    Feq_t = torch.tensor(atlas_2d["F_eq"], dtype=torch.float32, device=device)
    Faff_t = torch.tensor(atlas_2d["F_aff"], dtype=torch.float32, device=device)
    r_t = torch.tensor(atlas_2d["rads"], dtype=torch.float32, device=device)
    Hc_t = torch.tensor(atlas_2d["Hc"], dtype=torch.float32, device=device)
    base_row = torch.tensor(list(prompt_ids), dtype=torch.long, device=device)

    unpatched = u_vecs is None
    if unpatched:
        u_arr = np.zeros((1, 2), dtype=np.float32)
    else:
        u_arr = np.asarray(u_vecs, dtype=np.float32)
        if u_arr.ndim != 2 or u_arr.shape[1] != 2:
            raise ValueError(f"Expected u_vecs shape (N, 2), got {u_arr.shape}")

    N = int(len(u_arr))
    pad = (BATCH_SIZE - (N % BATCH_SIZE)) % BATCH_SIZE
    u_pad = np.vstack([u_arr, np.zeros((pad, 2), dtype=np.float32)]) if pad > 0 else u_arr
    n_tiles = len(u_pad) // BATCH_SIZE

    all_texts: List[str] = []
    all_tids: List[List[int]] = []
    disp_norm_sum = 0.0
    disp_norm_cnt = 0
    tile_mismatch_unpatched = 0

    # Exact causal prefix-KV cache for unsteered prompt prefix [0:assist_start] (4x faster on MPS & CUDA!)
    use_prefix_kv = bool(use_cache and assist_start > 0 and assist_start < len(prompt_ids))
    pref_kv_1 = None
    if use_prefix_kv:
        with torch.inference_mode():
            p_pref = base_row[:assist_start].unsqueeze(0)
            pref_kv_1 = model.model(
                input_ids=p_pref,
                attention_mask=torch.ones_like(p_pref),
                use_cache=True,
                return_dict=True,
            ).past_key_values

    for ti in range(n_tiles):
        s0 = ti * BATCH_SIZE
        u_b = None if unpatched else torch.tensor(u_pad[s0 : s0 + BATCH_SIZE], dtype=torch.float32, device=device)
        B = BATCH_SIZE
        seq_full = base_row.unsqueeze(0).expand(B, -1).clone()
        gen_buf = torch.full((B, max_new_tokens), pad_eos_id, dtype=torch.long, device=device)
        finished = torch.zeros(B, dtype=torch.bool, device=device)
        past_kv = _clone_expand_kv(pref_kv_1, B, start_layer=0) if use_prefix_kv else None
        ctx = {"is_pre": True, "active": ~finished}

        def _hook(_mod, _args, output):
            nonlocal disp_norm_sum, disp_norm_cnt
            if u_b is None:
                return output
            h = output[0] if isinstance(output, tuple) else output
            slice_from_ast = (ctx["is_pre"] and not use_prefix_kv) or (not use_cache)
            h_act = h[:, assist_start:, :] if slice_from_ast else h
            h_sub = h_act.float()  # (B, S, D)

            hc = h_sub - km_t[None, None, :]
            hc = hc / torch.clamp(torch.linalg.norm(hc, dim=-1, keepdim=True), min=1e-12)
            lg = torch.matmul(hc, ku_t.T) * TAU_PRIMARY  # (B, S, M)
            w = torch.softmax(lg, dim=-1)
            r_bar = torch.matmul(w, r_t)  # (B, S)
            H_blend = torch.einsum("bsm,mcd->bscd", w, Hc_t)
            r_hat = torch.linalg.norm(H_blend, dim=-1).mean(dim=-1)
            gamma = torch.clamp(r_bar / torch.clamp(r_hat, min=1e-8), max=GAMMA_MAX)

            if map_mode == "equilateral":
                F_loc = torch.einsum("bsm,mdk->bsdk", w, Feq_t)
                delta = torch.einsum("bsdk,bk->bsd", F_loc, u_b) * gamma[:, :, None]
            elif map_mode == "affine":
                F_loc = torch.einsum("bsm,mdk->bsdk", w, Faff_t)
                delta = torch.einsum("bsdk,bk->bsd", F_loc, u_b) * gamma[:, :, None]
            else:
                F_eq_loc = torch.einsum("bsm,mdk->bsdk", w, Feq_t)
                F_aff_loc = torch.einsum("bsm,mdk->bsdk", w, Faff_t)
                d_eq = torch.einsum("bsdk,bk->bsd", F_eq_loc, u_b) * gamma[:, :, None]
                d_aff = torch.einsum("bsdk,bk->bsd", F_aff_loc, u_b) * gamma[:, :, None]
                n_eq = torch.linalg.norm(d_eq, dim=-1, keepdim=True)
                n_aff = torch.clamp(torch.linalg.norm(d_aff, dim=-1, keepdim=True), min=1e-8)
                delta = d_aff * (n_eq / n_aff)

            am = ctx["active"]
            if bool(am.any()):
                na = torch.linalg.norm(delta[am], dim=-1)
                disp_norm_sum += float(na.sum().item())
                disp_norm_cnt += int(na.numel())

            if slice_from_ast:
                out = h.clone()
                out[:, assist_start:, :] = (h_sub + delta).to(h.dtype)
            else:
                out = (h_sub + delta).to(h.dtype)
            return (out, *output[1:]) if isinstance(output, tuple) else out

        handle = model.model.layers[layer - 1].register_forward_hook(_hook) if u_b is not None else None
        try:
            with torch.inference_mode():
                for step_i in range(max_new_tokens):
                    ctx["is_pre"] = (step_i == 0)
                    ctx["active"] = ~finished
                    if use_cache:
                        if step_i == 0:
                            inp = seq_full[:, assist_start:] if use_prefix_kv else seq_full
                        else:
                            inp = seq_full[:, -1:]
                        attn = torch.ones((B, seq_full.shape[1]), dtype=torch.long, device=device)
                        out = model.model(
                            input_ids=inp,
                            attention_mask=attn,
                            past_key_values=past_kv,
                            use_cache=True,
                            return_dict=True,
                        )
                        past_kv = out.past_key_values
                        h_last = out.last_hidden_state
                    else:
                        attn = torch.ones_like(seq_full)
                        h_last = model.model(
                            input_ids=seq_full, attention_mask=attn, use_cache=False, return_dict=True
                        ).last_hidden_state
                    logits = model.lm_head(h_last[:, -1, :]).float()
                    nxt = logits.argmax(dim=-1)
                    nxt = torch.where(finished, torch.full_like(nxt, pad_eos_id), nxt)
                    gen_buf[:, step_i] = nxt
                    seq_full = torch.cat([seq_full, nxt.unsqueeze(1)], dim=1)
                    finished = finished | torch.isin(nxt, eos_tensor)
                    if bool(finished.all()):
                        break
        finally:
            if handle is not None:
                handle.remove()

        gen_np = gen_buf.cpu().numpy()
        tile_tids = []
        tile_txts = []
        for bi in range(B):
            row = gen_np[bi].tolist()
            cut_e = next((j for j, tid in enumerate(row) if tid in eos_ids), len(row))
            tids = row[:cut_e]
            tile_tids.append(tids)
            tile_txts.append(tok.decode(tids, skip_special_tokens=True))
        if unpatched:
            tile_mismatch_unpatched = int(sum(1 for t in tile_tids if t != tile_tids[0]))
            all_tids.append(tile_tids[0])
            all_texts.append(tile_txts[0])
            break
        all_tids.extend(tile_tids)
        all_texts.extend(tile_txts)

    return {
        "texts": all_texts[:N],
        "token_ids": all_tids[:N],
        "mean_disp_norm": float(disp_norm_sum / max(disp_norm_cnt, 1)),
        "tile_mismatch_unpatched": tile_mismatch_unpatched,
    }


def build_merged_2d_screen_grid() -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return deduplicated merged grid covering BOTH [-2.0, +2.0]^2 (17x17) and [-1.5, +1.5]^2 (17x17)."""
    g2 = np.linspace(-2.0, 2.0, 17, dtype=np.float64)
    g15 = np.linspace(-1.5, 1.5, 17, dtype=np.float64)
    pts2 = np.stack(np.meshgrid(g2, g2, indexing="xy"), axis=-1).reshape(-1, 2)
    pts15 = np.stack(np.meshgrid(g15, g15, indexing="xy"), axis=-1).reshape(-1, 2)

    seen: Dict[Tuple[float, float], int] = {}
    uniq: List[List[float]] = []
    idx2 = np.empty(len(pts2), dtype=np.int64)
    idx15 = np.empty(len(pts15), dtype=np.int64)
    for i, (x, y) in enumerate(pts2):
        key = (round(float(x), 8), round(float(y), 8))
        if key not in seen:
            seen[key] = len(uniq)
            uniq.append([float(x), float(y)])
        idx2[i] = seen[key]
    for i, (x, y) in enumerate(pts15):
        key = (round(float(x), 8), round(float(y), 8))
        if key not in seen:
            seen[key] = len(uniq)
            uniq.append([float(x), float(y)])
        idx15[i] = seen[key]
    return np.asarray(uniq, dtype=np.float64), idx2, idx15


def select_2d_tare_candidates(grid_pts: np.ndarray, grid_labels: Sequence[str], top_k: int = 8) -> Tuple[bool, List[np.ndarray]]:
    """Deterministically rank top-K candidate centers (||t||_inf <= 1.1875) by triple-point proximity."""
    lbl_arr = np.asarray(grid_labels)
    cands = grid_pts[np.max(np.abs(grid_pts), axis=1) <= TARE2D_CENTER_LINF_MAX + 1e-9]
    has_all3 = all(np.any(lbl_arr == c) for c in SITE_NAMES_2D)
    if has_all3:
        pts_o = grid_pts[lbl_arr == "ortho"]
        pts_m = grid_pts[lbl_arr == "meta"]
        pts_p = grid_pts[lbl_arr == "para"]
        scored = []
        for c in cands:
            do = float(np.min(np.linalg.norm(pts_o - c[None, :], axis=1)))
            dm = float(np.min(np.linalg.norm(pts_m - c[None, :], axis=1)))
            dp = float(np.min(np.linalg.norm(pts_p - c[None, :], axis=1)))
            prox = max(do, dm, dp) + 0.1 * (do + dm + dp)
            scored.append((round(prox, 10), round(float(np.linalg.norm(c)), 10), round(float(c[0]), 8), round(float(c[1]), 8), c))
        scored.sort(key=lambda z: (z[0], z[1], z[2], z[3]))
        return True, [z[4] for z in scored[:top_k]]

    # Fallback deterministic candidate list near origin when <3 classes appear on the grid
    scored_fb = []
    for c in cands:
        scored_fb.append((round(float(np.linalg.norm(c)), 10), round(float(c[0]), 8), round(float(c[1]), 8), c))
    scored_fb.sort(key=lambda z: (z[0], z[1], z[2]))
    return False, [z[3] for z in scored_fb[:top_k]]


def screen_2d_simplex_tare(
    model,
    tok,
    prompt_ids: Sequence[int],
    assist_start: int,
    layer: int,
    atlas_2d: Dict[str, object],
    map_mode: str,
    device: str,
) -> Dict[str, object]:
    """Run complete molecule-blind Commit-1a 2D vector tare screen for one (model, prompt, map_mode)."""
    uniq_pts, idx2, idx15 = build_merged_2d_screen_grid()
    unp = generate_2d_simplex_doses(model, tok, prompt_ids, assist_start, layer, atlas_2d, u_vecs=None, map_mode=map_mode, device=device)
    grid_gen = generate_2d_simplex_doses(model, tok, prompt_ids, assist_start, layer, atlas_2d, u_vecs=uniq_pts, map_mode=map_mode, device=device)
    grid_lbls = [parse_2d_label(t) for t in grid_gen["texts"]]

    counts_merged = dict(Counter(grid_lbls))
    counts_box2 = dict(Counter(grid_lbls[int(i)] for i in idx2))
    counts_box15 = dict(Counter(grid_lbls[int(i)] for i in idx15))

    has_all3, top_cands = select_2d_tare_candidates(uniq_pts, grid_lbls, top_k=8)

    # Evaluate all top-8 candidates at center + 4 coordinate perturbations (+/- 0.0625 e_i) x 3 canonical vertices
    offsets = (
        (0.0, 0.0),
        (TARE2D_PERTURB_STEP, 0.0),
        (-TARE2D_PERTURB_STEP, 0.0),
        (0.0, TARE2D_PERTURB_STEP),
        (0.0, -TARE2D_PERTURB_STEP),
    )
    eval_vecs = []
    for c in top_cands:
        for ox, oy in offsets:
            c_sh = np.array([c[0] + ox, c[1] + oy], dtype=np.float64)
            for si in range(3):
                eval_vecs.append(c_sh + TARE2D_ALPHA_PRIMARY * Y3_UNIT[si])
    eval_res = generate_2d_simplex_doses(
        model, tok, prompt_ids, assist_start, layer, atlas_2d,
        u_vecs=np.asarray(eval_vecs, dtype=np.float32),
        map_mode=map_mode,
        device=device,
    )

    cand_records = []
    qualified_cands = []
    for ci, c in enumerate(top_cands):
        base = ci * 15
        c_txts = eval_res["texts"][base : base + 3]
        c_tids = eval_res["token_ids"][base : base + 3]
        c_lbls = [parse_2d_label(t) for t in c_txts]
        center_hits = sum(1 for si in range(3) if c_lbls[si] == SITE_NAMES_2D[si])

        p_hits = 0
        perturb_detail = []
        for pi in range(1, 5):
            off_base = base + pi * 3
            ptxts = eval_res["texts"][off_base : off_base + 3]
            plbls = [parse_2d_label(t) for t in ptxts]
            h_pi = sum(1 for si in range(3) if plbls[si] == SITE_NAMES_2D[si])
            p_hits += h_pi
            perturb_detail.append({"offset": list(offsets[pi]), "labels": plbls, "hits": h_pi})

        qual = (center_hits == 3) and (p_hits == 12)
        rec = {
            "t_vec": [float(c[0]), float(c[1])],
            "norm": float(np.linalg.norm(c)),
            "alpha": TARE2D_ALPHA_PRIMARY,
            "center_hits": center_hits,
            "perturb_hits": p_hits,
            "total_hits": center_hits + p_hits,
            "qualified": qual,
            "center_labels": c_lbls,
            "center_texts": c_txts,
            "center_token_ids": c_tids,
            "perturbations": perturb_detail,
        }
        cand_records.append(rec)
        if qual:
            qualified_cands.append(rec)

    selected = None
    if qualified_cands:
        qualified_cands.sort(key=lambda r: (round(r["norm"], 10), round(r["t_vec"][0], 8), round(r["t_vec"][1], 8)))
        selected = qualified_cands[0]

    # Prespecified best-hit fallback strictly as a disclosed non-qualified comparator for J3
    cand_sorted_fb = sorted(
        cand_records,
        key=lambda r: (-r["total_hits"], -r["center_hits"], round(r["norm"], 10), round(r["t_vec"][0], 8), round(r["t_vec"][1], 8)),
    )
    best_fallback = cand_sorted_fb[0] if cand_sorted_fb else None

    return {
        "map_mode": map_mode,
        "alpha": TARE2D_ALPHA_PRIMARY,
        "unpatched": {
            "text": unp["texts"][0],
            "token_ids": unp["token_ids"][0],
            "label": parse_2d_label(unp["texts"][0]),
            "tile_mismatch_unpatched": unp["tile_mismatch_unpatched"],
        },
        "grid_counts_merged": counts_merged,
        "grid_counts_box2": counts_box2,
        "grid_counts_box15": counts_box15,
        "grid_mean_disp_norm": round(float(grid_gen["mean_disp_norm"]), 4),
        "has_all3_on_merged_grid": has_all3,
        "qualified": selected is not None,
        "selected_tare": selected,
        "best_fallback_nonqualified": best_fallback,
        "candidates_tested": cand_records,
        "grid_transcripts": [
            {"u": [round(float(uniq_pts[i, 0]), 6), round(float(uniq_pts[i, 1]), 6)], "label": grid_lbls[i], "text": grid_gen["texts"][i], "token_ids": grid_gen["token_ids"][i]}
            for i in range(len(uniq_pts))
        ],
    }


# ---------------------------------------------------------------------------
# Optional 3D Vector-Tare Structured Free-Gen Engine & 27-Center Screen
# ---------------------------------------------------------------------------
def generate_3d_joint_fg(
    model,
    tok,
    prompt_ids: Sequence[int],
    assist_start: int,
    layer: int,
    atlases_3: Dict[str, Dict[str, object]],
    *,
    u_mat: np.ndarray,
    mode: str = "stack_cr_ortho",
    device: str = "cuda",
    max_new_tokens: int = TARE3D_FG_MAX_NEW_TOKENS,
) -> Dict[str, object]:
    """Production `BATCH_SIZE = 60` KV-cached greedy decoder for 3-axis joint steering."""
    import torch

    eos_ids, pad_eos_id = get_eos_token_ids(model, tok)
    eos_tensor = torch.tensor(sorted(eos_ids), dtype=torch.long, device=device)

    ax_t = {}
    router = _build_unified_clause_router(atlases_3, device)
    for ax in JOINT_AXES_3:
        atl = atlases_3[ax]
        mask_p = np.asarray(atl["is_post_header"], dtype=bool)
        ax_t[ax] = {
            "km": torch.tensor(np.asarray(atl["h_neu_mean"], dtype=np.float64), dtype=torch.float32, device=device),
            "ku": torch.tensor(np.asarray(atl["keys_unit"], dtype=np.float64)[mask_p], dtype=torch.float32, device=device),
            "dv": torch.tensor(np.asarray(atl["delta_all"], dtype=np.float64)[mask_p], dtype=torch.float32, device=device),
            "r": torch.tensor(np.asarray(atl["rad_all"], dtype=np.float64)[mask_p], dtype=torch.float32, device=device),
            "n": int(mask_p.sum()),
        }

    u_arr = np.asarray(u_mat, dtype=np.float32)
    N = int(len(u_arr))
    pad = (BATCH_SIZE - (N % BATCH_SIZE)) % BATCH_SIZE
    u_pad = np.vstack([u_arr, np.zeros((pad, 3), dtype=np.float32)]) if pad > 0 else u_arr
    n_tiles = len(u_pad) // BATCH_SIZE
    base_row = torch.tensor(list(prompt_ids), dtype=torch.long, device=device)

    all_texts: List[str] = []
    all_tids: List[List[int]] = []

    use_prefix_kv = bool(assist_start > 0 and assist_start < len(prompt_ids))
    pref_kv_1 = None
    if use_prefix_kv:
        with torch.inference_mode():
            p_pref = base_row[:assist_start].unsqueeze(0)
            pref_kv_1 = model.model(
                input_ids=p_pref,
                attention_mask=torch.ones_like(p_pref),
                use_cache=True,
                return_dict=True,
            ).past_key_values

    for ti in range(n_tiles):
        s0 = ti * BATCH_SIZE
        u_b = torch.tensor(u_pad[s0 : s0 + BATCH_SIZE], dtype=torch.float32, device=device)
        B = BATCH_SIZE
        seq_full = base_row.unsqueeze(0).expand(B, -1).clone()
        gen_buf = torch.full((B, max_new_tokens), pad_eos_id, dtype=torch.long, device=device)
        finished = torch.zeros(B, dtype=torch.bool, device=device)
        past_kv = _clone_expand_kv(pref_kv_1, B, start_layer=0) if use_prefix_kv else None
        ctx = {"is_pre": True}

        def _hook(_mod, _args, output):
            h = output[0] if isinstance(output, tuple) else output
            slice_from_ast = ctx["is_pre"] and (not use_prefix_kv)
            h_act = h[:, assist_start:, :] if slice_from_ast else h
            h_sub = h_act.float()  # (B, S, D)
            v_axes = []
            for ax in JOINT_AXES_3:
                at = ax_t[ax]
                hc = h_sub - at["km"][None, None, :]
                hc = hc / torch.clamp(torch.linalg.norm(hc, dim=-1, keepdim=True), min=1e-12)
                lg = torch.matmul(hc, at["ku"].T) * TAU_PRIMARY
                w = torch.softmax(lg, dim=-1)
                r_bar = torch.matmul(w, at["r"])
                v_blend = torch.matmul(w, at["dv"])
                r_hat = torch.clamp(torch.linalg.norm(v_blend, dim=-1), min=1e-8)
                gamma = torch.clamp(r_bar / r_hat, max=GAMMA_MAX)
                v_axes.append(v_blend * gamma[:, :, None])
            V = torch.stack(v_axes, dim=-1)  # (B, S, D, 3)
            if "ortho" in mode:
                norms = torch.clamp(torch.linalg.norm(V, dim=2, keepdim=True), min=1e-8)
                Vn = V / norms
                G_gram = torch.matmul(Vn.transpose(2, 3), Vn)
                G_gram = 0.5 * (G_gram + G_gram.transpose(2, 3))
                evals_g, evecs_g = torch.linalg.eigh(G_gram)
                inv_sqrt = torch.clamp(evals_g, min=LOWDIN_EIG_FLOOR).rsqrt()
                G_isq = torch.matmul(evecs_g * inv_sqrt[:, :, None, :], evecs_g.transpose(2, 3))
                V_use = torch.matmul(Vn, G_isq) * norms
            else:
                V_use = V
            if "cr" in mode:
                G_gate = _compute_unified_cr_gates(h_sub, router)  # (B, S, 3)
                V_use = V_use * G_gate[:, :, None, :]
            delta = torch.einsum("bsdk,bk->bsd", V_use, u_b)
            if slice_from_ast:
                out = h.clone()
                out[:, assist_start:, :] = (h_sub + delta).to(h.dtype)
            else:
                out = (h_sub + delta).to(h.dtype)
            return (out, *output[1:]) if isinstance(output, tuple) else out

        handle = model.model.layers[layer - 1].register_forward_hook(_hook)
        try:
            with torch.inference_mode():
                for step_i in range(max_new_tokens):
                    ctx["is_pre"] = (step_i == 0)
                    if step_i == 0:
                        inp = seq_full[:, assist_start:] if use_prefix_kv else seq_full
                    else:
                        inp = seq_full[:, -1:]
                    attn = torch.ones((B, seq_full.shape[1]), dtype=torch.long, device=device)
                    out = model.model(
                        input_ids=inp,
                        attention_mask=attn,
                        past_key_values=past_kv,
                        use_cache=True,
                        return_dict=True,
                    )
                    past_kv = out.past_key_values
                    logits = model.lm_head(out.last_hidden_state[:, -1, :]).float()
                    nxt = logits.argmax(dim=-1)
                    nxt = torch.where(finished, torch.full_like(nxt, pad_eos_id), nxt)
                    gen_buf[:, step_i] = nxt
                    seq_full = torch.cat([seq_full, nxt.unsqueeze(1)], dim=1)
                    finished = finished | torch.isin(nxt, eos_tensor)
                    if bool(finished.all()):
                        break
        finally:
            handle.remove()

        gen_np = gen_buf.cpu().numpy()
        for bi in range(B):
            row = gen_np[bi].tolist()
            cut_e = next((j for j, tid in enumerate(row) if tid in eos_ids), len(row))
            all_tids.append(row[:cut_e])
            all_texts.append(tok.decode(row[:cut_e], skip_special_tokens=True))

    return {"texts": all_texts[:N], "token_ids": all_tids[:N]}


def screen_3d_vector_tare(
    model,
    tok,
    system_prompt: str,
    layer: int,
    atlases_3: Dict[str, Dict[str, object]],
    device: str,
) -> Dict[str, object]:
    """Optional 27-center molecule-blind 3D vector-tare screen (Astra Sec. 3.5)."""
    p_str, p_ids = render_chat_prefix(tok, system_prompt, JOINT3D_FG_PROMPT["user"])
    l_ids = encode_continuation_checked(tok, p_str, p_ids, JOINT3D_FG_PROMPT["lead_in"], "j3d_fg_lead")
    full_ids = p_ids + l_ids
    ast = len(p_ids)

    centers = [(x, y, z) for x in (-0.5, 0.0, 0.5) for y in (-0.5, 0.0, 0.5) for z in (-0.5, 0.0, 0.5)]
    corners = np.array(
        [[(1.0 if p else -1.0), (1.0 if c else -1.0), (1.0 if s else -1.0)] for p, c, s in JOINT_COMBOS_8],
        dtype=np.float32,
    )

    batch_vecs = []
    for cx, cy, cz in centers:
        c_v = np.array([cx, cy, cz], dtype=np.float32)
        for ci in range(8):
            batch_vecs.append(c_v + TARE3D_ALPHA_PRIMARY * corners[ci])
    res_p = generate_3d_joint_fg(
        model, tok, full_ids, ast, layer, atlases_3,
        u_mat=np.asarray(batch_vecs, dtype=np.float32),
        mode="stack_cr_ortho",
        device=device,
    )

    center_recs = []
    perfect_085 = []
    for k, c_tup in enumerate(centers):
        txts = res_p["texts"][8 * k : 8 * k + 8]
        tids = res_p["token_ids"][8 * k : 8 * k + 8]
        parsed = [parse_joint3d_fg(t) for t in txts]
        hits = sum(1 for ci in range(8) if parsed[ci][0] == JOINT_COMBOS_8[ci])
        rec = {
            "center": list(c_tup),
            "norm": float(math.sqrt(sum(v * v for v in c_tup))),
            "hits_085": hits,
            "parsed_085": [list(p[0]) if p[0] is not None else p[1] for p in parsed],
            "texts_085": txts,
            "token_ids_085": tids,
        }
        center_recs.append(rec)
        if hits == 8:
            perfect_085.append(rec)

    qualified = []
    if perfect_085:
        for rec in perfect_085:
            c_v = np.array(rec["center"], dtype=np.float32)
            stab_ok = True
            stab_hits = {}
            for a_st in TARE3D_ALPHA_STABILITY:
                u_st = np.array([c_v + a_st * corners[ci] for ci in range(8)], dtype=np.float32)
                r_st = generate_3d_joint_fg(model, tok, full_ids, ast, layer, atlases_3, u_mat=u_st, mode="stack_cr_ortho", device=device)
                p_st = [parse_joint3d_fg(t) for t in r_st["texts"]]
                h_st = sum(1 for ci in range(8) if p_st[ci][0] == JOINT_COMBOS_8[ci])
                stab_hits[str(a_st)] = h_st
                if h_st != 8:
                    stab_ok = False
            rec["stability_hits"] = stab_hits
            rec["qualified"] = stab_ok
            if stab_ok:
                qualified.append(rec)

    selected = None
    if qualified:
        qualified.sort(key=lambda r: (round(r["norm"], 10), r["center"]))
        selected = qualified[0]

    best_any = max(center_recs, key=lambda r: (r["hits_085"], -r["norm"]))
    return {
        "status": "QUALIFIED" if selected is not None else "UNAVAILABLE",
        "alpha_primary": TARE3D_ALPHA_PRIMARY,
        "alpha_stability": list(TARE3D_ALPHA_STABILITY),
        "n_centers_tested": len(centers),
        "n_perfect_085": len(perfect_085),
        "n_qualified": len(qualified),
        "selected_tare_3d": selected,
        "best_085_hits": int(best_any["hits_085"]),
        "best_085_sample": {
            "center": best_any["center"],
            "hits_085": best_any["hits_085"],
            "texts_085": best_any["texts_085"],
        },
    }
