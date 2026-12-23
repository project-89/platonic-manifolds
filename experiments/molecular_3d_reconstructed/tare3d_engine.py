"""Unified production inference, molecule-blind tare calibration, and symmetric clipping engine for M3D-26 (tare3d01).

ONE production generation implementation (`generate_production_doses`) and ONE production
forced-choice implementation (`score_fc_block_u`) shared identically by BOTH the Commit-1a
molecule-blind tare/depth screen (`tare3d_screen.py`) and the Commit-2 molecular GPU evaluation
(`tare3d_gpu.py`).

Scalar coordinate convention everywhere:
  - `u` is the ACTUAL field scalar multiplying the frozen 1D atlas field `v_rest(h)`.
  - For molecular doses `s_mol` with gain `alpha`, centered tare `t`, absolute limit `U = 2.0`,
    and symmetric budget `D_t = U - |t|` (or common `D = U - max(|t_dyn|, |t_const|)`):
        d_t(s) = clip(alpha * s, -D_t, +D_t)
        u_t(s) = t + d_t(s)
        u_swap(s) = t - d_t(s)
  - For `const_post_only` with unit constant direction `c_hat`, at identical history `h`:
        F_D(h, u) = u * v_rest(h)
        F_C(h, u) = (u * ||v_rest(h)||) * c_hat
    so the sign is the exact EFFECTIVE scalar sign (including `t`) and `||F_C|| == ||F_D||`.
"""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

try:
    from .speak3d_gpu import _capture_pre_cut, _forward_tail, precompute_fc_specs_and_cache
    from .speak3d_oracle_screen import (
        BATCH_SIZE,
        FC_MARGIN_FLOOR,
        GAMMA_MAX,
        INSTRUCT_MODELS,
        MAX_NEW_TOKENS,
        MAX_TILE_SPREAD_TOL,
        TAU_PRIMARY,
        build_1d_chat_atlas,
        compute_1d_routing_gamma_torch,
        encode_continuation_checked,
        file_sha256,
        first_diff_idx,
        get_eos_token_ids,
        load_instruct_model,
        render_chat_prefix,
    )
    from .speak3d_parser import parse_domain_output
except ImportError:
    from speak3d_gpu import _capture_pre_cut, _forward_tail, precompute_fc_specs_and_cache
    from speak3d_oracle_screen import (
        BATCH_SIZE,
        FC_MARGIN_FLOOR,
        GAMMA_MAX,
        INSTRUCT_MODELS,
        MAX_NEW_TOKENS,
        MAX_TILE_SPREAD_TOL,
        TAU_PRIMARY,
        build_1d_chat_atlas,
        compute_1d_routing_gamma_torch,
        encode_continuation_checked,
        file_sha256,
        first_diff_idx,
        get_eos_token_ids,
        load_instruct_model,
        render_chat_prefix,
    )
    from speak3d_parser import parse_domain_output

# ---------------------------------------------------------------------------
# Locked Commit-1a Molecule-Blind Tare Constants (exact dyadic floats!)
# ---------------------------------------------------------------------------
TARE_CLIP_U = 2.0
TARE_GRID_STEP = 1.0 / 32.0        # 0.03125
TARE_HALF_STEP = 1.0 / 64.0        # 0.015625
TARE_ABS_MAX = 1.5
TARE_TRANSITION_WIDTH_MAX = 0.375
TARE_FLANK_INNER = 0.1875          # 6/32
TARE_FLANK_OUTER = 0.50            # 16/32
TARE_VALID_PROBE_OFFSETS = (-0.50, -0.25, 0.25, 0.50)
TARE_PERM_SEED = 20260326

# Uniform 129-point grid on [-2.0, +2.0] with spacing 1/32 (includes 0.0)
TARE_GRID_U = np.array([k / 32.0 for k in range(-64, 65)], dtype=np.float64)
# Staggered 128-point half-grid on [-2.0 + 1/64, +2.0 - 1/64] with spacing 1/32
TARE_STAGGER_GRID_U = np.array([(2 * k + 1) / 64.0 for k in range(-64, 64)], dtype=np.float64)

T4_MIN_BILATERAL_SLOTS = 4
T4_MARGIN_FLOOR = FC_MARGIN_FLOOR  # 0.05


def get_tare_permutation_indices(n: int = len(TARE_GRID_U), seed: int = TARE_PERM_SEED) -> np.ndarray:
    """Deterministic permutation of grid row indices for batch-position invariance audit."""
    rng = np.random.default_rng(seed)
    return rng.permutation(n).astype(np.int64)


def get_duplicate_audit_source_indices(n_grid: int = len(TARE_GRID_U)) -> Tuple[np.ndarray, int]:
    """Deterministic source indices from tiles 0..1 placed into the trailing unused slots of tile 2."""
    rem = n_grid % BATCH_SIZE
    n_pad = (BATCH_SIZE - rem) % BATCH_SIZE
    # Pick evenly spaced indices from the first two full tiles [0 .. 2*BATCH_SIZE-1]
    avail = min(n_grid - rem, 2 * BATCH_SIZE)
    if n_pad == 0 or avail <= 0:
        return np.zeros(0, dtype=np.int64), 0
    src = np.linspace(0, avail - 1, num=n_pad, dtype=np.int64)
    return src, n_pad


def compute_centered_doses(
    s_mol: np.ndarray,
    *,
    alpha: float,
    t: float,
    D_budget: Optional[float] = None,
    clip_u: float = TARE_CLIP_U,
) -> Dict[str, object]:
    """Compute exact symmetric centered-clipped scalars around tare `t`.

    d_t(s) = clip(alpha * s, -D, +D)
    u_tared(s) = t + d_t(s)
    u_swap(s) = t - d_t(s)
    u_amp_matched(s) = d_t(s)
    u_hist(s) = alpha * s
    """
    s64 = np.asarray(s_mol, dtype=np.float64)
    D = float(clip_u - abs(t)) if D_budget is None else float(D_budget)
    if D < -1e-12 or D > clip_u - abs(t) + 1e-12:
        raise ValueError(f"Invalid centered clip budget D={D} for t={t}, U={clip_u}")
    D = max(0.0, D)
    u_hist = float(alpha) * s64
    d_t = np.clip(u_hist, -D, D)
    u_tared = float(t) + d_t
    u_swap = float(t) - d_t
    n_clip_pos = int(np.sum(u_hist > D + 1e-12))
    n_clip_neg = int(np.sum(u_hist < -D - 1e-12))
    n_tot = int(s64.size)
    return {
        "D_budget": D,
        "u_hist": u_hist,
        "d_t": d_t,
        "u_tared": u_tared,
        "u_swap": u_swap,
        "n_clip_pos": n_clip_pos,
        "n_clip_neg": n_clip_neg,
        "clip_frac": float((n_clip_pos + n_clip_neg) / max(n_tot, 1)),
    }


def count_adjacent_reversals(u_grid: Sequence[float], verdicts: Sequence[str]) -> int:
    """Count adjacent positive -> negative polarity reversals sorted by ascending u."""
    order = np.argsort(np.asarray(u_grid, dtype=np.float64), kind="mergesort")
    pol = [verdicts[i] for i in order if verdicts[i] in ("negative", "positive")]
    return sum(1 for a, b in zip(pol, pol[1:]) if a == "positive" and b == "negative")


def analyze_tare_grid(
    u_grid: Sequence[float],
    verdicts: Sequence[str],
    *,
    perm_verdicts: Optional[Sequence[str]] = None,
    perm_texts: Optional[Sequence[str]] = None,
    primary_texts: Optional[Sequence[str]] = None,
    dup_source_indices: Optional[Sequence[int]] = None,
    dup_verdicts: Optional[Sequence[str]] = None,
    dup_texts: Optional[Sequence[str]] = None,
    dup_tok0_margins: Optional[Sequence[float]] = None,
    primary_tok0_margins: Optional[Sequence[float]] = None,
) -> Dict[str, object]:
    """Deterministic Commit-1a molecule-blind transition-center analysis on the 129-point uniform grid.

    Never flips atlas polarity. Allows narrow non-monotone overlap `L > R` when `|L - R| <= 0.375`
    and both flanks `[t - 0.50, t - 0.1875]` and `[t + 0.1875, t + 0.50]` are 100% clean.
    """
    u_arr = np.asarray(u_grid, dtype=np.float64)
    n = int(len(u_arr))
    if len(verdicts) != n:
        raise ValueError(f"u_grid len {n} != verdicts len {len(verdicts)}")

    counts = {k: int(sum(1 for v in verdicts if v == k)) for k in ("negative", "positive", "none", "conflict")}
    neg_idx = [i for i, v in enumerate(verdicts) if v == "negative"]
    pos_idx = [i for i, v in enumerate(verdicts) if v == "positive"]
    n_reversals = count_adjacent_reversals(u_arr, verdicts)

    # Full-grid permutation and duplicate-position audits (always reported even on failure)
    perm_audit: Dict[str, object] = {"evaluated": perm_verdicts is not None}
    if perm_verdicts is not None:
        if len(perm_verdicts) != n:
            raise ValueError("perm_verdicts length mismatch")
        v_match = int(sum(1 for a, b in zip(verdicts, perm_verdicts) if a == b))
        perm_audit["n_verdict_match"] = v_match
        perm_audit["n_verdict_mismatch"] = n - v_match
        perm_audit["verdict_match_frac"] = float(v_match / max(n, 1))
        if primary_texts is not None and perm_texts is not None:
            t_match = int(sum(1 for a, b in zip(primary_texts, perm_texts) if a == b))
            perm_audit["n_text_match"] = t_match
            perm_audit["n_text_mismatch"] = n - t_match
            perm_audit["text_match_frac"] = float(t_match / max(n, 1))

    dup_audit: Dict[str, object] = {"evaluated": dup_source_indices is not None and dup_verdicts is not None}
    if dup_source_indices is not None and dup_verdicts is not None:
        nd = len(dup_source_indices)
        dv_match = int(sum(1 for si, dv in zip(dup_source_indices, dup_verdicts) if verdicts[int(si)] == dv))
        dup_audit["n_duplicates"] = nd
        dup_audit["n_verdict_match"] = dv_match
        dup_audit["n_verdict_mismatch"] = nd - dv_match
        if primary_texts is not None and dup_texts is not None:
            dt_match = int(sum(1 for si, dt in zip(dup_source_indices, dup_texts) if primary_texts[int(si)] == dt))
            dup_audit["n_text_match"] = dt_match
            dup_audit["n_text_mismatch"] = nd - dt_match
        if primary_tok0_margins is not None and dup_tok0_margins is not None and nd > 0:
            m_diffs = [abs(float(primary_tok0_margins[int(si)]) - float(dm)) for si, dm in zip(dup_source_indices, dup_tok0_margins)]
            dup_audit["max_tok0_margin_diff"] = float(max(m_diffs))

    reasons: List[str] = []
    if not neg_idx or not pos_idx:
        reasons.append("missing_polarity")
        return {
            "primary_passed": False,
            "failure_reasons": reasons,
            "counts": counts,
            "n_reversals": int(n_reversals),
            "L_max_neg": float(max(u_arr[i] for i in neg_idx)) if neg_idx else None,
            "R_min_pos": float(min(u_arr[i] for i in pos_idx)) if pos_idx else None,
            "t_candidate": None,
            "transition_width": None,
            "transition_overlap": None,
            "perm_audit": perm_audit,
            "dup_audit": dup_audit,
        }

    L = float(max(u_arr[i] for i in neg_idx))
    R = float(min(u_arr[i] for i in pos_idx))
    t = 0.5 * (L + R)
    width = abs(L - R)
    overlap = max(0.0, L - R)

    if abs(t) > TARE_ABS_MAX + 1e-12:
        reasons.append(f"center_out_of_bounds(|t|={abs(t):.6f}>{TARE_ABS_MAX})")
    if width > TARE_TRANSITION_WIDTH_MAX + 1e-12:
        reasons.append(f"transition_too_wide(|L-R|={width:.6f}>{TARE_TRANSITION_WIDTH_MAX})")

    eps = 1e-12
    neg_flank_idx = [i for i, u in enumerate(u_arr) if (t - TARE_FLANK_OUTER) - eps <= u <= (t - TARE_FLANK_INNER) + eps]
    pos_flank_idx = [i for i, u in enumerate(u_arr) if (t + TARE_FLANK_INNER) - eps <= u <= (t + TARE_FLANK_OUTER) + eps]

    neg_flank_clean = len(neg_flank_idx) > 0 and all(verdicts[i] == "negative" for i in neg_flank_idx)
    pos_flank_clean = len(pos_flank_idx) > 0 and all(verdicts[i] == "positive" for i in pos_flank_idx)
    if not neg_flank_clean:
        bad = [(float(u_arr[i]), verdicts[i]) for i in neg_flank_idx if verdicts[i] != "negative"]
        reasons.append(f"dirty_neg_flank(n={len(neg_flank_idx)},bad={len(bad)})")
    if not pos_flank_clean:
        bad = [(float(u_arr[i]), verdicts[i]) for i in pos_flank_idx if verdicts[i] != "positive"]
        reasons.append(f"dirty_pos_flank(n={len(pos_flank_idx)},bad={len(bad)})")

    # Reject contradictory polarity strictly outside the transition zone [t - 0.1875, t + 0.1875]
    contra_left = [float(u_arr[i]) for i, u in enumerate(u_arr) if u < (t - TARE_FLANK_INNER) - eps and verdicts[i] == "positive"]
    contra_right = [float(u_arr[i]) for i, u in enumerate(u_arr) if u > (t + TARE_FLANK_INNER) + eps and verdicts[i] == "negative"]
    if contra_left or contra_right:
        reasons.append(f"contradictory_outside_transition(left={len(contra_left)},right={len(contra_right)})")

    # Flank stability under row permutation and duplicate batch-position audit
    flank_idx_set = set(neg_flank_idx) | set(pos_flank_idx)
    if perm_verdicts is not None:
        perm_flank_mm = [float(u_arr[i]) for i in sorted(flank_idx_set) if verdicts[i] != perm_verdicts[i]]
        perm_audit["flank_verdict_mismatches"] = perm_flank_mm
        if perm_flank_mm:
            reasons.append(f"perm_flank_unstable(n={len(perm_flank_mm)})")
    if dup_source_indices is not None and dup_verdicts is not None:
        dup_flank_mm = [
            float(u_arr[int(si)])
            for si, dv in zip(dup_source_indices, dup_verdicts)
            if int(si) in flank_idx_set and verdicts[int(si)] != dv
        ]
        dup_audit["flank_verdict_mismatches"] = dup_flank_mm
        if dup_flank_mm:
            reasons.append(f"dup_flank_unstable(n={len(dup_flank_mm)})")

    # Remote unparsed tails reported separately (NOT a failure when flanks are 100% clean)
    remote_neg_unparsed = [
        {"u": float(u_arr[i]), "verdict": verdicts[i]}
        for i, u in enumerate(u_arr)
        if u < (t - TARE_FLANK_OUTER) - eps and verdicts[i] in ("none", "conflict")
    ]
    remote_pos_unparsed = [
        {"u": float(u_arr[i]), "verdict": verdicts[i]}
        for i, u in enumerate(u_arr)
        if u > (t + TARE_FLANK_OUTER) + eps and verdicts[i] in ("none", "conflict")
    ]

    return {
        "primary_passed": len(reasons) == 0,
        "failure_reasons": reasons,
        "counts": counts,
        "n_reversals": int(n_reversals),
        "L_max_neg": L,
        "R_min_pos": R,
        "t_candidate": t,
        "transition_width": width,
        "transition_overlap": overlap,
        "n_neg_flank_pts": len(neg_flank_idx),
        "n_pos_flank_pts": len(pos_flank_idx),
        "neg_flank_clean": bool(neg_flank_clean),
        "pos_flank_clean": bool(pos_flank_clean),
        "contradictory_left_u": contra_left,
        "contradictory_right_u": contra_right,
        "remote_neg_tail_unparsed": remote_neg_unparsed,
        "remote_pos_tail_unparsed": remote_pos_unparsed,
        "perm_audit": perm_audit,
        "dup_audit": dup_audit,
    }


def validate_tare_center(
    t_candidate: float,
    stagger_u: Sequence[float],
    stagger_verdicts: Sequence[str],
    probe_u: Sequence[float],
    probe_verdicts: Sequence[str],
) -> Dict[str, object]:
    """Validate frozen candidate `t` on staggered half-grid + fixed probes (t ± 0.25, t ± 0.50).

    Strictly NO recentering after validation.
    """
    su = np.asarray(stagger_u, dtype=np.float64)
    pu = np.asarray(probe_u, dtype=np.float64)
    if len(su) != len(stagger_verdicts):
        raise ValueError("stagger length mismatch")
    expected_probes = np.array([t_candidate + off for off in TARE_VALID_PROBE_OFFSETS], dtype=np.float64)
    if len(pu) != len(expected_probes) or float(np.max(np.abs(pu - expected_probes))) > 1e-12:
        raise ValueError(f"probe_u {pu.tolist()} != expected {expected_probes.tolist()}")
    if len(probe_verdicts) != len(expected_probes):
        raise ValueError("probe_verdicts length mismatch")

    eps = 1e-12
    reasons: List[str] = []

    expected_probe_v = ["negative", "negative", "positive", "positive"]
    probe_ok = list(probe_verdicts) == expected_probe_v
    if not probe_ok:
        reasons.append(f"fixed_probes_failed(got={list(probe_verdicts)})")

    neg_flank_idx = [i for i, u in enumerate(su) if (t_candidate - TARE_FLANK_OUTER) - eps <= u <= (t_candidate - TARE_FLANK_INNER) + eps]
    pos_flank_idx = [i for i, u in enumerate(su) if (t_candidate + TARE_FLANK_INNER) - eps <= u <= (t_candidate + TARE_FLANK_OUTER) + eps]

    neg_flank_clean = len(neg_flank_idx) > 0 and all(stagger_verdicts[i] == "negative" for i in neg_flank_idx)
    pos_flank_clean = len(pos_flank_idx) > 0 and all(stagger_verdicts[i] == "positive" for i in pos_flank_idx)
    if not neg_flank_clean:
        bad = [(float(su[i]), stagger_verdicts[i]) for i in neg_flank_idx if stagger_verdicts[i] != "negative"]
        reasons.append(f"stagger_dirty_neg_flank(n={len(neg_flank_idx)},bad={len(bad)})")
    if not pos_flank_clean:
        bad = [(float(su[i]), stagger_verdicts[i]) for i in pos_flank_idx if stagger_verdicts[i] != "positive"]
        reasons.append(f"stagger_dirty_pos_flank(n={len(pos_flank_idx)},bad={len(bad)})")

    contra_left = [float(su[i]) for i, u in enumerate(su) if u < (t_candidate - TARE_FLANK_INNER) - eps and stagger_verdicts[i] == "positive"]
    contra_right = [float(su[i]) for i, u in enumerate(su) if u > (t_candidate + TARE_FLANK_INNER) + eps and stagger_verdicts[i] == "negative"]
    if contra_left or contra_right:
        reasons.append(f"stagger_contradictory_outside_transition(left={len(contra_left)},right={len(contra_right)})")

    remote_neg_unparsed = [
        {"u": float(su[i]), "verdict": stagger_verdicts[i]}
        for i, u in enumerate(su)
        if u < (t_candidate - TARE_FLANK_OUTER) - eps and stagger_verdicts[i] in ("none", "conflict")
    ]
    remote_pos_unparsed = [
        {"u": float(su[i]), "verdict": stagger_verdicts[i]}
        for i, u in enumerate(su)
        if u > (t_candidate + TARE_FLANK_OUTER) + eps and stagger_verdicts[i] in ("none", "conflict")
    ]

    passed = len(reasons) == 0
    return {
        "validation_passed": passed,
        "failure_reasons": reasons,
        "t_frozen": float(t_candidate) if passed else None,
        "D_t": float(TARE_CLIP_U - abs(t_candidate)) if passed else None,
        "n_stagger_reversals": int(count_adjacent_reversals(su, stagger_verdicts)),
        "probe_u": [float(x) for x in pu],
        "probe_verdicts": list(probe_verdicts),
        "probe_ok": bool(probe_ok),
        "n_stagger_neg_flank": len(neg_flank_idx),
        "n_stagger_pos_flank": len(pos_flank_idx),
        "stagger_neg_flank_clean": bool(neg_flank_clean),
        "stagger_pos_flank_clean": bool(pos_flank_clean),
        "stagger_contradictory_left_u": contra_left,
        "stagger_contradictory_right_u": contra_right,
        "stagger_remote_neg_tail_unparsed": remote_neg_unparsed,
        "stagger_remote_pos_tail_unparsed": remote_pos_unparsed,
    }


def select_t4_depth(
    depth_results: Sequence[Dict[str, object]],
    *,
    min_bilateral_slots: int = T4_MIN_BILATERAL_SLOTS,
) -> Dict[str, object]:
    """Select the shallowest qualifying depth (`>= min_bilateral_slots` bilateral reversals) pre-molecule."""
    ordered = sorted(depth_results, key=lambda r: int(r["cut"]))
    qualifying = [r for r in ordered if int(r["n_bilateral_pass"]) >= min_bilateral_slots]
    if not qualifying:
        return {
            "qualified": False,
            "selected_cut": None,
            "n_bilateral_pass": 0,
            "min_bilateral_slots": int(min_bilateral_slots),
            "per_depth_summary": [
                {
                    "cut": int(r["cut"]),
                    "depth_frac": float(r["depth_frac"]),
                    "n_bilateral_pass": int(r["n_bilateral_pass"]),
                    "n_slots": int(r["n_slots"]),
                }
                for r in ordered
            ],
        }
    chosen = qualifying[0]
    return {
        "qualified": True,
        "selected_cut": int(chosen["cut"]),
        "depth_frac": float(chosen["depth_frac"]),
        "n_bilateral_pass": int(chosen["n_bilateral_pass"]),
        "min_bilateral_slots": int(min_bilateral_slots),
        "per_depth_summary": [
            {
                "cut": int(r["cut"]),
                "depth_frac": float(r["depth_frac"]),
                "n_bilateral_pass": int(r["n_bilateral_pass"]),
                "n_slots": int(r["n_slots"]),
            }
            for r in ordered
        ],
    }


# ---------------------------------------------------------------------------
# ONE Production GPU Free-Gen & Forced-Choice Engine (Screen == Evaluation!)
# ---------------------------------------------------------------------------
def generate_production_doses(
    model,
    tok,
    prompt_ids: Sequence[int],
    assist_start: int,
    layer: int,
    atlas: Dict[str, object],
    *,
    u_scalars: Optional[np.ndarray],
    const_dir_unit: Optional[np.ndarray],
    device: str,
    use_cache: bool = True,
    max_new_tokens: int = MAX_NEW_TOKENS,
    pad_values: Optional[np.ndarray] = None,
    return_padded: bool = False,
    return_preflight_diagnostics: bool = False,
) -> Dict[str, object]:
    """Unified closed-loop KV-cached greedy production decoder operating directly in effective scalar `u`.

    - `u_scalars = None` -> unpatched baseline (runs 60 identical rows, asserts 0 tile mismatch, returns 1 row).
    - `u_scalars` array of any length `N >= 1` -> pads tail tile cleanly to exact `BATCH_SIZE = 60`
      using `pad_values` (default `0.0`), runs exact 60-row production tiles, and slices to `N`
      unless `return_padded=True` (used by screen duplicate-position audit!).
    - For `const_dir_unit is not None`:
          F_C(h, u) = (u * ||v_rest(h)||) * c_hat
      using the exact EFFECTIVE scalar `u` (including tare `t`) so norm matches `||u * v_rest(h)||`
      and sign flips at `u = 0` rather than `s_mol = 0`.
    """
    import torch

    eos_ids, pad_eos_id = get_eos_token_ids(model, tok)
    eos_tensor = torch.tensor(sorted(eos_ids), dtype=torch.long, device=device)

    h_mean_t = torch.tensor(atlas["h_neu_mean"], dtype=torch.float32, device=device)
    keys_t = torch.tensor(atlas["keys_unit"], dtype=torch.float32, device=device)
    delta_t = torch.tensor(atlas["delta_all"], dtype=torch.float32, device=device)
    rad_t = torch.tensor(atlas["rad_all"], dtype=torch.float32, device=device)
    post_mask_t = torch.tensor(atlas["is_post_header"], dtype=torch.bool, device=device)
    const_u_t = torch.tensor(const_dir_unit, dtype=torch.float32, device=device) if const_dir_unit is not None else None
    base_row = torch.tensor(list(prompt_ids), dtype=torch.long, device=device)

    acc = {
        "gamma_sum": 0.0,
        "gamma_cnt": 0,
        "gamma_max": 0.0,
        "n_capped": 0,
        "norm_sum": 0.0,
        "norm_cnt": 0,
        "max_norm_err": 0.0,
        "header_w_max": 0.0,
    }

    def _run_tile(u_tile_t: Optional[torch.Tensor]) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Optional[np.ndarray], Optional[np.ndarray]]:
        B = BATCH_SIZE
        seq_full = base_row.unsqueeze(0).expand(B, -1).clone()
        gen_buf = torch.full((B, max_new_tokens), pad_eos_id, dtype=torch.long, device=device)
        finished = torch.zeros(B, dtype=torch.bool, device=device)
        past_kv = None
        ctx = {"is_pre": True, "active": ~finished}
        tok0_ids = np.empty(B, dtype=np.int32)
        tok0_margins = np.empty(B, dtype=np.float32)
        step_margins = np.full((B, max_new_tokens), np.inf, dtype=np.float32) if return_preflight_diagnostics else None
        step1_logits: Optional[np.ndarray] = None

        def _hook(_mod, _args, output):
            if u_tile_t is None:
                return output
            h = output[0] if isinstance(output, tuple) else output
            is_pre = ctx["is_pre"] or (not use_cache)
            h_act = h[:, assist_start:, :] if is_pre else h
            W, gamma, gamma_raw, v_rest = compute_1d_routing_gamma_torch(
                h_act, h_mean_t, keys_t, delta_t, rad_t, post_mask_t
            )
            if bool((~post_mask_t).any()):
                acc["header_w_max"] = max(acc["header_w_max"], float(W[:, :, ~post_mask_t].max().item()))
            field_dyn = u_tile_t[:, None, None] * v_rest
            if const_u_t is not None:
                v_norm = v_rest.norm(dim=-1)
                field = (u_tile_t[:, None, None] * v_norm[:, :, None]) * const_u_t[None, None, :]
                nz = (u_tile_t.abs() > 1e-12) & ctx["active"]
                if bool(nz.any()):
                    tn = field_dyn.norm(dim=-1)
                    err = float((field[nz].norm(dim=-1) - tn[nz]).abs().max().item())
                    acc["max_norm_err"] = max(acc["max_norm_err"], err)
            else:
                field = field_dyn

            am = ctx["active"]
            if bool(am.any()):
                ga = gamma[am]
                gra = gamma_raw[am]
                na = field[am].norm(dim=-1)
                acc["gamma_sum"] += float(ga.sum().item())
                acc["gamma_cnt"] += int(ga.numel())
                acc["gamma_max"] = max(acc["gamma_max"], float(ga.max().item()))
                acc["n_capped"] += int((gra > GAMMA_MAX).sum().item())
                acc["norm_sum"] += float(na.sum().item())
                acc["norm_cnt"] += int(na.numel())

            if is_pre:
                out = h.clone()
                out[:, assist_start:, :] = (h[:, assist_start:, :].float() + field.float()).to(h.dtype)
            else:
                out = (h.float() + field.float()).to(h.dtype)
            return (out, *output[1:]) if isinstance(output, tuple) else out

        handle = model.model.layers[layer - 1].register_forward_hook(_hook) if u_tile_t is not None else None
        try:
            with torch.inference_mode():
                for step_i in range(max_new_tokens):
                    ctx["is_pre"] = (step_i == 0)
                    ctx["active"] = ~finished
                    if use_cache:
                        inp = seq_full if step_i == 0 else seq_full[:, -1:]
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
                    if step_i == 0 or return_preflight_diagnostics:
                        top2_v, top2_i = torch.topk(logits, k=2, dim=-1)
                        m_step = (top2_v[:, 0] - top2_v[:, 1]).cpu().numpy().astype(np.float32)
                        if step_i == 0:
                            tok0_ids[:] = top2_i[:, 0].cpu().numpy().astype(np.int32)
                            tok0_margins[:] = m_step
                        if step_margins is not None:
                            step_margins[:, step_i] = m_step
                    if return_preflight_diagnostics and step_i == 1:
                        step1_logits = logits.cpu().numpy().astype(np.float32)
                    next_tok = logits.argmax(dim=-1)
                    next_tok = torch.where(finished, torch.full_like(next_tok, pad_eos_id), next_tok)
                    gen_buf[:, step_i] = next_tok
                    seq_full = torch.cat([seq_full, next_tok.unsqueeze(1)], dim=1)
                    finished = finished | torch.isin(next_tok, eos_tensor)
                    if bool(finished.all()):
                        break
        finally:
            if handle is not None:
                handle.remove()
        return gen_buf.cpu().numpy().astype(np.int32), tok0_ids, tok0_margins, step_margins, step1_logits

    preflight_step_margins: Optional[np.ndarray] = None
    preflight_step1_logits: Optional[np.ndarray] = None
    n_orig = 1
    if u_scalars is None:
        g_all, t0_i, t0_m, sm_all, s1_all = _run_tile(None)
        tile_mm = int(np.sum(g_all != g_all[0:1]))
        if tile_mm != 0:
            raise RuntimeError(f"Unpatched free-gen tile mismatch: {tile_mm}")
        gen_ids = g_all[0:1]
        tok0_ids_all = t0_i[0:1]
        tok0_margins_all = t0_m[0:1]
        if return_preflight_diagnostics:
            preflight_step_margins = sm_all
            preflight_step1_logits = s1_all
    else:
        u_arr = np.asarray(u_scalars, dtype=np.float32)
        n_orig = int(len(u_arr))
        if n_orig <= 0:
            raise ValueError("u_scalars must be non-empty")
        rem = n_orig % BATCH_SIZE
        n_pad = (BATCH_SIZE - rem) % BATCH_SIZE
        if n_pad > 0:
            if pad_values is not None:
                pv = np.asarray(pad_values, dtype=np.float32)
                if len(pv) != n_pad:
                    raise ValueError(f"pad_values len {len(pv)} != required n_pad {n_pad}")
            else:
                pv = np.zeros(n_pad, dtype=np.float32)
            u_padded = np.concatenate([u_arr, pv], axis=0)
        else:
            u_padded = u_arr
        n_tot = int(len(u_padded))
        gen_ids = np.empty((n_tot, max_new_tokens), dtype=np.int32)
        tok0_ids_all = np.empty(n_tot, dtype=np.int32)
        tok0_margins_all = np.empty(n_tot, dtype=np.float32)
        u_t = torch.tensor(u_padded, dtype=torch.float32, device=device)
        for s0 in range(0, n_tot, BATCH_SIZE):
            s1 = s0 + BATCH_SIZE
            gb, t0i, t0m, sm_b, s1_b = _run_tile(u_t[s0:s1])
            gen_ids[s0:s1] = gb
            tok0_ids_all[s0:s1] = t0i
            tok0_margins_all[s0:s1] = t0m
            if return_preflight_diagnostics and s0 == 0:
                preflight_step_margins = sm_b
                preflight_step1_logits = s1_b
        tile_mm = 0
        if not return_padded:
            gen_ids = gen_ids[:n_orig]
            tok0_ids_all = tok0_ids_all[:n_orig]
            tok0_margins_all = tok0_margins_all[:n_orig]

    if acc["header_w_max"] != 0.0:
        raise RuntimeError(f"Nonzero header routing weight: {acc['header_w_max']}")
    if acc["max_norm_err"] > 1e-5:
        raise RuntimeError(f"Free-gen online norm matching exceeded 1e-5: {acc['max_norm_err']}")

    texts: List[str] = []
    trimmed_ids: List[List[int]] = []
    n_eos = 0
    for row in gen_ids:
        rl = row.tolist()
        cut = len(rl)
        for ti, tid in enumerate(rl):
            if int(tid) in eos_ids:
                cut = ti
                n_eos += 1
                break
        trimmed_ids.append([int(x) for x in rl[:cut]])
        texts.append(tok.decode(rl[:cut], skip_special_tokens=True))

    ret: Dict[str, object] = {
        "texts": texts,
        "token_ids": trimmed_ids,
        "tok0_ids": [int(x) for x in tok0_ids_all.tolist()],
        "tok0_margins": [float(x) for x in tok0_margins_all.tolist()],
        "stats": {
            "n_rows": len(texts),
            "n_orig": int(n_orig),
            "batch_size": int(BATCH_SIZE),
            "use_cache": bool(use_cache),
            "mean_gamma": acc["gamma_sum"] / max(acc["gamma_cnt"], 1) if acc["gamma_cnt"] > 0 else 1.0,
            "max_gamma": acc["gamma_max"] if acc["gamma_cnt"] > 0 else 1.0,
            "n_capped": int(acc["n_capped"]),
            "mean_field_norm": acc["norm_sum"] / max(acc["norm_cnt"], 1),
            "max_norm_err": float(acc["max_norm_err"]),
            "header_w_max": float(acc["header_w_max"]),
            "tile_mismatch": int(tile_mm),
            "eos_frac": float(n_eos / max(len(texts), 1)),
            "mean_gen_len": float(np.mean([len(x) for x in trimmed_ids])) if trimmed_ids else 0.0,
        },
    }
    if return_preflight_diagnostics:
        ret["_step_margins"] = preflight_step_margins
        ret["_step1_logits"] = preflight_step1_logits
    return ret


def score_fc_block_u(
    model,
    fc_cache: Dict[str, object],
    layer: int,
    *,
    u_scalars: Optional[np.ndarray],
    const_dir_unit: Optional[np.ndarray],
    device: str,
) -> Dict[str, object]:
    """Unified FC scoring block operating directly in effective scalar `u` (screen == production)."""
    import torch
    import torch.nn.functional as F

    specs = fc_cache["specs"]
    n_c = len(specs)
    n_q = 1 if u_scalars is None else int(len(u_scalars))
    if u_scalars is not None and n_q % BATCH_SIZE != 0:
        raise ValueError(f"n_q={n_q} must be exact multiple of BATCH_SIZE={BATCH_SIZE}")

    full_mean = np.empty((n_q, n_c), dtype=np.float32)
    fdiv_lp = np.empty((n_q, n_c), dtype=np.float32)
    suf_mean = np.empty((n_q, n_c), dtype=np.float32)
    max_tile_spread = 0.0
    max_norm_err = 0.0
    norm_sum = 0.0
    norm_cnt = 0

    u_t = torch.tensor(u_scalars, dtype=torch.float32, device=device) if u_scalars is not None else None
    const_u_t = torch.tensor(const_dir_unit, dtype=torch.float32, device=device) if const_dir_unit is not None else None

    with torch.inference_mode():
        for ci, sp in enumerate(specs):
            full_ids = sp["full_ids"]
            st = int(sp["assist_start"])
            dk = int(sp["div_k"])
            T = len(full_ids)
            n_full = T - st
            targets = torch.tensor(full_ids[st:], dtype=torch.long, device=device)
            h_pre = sp["h_pre"]
            kw_pre = sp["kw_pre"]
            v_rest = sp["v_rest_1TD"]  # (1, T_post, D)
            v_norm = v_rest.norm(dim=-1)  # (1, T_post)

            def _score_h(h_last):
                logits = model.lm_head(h_last[:, st - 1 : T - 1, :]).float()
                t_flat = targets.unsqueeze(0).expand(BATCH_SIZE, n_full).reshape(-1)
                nll = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), t_flat, reduction="none")
                tok_lp = -nll.reshape(BATCH_SIZE, n_full)
                fm = tok_lp.mean(dim=-1).cpu().numpy()
                fd = tok_lp[:, dk].cpu().numpy()
                sm = tok_lp[:, dk:].mean(dim=-1).cpu().numpy()
                return fm, fd, sm

            if u_t is None:
                h_last = _forward_tail(model, h_pre, kw_pre, layer, st, None)
                fm, fd, sm = _score_h(h_last)
                spread = max(
                    float(np.max(np.abs(fm - fm[0]))),
                    float(np.max(np.abs(fd - fd[0]))),
                    float(np.max(np.abs(sm - sm[0]))),
                )
                max_tile_spread = max(max_tile_spread, spread)
                if spread > MAX_TILE_SPREAD_TOL:
                    raise RuntimeError(f"Unpatched FC tile spread {spread} > {MAX_TILE_SPREAD_TOL}")
                full_mean[0, ci], fdiv_lp[0, ci], suf_mean[0, ci] = fm[0], fd[0], sm[0]
            else:
                for s0 in range(0, n_q, BATCH_SIZE):
                    s1 = s0 + BATCH_SIZE
                    ub = u_t[s0:s1]
                    field_dyn = ub[:, None, None] * v_rest
                    if const_u_t is not None:
                        field = (ub[:, None, None] * v_norm[:, :, None]) * const_u_t[None, None, :]
                        nz = ub.abs() > 1e-12
                        if bool(nz.any()):
                            tn = field_dyn.norm(dim=-1)
                            err = float((field[nz].norm(dim=-1) - tn[nz]).abs().max().item())
                            max_norm_err = max(max_norm_err, err)
                    else:
                        field = field_dyn
                    nrms = field.norm(dim=-1)
                    norm_sum += float(nrms.sum().item())
                    norm_cnt += int(nrms.numel())
                    h_last = _forward_tail(model, h_pre, kw_pre, layer, st, field)
                    fm, fd, sm = _score_h(h_last)
                    full_mean[s0:s1, ci], fdiv_lp[s0:s1, ci], suf_mean[s0:s1, ci] = fm, fd, sm

    if max_norm_err > 1e-5:
        raise RuntimeError(f"FC exact norm matching exceeded 1e-5: {max_norm_err}")
    return {
        "full_mean": full_mean,
        "fdiv_lp": fdiv_lp,
        "suf_mean": suf_mean,
        "mean_field_norm": float(norm_sum / max(norm_cnt, 1)),
        "max_norm_err": float(max_norm_err),
        "max_tile_spread": float(max_tile_spread),
    }


def run_tare3d_preflight(
    model,
    tok,
    sys_p: str,
    user_msg: str,
    lead_in: str,
    fc_neu_user: str,
    fc_probe_conts: Dict[str, Tuple[str, str]],
    layer: int,
    atlas: dict,
    device: str,
) -> dict:
    """Fail-closed active preflight verifying zero-intervention, header isolation, cache parity, and FC tail parity."""
    import torch
    import torch.nn.functional as F

    p_str, p_ids = render_chat_prefix(tok, sys_p, user_msg)
    l_ids = encode_continuation_checked(tok, p_str, p_ids, lead_in, "preflight")
    prompt_ids = p_ids + l_ids
    assist_start = len(p_ids)

    ids_t = torch.tensor([prompt_ids, prompt_ids], dtype=torch.long, device=device)
    attn_t = torch.ones_like(ids_t)
    with torch.inference_mode():
        base_logits = model(input_ids=ids_t, attention_mask=attn_t, use_cache=False, return_dict=True).logits.float()

    h_mean_t = torch.tensor(atlas["h_neu_mean"], dtype=torch.float32, device=device)
    keys_t = torch.tensor(atlas["keys_unit"], dtype=torch.float32, device=device)
    delta_t = torch.tensor(atlas["delta_all"], dtype=torch.float32, device=device)
    rad_t = torch.tensor(atlas["rad_all"], dtype=torch.float32, device=device)
    post_mask_t = torch.tensor(atlas["is_post_header"], dtype=torch.bool, device=device)

    def _probe(sc: float):
        def _hk(_mod, _args, output):
            h = output[0] if isinstance(output, tuple) else output
            _, _, _, v_rest = compute_1d_routing_gamma_torch(h[:, assist_start:, :], h_mean_t, keys_t, delta_t, rad_t, post_mask_t)
            out = h.clone()
            out[:, assist_start:, :] = (h[:, assist_start:, :].float() + sc * v_rest.float()).to(h.dtype)
            return (out, *output[1:]) if isinstance(output, tuple) else out

        hk = model.model.layers[layer - 1].register_forward_hook(_hk)
        try:
            with torch.inference_mode():
                return model(input_ids=ids_t, attention_mask=attn_t, use_cache=False, return_dict=True).logits.float()
        finally:
            hk.remove()

    zero_err = float((_probe(0.0) - base_logits).abs().max().item())
    a_logits = _probe(1.0)
    pre_err = float((a_logits[:, :assist_start, :] - base_logits[:, :assist_start, :]).abs().max().item())
    post_shift = float((a_logits[:, assist_start:, :] - base_logits[:, assist_start:, :]).abs().max().item())

    # Native unhooked 60-row cached-vs-uncached BF16 logit floor
    u_c = generate_production_doses(model, tok, prompt_ids, assist_start, layer, atlas, u_scalars=None, const_dir_unit=None, device=device, use_cache=True, max_new_tokens=10, return_preflight_diagnostics=True)
    u_u = generate_production_doses(model, tok, prompt_ids, assist_start, layer, atlas, u_scalars=None, const_dir_unit=None, device=device, use_cache=False, max_new_tokens=10, return_preflight_diagnostics=True)
    base_cache_logit_diff = (
        float(np.max(np.abs(u_c["_step1_logits"] - u_u["_step1_logits"])))
        if (u_c["_step1_logits"] is not None and u_u["_step1_logits"] is not None)
        else 0.0
    )
    cache_logit_tol = max(0.75, 2.5 * base_cache_logit_diff + 0.25)

    probe_6 = np.array([-1.5, -0.75, -0.25, 0.0, 0.75, 1.5], dtype=np.float64)
    probe_60 = np.tile(probe_6, BATCH_SIZE // 6)
    r_c = generate_production_doses(model, tok, prompt_ids, assist_start, layer, atlas, u_scalars=probe_60, const_dir_unit=None, device=device, use_cache=True, max_new_tokens=10, return_preflight_diagnostics=True)
    r_u = generate_production_doses(model, tok, prompt_ids, assist_start, layer, atlas, u_scalars=probe_60, const_dir_unit=None, device=device, use_cache=False, max_new_tokens=10, return_preflight_diagnostics=True)
    dyn_cache_logit_diff = float(np.max(np.abs(r_c["_step1_logits"] - r_u["_step1_logits"])))

    r_cc = generate_production_doses(model, tok, prompt_ids, assist_start, layer, atlas, u_scalars=probe_60, const_dir_unit=atlas["const_dir_unit"], device=device, use_cache=True, max_new_tokens=10, return_preflight_diagnostics=True)
    r_cu = generate_production_doses(model, tok, prompt_ids, assist_start, layer, atlas, u_scalars=probe_60, const_dir_unit=atlas["const_dir_unit"], device=device, use_cache=False, max_new_tokens=10, return_preflight_diagnostics=True)
    const_cache_logit_diff = float(np.max(np.abs(r_cc["_step1_logits"] - r_cu["_step1_logits"])))

    def _count_mm(rc_d: dict, ru_d: dict) -> Tuple[int, int]:
        raw_mm = 0
        nontie_mm = 0
        for i in range(BATCH_SIZE):
            tc, tu = rc_d["token_ids"][i], ru_d["token_ids"][i]
            if tc != tu:
                raw_mm += 1
                t_div = 0
                for ti in range(min(len(tc), len(tu))):
                    if tc[ti] != tu[ti]:
                        t_div = ti
                        break
                else:
                    t_div = min(len(tc), len(tu))
                mc = float(rc_d["_step_margins"][i, t_div]) if t_div < rc_d["_step_margins"].shape[1] else float("inf")
                mu = float(ru_d["_step_margins"][i, t_div]) if t_div < ru_d["_step_margins"].shape[1] else float("inf")
                if min(mc, mu) > cache_logit_tol:
                    nontie_mm += 1
        return raw_mm, nontie_mm

    mm_dyn_raw, mm_dyn_nontie = _count_mm(r_c, r_u)
    mm_const_raw, mm_const_nontie = _count_mm(r_cc, r_cu)

    # Active FC _forward_tail vs direct full-forward hook parity
    fc_cache = precompute_fc_specs_and_cache(model, tok, sys_p, fc_neu_user, fc_probe_conts, layer, atlas, device)
    fc_tail = score_fc_block_u(model, fc_cache, layer, u_scalars=probe_60, const_dir_unit=None, device=device)
    doses_t = torch.tensor(probe_60, dtype=torch.float32, device=device)
    fc_max_diff = 0.0
    fc_batch_spread = 0.0
    with torch.inference_mode():
        for ci, sp in enumerate(fc_cache["specs"]):
            full_ids = sp["full_ids"]
            st = int(sp["assist_start"])
            dk = int(sp["div_k"])
            T = len(full_ids)
            n_full = T - st
            targets = torch.tensor(full_ids[st:], dtype=torch.long, device=device)
            ids_fc = torch.tensor(full_ids, dtype=torch.long, device=device).unsqueeze(0).expand(BATCH_SIZE, -1)
            attn_fc = torch.ones_like(ids_fc)

            def _fc_hk(_mod, _args, output):
                nonlocal fc_batch_spread
                h = output[0] if isinstance(output, tuple) else output
                fc_batch_spread = max(fc_batch_spread, float((h[:1, st:, :] - h[:, st:, :]).abs().max().item()))
                _, _, _, v_r = compute_1d_routing_gamma_torch(h[:1, st:, :], h_mean_t, keys_t, delta_t, rad_t, post_mask_t)
                field = doses_t[:, None, None] * v_r
                out = h.clone()
                out[:, st:, :] = (h[:, st:, :].float() + field.float()).to(h.dtype)
                return (out, *output[1:]) if isinstance(output, tuple) else out

            hk = model.model.layers[layer - 1].register_forward_hook(_fc_hk)
            try:
                h_last = model.model(input_ids=ids_fc, attention_mask=attn_fc, use_cache=False, return_dict=True).last_hidden_state
            finally:
                hk.remove()
            logits = model.lm_head(h_last[:, st - 1 : T - 1, :]).float()
            t_flat = targets.unsqueeze(0).expand(BATCH_SIZE, n_full).reshape(-1)
            tok_lp = -F.cross_entropy(logits.reshape(-1, logits.shape[-1]), t_flat, reduction="none").reshape(BATCH_SIZE, n_full)
            fm_d = tok_lp.mean(dim=-1).cpu().numpy()
            fd_d = tok_lp[:, dk].cpu().numpy()
            sm_d = tok_lp[:, dk:].mean(dim=-1).cpu().numpy()
            fc_max_diff = max(
                fc_max_diff,
                float(np.max(np.abs(fm_d - fc_tail["full_mean"][:, ci]))),
                float(np.max(np.abs(fd_d - fc_tail["fdiv_lp"][:, ci]))),
                float(np.max(np.abs(sm_d - fc_tail["suf_mean"][:, ci]))),
            )
    del fc_cache

    out = {
        "layer": int(layer),
        "zero_u_err": zero_err,
        "pre_assist_err": pre_err,
        "post_assist_shift": post_shift,
        "base_unhooked_cache_logit_diff": float(base_cache_logit_diff),
        "cache_logit_tol": float(cache_logit_tol),
        "dyn_cache_step1_logit_diff": float(dyn_cache_logit_diff),
        "const_cache_step1_logit_diff": float(const_cache_logit_diff),
        "cached_vs_uncached_dyn_60_raw_mismatches": int(mm_dyn_raw),
        "cached_vs_uncached_dyn_60_nontie_mismatches": int(mm_dyn_nontie),
        "cached_vs_uncached_const_60_raw_mismatches": int(mm_const_raw),
        "cached_vs_uncached_const_60_nontie_mismatches": int(mm_const_nontie),
        "fc_batch_precut_spread": float(fc_batch_spread),
        "fc_tail_vs_full_max_diff": float(fc_max_diff),
        "const_online_max_norm_err": float(max(r_cc["stats"]["max_norm_err"], r_cu["stats"]["max_norm_err"])),
        "header_w_max": float(max(r_c["stats"]["header_w_max"], r_u["stats"]["header_w_max"], r_cc["stats"]["header_w_max"], r_cu["stats"]["header_w_max"])),
    }
    if (
        zero_err != 0.0
        or pre_err != 0.0
        or post_shift <= 0.0
        or dyn_cache_logit_diff > cache_logit_tol
        or const_cache_logit_diff > cache_logit_tol
        or mm_dyn_nontie != 0
        or mm_const_nontie != 0
        or fc_batch_spread != 0.0
        or fc_max_diff > 1e-5
        or out["header_w_max"] != 0.0
        or out["const_online_max_norm_err"] > 1e-5
    ):
        raise RuntimeError(f"Strict fail-closed preflight FAILED: {out}")
    return out
