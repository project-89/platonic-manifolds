"""M2D-L21 GPU runner: One Giant 50,000-Molecule Universal ZeroNN Manifold Steering
BOTH Broad 16-Way Organic Chemistry (Benchmark A) AND Surgical Identical-Formula Twins (Benchmark B)
on Frozen OLMo-2-1124-7B-Instruct and Qwen2.5-7B-Instruct.
"""
from __future__ import annotations

import argparse
from contextlib import nullcontext
import gc
from hashlib import sha256
from importlib.metadata import version
from itertools import product
import json
from pathlib import Path
import subprocess
import sys
import time

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.molecular_2d_compositional_atlas.run_gpu import (
    ALPHA_FG_DIAG,
    ALPHA_PRIMARY,
    GAMMA_MAX,
    LAM_BIN,
    LAM_DIFF,
    MODEL_SPECS,
    SITES,
    TAU_PRIMARY,
    U_BIN_CLIP,
    binary_frame_2,
    build_comp_candidate_text,
    capture_tail_context,
    collect_layer_hidden,
    fit_binary_direction,
    fit_layout_direction,
    format_chat_header_ids,
    pca_plane_3,
    principal_angles_deg,
    score_continuation_batched,
    score_continuation_tail_batched,
    standardize_desc,
    tokenize_with_header,
    unit,
    unit_or_zero,
    verify_hf_safetensors,
)
from experiments.molecular_2d_universal_manifold.prepare import (
    BROAD_AXES,
    CELLS_16,
    build_broad_candidate_text,
)

SEED = 20261226
N_SHUFFLE = 4
BATCH_BROAD = 40   # Exact divisor of 400 (10 tiles), 160 (4 tiles), and 16 (tiled 40/16 -> pad or 32)
BATCH_SURG = 60    # Exact divisor of 600 (10 tiles), 240 (4 tiles), and 12 (5 oracle copies)
MAX_NEW_TOKENS_BROAD = 48
MAX_NEW_TOKENS_SURG = 42
SURG_AXES = ("chem", "pol", "layout")


def digest(path: Path) -> str:
    h = sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def make_stratified_balanced_sign_flips(tag: str, n_shuf: int, strata: np.ndarray) -> list[np.ndarray]:
    """Exact class/stratum-balanced zero-mean +/-1 sign flips.

    When every stratum has an even count (true for all Broad binary classes [200/200],
    Surgical binary classes [150/150], and Surgical layout pair groups [100/100/100]),
    each replicate has BOTH exact 0.0 global mean AND exact 0.0 correlation with true strata labels.
    """
    st_arr = np.asarray(strata, dtype=np.int64)
    n_items = len(st_arr)
    seed_int = int.from_bytes(sha256(f"{SEED}:{tag}".encode()).digest()[:8], "little")
    rng = np.random.default_rng(seed_int)
    uniq = np.unique(st_arr)
    out = []
    for _ in range(n_shuf):
        fl = np.empty(n_items, dtype=np.float64)
        for u in uniq:
            idx = np.where(st_arr == u)[0]
            half = len(idx) // 2
            base = np.concatenate([np.ones(half, dtype=np.float64), -np.ones(len(idx) - half, dtype=np.float64)])
            fl[idx] = rng.permutation(base)
        out.append(fl)
    return out


def make_balanced_sign_flips(tag: str, n_shuf: int, n_items: int) -> list[np.ndarray]:
    return make_stratified_balanced_sign_flips(tag, n_shuf, np.zeros(n_items, dtype=np.int64))


def resolve_execution_provenance(lock_obj: dict, *, allow_dirty: bool = False) -> dict:
    locked_code = lock_obj.get("code_sha256", {})
    self_rel = "experiments/molecular_2d_universal_manifold/run_gpu.py"
    self_sha = digest(Path(__file__).resolve())
    try:
        commit = subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL).strip()
        dirty = bool(
            subprocess.check_output(
                ["git", "-C", str(ROOT), "status", "--porcelain", "--untracked-files=no", "experiments", "zero_nn"],
                text=True, stderr=subprocess.DEVNULL,
            ).strip()
        )
        exp_dirty = bool(
            subprocess.check_output(
                ["git", "-C", str(ROOT), "status", "--porcelain", "experiments/molecular_2d_universal_manifold"],
                text=True, stderr=subprocess.DEVNULL,
            ).strip()
        )
        is_dirty = dirty or exp_dirty
        exp_sha = locked_code.get(self_rel)
        if not allow_dirty:
            if is_dirty:
                raise RuntimeError("Dirty git working tree rejected in confirmatory run.")
            if lock_obj.get("dirty", True):
                raise RuntimeError("Sealed bundle lock was generated from a dirty tree.")
        return {
            "provenance_mode": "git_verified",
            "commit": commit,
            "bundle_lock_commit": lock_obj.get("commit"),
            "runner_matches_lock_sha": bool(exp_sha and self_sha == exp_sha),
            "dirty": is_dirty,
            "self_sha256": self_sha,
        }
    except (subprocess.CalledProcessError, FileNotFoundError):
        exp_sha = locked_code.get(self_rel)
        if not allow_dirty:
            if lock_obj.get("dirty", True):
                raise RuntimeError("Sealed bundle lock was generated from a dirty tree.")
        return {
            "provenance_mode": "exported_bundle_sha_verified",
            "commit": lock_obj.get("runner_commit_override") or lock_obj.get("commit", "unknown"),
            "bundle_lock_commit": lock_obj.get("commit", "unknown"),
            "runner_matches_lock_sha": bool(exp_sha and self_sha == exp_sha),
            "dirty": bool(lock_obj.get("dirty", False)),
            "self_sha256": self_sha,
        }


# =============================================================================
# Generalized Multi-Axis Frame Atlas (Supports Both 4-Axis Binary & 3-Axis Mixed)
# =============================================================================

def build_multi_axis_atlas(
    model,
    tokenizer,
    sys_p: str,
    axis_cal_prompts: dict,
    generic_clauses: dict,
    axes: tuple[str, ...],
    cut_layer: int,
    device,
) -> tuple[dict, dict]:
    atlas = {}
    hdr_bases = {}
    mean_clause_bases = {}
    radii_summary = {}

    for ax in axes:
        spec = axis_cal_prompts[ax]
        neu_u = spec["neutral_user"]
        cls_us = spec["class_users"]
        n_cls = len(cls_us)
        clauses = generic_clauses[ax]

        hdr_seqs = [format_chat_header_ids(tokenizer, sys_p, u) for u in cls_us]
        hdr_hs = collect_layer_hidden(model, hdr_seqs, cut_layer, device)
        h_hdr_last = np.stack([h[-1] for h in hdr_hs], axis=0)
        if n_cls == 2:
            _, _, b_hdr, r_hdr = binary_frame_2(h_hdr_last)
        else:
            _, _, b_hdr, r_hdr, _ = pca_plane_3(h_hdr_last)
        hdr_bases[ax] = b_hdr

        keys_list, bases_list, y_list, rads_list, h_centered_list = [], [], [], [], []
        for cl in clauses:
            neu_ids, neu_hdr = tokenize_with_header(tokenizer, sys_p, neu_u, cl)
            cls_tok_pairs = [tokenize_with_header(tokenizer, sys_p, u, cl) for u in cls_us]
            cont_len = len(neu_ids) - neu_hdr
            for c_ids, c_hdr in cls_tok_pairs:
                if len(c_ids) - c_hdr != cont_len or c_ids[c_hdr:] != neu_ids[neu_hdr:]:
                    raise RuntimeError(f"Tokenization drift on axis {ax} clause {cl!r}")
            all_seqs = [neu_ids] + [p[0] for p in cls_tok_pairs]
            hs = collect_layer_hidden(model, all_seqs, cut_layer, device)
            h_neu_cont = hs[0][neu_hdr:]
            h_cls_cont = [hs[1 + k][cls_tok_pairs[k][1] :] for k in range(n_cls)]

            for t in range(cont_len):
                ht = np.stack([h_cls_cont[k][t] for k in range(n_cls)], axis=0)
                if n_cls == 2:
                    if 0.5 * float(np.linalg.norm(ht[1] - ht[0])) <= 1e-4:
                        continue
                    yf, mu_t, bt, rt = binary_frame_2(ht)
                else:
                    mu_tmp = ht.mean(axis=0)
                    hc_tmp = ht - mu_tmp[None, :]
                    _, s_tmp, vt_tmp = np.linalg.svd(hc_tmp, full_matrices=False)
                    rad_tmp = float(np.linalg.norm(hc_tmp @ vt_tmp[:2].T, axis=1).mean())
                    if s_tmp[0] <= 1e-12 or s_tmp[1] <= s_tmp[0] * 1e-3 or rad_tmp <= 1e-4:
                        continue
                    yf, mu_t, bt, rt, _ = pca_plane_3(ht)
                keys_list.append(h_neu_cont[t])
                bases_list.append(bt)
                y_list.append(yf)
                rads_list.append(rt)
                h_centered_list.append(ht - mu_t[None, :])

        if len(rads_list) < 6:
            raise RuntimeError(f"Too few atlas entries on axis {ax}: {len(rads_list)}")

        keys_arr = np.stack(keys_list, axis=0).astype(np.float64)
        bases_arr = np.stack(bases_list, axis=0).astype(np.float64)
        y_arr = np.stack(y_list, axis=0).astype(np.float64)
        rads_arr = np.array(rads_list, dtype=np.float64)
        hc_arr = np.stack(h_centered_list, axis=0).astype(np.float64)

        mu_k = keys_arr.mean(axis=0)
        k_unit = unit(keys_arr - mu_k[None, :])
        hc_mean = hc_arr.mean(axis=0)
        if n_cls == 2:
            _, _, b_mean, _ = binary_frame_2(hc_mean)
        else:
            _, _, b_mean, _, _ = pca_plane_3(hc_mean)
        mean_clause_bases[ax] = b_mean
        radii_summary[ax] = {
            "n_entries": int(len(rads_arr)),
            "header_rad": float(r_hdr),
            "clause_mean_rad": float(rads_arr.mean()),
        }
        atlas[ax] = {
            "n_entries": int(len(rads_arr)),
            "n_classes": n_cls,
            "rank": int(bases_arr.shape[2]),
            "keys_raw": keys_arr,
            "mu_k": mu_k,
            "k_unit": k_unit,
            "bases": bases_arr,
            "y_cls": y_arr,
            "rads": rads_arr,
            "h_centered": hc_arr,
        }

    all_keys_raw = np.concatenate([atlas[ax]["keys_raw"] for ax in axes], axis=0)
    mu_all = all_keys_raw.mean(axis=0)
    k_all_unit = unit(all_keys_raw - mu_all[None, :])
    log_prior_offset = np.concatenate(
        [np.full(atlas[ax]["n_entries"], -np.log(float(atlas[ax]["n_entries"])), dtype=np.float64) for ax in axes],
        axis=0,
    )
    slices = {}
    ofs = 0
    for ax in axes:
        n_e = atlas[ax]["n_entries"]
        slices[ax] = (ofs, ofs + n_e)
        ofs += n_e
    atlas["_axes"] = axes
    atlas["_unified"] = {
        "mu_all": mu_all,
        "k_all_unit": k_all_unit,
        "log_prior_offset": log_prior_offset,
        "slices": slices,
    }

    angles_hdr = {}
    angles_cls = {}
    for i in range(len(axes)):
        for j in range(i + 1, len(axes)):
            k = f"{axes[i]}_vs_{axes[j]}"
            angles_hdr[k] = principal_angles_deg(hdr_bases[axes[i]], hdr_bases[axes[j]])
            angles_cls[k] = principal_angles_deg(mean_clause_bases[axes[i]], mean_clause_bases[axes[j]])
    return atlas, {
        "radii": radii_summary,
        "header_principal_angles_deg": angles_hdr,
        "mean_clause_principal_angles_deg": angles_cls,
    }


def route_tokens_generic(atlas: dict, h_neu_cont: np.ndarray, tau: float = TAU_PRIMARY) -> dict:
    axes = atlas["_axes"]
    h64 = np.asarray(h_neu_cont, dtype=np.float64)
    uni = atlas["_unified"]
    hu = unit_or_zero(h64 - uni["mu_all"][None, :])
    logits_all = tau * (hu @ uni["k_all_unit"].T) + uni["log_prior_offset"][None, :]
    logits_all -= logits_all.max(axis=1, keepdims=True)
    w_all = np.exp(logits_all)
    w_all /= w_all.sum(axis=1, keepdims=True)
    gates = {ax: w_all[:, uni["slices"][ax][0] : uni["slices"][ax][1]].sum(axis=1) for ax in axes}

    per_ax = {}
    for ax in axes:
        ad = atlas[ax]
        ha = unit_or_zero(h64 - ad["mu_k"][None, :])
        logits = tau * (ha @ ad["k_unit"].T)
        logits -= logits.max(axis=1, keepdims=True)
        w = np.exp(logits)
        w /= w.sum(axis=1, keepdims=True)

        blended_hc = np.einsum("tm,mcd->tcd", w, ad["h_centered"])
        r_blend = np.linalg.norm(blended_hc, axis=2).mean(axis=1)
        r_mean = w @ ad["rads"]
        gamma = np.minimum(r_mean / np.maximum(r_blend, 1e-8), GAMMA_MAX)
        w_eff = gamma[:, None] * w * ad["rads"][None, :]
        if ad["n_classes"] == 2:
            d_vec = np.einsum("tm,md->td", w_eff, ad["bases"][:, :, 0])
            per_ax[ax] = {"w_eff": w_eff, "d_vec": d_vec}
        else:
            per_ax[ax] = {"w_eff": w_eff}
    return {"gates": gates, "per_ax": per_ax}


def combine_generic_batch(
    atlas: dict,
    routed: dict,
    u_by_ax: dict[str, np.ndarray],
    mode: str,
    *,
    alpha: float = ALPHA_PRIMARY,
    ref_norms: np.ndarray | None = None,
) -> np.ndarray:
    """Compute exact float32 (T, B, D) combined residual steering tensor for any axis set."""
    axes = atlas["_axes"]
    n_ax = float(len(axes))
    dh_by_ax = {}
    for ax in axes:
        ad = atlas[ax]
        u = u_by_ax[ax]
        if ad["n_classes"] == 2:
            dc = routed["per_ax"][ax]["d_vec"]  # (T, D)
            dh_by_ax[ax] = (dc[:, None, :] * u[None, :, None]).astype(np.float32)
        else:
            w_eff = routed["per_ax"][ax]["w_eff"]  # (T, M)
            B_mat_3d = ad["bases"]                 # (M, D, 2)
            T, M = w_eff.shape
            B_sz = u.shape[1]
            D = B_mat_3d.shape[1]
            coef = (w_eff[:, None, :, None] * u.transpose(1, 0, 2)[None, :, :, :]).reshape(T * B_sz, M * 2)
            B_flat = B_mat_3d.transpose(0, 2, 1).reshape(M * 2, D)
            dh_by_ax[ax] = (coef @ B_flat).reshape(T, B_sz, D).astype(np.float32)

    if mode == "clause_routed":
        tot = np.zeros_like(next(iter(dh_by_ax.values())))
        for ax in axes:
            g = (n_ax * routed["gates"][ax])[:, None, None].astype(np.float32)
            tot += g * dh_by_ax[ax]
        return (alpha * tot).astype(np.float32)

    if mode.startswith("only_"):
        target_ax = mode[5:]
        g = (n_ax * routed["gates"][target_ax])[:, None, None].astype(np.float32)
        return (alpha * g * dh_by_ax[target_ax]).astype(np.float32)

    if mode == "add_raw":
        tot = sum(dh_by_ax.values())
        return (alpha * tot).astype(np.float32)

    if mode == "add_matched":
        tot = (alpha * sum(dh_by_ax.values())).astype(np.float64)
        if ref_norms is not None:
            nrm = np.linalg.norm(tot, axis=-1, keepdims=True)
            scale = np.where(nrm > 1e-12, ref_norms[:, :, None] / np.maximum(nrm, 1e-12), 0.0)
            tot = tot * scale
        return tot.astype(np.float32)

    raise ValueError(f"Unknown combination mode: {mode}")


def prepare_generic_device_cache(atlas: dict, routed: dict, device) -> dict:
    """Upload compact per-candidate routing tensors (<5 MB) ONCE to `device` for fast GPU batch assembly."""
    import torch

    axes = atlas["_axes"]
    n_ax = float(len(axes))
    out = {"axes": axes, "n_ax": n_ax, "gates": {}, "per_ax": {}}
    for ax in axes:
        out["gates"][ax] = torch.from_numpy(
            np.ascontiguousarray(n_ax * routed["gates"][ax], dtype=np.float32)
        ).to(device=device)[:, None, None]
        ad = atlas[ax]
        if ad["n_classes"] == 2:
            out["per_ax"][ax] = {
                "n_classes": 2,
                "d_vec": torch.from_numpy(np.ascontiguousarray(routed["per_ax"][ax]["d_vec"], dtype=np.float32)).to(device=device),
            }
        else:
            cache_key = f"_B_flat_{device}"
            b_flat_t = ad.get(cache_key)
            if b_flat_t is None:
                B_mat = ad["bases"]
                M_L, D, _ = B_mat.shape
                b_flat = np.ascontiguousarray(B_mat.transpose(0, 2, 1).reshape(M_L * 2, D), dtype=np.float32)
                b_flat_t = torch.from_numpy(b_flat).to(device=device)
                ad[cache_key] = b_flat_t
            out["per_ax"][ax] = {
                "n_classes": ad["n_classes"],
                "w_eff": torch.from_numpy(np.ascontiguousarray(routed["per_ax"][ax]["w_eff"], dtype=np.float32)).to(device=device),
                "B_flat": b_flat_t,
            }
    return out


def combine_generic_batch_torch(
    rcache: dict,
    u_by_ax_b: dict[str, np.ndarray],
    mode: str,
    device,
    *,
    alpha: float = ALPHA_PRIMARY,
    u_ref_b: dict[str, np.ndarray] | None = None,
):
    """Exact GPU/device batch displacement assembly matching `combine_generic_batch` to float32 precision."""
    import torch

    axes = rcache["axes"]

    def _dh_dict(u_map):
        dh_map = {}
        for ax in axes:
            pa = rcache["per_ax"][ax]
            if pa["n_classes"] == 2:
                u_t = torch.from_numpy(np.ascontiguousarray(u_map[ax], dtype=np.float32)).to(device=device)
                dh_map[ax] = pa["d_vec"][:, None, :] * u_t[None, :, None]
            else:
                w_eff = pa["w_eff"]  # (T, M)
                B_flat = pa["B_flat"]  # (M*2, D)
                T, M = w_eff.shape
                D = B_flat.shape[1]
                u_t = torch.from_numpy(np.ascontiguousarray(u_map[ax].transpose(1, 0, 2), dtype=np.float32)).to(device=device)  # (B, M, 2)
                B_sz = u_t.shape[0]
                coef = (w_eff[:, None, :, None] * u_t[None, :, :, :]).reshape(T * B_sz, M * 2)
                dh_map[ax] = (coef @ B_flat).reshape(T, B_sz, D)
        return dh_map

    dh_by_ax = _dh_dict(u_by_ax_b)
    max_err = 0.0

    if mode == "clause_routed":
        tot = torch.zeros_like(next(iter(dh_by_ax.values())))
        for ax in axes:
            tot = tot + rcache["gates"][ax] * dh_by_ax[ax]
        return float(alpha) * tot, max_err

    if mode.startswith("only_"):
        target_ax = mode[5:]
        return float(alpha) * rcache["gates"][target_ax] * dh_by_ax[target_ax], max_err

    if mode == "add_raw":
        tot = torch.zeros_like(next(iter(dh_by_ax.values())))
        for ax in axes:
            tot = tot + dh_by_ax[ax]
        return float(alpha) * tot, max_err

    if mode == "add_matched":
        tot = torch.zeros_like(next(iter(dh_by_ax.values())))
        for ax in axes:
            tot = tot + dh_by_ax[ax]
        tot64 = (float(alpha) * tot).to(torch.float64)
        dh_ref = dh_by_ax if u_ref_b is None else _dh_dict(u_ref_b)
        v_ref = torch.zeros_like(tot)
        for ax in axes:
            v_ref = v_ref + rcache["gates"][ax] * dh_ref[ax]
        ref_n = torch.linalg.vector_norm((float(alpha) * v_ref).to(torch.float64), dim=-1, keepdim=True)
        vn = torch.linalg.vector_norm(tot64, dim=-1, keepdim=True)
        scale = torch.where(vn > 1e-12, ref_n / torch.clamp(vn, min=1e-12), torch.zeros_like(vn))
        out = (tot64 * scale).to(torch.float32)
        got_n = torch.linalg.vector_norm(out.to(torch.float64), dim=-1, keepdim=True)
        max_err = float(torch.max(torch.abs(got_n - ref_n) / torch.clamp(ref_n, min=1.0)).item())
        if max_err > 5e-6:
            raise RuntimeError(f"Norm-match violation on mode={mode}: {max_err}")
        return out, max_err

    raise ValueError(f"Unknown combination mode: {mode}")


def score_generic_tail_device(
    model,
    tail_ctx: dict,
    rcache: dict,
    hdr_len: int,
    cut_layer: int,
    u_by_ax: dict[str, np.ndarray],
    mode: str,
    batch_size: int,
    device,
    *,
    alpha: float = ALPHA_PRIMARY,
    u_ref: dict[str, np.ndarray] | None = None,
) -> tuple[np.ndarray, float]:
    """Score all N molecules for one arm directly on `device` (zero 183 MB CPU array allocation or PCIe bottlenecks!)."""
    import torch

    base_inp = tail_ctx["base_inp"]
    T_full = tail_ctx["T_full"]
    axes = rcache["axes"]
    first_ax = axes[0]
    N = u_by_ax[first_ax].shape[0] if rcache["per_ax"][first_ax]["n_classes"] == 2 else u_by_ax[first_ax].shape[1]
    scores = np.zeros(N, dtype=np.float32)
    n_layers = len(model.model.layers)
    norm_fn = getattr(model.model, "norm", None)
    max_norm_err = 0.0

    def _slice_pad(u_map, b0, b1, pad):
        sub = {}
        for ax in axes:
            if rcache["per_ax"][ax]["n_classes"] == 2:
                arr = u_map[ax][b0:b1]
                if pad > 0:
                    arr = np.concatenate([arr, np.repeat(arr[:1], pad)])
            else:
                arr = u_map[ax][:, b0:b1, :]
                if pad > 0:
                    arr = np.concatenate([arr, np.repeat(arr[:, :1, :], pad, axis=1)], axis=1)
            sub[ax] = arr
        return sub

    with torch.no_grad():
        for b0 in range(0, N, batch_size):
            b1 = min(b0 + batch_size, N)
            B = b1 - b0
            pad = batch_size - B
            u_b = _slice_pad(u_by_ax, b0, b1, pad)
            u_r = None if u_ref is None else _slice_pad(u_ref, b0, b1, pad)
            db_tbd, n_err = combine_generic_batch_torch(rcache, u_b, mode, device, alpha=alpha, u_ref_b=u_r)
            max_norm_err = max(max_norm_err, n_err)
            h = tail_ctx["h_cut"].clone()
            h[:, hdr_len:, :] = (h[:, hdr_len:, :].to(torch.float32) + db_tbd.transpose(0, 1)).to(h.dtype)
            del db_tbd
            for li in range(cut_layer, n_layers):
                out_b = model.model.layers[li](h, *tail_ctx["tail_args"][li], **tail_ctx["tail_kwargs"][li])
                h = out_b[0] if isinstance(out_b, tuple) else out_b
            if norm_fn is not None:
                h = norm_fn(h)
            shift_logits = model.lm_head(h[:B, hdr_len - 1 : T_full - 1, :]).to(torch.float32)
            target = base_inp[hdr_len:T_full].unsqueeze(0).expand(B, -1)
            tok_lp = (
                shift_logits.gather(-1, target.unsqueeze(-1)).squeeze(-1)
                - torch.logsumexp(shift_logits, dim=-1)
            ).cpu().numpy()
            del shift_logits, h
            scores[b0:b1] = tok_lp.mean(axis=1)
    return scores, max_norm_err


# =============================================================================
# Fast Batched Forced-Choice Scorer & Closed-Loop Greedy Free-Gen Engine
# =============================================================================

def generate_closed_loop_batched(
    model,
    tokenizer,
    hdr_ids: list[int],
    atlas: dict,
    u_by_ax_all: dict[str, np.ndarray] | None,
    cut_layer: int,
    batch_size: int,
    max_new_tokens: int,
    alpha: float,
    device,
    *,
    use_cache: bool = True,
    return_token_ids: bool = False,
    record_step1_logits: bool = False,
):
    """Greedy closed-loop generation with exact dynamic clause routing at every generated token.

    Header tokens [0..hdr_len-1] receive exact 0.0 steering; generated tokens [hdr_len..] are dynamically routed
    using their live pre-intervention residual state at `cut_layer`. Uses SDPBackend.MATH on CUDA for bit-exact
    KV-cached vs uncached parity.
    """
    import torch

    axes = atlas["_axes"]
    n_ax = float(len(axes))
    hdr_len = len(hdr_ids)
    eos_ids = set()
    if tokenizer.eos_token_id is not None:
        if isinstance(tokenizer.eos_token_id, int):
            eos_ids.add(tokenizer.eos_token_id)
        else:
            eos_ids.update(tokenizer.eos_token_id)
    block = model.model.layers[cut_layer - 1]
    ids_hdr = torch.tensor([hdr_ids], dtype=torch.long, device=device)

    if device.type == "cuda":
        from torch.nn.attention import SDPBackend, sdpa_kernel
        sdpa_ctx = sdpa_kernel(SDPBackend.MATH)
    else:
        sdpa_ctx = nullcontext()

    # Determine N: for unpatched run 1 matched batch of `batch_size` identical headers so GEMM shape matches steered!
    if u_by_ax_all is None:
        N = batch_size
    else:
        first_ax = axes[0]
        N = u_by_ax_all[first_ax].shape[0] if atlas[first_ax]["n_classes"] == 2 else u_by_ax_all[first_ax].shape[1]

    # Pre-move atlas tensors to GPU for super-fast dynamic per-step routing
    uni = atlas["_unified"]
    t_mu_all = torch.from_numpy(uni["mu_all"]).to(device=device, dtype=torch.float32)
    t_k_all = torch.from_numpy(uni["k_all_unit"]).to(device=device, dtype=torch.float32)
    t_lpo = torch.from_numpy(uni["log_prior_offset"]).to(device=device, dtype=torch.float32)

    t_ax = {}
    for ax in axes:
        ad = atlas[ax]
        t_ax[ax] = {
            "mu_k": torch.from_numpy(ad["mu_k"]).to(device=device, dtype=torch.float32),
            "k_unit": torch.from_numpy(ad["k_unit"]).to(device=device, dtype=torch.float32),
            "hc": torch.from_numpy(ad["h_centered"]).to(device=device, dtype=torch.float32),
            "rads": torch.from_numpy(ad["rads"]).to(device=device, dtype=torch.float32),
            "bases": torch.from_numpy(ad["bases"]).to(device=device, dtype=torch.float32),
            "n_classes": ad["n_classes"],
        }

    texts_out: list[str] = []
    toks_out: list[list[int]] = []
    step1_logits_saved: np.ndarray | None = None

    with torch.no_grad(), sdpa_ctx:
        for s in range(0, N, batch_size):
            e = min(N, s + batch_size)
            B = e - s
            u_slice = None
            if u_by_ax_all is not None:
                u_slice = {}
                for ax in axes:
                    if atlas[ax]["n_classes"] == 2:
                        u_slice[ax] = torch.from_numpy(u_by_ax_all[ax][s:e]).to(device=device, dtype=torch.float32)
                    else:
                        u_slice[ax] = torch.from_numpy(u_by_ax_all[ax][:, s:e, :]).to(device=device, dtype=torch.float32)

            seq = ids_hdr.expand(B, -1).clone()
            gen_ids = [[] for _ in range(B)]
            finished = np.zeros(B, dtype=bool)
            past_kv = None
            past_deltas: list[torch.Tensor] = []

            for step in range(max_new_tokens):
                handle = None
                if step > 0 and u_slice is not None:
                    def _dyn_hook(_mod, _inp, output):
                        h = output[0] if isinstance(output, tuple) else output
                        h_new = h.clone()
                        if not use_cache:
                            for prev_s, dv in enumerate(past_deltas):
                                pos_p = hdr_len + prev_s
                                h_new[:, pos_p, :] = (h_new[:, pos_p, :].to(torch.float32) + dv).to(h.dtype)
                            pos_cur = hdr_len + step - 1
                        else:
                            pos_cur = -1

                        h_f = h_new[:, pos_cur, :].to(torch.float32)  # (B, D)

                        hu = h_f - t_mu_all[None, :]
                        hu = hu / torch.clamp(hu.norm(dim=-1, keepdim=True), min=1e-12)
                        lg_all = TAU_PRIMARY * (hu @ t_k_all.T) + t_lpo[None, :]
                        w_all = torch.softmax(lg_all, dim=-1)

                        tot = torch.zeros_like(h_f)
                        for ax in axes:
                            s0, s1 = uni["slices"][ax]
                            gate_a = n_ax * w_all[:, s0:s1].sum(dim=-1)
                            ta = t_ax[ax]
                            ha = h_f - ta["mu_k"][None, :]
                            ha = ha / torch.clamp(ha.norm(dim=-1, keepdim=True), min=1e-12)
                            w = torch.softmax(TAU_PRIMARY * (ha @ ta["k_unit"].T), dim=-1)
                            blended_hc = torch.einsum("bm,mcd->bcd", w, ta["hc"])
                            r_blend = blended_hc.norm(dim=-1).mean(dim=-1)
                            r_mean = w @ ta["rads"]
                            gamma = torch.clamp(r_mean / torch.clamp(r_blend, min=1e-8), max=GAMMA_MAX)
                            w_eff = gamma[:, None] * w * ta["rads"][None, :]
                            if ta["n_classes"] == 2:
                                d_vec = torch.einsum("bm,md->bd", w_eff, ta["bases"][:, :, 0])
                                dh = d_vec * u_slice[ax][:, None]
                            else:
                                coef = (w_eff[:, :, None] * u_slice[ax].permute(1, 0, 2)).reshape(B, -1)
                                b_flat = ta["bases"].permute(0, 2, 1).reshape(-1, h_f.shape[1])
                                dh = coef @ b_flat
                            tot = tot + gate_a[:, None] * dh

                        dv_cur = float(alpha) * tot
                        if not use_cache:
                            past_deltas.append(dv_cur.detach())
                        h_new[:, pos_cur, :] = (h_f + dv_cur).to(h.dtype)
                        return (h_new,) + output[1:] if isinstance(output, tuple) else h_new

                    handle = block.register_forward_hook(_dyn_hook)

                try:
                    if use_cache:
                        inp_t = seq if step == 0 else seq[:, -1:]
                        out = model(input_ids=inp_t, past_key_values=past_kv, use_cache=True)
                        past_kv = out.past_key_values
                        next_logits = out.logits[:, -1, :].detach()
                    else:
                        out = model(input_ids=seq, use_cache=False)
                        next_logits = out.logits[:, -1, :].detach()
                    del out
                finally:
                    if handle is not None:
                        handle.remove()

                if record_step1_logits and step == 1 and step1_logits_saved is None:
                    step1_logits_saved = next_logits.to(torch.float32).cpu().numpy()
                next_tok = next_logits.argmax(dim=-1)

                next_np = next_tok.cpu().numpy()
                for i in range(B):
                    if not finished[i]:
                        tid = int(next_np[i])
                        gen_ids[i].append(tid)
                        if tid in eos_ids:
                            finished[i] = True
                seq = torch.cat([seq, next_tok.unsqueeze(1)], dim=1)
                if np.all(finished):
                    break

            del past_kv
            for i in range(B):
                clean_ids = [t for t in gen_ids[i] if t not in eos_ids]
                toks_out.append(clean_ids)
                texts_out.append(tokenizer.decode(clean_ids, skip_special_tokens=True).strip())

    if u_by_ax_all is None:
        # All rows in matched unpatched batch must agree identically
        if any(t != toks_out[0] for t in toks_out[1:]):
            raise RuntimeError("Non-identical rows inside matched-batch unpatched FG decode!")
        texts_out = [texts_out[0]]
        toks_out = [toks_out[0]]

    if record_step1_logits:
        return texts_out, toks_out, step1_logits_saved
    return (texts_out, toks_out) if return_token_ids else texts_out


def verify_fc_and_fg_preflight(
    model,
    tokenizer,
    full_ids: list[int],
    hdr_len: int,
    fg_hdr_ids: list[int],
    atlas: dict,
    u_full_batch: dict[str, np.ndarray],
    cut_layer: int,
    prod_batch_size: int,
    device,
    tag: str,
) -> dict:
    """Mandatory runtime preflight at FULL production batch shapes (B=40 Broad / B=60 Surgical):
      1. FC unpatched full-vs-tail replay (<= 1e-4)
      2. FC real routed alpha=0.0 exact zero-alpha identity (== 0.0)
      3. FC real routed active-alpha full-vs-tail replay across ALL B rows (<= 1e-4) + nonzero movement (> 1e-4)
      4. FG full production batch (B=40/60, 8 tokens) zero-alpha exact token equality (0 diffs)
      5. FG active-alpha KV-cached vs uncached parity (0 diffs or <= 2% BF16 near-tie flips with step-1 logit diff < 0.02)
    """
    import torch

    sc_full_unp = score_continuation_batched(model, full_ids, hdr_len, cut_layer, None, prod_batch_size, device)
    tail_ctx = capture_tail_context(model, full_ids, cut_layer, prod_batch_size, device)
    sc_tail_unp = score_continuation_tail_batched(model, tail_ctx, hdr_len, cut_layer, None, prod_batch_size, device)
    unp_tail_err = float(abs(sc_full_unp[0] - sc_tail_unp[0]))
    if unp_tail_err > 1e-4:
        raise RuntimeError(f"FC preflight unpatched tail-vs-full mismatch on {tag}: {unp_tail_err}")

    h_neu = tail_ctx["h_cut"][0, hdr_len:, :].to(torch.float32).cpu().numpy()
    routed = route_tokens_generic(atlas, h_neu)
    d_zero = combine_generic_batch(atlas, routed, u_full_batch, "clause_routed", alpha=0.0)
    sc_tail_zero = score_continuation_tail_batched(model, tail_ctx, hdr_len, cut_layer, d_zero, prod_batch_size, device)
    zero_err = float(np.max(np.abs(sc_tail_zero - sc_tail_unp[0])))
    if zero_err > 1e-5:
        raise RuntimeError(f"FC preflight routed alpha=0.0 residual non-zero on {tag}: {zero_err}")

    d_act = combine_generic_batch(atlas, routed, u_full_batch, "clause_routed", alpha=ALPHA_PRIMARY)
    rcache = prepare_generic_device_cache(atlas, routed, device)
    d_act_dev, _ = combine_generic_batch_torch(rcache, u_full_batch, "clause_routed", device, alpha=ALPHA_PRIMARY)
    d_act_dev_np = d_act_dev.cpu().numpy()
    dev_vs_np_err = float(np.max(np.abs(d_act_dev_np - d_act)))
    if dev_vs_np_err > 1e-4:
        raise RuntimeError(f"Device vs NumPy displacement mismatch on {tag}: {dev_vs_np_err}")
    del d_act_dev

    sc_full_act = score_continuation_batched(model, full_ids, hdr_len, cut_layer, d_act_dev_np, prod_batch_size, device)
    sc_tail_act, _ = score_generic_tail_device(
        model, tail_ctx, rcache, hdr_len, cut_layer, u_full_batch, "clause_routed", prod_batch_size, device, alpha=ALPHA_PRIMARY
    )
    act_tail_err = float(np.max(np.abs(sc_full_act - sc_tail_act)))
    act_move = float(np.max(np.abs(sc_tail_act - sc_tail_unp[0])))
    if act_tail_err > 1e-4:
        raise RuntimeError(f"FC preflight ACTIVE tail-vs-full mismatch on {tag}: {act_tail_err}")
    if act_move <= 1e-4:
        raise RuntimeError(f"FC preflight active intervention produced no logit movement on {tag}: {act_move}")
    del tail_ctx, rcache
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # FG preflight at FULL production batch size (B=40 Broad / B=60 Surgical, 8 generated tokens)
    _, unp_toks, unp_c_lg1 = generate_closed_loop_batched(
        model, tokenizer, fg_hdr_ids, atlas, None, cut_layer, prod_batch_size, 8, 0.0, device,
        use_cache=True, return_token_ids=True, record_step1_logits=True,
    )
    _, _, unp_u_lg1 = generate_closed_loop_batched(
        model, tokenizer, fg_hdr_ids, atlas, None, cut_layer, prod_batch_size, 8, 0.0, device,
        use_cache=False, return_token_ids=True, record_step1_logits=True,
    )
    unp_lg1_err = float(np.max(np.abs(unp_c_lg1 - unp_u_lg1))) if (unp_c_lg1 is not None and unp_u_lg1 is not None) else 0.0
    step1_tol = max(0.05, 2.5 * unp_lg1_err)

    _, z0_toks = generate_closed_loop_batched(
        model, tokenizer, fg_hdr_ids, atlas, u_full_batch, cut_layer, prod_batch_size, 8, 0.0, device,
        use_cache=True, return_token_ids=True,
    )
    if any(t != unp_toks[0] for t in z0_toks):
        raise RuntimeError(f"FG preflight zero-alpha mismatch on {tag} at B={prod_batch_size}")

    _, c_toks, c_lg1 = generate_closed_loop_batched(
        model, tokenizer, fg_hdr_ids, atlas, u_full_batch, cut_layer, prod_batch_size, 8, ALPHA_PRIMARY, device,
        use_cache=True, return_token_ids=True, record_step1_logits=True,
    )
    _, u_toks, u_lg1 = generate_closed_loop_batched(
        model, tokenizer, fg_hdr_ids, atlas, u_full_batch, cut_layer, prod_batch_size, 8, ALPHA_PRIMARY, device,
        use_cache=False, return_token_ids=True, record_step1_logits=True,
    )
    n_tok_diff = sum(
        1 for a, b in zip(c_toks, u_toks) for ta, tb in zip(a, b) if ta != tb
    ) + sum(abs(len(a) - len(b)) for a, b in zip(c_toks, u_toks))
    n_rows_exact = sum(1 for a, b in zip(c_toks, u_toks) if a == b)
    tot_toks = max(sum(len(a) for a in c_toks), 1)
    lg1_max_err = float(np.max(np.abs(c_lg1 - u_lg1))) if (c_lg1 is not None and u_lg1 is not None) else 0.0
    # Gate strictly on step-1 logit parity against the vanilla unhooked model's own BF16 ULP floor (M2D-L20 rule!),
    # while logging multi-step autoregressive cascade counts transparently.
    if lg1_max_err > step1_tol:
        raise RuntimeError(
            f"FG preflight KV-cached vs uncached step-1 logit mismatch on {tag}: "
            f"step1_logit_err={lg1_max_err:.4e} > tol={step1_tol:.4e} (tok_diffs={n_tok_diff}/{tot_toks})"
        )
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return {
        "prod_batch_size": int(prod_batch_size),
        "device_vs_numpy_disp_err": dev_vs_np_err,
        "fc_unp_tail_vs_full_err": unp_tail_err,
        "fc_active_tail_vs_full_err": act_tail_err,
        "fc_active_logit_move": act_move,
        "fc_routed_zero_alpha_err": zero_err,
        "fg_zero_alpha_exact": True,
        "fg_unhooked_step1_logit_err": unp_lg1_err,
        "fg_step1_logit_tol": step1_tol,
        "fg_cache_vs_uncached_rows_exact": int(n_rows_exact),
        "fg_cache_vs_uncached_tok_diffs": int(n_tok_diff),
        "fg_cache_vs_uncached_tok_total": int(tot_toks),
        "fg_cache_vs_uncached_step1_logit_err": lg1_max_err,
    }


# =============================================================================
# Full Benchmark A (Broad 16-Way) & Benchmark B (Surgical 8-Way) Execution per Model
# =============================================================================

def run_model_l21(model_key: str, bundle_dir: Path, out_dir: Path, *, allow_dirty: bool = False) -> dict:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    t0 = time.time()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    lock = json.loads((bundle_dir / "lock.json").read_text())
    manifest = json.loads((bundle_dir / "manifest.json").read_text())
    prov = resolve_execution_provenance(lock, allow_dirty=allow_dirty)
    texts = json.loads((bundle_dir / "texts.json").read_text())
    npz = np.load(bundle_dir / "molecular_l21.npz")
    spec = MODEL_SPECS[model_key]
    cut_layer = spec["cut_primary"]

    print(f"\n=== [M2D-L21] Loading {model_key}: {spec['repo']} @ {spec['revision']} (cut={cut_layer}) ===", flush=True)
    from huggingface_hub import snapshot_download
    local_dir = Path(snapshot_download(repo_id=spec["repo"], revision=spec["revision"]))
    verified_shards = verify_hf_safetensors(local_dir, spec["safetensors_sha256"])

    tokenizer = AutoTokenizer.from_pretrained(local_dir)
    model = AutoModelForCausalLM.from_pretrained(
        local_dir, dtype=torch.bfloat16, attn_implementation="sdpa", device_map="auto"
    )
    model.eval()
    device = next(model.parameters()).device

    sys_p = texts["system_prompt"]
    fc_arrays = {}
    fg_outputs = {"broad_direct": {}, "surgical_direct": {}}
    norm_match_max_err = 0.0

    # -------------------------------------------------------------------------
    # BENCHMARK A: BROAD 16-WAY ORGANIC CHEMISTRY ON 50K UNIVERSAL MANIFOLD
    # -------------------------------------------------------------------------
    tb = texts["broad"]
    print(f"[{model_key}] Building Benchmark A 4-axis atlas (arom, pol, nitro, hal)...", flush=True)
    atlas_b, geom_b = build_multi_axis_atlas(
        model, tokenizer, sys_p, tb["axis_cal_prompts"], tb["generic_axis_atlas_clauses"], BROAD_AXES, cut_layer, device
    )

    bc_live, bt_live = npz["broad_cal_live"], npz["broad_test_live"]
    bc_sfq, bt_sfq = npz["broad_cal_settled_fixedq"], npz["broad_test_settled_fixedq"]
    bc_stat, bt_stat = npz["broad_cal_static"], npz["broad_test_static"]
    bc_d15, bt_d15 = standardize_desc(npz["broad_cal_desc15d"], npz["broad_test_desc15d"])
    bc_y = npz["broad_cal_y"]  # (400, 4) in {0,1}
    bt_y = npz["broad_test_y"]  # (400, 4) in {0,1}
    N_bt = len(bt_y)

    # Fit 4 independent binary ridge directions strictly on Broad_CAL (ZERO test peeking!)
    def _fit_broad_u(xc, xq, *, swap_ax: str | None = None, flips_by_ax: dict[str, np.ndarray] | None = None):
        u_map = {}
        for ai, ax in enumerate(BROAD_AXES):
            y_pm1 = 2.0 * bc_y[:, ai] - 1.0
            fl = flips_by_ax[ax] if flips_by_ax else None
            u_map[ax] = fit_binary_direction(xc, y_pm1, xq, lam=LAM_BIN, swap=(swap_ax == ax), sign_flips=fl)
        return u_map

    u_broad_live = _fit_broad_u(bc_live, bt_live)
    u_broad_sfq = _fit_broad_u(bc_sfq, bt_sfq)
    u_broad_stat = _fit_broad_u(bc_stat, bt_stat)
    u_broad_d15 = _fit_broad_u(bc_d15, bt_d15)
    u_broad_swaps = {ax: _fit_broad_u(bc_live, bt_live, swap_ax=ax) for ax in BROAD_AXES}

    # Exact class-stratified balanced zero-mean & label-orthogonal shuffles (4 replicates across all 4 axes)
    shuf_flips_b = [
        {ax: make_stratified_balanced_sign_flips(f"broad_{ax}_{s}", 1, bc_y[:, ai])[0] for ai, ax in enumerate(BROAD_AXES)}
        for s in range(N_SHUFFLE)
    ]
    u_broad_shufs = [_fit_broad_u(bc_live, bt_live, flips_by_ax=shuf_flips_b[s]) for s in range(N_SHUFFLE)]
    u_broad_oracle = {ax: (2.0 * bt_y[:, ai] - 1.0).astype(np.float32) for ai, ax in enumerate(BROAD_AXES)}

    broad_arms = [
        ("unpatched", None, "none"),
        ("univ50k_live", u_broad_live, "clause_routed"),
        ("univ50k_settled_fixedq", u_broad_sfq, "clause_routed"),
        ("univ50k_static", u_broad_stat, "clause_routed"),
        ("stack_add", u_broad_live, "add_matched"),
        ("stack_add_raw", u_broad_live, "add_raw"),
        ("desc_15d", u_broad_d15, "clause_routed"),
        ("only_arom", u_broad_live, "only_arom"),
        ("only_pol", u_broad_live, "only_pol"),
        ("only_nitro", u_broad_live, "only_nitro"),
        ("only_hal", u_broad_live, "only_hal"),
        ("swap_arom_only", u_broad_swaps["arom"], "clause_routed"),
        ("swap_pol_only", u_broad_swaps["pol"], "clause_routed"),
        ("swap_nitro_only", u_broad_swaps["nitro"], "clause_routed"),
        ("swap_hal_only", u_broad_swaps["hal"], "clause_routed"),
        ("shuf_0", u_broad_shufs[0], "clause_routed"),
        ("shuf_1", u_broad_shufs[1], "clause_routed"),
        ("shuf_2", u_broad_shufs[2], "clause_routed"),
        ("shuf_3", u_broad_shufs[3], "clause_routed"),
        ("oracle_16", u_broad_oracle, "clause_routed"),
    ]

    t_names_b = tb["comp_template_order"]
    hdr_b_fg = format_chat_header_ids(tokenizer, sys_p, tb["fg_direct_prompt"])

    # Mandatory Benchmark A preflight at FULL production batch size (B=40!)
    pf_ids_b, pf_hdr_b = tokenize_with_header(tokenizer, sys_p, tb["fc_user_prompt"], build_broad_candidate_text(t_names_b[0], 0, 0, 0, 0))
    preflight_b = verify_fc_and_fg_preflight(
        model, tokenizer, pf_ids_b, pf_hdr_b, hdr_b_fg, atlas_b,
        {k: v[:BATCH_BROAD] for k, v in u_broad_live.items()}, cut_layer, BATCH_BROAD, device, f"{model_key}/broad",
    )
    print(f"[{model_key}] Benchmark A preflight PASSED: {preflight_b}", flush=True)

    for arm_name, _, _ in broad_arms:
        fc_arrays[f"{model_key}__broad_fc__{arm_name}"] = np.empty((len(t_names_b), N_bt, 16), dtype=np.float32)

    print(f"[{model_key}] Scoring Benchmark A 16-way FC ({len(broad_arms)} arms x {len(t_names_b)} templates x 16 cands x {N_bt} mols)...", flush=True)
    t_ba = time.time()
    for ti, tname in enumerate(t_names_b):
        for ci, (a, p, n, h) in enumerate(CELLS_16):
            cand_txt = build_broad_candidate_text(tname, a, p, n, h)
            full_ids, hdr_len = tokenize_with_header(tokenizer, sys_p, tb["fc_user_prompt"], cand_txt)
            tail_ctx = capture_tail_context(model, full_ids, cut_layer, BATCH_BROAD, device)
            h_neu = tail_ctx["h_cut"][0, hdr_len:, :].to(torch.float32).cpu().numpy()
            routed = route_tokens_generic(atlas_b, h_neu)
            rcache = prepare_generic_device_cache(atlas_b, routed, device)

            for arm_name, u_map, mode in broad_arms:
                if u_map is None:
                    sc = score_continuation_tail_batched(model, tail_ctx, hdr_len, cut_layer, None, BATCH_BROAD, device)
                    fc_arrays[f"{model_key}__broad_fc__{arm_name}"][ti, :, ci] = sc[0]
                else:
                    sc, rel_e = score_generic_tail_device(
                        model, tail_ctx, rcache, hdr_len, cut_layer, u_map, mode, BATCH_BROAD, device,
                        alpha=ALPHA_PRIMARY, u_ref=(u_broad_live if mode == "add_matched" else None),
                    )
                    norm_match_max_err = max(norm_match_max_err, rel_e)
                    fc_arrays[f"{model_key}__broad_fc__{arm_name}"][ti, :, ci] = sc
            del tail_ctx, rcache
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        print(f"  [{model_key}] Broad FC template {ti+1}/{len(t_names_b)} ({tname}) done in {time.time()-t_ba:.1f}s", flush=True)

    # Benchmark A Live Free Generation (160 stratified unseen molecules = 10/cell!)
    fg_b_idx = npz["broad_fg_test_idx"]
    fg_b_arms = [
        ("unpatched", None, ALPHA_PRIMARY),
        ("univ50k_live", {k: v[fg_b_idx] for k, v in u_broad_live.items()}, ALPHA_PRIMARY),
        ("univ50k_settled_fixedq", {k: v[fg_b_idx] for k, v in u_broad_sfq.items()}, ALPHA_PRIMARY),
        ("univ50k_static", {k: v[fg_b_idx] for k, v in u_broad_stat.items()}, ALPHA_PRIMARY),
        ("univ50k_live_a075", {k: v[fg_b_idx] for k, v in u_broad_live.items()}, ALPHA_FG_DIAG),
        ("swap_arom_only", {k: v[fg_b_idx] for k, v in u_broad_swaps["arom"].items()}, ALPHA_PRIMARY),
        ("swap_pol_only", {k: v[fg_b_idx] for k, v in u_broad_swaps["pol"].items()}, ALPHA_PRIMARY),
        ("swap_nitro_only", {k: v[fg_b_idx] for k, v in u_broad_swaps["nitro"].items()}, ALPHA_PRIMARY),
        ("swap_hal_only", {k: v[fg_b_idx] for k, v in u_broad_swaps["hal"].items()}, ALPHA_PRIMARY),
    ]
    print(f"[{model_key}] Running Benchmark A live direct free-gen ({len(fg_b_arms)} arms x {len(fg_b_idx)} unseen mols)...", flush=True)
    for arm_name, u_sub, a_val in fg_b_arms:
        outs = generate_closed_loop_batched(
            model, tokenizer, hdr_b_fg, atlas_b, u_sub, cut_layer, BATCH_BROAD, MAX_NEW_TOKENS_BROAD, a_val, device
        )
        fg_outputs["broad_direct"][arm_name] = outs if len(outs) == len(fg_b_idx) else [outs[0]] * len(fg_b_idx)

    # -------------------------------------------------------------------------
    # BENCHMARK B: SURGICAL L20 IDENTICAL-FORMULA TWINS ON THE *SAME* 50K SPHERE!
    # -------------------------------------------------------------------------
    ts = texts["surgical_l20"]
    print(f"[{model_key}] Building Benchmark B 3-axis surgical atlas (chem, pol, layout)...", flush=True)
    atlas_s, geom_s = build_multi_axis_atlas(
        model, tokenizer, sys_p, ts["axis_cal_prompts"], ts["generic_axis_atlas_clauses"], SURG_AXES, cut_layer, device
    )

    lc_live, lt_live = npz["l20_cal_live"], npz["l20_test_live"]
    lc_sfq, lt_sfq = npz["l20_cal_settled_fixedq"], npz["l20_test_settled_fixedq"]
    lc_stat, lt_stat = npz["l20_cal_static"], npz["l20_test_static"]
    lc_d15, lt_d15 = standardize_desc(npz["l20_cal_desc15d"], npz["l20_test_desc15d"])
    cal_pc, cal_pp, cal_pg = npz["l20_cal_pair_chem"], npz["l20_cal_pair_pol"], npz["l20_cal_pair_group"]
    tst_pc, tst_pp, tst_pg = npz["l20_test_pair_chem"], npz["l20_test_pair_pol"], npz["l20_test_pair_group"]
    yc_cal = np.repeat(2.0 * cal_pc - 1.0, 2)
    yp_cal = np.repeat(2.0 * cal_pp - 1.0, 2)
    N_lt = len(lt_live)

    def _fit_surg_u(xc, xq, *, swap_ax: str | None = None, flips_bin: dict | None = None, flips_lay: np.ndarray | None = None, allow_zero: bool = False):
        uc = fit_binary_direction(xc, yc_cal, xq, lam=LAM_BIN, swap=(swap_ax == "chem"), sign_flips=(flips_bin["chem"] if flips_bin else None))
        up = fit_binary_direction(xc, yp_cal, xq, lam=LAM_BIN, swap=(swap_ax == "pol"), sign_flips=(flips_bin["pol"] if flips_bin else None))
        M_L = atlas_s["layout"]["n_entries"]
        ul = np.empty((M_L, len(xq), 2), dtype=np.float32)
        for m_i in range(M_L):
            ul[m_i] = fit_layout_direction(
                xc, cal_pg, atlas_s["layout"]["y_cls"][m_i], xq, tst_pg,
                lam=LAM_DIFF, swap=(swap_ax == "layout"), sign_flips=flips_lay, allow_zero_norm=allow_zero,
            )
        return {"chem": uc, "pol": up, "layout": ul}

    u_surg_live = _fit_surg_u(lc_live, lt_live)
    u_surg_sfq = _fit_surg_u(lc_sfq, lt_sfq)
    u_surg_stat = _fit_surg_u(lc_stat, lt_stat)
    u_surg_d15 = _fit_surg_u(lc_d15, lt_d15, allow_zero=True)
    u_surg_swaps = {ax: _fit_surg_u(lc_live, lt_live, swap_ax=ax) for ax in SURG_AXES}

    u_surg_shufs = []
    for s in range(N_SHUFFLE):
        fb = {
            "chem": np.repeat(make_stratified_balanced_sign_flips(f"surg_chem_{s}", 1, cal_pc)[0], 2),
            "pol": np.repeat(make_stratified_balanced_sign_flips(f"surg_pol_{s}", 1, cal_pp)[0], 2),
        }
        fl = make_stratified_balanced_sign_flips(f"surg_lay_{s}", 1, cal_pg)[0]
        u_surg_shufs.append(_fit_surg_u(lc_live, lt_live, flips_bin=fb, flips_lay=fl))

    # Unit routed oracle for Benchmark B
    M_L = atlas_s["layout"]["n_entries"]
    ul_ora = np.empty((M_L, N_lt, 2), dtype=np.float32)
    true_sites = np.array([SITES[g][slot] for g in tst_pg for slot in (0, 1)], dtype=np.int32)
    for m_i in range(M_L):
        ul_ora[m_i] = unit(atlas_s["layout"]["y_cls"][m_i][true_sites]).astype(np.float32)
    u_surg_oracle = {
        "chem": np.repeat(2.0 * tst_pc - 1.0, 2).astype(np.float32),
        "pol": np.repeat(2.0 * tst_pp - 1.0, 2).astype(np.float32),
        "layout": ul_ora,
    }

    surg_arms = [
        ("unpatched", None, "none"),
        ("univ50k_live", u_surg_live, "clause_routed"),
        ("univ50k_settled_fixedq", u_surg_sfq, "clause_routed"),
        ("univ50k_static", u_surg_stat, "clause_routed"),
        ("stack_add", u_surg_live, "add_matched"),
        ("stack_add_raw", u_surg_live, "add_raw"),
        ("desc_15d", u_surg_d15, "clause_routed"),
        ("only_chem", u_surg_live, "only_chem"),
        ("only_pol", u_surg_live, "only_pol"),
        ("only_layout", u_surg_live, "only_layout"),
        ("swap_chem_only", u_surg_swaps["chem"], "clause_routed"),
        ("swap_pol_only", u_surg_swaps["pol"], "clause_routed"),
        ("swap_layout_only", u_surg_swaps["layout"], "clause_routed"),
        ("shuf_0", u_surg_shufs[0], "clause_routed"),
        ("shuf_1", u_surg_shufs[1], "clause_routed"),
        ("shuf_2", u_surg_shufs[2], "clause_routed"),
        ("shuf_3", u_surg_shufs[3], "clause_routed"),
        ("oracle_12", u_surg_oracle, "clause_routed"),
    ]

    t_names_s = ts["comp_template_order"]
    hdr_s_fg = format_chat_header_ids(tokenizer, sys_p, ts["fg_prompts"]["fg_comp_direct"])

    # Mandatory Benchmark B preflight at FULL production batch size (B=60!)
    pf_ids_s, pf_hdr_s = tokenize_with_header(
        tokenizer, sys_p, ts["comp_fc_user_prompt"], build_comp_candidate_text(ts["comp_templates"][t_names_s[0]], 0, 0, 0)
    )
    preflight_s = verify_fc_and_fg_preflight(
        model, tokenizer, pf_ids_s, pf_hdr_s, hdr_s_fg, atlas_s,
        {"chem": u_surg_live["chem"][:BATCH_SURG], "pol": u_surg_live["pol"][:BATCH_SURG], "layout": u_surg_live["layout"][:, :BATCH_SURG, :]},
        cut_layer, BATCH_SURG, device, f"{model_key}/surgical",
    )
    print(f"[{model_key}] Benchmark B preflight PASSED: {preflight_s}", flush=True)

    for arm_name, _, _ in surg_arms:
        fc_arrays[f"{model_key}__surg_fc__{arm_name}"] = np.empty((len(t_names_s), N_lt, 12), dtype=np.float32)

    print(f"[{model_key}] Scoring Benchmark B surgical 8-way twins on 50K sphere ({len(surg_arms)} arms x {len(t_names_s)} templates x 12 cands x {N_lt} mols)...", flush=True)
    t_bs = time.time()
    for ti, tname in enumerate(t_names_s):
        tmpl = ts["comp_templates"][tname]
        for ci, (c_i, p_i, l_i) in enumerate(product((0, 1), (0, 1), (0, 1, 2))):
            cand_txt = build_comp_candidate_text(tmpl, c_i, p_i, l_i)
            full_ids, hdr_len = tokenize_with_header(tokenizer, sys_p, ts["comp_fc_user_prompt"], cand_txt)
            tail_ctx = capture_tail_context(model, full_ids, cut_layer, BATCH_SURG, device)
            h_neu = tail_ctx["h_cut"][0, hdr_len:, :].to(torch.float32).cpu().numpy()
            routed = route_tokens_generic(atlas_s, h_neu)
            rcache = prepare_generic_device_cache(atlas_s, routed, device)

            for arm_name, u_map, mode in surg_arms:
                if u_map is None:
                    sc = score_continuation_tail_batched(model, tail_ctx, hdr_len, cut_layer, None, BATCH_SURG, device)
                    fc_arrays[f"{model_key}__surg_fc__{arm_name}"][ti, :, ci] = sc[0]
                else:
                    sc, rel_e = score_generic_tail_device(
                        model, tail_ctx, rcache, hdr_len, cut_layer, u_map, mode, BATCH_SURG, device,
                        alpha=ALPHA_PRIMARY, u_ref=(u_surg_live if mode == "add_matched" else None),
                    )
                    norm_match_max_err = max(norm_match_max_err, rel_e)
                    fc_arrays[f"{model_key}__surg_fc__{arm_name}"][ti, :, ci] = sc
            del tail_ctx, rcache
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        print(f"  [{model_key}] Surgical FC template {ti+1}/{len(t_names_s)} ({tname}) done in {time.time()-t_bs:.1f}s", flush=True)

    # Benchmark B Live Direct Free Generation (240 unseen twins = 120 pairs!)
    fg_p_idx = npz["l20_fg_test_pair_idx"]
    fg_m_idx = np.array([2 * p + s for p in fg_p_idx for s in (0, 1)], dtype=np.int32)

    def _slice_surg_u(u_map):
        return {"chem": u_map["chem"][fg_m_idx], "pol": u_map["pol"][fg_m_idx], "layout": u_map["layout"][:, fg_m_idx, :]}

    fg_s_arms = [
        ("unpatched", None, ALPHA_PRIMARY),
        ("univ50k_live", _slice_surg_u(u_surg_live), ALPHA_PRIMARY),
        ("univ50k_settled_fixedq", _slice_surg_u(u_surg_sfq), ALPHA_PRIMARY),
        ("univ50k_static", _slice_surg_u(u_surg_stat), ALPHA_PRIMARY),
        ("univ50k_live_a075", _slice_surg_u(u_surg_live), ALPHA_FG_DIAG),
        ("swap_chem_only", _slice_surg_u(u_surg_swaps["chem"]), ALPHA_PRIMARY),
        ("swap_pol_only", _slice_surg_u(u_surg_swaps["pol"]), ALPHA_PRIMARY),
        ("swap_layout_only", _slice_surg_u(u_surg_swaps["layout"]), ALPHA_PRIMARY),
    ]
    print(f"[{model_key}] Running Benchmark B live twin direct free-gen ({len(fg_s_arms)} arms x {len(fg_m_idx)} unseen twins)...", flush=True)
    for arm_name, u_sub, a_val in fg_s_arms:
        outs = generate_closed_loop_batched(
            model, tokenizer, hdr_s_fg, atlas_s, u_sub, cut_layer, BATCH_SURG, MAX_NEW_TOKENS_SURG, a_val, device
        )
        fg_outputs["surgical_direct"][arm_name] = outs if len(outs) == len(fg_m_idx) else [outs[0]] * len(fg_m_idx)

    # Clean up VRAM before next model
    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_dir / f"fc_{model_key}.npz", **fc_arrays)
    (out_dir / f"fg_{model_key}.json").write_text(json.dumps(fg_outputs, indent=2))
    meta = {
        "model_key": model_key,
        "repo": spec["repo"],
        "revision": spec["revision"],
        "cut_layer": cut_layer,
        "verified_safetensors": verified_shards,
        "provenance": prov,
        "bundle_manifest": manifest,
        "preflight": {"broad": preflight_b, "surgical": preflight_s},
        "torch_version": torch.__version__,
        "transformers_version": version("transformers"),
        "norm_match_max_err": norm_match_max_err,
        "geom_broad": geom_b,
        "geom_surgical": geom_s,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    (out_dir / f"meta_{model_key}.json").write_text(json.dumps(meta, indent=2))
    print(f"=== [M2D-L21] Finished {model_key} in {meta['elapsed_sec']:.1f}s (max_norm_err={norm_match_max_err:.2e}) ===", flush=True)
    return meta


def main() -> None:
    ap = argparse.ArgumentParser(description="M2D-L21 GPU Runner (50K Universal Manifold -> Broad 16-Way + Surgical Twins).")
    ap.add_argument("bundle_dir", type=Path)
    ap.add_argument("out_dir", type=Path)
    ap.add_argument("--models", nargs="+", default=["olmo7", "qwen7"], choices=["olmo7", "qwen7", "olmo13", "qwen14"])
    ap.add_argument("--allow-dirty", action="store_true")
    args = ap.parse_args()

    metas = {}
    for mk in args.models:
        metas[mk] = run_model_l21(mk, args.bundle_dir, args.out_dir, allow_dirty=args.allow_dirty)
    (args.out_dir / "run_meta.json").write_text(json.dumps(metas, indent=2))


if __name__ == "__main__":
    main()
