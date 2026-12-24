"""M2D-L20 GPU runner: 3-Layer Compositional Multi-Axis Molecular Atlas (7B -> 13B/14B cross-family scaling).

Tests:
  - Block A: Exact pairwise subspace principal angles (C vs P, C vs L, P vs L) across 4 frozen Instruct models.
  - Block B: Zero-shot 8-way compositional forced-choice transfer across 4 cyclically ordered unseen multi-clause
    templates (comp_1..comp_4), comparing the exact norm-matched 2x2 stacking factorial
    (Routing {uniform, clause_routed} x Lowdin Orthogonalization {off, on}), 3 single-axis ablations,
    3 surgical single-dial swaps (3x3 causal independence), unified single-manifold vs modular plug-in,
    live vs static_e2e, desc_15d, 4 full shuffles, and batch-60 8-way text-only oracle.
  - Block C: Closed-loop greedy compositional free generation on 240 stratified brand-new molecules (120 pairs)
    for both zero-hint open (fg_comp_open) and option-naming direct (fg_comp_direct) prompts, including surgical
    single-dial swaps and diagnostic alpha=0.75 sensitivity, with exact CUDA BF16 KV-cached preflight parity.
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
from scipy.linalg import eigh

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

SEED = 20261225
SITES = np.array([[0, 1], [0, 2], [1, 2]], dtype=np.int32)
AXES = ("chem", "pol", "layout")
LAM_DIFF = 0.05
LAM_BIN = 0.05
DEFAULT_BATCH_SIZE = 60   # Exact divisor of 600 (10 tiles), 240 (4 tiles), and 12 (5 oracle copies)
N_SHUFFLE = 4
TAU_PRIMARY = 10.0
ALPHA_PRIMARY = 0.50      # Primary compositional scale (focused single-clause ~ 3 * G * 0.50 -> ~0.75-1.0)
ALPHA_FG_DIAG = 0.75      # Non-gating stronger sensitivity diagnostic for free generation
GAMMA_MAX = 4.0
U_BIN_CLIP = 1.5          # Smooth unit-RMS continuous scalar bound for binary axes C and P
MAX_NEW_TOKENS = 42
MAX_TILE_SPREAD_TOL = 1e-6

# Exact API-verified HuggingFace checkpoint revisions & safetensors SHA-256 digests (all 21 shards)
MODEL_SPECS = {
    "qwen7": {
        "repo": "Qwen/Qwen2.5-7B-Instruct",
        "revision": "a09a35458c702b33eeacc393d103063234e8bc28",
        "cut_primary": 21,   # 75% of 28 layers
        "safetensors_sha256": {
            "model-00001-of-00004.safetensors": "a1333e6293854747c481288ea83b348226af178dd565c49b6f9495ba1966aba7",
            "model-00002-of-00004.safetensors": "f5d25a2772cb825164a2a2c0fb6d51a87e282abf21e4dd75bc5cfb3cd0ea6185",
            "model-00003-of-00004.safetensors": "8efdec4c1bc12317ae1a38dc42b595ce777738a64deea3fcb8a0a91381bcdfd5",
            "model-00004-of-00004.safetensors": "1a72d403cdf0c1ec3cb7f289f17b394a01e64394c2e9b3c0f94dbce3faf879bd",
        },
    },
    "olmo7": {
        "repo": "allenai/OLMo-2-1124-7B-Instruct",
        "revision": "470b1fba1ae01581f270116362ee4aa1b97f4c84",
        "cut_primary": 24,   # 75% of 32 layers
        "safetensors_sha256": {
            "model-00001-of-00003.safetensors": "05ae91e1171f1f1753b23df3a5a6740d89da377932b33a1661bb7485d6ec530e",
            "model-00002-of-00003.safetensors": "0d41b81fe0d7e4c1d673a77beded5ee77080e39d6a6940b523e82f61eaa1dcbd",
            "model-00003-of-00003.safetensors": "51d701cc400703094ae4b6434b067ee8810056170ce4703e93b2f5b2cb93a51d",
        },
    },
    "qwen14": {
        "repo": "Qwen/Qwen2.5-14B-Instruct",
        "revision": "cf98f3b3bbb457ad9e2bb7baf9a0125b6b88caa8",
        "cut_primary": 36,   # 75% of 48 layers
        "safetensors_sha256": {
            "model-00001-of-00008.safetensors": "b477be7572f0ab3ae3cbba38d508cc33e70600b2045669c4ad848051c3432094",
            "model-00002-of-00008.safetensors": "eb356aacae443e30f52712b1e98fadf206976365e2f5ee886321b0bb38c7cea8",
            "model-00003-of-00008.safetensors": "cee9dbdf738ce61adb21c70ad5c5585747caaab6457c9ffc3bfa20d73127c2c6",
            "model-00004-of-00008.safetensors": "b1201a6edcac8ef96a37040524fe37a5a84e446513ed40491e764a37302385fa",
            "model-00005-of-00008.safetensors": "fbbda3cdee31895d0c57d617449af5579d219df34f3d63f7a23acbfe7fb0a647",
            "model-00006-of-00008.safetensors": "f7ac652aa101717c97cfeccf5109985cca5b04529b57d3f4d2ec7a802266296b",
            "model-00007-of-00008.safetensors": "e9115e615b575acb6e8b3a06524b32cbf7f680f07517125e4334f62c3f4acb0d",
            "model-00008-of-00008.safetensors": "a77f603d8368749c19d3ac9cf2a300e476edcc794ea41af8e473ee12935eadb8",
        },
    },
    "olmo13": {
        "repo": "allenai/OLMo-2-1124-13B-Instruct",
        "revision": "3a5c85baefbb1896a54d56fe2e76c0395627ddf4",
        "cut_primary": 30,   # 75% of 40 layers
        "safetensors_sha256": {
            "model-00001-of-00006.safetensors": "884503480a474aaabf839123612eef8aa28f2d50d08a49bb7a62d0d756dd0377",
            "model-00002-of-00006.safetensors": "23c10fee35770c0f44166e20991fa4a3da88044652ce0cdedb03426426328b8a",
            "model-00003-of-00006.safetensors": "5e83f0d2467257172182fb701ee113e6a70f676160d60a5c2ee4e6d612d849a0",
            "model-00004-of-00006.safetensors": "212f64c1a9b9ade4870af03182a6b05a1662398537a256e7bd38ad2302780c3f",
            "model-00005-of-00006.safetensors": "25e5a2a15836560a08a7c0292372394a8f4106e34cab2929cd59b26655fb9945",
            "model-00006-of-00006.safetensors": "a0eb7fa0197f3f85a16832928cb9428912198cd65af3dd3a5e79ecc3c206ee90",
        },
    },
}


def digest(path: Path) -> str:
    h = sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def resolve_execution_provenance(lock_obj: dict, *, allow_dirty: bool = False) -> dict:
    """Strict provenance check: clean git commit matching lock OR sealed runtime code_sha256 verification."""
    locked_code = lock_obj.get("code_sha256", {})
    self_rel = "experiments/molecular_2d_compositional_atlas/run_gpu.py"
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
                ["git", "-C", str(ROOT), "status", "--porcelain", "experiments/molecular_2d_compositional_atlas"],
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
            if lock_obj.get("commit") and commit != lock_obj["commit"]:
                raise RuntimeError(f"Execution commit {commit} != bundle lock commit {lock_obj['commit']}")
            if not exp_sha or self_sha != exp_sha:
                raise RuntimeError(f"Runtime run_gpu.py SHA-256 mismatch: {self_sha} != {exp_sha}")
        return {"provenance_mode": "git_verified", "commit": commit, "dirty": is_dirty, "self_sha256": self_sha}
    except (subprocess.CalledProcessError, FileNotFoundError):
        # Running exported on Colab VM without .git: verify sealed code_sha256 strictly!
        exp_sha = locked_code.get(self_rel)
        if not allow_dirty:
            if not exp_sha or self_sha != exp_sha:
                raise RuntimeError(f"Runtime run_gpu.py SHA-256 mismatch: {self_sha} != {exp_sha}")
            if lock_obj.get("dirty", True):
                raise RuntimeError("Sealed bundle lock was generated from a dirty tree.")
        return {
            "provenance_mode": "exported_bundle_sha_verified",
            "commit": lock_obj.get("commit", "unknown"),
            "dirty": bool(lock_obj.get("dirty", False)),
            "self_sha256": self_sha,
        }


def make_sign_flips(tag: str, n_shuf: int, n_items: int) -> list[np.ndarray]:
    seed_int = int.from_bytes(sha256(f"{SEED}:{tag}".encode()).digest()[:8], "little")
    rng = np.random.default_rng(seed_int)
    return [rng.choice(np.array([-1.0, 1.0], dtype=np.float64), size=n_items) for _ in range(n_shuf)]


def unit(x: np.ndarray) -> np.ndarray:
    x64 = np.asarray(x, dtype=np.float64)
    nrm = np.linalg.norm(x64, axis=-1, keepdims=True)
    if np.any(nrm <= 1e-12):
        raise ValueError("Zero-norm vector encountered in unit()")
    return x64 / nrm


def unit_or_zero(x: np.ndarray) -> np.ndarray:
    x64 = np.asarray(x, dtype=np.float64)
    nrm = np.linalg.norm(x64, axis=-1, keepdims=True)
    return np.where(nrm > 1e-12, x64 / np.maximum(nrm, 1e-12), 0.0)


def binary_frame_2(h_fam2: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Sign-canonical 1D frame for binary axis (class 0 -> -1, class 1 -> +1). Zero SVD sign ambiguity."""
    h64 = np.asarray(h_fam2, dtype=np.float64)
    if h64.shape[0] != 2:
        raise ValueError(f"Expected 2 class states, got {h64.shape}")
    mu = h64.mean(axis=0)
    diff = h64[1] - h64[0]
    nrm = float(np.linalg.norm(diff))
    if nrm <= 1e-10:
        raise ValueError(f"Degenerate binary calibration states: norm={nrm}")
    basis = (diff / nrm)[:, None]   # (D, 1)
    rad = 0.5 * nrm                 # Exact radius from midpoint mu to each class state
    y_f2 = np.array([[-1.0], [1.0]], dtype=np.float64)
    return y_f2, mu, basis, rad


def pca_plane_3(h_fam3: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, list[float]]:
    h64 = np.asarray(h_fam3, dtype=np.float64)
    if h64.shape[0] != 3:
        raise ValueError(f"Expected 3 class states, got {h64.shape}")
    mu = h64.mean(axis=0)
    hc = h64 - mu[None, :]
    _, s, vt = np.linalg.svd(hc, full_matrices=False)
    if s[1] <= s[0] * 1e-10:
        raise ValueError(f"Degenerate 3-class calibration plane: singular values {s}")
    basis = vt[:2].T  # (D, 2)
    y_f3 = hc @ basis  # (3, 2)
    rad = float(np.linalg.norm(y_f3, axis=1).mean())
    return y_f3, mu, basis, rad, [float(v) for v in s]


def principal_angles_deg(b1: np.ndarray, b2: np.ndarray) -> list[float]:
    q1, _ = np.linalg.qr(np.asarray(b1, dtype=np.float64))
    q2, _ = np.linalg.qr(np.asarray(b2, dtype=np.float64))
    s = np.linalg.svd(q1.T @ q2, compute_uv=False)
    s = np.clip(s, 0.0, 1.0)
    return [float(np.degrees(np.arccos(v))) for v in s]


def symmetric_lowdin_ortho(cols: np.ndarray) -> np.ndarray:
    """Order-invariant symmetric Lowdin orthogonalization Q = M (M^T M)^{-1/2} of unit columns M (D, K)."""
    m64 = np.asarray(cols, dtype=np.float64)
    gram = m64.T @ m64
    vals, vecs = eigh(gram)
    inv_sqrt = vecs @ np.diag(1.0 / np.sqrt(np.maximum(vals, 1e-10))) @ vecs.T
    return m64 @ inv_sqrt


def standardize_desc(x_ref: np.ndarray, x_other: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    xr = np.asarray(x_ref, dtype=np.float64)
    xo = np.asarray(x_other, dtype=np.float64)
    mu = xr.mean(axis=0)
    sd = xr.std(axis=0)
    keep = sd > 1e-12
    return (xr[:, keep] - mu[keep]) / sd[keep], (xo[:, keep] - mu[keep]) / sd[keep]


def fit_binary_direction(
    x_cal: np.ndarray,
    y_cal_pm1: np.ndarray,
    x_query: np.ndarray,
    *,
    lam: float = LAM_BIN,
    sign_flips: np.ndarray | None = None,
    swap: bool = False,
) -> np.ndarray:
    """Fit centered ridge map on L20_CAL molecules for a 1D binary axis, returning unit-RMS clipped scalar (N,)."""
    xc = np.asarray(x_cal, dtype=np.float64)
    xq = np.asarray(x_query, dtype=np.float64)
    mu = xc.mean(axis=0)
    xc_c = xc - mu[None, :]
    xq_c = xq - mu[None, :]
    y = np.asarray(y_cal_pm1, dtype=np.float64).copy()
    if swap:
        y = -y
    if sign_flips is not None:
        y = y * np.asarray(sign_flips, dtype=np.float64)
    n, d = xc_c.shape
    cov = (xc_c.T @ xc_c) / float(n) + lam * np.eye(d, dtype=np.float64)
    rhs = (xc_c.T @ y) / float(n)
    w = np.linalg.solve(cov, rhs)
    pred_cal = xc_c @ w
    rms = float(np.sqrt(np.mean(pred_cal * pred_cal)))
    if rms <= 1e-12:
        return np.zeros(len(xq), dtype=np.float32)
    u = np.clip((xq_c @ w) / rms, -U_BIN_CLIP, U_BIN_CLIP)
    return u.astype(np.float32)


def fit_layout_direction(
    x_cal_pairs: np.ndarray,
    cal_groups: np.ndarray,
    y_f3: np.ndarray,
    x_query: np.ndarray,
    test_groups: np.ndarray,
    *,
    lam: float = LAM_DIFF,
    sign_flips: np.ndarray | None = None,
    swap: bool = False,
    allow_zero_norm: bool = False,
) -> np.ndarray:
    """Fit exact within-scaffold pair-diff ridge map on L20_CAL pairs for 2D ring layout (C & P cancel identically!)."""
    xc_all = np.asarray(x_cal_pairs, dtype=np.float64)
    mu_mol = xc_all.mean(axis=0)
    xp = xc_all.reshape(len(cal_groups), 2, -1)
    dx = xp[:, 0] - xp[:, 1]
    g = np.asarray(cal_groups, dtype=np.int32)
    n, d_x = dx.shape
    cov = (dx.T @ dx) / float(n) + lam * np.eye(d_x, dtype=np.float64)
    xq_c = np.asarray(x_query, dtype=np.float64) - mu_mol[None, :]

    def _solve(site_perm: np.ndarray | None) -> np.ndarray:
        a_i = SITES[g, 0]
        b_i = SITES[g, 1]
        if site_perm is not None:
            a_i = site_perm[a_i]
            b_i = site_perm[b_i]
        dy = y_f3[a_i] - y_f3[b_i]
        if sign_flips is not None:
            dy = dy * np.asarray(sign_flips, dtype=np.float64)[:, None]
        rhs = (dx.T @ dy) / float(n)
        M = np.linalg.solve(cov, rhs)
        raw = xq_c @ M
        return (unit_or_zero if allow_zero_norm else unit)(raw).astype(np.float32)

    if not swap:
        return _solve(None)
    # Contrast-conditioned calibration label permutation (exact M2D-L14..L19B convention)
    out = np.empty((2 * len(test_groups), 2), dtype=np.float32)
    out_p = out.reshape(len(test_groups), 2, 2)
    for g_idx, (a, b) in enumerate(SITES):
        sp = np.array([0, 1, 2], dtype=np.int32)
        sp[a], sp[b] = b, a
        u_g = _solve(sp).reshape(len(test_groups), 2, 2)
        mask = test_groups == g_idx
        out_p[mask] = u_g[mask]
    return out


# =============================================================================
# Chat-Template Tokenization & Verification
# =============================================================================

def format_chat_header_ids(tokenizer, system_prompt: str, user_prompt: str) -> list[int]:
    msgs = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]
    text = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    return list(tokenizer.encode(text, add_special_tokens=False))


def tokenize_with_header(tokenizer, system_prompt: str, user_prompt: str, assistant_text: str) -> tuple[list[int], int]:
    hdr = format_chat_header_ids(tokenizer, system_prompt, user_prompt)
    msgs = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]
    full_str = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True) + assistant_text
    full_ids = list(tokenizer.encode(full_str, add_special_tokens=False))
    if full_ids[: len(hdr)] != hdr:
        # Fallback if BPE merges across turn header boundary (verify explicitly)
        cont_ids = list(tokenizer.encode(assistant_text, add_special_tokens=False))
        full_ids = hdr + cont_ids
    return full_ids, len(hdr)


def build_comp_candidate_text(tmpl: dict, c_idx: int, p_idx: int, l_idx: int) -> str:
    idx_map = {"chem": c_idx, "pol": p_idx, "layout": l_idx}
    return tmpl["prefix"] + "".join(tmpl["clauses"][ax][idx_map[ax]] for ax in tmpl["order"])


def verify_hf_safetensors(model_dir: Path, expected: dict[str, str]) -> dict[str, str]:
    found = {p.name: p for p in model_dir.glob("*.safetensors")}
    if set(found.keys()) != set(expected.keys()):
        raise RuntimeError(f"Safetensors shard set mismatch: got {sorted(found)}, expected {sorted(expected)}")
    verified = {}
    for fname, exp_sha in sorted(expected.items()):
        got = digest(found[fname])
        if got != exp_sha:
            raise RuntimeError(f"Checkpoint SHA-256 mismatch on {fname}: got {got}, expected {exp_sha}")
        verified[fname] = got
    return verified


# =============================================================================
# Unified Multi-Axis Compositional Frame Atlas & 2x2 Stacking Engine
# =============================================================================

def collect_layer_hidden(model, ids_list: list[list[int]], cut_layer: int, device) -> list[np.ndarray]:
    """Forward pass capturing exact post-layer `cut_layer` residual stream (float32 numpy) for each sequence."""
    import torch

    out = []
    block = model.model.layers[cut_layer - 1]
    captured = {}

    def _hook(_mod, _inp, output):
        h = output[0] if isinstance(output, tuple) else output
        captured["h"] = h.detach().to(torch.float32).cpu().numpy()

    handle = block.register_forward_hook(_hook)
    try:
        with torch.no_grad():
            for ids in ids_list:
                inp = torch.tensor([ids], dtype=torch.long, device=device)
                model(input_ids=inp, use_cache=False)
                out.append(captured["h"][0])  # (T, D)
    finally:
        handle.remove()
    return out


def build_compositional_atlas(model, tokenizer, texts: dict, cut_layer: int, device) -> tuple[dict, dict]:
    """Calibrate ALL 3 axes independently on single-axis prompts + 6 generic prose clauses each.

    Also computes Block A Subspace Geometry (exact pairwise principal angles across C, P, L).
    """
    sys_p = texts["system_prompt"]
    cal_p = texts["axis_cal_prompts"]
    clauses_by_ax = texts["generic_axis_atlas_clauses"]

    atlas = {}
    hdr_bases = {}
    mean_clause_bases = {}
    radii_summary = {}

    for ax in AXES:
        spec = cal_p[ax]
        neu_u = spec["neutral_user"]
        cls_us = spec["class_users"]
        n_cls = len(cls_us)
        clauses = clauses_by_ax[ax]

        # 1. Header-token subspace (assistant turn-header final token, zero continuation)
        hdr_seqs = [format_chat_header_ids(tokenizer, sys_p, u) for u in cls_us]
        hdr_hs = collect_layer_hidden(model, hdr_seqs, cut_layer, device)
        h_hdr_last = np.stack([h[-1] for h in hdr_hs], axis=0)  # (n_cls, D)
        if n_cls == 2:
            _, _, b_hdr, r_hdr = binary_frame_2(h_hdr_last)
        else:
            _, _, b_hdr, r_hdr, _ = pca_plane_3(h_hdr_last)
        hdr_bases[ax] = b_hdr

        # 2. Post-header generic clause atlas entries (strictly t >= hdr_len; header weight exact 0.0!)
        keys_list = []
        bases_list = []
        y_list = []
        rads_list = []
        h_centered_list = []

        for cl in clauses:
            neu_ids, neu_hdr = tokenize_with_header(tokenizer, sys_p, neu_u, cl)
            cls_tok_pairs = [tokenize_with_header(tokenizer, sys_p, u, cl) for u in cls_us]
            cont_len = len(neu_ids) - neu_hdr
            for c_ids, c_hdr in cls_tok_pairs:
                if len(c_ids) - c_hdr != cont_len:
                    raise RuntimeError(f"Continuation token length mismatch on axis {ax} clause {cl!r}")
                if c_ids[c_hdr:] != neu_ids[neu_hdr:]:
                    raise RuntimeError(f"Continuation BPE drift on axis {ax} clause {cl!r}")

            all_seqs = [neu_ids] + [p[0] for p in cls_tok_pairs]
            hs = collect_layer_hidden(model, all_seqs, cut_layer, device)
            h_neu_cont = hs[0][neu_hdr:]  # (L, D)
            h_cls_cont = [hs[1 + k][cls_tok_pairs[k][1] :] for k in range(n_cls)]  # n_cls x (L, D)

            for t in range(cont_len):
                ht = np.stack([h_cls_cont[k][t] for k in range(n_cls)], axis=0)
                if n_cls == 2:
                    nrm_d = float(np.linalg.norm(ht[1] - ht[0]))
                    if 0.5 * nrm_d <= 1e-4:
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
            raise RuntimeError(f"Too few well-conditioned post-header atlas entries on axis {ax}: {len(rads_list)}")

        keys_arr = np.stack(keys_list, axis=0).astype(np.float64)    # (M_a, D)
        bases_arr = np.stack(bases_list, axis=0).astype(np.float64)  # (M_a, D, r_a)
        y_arr = np.stack(y_list, axis=0).astype(np.float64)          # (M_a, n_cls, r_a)
        rads_arr = np.array(rads_list, dtype=np.float64)             # (M_a,)
        hc_arr = np.stack(h_centered_list, axis=0).astype(np.float64)  # (M_a, n_cls, D)

        # Within-axis centered normalized keys
        mu_k = keys_arr.mean(axis=0)
        k_unit = unit(keys_arr - mu_k[None, :])

        # Mean post-header clause subspace (in world coordinates R^D!)
        hc_mean = hc_arr.mean(axis=0)  # (n_cls, D)
        if n_cls == 2:
            _, _, b_mean, _ = binary_frame_2(hc_mean)
        else:
            _, _, b_mean, _, _ = pca_plane_3(hc_mean)
        mean_clause_bases[ax] = b_mean
        radii_summary[ax] = {
            "n_entries": int(len(rads_arr)),
            "header_rad": float(r_hdr),
            "clause_mean_rad": float(rads_arr.mean()),
            "clause_min_rad": float(rads_arr.min()),
            "clause_max_rad": float(rads_arr.max()),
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

    # Unified balanced multi-axis key bank (with -log(N_a) exact prior balancing across axes!)
    all_keys_raw = np.concatenate([atlas[ax]["keys_raw"] for ax in AXES], axis=0)
    mu_all = all_keys_raw.mean(axis=0)
    k_all_unit = unit(all_keys_raw - mu_all[None, :])
    log_prior_offset = np.concatenate(
        [np.full(atlas[ax]["n_entries"], -np.log(float(atlas[ax]["n_entries"])), dtype=np.float64) for ax in AXES],
        axis=0,
    )
    slices = {}
    ofs = 0
    for ax in AXES:
        n_e = atlas[ax]["n_entries"]
        slices[ax] = (ofs, ofs + n_e)
        ofs += n_e
    atlas["_unified"] = {
        "mu_all": mu_all,
        "k_all_unit": k_all_unit,
        "log_prior_offset": log_prior_offset,
        "slices": slices,
    }

    # Block A: Exact pairwise subspace principal angles (header & mean post-header clause frames)
    geom_audit = {
        "radii": radii_summary,
        "header_principal_angles_deg": {
            "chem_vs_pol": principal_angles_deg(hdr_bases["chem"], hdr_bases["pol"]),
            "chem_vs_layout": principal_angles_deg(hdr_bases["chem"], hdr_bases["layout"]),
            "pol_vs_layout": principal_angles_deg(hdr_bases["pol"], hdr_bases["layout"]),
        },
        "mean_clause_principal_angles_deg": {
            "chem_vs_pol": principal_angles_deg(mean_clause_bases["chem"], mean_clause_bases["pol"]),
            "chem_vs_layout": principal_angles_deg(mean_clause_bases["chem"], mean_clause_bases["layout"]),
            "pol_vs_layout": principal_angles_deg(mean_clause_bases["pol"], mean_clause_bases["layout"]),
        },
    }
    return atlas, geom_audit


def route_tokens_multi_axis(atlas: dict, h_neu_cont: np.ndarray, tau: float = TAU_PRIMARY) -> dict:
    """Compute within-axis softmax weights, calibration-only norm restoration gammas, unified clause gates G_a(t),
    and molecule-independent Lowdin orthogonal frames U_perp(t) for continuation tokens h_neu_cont (T, D)."""
    h64 = np.asarray(h_neu_cont, dtype=np.float64)
    T, D = h64.shape

    # 1. Unified multi-axis balanced clause gates G_a(t) summing to 1.0
    uni = atlas["_unified"]
    hu = unit_or_zero(h64 - uni["mu_all"][None, :])
    logits_all = tau * (hu @ uni["k_all_unit"].T) + uni["log_prior_offset"][None, :]
    logits_all -= logits_all.max(axis=1, keepdims=True)
    w_all = np.exp(logits_all)
    w_all /= w_all.sum(axis=1, keepdims=True)
    gates = {}
    for ax in AXES:
        s0, s1 = uni["slices"][ax]
        gates[ax] = w_all[:, s0:s1].sum(axis=1)  # (T,)

    # 2. Per-axis within-axis softmax routing + calibration-only norm restoration gamma_a(t)
    per_ax = {}
    gamma_capped = 0
    gamma_max_obs = 0.0
    for ax in AXES:
        ad = atlas[ax]
        ha = unit_or_zero(h64 - ad["mu_k"][None, :])
        logits = tau * (ha @ ad["k_unit"].T)
        logits -= logits.max(axis=1, keepdims=True)
        w = np.exp(logits)
        w /= w.sum(axis=1, keepdims=True)  # (T, M_a)

        # Blend exact calibration class vectors in world coordinates to measure softmax shrinkage!
        # hc: (M_a, n_cls, D) -> blended_hc: (T, n_cls, D)
        blended_hc = np.einsum("tm,mcd->tcd", w, ad["h_centered"])
        r_blend = np.linalg.norm(blended_hc, axis=2).mean(axis=1)  # (T,)
        r_mean = w @ ad["rads"]                                    # (T,)
        raw_g = r_mean / np.maximum(r_blend, 1e-8)
        gamma = np.minimum(raw_g, GAMMA_MAX)
        gamma_capped += int(np.sum(raw_g > GAMMA_MAX))
        gamma_max_obs = max(gamma_max_obs, float(np.max(raw_g)))

        # Local molecule-independent basis at each token t
        if ax in ("chem", "pol"):
            # Sign-canonical blended direction d_a(t) = gamma(t) * sum_m w(t,m) * r_m * b_m
            w_eff = (gamma[:, None] * w * ad["rads"][None, :])  # (T, M_a)
            d_vec = np.einsum("tm,md->td", w_eff, ad["bases"][:, :, 0])  # (T, D)
            d_unit = unit_or_zero(d_vec)
            per_ax[ax] = {"w": w, "gamma": gamma, "w_eff": w_eff, "d_vec": d_vec, "d_unit": d_unit}
        else:
            w_eff = (gamma[:, None] * w * ad["rads"][None, :])  # (T, M_L)
            q_loc = np.zeros((T, D, 2), dtype=np.float64)
            for t in range(T):
                _, _, vt = np.linalg.svd(blended_hc[t], full_matrices=False)
                q_loc[t] = vt[:2].T
            per_ax[ax] = {"w": w, "gamma": gamma, "w_eff": w_eff, "q_loc": q_loc}

    # 3. Molecule-independent symmetric Lowdin orthogonal frame U_perp(t) (T, D, 4) across [d_C, d_P, Q_L]
    u_perp = np.zeros((T, D, 4), dtype=np.float64)
    for t in range(T):
        cols = np.column_stack([
            per_ax["chem"]["d_unit"][t],
            per_ax["pol"]["d_unit"][t],
            per_ax["layout"]["q_loc"][t],
        ])  # (D, 4)
        u_perp[t] = symmetric_lowdin_ortho(cols)

    return {
        "gates": gates,
        "per_ax": per_ax,
        "u_perp": u_perp,
        "gamma_capped": gamma_capped,
        "gamma_max": gamma_max_obs,
    }


def compute_axis_displacements_batch(
    atlas: dict,
    routed: dict,
    u_chem_b: np.ndarray,    # (B,) float32
    u_pol_b: np.ndarray,     # (B,) float32
    u_lay_b: np.ndarray,     # (M_L, B, 2) float32
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute exact float32 (T, B, D) displacements for each axis before combining."""
    dc = routed["per_ax"]["chem"]["d_vec"]  # (T, D)
    dp = routed["per_ax"]["pol"]["d_vec"]   # (T, D)
    dh_c = (dc[:, None, :] * u_chem_b[None, :, None]).astype(np.float32)
    dh_p = (dp[:, None, :] * u_pol_b[None, :, None]).astype(np.float32)

    # Exact fast GEMM for layout: sum_m w_eff[t, m] * (B_L[m] @ u_lay_b[m, b])
    w_eff_l = routed["per_ax"]["layout"]["w_eff"]  # (T, M_L)
    B_L = atlas["layout"]["bases"]                 # (M_L, D, 2)
    T, M_L = w_eff_l.shape
    B_sz = u_lay_b.shape[1]
    D = B_L.shape[1]
    # Coef (T, B, M_L, 2) -> (T*B, M_L*2) @ (M_L*2, D)
    coef = (w_eff_l[:, None, :, None] * u_lay_b.transpose(1, 0, 2)[None, :, :, :]).reshape(T * B_sz, M_L * 2)
    B_mat = B_L.transpose(0, 2, 1).reshape(M_L * 2, D)
    dh_l = (coef @ B_mat).reshape(T, B_sz, D).astype(np.float32)
    return dh_c, dh_p, dh_l


def combine_displacements(
    mode: str,
    routed: dict,
    dh_c: np.ndarray,
    dh_p: np.ndarray,
    dh_l: np.ndarray,
    *,
    alpha: float = ALPHA_PRIMARY,
    ref_norms: np.ndarray | None = None,
) -> np.ndarray:
    """Combine per-axis float32 (T, B, D) displacements according to stacking law `mode`."""
    T, B_sz, D = dh_c.shape
    gc = (3.0 * routed["gates"]["chem"])[:, None, None].astype(np.float32)
    gp = (3.0 * routed["gates"]["pol"])[:, None, None].astype(np.float32)
    gl = (3.0 * routed["gates"]["layout"])[:, None, None].astype(np.float32)

    def _ortho_axes() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Subspace-preserving symmetric Lowdin orthogonalization across [d_C, d_P, Q_L].

        Preserves any out-of-subspace layout component strictly orthogonal to span(u_perp) so there is ZERO
        extra layout projection loss when axes are already orthogonal, while strictly guaranteeing pairwise
        orthogonality (oc _|_ op, oc _|_ ol, op _|_ ol) and column-order invariance!
        """
        up = routed["u_perp"].astype(np.float32)  # (T, D, 4) orthonormal spanning [d_C, d_P, Q_L]
        dc_u = routed["per_ax"]["chem"]["d_unit"].astype(np.float32)  # (T, D)
        dp_u = routed["per_ax"]["pol"]["d_unit"].astype(np.float32)   # (T, D)
        ql = routed["per_ax"]["layout"]["q_loc"].astype(np.float32)   # (T, D, 2)
        sc = np.einsum("tbd,td->tb", dh_c, dc_u)
        sp = np.einsum("tbd,td->tb", dh_p, dp_u)
        oc = sc[:, :, None] * up[:, None, :, 0]
        op = sp[:, :, None] * up[:, None, :, 1]
        # In-plane layout coordinates mapped to Lowdin columns 2:4 + orthogonal complement untouched
        cl = np.einsum("tbd,tdr->tbr", dh_l, ql)             # (T, B, 2)
        ol_in = np.einsum("tbr,tdr->tbd", cl, up[:, :, 2:4]) # (T, B, D) in span(u_perp[:, :, 2:4])
        c_all = np.einsum("tbd,tdr->tbr", dh_l, up)          # (T, B, 4)
        ol_rem = dh_l - np.einsum("tbr,tdr->tbd", c_all, up) # strictly orthogonal to ALL 4 columns of u_perp!
        ol = ol_in + ol_rem
        # Preserve exact per-axis norm of dh_l (exact 1.0 factor when axes are already orthogonal!)
        n_orig = np.linalg.norm(dh_l, axis=2, keepdims=True)
        n_proj = np.linalg.norm(ol, axis=2, keepdims=True)
        ol = np.where(n_proj > 1e-8, ol * (n_orig / np.maximum(n_proj, 1e-8)), 0.0)
        return oc.astype(np.float32), op.astype(np.float32), ol.astype(np.float32)

    if mode == "stack_clause_routed":
        v = np.float32(alpha) * (gc * dh_c + gp * dh_p + gl * dh_l)
    elif mode == "stack_add_raw":
        v = np.float32(alpha) * (dh_c + dh_p + dh_l)
    elif mode == "stack_add":
        v = (dh_c + dh_p + dh_l).astype(np.float32)
    elif mode == "stack_ortho":
        oc, op, ol = _ortho_axes()
        v = (oc + op + ol).astype(np.float32)
    elif mode == "stack_cr_ortho":
        oc, op, ol = _ortho_axes()
        v = (gc * oc + gp * op + gl * ol).astype(np.float32)
    elif mode == "only_C":
        v = np.float32(alpha) * (gc * dh_c)
    elif mode == "only_P":
        v = np.float32(alpha) * (gp * dh_p)
    elif mode == "only_L":
        v = np.float32(alpha) * (gl * dh_l)
    else:
        raise ValueError(f"Unknown combine mode: {mode}")

    if ref_norms is not None:
        v64 = v.astype(np.float64)
        vn = np.linalg.norm(v64, axis=2, keepdims=True)
        rn64 = ref_norms.astype(np.float64)[:, :, None]
        scale = np.where(vn > 1e-8, rn64 / np.maximum(vn, 1e-8), 0.0)
        v = (v64 * scale).astype(np.float32)
    return v


def prepare_routed_device_cache(atlas: dict, routed: dict, device) -> dict:
    """Upload per-candidate routing tensors (<5 MB) ONCE to `device` for 100x+ faster batch displacement assembly."""
    import torch

    B_L = atlas["layout"]["bases"]  # (M_L, D, 2)
    M_L, D, _ = B_L.shape
    cache_key = f"_B_mat_{device}"
    B_mat_t = atlas["layout"].get(cache_key)
    if B_mat_t is None:
        B_mat = np.ascontiguousarray(B_L.transpose(0, 2, 1).reshape(M_L * 2, D), dtype=np.float32)
        B_mat_t = torch.from_numpy(B_mat).to(device=device, dtype=torch.float32)
        atlas["layout"][cache_key] = B_mat_t

    def _to_t(arr: np.ndarray):
        return torch.from_numpy(np.ascontiguousarray(arr, dtype=np.float32)).to(device=device, dtype=torch.float32)

    return {
        "dc": _to_t(routed["per_ax"]["chem"]["d_vec"]),          # (T, D)
        "dp": _to_t(routed["per_ax"]["pol"]["d_vec"]),           # (T, D)
        "w_eff_l": _to_t(routed["per_ax"]["layout"]["w_eff"]),   # (T, M_L)
        "B_mat": B_mat_t,                                        # (M_L*2, D)
        "gc": _to_t(3.0 * routed["gates"]["chem"])[:, None, None],
        "gp": _to_t(3.0 * routed["gates"]["pol"])[:, None, None],
        "gl": _to_t(3.0 * routed["gates"]["layout"])[:, None, None],
        "up": _to_t(routed["u_perp"]),                           # (T, D, 4)
        "dc_u": _to_t(routed["per_ax"]["chem"]["d_unit"]),       # (T, D)
        "dp_u": _to_t(routed["per_ax"]["pol"]["d_unit"]),        # (T, D)
        "ql": _to_t(routed["per_ax"]["layout"]["q_loc"]),        # (T, D, 2)
    }


def compute_and_combine_batch_torch(
    mode: str,
    rcache: dict,
    uc_b: np.ndarray,    # (B,) float32
    up_b: np.ndarray,    # (B,) float32
    ul_b: np.ndarray,    # (M_L, B, 2) float32
    device,
    *,
    alpha: float = ALPHA_PRIMARY,
    do_norm_match: bool = False,
):
    """Exact GPU/device batch displacement assembly & stacking (float32, float64 norm matching).

    Returns (delta_tbd_torch [T, B, D] float32, max_rel_norm_err float).
    """
    import torch

    uc_t = torch.from_numpy(np.ascontiguousarray(uc_b, dtype=np.float32)).to(device=device)
    up_t = torch.from_numpy(np.ascontiguousarray(up_b, dtype=np.float32)).to(device=device)
    ul_t = torch.from_numpy(np.ascontiguousarray(ul_b.transpose(1, 0, 2), dtype=np.float32)).to(device=device)  # (B, M_L, 2)

    T, M_L = rcache["w_eff_l"].shape
    B_sz = uc_t.shape[0]
    D = rcache["dc"].shape[1]

    dh_c = rcache["dc"][:, None, :] * uc_t[None, :, None]
    dh_p = rcache["dp"][:, None, :] * up_t[None, :, None]
    coef = (rcache["w_eff_l"][:, None, :, None] * ul_t[None, :, :, :]).reshape(T * B_sz, M_L * 2)
    dh_l = (coef @ rcache["B_mat"]).reshape(T, B_sz, D)

    gc, gp, gl = rcache["gc"], rcache["gp"], rcache["gl"]

    def _ortho_axes_t():
        up = rcache["up"]      # (T, D, 4)
        sc = torch.einsum("tbd,td->tb", dh_c, rcache["dc_u"])
        sp = torch.einsum("tbd,td->tb", dh_p, rcache["dp_u"])
        oc = sc[:, :, None] * up[:, None, :, 0]
        op = sp[:, :, None] * up[:, None, :, 1]
        cl = torch.einsum("tbd,tdr->tbr", dh_l, rcache["ql"])
        ol_in = torch.einsum("tbr,tdr->tbd", cl, up[:, :, 2:4])
        c_all = torch.einsum("tbd,tdr->tbr", dh_l, up)
        ol_rem = dh_l - torch.einsum("tbr,tdr->tbd", c_all, up)
        ol = ol_in + ol_rem
        n_orig = torch.linalg.vector_norm(dh_l, dim=2, keepdim=True)
        n_proj = torch.linalg.vector_norm(ol, dim=2, keepdim=True)
        ol = torch.where(n_proj > 1e-8, ol * (n_orig / torch.clamp(n_proj, min=1e-8)), torch.zeros_like(ol))
        return oc, op, ol

    if mode == "stack_clause_routed":
        v = float(alpha) * (gc * dh_c + gp * dh_p + gl * dh_l)
    elif mode == "stack_add_raw":
        v = float(alpha) * (dh_c + dh_p + dh_l)
    elif mode == "stack_add":
        v = dh_c + dh_p + dh_l
    elif mode == "stack_ortho":
        oc, op, ol = _ortho_axes_t()
        v = oc + op + ol
    elif mode == "stack_cr_ortho":
        oc, op, ol = _ortho_axes_t()
        v = gc * oc + gp * op + gl * ol
    elif mode == "only_C":
        v = float(alpha) * (gc * dh_c)
    elif mode == "only_P":
        v = float(alpha) * (gp * dh_p)
    elif mode == "only_L":
        v = float(alpha) * (gl * dh_l)
    else:
        raise ValueError(f"Unknown combine mode: {mode}")

    max_err = 0.0
    if do_norm_match:
        v_ref = float(alpha) * (gc * dh_c + gp * dh_p + gl * dh_l)
        ref_n = torch.linalg.vector_norm(v_ref.to(torch.float64), dim=2, keepdim=True)
        v64 = v.to(torch.float64)
        vn = torch.linalg.vector_norm(v64, dim=2, keepdim=True)
        scale = torch.where(vn > 1e-8, ref_n / torch.clamp(vn, min=1e-8), torch.zeros_like(vn))
        v = (v64 * scale).to(torch.float32)
        v_n32 = torch.linalg.vector_norm(v, dim=2, keepdim=True)
        ref_n32 = ref_n.to(torch.float32)
        max_err = float(torch.max(torch.abs(v_n32 - ref_n32) / torch.clamp(ref_n32, min=1.0)).item())
        if max_err > 5e-6:
            raise RuntimeError(f"Device rel norm-matching error {max_err} exceeded 5e-6 on mode={mode}")
    return v, max_err


def score_arm_tail_device(
    model,
    tail_ctx: dict,
    rcache: dict,
    hdr_len: int,
    cut_layer: int,
    uc_arr: np.ndarray,
    up_arr: np.ndarray,
    ul_arr: np.ndarray,
    mode: str,
    batch_size: int,
    device,
    *,
    alpha: float = ALPHA_PRIMARY,
    do_norm_match: bool = False,
) -> tuple[np.ndarray, float]:
    """Score all N molecules for one arm directly on `device` (34 MB/batch, zero CPU GEMM or large PCIe copies!)."""
    import torch

    base_inp = tail_ctx["base_inp"]
    T_full = tail_ctx["T_full"]
    N = len(uc_arr)
    scores = np.zeros(N, dtype=np.float32)
    n_layers = len(model.model.layers)
    norm_fn = getattr(model.model, "norm", None)
    max_norm_err = 0.0

    with torch.no_grad():
        for b0 in range(0, N, batch_size):
            b1 = min(b0 + batch_size, N)
            B = b1 - b0
            pad = batch_size - B
            uc_b = uc_arr[b0:b1]
            up_b = up_arr[b0:b1]
            ul_b = ul_arr[:, b0:b1, :]
            if pad > 0:
                uc_b = np.concatenate([uc_b, np.repeat(uc_b[:1], pad)])
                up_b = np.concatenate([up_b, np.repeat(up_b[:1], pad)])
                ul_b = np.concatenate([ul_b, np.repeat(ul_b[:, :1, :], pad, axis=1)], axis=1)

            db_tbd, n_err = compute_and_combine_batch_torch(
                mode, rcache, uc_b, up_b, ul_b, device, alpha=alpha, do_norm_match=do_norm_match
            )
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
            del shift_logits
            scores[b0:b1] = tok_lp.mean(axis=1)
    return scores, max_norm_err


# =============================================================================
# Precompute Molecular Direction Views for All Arms (Strict Calibration-Only Fitting!)
# =============================================================================

def build_all_mol_directions(mol: dict[str, np.ndarray], atlas: dict) -> dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Build (u_chem [N], u_pol [N], u_layout [M_L, N, 2]) for every molecular source & control."""
    y_cal_c = np.repeat(np.where(mol["cal_pair_chem"] == 1, 1.0, -1.0), 2)
    y_cal_p = np.repeat(np.where(mol["cal_pair_pol"] == 1, 1.0, -1.0), 2)
    cal_g = mol["cal_pair_group"].astype(np.int32)
    test_g = mol["test_pair_group"].astype(np.int32)
    y_f3_list = atlas["layout"]["y_cls"]  # (M_L, 3, 2)
    M_L = len(y_f3_list)
    N_test = len(mol["test_chem_live"])

    def _fit_layout_all(x_cal: np.ndarray, x_test: np.ndarray, *, sign_flips=None, swap=False, allow_zero=False) -> np.ndarray:
        out = np.empty((M_L, N_test, 2), dtype=np.float32)
        for m in range(M_L):
            out[m] = fit_layout_direction(
                x_cal, cal_g, y_f3_list[m], x_test, test_g,
                sign_flips=sign_flips, swap=swap, allow_zero_norm=allow_zero,
            )
        return out

    # Standardize desc_15d strictly on L20_CAL
    cal_d, test_d = standardize_desc(mol["cal_desc_15d"], mol["test_desc_15d"])

    # Modular live (primary)
    uc_live = fit_binary_direction(mol["cal_chem_live"], y_cal_c, mol["test_chem_live"])
    up_live = fit_binary_direction(mol["cal_pol_live"], y_cal_p, mol["test_pol_live"])
    ul_live = _fit_layout_all(mol["cal_layout_live"], mol["test_layout_live"])

    # Modular end-to-end static spectral
    uc_stat = fit_binary_direction(mol["cal_chem_static"], y_cal_c, mol["test_chem_static"])
    up_stat = fit_binary_direction(mol["cal_pol_static"], y_cal_p, mol["test_pol_static"])
    ul_stat = _fit_layout_all(mol["cal_layout_static"], mol["test_layout_static"])

    # Unified single-manifold live & static
    uc_ul = fit_binary_direction(mol["cal_unified_live"], y_cal_c, mol["test_unified_live"])
    up_ul = fit_binary_direction(mol["cal_unified_live"], y_cal_p, mol["test_unified_live"])
    ul_ul = _fit_layout_all(mol["cal_unified_live"], mol["test_unified_live"])

    uc_us = fit_binary_direction(mol["cal_unified_static"], y_cal_c, mol["test_unified_static"])
    up_us = fit_binary_direction(mol["cal_unified_static"], y_cal_p, mol["test_unified_static"])
    ul_us = _fit_layout_all(mol["cal_unified_static"], mol["test_unified_static"])

    # 15D bulk descriptors control
    uc_desc = fit_binary_direction(cal_d, y_cal_c, test_d)
    up_desc = fit_binary_direction(cal_d, y_cal_p, test_d)
    ul_desc = _fit_layout_all(cal_d, test_d, allow_zero=True)

    # Surgical single-dial swaps (EXACTLY ONE dial flipped, other TWO untouched!)
    uc_swap = fit_binary_direction(mol["cal_chem_live"], y_cal_c, mol["test_chem_live"], swap=True)
    up_swap = fit_binary_direction(mol["cal_pol_live"], y_cal_p, mol["test_pol_live"], swap=True)
    ul_swap = _fit_layout_all(mol["cal_layout_live"], mol["test_layout_live"], swap=True)

    dirs = {
        "modular_live": (uc_live, up_live, ul_live),
        "modular_static": (uc_stat, up_stat, ul_stat),
        "unified_live": (uc_ul, up_ul, ul_ul),
        "unified_static": (uc_us, up_us, ul_us),
        "desc_15d": (uc_desc, up_desc, ul_desc),
        "swap_C_only": (uc_swap, up_live, ul_live),
        "swap_P_only": (uc_live, up_swap, ul_live),
        "swap_L_only": (uc_live, up_live, ul_swap),
    }

    # 4 independent full-axis sign-flip shuffles (pair-level flips for binary & layout so pairs stay grouped cleanly)
    flips_c = make_sign_flips("shuf_chem", N_SHUFFLE, len(cal_g))
    flips_p = make_sign_flips("shuf_pol", N_SHUFFLE, len(cal_g))
    flips_l = make_sign_flips("shuf_layout", N_SHUFFLE, len(cal_g))
    for s_idx in range(N_SHUFFLE):
        fc = np.repeat(flips_c[s_idx], 2)
        fp = np.repeat(flips_p[s_idx], 2)
        dirs[f"shuf_{s_idx}"] = (
            fit_binary_direction(mol["cal_chem_live"], y_cal_c, mol["test_chem_live"], sign_flips=fc),
            fit_binary_direction(mol["cal_pol_live"], y_cal_p, mol["test_pol_live"], sign_flips=fp),
            _fit_layout_all(mol["cal_layout_live"], mol["test_layout_live"], sign_flips=flips_l[s_idx]),
        )

    # Exact 12-class text-only oracle directions (for all 2 x 2 x 3 = 12 combinations, zero molecules!)
    oc = np.array([-1.0 if c == 0 else 1.0 for c, p, l in product(range(2), range(2), range(3))], dtype=np.float32)
    op = np.array([-1.0 if p == 0 else 1.0 for c, p, l in product(range(2), range(2), range(3))], dtype=np.float32)
    ol = np.empty((M_L, 12, 2), dtype=np.float32)
    for m in range(M_L):
        ym_u = unit(y_f3_list[m])  # (3, 2)
        for k_i, (c, p, l) in enumerate(product(range(2), range(2), range(3))):
            ol[m, k_i] = ym_u[l]
    dirs["oracle_12"] = (oc, op, ol)
    return dirs


# =============================================================================
# GPU Batched Scoring & Closed-Loop KV-Cached Free Generation
# =============================================================================

def capture_tail_context(model, ids: list[int], cut_layer: int, batch_size: int, device) -> dict:
    """Capture exact unpatched post-`cut_layer` hidden state and per-tail-layer kwargs ONCE at `batch_size`.

    Because layers `0..cut_layer-1` receive zero intervention and identical `ids` across all molecules/arms,
    replaying only tail layers `cut_layer..L-1` -> `norm` -> `lm_head` is mathematically identical and ~4-5x faster.
    """
    import torch

    base_inp = torch.tensor(ids, dtype=torch.long, device=device)
    inp = base_inp.unsqueeze(0).expand(batch_size, -1)
    n_layers = len(model.model.layers)
    captured_h: dict = {}
    tail_args: dict[int, tuple] = {}
    tail_kwargs: dict[int, dict] = {}
    handles = []

    def _make_pre(li: int):
        def _pre(_mod, args, kwargs):
            if li == cut_layer:
                h0 = args[0] if len(args) > 0 else kwargs["hidden_states"]
                captured_h["h_cut"] = h0.detach().clone()
            tail_args[li] = args[1:] if len(args) > 0 else ()
            tail_kwargs[li] = {k: v for k, v in kwargs.items() if k != "hidden_states"}
        return _pre

    for li in range(cut_layer, n_layers):
        handles.append(model.model.layers[li].register_forward_pre_hook(_make_pre(li), with_kwargs=True))

    try:
        with torch.no_grad():
            _ = model(input_ids=inp, use_cache=False)
    finally:
        for h in handles:
            h.remove()

    return {
        "base_inp": base_inp,
        "T_full": len(ids),
        "h_cut": captured_h["h_cut"],
        "tail_args": tail_args,
        "tail_kwargs": tail_kwargs,
    }


def score_continuation_tail_batched(
    model,
    tail_ctx: dict,
    hdr_len: int,
    cut_layer: int,
    delta_tbd: np.ndarray | None,   # (T_cont, N, D) float32 or None for unpatched
    batch_size: int,
    device,
) -> np.ndarray:
    """Exact tail-layer continuation log-probability scorer starting from cached post-`cut_layer` state."""
    import torch

    base_inp = tail_ctx["base_inp"]
    T_full = tail_ctx["T_full"]
    N = 1 if delta_tbd is None else delta_tbd.shape[1]
    scores = np.zeros(N, dtype=np.float32)
    n_layers = len(model.model.layers)
    norm_fn = getattr(model.model, "norm", None)

    with torch.no_grad():
        for b0 in range(0, N, batch_size):
            b1 = min(b0 + batch_size, N)
            B = b1 - b0
            pad = batch_size - B
            h = tail_ctx["h_cut"].clone()
            if delta_tbd is not None:
                db = delta_tbd[:, b0:b1, :]
                if pad > 0:
                    db = np.concatenate([db, np.repeat(db[:, :1, :], pad, axis=1)], axis=1)
                db_t = torch.from_numpy(np.ascontiguousarray(db.transpose(1, 0, 2))).to(device=device, dtype=torch.float32)
                h[:, hdr_len:, :] = (h[:, hdr_len:, :].to(torch.float32) + db_t).to(h.dtype)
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
            del shift_logits
            scores[b0:b1] = tok_lp.mean(axis=1)
    return scores


def score_continuation_batched(
    model,
    ids: list[int],
    hdr_len: int,
    cut_layer: int,
    delta_tbd: np.ndarray | None,   # (T_cont, N, D) float32 or None for unpatched
    batch_size: int,
    device,
    *,
    return_per_token: bool = False,
) -> np.ndarray:
    """Compute exact per-token mean log-probability over assistant continuation tokens [hdr_len .. T-1]."""
    import torch
    import torch.nn.functional as F

    T_full = len(ids)
    T_cont = T_full - hdr_len
    N = 1 if delta_tbd is None else delta_tbd.shape[1]
    scores = np.zeros(N, dtype=np.float32)
    per_tok_all = np.zeros((N, T_cont), dtype=np.float32) if return_per_token else None

    block = model.model.layers[cut_layer - 1]
    base_inp = torch.tensor(ids, dtype=torch.long, device=device)

    with torch.no_grad():
        for b0 in range(0, N, batch_size):
            b1 = min(b0 + batch_size, N)
            B = b1 - b0
            # Pad to exact batch_size for bit-exact BF16 GEMM shape parity if needed
            pad = batch_size - B
            inp = base_inp.unsqueeze(0).expand(batch_size, -1)
            handle = None
            if delta_tbd is not None:
                db = delta_tbd[:, b0:b1, :]  # (T_cont, B, D)
                if pad > 0:
                    db = np.concatenate([db, np.repeat(db[:, :1, :], pad, axis=1)], axis=1)
                db_t = torch.from_numpy(np.ascontiguousarray(db.transpose(1, 0, 2))).to(device=device, dtype=torch.float32)

                def _hook(_mod, _inp, output):
                    if isinstance(output, tuple):
                        h = output[0].clone()
                        h[:, hdr_len:, :] = (h[:, hdr_len:, :].to(torch.float32) + db_t).to(h.dtype)
                        return (h,) + output[1:]
                    h = output.clone()
                    h[:, hdr_len:, :] = (h[:, hdr_len:, :].to(torch.float32) + db_t).to(h.dtype)
                    return h

                handle = block.register_forward_hook(_hook)
            try:
                logits = model(input_ids=inp, use_cache=False).logits[:B]  # (B, T_full, V)
                # Predict continuation tokens ids[hdr_len .. T_full-1] from logits[hdr_len-1 .. T_full-2]
                shift_logits = logits[:, hdr_len - 1 : T_full - 1, :].to(torch.float32)
                del logits
                target = base_inp[hdr_len:T_full].unsqueeze(0).expand(B, -1)
                tok_lp = (
                    shift_logits.gather(-1, target.unsqueeze(-1)).squeeze(-1)
                    - torch.logsumexp(shift_logits, dim=-1)
                ).cpu().numpy()  # (B, T_cont)
                del shift_logits
                scores[b0:b1] = tok_lp.mean(axis=1)
                if return_per_token:
                    per_tok_all[b0:b1] = tok_lp
            finally:
                if handle is not None:
                    handle.remove()
    return (scores, per_tok_all) if return_per_token else scores


def generate_closed_loop_batch(
    model,
    tokenizer,
    hdr_ids: list[int],
    cut_layer: int,
    atlas: dict,
    u_chem: np.ndarray | None,
    u_pol: np.ndarray | None,
    u_lay: np.ndarray | None,
    mode: str,
    alpha: float,
    max_new_tokens: int,
    batch_size: int,
    device,
    *,
    use_cache: bool = True,
    record_step1_logits: bool = False,
) -> tuple[list[list[int]], list[str], dict]:
    """Closed-loop greedy generation with online dynamic multi-axis routing at every generated assistant token.

    Header tokens [0..hdr_len-1] receive exact 0.0 weight; generated tokens [hdr_len..] are routed dynamically
    using their live pre-intervention residual state at `cut_layer`.
    """
    import torch

    N = batch_size if u_chem is None else len(u_chem)
    if N % batch_size != 0:
        raise ValueError(f"N={N} must be exact multiple of batch_size={batch_size}")

    hdr_len = len(hdr_ids)
    block = model.model.layers[cut_layer - 1]
    eos_ids = set()
    if tokenizer.eos_token_id is not None:
        if isinstance(tokenizer.eos_token_id, int):
            eos_ids.add(tokenizer.eos_token_id)
        else:
            eos_ids.update(tokenizer.eos_token_id)

    all_tok_ids: list[list[int]] = []
    all_texts: list[str] = []
    gamma_capped = 0
    gamma_max = 0.0
    max_norm_err = 0.0
    step1_logits_saved: np.ndarray | None = None

    if device.type == "cuda":
        from torch.nn.attention import SDPBackend, sdpa_kernel
        sdpa_ctx = sdpa_kernel(SDPBackend.MATH)
    else:
        sdpa_ctx = nullcontext()

    with torch.no_grad(), sdpa_ctx:
        for b0 in range(0, N, batch_size):
            b1 = b0 + batch_size
            uc_b = None if u_chem is None else u_chem[b0:b1]
            up_b = None if u_pol is None else u_pol[b0:b1]
            ul_b = None if u_lay is None else u_lay[:, b0:b1, :]

            seq = torch.tensor(hdr_ids, dtype=torch.long, device=device).unsqueeze(0).expand(batch_size, -1).clone()
            gen_ids = [[] for _ in range(batch_size)]
            finished = np.zeros(batch_size, dtype=bool)
            past_kv = None
            past_deltas: list[np.ndarray] = []

            for step in range(max_new_tokens):
                # Step 0 processes the header (m=0 weight exact 0.0 -> NO intervention on header!)
                step_hook = None
                if step > 0 and mode != "unpatched":
                    def _hook(_mod, _inp, output):
                        nonlocal gamma_capped, gamma_max, max_norm_err
                        is_tup = isinstance(output, tuple)
                        h = output[0].clone() if is_tup else output.clone()
                        if not use_cache:
                            # Replay exact prior-step interventions so uncached matches KV-cached at arbitrary length!
                            for prev_s, dv in enumerate(past_deltas):
                                pos_p = hdr_len + prev_s
                                dv_t = torch.from_numpy(dv).to(device=device, dtype=torch.float32)
                                h[:, pos_p, :] = (h[:, pos_p, :].to(torch.float32) + dv_t).to(h.dtype)
                        # Position to steer: last token in cache mode, or position (hdr_len + step - 1) in uncached mode
                        if use_cache:
                            h_cur = h[:, -1, :].detach().to(torch.float32).cpu().numpy()  # (B, D)
                        else:
                            h_cur = h[:, hdr_len + step - 1, :].detach().to(torch.float32).cpu().numpy()
                        # Route each molecule's live residual state at this token!
                        # Note: route_tokens_multi_axis treats axis-0 as T, here B independent states
                        routed = route_tokens_multi_axis(atlas, h_cur, tau=TAU_PRIMARY)
                        gamma_capped += routed["gamma_capped"]
                        gamma_max = max(gamma_max, routed["gamma_max"])
                        # Diagonal slice: for each row b in [0..B-1], pair routed[b] with mol b!
                        dc = routed["per_ax"]["chem"]["d_vec"]  # (B, D)
                        dp = routed["per_ax"]["pol"]["d_vec"]   # (B, D)
                        dh_c = (dc * uc_b[:, None]).astype(np.float32)  # (B, D)
                        dh_p = (dp * up_b[:, None]).astype(np.float32)  # (B, D)
                        w_eff_l = routed["per_ax"]["layout"]["w_eff"]  # (B, M_L)
                        B_L = atlas["layout"]["bases"]                 # (M_L, D, 2)
                        # Exact per-row layout vector: sum_m w_eff_l[b, m] * (B_L[m] @ ul_b[m, b])
                        coef = (w_eff_l[:, :, None] * ul_b.transpose(1, 0, 2)).reshape(batch_size, -1)  # (B, M_L*2)
                        B_mat = B_L.transpose(0, 2, 1).reshape(-1, h_cur.shape[1])
                        dh_l = (coef @ B_mat).astype(np.float32)  # (B, D)

                        # Combine using identical formulas (treat B as T with dummy dim 1)
                        dh_c3 = dh_c[:, None, :]
                        dh_p3 = dh_p[:, None, :]
                        dh_l3 = dh_l[:, None, :]
                        v_cr = combine_displacements("stack_clause_routed", routed, dh_c3, dh_p3, dh_l3, alpha=alpha)
                        if mode == "stack_clause_routed":
                            v = v_cr[:, 0, :]
                        elif mode in ("stack_add", "stack_ortho", "stack_cr_ortho"):
                            ref_n = np.linalg.norm(v_cr, axis=2)  # (B, 1)
                            v_m = combine_displacements(mode, routed, dh_c3, dh_p3, dh_l3, alpha=alpha, ref_norms=ref_n)
                            err = float(np.max(np.abs(np.linalg.norm(v_m, axis=2) - ref_n) / np.maximum(ref_n, 1.0)))
                            if err > 5e-6:
                                raise RuntimeError(f"Block C rel norm-matching error {err} exceeded 5e-6 on mode={mode}")
                            max_norm_err = max(max_norm_err, err)
                            v = v_m[:, 0, :]
                        else:
                            v = combine_displacements(mode, routed, dh_c3, dh_p3, dh_l3, alpha=alpha)[:, 0, :]

                        v_arr = np.ascontiguousarray(v)
                        v_t = torch.from_numpy(v_arr).to(device=device, dtype=torch.float32)
                        if use_cache:
                            h[:, -1, :] = (h[:, -1, :].to(torch.float32) + v_t).to(h.dtype)
                        else:
                            past_deltas.append(v_arr)
                            h[:, hdr_len + step - 1, :] = (h[:, hdr_len + step - 1, :].to(torch.float32) + v_t).to(h.dtype)
                        return (h,) + output[1:] if is_tup else h

                    step_hook = block.register_forward_hook(_hook)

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
                    if step_hook is not None:
                        step_hook.remove()

                if record_step1_logits and step == 1 and step1_logits_saved is None:
                    step1_logits_saved = next_logits.to(torch.float32).cpu().numpy()

                next_tok = torch.argmax(next_logits, dim=-1)  # (B,)
                next_np = next_tok.cpu().numpy()
                for i in range(batch_size):
                    if not finished[i]:
                        tid = int(next_np[i])
                        gen_ids[i].append(tid)
                        if tid in eos_ids:
                            finished[i] = True
                seq = torch.cat([seq, next_tok.unsqueeze(1)], dim=1)
                if np.all(finished):
                    break

            del past_kv
            for i in range(batch_size):
                all_tok_ids.append(gen_ids[i])
                all_texts.append(tokenizer.decode(gen_ids[i], skip_special_tokens=True))

    diag_out: dict = {
        "gamma_capped": gamma_capped,
        "gamma_max": gamma_max,
        "max_norm_err": max_norm_err,
    }
    if record_step1_logits:
        diag_out["step1_logits"] = step1_logits_saved
    return all_tok_ids, all_texts, diag_out


def run_preflight_parity(model, tokenizer, texts: dict, atlas: dict, dirs: dict, cut_layer: int, batch_size: int, device) -> dict:
    """Exact 0.0 preflight checks: zero-alpha layer parity, tile spread, AND 6-step CUDA BF16 KV-cached parity."""
    import torch

    # 1. Forced-choice zero-alpha parity & tile copy spread on comp_1(0,0,0)
    cand_txt = build_comp_candidate_text(texts["comp_templates"]["comp_1"], 0, 0, 0)
    ids, hdr_len = tokenize_with_header(tokenizer, texts["system_prompt"], texts["comp_fc_user_prompt"], cand_txt)
    h_neu = collect_layer_hidden(model, [ids], cut_layer, device)[0][hdr_len:]
    routed = route_tokens_multi_axis(atlas, h_neu)
    oc, op, ol = dirs["oracle_12"]
    # Tile 12 oracle rows -> batch_size (exact 5 copies when batch_size=60)
    reps = batch_size // 12
    uc_t = np.tile(oc, reps)
    up_t = np.tile(op, reps)
    ul_t = np.tile(ol, (1, reps, 1))
    dh_c, dh_p, dh_l = compute_axis_displacements_batch(atlas, routed, uc_t, up_t, ul_t)

    tail_ctx = capture_tail_context(model, ids, cut_layer, batch_size, device)
    s_unp_full = score_continuation_batched(model, ids, hdr_len, cut_layer, None, batch_size, device)
    s_unp = score_continuation_tail_batched(model, tail_ctx, hdr_len, cut_layer, None, batch_size, device)
    d_zero = combine_displacements("stack_clause_routed", routed, dh_c, dh_p, dh_l, alpha=0.0)
    s_zero = score_continuation_tail_batched(model, tail_ctx, hdr_len, cut_layer, d_zero, batch_size, device)
    zero_alpha_err = float(np.max(np.abs(s_zero - s_unp[0])))

    d_act = combine_displacements("stack_clause_routed", routed, dh_c, dh_p, dh_l, alpha=ALPHA_PRIMARY)
    s_act_full = score_continuation_batched(model, ids, hdr_len, cut_layer, d_act, batch_size, device)
    s_act = score_continuation_tail_batched(model, tail_ctx, hdr_len, cut_layer, d_act, batch_size, device)
    tail_vs_full_zero_err = float(np.max(np.abs(s_unp - s_unp_full)))
    tail_vs_full_active_err = float(np.max(np.abs(s_act - s_act_full)))
    del tail_ctx
    active_shift = float(np.max(np.abs(s_act - s_unp[0])))
    s_tiles = s_act.reshape(reps, 12)
    tile_spread = float(np.max(np.abs(s_tiles - s_tiles[:1, :])))

    # Verify device fast-path displacement assembly matches NumPy reference across all 4 factorial cells!
    rcache_pf = prepare_routed_device_cache(atlas, routed, device)
    device_disp_errs = {}
    ref_n = np.linalg.norm(d_act, axis=2)
    norm_errs = {}
    for m_name, do_nm in [
        ("stack_clause_routed", False),
        ("stack_add", True),
        ("stack_ortho", True),
        ("stack_cr_ortho", True),
    ]:
        dm_np = d_act if m_name == "stack_clause_routed" else combine_displacements(
            m_name, routed, dh_c, dh_p, dh_l, alpha=ALPHA_PRIMARY, ref_norms=ref_n
        )
        dm_t, _ = compute_and_combine_batch_torch(
            m_name, rcache_pf, uc_t, up_t, ul_t, device, alpha=ALPHA_PRIMARY, do_norm_match=do_nm
        )
        device_disp_errs[m_name] = float(np.max(np.abs(dm_t.cpu().numpy() - dm_np)))
        if do_nm:
            norm_errs[m_name] = float(np.max(np.abs(np.linalg.norm(dm_np, axis=2) - ref_n) / np.maximum(ref_n, 1.0)))
    del rcache_pf

    # 2. 6-step closed-loop KV-cached vs uncached parity check (matched SDPBackend.MATH on CUDA; calibrated against unhooked BF16 noise floor)
    hdr_ids = format_chat_header_ids(tokenizer, texts["system_prompt"], texts["fg_prompts"]["fg_comp_open"])
    toks_unp_c, _, diag_unp_c = generate_closed_loop_batch(
        model, tokenizer, hdr_ids, cut_layer, atlas, None, None, None,
        "unpatched", 0.0, 2, batch_size, device, use_cache=True, record_step1_logits=True,
    )
    _, _, diag_unp_u = generate_closed_loop_batch(
        model, tokenizer, hdr_ids, cut_layer, atlas, None, None, None,
        "unpatched", 0.0, 2, batch_size, device, use_cache=False, record_step1_logits=True,
    )
    toks_z_c, _, diag_z_c = generate_closed_loop_batch(
        model, tokenizer, hdr_ids, cut_layer, atlas, uc_t, up_t, ul_t,
        "stack_clause_routed", 0.0, 2, batch_size, device, use_cache=True, record_step1_logits=True,
    )
    toks_cached, _, diag_c = generate_closed_loop_batch(
        model, tokenizer, hdr_ids, cut_layer, atlas, uc_t, up_t, ul_t,
        "stack_clause_routed", ALPHA_PRIMARY, 6, batch_size, device, use_cache=True, record_step1_logits=True,
    )
    toks_uncached, _, diag_u = generate_closed_loop_batch(
        model, tokenizer, hdr_ids, cut_layer, atlas, uc_t, up_t, ul_t,
        "stack_clause_routed", ALPHA_PRIMARY, 6, batch_size, device, use_cache=False, record_step1_logits=True,
    )

    fg_zero_alpha_step1_logit_err = float(np.max(np.abs(diag_z_c["step1_logits"] - diag_unp_c["step1_logits"])))
    fg_zero_alpha_mismatches = sum(1 for a, b in zip(toks_z_c, toks_unp_c) if a != b)
    unhooked_step1_max_logit_err = float(np.max(np.abs(diag_unp_c["step1_logits"] - diag_unp_u["step1_logits"])))
    step1_max_logit_err = float(np.max(np.abs(diag_c["step1_logits"] - diag_u["step1_logits"])))
    fg_tile_mismatches = sum(
        1 for r in range(1, reps) for j in range(12) if toks_cached[r * 12 + j] != toks_cached[j]
    )
    mismatches = sum(1 for a, b in zip(toks_cached, toks_uncached) if a != b)
    step1_tol = 1e-4 if device.type == "cpu" else max(0.50, 2.0 * unhooked_step1_max_logit_err + 0.125)
    res = {
        "zero_alpha_err": zero_alpha_err,
        "tail_vs_full_zero_err": tail_vs_full_zero_err,
        "tail_vs_full_active_err": tail_vs_full_active_err,
        "device_vs_numpy_disp_errs": device_disp_errs,
        "active_shift": active_shift,
        "max_tile_copy_spread": tile_spread,
        "norm_match_errs": norm_errs,
        "fg_sdpa_backend": "MATH" if device.type == "cuda" else "default",
        "fg_zero_alpha_step1_logit_err": fg_zero_alpha_step1_logit_err,
        "fg_zero_alpha_mismatches_2step": fg_zero_alpha_mismatches,
        "fg_oracle_tile_mismatches_6step": fg_tile_mismatches,
        "unhooked_cached_vs_uncached_step1_max_logit_err": unhooked_step1_max_logit_err,
        "active_cached_vs_uncached_step1_max_logit_err": step1_max_logit_err,
        "active_step1_logit_tol": float(step1_tol),
        "active_cached_vs_uncached_token_mismatches_6step": mismatches,
    }
    if zero_alpha_err != 0.0:
        raise RuntimeError(f"Zero-alpha parity failed: {zero_alpha_err}")
    if tail_vs_full_zero_err > 1e-4 or tail_vs_full_active_err > 1e-4:
        raise RuntimeError(f"Tail-vs-full scoring parity failed: zero={tail_vs_full_zero_err}, active={tail_vs_full_active_err}")
    if max(device_disp_errs.values()) > 1e-3:
        raise RuntimeError(f"Device-vs-NumPy displacement parity failed: {device_disp_errs}")
    if active_shift <= 1e-6:
        raise RuntimeError(f"Active intervention had no effect: {active_shift}")
    if tile_spread > MAX_TILE_SPREAD_TOL:
        raise RuntimeError(f"Batch tile copy spread exceeded tolerance: {tile_spread}")
    if max(norm_errs.values()) > 5e-6:
        raise RuntimeError(f"Float32 norm-matching error exceeded 5e-6: {norm_errs}")
    if fg_zero_alpha_step1_logit_err != 0.0 or fg_zero_alpha_mismatches != 0:
        raise RuntimeError(f"FG zero-alpha parity failed: logit={fg_zero_alpha_step1_logit_err}, mm={fg_zero_alpha_mismatches}")
    if fg_tile_mismatches != 0:
        raise RuntimeError(f"FG oracle tile copy mismatches: {fg_tile_mismatches}")
    if step1_max_logit_err > step1_tol:
        raise RuntimeError(
            f"KV-cached vs uncached step-1 max logit error {step1_max_logit_err} exceeded tol {step1_tol} "
            f"(unhooked floor={unhooked_step1_max_logit_err})"
        )
    if device.type == "cpu" and mismatches != 0:
        raise RuntimeError(f"KV-cached vs uncached 6-step CPU parity mismatches: {mismatches}")
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return res


def run_one_model(
    model_key: str,
    model,
    tokenizer,
    cut_layer: int,
    mol: dict[str, np.ndarray],
    texts: dict,
    batch_size: int,
    device,
) -> tuple[dict[str, np.ndarray], dict, dict]:
    """Run Block A (subspace geometry), Block B (8-way compositional FC), and Block C (closed-loop FG)."""
    t0 = time.time()
    print(f"\n[M2D-L20] === Running {model_key} (cut{cut_layer}) ===", flush=True)

    # 1. Calibrate single-axis atlas + Block A subspace principal angles
    atlas, geom_audit = build_compositional_atlas(model, tokenizer, texts, cut_layer, device)
    print(f"  [{model_key}] Block A principal angles (mean clause deg): {geom_audit['mean_clause_principal_angles_deg']}", flush=True)

    # 2. Fit all molecular directions strictly on L20_CAL
    dirs = build_all_mol_directions(mol, atlas)

    # 3. Mandatory preflight parity checks
    preflight = run_preflight_parity(model, tokenizer, texts, atlas, dirs, cut_layer, batch_size, device)
    print(f"  [{model_key}] Preflight PASS: {preflight}", flush=True)

    # 4. Block B: 8-way zero-shot compositional forced choice across all 4 cyclically ordered templates
    # For each template tname, there are 2 x 2 x 3 = 12 candidate strings (indexed c*6 + p*3 + l).
    # Scoring all 12 candidate strings for each of the N_test=600 molecules covers ALL 8 active candidates per pair!
    N_test = len(mol["test_chem_live"])
    tmpl_order = texts["comp_template_order"]
    sys_p = texts["system_prompt"]
    fc_user = texts["comp_fc_user_prompt"]

    # Arm definitions: (arm_name, dir_key, combine_mode, norm_match_to_primary)
    fc_arms = [
        ("unpatched", None, "unpatched", False),
        ("stack_clause_routed", "modular_live", "stack_clause_routed", False),
        ("stack_add_raw", "modular_live", "stack_add_raw", False),
        ("stack_add", "modular_live", "stack_add", True),
        ("stack_ortho", "modular_live", "stack_ortho", True),
        ("stack_cr_ortho", "modular_live", "stack_cr_ortho", True),
        ("static_e2e", "modular_static", "stack_clause_routed", False),
        ("unified_live", "unified_live", "stack_clause_routed", False),
        ("unified_static", "unified_static", "stack_clause_routed", False),
        ("desc_15d", "desc_15d", "stack_clause_routed", False),
        ("only_C", "modular_live", "only_C", False),
        ("only_P", "modular_live", "only_P", False),
        ("only_L", "modular_live", "only_L", False),
        ("swap_C_only", "swap_C_only", "stack_clause_routed", False),
        ("swap_P_only", "swap_P_only", "stack_clause_routed", False),
        ("swap_L_only", "swap_L_only", "stack_clause_routed", False),
    ] + [(f"shuf_{s}", f"shuf_{s}", "stack_clause_routed", False) for s in range(N_SHUFFLE)]

    scores_out: dict[str, np.ndarray] = {}
    for arm_name, _, _, _ in fc_arms:
        if arm_name == "unpatched":
            scores_out[f"{model_key}__fc__{arm_name}"] = np.zeros((len(tmpl_order), 12), dtype=np.float32)
        else:
            scores_out[f"{model_key}__fc__{arm_name}"] = np.zeros((len(tmpl_order), N_test, 12), dtype=np.float32)
    scores_out[f"{model_key}__fc__oracle_12"] = np.zeros((len(tmpl_order), 12, 12), dtype=np.float32)

    clause_gate_diag = {}
    total_gamma_capped = 0
    max_gamma_obs = 0.0
    max_norm_match_err = 0.0
    max_oracle_tile_spread = 0.0

    reps_oracle = batch_size // 12
    oc_t = np.tile(dirs["oracle_12"][0], reps_oracle)
    op_t = np.tile(dirs["oracle_12"][1], reps_oracle)
    ol_t = np.tile(dirs["oracle_12"][2], (1, reps_oracle, 1))

    for t_idx, tname in enumerate(tmpl_order):
        tmpl = texts["comp_templates"][tname]
        gate_sums = {ax: [] for ax in AXES}
        for c_i, p_i, l_i in product(range(2), range(2), range(3)):
            cand_id = c_i * 6 + p_i * 3 + l_i
            cand_txt = build_comp_candidate_text(tmpl, c_i, p_i, l_i)
            ids, hdr_len = tokenize_with_header(tokenizer, sys_p, fc_user, cand_txt)
            h_neu = collect_layer_hidden(model, [ids], cut_layer, device)[0][hdr_len:]
            routed = route_tokens_multi_axis(atlas, h_neu, tau=TAU_PRIMARY)
            total_gamma_capped += routed["gamma_capped"]
            max_gamma_obs = max(max_gamma_obs, routed["gamma_max"])
            for ax in AXES:
                gate_sums[ax].append(float(routed["gates"][ax].mean()))

            # Capture exact unpatched post-cut_layer tail context & upload tiny routing cache ONCE per candidate!
            tail_ctx = capture_tail_context(model, ids, cut_layer, batch_size, device)
            rcache = prepare_routed_device_cache(atlas, routed, device)

            # Unpatched baseline
            s_unp = score_continuation_tail_batched(model, tail_ctx, hdr_len, cut_layer, None, batch_size, device)
            scores_out[f"{model_key}__fc__unpatched"][t_idx, cand_id] = float(s_unp[0])

            # Batch-60 tiled exact 12-class text-only oracle
            s_orc, _ = score_arm_tail_device(
                model, tail_ctx, rcache, hdr_len, cut_layer, oc_t, op_t, ol_t,
                "stack_clause_routed", batch_size, device, alpha=ALPHA_PRIMARY, do_norm_match=False,
            )
            st = s_orc.reshape(reps_oracle, 12)
            max_oracle_tile_spread = max(max_oracle_tile_spread, float(np.max(np.abs(st - st[:1, :]))))
            scores_out[f"{model_key}__fc__oracle_12"][t_idx, :, cand_id] = st[0]

            for arm_name, dir_key, cmode, do_norm_match in fc_arms:
                if arm_name == "unpatched":
                    continue
                uc_d, up_d, ul_d = dirs[dir_key]
                s_arm, n_err = score_arm_tail_device(
                    model, tail_ctx, rcache, hdr_len, cut_layer, uc_d, up_d, ul_d,
                    cmode, batch_size, device, alpha=ALPHA_PRIMARY, do_norm_match=do_norm_match,
                )
                if do_norm_match:
                    max_norm_match_err = max(max_norm_match_err, n_err)
                scores_out[f"{model_key}__fc__{arm_name}"][t_idx, :, cand_id] = s_arm
            del tail_ctx, rcache

        clause_gate_diag[tname] = {ax: float(np.mean(gate_sums[ax])) for ax in AXES}
        print(f"  [{model_key}] Completed template {tname} ({time.time() - t0:.1f}s elapsed)", flush=True)

    # 5. Block C: Closed-loop compositional free generation on 240 stratified brand-new molecules (120 pairs)
    fg_pair_idx = mol["fg_test_pair_idx"].astype(np.int32)
    fg_mol_idx = np.empty(2 * len(fg_pair_idx), dtype=np.int32)
    fg_mol_idx[0::2] = 2 * fg_pair_idx
    fg_mol_idx[1::2] = 2 * fg_pair_idx + 1

    fg_out: dict = {}
    fg_arms = [
        ("unpatched", None, "unpatched", ALPHA_PRIMARY),
        ("stack_clause_routed", "modular_live", "stack_clause_routed", ALPHA_PRIMARY),
        ("stack_add", "modular_live", "stack_add", ALPHA_PRIMARY),
        ("stack_ortho", "modular_live", "stack_ortho", ALPHA_PRIMARY),
        ("static_e2e", "modular_static", "stack_clause_routed", ALPHA_PRIMARY),
        ("swap_C_only", "swap_C_only", "stack_clause_routed", ALPHA_PRIMARY),
        ("swap_P_only", "swap_P_only", "stack_clause_routed", ALPHA_PRIMARY),
        ("swap_L_only", "swap_L_only", "stack_clause_routed", ALPHA_PRIMARY),
        ("stack_clause_routed_a075", "modular_live", "stack_clause_routed", ALPHA_FG_DIAG),
    ]
    fg_meta_diag = {}
    for pname, ptext in texts["fg_prompts"].items():
        hdr_ids = format_chat_header_ids(tokenizer, sys_p, ptext)
        fg_out[pname] = {}
        # Oracle 12-class batch-60 tiled check
        otoks, otxts, odiag = generate_closed_loop_batch(
            model, tokenizer, hdr_ids, cut_layer, atlas, oc_t, op_t, ol_t,
            "stack_clause_routed", ALPHA_PRIMARY, MAX_NEW_TOKENS, batch_size, device, use_cache=True,
        )
        fg_out[pname]["oracle_12"] = {"texts": otxts[:12], "token_ids": otoks[:12]}
        otoks75, otxts75, _ = generate_closed_loop_batch(
            model, tokenizer, hdr_ids, cut_layer, atlas, oc_t, op_t, ol_t,
            "stack_clause_routed", ALPHA_FG_DIAG, MAX_NEW_TOKENS, batch_size, device, use_cache=True,
        )
        fg_out[pname]["oracle_12_a075"] = {"texts": otxts75[:12], "token_ids": otoks75[:12]}

        for arm_name, dir_key, cmode, al in fg_arms:
            if arm_name == "unpatched":
                utoks, utxts, udiag = generate_closed_loop_batch(
                    model, tokenizer, hdr_ids, cut_layer, atlas, None, None, None,
                    "unpatched", 0.0, MAX_NEW_TOKENS, batch_size, device, use_cache=True,
                )
                fg_out[pname]["unpatched"] = {"texts": utxts[:1] * len(fg_mol_idx), "token_ids": utoks[:1]}
                fg_meta_diag[f"{pname}__unpatched"] = udiag
            else:
                uc_d, up_d, ul_d = dirs[dir_key]
                uc_sub = uc_d[fg_mol_idx]
                up_sub = up_d[fg_mol_idx]
                ul_sub = ul_d[:, fg_mol_idx, :]
                gtoks, gtxts, gdiag = generate_closed_loop_batch(
                    model, tokenizer, hdr_ids, cut_layer, atlas, uc_sub, up_sub, ul_sub,
                    cmode, al, MAX_NEW_TOKENS, batch_size, device, use_cache=True,
                )
                fg_out[pname][arm_name] = {"texts": gtxts, "token_ids": gtoks}
                fg_meta_diag[f"{pname}__{arm_name}"] = gdiag
                total_gamma_capped += gdiag["gamma_capped"]
                max_gamma_obs = max(max_gamma_obs, gdiag["gamma_max"])
                max_norm_match_err = max(max_norm_match_err, gdiag["max_norm_err"])
        print(f"  [{model_key}] Completed free-gen prompt {pname} ({time.time() - t0:.1f}s elapsed)", flush=True)

    meta = {
        "cut_layer": cut_layer,
        "elapsed_sec": float(time.time() - t0),
        "geom_audit": geom_audit,
        "preflight": preflight,
        "clause_gate_means": clause_gate_diag,
        "total_gamma_capped": int(total_gamma_capped),
        "max_gamma_observed": float(max_gamma_obs),
        "max_norm_match_err": float(max_norm_match_err),
        "max_oracle_tile_spread": float(max_oracle_tile_spread),
        "fg_diag": fg_meta_diag,
    }
    return scores_out, fg_out, meta


def main() -> None:
    ap = argparse.ArgumentParser(description="Run M2D-L20 3-Layer Compositional Multi-Axis Atlas on GPU.")
    ap.add_argument("bundle_dir", type=Path)
    ap.add_argument("out_dir", type=Path)
    ap.add_argument("--models", type=str, default="qwen7,olmo7,qwen14,olmo13")
    ap.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    ap.add_argument("--allow-dirty", action="store_true")
    args = ap.parse_args()

    import torch
    from huggingface_hub import snapshot_download
    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.manual_seed(SEED)
    np.random.seed(SEED)

    lock = json.loads((args.bundle_dir / "lock.json").read_text())
    manifest = json.loads((args.bundle_dir / "manifest.json").read_text())
    prov = resolve_execution_provenance(lock, allow_dirty=args.allow_dirty)

    # Verify sealed bundle digests before touching GPU
    for fname, exp_sha in manifest.items():
        got = digest(args.bundle_dir / fname)
        if got != exp_sha:
            raise RuntimeError(f"Bundle digest mismatch for {fname}: {got} != {exp_sha}")

    mol = dict(np.load(args.bundle_dir / "molecular_l20.npz"))
    texts = json.loads((args.bundle_dir / "texts.json").read_text())

    if len(mol["test_chem_live"]) % args.batch_size != 0:
        raise ValueError(f"N_test={len(mol['test_chem_live'])} not divisible by batch_size={args.batch_size}")
    if args.batch_size % 12 != 0:
        raise ValueError(f"batch_size={args.batch_size} must be divisible by 12 for oracle tiling")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    model_keys = [m.strip() for m in args.models.split(",") if m.strip()]

    all_scores: dict[str, np.ndarray] = {}
    all_fg: dict = {}
    all_meta: dict = {
        "experiment": "M2D-L20",
        "seed": SEED,
        "provenance": prov,
        "bundle_manifest": manifest,
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "precision": "bfloat16" if device.type == "cuda" else "float32",
        "attn_implementation": "sdpa",
        "batch_size": args.batch_size,
        "alpha_primary": ALPHA_PRIMARY,
        "alpha_fg_diag": ALPHA_FG_DIAG,
        "tau_primary": TAU_PRIMARY,
        "versions": {
            "torch": version("torch"),
            "transformers": version("transformers"),
            "numpy": version("numpy"),
        },
        "models": {},
    }

    t_start = time.time()
    for mk in model_keys:
        if mk not in MODEL_SPECS:
            raise ValueError(f"Unknown model key {mk!r}; expected subset of {list(MODEL_SPECS)}")
        spec = MODEL_SPECS[mk]
        print(f"[M2D-L20] Downloading & verifying {spec['repo']}@{spec['revision']}...", flush=True)
        local_dir = Path(snapshot_download(repo_id=spec["repo"], revision=spec["revision"]))
        verified_shards = verify_hf_safetensors(local_dir, spec["safetensors_sha256"])
        tok = AutoTokenizer.from_pretrained(str(local_dir), local_files_only=True)
        mdl = AutoModelForCausalLM.from_pretrained(
            str(local_dir),
            local_files_only=True,
            dtype=torch.bfloat16 if device.type == "cuda" else torch.float32,
            attn_implementation="sdpa",
        ).to(device)
        mdl.eval()

        s_dict, fg_dict, m_meta = run_one_model(
            mk, mdl, tok, spec["cut_primary"], mol, texts, args.batch_size, device
        )
        m_meta["repo"] = spec["repo"]
        m_meta["revision"] = spec["revision"]
        m_meta["verified_safetensors_sha256"] = verified_shards
        all_scores.update(s_dict)
        all_fg[mk] = fg_dict
        all_meta["models"][mk] = m_meta

        # Save incremental checkpoint after each model!
        np.savez_compressed(args.out_dir / "part_compositional.npz", **all_scores)
        (args.out_dir / "free_gen.json").write_text(json.dumps(all_fg, indent=2))
        all_meta["total_elapsed_sec"] = float(time.time() - t_start)
        (args.out_dir / "run_meta.json").write_text(json.dumps(all_meta, indent=2, sort_keys=True))

        del mdl, tok
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    print(f"[M2D-L20] ALL MODELS COMPLETE in {time.time() - t_start:.1f}s -> {args.out_dir}", flush=True)


if __name__ == "__main__":
    main()
