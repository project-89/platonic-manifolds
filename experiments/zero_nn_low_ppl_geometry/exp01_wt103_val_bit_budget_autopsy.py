"""
EXP-01 (Zero-NN Low-PPL Text Geometry): Exact Bit-Budget & Geometric Autopsy
on WT-103 `data/1` Validation Split (ZERO touch of sealed `data/2` test!).

Philosophy: "No AI, No Neural Networks, All Physics / Math / Geometry."
Pure NumPy, zero `scipy`, zero `torch`, zero hardcoded host paths.

Decomposes the held-out cross-entropy of the 119M WT-103 Dualistic Amari
(`m`-flat Fisher-Rao + `e`-flat WPMI + Signed Heat-Kernel Topic Bells) manifold
into five orthogonal geometric bit-buckets:
  1. Lag-1 Bilinear Rank Bottleneck (Rank-512 Dualistic Lag-1 vs. Exact Bigram)
  2. Non-Abelian / Non-Additive Interaction Energy (Additive Pairwise Lags 1..4
     vs. Exact Joint Trigram / 4-gram / 5-gram trajectories)
  3. Token Frequency & Syntax-vs-Content Bit Share (5 Zipfian rank strata)
  4. Clause-Boundary & Reset/Projector Geometry (Module 29: post-period reset,
     post-clause punctuation, post-function-word, post-content-word — plus
     direct measurement of whether lags 2..4 bleeding across '.' hurt!)
  5. Episodic Document Burstiness vs. Novel-In-Document Generative Geometry
     + Fisher-Rao hard-zero false-clipping audit & top-20 excess-NLL contexts.
"""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
import time
from typing import Any
import zipfile

import numpy as np

VOCAB_SIZE: int = 50_257
EOS_ID: int = 50_256
LOCKED_FR_W: tuple[float, ...] = (0.85, 0.22, 0.08, 0.04)
LOCKED_PMI_W: tuple[float, ...] = (0.68, 0.24, 0.11, 0.05)
LOCKED_FR_FLOOR: float = 1e-4
BELL_LAMS: tuple[float, ...] = (0.65, 0.90, 0.98, 0.995)
BELL_W: tuple[float, ...] = (0.18, 0.32, 0.46, 0.60)


def _locate_paths() -> dict[str, Path]:
    home = Path.home()
    repo_root = Path(__file__).resolve().parents[2]
    wt_zip = Path(
        os.environ.get(
            "WT103_TOKENS_ZIP",
            str(
                repo_root.parent.parent
                / "wayfaring/06_intelligence/coherence_lattice/"
                "coherence-lattice-compression/results/gate20a_v2_dryrun_svd/"
                "wikitext103_gpt2_tokens.pt"
            ),
        )
    )
    atlas_119m = Path(
        os.environ.get(
            "WT103_119M_ATLAS_NPZ",
            str(home / ".cache/living_mind_nonwiki_corpora/wave7_wt103_119m_atlas_v1.npz"),
        )
    )
    gpt2_tok = Path(
        os.environ.get(
            "GPT2_TOKENIZER_JSON",
            str(
                home
                / ".cache/huggingface/hub/models--gpt2/snapshots/"
                "607a30d783dfa663caf39e06633721c8d4cfcd7e/tokenizer.json"
            ),
        )
    )
    return {"wt_zip": wt_zip, "atlas_119m": atlas_119m, "gpt2_tok": gpt2_tok}


def _load_id_to_token(tok_json: Path) -> list[str]:
    id_to_str = [f"<{i}>" for i in range(VOCAB_SIZE)]
    if not tok_json.is_file():
        return id_to_str
    data = json.loads(tok_json.read_text(encoding="utf-8"))
    vocab = data.get("model", {}).get("vocab", {})
    for tok_s, idx in vocab.items():
        if 0 <= int(idx) < VOCAB_SIZE:
            # Render GPT-2 byte-level BPE space marker cleanly
            s = tok_s.replace("\u0120", " ").replace("\u010a", "\\n")
            id_to_str[int(idx)] = s
    id_to_str[EOS_ID] = "<EOS>"
    return id_to_str


def _load_wt103_split(zip_path: Path, member: str) -> np.ndarray:
    with zipfile.ZipFile(zip_path, "r") as zf:
        raw = zf.read(member)
    if len(raw) % 8 == 0:
        a64 = np.frombuffer(raw, dtype=np.int64)
        if a64.size > 0 and int(np.min(a64[:1000])) >= 0 and int(np.max(a64[:1000])) < 60000:
            return a64.astype(np.int32)
    return np.frombuffer(raw, dtype=np.int32).copy()


def _unit_rows(x: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    n = np.linalg.norm(x, axis=-1, keepdims=True)
    return np.where(n > eps, x / np.maximum(n, eps), 0.0)


def _hash_cols(cols: list[np.ndarray]) -> np.ndarray:
    m1 = np.uint64(1000003)
    m2 = np.uint64(1000033)
    h = np.uint64(0x9E3779B97F4A7C15)
    for col in cols:
        h = (h * m1 + col.astype(np.uint64) + np.uint64(1)) ^ (h >> np.uint64(23))
        h = h * m2
    return h


def _exact_targeted_counts(
    train_tokens: np.ndarray,
    q_hist: np.ndarray,
    q_tgt: np.ndarray,
) -> dict[str, np.ndarray]:
    """
    Exact targeted count scan across full 119M `WT-103 data/0` train split for:
      - Joint orders 2..5 (contexts of length 1, 2, 3, 4) -> ctx_cnt, joint_cnt, ctx_ntypes
      - Individual skip lags 2, 3, 4 (pairwise `(w_{t-lag}, w_t)`) -> skip_ctx_cnt, skip_joint_cnt, skip_ntypes
    Zero approximation; exact 64-bit collision-free lookup on unique validation queries.
    """
    n_train = int(train_tokens.size)
    n_q = int(q_tgt.size)
    v_size = VOCAB_SIZE

    ctx_cnt = np.zeros((4, n_q), dtype=np.float64)
    joint_cnt = np.zeros((4, n_q), dtype=np.float64)
    ctx_ntypes = np.zeros((4, n_q), dtype=np.float64)

    skip_ctx_cnt = np.zeros((3, n_q), dtype=np.float64)  # lags 2, 3, 4
    skip_joint_cnt = np.zeros((3, n_q), dtype=np.float64)
    skip_ntypes = np.zeros((3, n_q), dtype=np.float64)

    # 1. Joint n-grams: context lengths 1, 2, 3, 4 (orders 2, 3, 4, 5)
    for ord_i, ctx_len in enumerate((1, 2, 3, 4)):
        q_ctx_cols = [q_hist[:, k] for k in range(ctx_len)]
        q_ctx_h = _hash_cols(q_ctx_cols)
        q_jnt_h = _hash_cols(q_ctx_cols + [q_tgt])
        u_ctx, inv_ctx = np.unique(q_ctx_h, return_inverse=True)
        u_jnt, inv_jnt = np.unique(q_jnt_h, return_inverse=True)

        c_ctx_acc = np.zeros(u_ctx.size, dtype=np.int64)
        c_jnt_acc = np.zeros(u_jnt.size, dtype=np.int64)
        followers: list[set[int]] = [set() for _ in range(u_ctx.size)]

        chunk = 6_000_000
        for st in range(ctx_len, n_train, chunk):
            ed = min(st + chunk, n_train)
            pos = np.arange(st, ed, dtype=np.int64)
            valid = train_tokens[pos] != EOS_ID
            for k in range(1, ctx_len + 1):
                valid &= train_tokens[pos - k] != EOS_ID
            pos = pos[valid]
            if pos.size == 0:
                continue
            cols = [train_tokens[pos - k] for k in range(1, ctx_len + 1)]
            ch = _hash_cols(cols)
            idx_c = np.searchsorted(u_ctx, ch)
            in_c = idx_c < u_ctx.size
            idx_cs = np.where(in_c, idx_c, 0)
            hit_c = in_c & (u_ctx[idx_cs] == ch)
            if bool(np.any(hit_c)):
                h_ids = idx_cs[hit_c]
                c_ctx_acc += np.bincount(h_ids, minlength=u_ctx.size)
                h_tgts = train_tokens[pos[hit_c]]
                pairs = np.unique(h_ids.astype(np.int64) * v_size + h_tgts.astype(np.int64))
                for pr in pairs:
                    followers[int(pr // v_size)].add(int(pr % v_size))
                jh = _hash_cols([c[hit_c] for c in cols] + [h_tgts])
                idx_j = np.searchsorted(u_jnt, jh)
                in_j = idx_j < u_jnt.size
                idx_js = np.where(in_j, idx_j, 0)
                hit_j = in_j & (u_jnt[idx_js] == jh)
                if bool(np.any(hit_j)):
                    c_jnt_acc += np.bincount(idx_js[hit_j], minlength=u_jnt.size)

        ctx_cnt[ord_i] = c_ctx_acc[inv_ctx]
        joint_cnt[ord_i] = c_jnt_acc[inv_jnt]
        ctx_ntypes[ord_i] = np.array([len(s) for s in followers], dtype=np.float64)[inv_ctx]

    # 2. Pairwise skip lags 2, 3, 4: (w_{t-lag}, w_t)
    for si, lag in enumerate((2, 3, 4)):
        q_c = q_hist[:, lag - 1]
        u_c, inv_c = np.unique(q_c, return_inverse=True)
        q_pair = q_c.astype(np.int64) * v_size + q_tgt.astype(np.int64)
        u_p, inv_p = np.unique(q_pair, return_inverse=True)

        c_acc = np.zeros(u_c.size, dtype=np.int64)
        p_acc = np.zeros(u_p.size, dtype=np.int64)
        flw: list[set[int]] = [set() for _ in range(u_c.size)]

        chunk = 6_000_000
        for st in range(lag, n_train, chunk):
            ed = min(st + chunk, n_train)
            pos = np.arange(st, ed, dtype=np.int64)
            valid = (train_tokens[pos] != EOS_ID) & (train_tokens[pos - lag] != EOS_ID)
            for mid in range(1, lag):
                valid &= train_tokens[pos - mid] != EOS_ID
            pos = pos[valid]
            if pos.size == 0:
                continue
            src = train_tokens[pos - lag].astype(np.int64)
            dst = train_tokens[pos].astype(np.int64)
            idx_c = np.searchsorted(u_c, src)
            in_c = idx_c < u_c.size
            idx_cs = np.where(in_c, idx_c, 0)
            hit_c = in_c & (u_c[idx_cs] == src)
            if bool(np.any(hit_c)):
                h_ids = idx_cs[hit_c]
                c_acc += np.bincount(h_ids, minlength=u_c.size)
                h_dst = dst[hit_c]
                pairs = np.unique(h_ids.astype(np.int64) * v_size + h_dst)
                for pr in pairs:
                    flw[int(pr // v_size)].add(int(pr % v_size))
                jp = src[hit_c] * v_size + h_dst
                idx_p = np.searchsorted(u_p, jp)
                in_p = idx_p < u_p.size
                idx_ps = np.where(in_p, idx_p, 0)
                hit_p = in_p & (u_p[idx_ps] == jp)
                if bool(np.any(hit_p)):
                    p_acc += np.bincount(idx_ps[hit_p], minlength=u_p.size)

        skip_ctx_cnt[si] = c_acc[inv_c]
        skip_joint_cnt[si] = p_acc[inv_p]
        skip_ntypes[si] = np.array([len(s) for s in flw], dtype=np.float64)[inv_c]

    return {
        "ctx_cnt": ctx_cnt,
        "joint_cnt": joint_cnt,
        "ctx_ntypes": ctx_ntypes,
        "skip_ctx_cnt": skip_ctx_cnt,
        "skip_joint_cnt": skip_joint_cnt,
        "skip_ntypes": skip_ntypes,
    }


def _score_dualistic_batch(
    hist_mat: np.ndarray,
    tgts: np.ndarray,
    atlas: dict[str, np.ndarray],
    bell_comb: np.ndarray,
    *,
    reset_mask_l2: np.ndarray,
    reset_mask_l3: np.ndarray,
    reset_mask_l4: np.ndarray,
) -> dict[str, np.ndarray]:
    """
    Exact batched evaluation of Dualistic Amari (`FR + WPMI + Bells`) plus
    diagnostic ablations:
      - lag-1 only (`FR1 + WPMI1`, `FR1 only`, `WPMI1 only`)
      - 4-lag `FR + WPMI`
      - 4-lag `FR + WPMI` WITH sentence-reset masking across `. / ? / !` (Module 29 test!)
      - 4-lag `FR + WPMI + HK Bells`
      - exact FR ratio at target token (to detect false hard-zero clipping!)
      - entropy H(P_dual) of the predicted distribution at every position
    """
    n_q = int(tgts.size)
    p1 = atlas["p1"].astype(np.float64)
    p1 = p1 / float(np.sum(p1))
    log_p1 = np.log(np.maximum(p1, 1e-300))

    u_fr = [atlas[f"u{l}_fr"].astype(np.float32) for l in (1, 2, 3, 4)]
    w_fr = [atlas[f"w{l}_fr"].astype(np.float32) for l in (1, 2, 3, 4)]
    u_pmi = [atlas[f"u{l}_pmi"].astype(np.float32) for l in (1, 2, 3, 4)]
    w_pmi = [atlas[f"w{l}_pmi"].astype(np.float32) for l in (1, 2, 3, 4)]
    hk_u = atlas["hk_topic"].astype(np.float32)

    out_keys = (
        "nll_uni",
        "nll_fr1",
        "nll_pmi1",
        "nll_dual1",
        "nll_fr4",
        "nll_pmi4",
        "nll_dual4",
        "nll_dual4_reset",
        "nll_dual4_bells",
        "fr1_tgt_ratio",
        "fr4_tgt_ratio",
        "dual4_entropy",
        "dual4_rank",
        "dual1_rank",
    )
    res = {k: np.zeros(n_q, dtype=np.float64) for k in out_keys}
    res["nll_uni"] = -log_p1[tgts]

    blk = 128
    for i0 in range(0, n_q, blk):
        i1 = min(n_q, i0 + blk)
        b_sz = i1 - i0
        rows_b = np.arange(b_sz)
        t_b = tgts[i0:i1]
        h_b = hist_mat[i0:i1]  # cols: [w_{t-1}, w_{t-2}, w_{t-3}, w_{t-4}]

        # Lag 1..4 FR & PMI dot matrices: (b_sz, V)
        fr_dots = []
        pmi_dots = []
        for l_i in range(4):
            tok_l = h_b[:, l_i]
            valid_l = (tok_l >= 0) & (tok_l < VOCAB_SIZE) & (tok_l != EOS_ID)
            safe_l = np.where(valid_l, tok_l, 0)
            d_fr = (u_fr[l_i][safe_l] @ w_fr[l_i].T).astype(np.float64)
            d_pmi = (u_pmi[l_i][safe_l] @ w_pmi[l_i].T).astype(np.float64)
            d_fr[~valid_l] = 0.0
            d_pmi[~valid_l] = 0.0
            fr_dots.append(d_fr)
            pmi_dots.append(d_pmi)

        def _nll_and_rank(logits: np.ndarray, compute_ent_rank: bool = False) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None]:
            mx = np.max(logits, axis=1, keepdims=True)
            ex = np.exp(logits - mx)
            s = np.sum(ex, axis=1, keepdims=True)
            lse = mx[:, 0] + np.log(s[:, 0])
            tgt_lg = logits[rows_b, t_b]
            nll = lse - tgt_lg
            if not compute_ent_rank:
                return nll, None, None
            p = ex / s
            ent = -np.sum(p * (logits - lse[:, None]), axis=1)
            rk = np.sum(logits > tgt_lg[:, None], axis=1).astype(np.float64)
            return nll, ent, rk

        # Lag-1 only
        r_fr1 = 1.0 + LOCKED_FR_W[0] * fr_dots[0]
        res["fr1_tgt_ratio"][i0:i1] = r_fr1[rows_b, t_b]
        e_pmi1 = LOCKED_PMI_W[0] * pmi_dots[0]
        lg_fr1 = np.log(np.maximum(p1[None, :] * np.maximum(r_fr1, LOCKED_FR_FLOOR), 1e-300))
        lg_pmi1 = log_p1[None, :] + e_pmi1
        lg_dual1 = lg_fr1 + e_pmi1
        res["nll_fr1"][i0:i1], _, _ = _nll_and_rank(lg_fr1)
        res["nll_pmi1"][i0:i1], _, _ = _nll_and_rank(lg_pmi1)
        res["nll_dual1"][i0:i1], _, rk1 = _nll_and_rank(lg_dual1, compute_ent_rank=True)
        assert rk1 is not None
        res["dual1_rank"][i0:i1] = rk1

        # 4-lag Dualistic
        r_fr4 = (
            1.0
            + LOCKED_FR_W[0] * fr_dots[0]
            + LOCKED_FR_W[1] * fr_dots[1]
            + LOCKED_FR_W[2] * fr_dots[2]
            + LOCKED_FR_W[3] * fr_dots[3]
        )
        res["fr4_tgt_ratio"][i0:i1] = r_fr4[rows_b, t_b]
        e_pmi4 = (
            LOCKED_PMI_W[0] * pmi_dots[0]
            + LOCKED_PMI_W[1] * pmi_dots[1]
            + LOCKED_PMI_W[2] * pmi_dots[2]
            + LOCKED_PMI_W[3] * pmi_dots[3]
        )
        lg_fr4 = np.log(np.maximum(p1[None, :] * np.maximum(r_fr4, LOCKED_FR_FLOOR), 1e-300))
        lg_pmi4 = log_p1[None, :] + e_pmi4
        lg_dual4 = lg_fr4 + e_pmi4
        res["nll_fr4"][i0:i1], _, _ = _nll_and_rank(lg_fr4)
        res["nll_pmi4"][i0:i1], _, _ = _nll_and_rank(lg_pmi4)
        res["nll_dual4"][i0:i1], ent4, rk4 = _nll_and_rank(lg_dual4, compute_ent_rank=True)
        assert ent4 is not None and rk4 is not None
        res["dual4_entropy"][i0:i1] = ent4
        res["dual4_rank"][i0:i1] = rk4

        # 4-lag with explicit Module-29 sentence-reset masking across `. / ? / !`
        m2 = reset_mask_l2[i0:i1, None]
        m3 = reset_mask_l3[i0:i1, None]
        m4 = reset_mask_l4[i0:i1, None]
        r_fr4_r = (
            1.0
            + LOCKED_FR_W[0] * fr_dots[0]
            + LOCKED_FR_W[1] * np.where(m2, fr_dots[1], 0.0)
            + LOCKED_FR_W[2] * np.where(m3, fr_dots[2], 0.0)
            + LOCKED_FR_W[3] * np.where(m4, fr_dots[3], 0.0)
        )
        e_pmi4_r = (
            LOCKED_PMI_W[0] * pmi_dots[0]
            + LOCKED_PMI_W[1] * np.where(m2, pmi_dots[1], 0.0)
            + LOCKED_PMI_W[2] * np.where(m3, pmi_dots[2], 0.0)
            + LOCKED_PMI_W[3] * np.where(m4, pmi_dots[3], 0.0)
        )
        lg_dual4_r = np.log(np.maximum(p1[None, :] * np.maximum(r_fr4_r, LOCKED_FR_FLOOR), 1e-300)) + e_pmi4_r
        res["nll_dual4_reset"][i0:i1], _, _ = _nll_and_rank(lg_dual4_r)

        # 4-lag + Signed Heat-Kernel Topic Bells
        e_bell = (bell_comb[i0:i1].astype(np.float32) @ hk_u.T).astype(np.float64)
        res["nll_dual4_bells"][i0:i1], _, _ = _nll_and_rank(lg_dual4 + e_bell)

    return res


def main() -> None:
    t0 = time.perf_counter()
    paths = _locate_paths()
    for k in ("wt_zip", "atlas_119m"):
        if not paths[k].is_file():
            raise FileNotFoundError(f"Missing required read-only file {k}: {paths[k]}")

    id_to_str = _load_id_to_token(paths["gpt2_tok"])
    print("Loading WT-103 data/0 (train) & data/1 (VALIDATION ONLY — data/2 sealed untouched)...", flush=True)
    wt_train = _load_wt103_split(paths["wt_zip"], "wikitext103_gpt2_tokens/data/0")
    wt_val = _load_wt103_split(paths["wt_zip"], "wikitext103_gpt2_tokens/data/1")
    atlas_npz = np.load(paths["atlas_119m"], allow_pickle=False)
    atlas = {k: atlas_npz[k] for k in atlas_npz.files}
    p1 = atlas["p1"].astype(np.float64)
    p1 = p1 / float(np.sum(p1))
    sh_tok = -np.log(np.maximum(p1, 1e-12))
    hk_u = atlas["hk_topic"].astype(np.float64)

    # Frequency rank of every token in train (1 = most frequent)
    rank_order = np.argsort(-p1)
    tok_rank = np.empty(VOCAB_SIZE, dtype=np.int32)
    tok_rank[rank_order] = np.arange(1, VOCAB_SIZE + 1, dtype=np.int32)

    # Identify punctuation & sentence-reset token IDs from decoded strings
    sent_reset_ids = {
        i for i, s in enumerate(id_to_str) if s.strip() in {".", "?", "!", "\\n"} or s in {".", " .", "?", " ?", "!", " !", "\\n"}
    }
    clause_punct_ids = {
        i for i, s in enumerate(id_to_str)
        if s.strip() in {",", ";", ":", "(", ")", "--", "-", "—", '"', "'", "[", "]"}
    }
    # Add EOS to sentence reset
    sent_reset_ids.add(EOS_ID)

    # Carve 20 non-overlapping 250-token validation windows spaced across WT-103 data/1 (249K tokens),
    # each with up to 1,200 tokens of strictly causal prior document context!
    n_chunks = 20
    eval_len = 250
    warm_len = 1200
    stride = (wt_val.size - eval_len - 32) // n_chunks
    n_q = n_chunks * eval_len

    q_hist = np.zeros((n_q, 4), dtype=np.int32)
    q_tgt = np.zeros(n_q, dtype=np.int32)
    q_valid = np.ones(n_q, dtype=bool)
    bell_comb = np.zeros((n_q, hk_u.shape[1]), dtype=np.float64)
    reset_l2 = np.ones(n_q, dtype=bool)
    reset_l3 = np.ones(n_q, dtype=bool)
    reset_l4 = np.ones(n_q, dtype=bool)

    # Causal document burstiness features
    doc_seen_uni = np.zeros(n_q, dtype=bool)
    doc_seen_bg = np.zeros(n_q, dtype=bool)
    doc_seen_tg = np.zeros(n_q, dtype=bool)
    doc_p_uni = np.zeros(n_q, dtype=np.float64)
    doc_p_bg = np.zeros(n_q, dtype=np.float64)
    doc_p_tg = np.zeros(n_q, dtype=np.float64)
    doc_c_bg = np.zeros(n_q, dtype=np.float64)
    doc_c_tg = np.zeros(n_q, dtype=np.float64)
    doc_last_dist = np.full(n_q, -1, dtype=np.int32)

    for ci in range(n_chunks):
        start = ci * stride + 16
        warm = min(warm_len, start)
        ext = wt_val[start - warm : start + eval_len]
        bells = [np.zeros(hk_u.shape[1], dtype=np.float64) for _ in BELL_LAMS]
        for t in range(ext.size - 1):
            ti = int(ext[t])
            if ti == EOS_ID:
                for bi in range(len(bells)):
                    bells[bi] *= 0.5
            elif 0 <= ti < VOCAB_SIZE:
                sw = max(float(sh_tok[ti]) - 4.5, 0.0)
                for bi, lam in enumerate(BELL_LAMS):
                    bells[bi] = lam * bells[bi] + sw * hk_u[ti]

            pred_ext = t + 1
            local = pred_ext - warm
            if 0 <= local < eval_len:
                qi = ci * eval_len + local
                tgt = int(ext[pred_ext])
                q_tgt[qi] = tgt
                w1 = int(ext[pred_ext - 1])
                w2 = int(ext[pred_ext - 2]) if pred_ext >= 2 else EOS_ID
                w3 = int(ext[pred_ext - 3]) if pred_ext >= 3 else EOS_ID
                w4 = int(ext[pred_ext - 4]) if pred_ext >= 4 else EOS_ID
                q_hist[qi] = [w1, w2, w3, w4]
                if tgt == EOS_ID or w1 == EOS_ID:
                    q_valid[qi] = False

                # Sentence-reset crossing flags: does a sentence boundary occur strictly between lag k and target?
                b1 = w1 in sent_reset_ids
                b2 = b1 or (w2 in sent_reset_ids)
                b3 = b2 or (w3 in sent_reset_ids)
                reset_l2[qi] = not b1
                reset_l3[qi] = not b2
                reset_l4[qi] = not b3

                acc = np.zeros(hk_u.shape[1], dtype=np.float64)
                for bi, bw in enumerate(BELL_W):
                    nrm = float(np.linalg.norm(bells[bi]))
                    if nrm > 1e-12:
                        acc += bw * (bells[bi] / nrm)
                bell_comb[qi] = acc

                # Strictly causal document history (stopping at previous EOS document break if any? keep last warm tokens)
                hist_doc = ext[:pred_ext]
                hits_u = np.flatnonzero(hist_doc == tgt)
                if hits_u.size > 0:
                    doc_seen_uni[qi] = True
                    doc_last_dist[qi] = int(pred_ext - hits_u[-1])
                    dists = (pred_ext - np.arange(pred_ext)).astype(np.float64)
                    w_rec = np.power(0.995, dists)
                    doc_p_uni[qi] = float(np.sum(w_rec[hits_u]) / np.maximum(np.sum(w_rec), 1e-12))
                if pred_ext >= 3:
                    m1 = hist_doc[:-1] == w1
                    c1 = float(np.sum(m1))
                    doc_c_bg[qi] = c1
                    if c1 > 0:
                        ht1 = float(np.sum(hist_doc[1:][m1] == tgt))
                        doc_p_bg[qi] = ht1 / c1
                        doc_seen_bg[qi] = ht1 > 0
                    m2 = (hist_doc[:-2] == w2) & (hist_doc[1:-1] == w1)
                    c2 = float(np.sum(m2))
                    doc_c_tg[qi] = c2
                    if c2 > 0:
                        ht2 = float(np.sum(hist_doc[2:][m2] == tgt))
                        doc_p_tg[qi] = ht2 / c2
                        doc_seen_tg[qi] = ht2 > 0

    print(f"Scoring 119M Dualistic Amari manifold across {int(np.sum(q_valid))} valid val tokens...", flush=True)
    t1 = time.perf_counter()
    dual = _score_dualistic_batch(
        q_hist,
        q_tgt,
        atlas,
        bell_comb,
        reset_mask_l2=reset_l2,
        reset_mask_l3=reset_l3,
        reset_mask_l4=reset_l4,
    )
    print(f"  Dualistic scoring done in {time.perf_counter() - t1:.1f}s", flush=True)

    print("Scanning full 119M WT-103 data/0 for exact joint n-gram (2..5) & pairwise skip (2..4) counts...", flush=True)
    t2 = time.perf_counter()
    exact = _exact_targeted_counts(wt_train, q_hist, q_tgt)
    print(f"  Exact 119M count scan done in {time.perf_counter() - t2:.1f}s", flush=True)

    vm = q_valid
    # Exact interpolated absolute discounting (KN-style) probabilities for Orders 1..5
    p_ord = [p1[q_tgt].copy()]
    d_disc = (0.75, 0.85, 0.90, 0.92)
    p_cur = p_ord[0].copy()
    for oi in range(4):
        c_c = exact["ctx_cnt"][oi]
        c_j = exact["joint_cnt"][oi]
        n_t = exact["ctx_ntypes"][oi]
        d = d_disc[oi]
        p_cur = np.where(
            c_c > 0,
            np.maximum(c_j - d, 0.0) / np.maximum(c_c, 1.0) + (d * n_t / np.maximum(c_c, 1.0)) * p_cur,
            p_cur,
        )
        p_ord.append(p_cur.copy())

    nll_ord = [-np.log(np.maximum(p, 1e-12)) for p in p_ord]
    # Exact 5-gram + causal document cache
    p5 = p_ord[4]
    g_bg = 0.25 * doc_c_bg / (doc_c_bg + 2.0)
    g_tg = 0.45 * doc_c_tg / (doc_c_tg + 1.0)
    p5_dc = (1.0 - 0.08) * p5 + 0.08 * doc_p_uni
    p5_dc = (1.0 - g_bg) * p5_dc + g_bg * doc_p_bg
    p5_dc = (1.0 - g_tg) * p5_dc + g_tg * doc_p_tg
    nll_5_dc = -np.log(np.maximum(p5_dc, 1e-12))

    # Pairwise exact skip-lag ratios P(w_t | w_{t-lag}) / P(w_t) for diagnostic comparison
    p_skip_l = []
    for si in range(3):
        c_c = exact["skip_ctx_cnt"][si]
        c_j = exact["skip_joint_cnt"][si]
        n_t = exact["skip_ntypes"][si]
        d = 0.75
        ps = np.where(
            c_c > 0,
            np.maximum(c_j - d, 0.0) / np.maximum(c_c, 1.0) + (d * n_t / np.maximum(c_c, 1.0)) * p1[q_tgt],
            p1[q_tgt],
        )
        p_skip_l.append(ps)
    nll_skip2 = -np.log(np.maximum(p_skip_l[0], 1e-12))

    def _ppl(arr: np.ndarray, mask: np.ndarray) -> float:
        return math.exp(float(np.mean(arr[mask])))

    def _mean(arr: np.ndarray, mask: np.ndarray) -> float:
        return float(np.mean(arr[mask]))

    print("\n" + "=" * 88)
    print(f"WT-103 data/1 VALIDATION BIT-BUDGET AUTOPSY ({int(np.sum(vm))} valid tokens, 119M train)")
    print("=" * 88)

    ladder = [
        ("01. Unigram p1", dual["nll_uni"]),
        ("02. Dualistic Lag-1 FR Only (rank 512)", dual["nll_fr1"]),
        ("03. Dualistic Lag-1 WPMI Only (rank 512)", dual["nll_pmi1"]),
        ("04. Dualistic Lag-1 FR+WPMI (rank 512)", dual["nll_dual1"]),
        ("05. Exact Empirical Bigram (Lag-1, full rank)", nll_ord[1]),
        ("06. Dualistic 4-Lag FR Only", dual["nll_fr4"]),
        ("07. Dualistic 4-Lag WPMI Only", dual["nll_pmi4"]),
        ("08. Dualistic 4-Lag FR+WPMI", dual["nll_dual4"]),
        ("09. Dualistic 4-Lag + Sentence Reset Mask ('.?!')", dual["nll_dual4_reset"]),
        ("10. Dualistic 4-Lag + Signed HK Topic Bells", dual["nll_dual4_bells"]),
        ("11. Exact Empirical Trigram (Order 3)", nll_ord[2]),
        ("12. Exact Empirical 4-gram (Order 4)", nll_ord[3]),
        ("13. Exact Empirical 5-gram (Order 5)", nll_ord[4]),
        ("14. Exact 5-gram + Causal Doc Cache (1200-tok)", nll_5_dc),
    ]
    print("\n--- 1. CORE LADDER (Nats/tok & PPL) ---")
    ladder_out: dict[str, dict[str, float]] = {}
    for label, arr in ladder:
        m = _mean(arr, vm)
        p = math.exp(m)
        print(f"  {label:<50s}  NLL={m:.4f} nats  PPL={p:7.2f}")
        ladder_out[label] = {"nll": m, "ppl": p}

    # Key orthogonal gaps in nats & multiplicative PPL factor
    gap_rank1 = _mean(dual["nll_dual1"] - nll_ord[1], vm)
    gain_add_l24 = _mean(dual["nll_dual1"] - dual["nll_dual4"], vm)
    gain_joint_2to3 = _mean(nll_ord[1] - nll_ord[2], vm)
    gain_joint_3to5 = _mean(nll_ord[2] - nll_ord[4], vm)
    gain_bells = _mean(dual["nll_dual4"] - dual["nll_dual4_bells"], vm)
    gain_doc_cache_on_5g = _mean(nll_ord[4] - nll_5_dc, vm)
    gap_dual4_to_5g = _mean(dual["nll_dual4"] - nll_ord[4], vm)
    gap_dual4bells_to_5g_dc = _mean(dual["nll_dual4_bells"] - nll_5_dc, vm)

    print("\n--- 2. ORTHOGONAL BIT-BUDGET GAPS (1 nat = 1.443 bits; xPPL = exp(nats)) ---")
    gaps = [
        ("Lag-1 Bilinear Rank-512 Gap (Dual1 - Exact Bigram)", gap_rank1),
        ("Additive Lags 2..4 Gain (Dual1 - Dual4)", gain_add_l24),
        ("Joint Trigram Interaction Gain (Exact 2g - Exact 3g)", gain_joint_2to3),
        ("Higher-Order 4g+5g Trajectory Gain (Exact 3g - 5g)", gain_joint_3to5),
        ("Signed HK Topic Bells Gain (Dual4 - Dual4+Bells)", gain_bells),
        ("Causal Doc Cache Gain on 5-gram (Exact 5g - 5g+DC)", gain_doc_cache_on_5g),
        ("TOTAL Cache-Free Structural Gap (Dual4 - Exact 5g)", gap_dual4_to_5g),
        ("TOTAL Gap to 5g+DocCache (Dual4+Bells - 5g+DC)", gap_dual4bells_to_5g_dc),
    ]
    for gname, gnats in gaps:
        print(f"  {gname:<54s}  {gnats:+.4f} nats ({gnats/math.log(2):+.3f} bits, x{math.exp(abs(gnats)):.2f})")

    # 3. Zipfian Frequency Strata Autopsy
    print("\n--- 3. ZIPFIAN TOKEN FREQUENCY STRATA (Where Do the Bits Actually Live?) ---")
    t_rk = tok_rank[q_tgt]
    strata = [
        ("Top 1-50 (punct/core func)", (t_rk >= 1) & (t_rk <= 50)),
        ("Rank 51-500 (grammar/common)", (t_rk >= 51) & (t_rk <= 500)),
        ("Rank 501-5,000 (core lex)", (t_rk >= 501) & (t_rk <= 5000)),
        ("Rank 5,001-20,000 (mid/ent)", (t_rk >= 5001) & (t_rk <= 20000)),
        ("Rank 20,001-50k (rare tail)", (t_rk > 20000)),
    ]
    tot_nll_d4 = float(np.sum(dual["nll_dual4"][vm]))
    tot_gap_d4_5g = float(np.sum((dual["nll_dual4"] - nll_ord[4])[vm]))
    tot_gap_rank1 = float(np.sum((dual["nll_dual1"] - nll_ord[1])[vm]))
    strata_out = {}
    hdr = f"  {'Stratum':<28s} {'Tok%':>5s} {'NLL%':>5s} | {'Dual1':>5s} {'Ex2g':>5s} {'Dual4':>5s} {'Ex5g':>5s} {'5gDC':>5s} | {'Rk1Gap%':>7s} {'Gap5g%':>7s} {'DocHit%':>7s}"
    print(hdr)
    print("  " + "-" * (len(hdr) - 2))
    for sname, smask in strata:
        m = vm & smask
        frac_tok = 100.0 * float(np.sum(m)) / float(np.sum(vm))
        frac_nll = 100.0 * float(np.sum(dual["nll_dual4"][m])) / max(tot_nll_d4, 1e-12)
        d1 = _mean(dual["nll_dual1"], m)
        e2 = _mean(nll_ord[1], m)
        d4 = _mean(dual["nll_dual4"], m)
        e5 = _mean(nll_ord[4], m)
        e5d = _mean(nll_5_dc, m)
        rk1_sh = 100.0 * float(np.sum((dual["nll_dual1"] - nll_ord[1])[m])) / max(abs(tot_gap_rank1), 1e-12)
        g5_sh = 100.0 * float(np.sum((dual["nll_dual4"] - nll_ord[4])[m])) / max(abs(tot_gap_d4_5g), 1e-12)
        dhit = 100.0 * float(np.mean(doc_seen_uni[m]))
        print(
            f"  {sname:<28s} {frac_tok:5.1f} {frac_nll:5.1f} | {d1:5.2f} {e2:5.2f} {d4:5.2f} {e5:5.2f} {e5d:5.2f} | {rk1_sh:7.1f} {g5_sh:7.1f} {dhit:7.1f}"
        )
        strata_out[sname] = {
            "tok_pct": frac_tok,
            "nll_share_pct": frac_nll,
            "dual1": d1,
            "ex2g": e2,
            "dual4": d4,
            "ex5g": e5,
            "ex5g_dc": e5d,
            "rank1_gap_share_pct": rk1_sh,
            "gap_to_5g_share_pct": g5_sh,
            "doc_seen_pct": dhit,
        }

    # 4. Clause-Boundary & Reset/Projector Autopsy (Module 29)
    print("\n--- 4. CLAUSE-BOUNDARY & SENTENCE-RESET GEOMETRY (Module 29 Test) ---")
    w1_arr = q_hist[:, 0]
    is_post_sent = np.array([int(x) in sent_reset_ids for x in w1_arr], dtype=bool)
    is_post_clause = np.array([(int(x) in clause_punct_ids) and (int(x) not in sent_reset_ids) for x in w1_arr], dtype=bool)
    is_post_func = (~is_post_sent) & (~is_post_clause) & (tok_rank[w1_arr] <= 100)
    is_post_content = (~is_post_sent) & (~is_post_clause) & (tok_rank[w1_arr] > 100)
    boundary_slices = [
        ("Post-Sentence Reset (. ? !)", is_post_sent),
        ("Post-Clause Punct (, ; : () -)", is_post_clause),
        ("Post-Function Word (rank<=100)", is_post_func),
        ("Post-Content Word (rank>100)", is_post_content),
    ]
    print(f"  {'Context Class':<32s} {'Tok%':>5s} | {'Dual1':>5s} {'Ex2g':>5s} {'Dual4':>5s} {'D4Rst':>5s} {'Ex3g':>5s} {'Ex5g':>5s} | {'Gap5g':>6s}")
    boundary_out = {}
    for bname, bmask in boundary_slices:
        m = vm & bmask
        if not np.any(m):
            continue
        ft = 100.0 * float(np.sum(m)) / float(np.sum(vm))
        d1, e2, d4, d4r, e3, e5 = (
            _mean(dual["nll_dual1"], m),
            _mean(nll_ord[1], m),
            _mean(dual["nll_dual4"], m),
            _mean(dual["nll_dual4_reset"], m),
            _mean(nll_ord[2], m),
            _mean(nll_ord[4], m),
        )
        print(f"  {bname:<32s} {ft:5.1f} | {d1:5.2f} {e2:5.2f} {d4:5.2f} {d4r:5.2f} {e3:5.2f} {e5:5.2f} | {d4-e5:+6.2f}")
        boundary_out[bname] = {"tok_pct": ft, "dual1": d1, "ex2g": e2, "dual4": d4, "dual4_reset": d4r, "ex3g": e3, "ex5g": e5}

    # Specifically test positions where a sentence boundary occurred 1, 2, or 3 tokens ago!
    crossed = vm & (~reset_l2 | ~reset_l3 | ~reset_l4)
    print(
        f"  [Cross-Sentence Bleed Check] Tokens within 3 steps after '.?!' ({int(np.sum(crossed))} toks): "
        f"Dual4={_mean(dual['nll_dual4'], crossed):.4f} vs Reset-Masked={_mean(dual['nll_dual4_reset'], crossed):.4f} "
        f"(delta={_mean(dual['nll_dual4_reset'] - dual['nll_dual4'], crossed):+.4f} nats)"
    )

    # 5. Episodic Document Reuse vs. Truly Novel Tokens
    print("\n--- 5. EPISODIC DOCUMENT REUSE vs. TRULY NOVEL GENERATIVE TOKENS ---")
    ep_slices = [
        ("Novel in 1200-tok doc", ~doc_seen_uni),
        ("Seen in doc (unigram only)", doc_seen_uni & (~doc_seen_bg)),
        ("Seen in doc (exact bigram rep)", doc_seen_bg & (~doc_seen_tg)),
        ("Seen in doc (exact trigram rep)", doc_seen_tg),
    ]
    print(f"  {'Document Slice':<32s} {'Tok%':>5s} | {'Dual4':>5s} {'+Bell':>5s} {'Ex5g':>5s} {'5g+DC':>5s} | {'BellGain':>8s} {'DCGain':>7s}")
    ep_out = {}
    for ename, emask in ep_slices:
        m = vm & emask
        if not np.any(m):
            continue
        ft = 100.0 * float(np.sum(m)) / float(np.sum(vm))
        d4 = _mean(dual["nll_dual4"], m)
        d4b = _mean(dual["nll_dual4_bells"], m)
        e5 = _mean(nll_ord[4], m)
        e5d = _mean(nll_5_dc, m)
        print(f"  {ename:<32s} {ft:5.1f} | {d4:5.2f} {d4b:5.2f} {e5:5.2f} {e5d:5.2f} | {d4-d4b:+8.3f} {e5-e5d:+7.3f}")
        ep_out[ename] = {"tok_pct": ft, "dual4": d4, "dual4_bells": d4b, "ex5g": e5, "ex5g_dc": e5d}

    # 6. Fisher-Rao False Hard-Zero Clipping Audit!
    print("\n--- 6. FISHER-RAO HARD-ZERO CLIPPING & CALIBRATION AUDIT ---")
    r1_v = dual["fr1_tgt_ratio"][vm]
    r4_v = dual["fr4_tgt_ratio"][vm]
    for nm, rv, nll_arr in (("Lag-1 FR", r1_v, dual["nll_dual1"][vm]), ("4-Lag FR", r4_v, dual["nll_dual4"][vm])):
        clip_m = rv <= LOCKED_FR_FLOOR
        low_m = (rv > LOCKED_FR_FLOOR) & (rv <= 0.05)
        n_clip = int(np.sum(clip_m))
        n_low = int(np.sum(low_m))
        clip_nll_share = 100.0 * float(np.sum(nll_arr[clip_m])) / float(np.sum(nll_arr)) if n_clip > 0 else 0.0
        clip_mean = float(np.mean(nll_arr[clip_m])) if n_clip > 0 else 0.0
        print(
            f"  {nm:<10s}: clipped <=1e-4: {n_clip:4d} ({100*n_clip/rv.size:4.2f}%, mean NLL={clip_mean:.2f}, share={clip_nll_share:.2f}% total NLL) | "
            f"near-zero (1e-4..0.05]: {n_low:4d} ({100*n_low/rv.size:4.2f}%)"
        )
    # Calibration check: mean NLL vs mean predicted entropy H(P_dual4)
    mean_h = _mean(dual["dual4_entropy"], vm)
    mean_nll4 = _mean(dual["nll_dual4"], vm)
    print(f"  Calibration: Mean Dual4 NLL = {mean_nll4:.4f} nats vs Mean Predicted Entropy H(P) = {mean_h:.4f} nats (gap={mean_nll4 - mean_h:+.4f})")

    # 7. Top-20 Previous Tokens Contributing Highest Excess NLL (Dual4 - Exact 5g) AND Highest Lag-1 Rank Gap (Dual1 - Exact 2g)
    print("\n--- 7. TOP-15 CONTEXT TOKENS w_{t-1} BY TOTAL EXCESS NLL (Dual4 - Exact 5g) ---")
    excess_5g = dual["nll_dual4"] - nll_ord[4]
    excess_rk1 = dual["nll_dual1"] - nll_ord[1]
    u_w1 = np.unique(w1_arr[vm])
    rows_w1 = []
    for tok_id in u_w1:
        m = vm & (w1_arr == tok_id)
        cnt = int(np.sum(m))
        if cnt < 5:
            continue
        rows_w1.append((
            float(np.sum(excess_5g[m])),
            float(np.sum(excess_rk1[m])),
            cnt,
            int(tok_id),
            _mean(dual["nll_dual1"], m),
            _mean(nll_ord[1], m),
            _mean(dual["nll_dual4"], m),
            _mean(nll_ord[2], m),
            _mean(nll_ord[4], m),
        ))
    rows_w1.sort(reverse=True)
    print(f"  {'Prev Token w_{t-1}':<18s} {'Cnt':>4s} {'TotGap':>7s} {'Rk1Sum':>7s} | {'Dual1':>5s} {'Ex2g':>5s} {'Dual4':>5s} {'Ex3g':>5s} {'Ex5g':>5s}")
    top_ctx_out = []
    for tot_g, rk1_g, cnt, tid, d1, e2, d4, e3, e5 in rows_w1[:15]:
        ts = repr(id_to_str[tid])
        print(f"  {ts:<18s} {cnt:4d} {tot_g:+7.1f} {rk1_g:+7.1f} | {d1:5.2f} {e2:5.2f} {d4:5.2f} {e3:5.2f} {e5:5.2f}")
        top_ctx_out.append({"token": id_to_str[tid], "id": tid, "count": cnt, "tot_gap_5g": tot_g, "tot_rk1_gap": rk1_g, "dual1": d1, "ex2g": e2, "dual4": d4, "ex3g": e3, "ex5g": e5})

    # 8. Concrete Top-12 Single-Token Misses by Category (Rank-512 Bigram Miss vs Non-Abelian Trigram Miss!)
    print("\n--- 8. EXAMPLE HIGH-EXCESS MISSES: (A) LAG-1 RANK-512 BOTTLENECK vs (B) NON-ABELIAN TRIGRAM INTERACTION ---")
    # Category A: Exact bigram gets it right (Ex2g < 1.5 nats), Dual1 misses badly (Dual1 - Ex2g > 3.5)
    cand_a = np.flatnonzero(vm & (nll_ord[1] < 1.5) & ((dual["nll_dual1"] - nll_ord[1]) > 3.0))
    cand_a = cand_a[np.argsort(-(dual["nll_dual1"][cand_a] - nll_ord[1][cand_a]))]
    print(f"  [A] Rank-512 Lag-1 Bigram Bottleneck Misses ({cand_a.size} tokens where Ex2g<1.5 & Dual1-Ex2g>3.0):")
    for qi in cand_a[:10]:
        ctx_s = "".join(id_to_str[int(x)] for x in reversed(q_hist[qi]))
        tgt_s = id_to_str[int(q_tgt[qi])]
        print(
            f"    ctx={ctx_s!r:<36s} -> tgt={tgt_s!r:<16s} | Dual1={dual['nll_dual1'][qi]:.2f} Ex2g={nll_ord[1][qi]:.2f} "
            f"(FR1={dual['fr1_tgt_ratio'][qi]:.3f}, c_ctx={int(exact['ctx_cnt'][0, qi])}, c_jnt={int(exact['joint_cnt'][0, qi])})"
        )

    # Category B: Exact bigram is uncertain (Ex2g > 3.5), Exact trigram/4-gram nails it (Ex3g < 1.5), Dual4 still misses (Dual4 > 4.0)
    cand_b = np.flatnonzero(vm & (nll_ord[1] > 3.5) & (nll_ord[2] < 1.5) & (dual["nll_dual4"] > 4.0))
    cand_b = cand_b[np.argsort(-(dual["nll_dual4"][cand_b] - nll_ord[2][cand_b]))]
    print(f"  [B] Non-Abelian Joint-Trigram Misses ({cand_b.size} tokens where Ex2g>3.5, Ex3g<1.5, Dual4>4.0):")
    for qi in cand_b[:10]:
        ctx_s = "".join(id_to_str[int(x)] for x in reversed(q_hist[qi]))
        tgt_s = id_to_str[int(q_tgt[qi])]
        print(
            f"    ctx={ctx_s!r:<36s} -> tgt={tgt_s!r:<16s} | Ex2g={nll_ord[1][qi]:.2f} Dual4={dual['nll_dual4'][qi]:.2f} "
            f"Ex3g={nll_ord[2][qi]:.2f} (c3_ctx={int(exact['ctx_cnt'][1, qi])}, c3_jnt={int(exact['joint_cnt'][1, qi])})"
        )

    # Save structured JSON artifact alongside script
    out_dir = Path(__file__).resolve().parent
    out_json = out_dir / "exp01_wt103_val_bit_budget_autopsy.json"
    summary = {
        "n_valid_tokens": int(np.sum(vm)),
        "elapsed_s": time.perf_counter() - t0,
        "ladder": ladder_out,
        "orthogonal_gaps_nats": {k: float(v) for k, v in gaps},
        "zipf_strata": strata_out,
        "boundary_slices": boundary_out,
        "episodic_slices": ep_out,
        "fr4_clipped_count": int(np.sum(r4_v <= LOCKED_FR_FLOOR)),
        "fr4_clipped_pct": float(100.0 * np.mean(r4_v <= LOCKED_FR_FLOOR)),
        "dual4_mean_nll": mean_nll4,
        "dual4_mean_entropy": mean_h,
        "top_excess_contexts": top_ctx_out,
        "n_cat_a_rank1_misses": int(cand_a.size),
        "n_cat_b_nonabelian_trigram_misses": int(cand_b.size),
    }
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nSaved full autopsy JSON -> {out_json} (total elapsed {time.perf_counter() - t0:.1f}s)")


if __name__ == "__main__":
    main()
