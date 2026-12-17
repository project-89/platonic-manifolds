"""Build true Directed Jordan-Wielandt Coherence Capital atlases + Non-Abelian O(128) Gauge operators
from the locked 100M Chemistry & Broader Science PMC draws (zero SVD, zero NNs, zero LLM weights).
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
import scipy.sparse as sp
from scipy.special import i0e, i1e
from tokenizers import Tokenizer

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import ctypes as ct

from experiments.build_platonic_atlas_v2 import build_shifted_ppmi_win5
from zero_nn.procrustes_gauge import fit_trigram_gauge_operators
from zero_nn.sparse_coherence_capital import (
    SparseDirectedCoherenceCapitalBath,
    insert_online_sparse_directed_coherence_capital,
    solve_sparse_directed_coherence_capital,
)

WINDOW_CPP = ROOT / "experiments/molecular_2d_literature/window.cpp"


def compile_window(lib_path: Path) -> None:
    subprocess.run(
        ["clang++", "-std=c++17", "-O3", "-ffp-contract=off", "-fPIC", "-shared", str(WINDOW_CPP), "-o", str(lib_path)],
        check=True,
    )


def count_window5(lib_path: Path, ids: np.ndarray, ends: np.ndarray, v: int = 50257) -> sp.csr_matrix:
    a = np.ascontiguousarray(ids, dtype=np.uint16)
    b = np.ascontiguousarray(ends, dtype=np.int32)
    if a.max() >= v or b[0] <= 0 or b[-1] != len(a) or (np.diff(b) <= 0).any():
        raise ValueError("Invalid token or article boundaries")
    fn = ct.CDLL(str(lib_path))
    ip, fp = ct.POINTER(ct.c_int), ct.POINTER(ct.c_float)
    rows, cols, vals = ip(), ip(), fp()
    fn.count5.argtypes = [ct.c_int, ct.c_void_p, ct.c_int, ct.c_void_p, ct.c_int,
                          ct.POINTER(ip), ct.POINTER(ip), ct.POINTER(fp)]
    fn.count5.restype = ct.c_void_p
    fn.release_counts.argtypes = [ct.c_void_p]
    fn.release_counts.restype = None
    h = fn.count5(v, a.ctypes.data, len(a), b.ctypes.data, len(b), ct.byref(rows), ct.byref(cols), ct.byref(vals))
    try:
        indptr = np.ctypeslib.as_array(rows, (v + 1,)).copy()
        k = int(indptr[-1])
        data = np.ctypeslib.as_array(vals, (k,)).copy()
        idx = np.ctypeslib.as_array(cols, (k,)).copy()
        return sp.csr_matrix((data, idx, indptr), shape=(v, v))
    finally:
        fn.release_counts(h)

VOCAB = 50257
DIM_TOTAL = 256       # 128D speaking fiber U_out + 128D listening fiber W_in
CC_P = 0.5
CC_STEPS = 60
K_OP = 2000
MIN_COUNT_OP = 50
REG_LAM_PROC = 25.0
SEED = 892201
TERMS = ("ortho", "meta", "para")
CUES = ("ring", "benzene", "phenyl", "aromatic", "substituted", "halogen", "substituent")
DRAWS = (("chemistry", "a"), ("chemistry", "b"), ("general", "a"), ("general", "b"))
L6_CORPUS_MANIFEST_SHA256 = "f220c07b3ce0ef0588dcc95a6be32215be80909bb8b4e4cd5586e148b75f1667"


def digest(path: Path) -> str:
    with path.open("rb") as f:
        return file_digest(f, "sha256").hexdigest()


def verify_manifest(folder: Path) -> None:
    manifest = json.loads((folder / "manifest.json").read_bytes())
    for name, expected in manifest.items():
        if digest(folder / name) != expected:
            raise ValueError(f"SHA-256 mismatch in {folder}: {name}")


def insert_article_boundaries(tokens: np.ndarray, ends: np.ndarray) -> np.ndarray:
    """Insert sentinel -1 after each article so zero trigrams cross article boundaries."""
    n_tok = len(tokens)
    n_docs = len(ends)
    out = np.full(n_tok + n_docs, -1, dtype=np.int32)
    # Compute destination offset for each article slice.
    starts = np.r_[0, ends[:-1]]
    dst = 0
    for s, e in zip(starts, ends):
        ln = int(e - s)
        out[dst : dst + ln] = tokens[s:e]
        dst += ln + 1
    return out


def _find_sequence_starts(tokens: np.ndarray, ends: np.ndarray, seq: list[int], alpha_mask: np.ndarray) -> np.ndarray:
    """Exact M2D-L10 occurrence matcher: complete lowercase space-prefixed token span within one article."""
    n = len(seq)
    loc = np.flatnonzero(tokens == seq[0])
    loc = loc[loc + n <= len(tokens)]
    for i, tid in enumerate(seq[1:], 1):
        loc = loc[tokens[loc + i] == tid]
    stop = ends[np.searchsorted(ends, loc, side="right")]
    tail = tokens[np.minimum(loc + n, len(tokens) - 1)]
    return loc[(loc + n <= stop) & ((loc + n == stop) | ~alpha_mask[tail])]


def insert_living_clr_sparse_directed(
    M_out_cross: sp.csr_matrix,
    M_in_cross: sp.csr_matrix,
    bath: SparseDirectedCoherenceCapitalBath,
    *,
    top_k: int = 25,
    clr_steps: int = 8,
    query_steps: int = 25,
) -> tuple[np.ndarray, float]:
    """Living CLR query-edge plasticity (dK/dt != 0) on top-k context couplings with 0.0 anchor drift.

    Evolves query-to-anchor coupling weights K_e via exact Bessel CLR
      dK_e = (c_e * I_1(K_e)/I_0(K_e) - 2 K_e / r_e) / 8
    while holding all bath anchor coordinates strictly frozen, re-settling query orientation
    on S^{d-1} x S^{d-1} after each coupling update. Returns (Z_concat_living, mean_rel_edge_motion).
    """
    M_out = M_out_cross.tocsr()
    M_in = M_in_cross.tocsr()
    m_rows, V = M_out.shape
    rdim = bath.U_out.shape[1]
    z_out = np.zeros((m_rows, 2 * rdim), dtype=np.float64)
    rel_motions = []

    def _top_k_row(row_csr: sp.csr_matrix) -> tuple[np.ndarray, np.ndarray]:
        idx = row_csr.indices
        val = row_csr.data.astype(np.float64)
        pos = val > 0.0
        idx, val = idx[pos], val[pos]
        if len(val) > top_k:
            keep = np.argpartition(-val, top_k - 1)[:top_k]
            idx, val = idx[keep], val[keep]
        return idx, val

    for i in range(m_rows):
        idx_o, k_o = _top_k_row(M_out.getrow(i))
        idx_i, k_i = _top_k_row(M_in.getrow(i))
        k_o0, k_i0 = k_o.copy(), k_i.copy()
        r_o = float(max(len(k_o), 1))
        r_i = float(max(len(k_i), 1))

        def _settle(ko_cur: np.ndarray, ki_cur: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
            ro_m = sp.csr_matrix((ko_cur, ([0] * len(idx_o), idx_o)), shape=(1, V), dtype=np.float64)
            ri_m = sp.csr_matrix((ki_cur, ([0] * len(idx_i), idx_i)), shape=(1, V), dtype=np.float64)
            zq, uq, wq = insert_online_sparse_directed_coherence_capital(ro_m, ri_m, bath, query_steps=query_steps)
            return zq[0], uq[0], wq[0]

        zq, uq, wq = _settle(k_o, k_i)
        for _ in range(clr_steps):
            if len(k_o) > 0:
                c_o = bath.W_in[idx_o].astype(np.float64) @ uq
                rg_o = np.where(k_o > 1e-12, i1e(k_o) / np.maximum(i0e(k_o), 1e-30), 0.0)
                k_o = np.maximum(k_o + (c_o * rg_o - 2.0 * k_o / r_o) / 8.0, 0.0)
            if len(k_i) > 0:
                c_i = bath.U_out[idx_i].astype(np.float64) @ wq
                rg_i = np.where(k_i > 1e-12, i1e(k_i) / np.maximum(i0e(k_i), 1e-30), 0.0)
                k_i = np.maximum(k_i + (c_i * rg_i - 2.0 * k_i / r_i) / 8.0, 0.0)
            zq, uq, wq = _settle(k_o, k_i)

        z_out[i] = zq
        k0_all = np.concatenate([k_o0, k_i0])
        kf_all = np.concatenate([k_o, k_i])
        denom = float(np.linalg.norm(k0_all))
        if denom > 1e-12:
            rel_motions.append(float(np.linalg.norm(kf_all - k0_all) / denom))

    return z_out, (float(np.mean(rel_motions)) if rel_motions else 0.0)


def build_context_disambiguation_rows(
    tokens: np.ndarray,
    ends: np.ndarray,
    tok: Tokenizer,
    m_dir: sp.csr_matrix,
    r_sum_glob: np.ndarray,
    c_sum_glob: np.ndarray,
    total_w_glob: float,
    shift_k: float = 5.0,
    n_rand_seeds: int = 16,
) -> dict:
    """Extract ring-context vs random-context sparse PPMI rows for ortho/meta/para (B5).

    Strictly masks ONLY exact matched cue token spans (not generic subword pieces globally).
    """
    starts = np.r_[0, ends[:-1]]
    vocab_strs = [tok.decode([i], skip_special_tokens=False) for i in range(VOCAB)]
    alpha_mask = np.array([w[:1].isalpha() for w in vocab_strs], dtype=bool)

    term_seqs = {w: tok.encode(" " + w, add_special_tokens=False).ids for w in TERMS}
    cue_seqs = {w: tok.encode(" " + w, add_special_tokens=False).ids for w in CUES}
    cue_hits = {w: _find_sequence_starts(tokens, ends, seq, alpha_mask) for w, seq in cue_seqs.items()}

    # Mark ONLY exact matched cue spans in the token stream so unrelated subword pieces are preserved.
    is_cue_pos = np.zeros(len(tokens), dtype=bool)
    for cw, hits_c in cue_hits.items():
        clen = len(cue_seqs[cw])
        for offset in range(clen):
            is_cue_pos[hits_c + offset] = True

    log_tot = float(np.log(max(total_w_glob, 1.0)))
    log_shift = float(np.log(shift_k))
    log_r_glob = np.log(np.maximum(r_sum_glob, 1e-12))
    log_c_glob = np.log(np.maximum(c_sum_glob, 1e-12))

    def _rows_for_positions(pos_arr: np.ndarray, span_len: int) -> tuple[sp.csr_matrix, sp.csr_matrix]:
        out_acc: dict[int, float] = {}
        in_acc: dict[int, float] = {}
        doc_ids = np.searchsorted(ends, pos_arr, side="right")
        for p, d in zip(pos_arr, doc_ids):
            p_int = int(p)
            d_lo = int(starts[d])
            d_hi = int(ends[d])
            # Outgoing window +1..+5 after span end
            after = p_int + span_len
            for k in range(5):
                idx = after + k
                if idx >= d_hi:
                    break
                if not is_cue_pos[idx]:
                    tid = int(tokens[idx])
                    out_acc[tid] = out_acc.get(tid, 0.0) + 1.0 / (k + 1)
            # Incoming window -5..-1 before span start
            for k in range(5):
                idx = p_int - 1 - k
                if idx < d_lo:
                    break
                if not is_cue_pos[idx]:
                    tid = int(tokens[idx])
                    in_acc[tid] = in_acc.get(tid, 0.0) + 1.0 / (k + 1)

        def _to_ppmi_row(acc: dict[int, float], is_out: bool) -> sp.csr_matrix:
            if not acc:
                return sp.csr_matrix((1, VOCAB), dtype=np.float64)
            row_tot = float(sum(acc.values()))
            log_row = float(np.log(max(row_tot, 1e-12)))
            cols, vals = [], []
            # Scale local row to match global PPMI calibration using global column/row marginals
            # (equivalently compute shifted PPMI on normalized conditional probabilities p(c|term)/p(c)).
            for tid, cnt in sorted(acc.items()):
                marg = log_c_glob[tid] if is_out else log_r_glob[tid]
                pmi = float(np.log(cnt)) - log_row + log_tot - marg - log_shift
                if pmi > 0.0:
                    cols.append(tid)
                    vals.append(pmi)
            return sp.csr_matrix((vals, ([0] * len(cols), cols)), shape=(1, VOCAB), dtype=np.float64)

        return _to_ppmi_row(out_acc, True), _to_ppmi_row(in_acc, False)

    ring_out_rows, ring_in_rows = [], []
    rand_out_by_seed = [[] for _ in range(n_rand_seeds)]
    rand_in_by_seed = [[] for _ in range(n_rand_seeds)]
    counts_info = {}

    rng = np.random.default_rng(SEED + 55)
    for w in TERMS:
        seq = term_seqs[w]
        hits = _find_sequence_starts(tokens, ends, seq, alpha_mask)
        doc_ids = np.searchsorted(ends, hits, side="right")
        left = np.maximum(hits - 12, starts[doc_ids])
        right = np.minimum(hits + len(seq) + 12, ends[doc_ids])
        near_any = np.zeros(len(hits), dtype=bool)
        for cw in CUES:
            ch = cue_hits[cw]
            clen = len(cue_seqs[cw])
            has_c = np.searchsorted(ch, right - clen, side="right") > np.searchsorted(ch, left)
            near_any |= has_c
        ring_hits = hits[near_any]
        counts_info[w] = {"total_hits": int(len(hits)), "ring_hits": int(len(ring_hits))}
        ro, ri = _rows_for_positions(ring_hits, len(seq))
        ring_out_rows.append(ro)
        ring_in_rows.append(ri)
        for si in range(n_rand_seeds):
            sub = rng.choice(hits, size=len(ring_hits), replace=False) if len(ring_hits) > 0 else hits[:0]
            rro, rri = _rows_for_positions(sub, len(seq))
            rand_out_by_seed[si].append(rro)
            rand_in_by_seed[si].append(rri)

    return {
        "counts": counts_info,
        "ring_out": sp.vstack(ring_out_rows, format="csr"),
        "ring_in": sp.vstack(ring_in_rows, format="csr"),
        "rand_out": [sp.vstack(rows, format="csr") for rows in rand_out_by_seed],
        "rand_in": [sp.vstack(rows, format="csr") for rows in rand_in_by_seed],
    }


def build_one_draw(
    corpus_dir: Path,
    tok_path: Path,
    window_so: Path,
    domain: str,
    rep: str,
    out_dir: Path,
) -> dict:
    t0 = time.monotonic()
    key = f"100{rep}_{domain}"
    npz_path = corpus_dir / f"{domain}_{rep}.npz"
    with np.load(npz_path) as z:
        tokens = z["token"][: 100_000_000].astype(np.uint16, copy=False)
        e = z["end"]
        ends = np.r_[e[e < len(tokens)], len(tokens)].astype(np.int32)
    assert len(tokens) == 100_000_000 and (np.diff(ends) > 0).all()
    freq = np.bincount(tokens, minlength=VOCAB).astype(np.int64)

    # 1. Exact directed window-5 co-occurrences -> shifted PPMI.
    c_dir = count_window5(window_so, tokens, ends, v=VOCAB)
    r_sum_glob = np.asarray(c_dir.sum(axis=1)).ravel().astype(np.float64)
    c_sum_glob = np.asarray(c_dir.sum(axis=0)).ravel().astype(np.float64)
    total_w_glob = float(r_sum_glob.sum())
    m_dir = build_shifted_ppmi_win5(c_dir, shift_k=5.0)
    del c_dir
    t_ppmi = time.monotonic() - t0
    print(f"[{key}] M_dir shape={m_dir.shape} nnz={m_dir.nnz:,} ({t_ppmi:.1f}s)", flush=True)

    # 2. True Directed Jordan-Wielandt Coherence Capital ascent (0 SVD, 0 fixed-gamma).
    t1 = time.monotonic()
    z_concat, bath = solve_sparse_directed_coherence_capital(
        m_dir,
        dim=DIM_TOTAL,
        p=CC_P,
        steps=CC_STEPS,
        inner_steps=2,
        seed=SEED,
        degree_norm=False,
        dtype=np.float32,
    )
    if not bath.monotone_legal:
        raise RuntimeError(f"[{key}] Coherence Capital step violated monotone legality!")
    print(
        f"[{key}] CC_dirJW done in {time.monotonic()-t1:.1f}s: "
        f"pr_jw={bath.pr_jw:.2f}, gamma_self={bath.gamma_self:.1f}, "
        f"accepted={bath.n_accepted_steps}, monotone={bath.monotone_legal}",
        flush=True,
    )

    # 3. Fit non-Abelian O(128) Procrustes gauge operators (+ matched Abelian & Permuted nulls)
    #    with article-boundary sentinel -1.
    t2 = time.monotonic()
    top_k_ids = np.argsort(-freq)[:K_OP]
    stream_bounded = insert_article_boundaries(tokens, ends)
    bank_fwd = fit_trigram_gauge_operators(
        stream_bounded,
        bath.U_out,
        bath.U_out,
        top_k_ids,
        reg_lam_proc=REG_LAM_PROC,
        reg_lam_ridge=REG_LAM_PROC,
        min_count=MIN_COUNT_OP,
        perm_seed=SEED + 11,
        boundary_token_id=-1,
        reverse=False,
    )
    bank_bwd = fit_trigram_gauge_operators(
        stream_bounded,
        bath.W_in,
        bath.W_in,
        top_k_ids,
        reg_lam_proc=REG_LAM_PROC,
        reg_lam_ridge=REG_LAM_PROC,
        min_count=MIN_COUNT_OP,
        perm_seed=SEED + 12,
        boundary_token_id=-1,
        reverse=True,
    )
    del stream_bounded
    print(
        f"[{key}] Gauge banks done in {time.monotonic()-t2:.1f}s: "
        f"fwd_fitted={bank_fwd.n_ops_fitted} orth={bank_fwd.max_orth_err_procrustes:.2e} "
        f"comm_proc={bank_fwd.max_commutator_procrustes_top32:.3f} "
        f"comm_ab={bank_fwd.max_commutator_abelian_top32:.2e}",
        flush=True,
    )

    # 4. B5: Context-settled sense disambiguation: BOTH frozen-coupling insertion AND living CLR (dK/dt != 0).
    b5_payload = {}
    if domain == "chemistry":
        tok = Tokenizer.from_file(str(tok_path))
        ctx = build_context_disambiguation_rows(
            tokens, ends, tok, m_dir, r_sum_glob, c_sum_glob, total_w_glob, shift_k=5.0, n_rand_seeds=16
        )
        z_ring_frozen, u_ring, w_ring = insert_online_sparse_directed_coherence_capital(
            ctx["ring_out"], ctx["ring_in"], bath, query_steps=25
        )
        z_ring_clr, clr_motion_ring = insert_living_clr_sparse_directed(
            ctx["ring_out"], ctx["ring_in"], bath, top_k=25, clr_steps=8, query_steps=25
        )
        z_rand_frozen_list = []
        z_rand_clr_list = []
        clr_motions_rand = []
        for ro, ri in zip(ctx["rand_out"], ctx["rand_in"]):
            zr_f, _, _ = insert_online_sparse_directed_coherence_capital(ro, ri, bath, query_steps=25)
            zr_c, m_c = insert_living_clr_sparse_directed(ro, ri, bath, top_k=25, clr_steps=8, query_steps=25)
            z_rand_frozen_list.append(zr_f)
            z_rand_clr_list.append(zr_c)
            clr_motions_rand.append(m_c)
        b5_payload = {
            "b5_counts": ctx["counts"],
            "b5_clr_rel_motion_ring": float(clr_motion_ring),
            "b5_clr_rel_motion_rand_mean": float(np.mean(clr_motions_rand)),
            "b5_z_ring_frozen": z_ring_frozen.astype(np.float32),
            "b5_z_ring_clr": z_ring_clr.astype(np.float32),
            "b5_u_ring": u_ring.astype(np.float32),
            "b5_w_ring": w_ring.astype(np.float32),
            "b5_z_rand_frozen": np.stack(z_rand_frozen_list, axis=0).astype(np.float32),
            "b5_z_rand_clr": np.stack(z_rand_clr_list, axis=0).astype(np.float32),
        }
        print(
            f"[{key}] B5 frozen+living CLR done: {ctx['counts']} "
            f"clr_motion_ring={clr_motion_ring:.4f}",
            flush=True,
        )

    del tokens, ends, m_dir

    # Save compact atlas + gauge banks.
    atlas_path = out_dir / f"{key}_cc_atlas.npz"
    save_dict = {
        "Z_concat": bath.Z_concat.astype(np.float32),
        "U_out": bath.U_out.astype(np.float32),
        "W_in": bath.W_in.astype(np.float32),
        "C_jw": bath.C_jw.astype(np.float64),
        "has_out": bath.has_out,
        "has_in": bath.has_in,
        "freq": freq,
        "gamma_self": np.array(bath.gamma_self, dtype=np.float64),
        "n_eff": np.array(bath.n_eff, dtype=np.int64),
        "I_phi": np.array(bath.I_phi, dtype=np.float64),
        "pr_jw": np.array(bath.pr_jw, dtype=np.float64),
        "tok_to_slot": bank_fwd.tok_to_slot,
        "R_fwd_proc": bank_fwd.R_procrustes,
        "R_bwd_proc": bank_bwd.R_procrustes,
        "R_fwd_ab": bank_fwd.R_abelian,
        "R_bwd_ab": bank_bwd.R_abelian,
        "R_fwd_perm": bank_fwd.R_permuted,
        "R_bwd_perm": bank_bwd.R_permuted,
    }
    if b5_payload:
        for k in ("b5_z_ring_frozen", "b5_z_ring_clr", "b5_u_ring", "b5_w_ring", "b5_z_rand_frozen", "b5_z_rand_clr"):
            save_dict[k] = b5_payload[k]
    np.savez_compressed(atlas_path, **save_dict)

    summary = {
        "key": key,
        "domain": domain,
        "rep": rep,
        "dim_total": DIM_TOTAL,
        "p": CC_P,
        "steps": CC_STEPS,
        "n_eff": int(bath.n_eff),
        "pr_jw": float(bath.pr_jw),
        "gamma_self": float(bath.gamma_self),
        "I_phi": float(bath.I_phi),
        "monotone_legal": bool(bath.monotone_legal),
        "n_accepted_steps": int(bath.n_accepted_steps),
        "n_ops_fitted_fwd": int(bank_fwd.n_ops_fitted),
        "n_ops_fitted_bwd": int(bank_bwd.n_ops_fitted),
        "max_orth_err_proc_fwd": float(bank_fwd.max_orth_err_procrustes),
        "max_orth_err_proc_bwd": float(bank_bwd.max_orth_err_procrustes),
        "max_orth_err_ab_fwd": float(bank_fwd.max_orth_err_abelian),
        "max_comm_proc_fwd": float(bank_fwd.max_commutator_procrustes_top32),
        "max_comm_ab_fwd": float(bank_fwd.max_commutator_abelian_top32),
        "b5_counts": b5_payload.get("b5_counts", {}),
        "b5_clr_rel_motion_ring": b5_payload.get("b5_clr_rel_motion_ring"),
        "b5_clr_rel_motion_rand_mean": b5_payload.get("b5_clr_rel_motion_rand_mean"),
        "atlas_sha256": digest(atlas_path),
        "elapsed_s": time.monotonic() - t0,
    }
    with (out_dir / f"{key}_meta.json").open("x") as f:
        json.dump(summary, f, sort_keys=True, indent=1, allow_nan=False)
        f.write("\n")
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("corpus_dir", type=Path)
    ap.add_argument("tok_path", type=Path)
    ap.add_argument("out_dir", type=Path)
    ap.add_argument("--draws", nargs="+", default=["chemistry_a", "chemistry_b", "general_a", "general_b"])
    args = ap.parse_args()

    verify_manifest(args.corpus_dir)
    if digest(args.corpus_dir / "manifest.json") != L6_CORPUS_MANIFEST_SHA256:
        raise ValueError(
            f"Corpus manifest mismatch: expected locked L6/L9/L10 crosswidth corpus {L6_CORPUS_MANIFEST_SHA256}, "
            f"got {digest(args.corpus_dir / 'manifest.json')}"
        )
    args.out_dir.mkdir(parents=True, exist_ok=False)
    win_so = args.out_dir / "window.so"
    compile_window(win_so)

    summaries = {}
    for item in args.draws:
        domain, rep = item.split("_")
        summaries[item] = build_one_draw(args.corpus_dir, args.tok_path, win_so, domain, rep, args.out_dir)

    with (args.out_dir / "build_summary.json").open("x") as f:
        json.dump(summaries, f, sort_keys=True, indent=1, allow_nan=False)
        f.write("\n")
    manifest = {
        p.name: digest(p) for p in sorted(args.out_dir.iterdir()) if p.is_file() and p.suffix != ".so"
    }
    with (args.out_dir / "manifest.json").open("x") as f:
        json.dump(manifest, f, sort_keys=True, indent=1, allow_nan=False)
        f.write("\n")


if __name__ == "__main__":
    main()
