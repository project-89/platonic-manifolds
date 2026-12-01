"""
zero_nn.multimodel_geometric_harvesting — Multi-Model Black-Box Geometric Harvesting,
Multi-Step Loop-Closure Coherence, and Zero-Backprop Natural-Language Operator Discovery
========================================================================================
Pure NumPy/SciPy implementation (ZERO neural networks, ZERO backprop, ZERO SGD,
ZERO white-box teacher weights/logits, ZERO ground-truth labels):

  1. `score_donor_sector_coherence`: Single-pass (`0` extra LLM draws) verifier-free
     coherence scoring combining 1-step forward determinism, 1-step backward orthogonal
     bijectivity, polar-Procrustes orthogonal operator self-consistency, 2-step
     composition consistency, closed-loop holonomy defect, and Coherence-Capital
     non-collapse (coverage × state-change × participation-ratio diversity).
  2. `harvest_multimodel_geometric_bundle`: Unsupervised per-sector geometric donor
     selection (`winner_s = argmax_d Q_{d,s}`) AND precision-weighted cross-donor
     polar-Procrustes fusion (`R_fused(s, m) = Polar(sum_d tau_{d,s} M^{(d)}_{s,m})`),
     stitching the cleanest geometric organs from heterogeneous black-box models into
     one compact pure-physics Zero-NN Fiber Bundle.
  3. `discover_prose_gauge_operators` & `rollout_prose_subspace_fold`: Zero-backprop
     unsupervised discovery of transparent English narrative filler clauses (`R = I`,
     Module 25 Thm 4a) vs. curved non-Abelian action clauses (`R ∈ O(D)`, Module 25
     Thm 3) directly from raw messy English text streams, with exact subspace-factored
     `I_base ⊕ Q_fiber` folding (`0.0e+00` base radar drift, Module 25 Thm 4b) across
     unseen paraphrased long-context prose stories.
"""

from __future__ import annotations

from collections import Counter
import math
from typing import Any, Callable, Dict, Hashable, List, Optional, Sequence, Tuple

import numpy as np

from .gauge_coherence_capital import (
    apply_subspace_factored_gauge_fold,
    discover_gauge_operators_from_stream,
)
from .nematic_lohe import row_l2_normalize
from .trace_manifold_transfer import (
    _deterministic_kmeans_sphere,
    _polar_orth_canonical,
    fit_sector_step_procrustes_bank,
)
from .unsupervised_fiber_transfer import discover_unsupervised_transition_fiber


# ---------------------------------------------------------------------------
# 1. Single-Pass Multi-Step Algebraic & Loop-Closure Coherence Scorer
# ---------------------------------------------------------------------------
def _multistart_sphere_kmeans(
    X: np.ndarray,
    n_clusters: int,
    n_restarts: int = 16,
    n_iter: int = 35,
    base_seed: int = 15010,
) -> Tuple[np.ndarray, np.ndarray]:
    X_u = row_l2_normalize(np.asarray(X, dtype=np.float64))
    K = max(1, min(int(n_clusters), X_u.shape[0]))
    best_obj = -1e18
    best_pair: Optional[Tuple[np.ndarray, np.ndarray]] = None
    for r in range(n_restarts):
        cents, labels = _deterministic_kmeans_sphere(X_u, n_clusters=K, n_iter=n_iter, seed=base_seed + r)
        n_uniq = len(set(labels.tolist()))
        obj = float(np.sum(np.max(X_u @ cents.T, axis=1))) + 1000.0 * float(n_uniq)
        if obj > best_obj:
            best_obj = obj
            best_pair = (cents, labels)
    assert best_pair is not None
    return best_pair


def _tie_top1_hit(scores: np.ndarray, target_idx: int) -> float:
    mx = float(np.max(scores))
    tied = np.where(scores >= mx - 1e-12)[0]
    return (1.0 / float(len(tied))) if int(target_idx) in tied else 0.0


def score_donor_sector_coherence(
    transitions: Sequence[Tuple[int, int, Hashable, Hashable]],
    n_sectors: int,
    n_moves: int = 4,
    expected_steps_by_sector: Optional[Sequence[int]] = None,
    paths_2step: Optional[Sequence[Tuple[int, int, int, Hashable, Hashable]]] = None,
    closed_loops: Optional[Sequence[Tuple[int, Sequence[int], Hashable]]] = None,
    fiber_dim: int = 24,
    cc_steps: int = 60,
    prior_strength: float = 2.0,
    power: float = 4.0,
    min_tau: float = 0.01,
    seed: int = 15001,
) -> Dict[str, Any]:
    """
    Score each unsupervised sector `s in 0..n_sectors-1` of a single black-box donor
    strictly from ONE single-draw (`temp = 0.0`) pass — ZERO extra LLM calls, ZERO
    ground-truth labels!

    Combines:
      1. Forward functional determinism `D_s`: repeated `(move, src) -> dst` agreement.
      2. Backward orthogonal bijectivity `B_s`: repeated `(move, dst) -> src` agreement.
      3. Polar-Procrustes orthogonal operator self-consistency `F_orth_s`: exact top-1
         reconstruction of the donor's own transitions under canonical `O(D)` operators
         fitted on its unsupervised Coherence Capital state fiber `Z_CC`.
      4. Optional 2-step composition fidelity `P2_orth_s` & cross-prompt 2-step agreement
         `P2_det_s` (from consecutive pairs `(m1, m2, s0 -> s2)` in the same single pass).
      5. Optional closed-loop holonomy defect `mean ||R_{m_k} ... R_{m_1} z_0 - z_0||_2`
         whenever a trajectory returns to a previously visited state.
      6. Coherence-Capital non-collapse gate `parse_cov_s * non_trivial_s`, ensuring
         unparseable or constant-output (`A -> A`, `PR = 1`) donors cannot fake high
         determinism scores.
    """
    K = int(n_sectors)
    per_sec: Dict[int, List[Tuple[int, Hashable, Hashable]]] = {s: [] for s in range(K)}
    for sec, mid, src, dst in transitions:
        si = int(sec)
        if 0 <= si < K:
            per_sec[si].append((int(mid), src, dst))

    p2_by_sec: Dict[int, List[Tuple[int, int, Hashable, Hashable]]] = {s: [] for s in range(K)}
    if paths_2step is not None:
        for sec, m1, m2, s0, s2 in paths_2step:
            si = int(sec)
            if 0 <= si < K:
                p2_by_sec[si].append((int(m1), int(m2), s0, s2))

    loops_by_sec: Dict[int, List[Tuple[Sequence[int], Hashable]]] = {s: [] for s in range(K)}
    if closed_loops is not None:
        for sec, move_seq, st_anchor in closed_loops:
            si = int(sec)
            if 0 <= si < K and len(move_seq) >= 2:
                loops_by_sec[si].append((list(move_seq), st_anchor))

    sector_scores = np.zeros(K, dtype=np.float64)
    sector_raw_equiv = np.full(K, 0.5, dtype=np.float64)
    sector_taus = np.full(K, float(min_tau), dtype=np.float64)
    sector_details: Dict[int, Dict[str, Any]] = {}
    max_orth_err = 0.0
    all_monotone = True

    for s in range(K):
        recs = per_sec[s]
        n_tr = len(recs)
        exp_steps = int(expected_steps_by_sector[s]) if expected_steps_by_sector is not None else max(n_tr, 1)
        parse_cov = min(1.0, float(n_tr) / max(float(exp_steps), 1.0))

        if n_tr < 2:
            sector_details[s] = {
                "n_transitions": n_tr,
                "expected_steps": exp_steps,
                "parse_coverage": float(parse_cov),
                "det_score": 0.5,
                "bij_score": 0.5,
                "orth_fit_acc": 0.0,
                "orth_fit_cos": 0.0,
                "path2_det_score": None,
                "path2_orth_acc": None,
                "n_closed_loops": 0,
                "mean_loop_holonomy_err": None,
                "loop_closure_score": None,
                "change_rate": 0.0,
                "d_eff_pr": 1.0,
                "op_pr_delta": 1.0,
                "non_trivial_gate": 0.0,
                "raw_equiv": 0.5,
                "shrunk_equiv": 0.5,
                "coherence_score": 0.0,
                "tau": float(min_tau),
                "monotone_legal": True,
            }
            continue

        # 1. Forward determinism & backward bijectivity
        ms_counts: Dict[Tuple[int, Hashable], Counter] = {}
        md_counts: Dict[Tuple[int, Hashable], Counter] = {}
        n_changed = 0
        syms_set = set()
        for mid, src, dst in recs:
            ms_counts.setdefault((mid, src), Counter())[dst] += 1
            md_counts.setdefault((mid, dst), Counter())[src] += 1
            if src != dst:
                n_changed += 1
            syms_set.add(src)
            syms_set.add(dst)

        det_num, det_den = 0.0, 0.0
        for cnt in ms_counts.values():
            tot = sum(cnt.values())
            if tot >= 2:
                det_num += float(cnt.most_common(1)[0][1])
                det_den += float(tot)
        det_score = (det_num / det_den) if det_den > 0.0 else 0.5

        bij_num, bij_den = 0.0, 0.0
        for cnt in md_counts.values():
            tot = sum(cnt.values())
            if tot >= 2:
                bij_num += float(cnt.most_common(1)[0][1])
                bij_den += float(tot)
        bij_score = (bij_num / bij_den) if bij_den > 0.0 else 0.5

        change_rate = float(n_changed) / float(n_tr)
        vocab_s = sorted(syms_set, key=lambda x: str(x))

        # 2. Unsupervised Coherence Capital fiber + canonical O(D) polar Procrustes self-consistency
        if len(vocab_s) >= 2:
            disc_f = discover_unsupervised_transition_fiber(
                [(src, dst) for _m, src, dst in recs],
                vocab_s,
                dim=fiber_dim,
                p=1.0,
                n_steps=cc_steps,
                self_loop=0.5,
                seed=seed + 17 * s,
            )
            Z_f = disc_f["Z_fiber"]
            s2i = disc_f["state_to_idx"]
            d_eff_pr = float(disc_f["d_eff_pr"])
            mono_s = bool(disc_f["monotone_legal"])
            all_monotone = all_monotone and mono_s
            D = Z_f.shape[1]
            I_D = np.eye(D, dtype=np.float64)

            R_ops = np.broadcast_to(I_D, (int(n_moves), D, D)).copy()
            for mid in range(int(n_moves)):
                pairs_m = [(s2i[src], s2i[dst]) for m_i, src, dst in recs if m_i == mid]
                if pairs_m:
                    Zp = Z_f[[a for a, _ in pairs_m]]
                    Zn = Z_f[[b for _, b in pairs_m]]
                    # Column-vector convention z_n ≈ R @ z_p
                    R_ops[mid] = _polar_orth_canonical(Zn.T @ Zp)
                    max_orth_err = max(max_orth_err, float(np.linalg.norm(R_ops[mid].T @ R_ops[mid] - I_D, ord="fro")))

            # 2b. Module 25 Gauge Operator Participation Ratio PR(G_op), G_op[a,b] = <R_a Z_f^T, R_b Z_f^T>_F
            # Exact O(D) conjugation invariant restricted to the active state fiber (eliminating nullspace & -I shift):
            # equals M (e.g. 4.0) for M distinct orthogonal group actions and collapses to 1.0 under rank-1 operator collapse!
            op_acts = np.stack([(R_ops[m] @ Z_f.T).ravel() for m in range(int(n_moves))], axis=0)
            G_op = op_acts @ op_acts.T
            tr_op = float(np.trace(G_op))
            frob2_op = float(np.sum(G_op * G_op))
            op_pr_delta = float((tr_op * tr_op) / frob2_op) if frob2_op > 1e-18 else 1.0

            fit_hits, fit_cos = [], []
            for mid, src, dst in recs:
                if 0 <= mid < int(n_moves):
                    z_pred = R_ops[mid] @ Z_f[s2i[src]]
                    z_true = Z_f[s2i[dst]]
                    fit_cos.append(float(np.dot(z_pred, z_true)))
                    fit_hits.append(_tie_top1_hit(Z_f @ z_pred, s2i[dst]))
            orth_fit_acc = float(np.mean(fit_hits)) if fit_hits else 0.0
            orth_fit_cos = float(np.mean(fit_cos)) if fit_cos else 0.0

            # 3. Optional 2-step algebraic composition consistency & composed operator fidelity
            p2_recs = p2_by_sec[s]
            path2_det_score: Optional[float] = None
            path2_orth_acc: Optional[float] = None
            if len(p2_recs) >= 5:
                p2_counts: Dict[Tuple[int, int, Hashable], Counter] = {}
                p2_hits = []
                for m1, m2, s0, s2 in p2_recs:
                    p2_counts.setdefault((m1, m2, s0), Counter())[s2] += 1
                    if s0 in s2i and s2 in s2i and 0 <= m1 < int(n_moves) and 0 <= m2 < int(n_moves):
                        z_pred2 = R_ops[m2] @ (R_ops[m1] @ Z_f[s2i[s0]])
                        p2_hits.append(_tie_top1_hit(Z_f @ z_pred2, s2i[s2]))
                p2_num, p2_den = 0.0, 0.0
                for cnt in p2_counts.values():
                    tot = sum(cnt.values())
                    if tot >= 2:
                        p2_num += float(cnt.most_common(1)[0][1])
                        p2_den += float(tot)
                if p2_den > 0.0:
                    path2_det_score = p2_num / p2_den
                if p2_hits:
                    path2_orth_acc = float(np.mean(p2_hits))

            # 4. Optional closed-loop holonomy defect ||R_{m_k}...R_{m_1} z0 - z0||_2 & spherical cosine <z_cur, z0>
            loop_errs = []
            loop_cos_vals = []
            for mseq, st_anc in loops_by_sec[s]:
                if st_anc not in s2i:
                    continue
                if all(0 <= int(m) < int(n_moves) for m in mseq):
                    z0 = Z_f[s2i[st_anc]]
                    z_cur = z0.copy()
                    for m in mseq:
                        z_cur = R_ops[int(m)] @ z_cur
                    loop_errs.append(float(np.linalg.norm(z_cur - z0)))
                    loop_cos_vals.append(float(max(0.0, np.dot(z_cur, z0))))
            mean_loop_err = float(np.mean(loop_errs)) if loop_errs else None
            mean_loop_cos = float(np.mean(loop_cos_vals)) if loop_cos_vals else None
        else:
            d_eff_pr = 1.0
            op_pr_delta = 1.0
            mono_s = True
            orth_fit_acc = 0.0
            orth_fit_cos = 0.0
            path2_det_score = None
            path2_orth_acc = None
            loop_errs = []
            mean_loop_err = None
            mean_loop_cos = None

        # Combine geometric coherence terms (100% verifier-free):
        # 1-step determinism, 1-step bijectivity, O(D) polar fit, 2-step composition,
        # and exact spherical closed-loop cosine `max(0, <R_{m_k}...R_{m_1} z0, z0>)` (0 at orthogonal noise, 1 at exact closure).
        terms = [det_score, bij_score, orth_fit_acc]
        if path2_orth_acc is not None:
            terms.append(path2_orth_acc)
        loop_closure_score: Optional[float] = None
        if mean_loop_cos is not None and len(loop_errs) >= 3:
            loop_closure_score = float(mean_loop_cos)
            terms.append(loop_closure_score)
        raw_equiv = float(np.mean(terms))

        # Empirical-Bayes shrinkage based on effective support (repeated pair count + transitions)
        n_eff = float(n_tr) + 0.5 * (det_den + bij_den)
        shrunk_equiv = (n_eff * raw_equiv + float(prior_strength) * 0.5) / (n_eff + float(prior_strength))

        # Coherence-Capital non-collapse gate (Spatial PR + Module 25 Gauge Operator PR):
        # Prevents constant A->A collapse, gibberish parse-fail, AND rank-1 operator collapse (all moves -> same rival)!
        spatial_gate = min(1.0, change_rate / 0.25) * min(1.0, max(d_eff_pr - 1.0, 0.0) / 1.5)
        # Normalized Gauge Operator PR gate: saturates cleanly at 1.0 once PR(G_op) >= 1 + 0.75*(M-1)
        # (accommodating finite-sample Z_CC off-diagonal cosines) and drops linearly to 0.0 at rank-1 collapse!
        op_div_denom = max(0.75 * (float(n_moves) - 1.0), 1.0)
        gauge_gate = min(1.0, max(op_pr_delta - 1.0, 0.0) / op_div_denom) if int(n_moves) >= 2 else 1.0
        non_trivial_gate = float(spatial_gate * gauge_gate)
        coh_score = float(parse_cov * non_trivial_gate * shrunk_equiv)
        tau_s = max(float(min_tau), coh_score ** float(power))

        sector_raw_equiv[s] = raw_equiv
        sector_scores[s] = coh_score
        sector_taus[s] = tau_s
        sector_details[s] = {
            "n_transitions": int(n_tr),
            "expected_steps": int(exp_steps),
            "parse_coverage": float(parse_cov),
            "det_score": float(det_score),
            "bij_score": float(bij_score),
            "orth_fit_acc": float(orth_fit_acc),
            "orth_fit_cos": float(orth_fit_cos),
            "path2_det_score": path2_det_score,
            "path2_orth_acc": path2_orth_acc,
            "n_closed_loops": int(len(loop_errs)),
            "mean_loop_holonomy_err": mean_loop_err,
            "loop_closure_score": loop_closure_score,
            "change_rate": float(change_rate),
            "d_eff_pr": float(d_eff_pr),
            "op_pr_delta": float(op_pr_delta),
            "non_trivial_gate": float(non_trivial_gate),
            "raw_equiv": float(raw_equiv),
            "shrunk_equiv": float(shrunk_equiv),
            "coherence_score": float(coh_score),
            "tau": float(tau_s),
            "monotone_legal": bool(mono_s),
        }

    return {
        "sector_coherence_scores": sector_scores,
        "sector_raw_equiv": sector_raw_equiv,
        "sector_taus": sector_taus,
        "sector_details": sector_details,
        "max_orth_err": float(max_orth_err),
        "all_monotone_legal": bool(all_monotone),
    }


# ---------------------------------------------------------------------------
# 2. Unsupervised Multi-Model Geometric Harvester & Precision-Weighted Fusion
# ---------------------------------------------------------------------------
def harvest_multimodel_geometric_bundle(
    donor_transitions: Dict[str, Sequence[Tuple[int, int, Hashable, Hashable]]],
    n_sectors: int,
    n_moves: int = 4,
    expected_steps_by_sector: Optional[Sequence[int]] = None,
    donor_paths_2step: Optional[Dict[str, Sequence[Tuple[int, int, int, Hashable, Hashable]]]] = None,
    donor_closed_loops: Optional[Dict[str, Sequence[Tuple[int, Sequence[int], Hashable]]]] = None,
    sector_init_symbols: Optional[Dict[int, Sequence[Hashable]]] = None,
    centroids: Optional[np.ndarray] = None,
    fiber_dim: int = 24,
    cc_steps: int = 80,
    shrink_lambda: float = 0.0,
    prior_strength: float = 2.0,
    power: float = 4.0,
    min_tau: float = 0.01,
    seed: int = 15001,
) -> Dict[str, Any]:
    """
    Unsupervised Multi-Model Geometric Harvesting (ZERO answer keys, ZERO neural nets):
      1. Scores every `(donor d, sector s)` strictly via `score_donor_sector_coherence`.
      2. Selects the winning geometric donor `winner_s = argmax_d Q_{d,s}` per unsupervised
         sector `s` (lexically tie-broken on `(coherence_score, raw_equiv, n_transitions)`).
      3. Constructs TWO pure-physics Zero-NN bundles (row-vector convention matching
         `rollout_associative_step_chain`):
           - `winner_bundle`: per-sector `Z_CC` fiber and `O(fiber_dim)` Procrustes bank
             harvested directly from `winner_s`.
           - `fused_bundle`: shared per-sector `Z_CC` fiber (built from tau-weighted
             co-transitions across all donors) + precision-weighted polar Procrustes
             `R_fused(s, m) = _polar_orth_canonical(sum_d tau_{d,s} (Zp^{(d)})^T Zn^{(d)})`.
    """
    donor_names = list(donor_transitions.keys())
    assert len(donor_names) >= 1, "Need at least one donor"
    K = int(n_sectors)
    M = int(n_moves)
    D = int(fiber_dim)
    I_D = np.eye(D, dtype=np.float64)

    # 1. Score every donor independently (zero labels!)
    donor_scores: Dict[str, Dict[str, Any]] = {}
    max_orth_err = 0.0
    all_monotone = True
    for d_idx, d_name in enumerate(donor_names):
        sc = score_donor_sector_coherence(
            donor_transitions[d_name],
            n_sectors=K,
            n_moves=M,
            expected_steps_by_sector=expected_steps_by_sector,
            paths_2step=(donor_paths_2step.get(d_name) if donor_paths_2step else None),
            closed_loops=(donor_closed_loops.get(d_name) if donor_closed_loops else None),
            fiber_dim=D,
            cc_steps=min(cc_steps, 60),
            prior_strength=prior_strength,
            power=power,
            min_tau=min_tau,
            seed=seed + 100 * d_idx,
        )
        donor_scores[d_name] = sc
        max_orth_err = max(max_orth_err, float(sc["max_orth_err"]))
        all_monotone = all_monotone and bool(sc["all_monotone_legal"])

    # 2. Pick unsupervised geometric winner per sector
    winner_per_sector: Dict[int, str] = {}
    winner_is_unique: Dict[int, bool] = {}
    for s in range(K):
        ranked = sorted(
            donor_names,
            key=lambda dn: (
                float(donor_scores[dn]["sector_coherence_scores"][s]),
                float(donor_scores[dn]["sector_raw_equiv"][s]),
                int(donor_scores[dn]["sector_details"][s]["n_transitions"]),
            ),
            reverse=True,
        )
        winner_per_sector[s] = ranked[0]
        if len(ranked) >= 2:
            top_v = float(donor_scores[ranked[0]]["sector_coherence_scores"][s])
            sec_v = float(donor_scores[ranked[1]]["sector_coherence_scores"][s])
            winner_is_unique[s] = bool(top_v > sec_v + 1e-12)
        else:
            winner_is_unique[s] = True

    # Helper to build per-sector bank from weighted donor transition collections
    def _build_bundle_from_weights(weight_fn: Callable[[str, int], float], seed_off: int) -> Dict[str, Any]:
        nonlocal max_orth_err, all_monotone
        sector_fibers: Dict[int, Dict[str, Any]] = {}
        R_sectors = np.broadcast_to(I_D, (K, M, D, D)).copy()
        comm_vals: List[float] = []

        for s in range(K):
            syms_s = set(sector_init_symbols.get(s, [])) if sector_init_symbols else set()
            weighted_pairs: List[Tuple[Hashable, Hashable, float]] = []
            weighted_move_recs: Dict[int, List[Tuple[Hashable, Hashable, float]]] = {m: [] for m in range(M)}
            for dn in donor_names:
                w = float(weight_fn(dn, s))
                if w <= 0.0:
                    continue
                for sec, mid, src, dst in donor_transitions[dn]:
                    if int(sec) != s:
                        continue
                    syms_s.add(src)
                    syms_s.add(dst)
                    weighted_pairs.append((src, dst, w))
                    if 0 <= int(mid) < M:
                        weighted_move_recs[int(mid)].append((src, dst, w))

            vocab_s = sorted(syms_s, key=lambda x: str(x))
            if len(vocab_s) >= 2 and weighted_pairs:
                # Expand integer multiplicity proportional to normalized weights (at least 1 copy for active pairs)
                # or pass exact weighted transition graph directly via repeated scaled pairs?
                # Better: build exact weighted adjacency in fiber discovery cleanly via integer-quantized copies (1..20)
                max_w = max(w for _, _, w in weighted_pairs)
                pair_list: List[Tuple[Hashable, Hashable]] = []
                for src, dst, w in weighted_pairs:
                    mult = max(1, int(round(10.0 * (w / max(max_w, 1e-12)))))
                    pair_list.extend([(src, dst)] * mult)
                disc_f = discover_unsupervised_transition_fiber(
                    pair_list, vocab_s, dim=D, p=1.0, n_steps=cc_steps, self_loop=0.5, seed=seed + seed_off + s
                )
                sector_fibers[s] = disc_f
                all_monotone = all_monotone and bool(disc_f["monotone_legal"])
                Z_f = disc_f["Z_fiber"]
                s2i = disc_f["state_to_idx"]

                for mid in range(M):
                    m_recs = weighted_move_recs[mid]
                    if not m_recs:
                        continue
                    # Row-vector convention: z_next ≈ z_prev @ R -> M_row = sum_i w_i z_prev_i z_next_i^T
                    M_row = np.zeros((D, D), dtype=np.float64)
                    for src, dst, w in m_recs:
                        zp = Z_f[s2i[src]]
                        zn = Z_f[s2i[dst]]
                        M_row += w * np.outer(zp, zn)
                    if shrink_lambda > 0.0:
                        M_row = M_row + float(shrink_lambda) * I_D
                    R_m = _polar_orth_canonical(M_row)
                    R_sectors[s, mid] = R_m
                    max_orth_err = max(max_orth_err, float(np.linalg.norm(R_m.T @ R_m - I_D, ord="fro")))

                for a in range(M):
                    for b in range(a + 1, M):
                        comm_vals.append(float(np.linalg.norm(R_sectors[s, a] @ R_sectors[s, b] - R_sectors[s, b] @ R_sectors[s, a], ord="fro")))
            else:
                Z_fb = np.zeros((max(len(vocab_s), 1), D), dtype=np.float64)
                Z_fb[:, 0] = 1.0
                sector_fibers[s] = {
                    "Z_fiber": Z_fb,
                    "state_to_idx": {st: i for i, st in enumerate(vocab_s)},
                    "n_states": len(vocab_s),
                    "n_observed_states": len(vocab_s),
                    "n_transitions_used": 0,
                    "d_eff_pr": 1.0,
                    "max_off_diag_cos": 0.0,
                    "monotone_legal": True,
                }

        cents = centroids.copy() if centroids is not None else np.eye(K, 32, dtype=np.float64)
        bank = {
            "mode": "multimodel_harvested_procrustes",
            "n_sectors": K,
            "n_moves": M,
            "dim": D,
            "centroids": cents,
            "R_sectors": R_sectors,
            "max_orth_err": float(max_orth_err),
            "mean_commutator_frob": float(np.mean(comm_vals)) if comm_vals else 0.0,
        }
        return {"sector_fibers": sector_fibers, "bank": bank}

    winner_bundle = _build_bundle_from_weights(
        lambda dn, s: 1.0 if dn == winner_per_sector[s] else 0.0,
        seed_off=500,
    )
    fused_bundle = _build_bundle_from_weights(
        lambda dn, s: float(donor_scores[dn]["sector_taus"][s]),
        seed_off=700,
    )

    return {
        "donor_names": donor_names,
        "donor_scores": donor_scores,
        "winner_per_sector": winner_per_sector,
        "winner_is_unique": winner_is_unique,
        "winner_bundle": winner_bundle,
        "fused_bundle": fused_bundle,
        "max_orth_err": float(max_orth_err),
        "all_monotone_legal": bool(all_monotone),
    }


# ---------------------------------------------------------------------------
# 3. Zero-Backprop Natural-Language Filler vs. Non-Abelian Operator Discovery
# ---------------------------------------------------------------------------
def discover_prose_gauge_operators(
    prose_transitions: Sequence[Tuple[str, Hashable, Hashable]],
    state_vocab: Sequence[Hashable],
    embed_fn: Callable[[str], np.ndarray],
    n_clusters: int = 16,
    fiber_dim: int = 16,
    cc_steps: int = 80,
    shrink_lambda: float = 0.0,
    min_disp_floor: float = 0.12,
    seed: int = 15201,
) -> Dict[str, Any]:
    """
    100% UNSUPERVISED Zero-Backprop Natural-Language Filler vs. Operator Discovery:
      Given raw `(english_clause_text, prev_state, next_state)` transitions with
      ZERO clause-type labels, ZERO action IDs, ZERO hand-built state frames, and
      ZERO neural networks:
        1. Embeds every unique English clause with pure-physics `embed_fn` (e.g., frozen
           Coherence Capital atlas).
        2. Clusters raw clauses on the unit sphere via deterministic multistart k-means
           into `n_clusters` anonymous prose clusters.
        3. Applies nullspace-clean `discover_gauge_operators_from_stream` (Module 25
           Thms 3 & 4a) to separate transparent narrative filler clusters (`R_c := I`)
           from curved non-Abelian action clusters (`R_c ∈ O(fiber_dim)`).
    """
    uniq_texts = list(dict.fromkeys(txt for txt, _s, _d in prose_transitions))
    emb_map = {txt: row_l2_normalize(np.asarray(embed_fn(txt), dtype=np.float64)[None, :])[0] for txt in uniq_texts}
    X_emb = np.stack([emb_map[t] for t in uniq_texts], axis=0)
    K_cl = min(int(n_clusters), len(uniq_texts))
    cents, labels = _multistart_sphere_kmeans(X_emb, n_clusters=K_cl, n_restarts=20, n_iter=40, base_seed=seed)
    txt_to_cid = {txt: int(cid) for txt, cid in zip(uniq_texts, labels.tolist())}

    cid_stream = [(txt_to_cid[txt], src, dst) for txt, src, dst in prose_transitions]
    cluster_vocab = list(range(K_cl))
    disc = discover_gauge_operators_from_stream(
        cid_stream,
        state_vocab,
        cluster_vocab,
        dim=fiber_dim,
        cc_steps=cc_steps,
        shrink_lambda=shrink_lambda,
        seed=seed + 11,
        min_disp_floor=min_disp_floor,
    )
    return {
        "cluster_centroids": cents,
        "n_clusters": K_cl,
        "text_to_cluster": txt_to_cid,
        "stream_discovery": disc,
        "operator_cluster_ids": set(int(c) for c in disc["discovered_operators"]),
        "filler_cluster_ids": set(int(c) for c in disc["discovered_fillers"]),
        "max_orth_err": float(disc["max_orth_err"]),
    }


def rollout_prose_subspace_fold(
    base_vec: np.ndarray,
    init_state: Hashable,
    clause_sequence: Sequence[str],
    prose_model: Dict[str, Any],
    embed_fn: Callable[[str], np.ndarray],
    R_override: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """
    Roll out an unseen natural-language story (`clause_sequence`) via exact Module 25
    Thm 4b subspace-factored folding (`I_base ⊕ Q_fiber`, exact `0.0e+00` base drift).
    """
    disc = prose_model["stream_discovery"]
    cents = prose_model["cluster_centroids"]
    Z_f = disc["fiber"]["Z_fiber"]
    s2i = disc["fiber"]["state_to_idx"]
    R_bank = R_override if R_override is not None else disc["R_gated"]

    # Cache unique clause embeddings for fast O(T) long-context rollout (T = 512..2048)
    uniq = list(dict.fromkeys(clause_sequence))
    emb_u = np.stack([row_l2_normalize(np.asarray(embed_fn(t), dtype=np.float64)[None, :])[0] for t in uniq], axis=0)
    cids_u = np.argmax(emb_u @ cents.T, axis=1).astype(np.int64)
    c_lut = {t: int(c) for t, c in zip(uniq, cids_u.tolist())}
    seq_cids = [c_lut[t] for t in clause_sequence]

    ro = apply_subspace_factored_gauge_fold(base_vec, Z_f[s2i[init_state]], seq_cids, R_bank)
    ro["cluster_sequence"] = seq_cids
    return ro


# ---------------------------------------------------------------------------
# 4. Exact Sherman-Morrison Multi-Model Precision-Weighted Fisher Routing
# ---------------------------------------------------------------------------
def select_multimodel_precision_fisher_schedule(
    X_prompts: np.ndarray,
    sector_ids: Sequence[int],
    donor_names: Sequence[str],
    donor_sector_taus: np.ndarray,
    total_budget: int,
    warm_pairs: Sequence[Tuple[int, int]],
    eps_reg: float = 1.0,
    allow_duplicate_prompts: bool = False,
) -> Dict[str, Any]:
    """
    Greedy Multi-Model Precision-Weighted Fisher D-Optimal Active Query Router
    (Wave 17-B Thm 1 extended to heterogeneous multi-donor pools via exact per-sector
    Sherman-Morrison rank-1 inverse updates):

        J_total(S) = sum_{s=0}^{K-1} log det(I + eps_reg^{-1} sum_{(d, i) in S_s} tau[d, s] x_i x_i^T)

    Args:
      X_prompts: `(N, d)` prompt embedding matrix (e.g., frozen `CC_dirJW_p0.5` atlas).
      sector_ids: length-`N` unsupervised sector labels in `0..K-1`.
      donor_names: length-`M_donors` donor identifiers.
      donor_sector_taus: `(M_donors, K)` strictly positive verifier-free precisions `tau[d, s]`.
      total_budget: total `(donor_idx, prompt_idx)` query budget (INCLUDING `warm_pairs`).
      warm_pairs: pre-queried warm-start `(donor_idx, prompt_idx)` calls counted inside `total_budget`.
      eps_reg: isotropic ridge regularization `eps_reg > 0`.

    Returns dict with `selected_pairs` (`[(donor_idx, prompt_idx), ...]`), per-donor/per-sector
    allocation counts, `total_fisher_logdet`, and exact Sherman-Morrison MDL telescoping error.
    """
    X = np.asarray(X_prompts, dtype=np.float64)
    sec_arr = np.asarray(sector_ids, dtype=np.int64)
    taus = np.asarray(donor_sector_taus, dtype=np.float64)
    N, d = X.shape
    M_d, K = taus.shape
    assert len(sec_arr) == N and len(donor_names) == M_d
    assert eps_reg > 0.0 and np.all(taus > 0.0)

    inv_eps = 1.0 / float(eps_reg)
    A_inv = [np.eye(d, dtype=np.float64) for _ in range(K)]
    selected: List[Tuple[int, int]] = []
    selected_set = set()
    sum_gains = 0.0
    live_counts = np.zeros((M_d, K), dtype=np.int64)
    live_donor_tot = np.zeros(M_d, dtype=np.int64)

    def _apply_sm(d_idx: int, p_idx: int) -> float:
        s = int(sec_arr[p_idx])
        tau = float(taus[d_idx, s])
        x = X[p_idx]
        Ax = A_inv[s] @ x
        quad = float(np.dot(x, Ax))
        w = inv_eps * tau
        denom = 1.0 + w * quad
        gain = math.log(max(denom, 1e-300))
        A_inv[s] -= (w / denom) * np.outer(Ax, Ax)
        selected.append((int(d_idx), int(p_idx)))
        selected_set.add((int(d_idx), int(p_idx)))
        live_counts[int(d_idx), s] += 1
        live_donor_tot[int(d_idx)] += 1
        return gain

    for d_idx, p_idx in warm_pairs:
        if len(selected) >= int(total_budget):
            break
        pair = (int(d_idx), int(p_idx))
        if pair not in selected_set:
            sum_gains += _apply_sm(pair[0], pair[1])

    # Pre-group prompts by sector for fast vectorized leverage evaluation
    sec_prompts = [np.where(sec_arr == s)[0] for s in range(K)]
    queried_prompts = {p_idx for _d_idx, p_idx in selected_set}
    while len(selected) < int(total_budget):
        best_gain = -1.0
        best_tie_key: Optional[Tuple[int, int, int, int]] = None
        best_pair: Optional[Tuple[int, int]] = None
        for s in range(K):
            p_idxs = sec_prompts[s]
            if len(p_idxs) == 0:
                continue
            Xs = X[p_idxs]
            # Exact leverage q_i = x_i^T A_s^{-1} x_i for all prompts in sector s
            quads = np.einsum("ij,jk,ik->i", Xs, A_inv[s], Xs)
            # Round-robin balanced tie-breaking under equal tau: sort by (-tau, sector_count, total_donor_count, d)
            d_order = sorted(
                range(M_d),
                key=lambda di: (-round(float(taus[di, s]), 12), int(live_counts[di, s]), int(live_donor_tot[di]), di),
            )
            max_q = float(np.max(quads))
            for d_idx in d_order:
                tau = float(taus[d_idx, s])
                w = inv_eps * tau
                if math.log(1.0 + w * max_q) < best_gain - 1e-12:
                    break
                for loc_j, p_idx in enumerate(p_idxs.tolist()):
                    if (d_idx, p_idx) in selected_set:
                        continue
                    if (not allow_duplicate_prompts) and (p_idx in queried_prompts):
                        continue
                    g = math.log(1.0 + w * float(quads[loc_j]))
                    tie_key = (int(live_counts[d_idx, s]), int(live_donor_tot[d_idx]), d_idx, p_idx)
                    if (g > best_gain + 1e-12) or (
                        abs(g - best_gain) <= 1e-12 and (best_tie_key is None or tie_key < best_tie_key)
                    ):
                        best_gain = g
                        best_tie_key = tie_key
                        best_pair = (d_idx, p_idx)
        if best_pair is None:
            if not allow_duplicate_prompts:
                # Fallback only if every prompt has already been queried once
                allow_duplicate_prompts = True
                continue
            break
        sum_gains += _apply_sm(best_pair[0], best_pair[1])
        queried_prompts.add(best_pair[1])

    # Exact direct log-det check for Sherman-Morrison MDL telescoping verification
    exact_logdet = 0.0
    counts = np.zeros((M_d, K), dtype=np.int64)
    for d_idx, p_idx in selected:
        counts[d_idx, int(sec_arr[p_idx])] += 1
    for s in range(K):
        M_mat = np.eye(d, dtype=np.float64)
        for d_idx, p_idx in selected:
            if int(sec_arr[p_idx]) == s:
                x = X[p_idx]
                M_mat += (inv_eps * float(taus[d_idx, s])) * np.outer(x, x)
        sign, ld = np.linalg.slogdet(M_mat)
        assert sign > 0
        exact_logdet += float(ld)

    return {
        "selected_pairs": selected,
        "selected_by_donor": {donor_names[d_i]: [p for dd, p in selected if dd == d_i] for d_i in range(M_d)},
        "counts_matrix": counts,
        "total_calls": int(len(selected)),
        "total_fisher_logdet": float(exact_logdet),
        "sm_telescoping_err": float(abs(exact_logdet - sum_gains)),
    }
