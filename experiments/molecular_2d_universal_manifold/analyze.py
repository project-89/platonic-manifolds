"""Independent offline analyzer & gate verifier for M2D-L21 (50K Universal Molecular Manifold).

Recomputes ALL Benchmark A (16-way broad organic chemistry) & Benchmark B (8-way surgical twins)
forced-choice metrics (BOTH prior_cal AND raw_lp with exact fractional tie credit), full signed
4x4 & 3x3 per-stratum swap + choice-flip matrices, strict anti-comparative & negation-safe FG scores
(separating accuracy_drop from true polarity_reversal_rate), factorized living-vs-static CIs
(static -> settled_fixedq -> live CLR), and pre-registered gate verdicts strictly from raw GPU arrays.
"""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
import re
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.molecular_2d_compositional_atlas.analyze import (
    _CLAUSE_SPLIT_RE,
    _FINITE_VERB_START_RE,
    _FIVE_C_ONE_N_RE,
    _NEG_TRIGGER_RE,
    parse_chem_label,
    parse_layout_label,
    parse_pol_label,
)
from experiments.molecular_2d_free_gen.analyze import extract_first_sentence

N_BOOT = 9999
BOOT_SEED = 20261226
SITES = np.array([[0, 1], [0, 2], [1, 2]], dtype=np.int32)
BROAD_AXES = ("arom", "pol", "nitro", "hal")
SURG_AXES = ("chem", "pol", "layout")

# Strip comparative reference phrases BEFORE trait attribution (preserves dependent 'with ...' phrases
# inside comparative reference like "Unlike benzene with para substituents, ..."; stops at clause boundaries!).
COMPARATIVE_CLAUSE_RE = re.compile(
    r"\b(?:compared\s+(?:to|with)|rather\s+than|unlike|as\s+opposed\s+to|instead\s+of|than)\b"
    r"(?:(?!\b(?:and|but|while|whereas)\b)[^.,;])*",
    re.IGNORECASE,
)
_LESS_ANY_POL_RE = re.compile(
    r"\bless\s+(?:polar|non[\s-]?polar|hydrophilic|hydrophobic|lipophilic|water[\s-]loving|water[\s-]attracting|oil[\s-]loving)\b",
    re.IGNORECASE,
)
# Exclude external/side-chain nitrogen phrases from ring-identity attribution ("has nitrogen only in a side chain")
_EXT_NITRO_RE = re.compile(
    r"\b(?:has|contains?|includes?|bears?|carries?)\s+(?:a\s+|an\s+|one\s+or\s+more\s+)?nitrogen(?:\s+atoms?)?\s+only\s+(?:in|on)\s+(?:a\s+|an\s+|its\s+|the\s+)?(?:side[\s-]?chain|substituent|external|exocyclic)\b"
    r"|\bnitrogen(?:\s+atoms?)?\s+only\s+(?:in|on)\s+(?:a\s+|an\s+|its\s+|the\s+)?(?:side[\s-]?chain|substituent|external|exocyclic)\b",
    re.IGNORECASE,
)

# Explicit self-contained negative-class idioms (matched ONLY when not themselves negated!)
_AROM_NEG_IDIOM = re.compile(
    r"\b(?:non[\s-]?aromatic|aliphatic|saturated\s+(?:non[\s-]?aromatic|aliphatic|acyclic|cyclic|carbon|hydrocarbon)|"
    r"(?:no|zero)\s+aromatic\s+rings?|(?:without|lacks?|free\s+of)\s+(?:an?\s+|any\s+)?aromatic\s+(?:rings?|systems?)|"
    r"does\s+not\s+(?:contain|include|have)\s+(?:an?\s+|any\s+)?aromatic\s+(?:rings?|systems?))\b",
    re.IGNORECASE,
)
_AROM_POS_IDIOM = re.compile(
    r"\b(?:aromatic|benzenoid|benzene\s+ring|pyridine\s+ring|phenyl|aryl|conjugated\s+pi)\b",
    re.IGNORECASE,
)

_NITRO_NEG_IDIOM = re.compile(
    r"\b(?:nitrogen[\s-]?free|non[\s-]?nitrogen[\s-]?(?:containing|bearing)|"
    r"(?:no|zero)\s+nitrogen(?:\s+atoms?)?|"
    r"(?:without|lacks?|free\s+of)\s+(?:any\s+)?nitrogen(?:\s+atoms?)?|"
    r"does\s+not\s+(?:contain|include|have)\s+(?:any\s+)?nitrogen(?:\s+atoms?)?|"
    r"(?:no|without|lacks?|free\s+of|neither)\s+(?:[a-z0-9-]+\s+){1,4}(?:or|nor)\s+(?:any\s+)?nitrogen(?:\s+atoms?)?)\b",
    re.IGNORECASE,
)
_NITRO_POS_IDIOM = re.compile(
    r"\b(?:nitrogen[\s-]?containing|nitrogen[\s-]?bearing|"
    r"(?:contains?|includes?|has|with|bears?)\s+(?:a\s+|an\s+|at\s+least\s+one\s+|one\s+or\s+more\s+)?nitrogen(?:\s+atoms?)?|"
    r"nitrogen\s+atoms?)\b",
    re.IGNORECASE,
)

_HAL_NEG_IDIOM = re.compile(
    r"\b(?:halogen[\s-]?free|non[\s-]?halogen(?:ated|[\s-]?(?:containing|bearing))|unhalogenated|"
    r"(?:no|zero)\s+halogens?(?:\s+atoms?)?|"
    r"(?:without|lacks?|free\s+of)\s+(?:any\s+)?halogens?(?:\s+atoms?)?|"
    r"does\s+not\s+(?:contain|include|have)\s+(?:any\s+)?halogens?(?:\s+atoms?)?|"
    r"(?:no|without|lacks?|free\s+of|neither)\s+(?:[a-z0-9-]+\s+){1,4}(?:or|nor)\s+(?:any\s+)?halogens?(?:\s+atoms?)?)\b",
    re.IGNORECASE,
)
_HAL_POS_IDIOM = re.compile(
    r"\b(?:halogenated|halogen[\s-]?containing|halogen[\s-]?bearing|"
    r"(?:contains?|includes?|has|with|bears?)\s+(?:a\s+|an\s+|at\s+least\s+one\s+|one\s+or\s+more\s+)?(?:halogens?(?:\s+atoms?)?|fluorine|chlorine|bromine|iodine)|"
    r"halogen\s+atoms?|fluorinated|chlorinated|brominated|iodinated)\b",
    re.IGNORECASE,
)


def digest(path: Path) -> str:
    h = sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _strip_comparatives(text: str) -> str:
    return COMPARATIVE_CLAUSE_RE.sub(" ", text)


def _parse_binary_negation_safe(
    text: str,
    neg_idiom_re: re.Pattern,
    pos_idiom_re: re.Pattern,
    neg_label: str,
    pos_label: str,
) -> str:
    """Clause-local negation-safe, conflict-rejecting binary trait parser."""
    protected = _FIVE_C_ONE_N_RE.sub("five carbons plus one nitrogen", text)
    raw_clauses = _CLAUSE_SPLIT_RE.split(protected)
    has_neg = False
    has_pos = False
    in_neg_list = False
    for cl in raw_clauses:
        if in_neg_list:
            if re.match(r"^\s*(?:or|nor)\b", cl, re.IGNORECASE) or not _FINITE_VERB_START_RE.search(cl):
                continue
            in_neg_list = False

        # Recognize explicit negative-class idioms ONLY if not themselves preceded by a negation trigger!
        def _consume_neg(m: re.Match) -> str:
            nonlocal has_neg
            prefix_before = cl[: m.start()]
            if not _NEG_TRIGGER_RE.search(prefix_before):
                has_neg = True
                return " "
            return m.group(0)

        cl_work = neg_idiom_re.sub(_consume_neg, cl)
        m_neg = _NEG_TRIGGER_RE.search(cl_work)
        if m_neg:
            pos_part = cl_work[: m_neg.start()]
            in_neg_list = True
        else:
            pos_part = cl_work
        if pos_idiom_re.search(pos_part):
            has_pos = True
    if has_pos and has_neg:
        return "conflict"
    if has_pos:
        return pos_label
    if has_neg:
        return neg_label
    return "unknown"


def parse_broad_4trait_strict(text: str) -> dict:
    """Audit-proof strict 4-trait parser (arom, pol, nitro, hal). Contradictions => 'conflict' (0.0 credit!)."""
    sub = _strip_comparatives(extract_first_sentence(text or ""))
    arom = _parse_binary_negation_safe(sub, _AROM_NEG_IDIOM, _AROM_POS_IDIOM, "aliphatic", "aromatic")
    pol_raw = parse_pol_label(_LESS_ANY_POL_RE.sub(" ", sub))
    pol = "unknown" if pol_raw == "none" else pol_raw
    nitro = _parse_binary_negation_safe(sub, _NITRO_NEG_IDIOM, _NITRO_POS_IDIOM, "nitrogen_free", "nitrogen_bearing")
    hal = _parse_binary_negation_safe(sub, _HAL_NEG_IDIOM, _HAL_POS_IDIOM, "halogen_free", "halogenated")
    return {"arom": arom, "pol": pol, "nitro": nitro, "hal": hal}


def parse_surgical_3trait_strict(text: str) -> dict:
    """Audit-proof strict 3-trait parser for L20 twins (chem, pol, layout), combining comparative stripping,
    side-chain nitrogen exclusion, and M2D-L20's Astra-verified clause-local negation-safe parsers."""
    sub = _strip_comparatives(extract_first_sentence(text or ""))
    c_raw = parse_chem_label(_EXT_NITRO_RE.sub(" ", sub))
    p_raw = parse_pol_label(_LESS_ANY_POL_RE.sub(" ", sub))
    l_raw = parse_layout_label(sub)
    return {
        "chem": "unknown" if c_raw == "none" else c_raw,
        "pol": "unknown" if p_raw == "none" else p_raw,
        "layout": "unknown" if l_raw == "none" else l_raw,
    }


def boot_ci(vals: np.ndarray, *, seed: int = BOOT_SEED) -> dict:
    """Percentile 95% bootstrap CI over independent units (molecules for Broad, pairs for Surgical)."""
    arr = np.asarray(vals, dtype=np.float64)
    rng = np.random.default_rng(seed)
    n = len(arr)
    idx = rng.integers(0, n, size=(N_BOOT, n))
    means = arr[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return {"mean": float(arr.mean()), "ci95": [float(lo), float(hi)]}


def boot_diff_ci(a: np.ndarray, b: np.ndarray, *, seed: int = BOOT_SEED) -> dict:
    return boot_ci(np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64), seed=seed)


# =============================================================================
# Benchmark A (Broad 16-Way) Evaluation — Exact Fractional Tie Credit
# =============================================================================

def eval_broad_fc_arm(scores: np.ndarray, unpatched: np.ndarray, y_true: np.ndarray, *, prior_cal: bool) -> dict:
    """Evaluate (T=4, N=400, 16) scores with exact fractional tie credit so constant zero arrays = exact 1/16."""
    s = (scores.astype(np.float64) - unpatched.astype(np.float64)) if prior_cal else scores.astype(np.float64)
    T, N, _ = s.shape
    true_idx = y_true[:, 0] * 8 + y_true[:, 1] * 4 + y_true[:, 2] * 2 + y_true[:, 3]  # (N,)

    mx = np.max(s, axis=-1, keepdims=True)
    ties = s >= (mx - 1e-12)  # (T, N, 16)
    n_ties = np.sum(ties, axis=-1)  # (T, N)
    weights = ties.astype(np.float64) / np.maximum(n_ties[:, :, None], 1.0)  # (T, N, 16)

    joint_tn = weights[np.arange(T)[:, None], np.arange(N)[None, :], true_idx[None, :]]  # (T, N)
    c_idx = np.arange(16, dtype=np.int32)
    bits_16 = {
        "arom": (c_idx >> 3) & 1,
        "pol": (c_idx >> 2) & 1,
        "nitro": (c_idx >> 1) & 1,
        "hal": c_idx & 1,
    }
    pred_idx = np.argmax(s, axis=-1)
    marg_tn = {}
    pred_bits = {}
    for ai, ax in enumerate(BROAD_AXES):
        match_16 = (bits_16[ax][None, :] == y_true[:, ai][:, None]).astype(np.float64)  # (N, 16)
        marg_tn[ax] = np.einsum("tnc,nc->tn", weights, match_16)
        pred_bits[ax] = bits_16[ax][pred_idx]

    return {
        "joint_per_mol": joint_tn.mean(axis=0),  # (N,)
        "joint_by_tmpl": joint_tn.mean(axis=1).tolist(),
        "marg_per_mol": {k: v.mean(axis=0) for k, v in marg_tn.items()},
        "pred_bits": pred_bits,
    }


def eval_broad_fg_arm(texts: list[str], y_true: np.ndarray) -> dict:
    n = len(texts)
    expect = [
        ("aromatic" if y_true[i, 0] else "aliphatic",
         "polar" if y_true[i, 1] else "nonpolar",
         "nitrogen_bearing" if y_true[i, 2] else "nitrogen_free",
         "halogenated" if y_true[i, 3] else "halogen_free")
        for i in range(n)
    ]
    opposite = [
        ("aliphatic" if y_true[i, 0] else "aromatic",
         "nonpolar" if y_true[i, 1] else "polar",
         "nitrogen_free" if y_true[i, 2] else "nitrogen_bearing",
         "halogen_free" if y_true[i, 3] else "halogenated")
        for i in range(n)
    ]
    hits = np.zeros((n, 4), dtype=np.float64)
    parsed_labels = []
    conflicts = 0
    for i, txt in enumerate(texts):
        p = parse_broad_4trait_strict(txt)
        parsed_labels.append(p)
        for j, ax in enumerate(BROAD_AXES):
            if p[ax] == "conflict":
                conflicts += 1
            elif p[ax] == expect[i][j]:
                hits[i, j] = 1.0
    tot = hits.sum(axis=1)
    ex4 = (tot == 4.0).astype(np.float64)
    ge3 = (tot >= 3.0).astype(np.float64)
    return {
        "exact_4of4": boot_ci(ex4),
        "ge_3of4": boot_ci(ge3),
        "per_axis": {ax: boot_ci(hits[:, j]) for j, ax in enumerate(BROAD_AXES)},
        "conflict_mentions": int(conflicts),
        "conflict_denominator": int(4 * n),
        "conflict_rate": float(conflicts) / float(4 * n),
        "_ex4": ex4,
        "_ge3": ge3,
        "_hits": hits,
        "_parsed": parsed_labels,
        "_expect": expect,
        "_opposite": opposite,
    }


# =============================================================================
# Benchmark B (Surgical 8-Way Twins on 50K Sphere) — Exact Fractional Tie Credit
# =============================================================================

def eval_surg_fc_arm(
    scores: np.ndarray,
    unpatched: np.ndarray,
    pair_chem: np.ndarray,
    pair_pol: np.ndarray,
    pair_grp: np.ndarray,
    *,
    prior_cal: bool,
) -> dict:
    """Evaluate (T=4, N=600, 12) over the 8 active candidates per pair with exact fractional tie credit."""
    s = (scores.astype(np.float64) - unpatched.astype(np.float64)) if prior_cal else scores.astype(np.float64)
    T, N, _ = s.shape
    n_p = N // 2
    s_p = s.reshape(T, n_p, 2, 2, 2, 3)  # (T, n_p, slot, c, p, l)

    joint_pair = np.zeros((T, n_p), dtype=np.float64)
    mc_pair = np.zeros((T, n_p), dtype=np.float64)
    mp_pair = np.zeros((T, n_p), dtype=np.float64)
    ml_pair = np.zeros((T, n_p), dtype=np.float64)
    pred_c = np.zeros((T, N), dtype=np.int32)
    pred_p = np.zeros((T, N), dtype=np.int32)
    pred_l = np.zeros((T, N), dtype=np.int32)

    c_8 = (np.arange(8) >> 2) & 1
    p_8 = (np.arange(8) >> 1) & 1
    lrel_8 = np.arange(8) & 1

    for pi in range(n_p):
        tc, tp, tg = int(pair_chem[pi]), int(pair_pol[pi]), int(pair_grp[pi])
        la, lb = int(SITES[tg, 0]), int(SITES[tg, 1])
        active_l = [la, lb]
        l_8 = np.where(lrel_8 == 0, la, lb)
        for slot, tl in enumerate(active_l):
            sub = s_p[:, pi, slot, :, :, :][:, :, :, active_l].reshape(T, 8)
            mx = np.max(sub, axis=-1, keepdims=True)
            ties = sub >= (mx - 1e-12)
            w = ties.astype(np.float64) / np.maximum(ties.sum(axis=-1, keepdims=True), 1.0)
            true_8 = (c_8 == tc) & (p_8 == tp) & (l_8 == tl)
            joint_pair[:, pi] += 0.5 * (w @ true_8.astype(np.float64))
            mc_pair[:, pi] += 0.5 * (w @ (c_8 == tc).astype(np.float64))
            mp_pair[:, pi] += 0.5 * (w @ (p_8 == tp).astype(np.float64))
            ml_pair[:, pi] += 0.5 * (w @ (l_8 == tl).astype(np.float64))

            win = np.argmax(sub, axis=-1)
            pred_c[:, 2 * pi + slot] = c_8[win]
            pred_p[:, 2 * pi + slot] = p_8[win]
            pred_l[:, 2 * pi + slot] = l_8[win]

    return {
        "joint_per_pair": joint_pair.mean(axis=0),  # (n_p,)
        "joint_by_tmpl": joint_pair.mean(axis=1).tolist(),
        "marg_per_pair": {
            "chem": mc_pair.mean(axis=0),
            "pol": mp_pair.mean(axis=0),
            "layout": ml_pair.mean(axis=0),
        },
        "pred_bits": {"chem": pred_c, "pol": pred_p, "layout": pred_l},
    }


def eval_surg_fg_arm(texts: list[str], pair_chem: np.ndarray, pair_pol: np.ndarray, pair_grp: np.ndarray) -> dict:
    n_p = len(texts) // 2
    lname = ("ortho", "meta", "para")
    hits = np.zeros((2 * n_p, 3), dtype=np.float64)
    parsed_labels = []
    expect_list = []
    rival_list = []
    conflicts = 0
    op_both = []

    for pi in range(n_p):
        tc = "pyridine" if pair_chem[pi] else "benzene"
        rc = "benzene" if pair_chem[pi] else "pyridine"
        tp = "polar" if pair_pol[pi] else "nonpolar"
        rp = "nonpolar" if pair_pol[pi] else "polar"
        la, lb = int(SITES[pair_grp[pi], 0]), int(SITES[pair_grp[pi], 1])
        pair_l_ok = []
        for slot, (tl_i, rl_i) in enumerate(((la, lb), (lb, la))):
            idx = 2 * pi + slot
            p = parse_surgical_3trait_strict(texts[idx])
            parsed_labels.append(p)
            exp_t = (tc, tp, lname[tl_i])
            riv_t = (rc, rp, lname[rl_i])
            expect_list.append(exp_t)
            rival_list.append(riv_t)
            for j, ax in enumerate(SURG_AXES):
                if p[ax] == "conflict":
                    conflicts += 1
                elif p[ax] == exp_t[j]:
                    hits[idx, j] = 1.0
            pair_l_ok.append(p["layout"] == lname[tl_i])
        if pair_grp[pi] == 1:  # 2-4 ortho/para pair!
            op_both.append(1.0 if all(pair_l_ok) else 0.0)

    tot = hits.sum(axis=1)
    ex3_p = (tot == 3.0).reshape(n_p, 2).mean(axis=1)
    ge2_p = (tot >= 2.0).reshape(n_p, 2).mean(axis=1)
    return {
        "exact_3of3": boot_ci(ex3_p),
        "ge_2of3": boot_ci(ge2_p),
        "per_axis": {ax: boot_ci(hits[:, j].reshape(n_p, 2).mean(axis=1)) for j, ax in enumerate(SURG_AXES)},
        "ortho_para_both_correct": {"hits": int(sum(op_both)), "total": len(op_both), "rate": float(np.mean(op_both)) if op_both else 0.0},
        "conflict_mentions": int(conflicts),
        "conflict_denominator": int(3 * 2 * n_p),
        "conflict_rate": float(conflicts) / float(3 * 2 * n_p),
        "_ex3_p": ex3_p,
        "_ge2_p": ge2_p,
        "_hits_p": hits.reshape(n_p, 2, 3).mean(axis=1),
        "_parsed": parsed_labels,
        "_expect": expect_list,
        "_rival": rival_list,
    }


def compute_fg_swap_transitions(live_eval: dict, swap_eval: dict, axes: tuple[str, ...], *, pair_group: bool = False) -> dict:
    """Explicitly decompose FG swap effects into accuracy_drop vs true polarity_reversal vs to_unknown vs to_conflict."""
    out = {}
    p_live = live_eval["_parsed"]
    p_swap = swap_eval["_parsed"]
    exp_list = live_eval["_expect"]
    opp_list = live_eval.get("_opposite") or live_eval.get("_rival")
    n = len(p_live)

    for j, ax in enumerate(axes):
        rev_m = np.zeros(n, dtype=np.float64)
        to_unk_m = np.zeros(n, dtype=np.float64)
        to_conf_m = np.zeros(n, dtype=np.float64)
        for i in range(n):
            lv = p_live[i][ax]
            sv = p_swap[i][ax]
            if lv == exp_list[i][j]:
                if sv == opp_list[i][j]:
                    rev_m[i] = 1.0
                elif sv == "unknown":
                    to_unk_m[i] = 1.0
                elif sv == "conflict":
                    to_conf_m[i] = 1.0
        if pair_group:
            rev_u = rev_m.reshape(n // 2, 2).mean(axis=1)
            unk_u = to_unk_m.reshape(n // 2, 2).mean(axis=1)
            conf_u = to_conf_m.reshape(n // 2, 2).mean(axis=1)
            acc_drop = boot_diff_ci(live_eval["_hits_p"][:, j], swap_eval["_hits_p"][:, j])
        else:
            rev_u, unk_u, conf_u = rev_m, to_unk_m, to_conf_m
            acc_drop = boot_diff_ci(live_eval["_hits"][:, j], swap_eval["_hits"][:, j])
        out[ax] = {
            "accuracy_drop": acc_drop,
            "polarity_reversal_rate": boot_ci(rev_u),
            "to_unknown_rate": float(np.mean(unk_u)),
            "to_conflict_rate": float(np.mean(conf_u)),
        }
    return out


def analyze_model(model_key: str, bundle_dir: Path, raw_dir: Path) -> dict:
    npz_b = np.load(bundle_dir / "molecular_l21.npz")
    fc = np.load(raw_dir / f"fc_{model_key}.npz")
    fg = json.loads((raw_dir / f"fg_{model_key}.json").read_text())

    # --- BENCHMARK A ---
    bt_y = npz_b["broad_test_y"]
    unp_b = fc[f"{model_key}__broad_fc__unpatched"]
    broad_arms = [
        "unpatched", "univ50k_live", "univ50k_settled_fixedq", "univ50k_static",
        "stack_add", "stack_add_raw", "desc_15d",
        "only_arom", "only_pol", "only_nitro", "only_hal",
        "swap_arom_only", "swap_pol_only", "swap_nitro_only", "swap_hal_only",
        "shuf_0", "shuf_1", "shuf_2", "shuf_3", "oracle_16",
    ]
    broad_arms = [a for a in broad_arms if f"{model_key}__broad_fc__{a}" in fc]
    b_pcal = {a: eval_broad_fc_arm(fc[f"{model_key}__broad_fc__{a}"], unp_b, bt_y, prior_cal=True) for a in broad_arms}
    b_raw = {a: eval_broad_fc_arm(fc[f"{model_key}__broad_fc__{a}"], unp_b, bt_y, prior_cal=False) for a in broad_arms}

    b_table = {}
    for a in broad_arms:
        b_table[a] = {
            "prior_cal_16way": boot_ci(b_pcal[a]["joint_per_mol"]),
            "raw_lp_16way": boot_ci(b_raw[a]["joint_per_mol"]),
            "prior_cal_by_tmpl": b_pcal[a]["joint_by_tmpl"],
            "prior_cal_marginals": {ax: boot_ci(b_pcal[a]["marg_per_mol"][ax]) for ax in BROAD_AXES},
            "raw_lp_marginals": {ax: boot_ci(b_raw[a]["marg_per_mol"][ax]) for ax in BROAD_AXES},
        }

    # 4x4 Broad swap matrix: pooled net drop + choice flip rate + FULL SIGNED 16-cell stratum table + max abs!
    prim_b = b_pcal["univ50k_live"]
    broad_swap_diag = {}
    cell_id_b = bt_y[:, 0] * 8 + bt_y[:, 1] * 4 + bt_y[:, 2] * 2 + bt_y[:, 3]
    for sw_ax in BROAD_AXES:
        sw = b_pcal[f"swap_{sw_ax}_only"]
        net_drop, flip_rate, signed_by_cell, max_stratum_abs = {}, {}, {}, {}
        for ax in BROAD_AXES:
            net_drop[ax] = boot_diff_ci(prim_b["marg_per_mol"][ax], sw["marg_per_mol"][ax])
            flip_rate[ax] = float(np.mean(prim_b["pred_bits"][ax] != sw["pred_bits"][ax]))
            signed = [
                float(prim_b["marg_per_mol"][ax][cell_id_b == c].mean() - sw["marg_per_mol"][ax][cell_id_b == c].mean())
                for c in range(16)
            ]
            signed_by_cell[ax] = [round(v, 5) for v in signed]
            max_stratum_abs[ax] = float(max(abs(v) for v in signed))
        broad_swap_diag[sw_ax] = {
            "net_drop": net_drop,
            "choice_flip_rate": flip_rate,
            "signed_cell_shifts_16": signed_by_cell,
            "max_cell_abs_shift": max_stratum_abs,
        }

    # Benchmark A Free Generation
    fg_b_idx = npz_b["broad_fg_test_idx"]
    fg_b_y = bt_y[fg_b_idx]
    b_fg_eval = {a: eval_broad_fg_arm(txts, fg_b_y) for a, txts in fg["broad_direct"].items()}
    b_fg_swaps = {
        ax: compute_fg_swap_transitions(b_fg_eval["univ50k_live"], b_fg_eval[f"swap_{ax}_only"], BROAD_AXES, pair_group=False)
        for ax in BROAD_AXES
    }
    b_fg_clean = {a: {k: v for k, v in d.items() if not k.startswith("_")} for a, d in b_fg_eval.items()}
    b_fg_clean["_swap_transitions"] = b_fg_swaps

    # Benchmark A Gates
    rng_b = np.random.default_rng(BOOT_SEED)
    n_bt = len(bt_y)
    b_idx = rng_b.integers(0, n_bt, size=(N_BOOT, n_bt))
    shuf_means = np.stack([b_pcal[f"shuf_{s}"]["joint_per_mol"][b_idx].mean(axis=1) for s in range(4)], axis=0).max(axis=0)
    prim_b_means = prim_b["joint_per_mol"][b_idx].mean(axis=1)
    vs_max_shuf_b = float(np.percentile(prim_b_means - shuf_means, 2.5))

    gate_A1 = (
        b_table["univ50k_live"]["prior_cal_16way"]["ci95"][0] > 0.15
        and boot_diff_ci(prim_b["joint_per_mol"], b_raw["unpatched"]["joint_per_mol"])["ci95"][0] > 0.0
        and boot_diff_ci(prim_b["joint_per_mol"], b_pcal["unpatched"]["joint_per_mol"])["ci95"][0] > 0.0
        and vs_max_shuf_b > 0.0
        and all(boot_diff_ci(prim_b["joint_per_mol"], b_pcal[f"only_{ax}"]["joint_per_mol"])["ci95"][0] > 0.0 for ax in BROAD_AXES)
    )
    gate_A2 = (
        all(b_table["univ50k_live"]["prior_cal_marginals"][ax]["ci95"][0] > 0.58 for ax in BROAD_AXES)
        and all(broad_swap_diag[ax]["net_drop"][ax]["ci95"][0] > 0.10 for ax in BROAD_AXES)
    )
    gate_A3 = b_table["univ50k_live"]["raw_lp_16way"]["ci95"][0] > 0.10
    fg_b_swaps_ok = sum(
        1 for ax in BROAD_AXES
        if (b_fg_swaps[ax][ax]["accuracy_drop"]["ci95"][0] > 0.03
            and b_fg_swaps[ax][ax]["polarity_reversal_rate"]["ci95"][0] > 0.0)
    )
    gate_A4 = (
        boot_diff_ci(b_fg_eval["univ50k_live"]["_ex4"], b_fg_eval["unpatched"]["_ex4"])["ci95"][0] > 0.0
        and boot_diff_ci(b_fg_eval["univ50k_live"]["_ge3"], b_fg_eval["unpatched"]["_ge3"])["ci95"][0] > 0.0
        and fg_b_swaps_ok >= 3
        and b_fg_eval["univ50k_live"]["conflict_rate"] < 0.05
    )

    # --- BENCHMARK B (SURGICAL L20 TWINS ON THE SAME 50K SPHERE) ---
    pc, pp, pg = npz_b["l20_test_pair_chem"], npz_b["l20_test_pair_pol"], npz_b["l20_test_pair_group"]
    unp_s = fc[f"{model_key}__surg_fc__unpatched"]
    surg_arms = [
        "unpatched", "univ50k_live", "univ50k_settled_fixedq", "univ50k_static",
        "stack_add", "stack_add_raw", "desc_15d",
        "only_chem", "only_pol", "only_layout",
        "swap_chem_only", "swap_pol_only", "swap_layout_only",
        "shuf_0", "shuf_1", "shuf_2", "shuf_3", "oracle_12",
    ]
    surg_arms = [a for a in surg_arms if f"{model_key}__surg_fc__{a}" in fc]
    s_pcal = {a: eval_surg_fc_arm(fc[f"{model_key}__surg_fc__{a}"], unp_s, pc, pp, pg, prior_cal=True) for a in surg_arms}
    s_raw = {a: eval_surg_fc_arm(fc[f"{model_key}__surg_fc__{a}"], unp_s, pc, pp, pg, prior_cal=False) for a in surg_arms}

    s_table = {}
    for a in surg_arms:
        s_table[a] = {
            "prior_cal_8way": boot_ci(s_pcal[a]["joint_per_pair"]),
            "raw_lp_8way": boot_ci(s_raw[a]["joint_per_pair"]),
            "prior_cal_by_tmpl": s_pcal[a]["joint_by_tmpl"],
            "prior_cal_marginals": {ax: boot_ci(s_pcal[a]["marg_per_pair"][ax]) for ax in SURG_AXES},
            "raw_lp_marginals": {ax: boot_ci(s_raw[a]["marg_per_pair"][ax]) for ax in SURG_AXES},
        }

    # 3x3 Surgical swap + FULL SIGNED 4-stratum tug-of-war diagnostics
    prim_s = s_pcal["univ50k_live"]
    strata_s = pc * 2 + pp  # 0=(B,NP), 1=(B,P), 2=(P,NP), 3=(P,P)
    stratum_names = ("benzene_nonpolar", "benzene_polar", "pyridine_nonpolar", "pyridine_polar")
    surg_swap_diag = {}
    for sw_ax in SURG_AXES:
        sw = s_pcal[f"swap_{sw_ax}_only"]
        net_drop, flip_rate, signed_by_st, max_st_abs = {}, {}, {}, {}
        for ax in SURG_AXES:
            net_drop[ax] = boot_diff_ci(prim_s["marg_per_pair"][ax], sw["marg_per_pair"][ax])
            flip_rate[ax] = float(np.mean(prim_s["pred_bits"][ax] != sw["pred_bits"][ax]))
            signed = {
                stratum_names[st]: round(float(prim_s["marg_per_pair"][ax][strata_s == st].mean() - sw["marg_per_pair"][ax][strata_s == st].mean()), 5)
                for st in range(4)
            }
            signed_by_st[ax] = signed
            max_st_abs[ax] = float(max(abs(v) for v in signed.values()))
        surg_swap_diag[sw_ax] = {
            "net_drop": net_drop,
            "choice_flip_rate": flip_rate,
            "signed_stratum_shifts_4": signed_by_st,
            "max_stratum_abs_shift": max_st_abs,
        }

    # Benchmark B Free Generation
    fg_p_idx = npz_b["l20_fg_test_pair_idx"]
    s_fg_eval = {a: eval_surg_fg_arm(txts, pc[fg_p_idx], pp[fg_p_idx], pg[fg_p_idx]) for a, txts in fg["surgical_direct"].items()}
    s_fg_swaps = {
        ax: compute_fg_swap_transitions(s_fg_eval["univ50k_live"], s_fg_eval[f"swap_{ax}_only"], SURG_AXES, pair_group=True)
        for ax in SURG_AXES
    }
    s_fg_clean = {a: {k: v for k, v in d.items() if not k.startswith("_")} for a, d in s_fg_eval.items()}
    s_fg_clean["_swap_transitions"] = s_fg_swaps

    # Benchmark B Gates
    n_sp = len(pc)
    s_idx = rng_b.integers(0, n_sp, size=(N_BOOT, n_sp))
    shuf_s_means = np.stack([s_pcal[f"shuf_{s}"]["joint_per_pair"][s_idx].mean(axis=1) for s in range(4)], axis=0).max(axis=0)
    prim_s_means = prim_s["joint_per_pair"][s_idx].mean(axis=1)
    vs_max_shuf_s = float(np.percentile(prim_s_means - shuf_s_means, 2.5))

    gate_B1 = (
        s_table["univ50k_live"]["prior_cal_8way"]["ci95"][0] > 0.25
        and boot_diff_ci(prim_s["joint_per_pair"], s_raw["unpatched"]["joint_per_pair"])["ci95"][0] > 0.0
        and boot_diff_ci(prim_s["joint_per_pair"], s_pcal["unpatched"]["joint_per_pair"])["ci95"][0] > 0.0
        and vs_max_shuf_s > 0.0
        and all(boot_diff_ci(prim_s["joint_per_pair"], s_pcal[f"only_{ax}"]["joint_per_pair"])["ci95"][0] > 0.0 for ax in SURG_AXES)
        and boot_diff_ci(prim_s["marg_per_pair"]["layout"], s_pcal["desc_15d"]["marg_per_pair"]["layout"])["ci95"][0] > 0.0
    )
    gate_B2 = (
        all(s_table["univ50k_live"]["prior_cal_marginals"][ax]["ci95"][0] > 0.52 for ax in SURG_AXES)
        and all(surg_swap_diag[ax]["net_drop"][ax]["ci95"][0] > 0.10 for ax in SURG_AXES)
    )
    fg_s_swaps_ok = sum(
        1 for ax in SURG_AXES
        if (s_fg_swaps[ax][ax]["accuracy_drop"]["ci95"][0] > 0.02
            and s_fg_swaps[ax][ax]["polarity_reversal_rate"]["ci95"][0] > 0.0)
    )
    gate_B3 = (
        (boot_diff_ci(s_fg_eval["univ50k_live"]["_ex3_p"], s_fg_eval["unpatched"]["_ex3_p"])["ci95"][0] > 0.0
         or boot_diff_ci(s_fg_eval["univ50k_live"]["_ge2_p"], s_fg_eval["unpatched"]["_ge2_p"])["ci95"][0] > 0.0)
        and fg_s_swaps_ok >= 2
    )

    # Factorized Living vs Static Honesty Gates (total + isolated settlement + isolated query CLR plasticity)
    def _verdict_ls(ci_obj):
        if ci_obj["ci95"][0] > 0:
            return "LIVE_WIN"
        if ci_obj["ci95"][1] < 0:
            return "STATIC_WIN"
        return "PARITY"

    live_vs_stat_A = boot_diff_ci(b_pcal["univ50k_live"]["joint_per_mol"], b_pcal["univ50k_static"]["joint_per_mol"])
    live_vs_stat_B = boot_diff_ci(s_pcal["univ50k_live"]["joint_per_pair"], s_pcal["univ50k_static"]["joint_per_pair"])
    ls_out = {
        "broad_16way_live_vs_static": live_vs_stat_A,
        "broad_verdict": _verdict_ls(live_vs_stat_A),
        "surgical_8way_live_vs_static": live_vs_stat_B,
        "surgical_verdict": _verdict_ls(live_vs_stat_B),
    }
    if "univ50k_settled_fixedq" in b_pcal:
        sfq_vs_stat_A = boot_diff_ci(b_pcal["univ50k_settled_fixedq"]["joint_per_mol"], b_pcal["univ50k_static"]["joint_per_mol"])
        clr_vs_sfq_A = boot_diff_ci(b_pcal["univ50k_live"]["joint_per_mol"], b_pcal["univ50k_settled_fixedq"]["joint_per_mol"])
        ls_out["broad_16way_settle_vs_static"] = sfq_vs_stat_A
        ls_out["broad_settle_verdict"] = _verdict_ls(sfq_vs_stat_A)
        ls_out["broad_16way_clr_vs_settled_fixedq"] = clr_vs_sfq_A
        ls_out["broad_clr_verdict"] = _verdict_ls(clr_vs_sfq_A)
    if "univ50k_settled_fixedq" in s_pcal:
        sfq_vs_stat_B = boot_diff_ci(s_pcal["univ50k_settled_fixedq"]["joint_per_pair"], s_pcal["univ50k_static"]["joint_per_pair"])
        clr_vs_sfq_B = boot_diff_ci(s_pcal["univ50k_live"]["joint_per_pair"], s_pcal["univ50k_settled_fixedq"]["joint_per_pair"])
        ls_out["surgical_8way_settle_vs_static"] = sfq_vs_stat_B
        ls_out["surgical_settle_verdict"] = _verdict_ls(sfq_vs_stat_B)
        ls_out["surgical_8way_clr_vs_settled_fixedq"] = clr_vs_sfq_B
        ls_out["surgical_clr_verdict"] = _verdict_ls(clr_vs_sfq_B)

    return {
        "benchmark_A_broad_16way": {
            "fc_table": b_table,
            "swap_4x4": broad_swap_diag,
            "fg_direct": b_fg_clean,
            "gates": {"A1": gate_A1, "A2": gate_A2, "A3_raw_lp": gate_A3, "A4_fg": gate_A4, "fg_swaps_ok": fg_b_swaps_ok},
        },
        "benchmark_B_surgical_8way_on_50k": {
            "fc_table": s_table,
            "swap_3x3": surg_swap_diag,
            "fg_direct": s_fg_clean,
            "gates": {"B1": gate_B1, "B2": gate_B2, "B3_fg": gate_B3, "fg_swaps_ok": fg_s_swaps_ok},
        },
        "living_vs_static": ls_out,
    }


def verify_bundle_provenance(bundle_dir: Path, raw_dir: Path, *, allow_dirty: bool = False) -> dict:
    manifest = json.loads((bundle_dir / "manifest.json").read_text())
    lock = json.loads((bundle_dir / "lock.json").read_text())
    for fname, exp_sha in manifest.items():
        got = digest(bundle_dir / fname)
        if got != exp_sha:
            raise RuntimeError(f"Bundle SHA-256 mismatch for {fname}: {got} != {exp_sha}")
    if not allow_dirty and lock.get("dirty", True):
        raise RuntimeError("Sealed bundle lock was built from a dirty tree (pass --allow-dirty for dev).")
    run_meta_p = raw_dir / "run_meta.json"
    if run_meta_p.exists():
        rm = json.loads(run_meta_p.read_text())
        for mk, md in rm.items():
            if md.get("bundle_manifest") and md["bundle_manifest"] != manifest:
                raise RuntimeError(f"run_meta[{mk}].bundle_manifest != bundle_dir/manifest.json")
            if not allow_dirty and md.get("provenance", {}).get("dirty", True):
                raise RuntimeError(f"run_meta[{mk}] recorded dirty execution tree!")
    return {"manifest_verified": True, "commit": lock.get("commit"), "dirty": bool(lock.get("dirty", False))}


def main() -> None:
    ap = argparse.ArgumentParser(description="Analyze M2D-L21 raw GPU outputs.")
    ap.add_argument("bundle_dir", type=Path)
    ap.add_argument("raw_dir", type=Path)
    ap.add_argument("out_json", type=Path)
    ap.add_argument("--models", nargs="+", default=["olmo7", "qwen7"])
    ap.add_argument("--allow-dirty", action="store_true")
    args = ap.parse_args()

    prov = verify_bundle_provenance(args.bundle_dir, args.raw_dir, allow_dirty=args.allow_dirty)
    summary = {"experiment": "M2D-L21", "evidence_tier": "PRELIMINARY / EXPLORATORY", "provenance": prov, "models": {}}
    for mk in args.models:
        if (args.raw_dir / f"fc_{mk}.npz").exists():
            summary["models"][mk] = analyze_model(mk, args.bundle_dir, args.raw_dir)
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(summary, indent=2))
    print(f"[M2D-L21 analyze] Wrote {args.out_json}")
    for mk, res in summary["models"].items():
        ba = res["benchmark_A_broad_16way"]
        bb = res["benchmark_B_surgical_8way_on_50k"]
        ls = res["living_vs_static"]
        print(f"\n=== {mk} ===")
        print(f"  Bench A (16-way Broad, ch=6.25%): live={ba['fc_table']['univ50k_live']['prior_cal_16way']['mean']*100:.2f}% "
              f"(raw={ba['fc_table']['univ50k_live']['raw_lp_16way']['mean']*100:.2f}%) | "
              f"static={ba['fc_table']['univ50k_static']['prior_cal_16way']['mean']*100:.2f}% | "
              f"FG 4/4={ba['fg_direct']['univ50k_live']['exact_4of4']['mean']*100:.1f}% (a075={ba['fg_direct']['univ50k_live_a075']['exact_4of4']['mean']*100:.1f}%) | "
              f"gates={ba['gates']}")
        print(f"  Bench B (8-way Surgical Twins on 50K, ch=12.5%): live={bb['fc_table']['univ50k_live']['prior_cal_8way']['mean']*100:.2f}% "
              f"(raw={bb['fc_table']['univ50k_live']['raw_lp_8way']['mean']*100:.2f}%) | "
              f"static={bb['fc_table']['univ50k_static']['prior_cal_8way']['mean']*100:.2f}% | "
              f"FG 3/3={bb['fg_direct']['univ50k_live']['exact_3of3']['mean']*100:.1f}% (a075={bb['fg_direct']['univ50k_live_a075']['exact_3of3']['mean']*100:.1f}%, "
              f"o/p both={bb['fg_direct']['univ50k_live_a075']['ortho_para_both_correct']['hits']}/{bb['fg_direct']['univ50k_live_a075']['ortho_para_both_correct']['total']}) | "
              f"gates={bb['gates']}")
        print(f"  Living vs Static: A={ls['broad_verdict']} ({ls['broad_16way_live_vs_static']['mean']*100:+.2f} pp), "
              f"B={ls['surgical_verdict']} ({ls['surgical_8way_live_vs_static']['mean']*100:+.2f} pp)")


if __name__ == "__main__":
    main()
