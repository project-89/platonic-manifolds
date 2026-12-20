"""Offline deterministic analyzer for M2D-L19A (zero GPU dependency)."""
from __future__ import annotations

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import re

import numpy as np

SEED = 20261223
N_BOOT = 9999
SITES = np.array([[0, 1], [0, 2], [1, 2]], dtype=np.int32)
SITE_NAMES = ("ortho", "meta", "para")
GROUP_NAMES = ("2-3", "2-4", "3-4")
FC_PRIMARY_SETS = ("a1", "a2", "a3", "a4", "b1", "b2", "b3", "b4")
FC_ALL_SETS = ("a1", "a2", "a3", "a4", "b1", "b2", "b3", "b4", "example", "familiar")

# Locked, negation-safe, conflict-rejecting deterministic 3-class geometric regex parser
RE_UNICODE_APOS = re.compile(r"[\u2018\u2019\u02bc\u2032`]")
RE_UNICODE_DASH = re.compile(r"[\u2010\u2011\u2012\u2013\u2014\u2015\u2212\u00ad]")
RE_NEGATION = re.compile(
    r"\b(?:not|never|neither|nor|cannot|without|instead\s+of|rather\s+than|unlike|as\s+opposed\s+to)\b"
    r"|\b[a-z]+n't\b"
    r"|\bnon[-\s]+(?:adjacent|ortho|meta|para|opposite|neighbo(?:u)?ring|consecutive)\b"
    r"|\bno\s+(?:ortho|meta|para|adjacent|opposite)\b",
    re.IGNORECASE,
)
RE_MULTI_ENUM = re.compile(
    r"\b(?:positions?|carbons?|sites?|atoms?|isomers?)\s+(?:C-?)?\d(?:\s*,\s*(?:C-?)?\d){1,}\s*,?\s*(?:or|and)\s*(?:C-?)?\d\b"
    r"|\b(?:C-?)?1\s+and\s+(?:C-?)?[234]\s*(?:,|/|\bor\b)\s*(?:C-?)?[234]\b",
    re.IGNORECASE,
)
RE_ORTHO = re.compile(
    r"(?:"
    r"\bortho\b|"
    r"\b1\s*,\s*2(?!\s*(?:,|/|or\b|and\b)\s*(?:C-?)?[1-6]\b)(?:(?:-|\s+)(?:disubstituted|substituted|positions?|isomer|orientation|relationship|arrangement))?\b|"
    r"\b(?:positions?|carbons?|sites?|atoms?)\s+(?:C-?)?1\s+and\s+(?:C-?)?2(?!\s*(?:,|/|or\b|and\b)\s*(?:C-?)?[1-6]\b)\b|"
    r"\bC-?1\s+and\s+C-?2(?!\s*(?:,|/|or\b|and\b)\s*(?:C-?)?[1-6]\b)\b|"
    r"\b60\s*(?:°|deg(?:rees?)?\b)\s+apart\b|"
    r"\b(?:separated|spaced)\s+by\s+(?:an?\s+angle\s+of\s+)?(?:about\s+|approximately\s+)?60\s*(?:°|deg(?:rees?)?\b)(?!\s+bond\s+angle\b)|"
    r"\b(?:directly\s+)?adjacent\b|"
    r"\bnext\s+to\s+each\s+other\b|"
    r"\bneighbo(?:u)?ring\b|"
    r"\bconsecutive\b|"
    r"\bside\s+by\s+side\b|"
    r"\bseparated\s+by\s+(?:one|a\s+single|1)\s+(?:ring\s+|carbon-carbon\s+|c-c\s+)?bond\b|"
    r"\b(?:one|1)\s+(?:ring\s+|carbon-carbon\s+|c-c\s+)?bond\s+apart\b|"
    r"\bshare\s+a\s+(?:common\s+)?(?:ring\s+)?bond\b|"
    r"\bno\s+(?:unsubstituted\s+)?(?:ring\s+)?(?:carbon|atom)s?\s+between\b"
    r")",
    re.IGNORECASE,
)
RE_META = re.compile(
    r"(?:"
    r"\bmeta\b|"
    r"\b1\s*,\s*3(?!\s*(?:,|/|or\b|and\b)\s*(?:C-?)?[1-6]\b)(?:(?:-|\s+)(?:disubstituted|substituted|positions?|isomer|orientation|relationship|arrangement))?\b|"
    r"\b(?:positions?|carbons?|sites?|atoms?)\s+(?:C-?)?1\s+and\s+(?:C-?)?3(?!\s*(?:,|/|or\b|and\b)\s*(?:C-?)?[1-6]\b)\b|"
    r"\bC-?1\s+and\s+C-?3(?!\s*(?:,|/|or\b|and\b)\s*(?:C-?)?[1-6]\b)\b|"
    r"\b120\s*(?:°|deg(?:rees?)?\b)\s+apart\b|"
    r"\b(?:separated|spaced)\s+by\s+(?:an?\s+angle\s+of\s+)?(?:about\s+|approximately\s+)?120\s*(?:°|deg(?:rees?)?\b)(?!\s+bond\s+angle\b)|"
    r"\bseparated\s+by\s+(?:one|a\s+single|1)\s+(?:unsubstituted\s+|intervening\s+)?(?:ring\s+)?(?:carbon|atom|ch|corner|site)(?!\s*-\s*carbon\b|\s+bond\b)\b|"
    r"\b(?:one|a\s+single|1)\s+(?:unsubstituted\s+|intervening\s+)?(?:ring\s+)?(?:carbon|atom|corner|site)(?!\s*-\s*carbon\b|\s+bond\b)\s+(?:between|apart)\b|"
    r"\balternating\s+(?:ring\s+)?(?:carbons?|positions?|sites?|atoms?|corners?)\b|"
    r"\b(?:two|2)\s+(?:ring\s+|carbon-carbon\s+|c-c\s+)?bonds?\s+apart\b|"
    r"\bseparated\s+by\s+(?:two|2)\s+(?:ring\s+|carbon-carbon\s+|c-c\s+)?bonds?\b|"
    r"\bflank\s+(?:one|a\s+single)\s+(?:unsubstituted\s+|intervening\s+)?(?:ring\s+)?(?:carbon|atom)\b"
    r")",
    re.IGNORECASE,
)
RE_PARA = re.compile(
    r"(?:"
    r"\bpara\b|"
    r"\b1\s*,\s*4(?!\s*(?:,|/|or\b|and\b)\s*(?:C-?)?[1-6]\b)(?:(?:-|\s+)(?:disubstituted|substituted|positions?|isomer|orientation|relationship|arrangement))?\b|"
    r"\b(?:positions?|carbons?|sites?|atoms?)\s+(?:C-?)?1\s+and\s+(?:C-?)?4(?!\s*(?:,|/|or\b|and\b)\s*(?:C-?)?[1-6]\b)\b|"
    r"\bC-?1\s+and\s+C-?4(?!\s*(?:,|/|or\b|and\b)\s*(?:C-?)?[1-6]\b)\b|"
    r"\b(?:directly\s+)?opposite\s+(?:to\s+)?(?:each\s+other|one\s+another)\b|"
    r"\b(?:directly\s+)?opposite\s+(?:(?:ring\s+)?(?:positions?|carbons?|sites?|atoms?|corners?|vertices)|ends?\s+of\s+the\s+(?:benzene\s+)?ring|across\s+the\s+(?:benzene\s+)?ring|on\s+the\s+(?:benzene\s+)?ring)\b|"
    r"\b(?:directly\s+)?across\s+the\s+(?:benzene\s+)?ring\s+from\s+each\s+other\b|"
    r"\bdirectly\s+across\s+(?:the\s+(?:benzene\s+)?ring|from\s+each\s+other)\b|"
    r"\b180\s*(?:°|deg(?:rees?)?\b)\s+apart\b|"
    r"\b(?:separated|spaced)\s+by\s+(?:an?\s+angle\s+of\s+)?(?:about\s+|approximately\s+)?180\s*(?:°|deg(?:rees?)?\b)(?!\s+bond\s+angle\b)|"
    r"\b(?:two|2)\s+(?:unsubstituted\s+|intervening\s+)?(?:ring\s+)?(?:carbons?|atoms?)(?!\s*-\s*carbon\b|\s+bond\b)\s+between\b|"
    r"\bseparated\s+by\s+(?:two|2)\s+(?:unsubstituted\s+|intervening\s+)?(?:ring\s+)?(?:carbons?|atoms?)(?!\s*-\s*carbon\b|\s+bond\b)\b|"
    r"\b(?:three|3)\s+(?:ring\s+|carbon-carbon\s+|c-c\s+)?bonds?\s+apart\b|"
    r"\bseparated\s+by\s+(?:three|3)\s+(?:ring\s+|carbon-carbon\s+|c-c\s+)?bonds?\b"
    r")",
    re.IGNORECASE,
)
# First sentence cutoff: first newline or period NOT immediately followed by a digit (avoids decimal cut)
RE_SENT_END = re.compile(r"\n|\.(?!\d)")


def digest(path: Path) -> str:
    h = sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def normalize_text(text: str) -> str:
    norm = RE_UNICODE_APOS.sub("'", text)
    return RE_UNICODE_DASH.sub("-", norm)


def extract_first_sentence(text: str) -> str:
    norm = normalize_text(text)
    m = RE_SENT_END.search(norm)
    return norm[: m.start()].strip() if m else norm.strip()


def parse_spatial_label(text: str, *, scope: str = "first_sentence") -> str:
    """Deterministic negation-safe, conflict-rejecting 3-class spatial parser -> 'ortho'|'meta'|'para'|'none'|'conflict'."""
    if scope == "first_sentence":
        span = extract_first_sentence(text)
    elif scope == "full":
        span = normalize_text(text).strip()
    else:
        raise ValueError(f"Unknown parser scope: {scope!r}")
    if RE_NEGATION.search(span):
        return "none"
    if RE_MULTI_ENUM.search(span):
        return "conflict"
    hits = []
    if RE_ORTHO.search(span):
        hits.append("ortho")
    if RE_META.search(span):
        hits.append("meta")
    if RE_PARA.search(span):
        hits.append("para")
    if len(hits) == 1:
        return hits[0]
    if len(hits) == 0:
        return "none"
    return "conflict"


def credit(x: np.ndarray) -> np.ndarray:
    x64 = np.asarray(x, dtype=np.float64)
    return np.where(x64 > 0.0, 1.0, np.where(x64 == 0.0, 0.5, 0.0))


def same_choice_credit(da: np.ndarray, db: np.ndarray) -> np.ndarray:
    prod = np.asarray(da, dtype=np.float64) * np.asarray(db, dtype=np.float64)
    return np.where(prod < 0.0, 1.0, np.where(prod == 0.0, 0.5, 0.0))


def stratified_boot_weights(strata: np.ndarray, n_boot: int = N_BOOT, seed: int = SEED) -> np.ndarray:
    rng = np.random.default_rng(seed)
    strata = np.asarray(strata, dtype=np.int32)
    n_p = len(strata)
    parts = [
        rng.choice(np.where(strata == u)[0], size=(n_boot, int((strata == u).sum())), replace=True)
        for u in np.unique(strata)
    ]
    boot_idx = np.concatenate(parts, axis=1)
    W = np.zeros((n_boot, n_p), dtype=np.float64)
    rows = np.repeat(np.arange(n_boot, dtype=np.int32), n_p)
    np.add.at(W, (rows, boot_idx.ravel()), 1.0 / float(n_p))
    return W


def ci_from_draws(vals: np.ndarray, alpha: float = 0.05) -> tuple[float, float]:
    return float(np.quantile(vals, alpha / 2.0)), float(np.quantile(vals, 1.0 - alpha / 2.0))


def paired_diff_summary(a_p: np.ndarray, b_p: np.ndarray, boot_w: np.ndarray, alpha: float = 0.05) -> dict:
    d = a_p - b_p
    lo, hi = ci_from_draws(boot_w @ d, alpha=alpha)
    return {"diff": float(d.mean()), "ci": [lo, hi], "alpha": alpha}


def score_triplets_per_pair(
    lp_arm: np.ndarray, lp_base: np.ndarray, slices: list[tuple[int, int]], group: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n_p = len(group)
    n_s = len(slices)
    cal = (lp_arm.astype(np.float64) - lp_base.astype(np.float64)[None, :]).reshape(n_p, 2, -1)
    a_idx = SITES[group, 0]
    b_idx = SITES[group, 1]
    rows = np.arange(n_p)
    ind_acc = np.zeros(n_p, dtype=np.float64)
    ass_acc = np.zeros(n_p, dtype=np.float64)
    same_acc = np.zeros(n_p, dtype=np.float64)
    for s0, s1 in slices:
        sub = cal[:, :, s0:s1]
        da = sub[rows, 0, a_idx] - sub[rows, 0, b_idx]
        db = sub[rows, 1, b_idx] - sub[rows, 1, a_idx]
        ind_acc += 0.5 * (credit(da) + credit(db))
        ass_acc += credit(da + db)
        same_acc += same_choice_credit(da, db)
    return ind_acc / float(n_s), ass_acc / float(n_s), same_acc / float(n_s)


def summarize_pair_scores(
    ind_p: np.ndarray,
    ass_p: np.ndarray,
    same_p: np.ndarray,
    group: np.ndarray,
    boot_w: np.ndarray,
    *,
    alpha: float = 0.05,
) -> dict:
    draws = boot_w @ np.column_stack([ind_p, ass_p, same_p])
    ind_ci = ci_from_draws(draws[:, 0], alpha=alpha)
    ass_ci = ci_from_draws(draws[:, 1], alpha=alpha)
    same_ci = ci_from_draws(draws[:, 2], alpha=alpha)
    by_g = {}
    for gi, gn in enumerate(GROUP_NAMES):
        m = group == gi
        by_g[gn] = {
            "ind": float(ind_p[m].mean()),
            "ass": float(ass_p[m].mean()),
            "same_choice": float(same_p[m].mean()),
        }
    return {
        "ind": float(ind_p.mean()),
        "ind_ci": [ind_ci[0], ind_ci[1]],
        "ass": float(ass_p.mean()),
        "ass_ci": [ass_ci[0], ass_ci[1]],
        "same_choice": float(same_p.mean()),
        "same_choice_ci": [same_ci[0], same_ci[1]],
        "alpha": alpha,
        "by_contrast": by_g,
    }


def score_oracle_3(lp_3: np.ndarray, lp_base: np.ndarray, slices: list[tuple[int, int]]) -> dict:
    cal = lp_3.astype(np.float64) - lp_base.astype(np.float64)[None, :]
    ind_g = np.zeros(3, dtype=np.float64)
    ass_g = np.zeros(3, dtype=np.float64)
    same_g = np.zeros(3, dtype=np.float64)
    for s0, s1 in slices:
        sub = cal[:, s0:s1]
        for gi, (a, b) in enumerate(SITES):
            da = float(sub[a, a] - sub[a, b])
            db = float(sub[b, b] - sub[b, a])
            ind_g[gi] += 0.5 * (float(credit(da)) + float(credit(db)))
            ass_g[gi] += float(credit(da + db))
            same_g[gi] += float(same_choice_credit(da, db))
    n_s = float(len(slices))
    ind_g /= n_s
    ass_g /= n_s
    same_g /= n_s
    return {
        "ind": float(ind_g.mean()),
        "ass": float(ass_g.mean()),
        "same_choice": float(same_g.mean()),
        "by_contrast": {
            GROUP_NAMES[g]: {"ind": float(ind_g[g]), "ass": float(ass_g[g]), "same_choice": float(same_g[g])}
            for g in range(3)
        },
    }


def score_free_gen_per_pair(
    texts_list: list[str], group: np.ndarray, *, scope: str = "first_sentence"
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, Counter]:
    """Score 2*N_pairs free generations (or 1 repeated unpatched string) into per-pair arrays."""
    n_p = len(group)
    if len(texts_list) == 1:
        labels = [parse_spatial_label(texts_list[0], scope=scope)] * (2 * n_p)
    elif len(texts_list) == 2 * n_p:
        labels = [parse_spatial_label(t, scope=scope) for t in texts_list]
    else:
        raise ValueError(f"Unexpected free-gen text count {len(texts_list)} for {n_p} pairs")

    pair_disc = np.empty(n_p, dtype=np.float64)
    exact3 = np.empty(n_p, dtype=np.float64)
    partner_wrong_exact3 = np.empty(n_p, dtype=np.float64)
    both_correct = np.empty(n_p, dtype=np.float64)
    parsed_rate = np.empty(n_p, dtype=np.float64)

    for i in range(n_p):
        sa = SITE_NAMES[int(SITES[group[i], 0])]
        sb = SITE_NAMES[int(SITES[group[i], 1])]
        la = labels[2 * i]
        lb = labels[2 * i + 1]
        da = 1.0 if la == sa else (0.0 if la == sb else 0.5)
        db = 1.0 if lb == sb else (0.0 if lb == sa else 0.5)
        pair_disc[i] = 0.5 * (da + db)
        ea = 1.0 if la == sa else 0.0
        eb = 1.0 if lb == sb else 0.0
        exact3[i] = 0.5 * (ea + eb)
        wa = 1.0 if la == sb else 0.0
        wb = 1.0 if lb == sa else 0.0
        partner_wrong_exact3[i] = 0.5 * (wa + wb)
        both_correct[i] = 1.0 if (la == sa and lb == sb) else 0.0
        parsed_rate[i] = 0.5 * ((1.0 if la in SITE_NAMES else 0.0) + (1.0 if lb in SITE_NAMES else 0.0))

    return pair_disc, exact3, partner_wrong_exact3, both_correct, parsed_rate, Counter(labels)


def summarize_free_gen_arm(
    texts_list: list[str], group: np.ndarray, boot_w: np.ndarray, *, scope: str = "first_sentence"
) -> tuple[dict, np.ndarray, np.ndarray]:
    pd, ex, pw, bc, pr, counts = score_free_gen_per_pair(texts_list, group, scope=scope)
    draws = boot_w @ np.column_stack([pd, ex, pw, bc, pr])
    pd_ci = ci_from_draws(draws[:, 0])
    ex_ci = ci_from_draws(draws[:, 1])
    pw_ci = ci_from_draws(draws[:, 2])
    bc_ci = ci_from_draws(draws[:, 3])
    pr_ci = ci_from_draws(draws[:, 4])
    by_g = {
        GROUP_NAMES[gi]: {
            "pair_disc": float(pd[group == gi].mean()),
            "exact3": float(ex[group == gi].mean()),
            "partner_wrong_exact3": float(pw[group == gi].mean()),
            "both_correct": float(bc[group == gi].mean()),
            "parsed_rate": float(pr[group == gi].mean()),
        }
        for gi in range(3)
    }
    out = {
        "scope": scope,
        "pair_disc": float(pd.mean()),
        "pair_disc_ci": [pd_ci[0], pd_ci[1]],
        "exact3": float(ex.mean()),
        "exact3_ci": [ex_ci[0], ex_ci[1]],
        "partner_wrong_exact3": float(pw.mean()),
        "partner_wrong_exact3_ci": [pw_ci[0], pw_ci[1]],
        "partner_exchange_pair_disc_complementary": float(1.0 - pd.mean()),
        "both_correct": float(bc.mean()),
        "both_correct_ci": [bc_ci[0], bc_ci[1]],
        "parsed_rate": float(pr.mean()),
        "parsed_rate_ci": [pr_ci[0], pr_ci[1]],
        "label_counts": dict(sorted(counts.items())),
        "by_contrast": by_g,
    }
    return out, pd, ex


def _verdict_str(t1: bool, t2: bool) -> str:
    if t2:
        return "TIER_2_FULL_MASTERY"
    if t1:
        return "TIER_1_CAUSAL_SIGNAL"
    return "NO_SIGNAL"


def analyze_run(raw_dir: Path, mol_path: Path, n_boot: int = N_BOOT) -> dict:
    meta = json.loads((raw_dir / "run_meta.json").read_bytes())
    fg_data = json.loads((raw_dir / "free_gen.json").read_bytes())
    arrs = dict(np.load(raw_dir / "part_m2d_l19a.npz"))

    # Minimal integrity checks: finiteness, bundle SHA-256, tile copy spread, realized norm match
    for k, v in arrs.items():
        if np.issubdtype(v.dtype, np.floating) and not np.all(np.isfinite(v)):
            raise ValueError(f"Non-finite values in part_m2d_l19a.npz[{k}]")

    expected_mol_sha = meta.get("bundle_lock", {}).get("molecular_l19a_sha256")
    if expected_mol_sha and digest(mol_path) != expected_mol_sha:
        raise ValueError(f"molecular_l19a.npz SHA mismatch vs run_meta.json: expected {expected_mol_sha}")
    if float(meta.get("max_tile_copy_spread", 0.0)) > 1e-6:
        raise ValueError(f"Tile copy spread exceeded 1e-6: {meta.get('max_tile_copy_spread')}")

    for mkey, mmeta in meta["models"].items():
        for cname, err in mmeta.get("norm_match_diagnostics", {}).get("primary", {}).items():
            if float(err) > 1e-5:
                raise ValueError(f"[{mkey}] Forced-choice norm match error exceeded 1e-5 on {cname}: {err}")
        for fg_name, fg_stats in mmeta.get("free_gen_stats", {}).get("primary", {}).items():
            c_st = fg_stats.get("const_post_only")
            if c_st is not None and float(c_st.get("max_norm_err", 0.0)) > 1e-5:
                raise ValueError(f"[{mkey} {fg_name}] Free-gen const_post_only norm err > 1e-5: {c_st['max_norm_err']}")

    mol = dict(np.load(mol_path))
    fc_group = mol["l16_group"].astype(np.int32)
    fc_cell = mol["l16_cell"].astype(np.int32)
    fg_idx = mol["l16_free_gen_pair_idx"].astype(np.int32)
    fg_group = fc_group[fg_idx]
    fg_cell = fc_cell[fg_idx]

    fc_boot_w = stratified_boot_weights(fc_cell, n_boot=n_boot, seed=SEED)
    fg_boot_w = stratified_boot_weights(fg_cell, n_boot=n_boot, seed=SEED + 10)

    def _fc_pair_scores(mkey: str, arm: str, slices: list[tuple[int, int]], metric: str = "full_mean_lp"):
        arms = meta["models"][mkey]["arms"]["primary"]
        idx = arms.index(arm)
        lp = arrs[f"{mkey}__fc__{metric}"][idx]
        base = arrs[f"{mkey}__fc__unpatched__{metric}"][0]
        return score_triplets_per_pair(lp, base, slices, fc_group)

    summary_models: dict = {}
    fg_cache: dict = {}

    for mkey, mmeta in meta["models"].items():
        smap = {k: tuple(v) for k, v in mmeta["token_info"]["set_slices"].items()}
        prim_sl = [smap[s] for s in FC_PRIMARY_SETS]
        base_fc = arrs[f"{mkey}__fc__unpatched__full_mean_lp"][0]

        # 1. Forced-choice oracles (primary & secondary)
        oracles_out = {"primary": {}, "secondary": {}}
        for oname in mmeta["oracles"]["primary"]:
            lp3 = arrs[f"{mkey}__fc__oracle__{oname}__full_mean_lp"]
            oracles_out["primary"][oname] = {
                "pooled_8_unfamiliar": score_oracle_3(lp3, base_fc, prim_sl),
                "by_set": {s: score_oracle_3(lp3, base_fc, [smap[s]]) for s in FC_ALL_SETS},
            }
        for oname in mmeta["oracles"]["secondary"]:
            lp3 = arrs[f"{mkey}__fc_sec__oracle__{oname}__full_mean_lp"]
            oracles_out["secondary"][oname] = {
                "pooled_8_unfamiliar": score_oracle_3(lp3, base_fc, prim_sl),
                "by_set": {s: score_oracle_3(lp3, base_fc, [smap[s]]) for s in FC_ALL_SETS},
            }

        # 2. Forced-choice molecular arms (primary)
        fc_arms_out: dict = {}
        for aname in mmeta["arms"]["primary"]:
            p_f = _fc_pair_scores(mkey, aname, prim_sl, "full_mean_lp")
            p_s = _fc_pair_scores(mkey, aname, prim_sl, "full_sum_lp")
            fc_arms_out[aname] = {
                "pooled_8_unfamiliar_full_mean_lp": summarize_pair_scores(*p_f, fc_group, fc_boot_w),
                "pooled_8_unfamiliar_full_sum_lp": summarize_pair_scores(*p_s, fc_group, fc_boot_w),
                "by_set": {
                    s: summarize_pair_scores(*_fc_pair_scores(mkey, aname, [smap[s]], "full_mean_lp"), fc_group, fc_boot_w)
                    for s in FC_ALL_SETS
                },
            }

        dpo_fc = _fc_pair_scores(mkey, "dyn_post_only__topo_live", prim_sl)
        cpo_fc = _fc_pair_scores(mkey, "const_post_only__topo_live", prim_sl)
        st_fc = _fc_pair_scores(mkey, "dyn_post_only__topo_static_e2e", prim_sl)
        fc_contrasts = {
            "dyn_minus_const_ind": paired_diff_summary(dpo_fc[0], cpo_fc[0], fc_boot_w),
            "dyn_minus_const_ass": paired_diff_summary(dpo_fc[1], cpo_fc[1], fc_boot_w),
            "live_minus_static_e2e_ind": paired_diff_summary(dpo_fc[0], st_fc[0], fc_boot_w),
            "live_minus_static_e2e_ass": paired_diff_summary(dpo_fc[1], st_fc[1], fc_boot_w),
        }

        # 3. Free generation summaries (BOTH first_sentence PRIMARY & full_generation DIAGNOSTIC, primary & secondary cuts)
        fg_out = {"primary": {}, "secondary": {}}
        fg_cache[mkey] = {"primary": {}, "secondary": {}}

        for cut_tag in ("primary", "secondary"):
            for fg_name, fg_entry in fg_data["models"][mkey][cut_tag].items():
                entry_out = {
                    "layer": fg_entry["layer"],
                    "user": fg_entry["user"],
                    "lead_in": fg_entry["lead_in"],
                    "wording_blind": fg_entry["wording_blind"],
                    "oracles": {},
                    "first_sentence": {"arms": {}, "diffs": {}},
                    "full_generation": {"arms": {}, "diffs": {}},
                }
                fg_cache[mkey][cut_tag][fg_name] = {"first_sentence": {}, "full_generation": {}}

                for aname, txts in fg_entry["arms"].items():
                    if aname.startswith("oracle_3"):
                        entry_out["oracles"][aname] = [
                            {
                                "site": SITE_NAMES[i],
                                "label_first_sentence": parse_spatial_label(txts[i], scope="first_sentence"),
                                "label_full": parse_spatial_label(txts[i], scope="full"),
                                "exact_first_sentence": parse_spatial_label(txts[i], scope="first_sentence") == SITE_NAMES[i],
                                "exact_full": parse_spatial_label(txts[i], scope="full") == SITE_NAMES[i],
                                "text": txts[i],
                            }
                            for i in range(3)
                        ]
                        continue
                    for scope_key, scope_arg in (("first_sentence", "first_sentence"), ("full_generation", "full")):
                        summ, pd, ex = summarize_free_gen_arm(txts, fg_group, fg_boot_w, scope=scope_arg)
                        entry_out[scope_key]["arms"][aname] = summ
                        fg_cache[mkey][cut_tag][fg_name][scope_key][aname] = (summ, pd, ex)

                for scope_key in ("first_sentence", "full_generation"):
                    sc_cache = fg_cache[mkey][cut_tag][fg_name][scope_key]
                    if "dyn_post_only" not in sc_cache:
                        continue
                    _, pd_l, ex_l = sc_cache["dyn_post_only"]
                    diffs = {}
                    for other, dtag in (
                        ("label_swap", "live_minus_swap"),
                        ("unpatched", "live_minus_unpatched"),
                        ("desc_15d", "live_minus_desc"),
                        ("const_post_only", "dyn_minus_const"),
                        ("dyn_post_only_static", "live_minus_static_e2e"),
                        ("dyn_post_only_a1.0", "a0.75_minus_a1.0"),
                    ):
                        if other in sc_cache:
                            _, pd_o, ex_o = sc_cache[other]
                            diffs[f"{dtag}_pair_disc"] = paired_diff_summary(pd_l, pd_o, fg_boot_w)
                            diffs[f"{dtag}_exact3"] = paired_diff_summary(ex_l, ex_o, fg_boot_w)
                    if all(f"shuf_{i}" in sc_cache for i in range(4)):
                        sh_pds = np.stack([sc_cache[f"shuf_{i}"][1] for i in range(4)], axis=0)
                        sh_exs = np.stack([sc_cache[f"shuf_{i}"][2] for i in range(4)], axis=0)
                        diffs["live_minus_mean_shuf_pair_disc"] = paired_diff_summary(pd_l, sh_pds.mean(axis=0), fg_boot_w)
                        diffs["live_minus_mean_shuf_exact3"] = paired_diff_summary(ex_l, sh_exs.mean(axis=0), fg_boot_w)
                    entry_out[scope_key]["diffs"] = diffs

                fg_out[cut_tag][fg_name] = entry_out

        summary_models[mkey] = {
            "repo": mmeta["repo"],
            "revision": mmeta["revision"],
            "primary_cut": mmeta["primary_cut"],
            "secondary_cut": mmeta["secondary_cut"],
            "token_info": mmeta["token_info"],
            "atlas_stats": mmeta["atlas_stats"],
            "gamma_diagnostics": mmeta["gamma_diagnostics"],
            "field_norm_diagnostics": mmeta["field_norm_diagnostics"],
            "norm_match_diagnostics": mmeta["norm_match_diagnostics"],
            "free_gen_stats": mmeta["free_gen_stats"],
            "parity": mmeta["parity"],
            "oracles": oracles_out,
            "forced_choice": {"arms": fc_arms_out, "contrasts": fc_contrasts},
            "free_gen": fg_out,
        }

    # ---- Evaluate All 6 Preregistered Two-Tier Gates (exact 1-to-1 match with PROTOCOL.md §4) ----
    def _eval_fg_gate(mkey: str, fg_name: str) -> dict:
        sc_cache = fg_cache[mkey]["primary"][fg_name]["first_sentence"]
        s_live, pd_l, ex_l = sc_cache["dyn_post_only"]
        s_stat, pd_st, ex_st = sc_cache["dyn_post_only_static"]
        s_const, pd_c, ex_c = sc_cache["const_post_only"]
        s_swap, pd_sw, ex_sw = sc_cache["label_swap"]
        s_desc, pd_ds, ex_ds = sc_cache["desc_15d"]
        s_unp, pd_u, ex_u = sc_cache["unpatched"]
        sh_list = [sc_cache[f"shuf_{i}"] for i in range(4)]

        sh_pds = np.stack([x[1] for x in sh_list], axis=0)
        sh_exs = np.stack([x[2] for x in sh_list], axis=0)
        max_shuf_pd = float(sh_pds.mean(axis=1).max())
        max_shuf_ex = float(sh_exs.mean(axis=1).max())

        d_swap = paired_diff_summary(pd_l, pd_sw, fg_boot_w)
        d_shuf = paired_diff_summary(pd_l, sh_pds.mean(axis=0), fg_boot_w)
        d_desc = paired_diff_summary(pd_l, pd_ds, fg_boot_w)
        d_unp = paired_diff_summary(pd_l, pd_u, fg_boot_w)
        d_const_pd = paired_diff_summary(pd_l, pd_c, fg_boot_w)
        d_const_ex = paired_diff_summary(ex_l, ex_c, fg_boot_w)
        d_stat_pd = paired_diff_summary(pd_l, pd_st, fg_boot_w)
        d_stat_ex = paired_diff_summary(ex_l, ex_st, fg_boot_w)
        min_contrast_pd = min(s_live["by_contrast"][g]["pair_disc"] for g in GROUP_NAMES)

        tier1_checks = {
            "parsed_rate_ge_20": s_live["parsed_rate"] >= 0.20,
            "pair_disc_ci_lo_gt_50": s_live["pair_disc_ci"][0] > 0.50,
            "label_swap_lt_50": s_swap["pair_disc"] < 0.50,
            "live_minus_swap_ci_lo_gt_0": d_swap["ci"][0] > 0.0,
            "live_gt_max_shuf_pair_disc": s_live["pair_disc"] > max_shuf_pd,
            "live_minus_mean_shuf_ci_lo_gt_0": d_shuf["ci"][0] > 0.0,
            "live_minus_desc_ci_lo_gt_0": d_desc["ci"][0] > 0.0,
            "live_minus_unpatched_ci_lo_gt_0": d_unp["ci"][0] > 0.0,
            "live_exact3_gt_partner_wrong_exact3": s_live["exact3"] > s_live["partner_wrong_exact3"],
        }
        t1_pass = bool(all(tier1_checks.values()))

        tier2_checks = {
            "tier1_passed": t1_pass,
            "parsed_rate_ge_70": s_live["parsed_rate"] >= 0.70,
            "pair_disc_ci_lo_ge_58": s_live["pair_disc_ci"][0] >= 0.58,
            "exact3_ci_lo_ge_42": s_live["exact3_ci"][0] >= 0.42,
            "label_swap_le_42": s_swap["pair_disc"] <= 0.42,
            "live_minus_swap_ci_lo_gt_15": d_swap["ci"][0] > 0.15,
            "live_exact3_gt_swap_exact3": s_live["exact3"] > s_swap["exact3"],
            "live_exact3_gt_max_shuf_exact3": s_live["exact3"] > max_shuf_ex,
            "live_exact3_gt_desc_exact3": s_live["exact3"] > s_desc["exact3"],
            "all_3_contrasts_pair_disc_gt_50": min_contrast_pd > 0.50,
            "dyn_beats_or_matches_const_pair_disc": (d_const_pd["ci"][1] >= 0.0) and (s_live["pair_disc"] >= s_const["pair_disc"] - 0.02),
        }
        t2_pass = bool(all(tier2_checks.values()))

        return {
            "kind": "free_gen",
            "model": mkey,
            "prompt": fg_name,
            "verdict": _verdict_str(t1_pass, t2_pass),
            "tier1_pass": t1_pass,
            "tier1_checks": tier1_checks,
            "tier2_pass": t2_pass,
            "tier2_checks": tier2_checks,
            "dyn_post_only": s_live,
            "dyn_post_only_static": s_stat,
            "const_post_only": s_const,
            "label_swap": s_swap,
            "desc_15d": s_desc,
            "unpatched": s_unp,
            "max_shuf_pair_disc": max_shuf_pd,
            "max_shuf_exact3": max_shuf_ex,
            "diffs": {
                "live_minus_swap_pair_disc": d_swap,
                "live_minus_mean_shuf_pair_disc": d_shuf,
                "live_minus_desc_pair_disc": d_desc,
                "live_minus_unpatched_pair_disc": d_unp,
                "dyn_minus_const_pair_disc": d_const_pd,
                "dyn_minus_const_exact3": d_const_ex,
                "live_minus_static_e2e_pair_disc": d_stat_pd,
                "live_minus_static_e2e_exact3": d_stat_ex,
            },
            "diagnostics": {
                "dyn_strictly_beats_const_pair_disc": bool(d_const_pd["ci"][0] > 0.0),
                "live_strictly_beats_static_pair_disc": bool(d_stat_pd["ci"][0] > 0.0),
                "full_generation_dyn_post_only": fg_cache[mkey]["primary"][fg_name]["full_generation"]["dyn_post_only"][0],
            },
        }

    def _eval_fc_gate(mkey: str) -> dict:
        smap = {k: tuple(v) for k, v in meta["models"][mkey]["token_info"]["set_slices"].items()}
        prim_sl = [smap[s] for s in FC_PRIMARY_SETS]

        live_p = _fc_pair_scores(mkey, "dyn_post_only__topo_live", prim_sl)
        stat_p = _fc_pair_scores(mkey, "dyn_post_only__topo_static_e2e", prim_sl)
        const_p = _fc_pair_scores(mkey, "const_post_only__topo_live", prim_sl)
        swap_p = _fc_pair_scores(mkey, "dyn_post_only__topo_live_swap", prim_sl)
        shuf_ps = [_fc_pair_scores(mkey, f"dyn_post_only__topo_live_shuf_{i}", prim_sl) for i in range(4)]
        desc_p = _fc_pair_scores(mkey, "dyn_post_only__desc_15d", prim_sl)

        s_live = summarize_pair_scores(*live_p, fc_group, fc_boot_w)
        s_stat = summarize_pair_scores(*stat_p, fc_group, fc_boot_w)
        s_const = summarize_pair_scores(*const_p, fc_group, fc_boot_w)
        s_swap = summarize_pair_scores(*swap_p, fc_group, fc_boot_w)
        s_desc = summarize_pair_scores(*desc_p, fc_group, fc_boot_w)

        sh_inds = np.stack([p[0] for p in shuf_ps], axis=0)
        sh_asss = np.stack([p[1] for p in shuf_ps], axis=0)
        max_shuf_ind = float(sh_inds.mean(axis=1).max())
        max_shuf_ass = float(sh_asss.mean(axis=1).max())

        d_swap = paired_diff_summary(live_p[0], swap_p[0], fc_boot_w)
        d_shuf = paired_diff_summary(live_p[0], sh_inds.mean(axis=0), fc_boot_w)
        d_desc = paired_diff_summary(live_p[0], desc_p[0], fc_boot_w)
        d_const_ind = paired_diff_summary(live_p[0], const_p[0], fc_boot_w)
        d_const_ass = paired_diff_summary(live_p[1], const_p[1], fc_boot_w)
        d_stat_ind = paired_diff_summary(live_p[0], stat_p[0], fc_boot_w)
        d_stat_ass = paired_diff_summary(live_p[1], stat_p[1], fc_boot_w)
        min_c = min(s_live["by_contrast"][g]["ind"] for g in GROUP_NAMES)

        l_sets = summary_models[mkey]["forced_choice"]["arms"]["dyn_post_only__topo_live"]["by_set"]
        sw_sets = summary_models[mkey]["forced_choice"]["arms"]["dyn_post_only__topo_live_swap"]["by_set"]
        passing_sets = [s for s in FC_PRIMARY_SETS if l_sets[s]["ind"] > 0.55 and sw_sets[s]["ind"] < 0.45]

        tier1_checks = {
            "ind_ci_lo_gt_50": s_live["ind_ci"][0] > 0.50,
            "ass_ci_lo_gt_50": s_live["ass_ci"][0] > 0.50,
            "label_swap_ind_lt_50": s_swap["ind"] < 0.50,
            "live_minus_swap_ind_ci_lo_gt_0": d_swap["ci"][0] > 0.0,
            "live_gt_max_shuf_ind": s_live["ind"] > max_shuf_ind,
            "live_minus_mean_shuf_ind_ci_lo_gt_0": d_shuf["ci"][0] > 0.0,
            "live_minus_desc_ind_ci_lo_gt_0": d_desc["ci"][0] > 0.0,
        }
        t1_pass = bool(all(tier1_checks.values()))

        tier2_checks = {
            "tier1_passed": t1_pass,
            "ind_ci_lo_gt_56": s_live["ind_ci"][0] > 0.56,
            "ass_ci_lo_gt_60": s_live["ass_ci"][0] > 0.60,
            "all_3_contrasts_ind_gt_50": min_c > 0.50,
            "same_choice_lt_75": s_live["same_choice"] < 0.75,
            "label_swap_ind_lt_45": s_swap["ind"] < 0.45,
            "label_swap_ass_lt_45": s_swap["ass"] < 0.45,
            "live_minus_swap_ind_ci_lo_gt_10": d_swap["ci"][0] > 0.10,
            "live_gt_max_shuf_ass": s_live["ass"] > max_shuf_ass,
            "breadth_ge_5_of_8": len(passing_sets) >= 5,
            "dyn_beats_or_matches_const_ind": (d_const_ind["ci"][1] >= 0.0) and (s_live["ind"] >= s_const["ind"] - 0.01),
            "dyn_beats_or_matches_const_ass": (d_const_ass["ci"][1] >= 0.0) and (s_live["ass"] >= s_const["ass"] - 0.01),
        }
        t2_pass = bool(all(tier2_checks.values()))

        return {
            "kind": "forced_choice",
            "model": mkey,
            "verdict": _verdict_str(t1_pass, t2_pass),
            "tier1_pass": t1_pass,
            "tier1_checks": tier1_checks,
            "tier2_pass": t2_pass,
            "tier2_checks": tier2_checks,
            "dyn_post_only": s_live,
            "dyn_post_only_static": s_stat,
            "const_post_only": s_const,
            "label_swap": s_swap,
            "desc_15d": s_desc,
            "max_shuf_ind": max_shuf_ind,
            "max_shuf_ass": max_shuf_ass,
            "breadth_count": len(passing_sets),
            "breadth_passing_sets": passing_sets,
            "diffs": {
                "live_minus_swap_ind": d_swap,
                "live_minus_mean_shuf_ind": d_shuf,
                "live_minus_desc_ind": d_desc,
                "dyn_minus_const_ind": d_const_ind,
                "dyn_minus_const_ass": d_const_ass,
                "live_minus_static_e2e_ind": d_stat_ind,
                "live_minus_static_e2e_ass": d_stat_ass,
            },
            "diagnostics": {
                "dyn_strictly_beats_const_ind": bool(d_const_ind["ci"][0] > 0.0),
                "dyn_strictly_beats_const_ass": bool(d_const_ass["ci"][0] > 0.0),
                "live_strictly_beats_static_ind": bool(d_stat_ind["ci"][0] > 0.0),
                "live_strictly_beats_static_ass": bool(d_stat_ass["ci"][0] > 0.0),
            },
        }

    gates = {
        "FG1": _eval_fg_gate("qwen", "gen_spatial_open"),
        "FG2": _eval_fg_gate("olmo2", "gen_spatial_open"),
        "FG3": _eval_fg_gate("qwen", "gen_term_direct"),
        "FG4": _eval_fg_gate("olmo2", "gen_term_direct"),
        "FC1": _eval_fc_gate("qwen"),
        "FC2": _eval_fc_gate("olmo2"),
    }

    return {
        "experiment": "M2D-L19A",
        "tier": meta["tier"],
        "seed": SEED,
        "n_boot": n_boot,
        "meta": {
            "batch_size": meta["batch_size"],
            "lam_diff": meta["lam_diff"],
            "tau_primary": meta["tau_primary"],
            "alpha_primary": meta["alpha_primary"],
            "alpha_diag": meta["alpha_diag"],
            "gamma_max": meta["gamma_max"],
            "max_new_tokens": meta["max_new_tokens"],
            "use_cache": meta["use_cache"],
            "execution_commit": meta["execution_commit"],
            "execution_dirty": meta["execution_dirty"],
            "run_gpu_sha256": meta["run_gpu_sha256"],
            "max_tile_copy_spread": meta["max_tile_copy_spread"],
            "bundle_commit": meta["bundle_lock"]["commit"],
            "bundle_dirty": meta["bundle_lock"]["dirty"],
            "molecular_l19a_sha256": meta["bundle_lock"]["molecular_l19a_sha256"],
            "source_molecular_l18_sha256": meta["bundle_lock"]["source_molecular_l18_sha256"],
            "source_molecular_l17_sha256": meta["bundle_lock"]["source_molecular_l17_sha256"],
            "source_texts_l18_sha256": meta["bundle_lock"]["source_texts_l18_sha256"],
            "protocol_sha256": meta["bundle_lock"]["protocol_sha256"],
            "elapsed_s": meta.get("elapsed_s"),
        },
        "gate_summary": {
            "tier1_passed": sum(1 for g in gates.values() if g["tier1_pass"]),
            "tier2_passed": sum(1 for g in gates.values() if g["tier2_pass"]),
            "total": len(gates),
            "verdicts": {k: v["verdict"] for k, v in gates.items()},
        },
        "gates": gates,
        "models": summary_models,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("raw_dir", type=Path)
    ap.add_argument("mol_path", type=Path)
    ap.add_argument("out_json", type=Path)
    ap.add_argument("--n-boot", type=int, default=N_BOOT)
    args = ap.parse_args()

    res = analyze_run(args.raw_dir.resolve(), args.mol_path.resolve(), n_boot=args.n_boot)
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(res, sort_keys=True, indent=2, allow_nan=False) + "\n")
    print(f"[M2D-L19A analyze] {res['gate_summary']}", flush=True)
    for gname, g in res["gates"].items():
        t1_ok = sum(1 for v in g["tier1_checks"].values() if v)
        t1_tot = len(g["tier1_checks"])
        t2_ok = sum(1 for v in g["tier2_checks"].values() if v)
        t2_tot = len(g["tier2_checks"])
        print(
            f"  {gname}: {g['verdict']:20s} | Tier1 {t1_ok}/{t1_tot} | Tier2 {t2_ok}/{t2_tot}",
            flush=True,
        )


if __name__ == "__main__":
    main()
