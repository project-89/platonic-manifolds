"""Offline deterministic analyzer for M2D-L18 (zero GPU dependency)."""
from __future__ import annotations

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import re

import numpy as np

SEED = 20261222
N_BOOT = 9999
SITES = np.array([[0, 1], [0, 2], [1, 2]], dtype=np.int32)
SITE_NAMES = ("ortho", "meta", "para")
GROUP_NAMES = ("2-3", "2-4", "3-4")
BROADER_FAMILY_NAMES = ("methyl", "methoxy", "pyridyl")
L9_PRIMARY_SETS = ("a1", "a2", "a3", "a4", "b1", "b2", "b3", "b4")
L9_ALL_SETS = ("a1", "a2", "a3", "a4", "b1", "b2", "b3", "b4", "example", "familiar")
BROADER_PRIMARY_SETS = ("s1", "s2", "s3", "s4", "s5", "s6", "s7", "s8")
BROADER_ALL_SETS = ("s1", "s2", "s3", "s4", "s5", "s6", "s7", "s8", "example", "familiar")

# Locked, negation-safe, context-bound deterministic 3-class geometric regex parser
RE_UNICODE_APOS = re.compile(r"[\u2018\u2019\u02bc\u2032`]")
RE_UNICODE_DASH = re.compile(r"[\u2010\u2011\u2012\u2013\u2014\u2015\u2212\u00ad]")
RE_NEGATION = re.compile(
    r"\b(?:not|never|neither|nor|cannot|without|instead\s+of|rather\s+than)\b"
    r"|\b[a-z]+n't\b"
    r"|\bnon[-\s]+(?:adjacent|ortho|meta|para|opposite|neighbo(?:u)?ring|consecutive)\b"
    r"|\bno\s+(?:ortho|meta|para|adjacent|opposite)\b",
    re.IGNORECASE,
)
RE_ORTHO = re.compile(
    r"(?:"
    r"\bortho\b|"
    r"\b1\s*,\s*2(?:(?:-|\s+)(?:disubstituted|substituted|positions?|isomer|orientation|relationship|arrangement))?\b|"
    r"\bpositions?\s+1\s+and\s+2\b|"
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
    r"\b1\s*,\s*3(?:(?:-|\s+)(?:disubstituted|substituted|positions?|isomer|orientation|relationship|arrangement))?\b|"
    r"\bpositions?\s+1\s+and\s+3\b|"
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
    r"\b1\s*,\s*4(?:(?:-|\s+)(?:disubstituted|substituted|positions?|isomer|orientation|relationship|arrangement))?\b|"
    r"\bpositions?\s+1\s+and\s+4\b|"
    r"\b(?:directly\s+)?opposite\b|"
    r"\b(?:directly\s+)?across\s+(?:the\s+ring\s+)?from\s+each\s+other\b|"
    r"\bdirectly\s+across\b|"
    r"\b180\s*(?:°|deg(?:rees?)?\b)|"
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


def extract_first_sentence(text: str) -> str:
    norm = RE_UNICODE_APOS.sub("'", text)
    norm = RE_UNICODE_DASH.sub("-", norm)
    m = RE_SENT_END.search(norm)
    return norm[: m.start()].strip() if m else norm.strip()


def parse_spatial_label(text: str) -> str:
    """Deterministic negation-safe mutually-exclusive 3-class spatial parser -> 'ortho'|'meta'|'para'|'none'|'conflict'."""
    sent = extract_first_sentence(text)
    if RE_NEGATION.search(sent):
        return "none"
    hits = []
    if RE_ORTHO.search(sent):
        hits.append("ortho")
    if RE_META.search(sent):
        hits.append("meta")
    if RE_PARA.search(sent):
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
    family: np.ndarray | None = None,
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
    out = {
        "ind": float(ind_p.mean()),
        "ind_ci": [ind_ci[0], ind_ci[1]],
        "ass": float(ass_p.mean()),
        "ass_ci": [ass_ci[0], ass_ci[1]],
        "same_choice": float(same_p.mean()),
        "same_choice_ci": [same_ci[0], same_ci[1]],
        "alpha": alpha,
        "by_contrast": by_g,
    }
    if family is not None:
        by_f = {}
        for fi, fn in enumerate(BROADER_FAMILY_NAMES):
            m = family == fi
            by_f[fn] = {
                "ind": float(ind_p[m].mean()),
                "ass": float(ass_p[m].mean()),
                "same_choice": float(same_p[m].mean()),
            }
        out["by_family"] = by_f
    return out


def paired_diff_summary(a_p: np.ndarray, b_p: np.ndarray, boot_w: np.ndarray, alpha: float = 0.05) -> dict:
    d = a_p - b_p
    lo, hi = ci_from_draws(boot_w @ d, alpha=alpha)
    return {"diff": float(d.mean()), "ci": [lo, hi], "alpha": alpha}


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
    texts_list: list[str], group: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, Counter]:
    """Score 2*N_pairs free generations (or 1 repeated unpatched string) into per-pair arrays, incl. partner-wrong exact3."""
    n_p = len(group)
    if len(texts_list) == 1:
        labels = [parse_spatial_label(texts_list[0])] * (2 * n_p)
    elif len(texts_list) == 2 * n_p:
        labels = [parse_spatial_label(t) for t in texts_list]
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
        # Literal label-blind partner-exchange wrong rate: molecule A predicted B's site or B predicted A's site
        wa = 1.0 if la == sb else 0.0
        wb = 1.0 if lb == sa else 0.0
        partner_wrong_exact3[i] = 0.5 * (wa + wb)
        both_correct[i] = 1.0 if (la == sa and lb == sb) else 0.0
        parsed_rate[i] = 0.5 * ((1.0 if la in SITE_NAMES else 0.0) + (1.0 if lb in SITE_NAMES else 0.0))

    return pair_disc, exact3, partner_wrong_exact3, both_correct, parsed_rate, Counter(labels)


def summarize_free_gen_arm(
    texts_list: list[str], group: np.ndarray, boot_w: np.ndarray, *, family: np.ndarray | None = None
) -> tuple[dict, np.ndarray, np.ndarray]:
    pd, ex, pw, bc, pr, counts = score_free_gen_per_pair(texts_list, group)
    draws = boot_w @ np.column_stack([pd, ex, pw, bc, pr])
    pd_ci = ci_from_draws(draws[:, 0])
    ex_ci = ci_from_draws(draws[:, 1])
    pw_ci = ci_from_draws(draws[:, 2])
    bc_ci = ci_from_draws(draws[:, 3])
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
        "label_counts": dict(sorted(counts.items())),
        "by_contrast": by_g,
    }
    if family is not None:
        out["by_family"] = {
            BROADER_FAMILY_NAMES[fi]: {
                "pair_disc": float(pd[family == fi].mean()),
                "exact3": float(ex[family == fi].mean()),
                "parsed_rate": float(pr[family == fi].mean()),
            }
            for fi in range(3)
        }
    return out, pd, ex


def analyze_run(raw_dir: Path, mol_path: Path, n_boot: int = N_BOOT) -> dict:
    meta = json.loads((raw_dir / "run_meta.json").read_bytes())
    fg_data = json.loads((raw_dir / "free_gen.json").read_bytes())
    arrs = dict(np.load(raw_dir / "part_wording_blind_v2.npz"))
    for k, v in arrs.items():
        if np.issubdtype(v.dtype, np.floating) and not np.all(np.isfinite(v)):
            raise ValueError(f"Non-finite values in part_wording_blind_v2.npz[{k}]")

    expected_mol_sha = meta.get("bundle_lock", {}).get("molecular_l18_sha256")
    if expected_mol_sha and digest(mol_path) != expected_mol_sha:
        raise ValueError(f"molecular_l18.npz SHA mismatch vs run_meta.json: expected {expected_mol_sha}")
    if float(meta.get("max_tile_copy_spread", 0.0)) > 1e-6:
        raise ValueError(f"Tile copy spread exceeded 1e-6: {meta.get('max_tile_copy_spread')}")

    mol = dict(np.load(mol_path))
    panel_meta = {
        "l16_fresh": {
            "group": mol["l16_group"].astype(np.int32),
            "cell": mol["l16_cell"].astype(np.int32),
            "family": None,
            "boot_w": stratified_boot_weights(mol["l16_cell"].astype(np.int32), n_boot=n_boot, seed=SEED),
            "fg_idx": mol["l16_free_gen_pair_idx"].astype(np.int32),
            "atlas_key": "halogen",
            "primary_sets": L9_PRIMARY_SETS,
            "all_sets": L9_ALL_SETS,
        },
        "broader": {
            "group": mol["broader_test_group"].astype(np.int32),
            "cell": mol["broader_test_cell"].astype(np.int32),
            "family": mol["broader_test_family"].astype(np.int32),
            "boot_w": stratified_boot_weights(mol["broader_test_cell"].astype(np.int32), n_boot=n_boot, seed=SEED + 1),
            "fg_idx": mol["broader_free_gen_pair_idx"].astype(np.int32),
            "atlas_key": "broader",
            "primary_sets": BROADER_PRIMARY_SETS,
            "all_sets": BROADER_ALL_SETS,
        },
    }
    fg_boot_w = {
        pk: stratified_boot_weights(pm["cell"][pm["fg_idx"]], n_boot=n_boot, seed=SEED + (10 if pk == "l16_fresh" else 11))
        for pk, pm in panel_meta.items()
    }

    def _pair_scores(mkey: str, panel_key: str, arm: str, slices: list[tuple[int, int]], metric: str = "full_mean_lp"):
        arms = meta["models"][mkey]["arms"][panel_key]
        idx = arms.index(arm)
        lp = arrs[f"{mkey}__{panel_key}__{metric}"][idx]
        base = arrs[f"{mkey}__{panel_key}__unpatched__{metric}"][0]
        return score_triplets_per_pair(lp, base, slices, panel_meta[panel_key]["group"])

    summary_models: dict = {}
    fg_pair_cache: dict = {}

    for mkey, mmeta in meta["models"].items():
        oracles_out: dict = {}
        arms_out: dict = {}
        contrasts_out: dict = {}

        for pkey, pm in panel_meta.items():
            akey = pm["atlas_key"]
            smap = {k: tuple(v) for k, v in mmeta["token_info"][akey]["set_slices"].items()}
            prim_sl = [smap[s] for s in pm["primary_sets"]]

            oracles_out[pkey] = {}
            for oname in mmeta["oracles"][pkey]:
                lp3 = arrs[f"{mkey}__{pkey}__oracle__{oname}__full_mean_lp"]
                base = arrs[f"{mkey}__{pkey}__unpatched__full_mean_lp"][0]
                oracles_out[pkey][oname] = {
                    "pooled_8_unfamiliar": score_oracle_3(lp3, base, prim_sl),
                    "by_set": {s: score_oracle_3(lp3, base, [smap[s]]) for s in pm["all_sets"]},
                }

            arms_out[pkey] = {}
            for aname in mmeta["arms"][pkey]:
                p_f = _pair_scores(mkey, pkey, aname, prim_sl, "full_mean_lp")
                p_t = _pair_scores(mkey, pkey, aname, prim_sl, "tail_mean_lp")
                p_s = _pair_scores(mkey, pkey, aname, prim_sl, "full_sum_lp")
                arms_out[pkey][aname] = {
                    "pooled_8_unfamiliar_full_mean_lp": summarize_pair_scores(*p_f, pm["group"], pm["boot_w"], family=pm["family"]),
                    "pooled_8_unfamiliar_tail_mean_lp": summarize_pair_scores(*p_t, pm["group"], pm["boot_w"], family=pm["family"]),
                    "pooled_8_unfamiliar_full_sum_lp": summarize_pair_scores(*p_s, pm["group"], pm["boot_w"], family=pm["family"]),
                    "by_set": {
                        s: summarize_pair_scores(
                            *_pair_scores(mkey, pkey, aname, [smap[s]], "full_mean_lp"),
                            pm["group"], pm["boot_w"], family=pm["family"],
                        )
                        for s in pm["all_sets"]
                    },
                }

            # Deconfounded routing, pure colon-coverage toggle, atlas-pooling, & bridge/static contrasts
            dpo = _pair_scores(mkey, pkey, "dyn_post_only__topo_live", prim_sl)
            cpo = _pair_scores(mkey, pkey, "const_post_only__topo_live", prim_sl)
            cdp = _pair_scores(mkey, pkey, "colon_plus_dyn_post__topo_live", prim_sl)
            dwc = _pair_scores(mkey, pkey, "dyn_with_colon__topo_live", prim_sl)
            cwc = _pair_scores(mkey, pkey, "const_with_colon__topo_live", prim_sl)
            c_dict = {
                "routing_post_only_ind": paired_diff_summary(dpo[0], cpo[0], pm["boot_w"]),
                "routing_post_only_ass": paired_diff_summary(dpo[1], cpo[1], pm["boot_w"]),
                "pure_colon_cov_ind": paired_diff_summary(cdp[0], dpo[0], pm["boot_w"]),
                "pure_colon_cov_ass": paired_diff_summary(cdp[1], dpo[1], pm["boot_w"]),
                "atlas_pool_m0_ind": paired_diff_summary(dwc[0], cdp[0], pm["boot_w"]),
                "atlas_pool_m0_ass": paired_diff_summary(dwc[1], cdp[1], pm["boot_w"]),
                "routing_with_colon_ind": paired_diff_summary(dwc[0], cwc[0], pm["boot_w"]),
                "routing_with_colon_ass": paired_diff_summary(dwc[1], cwc[1], pm["boot_w"]),
                "colon_cov_const_ind": paired_diff_summary(cwc[0], cpo[0], pm["boot_w"]),
                "colon_cov_const_ass": paired_diff_summary(cwc[1], cpo[1], pm["boot_w"]),
            }
            if pkey == "l16_fresh":
                r05 = _pair_scores(mkey, pkey, "raw_ft_a0.5__topo_live", prim_sl)
                n05 = _pair_scores(mkey, pkey, "dyn_with_colon_a0.5__topo_live", prim_sl)
                c_dict["norm_restore_at_a0.5_ind"] = paired_diff_summary(n05[0], r05[0], pm["boot_w"])
                c_dict["norm_restore_at_a0.5_ass"] = paired_diff_summary(n05[1], r05[1], pm["boot_w"])
                c_dict["norm_a0.75_minus_raw_a0.5_ind"] = paired_diff_summary(dwc[0], r05[0], pm["boot_w"])
                c_dict["norm_a0.75_minus_raw_a0.5_ass"] = paired_diff_summary(dwc[1], r05[1], pm["boot_w"])
            else:
                se = _pair_scores(mkey, pkey, "dyn_with_colon__topo_static_e2e", prim_sl)
                c_dict["broader_live_minus_static_e2e_ind"] = paired_diff_summary(dwc[0], se[0], pm["boot_w"])
                c_dict["broader_live_minus_static_e2e_ass"] = paired_diff_summary(dwc[1], se[1], pm["boot_w"])
            contrasts_out[pkey] = c_dict

        # Free generation summaries
        fg_out: dict = {}
        fg_pair_cache[mkey] = {}
        for fg_name, fg_entry in fg_data["models"][mkey].items():
            pkey = "broader" if fg_name == "gen_lead_broader" else "l16_fresh"
            pm = panel_meta[pkey]
            sub_g = pm["group"][pm["fg_idx"]]
            sub_f = pm["family"][pm["fg_idx"]] if pm["family"] is not None else None
            bw = fg_boot_w[pkey]
            fg_out[fg_name] = {"prompt": fg_entry["prompt"], "arms": {}, "oracle_3_parsed": None, "diffs": {}}
            fg_pair_cache[mkey][fg_name] = {}

            for aname, txts in fg_entry["arms"].items():
                if aname == "oracle_3":
                    fg_out[fg_name]["oracle_3_parsed"] = [
                        {"site": SITE_NAMES[i], "label": parse_spatial_label(txts[i]), "text": txts[i]}
                        for i in range(3)
                    ]
                    continue
                summ, pd, ex = summarize_free_gen_arm(txts, sub_g, bw, family=sub_f)
                fg_out[fg_name]["arms"][aname] = summ
                fg_pair_cache[mkey][fg_name][aname] = (summ, pd, ex, bw)

            if "topo_live" in fg_pair_cache[mkey][fg_name] and "topo_live_swap" in fg_pair_cache[mkey][fg_name]:
                _, pd_l, _, bw = fg_pair_cache[mkey][fg_name]["topo_live"]
                _, pd_sw, _, _ = fg_pair_cache[mkey][fg_name]["topo_live_swap"]
                fg_out[fg_name]["diffs"]["live_minus_swap_pair_disc"] = paired_diff_summary(pd_l, pd_sw, bw)
                if "unpatched" in fg_pair_cache[mkey][fg_name]:
                    _, pd_u, _, _ = fg_pair_cache[mkey][fg_name]["unpatched"]
                    fg_out[fg_name]["diffs"]["live_minus_unpatched_pair_disc"] = paired_diff_summary(pd_l, pd_u, bw)
                if "topo_live_shuf_0" in fg_pair_cache[mkey][fg_name]:
                    _, pd_sh, _, _ = fg_pair_cache[mkey][fg_name]["topo_live_shuf_0"]
                    fg_out[fg_name]["diffs"]["live_minus_shuf0_pair_disc"] = paired_diff_summary(pd_l, pd_sh, bw)
                if "desc_15d" in fg_pair_cache[mkey][fg_name]:
                    _, pd_d, _, _ = fg_pair_cache[mkey][fg_name]["desc_15d"]
                    fg_out[fg_name]["diffs"]["live_minus_desc_pair_disc"] = paired_diff_summary(pd_l, pd_d, bw)

        summary_models[mkey] = {
            "primary_cut": mmeta["primary_cut"],
            "atlas_stats": mmeta["atlas_stats"],
            "gamma_diagnostics": mmeta["gamma_diagnostics"],
            "field_norm_diagnostics": mmeta["field_norm_diagnostics"],
            "norm_match_diagnostics": mmeta.get("norm_match_diagnostics", {}),
            "free_gen_stats": mmeta["free_gen_stats"],
            "parity": mmeta["parity"],
            "oracles": oracles_out,
            "arms": arms_out,
            "factorial_contrasts": contrasts_out,
            "free_gen": fg_out,
        }

    # ---- Evaluate All 8 Preregistered Gates (exact 1-to-1 match with PROTOCOL.md §4) ----
    def _eval_wording_blind_gate(mkey: str, pkey: str, *, require_all_families: bool = False) -> dict:
        pm = panel_meta[pkey]
        akey = pm["atlas_key"]
        smap = {k: tuple(v) for k, v in meta["models"][mkey]["token_info"][akey]["set_slices"].items()}
        prim_sl = [smap[s] for s in pm["primary_sets"]]

        live_p = _pair_scores(mkey, pkey, "dyn_with_colon__topo_live", prim_sl)
        swap_p = _pair_scores(mkey, pkey, "dyn_with_colon__topo_live_swap", prim_sl)
        shuf_ps = [_pair_scores(mkey, pkey, f"dyn_with_colon__topo_live_shuf_{i}", prim_sl) for i in range(4)]
        desc_p = _pair_scores(mkey, pkey, "dyn_with_colon__desc_15d", prim_sl)
        col_p = _pair_scores(mkey, pkey, "colon_single__topo_live", prim_sl)

        live_s = summarize_pair_scores(*live_p, pm["group"], pm["boot_w"], family=pm["family"])
        swap_s = summarize_pair_scores(*swap_p, pm["group"], pm["boot_w"], family=pm["family"])
        desc_s = summarize_pair_scores(*desc_p, pm["group"], pm["boot_w"], family=pm["family"])

        shuf_inds = np.stack([p[0] for p in shuf_ps], axis=0)
        shuf_asss = np.stack([p[1] for p in shuf_ps], axis=0)
        shuf_mean_ind_p = shuf_inds.mean(axis=0)
        shuf_max_ind = float(shuf_inds.mean(axis=1).max())
        shuf_max_ass = float(shuf_asss.mean(axis=1).max())

        d_swap = paired_diff_summary(live_p[0], swap_p[0], pm["boot_w"])
        d_shuf = paired_diff_summary(live_p[0], shuf_mean_ind_p, pm["boot_w"])
        d_desc = paired_diff_summary(live_p[0], desc_p[0], pm["boot_w"])
        d_col = paired_diff_summary(live_p[0], col_p[0], pm["boot_w"])
        min_c = min(live_s["by_contrast"][g]["ind"] for g in GROUP_NAMES)

        l_sets = summary_models[mkey]["arms"][pkey]["dyn_with_colon__topo_live"]["by_set"]
        sw_sets = summary_models[mkey]["arms"][pkey]["dyn_with_colon__topo_live_swap"]["by_set"]
        passing_sets = [s for s in pm["primary_sets"] if l_sets[s]["ind"] > 0.55 and sw_sets[s]["ind"] < 0.45]

        checks = {
            "ind_ci_lb_gt_56": live_s["ind_ci"][0] > 0.56,
            "ass_ci_lb_gt_60": live_s["ass_ci"][0] > 0.60,
            "all_contrasts_gt_50": min_c > 0.50,
            "same_choice_lt_75": live_s["same_choice"] < 0.75,
            "swap_ind_lt_45": swap_s["ind"] < 0.45,
            "swap_ass_lt_45": swap_s["ass"] < 0.45,
            "live_minus_swap_ci_lb_gt_10": d_swap["ci"][0] > 0.10,
            "live_gt_max_shuffle_ind": live_s["ind"] > shuf_max_ind,
            "live_gt_max_shuffle_ass": live_s["ass"] > shuf_max_ass,
            "live_minus_mean_shuffle_ci_lb_gt_0": d_shuf["ci"][0] > 0.0,
            "live_minus_desc_ci_lb_gt_0": d_desc["ci"][0] > 0.0,
            "matched_full_minus_colon_single_ci_lb_gt_04": d_col["ci"][0] > 0.04,
            "breadth_ge_5_of_8": len(passing_sets) >= 5,
        }
        if require_all_families:
            min_f = min(live_s["by_family"][f]["ind"] for f in BROADER_FAMILY_NAMES)
            checks["all_3_broader_families_gt_54"] = min_f > 0.54
        return {
            "pass": bool(all(checks.values())),
            "checks": checks,
            "live": live_s,
            "swap": swap_s,
            "diffs": {
                "live_minus_swap_ind": d_swap,
                "live_minus_mean_shuffle_ind": d_shuf,
                "live_minus_desc_ind": d_desc,
                "matched_full_minus_colon_single_ind": d_col,
                "colon_single_ind": float(col_p[0].mean()),
                "max_shuffle_ind": shuf_max_ind,
                "max_shuffle_ass": shuf_max_ass,
                "desc_ind": desc_s["ind"],
            },
            "breadth_count": len(passing_sets),
            "breadth_passing_sets": passing_sets,
        }

    def _eval_routing_gate(mkey: str) -> dict:
        dpo_s = summary_models[mkey]["arms"]["l16_fresh"]["dyn_post_only__topo_live"]["pooled_8_unfamiliar_full_mean_lp"]
        dpo_sw = summary_models[mkey]["arms"]["l16_fresh"]["dyn_post_only__topo_live_swap"]["pooled_8_unfamiliar_full_mean_lp"]
        cpo_s = summary_models[mkey]["arms"]["l16_fresh"]["const_post_only__topo_live"]["pooled_8_unfamiliar_full_mean_lp"]
        r_ind = summary_models[mkey]["factorial_contrasts"]["l16_fresh"]["routing_post_only_ind"]
        r_ass = summary_models[mkey]["factorial_contrasts"]["l16_fresh"]["routing_post_only_ass"]
        checks = {
            "dyn_post_only_ind_ci_lb_gt_56": dpo_s["ind_ci"][0] > 0.56,
            "dyn_post_only_swap_ind_lt_45": dpo_sw["ind"] < 0.45,
            "dyn_minus_const_post_only_ind_ci_lb_gt_0": r_ind["ci"][0] > 0.0,
            "dyn_minus_const_post_only_ass_ci_lb_gt_0": r_ass["ci"][0] > 0.0,
        }
        return {
            "pass": bool(all(checks.values())),
            "checks": checks,
            "dyn_post_only": dpo_s,
            "dyn_post_only_swap": dpo_sw,
            "const_post_only": cpo_s,
            "dyn_minus_const_ind": r_ind,
            "dyn_minus_const_ass": r_ass,
        }

    def _eval_free_gen_gate(mkey: str) -> dict:
        fg_c = fg_pair_cache[mkey]["gen_lead_hal"]
        s_live, pd_l, ex_l, bw = fg_c["topo_live"]
        s_swap, pd_sw, ex_sw, _ = fg_c["topo_live_swap"]
        s_shuf, pd_sh, _, _ = fg_c["topo_live_shuf_0"]
        s_desc, pd_ds, _, _ = fg_c["desc_15d"]
        s_unp, pd_u, _, _ = fg_c["unpatched"]
        d_sw = paired_diff_summary(pd_l, pd_sw, bw)
        d_sh = paired_diff_summary(pd_l, pd_sh, bw)
        d_ds = paired_diff_summary(pd_l, pd_ds, bw)
        d_un = paired_diff_summary(pd_l, pd_u, bw)
        checks = {
            "live_pair_disc_ci_lb_gt_55": s_live["pair_disc_ci"][0] > 0.55,
            "label_swap_pair_disc_lt_45": s_swap["pair_disc"] < 0.45,
            "live_minus_label_swap_pair_disc_ci_lb_gt_10": d_sw["ci"][0] > 0.10,
            "live_minus_shuf0_pair_disc_ci_lb_gt_0": d_sh["ci"][0] > 0.0,
            "live_minus_desc_pair_disc_ci_lb_gt_0": d_ds["ci"][0] > 0.0,
            "live_minus_unpatched_pair_disc_ci_lb_gt_0": d_un["ci"][0] > 0.0,
            "live_exact3_gt_label_swap_exact3": s_live["exact3"] > s_swap["exact3"],
            "live_exact3_gt_partner_wrong_exact3": s_live["exact3"] > s_live["partner_wrong_exact3"],
        }
        return {
            "pass": bool(all(checks.values())),
            "checks": checks,
            "live": s_live,
            "swap": s_swap,
            "shuf_0": s_shuf,
            "desc_15d": s_desc,
            "unpatched": s_unp,
            "diffs": {
                "live_minus_swap_pair_disc": d_sw,
                "live_minus_shuf0_pair_disc": d_sh,
                "live_minus_desc_pair_disc": d_ds,
                "live_minus_unpatched_pair_disc": d_un,
            },
        }

    gates = {
        "N1": _eval_wording_blind_gate("qwen", "l16_fresh", require_all_families=False),
        "N2": _eval_wording_blind_gate("olmo2", "l16_fresh", require_all_families=False),
        "R1": _eval_routing_gate("qwen"),
        "R2": _eval_routing_gate("olmo2"),
        "B1": _eval_wording_blind_gate("qwen", "broader", require_all_families=True),
        "B2": _eval_wording_blind_gate("olmo2", "broader", require_all_families=True),
        "F1": _eval_free_gen_gate("qwen"),
        "F2": _eval_free_gen_gate("olmo2"),
    }
    n_pass = sum(1 for g in gates.values() if g["pass"])

    return {
        "experiment": "M2D-L18",
        "tier": meta["tier"],
        "seed": SEED,
        "n_boot": n_boot,
        "meta": {
            "batch_size": meta["batch_size"],
            "lam_diff": meta["lam_diff"],
            "tau_primary": meta["tau_primary"],
            "alpha_primary": meta["alpha_primary"],
            "gamma_max": meta["gamma_max"],
            "max_new_tokens": meta["max_new_tokens"],
            "execution_commit": meta["execution_commit"],
            "execution_dirty": meta["execution_dirty"],
            "run_gpu_sha256": meta["run_gpu_sha256"],
            "max_tile_copy_spread": meta["max_tile_copy_spread"],
            "bundle_commit": meta["bundle_lock"]["commit"],
            "bundle_dirty": meta["bundle_lock"]["dirty"],
            "molecular_l18_sha256": meta["bundle_lock"]["molecular_l18_sha256"],
            "protocol_sha256": meta["bundle_lock"]["protocol_sha256"],
            "broader_stats": meta["bundle_lock"]["broader_stats"],
            "broader_manifold_diagnostics": meta["bundle_lock"]["broader_manifold_diagnostics"],
            "elapsed_s": meta.get("elapsed_s"),
        },
        "gate_summary": {
            "passed": n_pass,
            "total": len(gates),
            "verdicts": {k: ("PASS" if v["pass"] else "FAIL") for k, v in gates.items()},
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
    print(f"[M2D-L18 analyze] {res['gate_summary']}", flush=True)
    for gname, g in res["gates"].items():
        n_ok = sum(1 for v in g["checks"].values() if v)
        n_tot = len(g["checks"])
        print(f"  {gname}: {'PASS' if g['pass'] else 'FAIL'} ({n_ok}/{n_tot})", flush=True)


if __name__ == "__main__":
    main()
