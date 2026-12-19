"""M3D-21 Summary. Exact Holm-5 IUT decisions, 99,999 paired sign flips, 10,000 group bootstraps, and full scoreboards."""

from collections import defaultdict
from hashlib import sha256
import numpy as np
from scipy.stats import pearsonr, spearmanr

from .adapter import require
from .cavity_physics import CHANNEL_NAMES, SWITCH_CHECKPOINTS
from .cavity_transfer import (CORE_COMPARATORS, H4_COMPARATORS, H5_COMPARATORS,
                              SCALAR_ARMS, SWITCH_COMPARATORS)
from .pauli_summary import _holm_adjust, fractional_top_k

FLIPS = 99999
BOOT = 10000
ALPHA = 0.05
TRAP_WEIGHTS = np.array([0.125, 0.25, 0.25, 0.25, 0.125], dtype=np.float64)


def _seed_from_tag(tag):
    return int.from_bytes(sha256(tag.encode("utf-8")).digest()[:8], "little") % (2**31 - 1)


def paired_group_diff_stats(grp_diffs, weights=None, tag="", flips=FLIPS, boot=BOOT):
    """One-sided paired group sign-flip p-value (99,999 flips, floor 1e-5) & 95% group bootstrap CI (10,000 draws)."""
    d = np.asarray(grp_diffs, dtype=np.float64)
    n_g = len(d)
    require(n_g >= 2 and np.isfinite(d).all(), f"Invalid group diffs for {tag}")
    w = np.ones(n_g, dtype=np.float64) / float(n_g) if weights is None else np.asarray(weights, dtype=np.float64)
    w_sum = float(np.sum(w))
    require(w_sum > 0.0, f"Nonpositive group weights for {tag}")
    w = w / w_sum
    wd = w * d
    obs = float(np.sum(wd))
    tol = max(1e-12, 1e-12 * float(np.sum(np.abs(wd))))
    n_eff = float(1.0 / np.sum(w * w))

    # Chunked deterministic sign flips (identically generated int8 stream -> minimal memory)
    rng_f = np.random.default_rng(_seed_from_tag(f"m3d21:flip:{tag}"))
    bits = rng_f.integers(0, 2, size=(int(flips), n_g), dtype=np.int8)
    exceed = 0
    chunk = 25000
    for s in range(0, int(flips), chunk):
        signs = (2 * bits[s : s + chunk] - 1).astype(np.float64)
        perm = signs @ wd
        exceed += int(np.sum(perm >= obs - tol))
    p_one = float((1 + exceed) / (int(flips) + 1))

    # Deterministic group bootstrap 95% CI
    rng_b = np.random.default_rng(_seed_from_tag(f"m3d21:boot:{tag}"))
    idx = rng_b.integers(0, n_g, size=(int(boot), n_g))
    boot_stats = np.empty(int(boot), dtype=np.float64)
    bchunk = 2500
    for s in range(0, int(boot), bchunk):
        sl = idx[s : s + bchunk]
        wb = w[sl]
        wb = wb / np.sum(wb, axis=1, keepdims=True)
        boot_stats[s : s + bchunk] = np.sum(wb * d[sl], axis=1)
    ci_lo, ci_hi = np.quantile(boot_stats, [0.025, 0.975])

    return dict(
        delta=obs,
        ci_lo=float(ci_lo),
        ci_hi=float(ci_hi),
        p_one_sided=p_one,
        n_groups=int(n_g),
        n_eff=n_eff,
        n_exceed=int(exceed),
        n_flips=int(flips),
    )


def _component_means(per_mol, groups):
    by_g = defaultdict(list)
    for v, g in zip(per_mol, groups):
        by_g[int(g)].append(float(v))
    g_ids = sorted(by_g)
    g_means = np.array([float(np.mean(by_g[g])) for g in g_ids], dtype=np.float64)
    g_sizes = np.array([float(len(by_g[g])) for g in g_ids], dtype=np.float64)
    return g_ids, g_means, g_sizes, float(np.mean(g_means))


def _invalid_contrast(tag, reason="uncertified_comparator"):
    return dict(
        invalid=True,
        reason=reason,
        delta=None,
        ci_lo=None,
        ci_hi=None,
        p_one_sided=1.0,
        n_groups=0,
        n_eff=0.0,
        n_exceed=0,
        n_flips=FLIPS,
        mol_delta=None,
        comp_delta=None,
        wins=0,
        losses=0,
        ties=0,
    )


def _loss_contrast(loss_primary, loss_comp, groups, tag, *, weights_by_size=False):
    """Positive delta = loss(comp) - loss(primary) > 0 favors primary."""
    if loss_primary is None or loss_comp is None:
        return _invalid_contrast(tag)
    lp = np.asarray(loss_primary, dtype=np.float64)
    lc = np.asarray(loss_comp, dtype=np.float64)
    _, gm_p, g_sizes, _ = _component_means(lp, groups)
    _, gm_c, _, _ = _component_means(lc, groups)
    diffs = gm_c - gm_p
    w = g_sizes if weights_by_size else None
    st = paired_group_diff_stats(diffs, weights=w, tag=tag)
    wins = int(np.sum(lp < lc - 1e-12))
    losses = int(np.sum(lp > lc + 1e-12))
    ties = int(len(lp) - wins - losses)
    st.update(dict(
        invalid=False,
        mol_delta=float(np.mean(lc) - np.mean(lp)),
        comp_delta=float(np.mean(gm_c) - np.mean(gm_p)),
        wins=wins,
        losses=losses,
        ties=ties,
    ))
    return st


def _gain_contrast(val_primary, val_comp, groups, tag, *, weights_by_size=True):
    """Positive delta = val(primary) - val(comp) > 0 favors primary (e.g. fractional Top-10 %)."""
    if val_primary is None or val_comp is None:
        return _invalid_contrast(tag)
    vp = np.asarray(val_primary, dtype=np.float64)
    vc = np.asarray(val_comp, dtype=np.float64)
    _, gm_p, g_sizes, _ = _component_means(vp, groups)
    _, gm_c, _, _ = _component_means(vc, groups)
    diffs = gm_p - gm_c
    w = g_sizes if weights_by_size else None
    st = paired_group_diff_stats(diffs, weights=w, tag=tag)
    wins = int(np.sum(vp > vc + 1e-12))
    losses = int(np.sum(vp < vc - 1e-12))
    ties = int(len(vp) - wins - losses)
    st.update(dict(
        invalid=False,
        mol_delta=float(np.mean(vp) - np.mean(vc)),
        comp_delta=float(np.mean(gm_p) - np.mean(gm_c)),
        wins=wins,
        losses=losses,
        ties=ties,
    ))
    return st


def _d1_arm_losses(env_rec, y_te):
    """Return per-molecule MAE vectors for every arm; cav_sham uses mean held-out AE across 16 trajectories."""
    y = np.asarray(y_te, dtype=np.float64)
    losses = {}
    for arm, pred in env_rec["preds"].items():
        losses[arm] = None if pred is None else np.abs(np.asarray(pred, dtype=np.float64) - y)
    shams = np.asarray(env_rec["pred_shams"], dtype=np.float64)  # (16, n_te)
    losses["cav_sham"] = np.mean(np.abs(shams - y[None, :]), axis=0)
    return losses


def _d1_arm_metrics(env_rec, y_te, groups, provenance=None):
    y = np.asarray(y_te, dtype=np.float64)
    g = np.asarray(groups, dtype=int)
    losses = _d1_arm_losses(env_rec, y)
    scores = {}
    for arm in SCALAR_ARMS:
        ae = losses[arm]
        if ae is None:
            scores[arm] = dict(available=False, comp_mae=None, mol_mae=None, rmse=None, pearson_r=None, spearman_rho=None)
            continue
        _, _, _, comp_mae = _component_means(ae, g)
        mol_mae = float(np.mean(ae))
        if arm == "cav_sham":
            shams = np.asarray(env_rec["pred_shams"], dtype=np.float64)
            rmse = float(np.mean([np.sqrt(np.mean((shams[k] - y) ** 2)) for k in range(shams.shape[0])]))
            rp = float(np.mean([
                pearsonr(shams[k], y).statistic if np.std(shams[k]) > 1e-12 else 0.0
                for k in range(shams.shape[0])
            ]))
            rs = float(np.mean([
                spearmanr(shams[k], y).statistic if np.std(shams[k]) > 1e-12 else 0.0
                for k in range(shams.shape[0])
            ]))
        else:
            p = np.asarray(env_rec["preds"][arm], dtype=np.float64)
            rmse = float(np.sqrt(np.mean((p - y) ** 2)))
            rp = float(pearsonr(p, y).statistic) if np.std(p) > 1e-12 else 0.0
            rs = float(spearmanr(p, y).statistic) if np.std(p) > 1e-12 else 0.0
        entry = dict(comp_mae=comp_mae, mol_mae=mol_mae, rmse=rmse, pearson_r=rp, spearman_rho=rs)
        if provenance is not None:
            prov_arr = np.asarray(provenance)
            by_prov = {}
            for ptag, mask in (
                ("direct", prov_arr == "direct"),
                ("reserved", prov_arr == "reserved"),
                ("direct_plus_reserved", np.isin(prov_arr, ("direct", "reserved"))),
                ("indirect", prov_arr == "indirect"),
            ):
                if np.any(mask):
                    _, _, _, p_comp = _component_means(ae[mask], g[mask])
                    by_prov[ptag] = dict(
                        n=int(np.sum(mask)),
                        mol_mae=float(np.mean(ae[mask])),
                        comp_mae=p_comp,
                    )
            entry["by_provenance"] = by_prov
        scores[arm] = entry
    return scores, losses


def _d1_switch_metrics(sw_rec, y_b_te, groups, tag_prefix):
    """Compute per-checkpoint MAE and exact trapezoidal time-integrated MAE over t in {0, 64, 128, 192, 256}."""
    y = np.asarray(y_b_te, dtype=np.float64)
    g = np.asarray(groups, dtype=int)
    ckpts = [str(t) for t in SWITCH_CHECKPOINTS]

    arm_ckpt_mae = {}
    arm_trap_loss = {}
    arm_term_loss = {}

    for arm in ("switch_live", "wrong_env_frozen", "switch_gamma_only", "switch_shadow", "cold_B"):
        if any(sw_rec["preds"][arm][ts] is None for ts in ckpts):
            arm_ckpt_mae[arm] = {ts: dict(comp_mae=None, mol_mae=None) for ts in ckpts}
            arm_trap_loss[arm] = None
            arm_term_loss[arm] = None
            continue
        aes = np.stack([np.abs(np.asarray(sw_rec["preds"][arm][ts], dtype=np.float64) - y) for ts in ckpts], axis=0)
        arm_ckpt_mae[arm] = {
            ts: dict(
                comp_mae=_component_means(aes[k], g)[3],
                mol_mae=float(np.mean(aes[k])),
            )
            for k, ts in enumerate(ckpts)
        }
        arm_trap_loss[arm] = np.tensordot(TRAP_WEIGHTS, aes, axes=(0, 0))
        arm_term_loss[arm] = aes[-1]

    # switch_sham: exact mean held-out AE across 16 independent trajectories at every checkpoint
    sham_aes = np.stack([
        np.mean(np.abs(np.asarray(sw_rec["pred_shams"][ts], dtype=np.float64) - y[None, :]), axis=0)
        for ts in ckpts
    ], axis=0)
    arm_ckpt_mae["switch_sham"] = {
        ts: dict(
            comp_mae=_component_means(sham_aes[k], g)[3],
            mol_mae=float(np.mean(sham_aes[k])),
        )
        for k, ts in enumerate(ckpts)
    }
    arm_trap_loss["switch_sham"] = np.tensordot(TRAP_WEIGHTS, sham_aes, axes=(0, 0))
    arm_term_loss["switch_sham"] = sham_aes[-1]

    trap_summary = {
        arm: (
            dict(comp_mae=None, mol_mae=None, terminal_comp_mae=None, terminal_mol_mae=None, available=False)
            if arm_trap_loss[arm] is None
            else dict(
                available=True,
                comp_mae=_component_means(arm_trap_loss[arm], g)[3],
                mol_mae=float(np.mean(arm_trap_loss[arm])),
                terminal_comp_mae=_component_means(arm_term_loss[arm], g)[3],
                terminal_mol_mae=float(np.mean(arm_term_loss[arm])),
            )
        )
        for arm in ("switch_live", *SWITCH_COMPARATORS, "cold_B")
    }

    contrasts = {
        comp: _loss_contrast(
            arm_trap_loss["switch_live"], arm_trap_loss[comp], g, tag=f"{tag_prefix}:trap:{comp}"
        )
        for comp in SWITCH_COMPARATORS
    }
    vs_cold_b_trap = _loss_contrast(
        arm_trap_loss["switch_live"], arm_trap_loss["cold_B"], g, tag=f"{tag_prefix}:trap:cold_B"
    )
    vs_cold_b_term = _loss_contrast(
        arm_term_loss["switch_live"], arm_term_loss["cold_B"], g, tag=f"{tag_prefix}:term:cold_B"
    )

    return dict(
        checkpoints=arm_ckpt_mae,
        integrated=trap_summary,
        contrasts=contrasts,
        vs_cold_b_integrated=vs_cold_b_trap,
        vs_cold_b_terminal=vs_cold_b_term,
    )


def _d2_brier_and_balacc(split_rec):
    """Compute clipped Brier loss (primary), unclipped MSE, and balanced accuracy / macro recall on D2."""
    y = np.asarray(split_rec["y_te"], dtype=np.float64)
    g = np.asarray(split_rec["te_groups"], dtype=int)
    pos = y > 0.5
    neg = ~pos

    brier_losses = {}
    scores = {}
    for arm in SCALAR_ARMS:
        if arm == "cav_sham":
            shams = np.asarray(split_rec["pred_shams"], dtype=np.float64)
            clipped = np.clip(shams, 0.0, 1.0)
            brier_vec = np.mean((clipped - y[None, :]) ** 2, axis=0)
            mse_unclip = float(np.mean((shams - y[None, :]) ** 2))
            bal_accs = []
            for k in range(shams.shape[0]):
                yhat = shams[k] >= 0.5
                tpr = float(np.mean(yhat[pos])) if np.any(pos) else 0.0
                tnr = float(np.mean(~yhat[neg])) if np.any(neg) else 0.0
                bal_accs.append(50.0 * (tpr + tnr))
            bal_acc = float(np.mean(bal_accs))
            tpr_m = float(np.mean([float(np.mean((shams[k] >= 0.5)[pos])) for k in range(shams.shape[0])])) * 100.0
            tnr_m = float(np.mean([float(np.mean(~(shams[k] >= 0.5)[neg])) for k in range(shams.shape[0])])) * 100.0
            clip_frac = float(np.mean((shams < 0.0) | (shams > 1.0)))
        else:
            if split_rec["preds"][arm] is None:
                brier_losses[arm] = None
                scores[arm] = dict(
                    available=False, comp_brier=None, mol_brier=None, unclipped_mse=None,
                    balanced_accuracy_pct=None, solid_recall_pct=None, liquid_recall_pct=None, clipped_fraction=None,
                )
                continue
            p = np.asarray(split_rec["preds"][arm], dtype=np.float64)
            clipped = np.clip(p, 0.0, 1.0)
            brier_vec = (clipped - y) ** 2
            mse_unclip = float(np.mean((p - y) ** 2))
            yhat = p >= 0.5
            tpr_m = (float(np.mean(yhat[pos])) if np.any(pos) else 0.0) * 100.0
            tnr_m = (float(np.mean(~yhat[neg])) if np.any(neg) else 0.0) * 100.0
            bal_acc = 0.5 * (tpr_m + tnr_m)
            clip_frac = float(np.mean((p < 0.0) | (p > 1.0)))
        brier_losses[arm] = brier_vec
        _, _, _, comp_brier = _component_means(brier_vec, g)
        scores[arm] = dict(
            comp_brier=comp_brier,
            mol_brier=float(np.mean(brier_vec)),
            unclipped_mse=mse_unclip,
            balanced_accuracy_pct=bal_acc,
            solid_recall_pct=tpr_m,
            liquid_recall_pct=tnr_m,
            clipped_fraction=clip_frac,
        )
    return scores, brier_losses


def _lang_top10_vectors(scores_map, sham_scores_list):
    """Extract per-query fractional Top-10 (%) and cosine arrays; cav_sham averages across 16 trajectories."""
    top10 = {}
    cos = {}
    for arm, sc in scores_map.items():
        if sc is None:
            top10[arm] = None
            cos[arm] = None
        else:
            top10[arm] = 100.0 * fractional_top_k(sc["ahead"], sc["tied"], 10)
            cos[arm] = np.asarray(sc["cos"], dtype=np.float64)
    if sham_scores_list:
        t10_sh = np.stack([100.0 * fractional_top_k(s["ahead"], s["tied"], 10) for s in sham_scores_list], axis=0)
        cos_sh = np.stack([np.asarray(s["cos"], dtype=np.float64) for s in sham_scores_list], axis=0)
        top10["cav_sham"] = np.mean(t10_sh, axis=0)
        cos["cav_sham"] = np.mean(cos_sh, axis=0)
    return top10, cos


def _lang_scoreboard(top10_map, cos_map, groups, subset_mask=None):
    g = np.asarray(groups, dtype=int)
    mask = np.ones(len(g), dtype=bool) if subset_mask is None else np.asarray(subset_mask, dtype=bool)
    out = {}
    for arm in sorted(top10_map.keys()):
        if top10_map[arm] is None:
            out[arm] = dict(available=False, mol_top10_pct=None, comp_top10_pct=None, mol_cos=None, comp_cos=None)
            continue
        t10 = top10_map[arm][mask]
        cs = cos_map[arm][mask]
        _, _, _, comp_t10 = _component_means(t10, g[mask])
        _, _, _, comp_cos = _component_means(cs, g[mask])
        out[arm] = dict(
            available=True,
            mol_top10_pct=float(np.mean(t10)),
            comp_top10_pct=comp_t10,
            mol_cos=float(np.mean(cs)),
            comp_cos=comp_cos,
        )
    return out


def _evaluate_iut_gate(name, contrasts_dict):
    """Compute intersection-union gate statistics: p_gate = max(p), min_delta = min(delta); any invalid comparator invalidates gate."""
    invalid_keys = [k for k, st in contrasts_dict.items() if st.get("invalid", False)]
    if invalid_keys:
        return dict(
            gate=name,
            invalid=True,
            invalid_comparators=invalid_keys,
            n_contrasts=int(len(contrasts_dict)),
            n_positive=int(sum(1 for st in contrasts_dict.values() if (not st.get("invalid")) and st["delta"] > 0.0)),
            n_raw_sig=int(sum(
                1 for st in contrasts_dict.values()
                if (not st.get("invalid")) and st["delta"] > 0.0 and st["p_one_sided"] <= ALPHA
            )),
            min_delta=None,
            min_delta_comparator=invalid_keys[0],
            max_p_raw=1.0,
            max_p_comparator=invalid_keys[0],
            contrasts=contrasts_dict,
        )
    min_key, min_st = min(contrasts_dict.items(), key=lambda kv: kv[1]["delta"])
    max_p_key, max_p_st = max(contrasts_dict.items(), key=lambda kv: kv[1]["p_one_sided"])
    n_pass_raw = sum(1 for st in contrasts_dict.values() if st["delta"] > 0.0 and st["p_one_sided"] <= ALPHA)
    return dict(
        gate=name,
        invalid=False,
        invalid_comparators=[],
        n_contrasts=int(len(contrasts_dict)),
        n_positive=int(sum(1 for st in contrasts_dict.values() if st["delta"] > 0.0)),
        n_raw_sig=int(n_pass_raw),
        min_delta=float(min_st["delta"]),
        min_delta_comparator=min_key,
        max_p_raw=float(max_p_st["p_one_sided"]),
        max_p_comparator=max_p_key,
        contrasts=contrasts_dict,
    )


def summarize_m3d21(d1_fixed, d1_sec, d2_rec, d3_rec, cohort_meta, custody_meta):
    """Assemble complete audited M3D-21 summary, Holm-5 IUT verdicts, sensitivities, and physics attribution."""
    # === 1. D1 Fixed (H1 & H2) ===
    g_d1 = np.asarray(d1_fixed["te_groups"], dtype=int)
    prov_d1 = d1_fixed["te_provenance"]
    d1_scores = {}
    d1_losses = {}
    h1_contrasts = {}
    for env in ("dg", "mp"):
        sc, ls = _d1_arm_metrics(d1_fixed["envs"][env], d1_fixed["y_te"][env], g_d1, provenance=prov_d1)
        d1_scores[env] = sc
        d1_losses[env] = ls
        for comp in CORE_COMPARATORS:
            h1_contrasts[f"{env}:{comp}"] = _loss_contrast(
                ls["cav_live"], ls[comp], g_d1, tag=f"H1:{env}:{comp}"
            )
    d1_mix_contrasts = {
        env: _loss_contrast(d1_losses[env]["cav_live"], d1_losses[env]["cav_mix_only"], g_d1, tag=f"D1:mix:{env}")
        for env in ("dg", "mp")
    }

    # H2 Switching (dg -> mp and mp -> dg)
    sw_dg_mp = _d1_switch_metrics(d1_fixed["switching"]["dg_to_mp"], d1_fixed["y_te"]["mp"], g_d1, "H2:dg_to_mp")
    sw_mp_dg = _d1_switch_metrics(d1_fixed["switching"]["mp_to_dg"], d1_fixed["y_te"]["dg"], g_d1, "H2:mp_to_dg")
    h2_contrasts = {}
    for dtag, sw in (("dg_to_mp", sw_dg_mp), ("mp_to_dg", sw_mp_dg)):
        for comp, st in sw["contrasts"].items():
            h2_contrasts[f"{dtag}:{comp}"] = st

    # A -> B -> A reversibility MAE summary
    reversibility = {}
    for dtag, env_a in (("dg_to_mp_to_dg", "dg"), ("mp_to_dg_to_mp", "mp")):
        src_key = "dg_to_mp" if env_a == "dg" else "mp_to_dg"
        rev = d1_fixed["switching"][src_key]["reversibility"]
        ae_rev = np.abs(np.asarray(rev["pred_a_end"], dtype=np.float64) - np.asarray(d1_fixed["y_te"][env_a], dtype=np.float64))
        reversibility[dtag] = dict(
            p_l1_to_A=float(rev["p_l1_to_A"]),
            p_cos_to_A=float(rev["p_cos_to_A"]),
            x_linf_to_A=float(rev["x_linf_to_A"]),
            rev_comp_mae=_component_means(ae_rev, g_d1)[3],
            orig_A_comp_mae=d1_scores[env_a]["cav_live"]["comp_mae"],
        )

    # D1 Secondaries: 5-fold CV (n=334) and 5-fold direct+reserved (n=116)
    d1_cv5_summary = {}
    for env in ("dg", "mp"):
        y_all = np.concatenate([np.asarray(f["y_te"][env], dtype=np.float64) for f in d1_sec["cv5_folds"]])
        g_all = np.concatenate([np.asarray(f["te_groups"], dtype=int) for f in d1_sec["cv5_folds"]])
        merged_preds = {
            arm: (
                None
                if any(f["envs"][env]["preds"][arm] is None for f in d1_sec["cv5_folds"])
                else np.concatenate([np.asarray(f["envs"][env]["preds"][arm], dtype=np.float64) for f in d1_sec["cv5_folds"]])
            )
            for arm in SCALAR_ARMS if arm != "cav_sham"
        }
        merged_shams = np.concatenate(
            [np.asarray(f["envs"][env]["pred_shams"], dtype=np.float64) for f in d1_sec["cv5_folds"]], axis=1
        )
        sc_cv, ls_cv = _d1_arm_metrics(dict(preds=merged_preds, pred_shams=merged_shams), y_all, g_all)
        d1_cv5_summary[env] = dict(
            scores=sc_cv,
            contrasts={
                comp: _loss_contrast(ls_cv["cav_live"], ls_cv[comp], g_all, tag=f"D1_cv5:{env}:{comp}")
                for comp in CORE_COMPARATORS
            },
        )

    y_dr = np.concatenate([np.asarray(f["y_te"], dtype=np.float64) for f in d1_sec["direct_reserved_folds"]])
    g_dr = np.concatenate([np.asarray(f["te_groups"], dtype=int) for f in d1_sec["direct_reserved_folds"]])
    dr_preds = {
        arm: (
            None
            if any(f["preds"][arm] is None for f in d1_sec["direct_reserved_folds"])
            else np.concatenate([np.asarray(f["preds"][arm], dtype=np.float64) for f in d1_sec["direct_reserved_folds"]])
        )
        for arm in SCALAR_ARMS if arm != "cav_sham"
    }
    dr_shams = np.concatenate(
        [np.asarray(f["pred_shams"], dtype=np.float64) for f in d1_sec["direct_reserved_folds"]], axis=1
    )
    dr_scores, dr_losses = _d1_arm_metrics(dict(preds=dr_preds, pred_shams=dr_shams), y_dr, g_dr)
    d1_dr_summary = dict(
        scores=dr_scores,
        contrasts={
            comp: _loss_contrast(dr_losses["cav_live"], dr_losses[comp], g_dr, tag=f"D1_dr:{comp}")
            for comp in CORE_COMPARATORS
        },
    )

    # === 2. D2 Fixed (H3) & Secondaries ===
    g_d2 = np.asarray(d2_rec["fixed"]["te_groups"], dtype=int)
    d2_scores, d2_brier = _d2_brier_and_balacc(d2_rec["fixed"])
    h3_contrasts = {
        comp: _loss_contrast(d2_brier["cav_live"], d2_brier[comp], g_d2, tag=f"H3:{comp}")
        for comp in CORE_COMPARATORS
    }
    d2_mix_contrast = _loss_contrast(d2_brier["cav_live"], d2_brier["cav_mix_only"], g_d2, tag="D2:mix")

    # D2 272-organic sensitivity
    g_d2_org = np.asarray(d2_rec["organic272"]["te_groups"], dtype=int)
    d2_org_scores, d2_org_brier = _d2_brier_and_balacc(d2_rec["organic272"])
    d2_org_summary = dict(
        n_ref=d2_rec["organic272"]["n_ref"],
        n_te=d2_rec["organic272"]["n_te"],
        scores=d2_org_scores,
        contrasts={
            comp: _loss_contrast(d2_org_brier["cav_live"], d2_org_brier[comp], g_d2_org, tag=f"D2_org:{comp}")
            for comp in CORE_COMPARATORS
        },
    )

    # D2 5-fold CV sensitivity
    y_d2_cv = np.concatenate([np.asarray(f["y_te"], dtype=np.float64) for f in d2_rec["cv5_folds"]])
    g_d2_cv = np.concatenate([np.asarray(f["te_groups"], dtype=int) for f in d2_rec["cv5_folds"]])
    p_d2_cv = {
        arm: (
            None
            if any(f["preds"][arm] is None for f in d2_rec["cv5_folds"])
            else np.concatenate([np.asarray(f["preds"][arm], dtype=np.float64) for f in d2_rec["cv5_folds"]])
        )
        for arm in SCALAR_ARMS if arm != "cav_sham"
    }
    sh_d2_cv = np.concatenate([np.asarray(f["pred_shams"], dtype=np.float64) for f in d2_rec["cv5_folds"]], axis=1)
    d2_cv_scores, d2_cv_brier = _d2_brier_and_balacc(dict(y_te=y_d2_cv, te_groups=g_d2_cv, preds=p_d2_cv, pred_shams=sh_d2_cv))
    d2_cv_summary = dict(
        scores=d2_cv_scores,
        contrasts={
            comp: _loss_contrast(d2_cv_brier["cav_live"], d2_cv_brier[comp], g_d2_cv, tag=f"D2_cv5:{comp}")
            for comp in CORE_COMPARATORS
        },
    )

    # D2 separate appearance-language secondaries
    d2_lang_summary = {}
    for target_key in ("qwen", "zeronn"):
        blk = d2_rec["language_secondary"][target_key]
        t10, cs = _lang_top10_vectors(blk["scores"], blk["sham_scores"])
        d2_lang_summary[target_key] = dict(
            scoreboard=_lang_scoreboard(t10, cs, g_d2),
            contrasts={
                comp: _gain_contrast(t10["cav_live"], t10[comp], g_d2, tag=f"D2_lang:{target_key}:{comp}")
                for comp in ("frozen_unif", "cav_gamma_only", "cav_gamma_matched", "cav_shadow", "cav_sham",
                             "kta_static", "kridge_loocv_charge", "kridge_loocv_direct")
            },
        )

    # === 3. D3 Fixed (H4 & H5) & Secondaries ===
    g_d3 = np.asarray(d3_rec["te_groups"], dtype=int)
    gen_mask_d3 = np.asarray(d3_rec["gen_disjoint_te"], dtype=bool)
    _, _, g_d3_sizes, _ = _component_means(np.zeros(len(g_d3)), g_d3)
    w_d3 = g_d3_sizes / np.sum(g_d3_sizes)
    d3_n_eff = float(1.0 / np.sum(w_d3 * w_d3))

    q256_t10, q256_cos = _lang_top10_vectors(d3_rec["w256"]["qwen"], d3_rec["w256"]["qwen_shams"])
    qs256_t10, qs256_cos = _lang_top10_vectors(d3_rec["w256"]["qwen_spell"], d3_rec["w256"]["qwen_spell_shams"])
    z256_t10, z256_cos = _lang_top10_vectors(d3_rec["w256"]["zeronn"], d3_rec["w256"]["zeronn_shams"])

    q128_t10, q128_cos = _lang_top10_vectors(d3_rec["w128"]["qwen"], d3_rec["w128"]["qwen_shams"])
    qs128_t10, qs128_cos = _lang_top10_vectors(d3_rec["w128"]["qwen_spell"], d3_rec["w128"]["qwen_spell_shams"])
    z128_t10, z128_cos = _lang_top10_vectors(d3_rec["w128"]["zeronn"], d3_rec["w128"]["zeronn_shams"])

    # H4: Static Pauli-Screening Replication (E7c pauli_e7c_frozen vs 6 historical comparators, molecule-weighted 256-D)
    h4_contrasts = {
        comp: _gain_contrast(
            q256_t10["pauli_e7c_frozen"], q256_t10[comp], g_d3, tag=f"H4:{comp}", weights_by_size=True
        )
        for comp in H4_COMPARATORS
    }

    # H5: Driven Language Adaptation (cav_live vs 8 comparators, molecule-weighted 256-D)
    h5_contrasts = {
        comp: _gain_contrast(
            q256_t10["cav_live"], q256_t10[comp], g_d3, tag=f"H5:{comp}", weights_by_size=True
        )
        for comp in H5_COMPARATORS
    }

    # D3 equal-component, 128-D, generic-scaffold-disjoint, spelling-adjusted, and ZeroNN secondaries
    d3_secondaries = dict(
        qwen_256_equal_comp_h4={
            comp: _gain_contrast(
                q256_t10["pauli_e7c_frozen"], q256_t10[comp], g_d3, tag=f"D3:eq_h4:{comp}", weights_by_size=False
            )
            for comp in H4_COMPARATORS
        },
        qwen_256_equal_comp_h5={
            comp: _gain_contrast(
                q256_t10["cav_live"], q256_t10[comp], g_d3, tag=f"D3:eq_h5:{comp}", weights_by_size=False
            )
            for comp in H5_COMPARATORS
        },
        qwen_256_gen465_h4={
            comp: _gain_contrast(
                None if q256_t10["pauli_e7c_frozen"] is None else q256_t10["pauli_e7c_frozen"][gen_mask_d3],
                None if q256_t10[comp] is None else q256_t10[comp][gen_mask_d3],
                g_d3[gen_mask_d3], tag=f"D3:gen465_h4:{comp}", weights_by_size=True
            )
            for comp in H4_COMPARATORS
        },
        qwen_256_gen465_h5={
            comp: _gain_contrast(
                None if q256_t10["cav_live"] is None else q256_t10["cav_live"][gen_mask_d3],
                None if q256_t10[comp] is None else q256_t10[comp][gen_mask_d3],
                g_d3[gen_mask_d3], tag=f"D3:gen465_h5:{comp}", weights_by_size=True
            )
            for comp in H5_COMPARATORS
        },
        qwen_256_extra_h5={
            comp: _gain_contrast(
                q256_t10["cav_live"], q256_t10[comp], g_d3, tag=f"D3:extra_h5:{comp}", weights_by_size=True
            )
            for comp in ("kta_static", "cav_mix_only", "e7c_kridge_loocv_charge", "e7c_kridge_loocv_direct", "cav_live_direct")
        },
        qwen_128_h4={
            comp: _gain_contrast(
                q128_t10["pauli_e7c_frozen"], q128_t10[comp], g_d3, tag=f"D3:w128_h4:{comp}", weights_by_size=True
            )
            for comp in H4_COMPARATORS
        },
        qwen_128_h5={
            comp: _gain_contrast(
                q128_t10["cav_live"], q128_t10[comp], g_d3, tag=f"D3:w128_h5:{comp}", weights_by_size=True
            )
            for comp in H5_COMPARATORS
        },
        qwen_spell_256_h5={
            comp: _gain_contrast(
                qs256_t10["cav_live"], qs256_t10[comp], g_d3, tag=f"D3:qspell256_h5:{comp}", weights_by_size=True
            )
            for comp in H5_COMPARATORS
        },
        zeronn_256_h4={
            comp: _gain_contrast(
                z256_t10["pauli_e7c_frozen"], z256_t10[comp], g_d3, tag=f"D3:z256_h4:{comp}", weights_by_size=True
            )
            for comp in H4_COMPARATORS
        },
        zeronn_256_h5={
            comp: _gain_contrast(
                z256_t10["cav_live"], z256_t10[comp], g_d3, tag=f"D3:z256_h5:{comp}", weights_by_size=True
            )
            for comp in H5_COMPARATORS
        },
    )

    # === 4. Holm-5 Primary Confirmatory Decisions ===
    gate_defs = [
        ("H1_d1_dual_physical", _evaluate_iut_gate("H1_d1_dual_physical", h1_contrasts)),
        ("H2_d1_switching", _evaluate_iut_gate("H2_d1_switching", h2_contrasts)),
        ("H3_d2_state", _evaluate_iut_gate("H3_d2_state", h3_contrasts)),
        ("H4_d3_static_pauli", _evaluate_iut_gate("H4_d3_static_pauli", h4_contrasts)),
        ("H5_d3_driven_lang", _evaluate_iut_gate("H5_d3_driven_lang", h5_contrasts)),
    ]
    raw_ps = [g["max_p_raw"] for _, g in gate_defs]
    holm_ps = _holm_adjust(raw_ps)
    decisions = {}
    for (gkey, gobj), hp in zip(gate_defs, holm_ps):
        gobj["p_holm5"] = float(hp)
        gobj["alpha"] = float(ALPHA)
        if gobj["invalid"]:
            gobj["verdict"] = "INVALID"
        else:
            passed = (gobj["min_delta"] > 0.0) and (hp <= ALPHA)
            gobj["verdict"] = "PASS" if passed else "HONEST_NULL"
        decisions[gkey] = gobj

    # === 5. Living Channel Composition & Certification Summary ===
    def _channel_table(traj_diag):
        return {
            "lambda_end": float(traj_diag["lambda_end"]),
            "Noise_g_x": float(traj_diag["x_end"][0]),
            "E_start": float(traj_diag["E_start"]),
            "E_end": float(traj_diag["E_end"]),
            "p_comp": {name: float(v) for name, v in zip(CHANNEL_NAMES, traj_diag["p_end"])},
            "certified": bool(traj_diag["certified"]),
            "max_budget_err": float(traj_diag["max_budget_err"]),
            "min_amp": float(traj_diag["min_amp"]),
            "max_cond2": float(traj_diag["max_cond2"]),
            "max_euler_res": float(traj_diag["max_euler_res"]),
            "refine_dx_inf": traj_diag["refine_dx_inf"],
            "refine_dE": traj_diag["refine_dE"],
        }

    living_physics = dict(
        d1_dg=_channel_table(d1_fixed["envs"]["dg"]["diagnostics"]["cav_live"]),
        d1_mp=_channel_table(d1_fixed["envs"]["mp"]["diagnostics"]["cav_live"]),
        d1_dg_to_mp=_channel_table(d1_fixed["switching"]["dg_to_mp"]["diagnostics"]["switch_live"]),
        d1_mp_to_dg=_channel_table(d1_fixed["switching"]["mp_to_dg"]["diagnostics"]["switch_live"]),
        d1_env_specificity=d1_fixed["env_specificity"],
        d1_reversibility=reversibility,
        d2_state=_channel_table(d2_rec["fixed"]["diagnostics"]["cav_live"]),
        d2_qwen=_channel_table(d2_rec["language_secondary"]["qwen"]["diagnostics"]["cav_live"]),
        d2_zeronn=_channel_table(d2_rec["language_secondary"]["zeronn"]["diagnostics"]["cav_live"]),
        d3_qwen=_channel_table(d3_rec["diagnostics"]["qwen_living"]["cav_live"]),
        d3_zeronn=_channel_table(d3_rec["diagnostics"]["zeronn_living"]["cav_live"]),
    )

    return dict(
        study="M3D-21",
        run="cavity01",
        evidence_tier="PRELIMINARY / EXPLORATORY",
        custody=custody_meta,
        cohorts=cohort_meta,
        inference_params=dict(flips=FLIPS, boot=BOOT, alpha=ALPHA, holm_m=5, d3_n_eff=d3_n_eff),
        decisions=decisions,
        n_gates_passed=int(sum(1 for g in decisions.values() if g["verdict"] == "PASS")),
        d1=dict(
            fixed_scores=d1_scores,
            mix_only_contrasts=d1_mix_contrasts,
            switching=dict(dg_to_mp=sw_dg_mp, mp_to_dg=sw_mp_dg),
            reversibility=reversibility,
            cv5=d1_cv5_summary,
            direct_reserved=d1_dr_summary,
        ),
        d2=dict(
            fixed_scores=d2_scores,
            mix_only_contrast=d2_mix_contrast,
            organic272=d2_org_summary,
            cv5=d2_cv_summary,
            language_secondary=d2_lang_summary,
        ),
        d3=dict(
            n_eff=d3_n_eff,
            w256=dict(
                qwen_scoreboard=_lang_scoreboard(q256_t10, q256_cos, g_d3),
                qwen_gen465_scoreboard=_lang_scoreboard(q256_t10, q256_cos, g_d3, subset_mask=gen_mask_d3),
                qwen_spell_scoreboard=_lang_scoreboard(qs256_t10, qs256_cos, g_d3),
                zeronn_scoreboard=_lang_scoreboard(z256_t10, z256_cos, g_d3),
            ),
            w128=dict(
                qwen_scoreboard=_lang_scoreboard(q128_t10, q128_cos, g_d3),
                qwen_spell_scoreboard=_lang_scoreboard(qs128_t10, qs128_cos, g_d3),
                zeronn_scoreboard=_lang_scoreboard(z128_t10, z128_cos, g_d3),
            ),
            secondaries=d3_secondaries,
        ),
        living_physics=living_physics,
    )
