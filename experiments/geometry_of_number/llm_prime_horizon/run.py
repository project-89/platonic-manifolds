"""Deterministic production runner and bit-exact replay verifier for Experiment R-J4.

Zero neural networks trained, zero weight updates, zero learned probes.
Consumes the extracted 6-model R-J4 .npz directory, runs all 4 pre-registered gates,
writes immutable JSON/NPZ receipts + SHA-256 sidecar, and supports post-archive `--verify-replay`.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from experiments.geometry_of_number.llm_operator_bridge.extract_extra import CONFIRMATORY_SIX_MODELS
from experiments.geometry_of_number.llm_prime_horizon.analysis import (
    B_PERM,
    FLOAT32_RESID_FLOOR,
    auroc_exact,
    composites_only_divisor_test,
    cross_model_scale_alignment,
    cv_centroid_oof_scores,
    evaluate_classical_oracles,
    evaluate_d56_famous_contrasts,
    fit_d3_prime_axis,
    freedman_lane_cv_centroid,
    holm_bonferroni,
    perm_auroc_test,
    project_zero_shot_axis,
    quartile_cliff_delong_test,
    residualize_out_of_sample_design,
    residualize_train_only,
    run_synthetic_null_and_surface_controls,
    unit_rows,
)
from experiments.geometry_of_number.llm_prime_horizon.dataset import (
    D4_QUARTILES,
    build_confirmatory_dataset,
    build_surface_basis,
    build_surface_design,
    is_coprime_30,
    is_dev_pool,
    is_square,
    pure_small_divisor,
)
from experiments.geometry_of_number.llm_prime_horizon.extract import DEPTH_FRACTIONS_RJ4
from experiments.geometry_of_number.llm_prime_horizon.score import (
    DIGIT_BY_DIGIT_MODELS,
    MODEL_ORDER,
    score_experiment,
)
from experiments.geometry_of_number.llm_prime_microscope.extract import sha256_file

BUNDLE_FILES: Tuple[str, ...] = (
    "experiments/geometry_of_number/llm_prime_horizon/PROTOCOL.md",
    "experiments/geometry_of_number/llm_prime_horizon/REPLAY.md",
    "experiments/geometry_of_number/llm_prime_horizon/__init__.py",
    "experiments/geometry_of_number/llm_prime_horizon/dataset.py",
    "experiments/geometry_of_number/llm_prime_horizon/extract.py",
    "experiments/geometry_of_number/llm_prime_horizon/analysis.py",
    "experiments/geometry_of_number/llm_prime_horizon/score.py",
    "experiments/geometry_of_number/llm_prime_horizon/run.py",
    "experiments/geometry_of_number/llm_prime_horizon/test_llm_prime_horizon.py",
    "experiments/geometry_of_number/llm_prime_horizon_proof/PlatonicPrimeHorizon.lean",
    "experiments/geometry_of_number/llm_prime_horizon_proof/README.md",
    "experiments/geometry_of_number/llm_prime_horizon_proof/check.py",
    "experiments/geometry_of_number/llm_prime_horizon_proof/receipt.json",
    "experiments/geometry_of_number/llm_operator_bridge/extract_extra.py",
    "experiments/geometry_of_number/llm_prime_microscope/extract.py",
)

PRIMARY_INT_DEPTH_SLOT = 4  # f = 0.500 (exact mid-depth matching R-J2 / R-J3)
PRIMARY_Q_DEPTH_SLOT = 6    # f = 0.750 (late-mid decision depth for explicit question prompt)


def compute_bundle_sha256() -> Tuple[str, Dict[str, str]]:
    per_file = {rel: sha256_file(REPO_ROOT / rel) for rel in BUNDLE_FILES}
    joined = "".join(f"{k}:{per_file[k]}\n" for k in sorted(per_file))
    return hashlib.sha256(joined.encode()).hexdigest(), per_file


def verify_lean_proof(foundation_dir: Path) -> Dict[str, object]:
    check_py = REPO_ROOT / "experiments/geometry_of_number/llm_prime_horizon_proof/check.py"
    receipt_path = REPO_ROOT / "experiments/geometry_of_number/llm_prime_horizon_proof/receipt.json"
    res = subprocess.run(
        [sys.executable, "-B", str(check_py), "--foundation", str(foundation_dir)],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    if res.returncode != 0:
        raise RuntimeError(f"Lean proof verification failed:\n{res.stdout}")
    receipt = json.loads(receipt_path.read_text())
    return {
        "verified": True,
        "declaration_count": int(receipt["declaration_count"]),
        "sorry_count": int(receipt["sorry_count"]),
        "proof_sha256": receipt["sha256"],
        "required_foundation": receipt["required_foundation"],
    }


def load_six_models(cache_dir: Path, ds: Dict[str, object]) -> Tuple[Dict[str, Dict[str, np.ndarray]], Dict[str, object]]:
    mpath = cache_dir / "extraction_manifest.json"
    if not mpath.exists():
        raise FileNotFoundError(f"Missing extraction_manifest.json in {cache_dir}")
    manifest = json.loads(mpath.read_text())
    if manifest.get("dataset_sha256") != ds["dataset_sha256"]:
        raise RuntimeError(
            f"Extraction manifest dataset_sha256 mismatch: {manifest.get('dataset_sha256')} != {ds['dataset_sha256']}"
        )
    expected_revs = {m["tag"]: m["revision"] for m in CONFIRMATORY_SIX_MODELS}
    data: Dict[str, Dict[str, np.ndarray]] = {}
    all_rev_ok = True
    all_tok_ok = True
    all_yn_ok = True
    all_fin_ok = True
    npz_sha256: Dict[str, str] = {}

    for tag in MODEL_ORDER:
        info = manifest["models"][tag]
        npz_path = cache_dir / info["npz_filename"]
        actual_sha = sha256_file(npz_path)
        if actual_sha != info["npz_sha256"]:
            raise RuntimeError(f"NPZ SHA-256 mismatch for {tag}: {actual_sha} != {info['npz_sha256']}")
        npz_sha256[tag] = actual_sha
        if info["snapshot_revision"] != expected_revs[tag]:
            all_rev_ok = False
        if not info.get("tokenizer_audit", {}).get("uniformity_verified", False):
            all_tok_ok = False
        if not (isinstance(info.get("yes_token_id"), int) and isinstance(info.get("no_token_id"), int)):
            all_yn_ok = False
        d = np.load(npz_path)
        if not np.array_equal(d["integers"], ds["integers"]):
            raise RuntimeError(f"Integer ordering mismatch in {npz_path.name}")
        H_int = d["H_p_integer"]
        H_q = d["H_p_prime_q"]
        ly = d["logit_yes_p_prime_q"].astype(np.float64)
        ln = d["logit_no_p_prime_q"].astype(np.float64)
        if not (np.all(np.isfinite(H_int)) and np.all(np.isfinite(H_q)) and np.all(np.isfinite(ly)) and np.all(np.isfinite(ln))):
            all_fin_ok = False
        data[tag] = {
            "H_p_integer": H_int,
            "H_p_prime_q": H_q,
            "logit_diff": ly - ln,
            "layer_indices": d["layer_indices"],
        }
    meta = {
        "n_models_verified": len(data),
        "all_revisions_match": all_rev_ok,
        "all_tokenizers_uniform": all_tok_ok,
        "all_yes_no_single_token": all_yn_ok,
        "all_finite": all_fin_ok,
        "npz_sha256": npz_sha256,
    }
    return data, meta


def run_experiment(
    cache_dir: Path,
    foundation_dir: Path,
    n_perm: int = B_PERM,
) -> Tuple[Dict[str, object], Dict[str, np.ndarray]]:
    """Run all 4 pre-registered gates deterministically and return (raw_results, raw_arrays)."""
    ds = build_confirmatory_dataset()
    ns = np.asarray(ds["integers"], dtype=np.int64)
    digits = np.asarray(ds["digits"], dtype=np.int32)
    cls = np.asarray(ds["cls"])
    split_role = np.asarray(ds["split_role"])
    quartile = np.asarray(ds["quartile"])
    pure_div = np.asarray(ds["pure_small_div"], dtype=np.int32)
    is_p = np.asarray(ds["is_prime"], dtype=np.int32)
    fpid = np.asarray(ds["famous_pair_id"], dtype=np.int32)

    scale_masks = {D: (digits == D) & np.isin(cls, ["P_obscure", "C_small", "C_hard"]) for D in (3, 4, 5, 6)}
    Q_scale = {D: build_surface_basis(ns[scale_masks[D]], D, include_last2=True) for D in (3, 4, 5, 6)}
    Q_scale_lead2 = {D: build_surface_basis(ns[scale_masks[D]], D, include_last2=True, include_lead2=True) for D in (4, 5, 6)}

    # ---------------- GATE 1 ----------------
    lean_info = verify_lean_proof(foundation_dir)
    models_data, extr_meta = load_six_models(cache_dir, ds)

    sealed_mask = split_role != "calibration_d3"
    sealed_dev_overlap = sum(1 for n in ns[sealed_mask].tolist() if is_dev_pool(int(n)))
    csmall_d456_mask = np.isin(digits, [4, 5, 6]) & (cls == "C_small")
    codiv_count = sum(1 for n in ns[csmall_d456_mask].tolist() if pure_small_divisor(int(n)) == 0)
    fam_near_mask = cls == "C_famous_near"
    fam_near_sieve_div = sum(1 for n in ns[fam_near_mask].tolist() if (int(n) % 7 == 0 or int(n) % 11 == 0 or int(n) % 13 == 0))
    dataset_audit = {
        "dataset_sha256": ds["dataset_sha256"],
        "n_total": int(ds["n_total"]),
        "sealed_dev_overlap": int(sealed_dev_overlap),
        "csmall_codivisible_count_d456": int(codiv_count),
        "famous_near_sieve_divisible_count": int(fam_near_sieve_div),
        "all_coprime_30": all(is_coprime_30(int(n)) for n in ns.tolist()),
        "zero_squares": all(not is_square(int(n)) for n in ns.tolist()),
        "counts_by_scale_cls": {
            f"D{D}": {
                c: int(np.sum((digits == D) & (cls == c)))
                for c in ("P_obscure", "C_small", "C_hard", "P_famous", "C_famous_near")
            }
            for D in (3, 4, 5, 6)
        },
    }

    # Exact train-only zero-leakage test on D = 4 real activations
    m4 = scale_masks[4]
    X4_qwen = models_data["qwen25_7b_base"]["H_p_integer"][PRIMARY_INT_DEPTH_SLOT, m4].astype(np.float64)
    Q4 = Q_scale[4]
    tr_idx = np.arange(0, 400)
    te_idx = np.arange(400, len(Q4))
    R_tr1, R_te1, _ = residualize_train_only(X4_qwen, Q4, tr_idx, te_idx)
    X4_pert = X4_qwen.copy()
    X4_pert[te_idx] += 1234.5
    R_tr2, R_te2, _ = residualize_train_only(X4_pert, Q4, tr_idx, te_idx)
    leak_diff = float(max(np.max(np.abs(R_tr1 - R_tr2)), np.max(np.abs((R_te2 - R_te1) - 1234.5))))

    # Layer-0 annihilation audit on all 4 digit-by-digit models across D = 4, 5, 6
    l0_audit: Dict[str, Dict[str, object]] = {}
    for tag in DIGIT_BY_DIGIT_MODELS:
        l0_audit[tag] = {}
        for D in (4, 5, 6):
            mD = scale_masks[D]
            cD = cls[mD]
            ips = np.isin(cD, ["P_obscure", "C_small"])
            X0 = models_data[tag]["H_p_integer"][0, mD].astype(np.float64)
            y_ps = (cD[ips] == "P_obscure").astype(int)
            Q_ps = build_surface_basis(ns[mD][ips], D, include_last2=True)
            oof0, min_rel0 = cv_centroid_oof_scores(X0[ips], Q_ps, y_ps)
            l0_audit[tag][f"D{D}"] = {
                "min_rel_resid": float(min_rel0),
                "annihilated": bool(min_rel0 < FLOAT32_RESID_FLOOR),
                "auroc": 0.5 if min_rel0 < FLOAT32_RESID_FLOOR else auroc_exact(y_ps, oof0),
            }

    controls = run_synthetic_null_and_surface_controls(ds, seed=9901, n_perm_gauss=n_perm)
    oracles = evaluate_classical_oracles(ds, n_perm=n_perm)

    gate1 = {
        "lean": lean_info,
        "dataset": dataset_audit,
        "extraction": extr_meta,
        "train_only_leakage_max_diff": leak_diff,
        "layer0_digit_by_digit_null": l0_audit,
        "controls": controls,
        "oracles": oracles,
    }

    # Precompute frozen D = 3 prime axes w_3 for every model & every depth layer (0..8)
    m3 = scale_masks[3]
    y3 = is_p[m3]
    Q3 = Q_scale[3]
    w3_int_by_layer: Dict[str, List[np.ndarray]] = {}
    for tag in MODEL_ORDER:
        w3_int_by_layer[tag] = []
        for s_idx in range(len(DEPTH_FRACTIONS_RJ4)):
            w_i, _ = fit_d3_prime_axis(models_data[tag]["H_p_integer"][s_idx, m3].astype(np.float64), Q3, y3)
            w3_int_by_layer[tag].append(w_i)

    # ---------------- GATE 2: Memorization Horizon Cliff & Scale Collapse ----------------
    g2_models: Dict[str, Dict[str, object]] = {}
    saved_arrays: Dict[str, np.ndarray] = {
        "integers": ns,
        "digits": digits,
        "is_prime": is_p,
        "depth_fractions": np.asarray(DEPTH_FRACTIONS_RJ4, dtype=np.float64),
    }

    p_d3_cv, p_d3_log = [], []
    p_d4_cliff_geo, p_d4_cliff_log = [], []
    p_scale_fams: Dict[Tuple[int, str], List[float]] = {
        (D, ep): []
        for D in (5, 6)
        for ep in ("p_integer_zshot", "p_integer_zshot_P_vs_Chard", "p_integer_cv", "p_prime_q_logit", "p_prime_q_logit_P_vs_Chard", "p_prime_q_cv")
    }

    for mi, tag in enumerate(MODEL_ORDER):
        H_int = models_data[tag]["H_p_integer"]
        H_q = models_data[tag]["H_p_prime_q"]
        ld = models_data[tag]["logit_diff"]
        saved_arrays[f"{tag}__logit_diff"] = ld

        entry: Dict[str, object] = {}

        # D = 3 calibration anchor (207 coprime-to-30 non-squares)
        X3_int = H_int[PRIMARY_INT_DEPTH_SLOT, m3].astype(np.float64)
        r_d3_cv = freedman_lane_cv_centroid(X3_int, Q3, y3, rng=np.random.default_rng(10000 + mi), n_perm=n_perm)
        r_d3_log = perm_auroc_test(y3, ld[m3], rng=np.random.default_rng(10100 + mi), n_perm=n_perm)
        entry["D3"] = {"p_integer_cv": r_d3_cv, "p_prime_q_logit": r_d3_log}
        p_d3_cv.append(r_d3_cv["p_perm"])
        p_d3_log.append(r_d3_log["p_perm"])

        layer_curves: Dict[str, Dict[str, List[float]]] = {}
        for D in (4, 5, 6):
            mD = scale_masks[D]
            cD = cls[mD]
            qD = quartile[mD]
            QD = Q_scale[D]
            ips = np.isin(cD, ["P_obscure", "C_small"])
            if D == 4:
                iph = np.isin(qD, ["Q2", "Q3", "Q4"]) & np.isin(cD, ["P_obscure", "C_hard"])
            else:
                iph = np.isin(cD, ["P_obscure", "C_hard"])
            y_ps = (cD[ips] == "P_obscure").astype(int)
            y_ph = (cD[iph] == "P_obscure").astype(int)

            Q_ps = build_surface_basis(ns[mD][ips], D, include_last2=True)
            Q_ph = build_surface_basis(ns[mD][iph], D, include_last2=True)

            zs_ps_curve, zs_ph_curve, cv_ps_curve, q_cv_ps_curve = [], [], [], []
            for s_idx in range(len(DEPTH_FRACTIONS_RJ4)):
                XD_l = H_int[s_idx, mD].astype(np.float64)
                s_zs, _ = project_zero_shot_axis(XD_l, QD, w3_int_by_layer[tag][s_idx])
                zs_ps_curve.append(auroc_exact(y_ps, s_zs[ips]))
                zs_ph_curve.append(auroc_exact(y_ph, s_zs[iph]))
                oof_l, rel_l = cv_centroid_oof_scores(XD_l[ips], Q_ps, y_ps)
                cv_ps_curve.append(0.5 if rel_l < FLOAT32_RESID_FLOOR else auroc_exact(y_ps, oof_l))
                XDQ_l = H_q[s_idx, mD].astype(np.float64)
                oof_ql, rel_ql = cv_centroid_oof_scores(XDQ_l[ips], Q_ps, y_ps)
                q_cv_ps_curve.append(0.5 if rel_ql < FLOAT32_RESID_FLOOR else auroc_exact(y_ps, oof_ql))
            layer_curves[f"D{D}"] = {
                "zshot_P_vs_Csmall": zs_ps_curve,
                "zshot_P_vs_Chard": zs_ph_curve,
                "p_integer_cv_P_vs_Csmall": cv_ps_curve,
                "p_prime_q_cv_P_vs_Csmall": q_cv_ps_curve,
            }

            XD_mid = H_int[PRIMARY_INT_DEPTH_SLOT, mD].astype(np.float64)
            s_zs_mid, _ = project_zero_shot_axis(XD_mid, QD, w3_int_by_layer[tag][PRIMARY_INT_DEPTH_SLOT])
            saved_arrays[f"{tag}__D{D}_zshot"] = s_zs_mid

            r_zs_ps = perm_auroc_test(y_ps, s_zs_mid[ips], rng=np.random.default_rng(11000 + D * 100 + mi), n_perm=n_perm)
            r_zs_ph = perm_auroc_test(y_ph, s_zs_mid[iph], rng=np.random.default_rng(11500 + D * 100 + mi), n_perm=n_perm)
            r_cv_ps = freedman_lane_cv_centroid(XD_mid[ips], Q_ps, y_ps, rng=np.random.default_rng(12000 + D * 100 + mi), n_perm=n_perm)
            r_cv_ph = freedman_lane_cv_centroid(XD_mid[iph], Q_ph, y_ph, rng=np.random.default_rng(12500 + D * 100 + mi), n_perm=n_perm)
            r_log_ps = perm_auroc_test(y_ps, ld[mD][ips], rng=np.random.default_rng(13000 + D * 100 + mi), n_perm=n_perm)
            r_log_ph = perm_auroc_test(y_ph, ld[mD][iph], rng=np.random.default_rng(13500 + D * 100 + mi), n_perm=n_perm)
            XDQ_late = H_q[PRIMARY_Q_DEPTH_SLOT, mD].astype(np.float64)
            r_qcv_ps = freedman_lane_cv_centroid(XDQ_late[ips], Q_ps, y_ps, rng=np.random.default_rng(14000 + D * 100 + mi), n_perm=n_perm)

            d_entry = {
                "p_integer_zshot": r_zs_ps,
                "p_integer_zshot_P_vs_Chard": r_zs_ph,
                "p_integer_cv": r_cv_ps,
                "p_integer_cv_P_vs_Chard": r_cv_ph,
                "p_prime_q_logit": r_log_ps,
                "p_prime_q_logit_P_vs_Chard": r_log_ph,
                "p_prime_q_cv": r_qcv_ps,
            }
            entry[f"D{D}"] = d_entry
            if D in (5, 6):
                for ep in ("p_integer_zshot", "p_integer_zshot_P_vs_Chard", "p_integer_cv", "p_prime_q_logit", "p_prime_q_logit_P_vs_Chard", "p_prime_q_cv"):
                    p_scale_fams[(D, ep)].append(d_entry[ep]["p_perm"])

            # Within-D=4 DeLong studentized quartile cliff (Q1..Q4 exact 50 P vs 50 C_small per quartile!)
            if D == 4:
                q_geo_by_q = {}
                q_log_by_q = {}
                ldD = ld[mD]
                for _, _, qn in D4_QUARTILES:
                    mq = (qD == qn) & np.isin(cD, ["P_obscure", "C_small"])
                    yq = (cD[mq] == "P_obscure").astype(int)
                    q_geo_by_q[qn] = auroc_exact(yq, s_zs_mid[mq])
                    q_log_by_q[qn] = auroc_exact(yq, ldD[mq])
                mq1 = (qD == "Q1") & np.isin(cD, ["P_obscure", "C_small"])
                mq4 = (qD == "Q4") & np.isin(cD, ["P_obscure", "C_small"])
                yq1 = (cD[mq1] == "P_obscure").astype(int)
                yq4 = (cD[mq4] == "P_obscure").astype(int)
                cliff_geo = quartile_cliff_delong_test(s_zs_mid[mq1], yq1, s_zs_mid[mq4], yq4)
                cliff_log = quartile_cliff_delong_test(ldD[mq1], yq1, ldD[mq4], yq4)
                entry["D4_quartiles"] = {"p_integer_zshot": q_geo_by_q, "p_prime_q_logit": q_log_by_q}
                entry["D4_cliff"] = {"p_integer_zshot": cliff_geo, "p_prime_q_logit": cliff_log}
                p_d4_cliff_geo.append(cliff_geo["p_delong"])
                p_d4_cliff_log.append(cliff_log["p_delong"])

        entry["layer_curves"] = layer_curves
        g2_models[tag] = entry

    for mi, tag in enumerate(MODEL_ORDER):
        pass
    h_d3_cv = holm_bonferroni(p_d3_cv)
    h_d3_log = holm_bonferroni(p_d3_log)
    h_cliff_geo = holm_bonferroni(p_d4_cliff_geo)
    h_cliff_log = holm_bonferroni(p_d4_cliff_log)
    h_scale_fams = {k: holm_bonferroni(v) for k, v in p_scale_fams.items()}
    for mi, tag in enumerate(MODEL_ORDER):
        g2_models[tag]["D3"]["p_integer_cv"]["p_holm6"] = h_d3_cv[mi]
        g2_models[tag]["D3"]["p_prime_q_logit"]["p_holm6"] = h_d3_log[mi]
        g2_models[tag]["D4_cliff"]["p_integer_zshot"]["p_holm6"] = h_cliff_geo[mi]
        g2_models[tag]["D4_cliff"]["p_prime_q_logit"]["p_holm6"] = h_cliff_log[mi]
        for (D, ep), hvals in h_scale_fams.items():
            g2_models[tag][f"D{D}"][ep]["p_holm6"] = hvals[mi]

    gate2 = {"models": g2_models}

    # ---------------- GATE 3: Sieve vs. Lookup Dissociation ----------------
    ch_cs_geo: Dict[str, Dict[str, object]] = {t: {} for t in MODEL_ORDER}
    ch_cs_log: Dict[str, Dict[str, object]] = {t: {} for t in MODEL_ORDER}
    p18_ch_geo, p18_ch_log = [], []
    cells_18 = [(t, D) for t in MODEL_ORDER for D in (4, 5, 6)]

    for ci, (tag, D) in enumerate(cells_18):
        mD = scale_masks[D]
        cD = cls[mD]
        qD = quartile[mD]
        # At D = 4, match C_small and C_hard strictly on Q2..Q4 ([2500..10000), narrow-bin balanced!)
        if D == 4:
            ish = np.isin(qD, ["Q2", "Q3", "Q4"]) & np.isin(cD, ["C_small", "C_hard"])
        else:
            ish = np.isin(cD, ["C_small", "C_hard"])
        y_sh = (cD[ish] == "C_hard").astype(int)
        Q_sh = build_surface_basis(ns[mD][ish], D, include_last2=True)
        XD_mid = models_data[tag]["H_p_integer"][PRIMARY_INT_DEPTH_SLOT, mD].astype(np.float64)
        r_geo = freedman_lane_cv_centroid(XD_mid[ish], Q_sh, y_sh, rng=np.random.default_rng(20000 + ci), n_perm=n_perm)
        r_log = perm_auroc_test(y_sh, models_data[tag]["logit_diff"][mD][ish], rng=np.random.default_rng(20500 + ci), n_perm=n_perm)
        ch_cs_geo[tag][f"D{D}"] = r_geo
        ch_cs_log[tag][f"D{D}"] = r_log
        p18_ch_geo.append(r_geo["p_perm"])
        p18_ch_log.append(r_log["p_perm"])

    for (tag, D), hg, hl in zip(cells_18, holm_bonferroni(p18_ch_geo), holm_bonferroni(p18_ch_log)):
        ch_cs_geo[tag][f"D{D}"]["p_holm18"] = hg
        ch_cs_log[tag][f"D{D}"]["p_holm18"] = hl

    # Strictly pure non-co-divisible Composites-ONLY mod 7, 11, 13 clustering: {pure_small_div == mod} U C_hard
    comp_div: Dict[str, Dict[str, Dict[str, Dict[str, object]]]] = {
        "p_integer": {f"mod{m}": {t: {} for t in MODEL_ORDER} for m in (7, 11, 13)},
        "p_prime_q": {f"mod{m}": {t: {} for t in MODEL_ORDER} for m in (7, 11, 13)},
    }
    for pkey, dslot, seed_off in (("p_integer", PRIMARY_INT_DEPTH_SLOT, 21000), ("p_prime_q", PRIMARY_Q_DEPTH_SLOT, 24000)):
        for mod_i, mod in enumerate((7, 11, 13)):
            p18 = []
            for ci, (tag, D) in enumerate(cells_18):
                mD = scale_masks[D]
                cD = cls[mD]
                pdD = pure_div[mD]
                ipure = ((cD == "C_small") & (pdD == mod)) | (cD == "C_hard")
                n_comp = ns[mD][ipure]
                Q_comp = build_surface_basis(n_comp, D, include_last2=True)
                X_comp = models_data[tag][f"H_{pkey}"][dslot, mD][ipure].astype(np.float64)
                res_d = composites_only_divisor_test(
                    X_comp, Q_comp, n_comp, mod=mod, rng=np.random.default_rng(seed_off + mod_i * 100 + ci), n_perm=n_perm
                )
                comp_div[pkey][f"mod{mod}"][tag][f"D{D}"] = res_d
                p18.append(res_d["p_perm"])
            for (tag, D), h18 in zip(cells_18, holm_bonferroni(p18)):
                comp_div[pkey][f"mod{mod}"][tag][f"D{D}"]["p_holm18"] = h18

    # Matched-magnitude D = 4 Q2 [2500..5000) dissociation (50 P_obscure, 50 pure C_small, 60 C_hard)
    d4_q2_matched: Dict[str, object] = {}
    m4 = scale_masks[4]
    c4 = cls[m4]
    q4 = quartile[m4]
    for mi, tag in enumerate(MODEL_ORDER):
        s_zs = saved_arrays[f"{tag}__D4_zshot"]
        ld4 = models_data[tag]["logit_diff"][m4]
        out_t = {}
        for sname, svec, soff in (("p_integer_zshot", s_zs, 27000), ("p_prime_q_logit", ld4, 27500)):
            m_ps = (q4 == "Q2") & np.isin(c4, ["P_obscure", "C_small"])
            m_ph = (q4 == "Q2") & np.isin(c4, ["P_obscure", "C_hard"])
            m_sh = (q4 == "Q2") & np.isin(c4, ["C_small", "C_hard"])
            out_t[sname] = {
                "P_vs_Csmall": perm_auroc_test((c4[m_ps] == "P_obscure").astype(int), svec[m_ps], np.random.default_rng(soff + mi * 3 + 0), n_perm),
                "P_vs_Chard": perm_auroc_test((c4[m_ph] == "P_obscure").astype(int), svec[m_ph], np.random.default_rng(soff + mi * 3 + 1), n_perm),
                "Chard_vs_Csmall": perm_auroc_test((c4[m_sh] == "C_hard").astype(int), svec[m_sh], np.random.default_rng(soff + mi * 3 + 2), n_perm),
            }
        d4_q2_matched[tag] = out_t

    # D = 3 composites-only anchor using the EXACT SAME include_last2=True Q_surf basis (N=85, rank=47)
    d3_comp_anchor: Dict[str, Dict[str, object]] = {t: {} for t in MODEL_ORDER}
    c3 = cls[m3]
    ic3 = np.isin(c3, ["C_small", "C_hard"])
    n3_comp = ns[m3][ic3]
    Q3_comp = build_surface_basis(n3_comp, 3, include_last2=True)
    for mod_i, mod in enumerate((7, 11, 13)):
        p6 = []
        for mi, tag in enumerate(MODEL_ORDER):
            X3_c = models_data[tag]["H_p_integer"][PRIMARY_INT_DEPTH_SLOT, m3][ic3].astype(np.float64)
            r3c = composites_only_divisor_test(X3_c, Q3_comp, n3_comp, mod=mod, rng=np.random.default_rng(28000 + mod_i * 20 + mi), n_perm=n_perm)
            d3_comp_anchor[tag][f"mod{mod}"] = r3c
            p6.append(r3c["p_perm"])
        for tag, h6 in zip(MODEL_ORDER, holm_bonferroni(p6)):
            d3_comp_anchor[tag][f"mod{mod}"]["p_holm6"] = h6

    gate3 = {
        "chard_vs_csmall": {"p_integer_cv": ch_cs_geo, "p_prime_q_logit": ch_cs_log},
        "composites_only_divisors": comp_div,
        "d4_q2_matched": d4_q2_matched,
        "d3_composites_only_anchor": d3_comp_anchor,
    }

    # ---------------- GATE 4: Out-of-Horizon Specific Prime Memory vs. Prefix Halo + Cross-Model Residual Structure ----------------
    d56_famous: Dict[str, Dict[str, object]] = {t: {} for t in MODEL_ORDER}
    d4_famous: Dict[str, Dict[str, object]] = {t: {} for t in MODEL_ORDER}
    p6_fam = {k: [] for k in ("log_pair", "log_pf_co", "log_cn_co", "geo_pair", "geo_pf_co", "geo_cn_co")}

    for mi, tag in enumerate(MODEL_ORDER):
        H_int = models_data[tag]["H_p_integer"]
        ld = models_data[tag]["logit_diff"]
        w3 = w3_int_by_layer[tag][PRIMARY_INT_DEPTH_SLOT]

        # Q_surf-residualized zero-shot D=3 prime score across ALL D=4,5,6 items (fit beta strictly on
        # obscure scale pool -> eliminates leading-digit `1[d_first in {1,9}]` confound completely!)
        geo_qsurf_all = np.zeros(len(ns), dtype=np.float64)
        for D in (4, 5, 6):
            mD_fit = scale_masks[D]
            mD_all = digits == D
            M_fit = build_surface_design(ns[mD_fit], D, include_last2=True)
            M_all = build_surface_design(ns[mD_all], D, include_last2=True)
            X_fit = H_int[PRIMARY_INT_DEPTH_SLOT, mD_fit].astype(np.float64)
            X_all = H_int[PRIMARY_INT_DEPTH_SLOT, mD_all].astype(np.float64)
            R_all, rel = residualize_out_of_sample_design(X_fit, M_fit, X_all, M_all)
            if rel >= FLOAT32_RESID_FLOOR and float(np.linalg.norm(w3)) >= 1e-12:
                geo_qsurf_all[mD_all] = unit_rows(R_all) @ w3

        r_log_56 = evaluate_d56_famous_contrasts(ld, digits, cls, fpid, rng_seed=30000 + mi * 10, n_perm=n_perm)
        r_geo_56 = evaluate_d56_famous_contrasts(geo_qsurf_all, digits, cls, fpid, rng_seed=30500 + mi * 10, n_perm=n_perm)

        d56_famous[tag] = {
            "p_prime_q_logit": r_log_56,
            "p_integer_zshot_qsurf": r_geo_56,
        }
        p6_fam["log_pair"].append(r_log_56["P_famous_vs_C_near_paired"]["p_perm"])
        p6_fam["log_pf_co"].append(r_log_56["P_famous_vs_C_obscure_strat"]["p_perm"])
        p6_fam["log_cn_co"].append(r_log_56["C_near_vs_C_obscure_strat"]["p_perm"])
        p6_fam["geo_pair"].append(r_geo_56["P_famous_vs_C_near_paired"]["p_perm"])
        p6_fam["geo_pf_co"].append(r_geo_56["P_famous_vs_C_obscure_strat"]["p_perm"])
        p6_fam["geo_cn_co"].append(r_geo_56["C_near_vs_C_obscure_strat"]["p_perm"])

        # Descriptive D = 4 famous contrasts (matched pair + obscure)
        m4_pf = (digits == 4) & (cls == "P_famous")
        m4_cn = (digits == 4) & (cls == "C_famous_near")
        m4_pf_co = (digits == 4) & np.isin(cls, ["P_famous", "C_small", "C_hard"])
        m4_cn_co = (digits == 4) & np.isin(cls, ["C_famous_near", "C_small", "C_hard"])
        pf4_map_l = {int(pid): float(sc) for pid, sc in zip(fpid[m4_pf], ld[m4_pf])}
        cn4_map_l = {int(pid): float(sc) for pid, sc in zip(fpid[m4_cn], ld[m4_cn])}
        pids4 = sorted(set(pf4_map_l) & set(cn4_map_l))
        d4_pair_l = float(np.mean([1.0 if pf4_map_l[p] > cn4_map_l[p] else (0.5 if pf4_map_l[p] == cn4_map_l[p] else 0.0) for p in pids4]))
        pf4_map_g = {int(pid): float(sc) for pid, sc in zip(fpid[m4_pf], geo_qsurf_all[m4_pf])}
        cn4_map_g = {int(pid): float(sc) for pid, sc in zip(fpid[m4_cn], geo_qsurf_all[m4_cn])}
        d4_pair_g = float(np.mean([1.0 if pf4_map_g[p] > cn4_map_g[p] else (0.5 if pf4_map_g[p] == cn4_map_g[p] else 0.0) for p in pids4]))
        d4_famous[tag] = {
            "p_prime_q_logit": {
                "P_famous_vs_C_near_pair_win": d4_pair_l,
                "P_famous_vs_C_obscure": auroc_exact((cls[m4_pf_co] == "P_famous").astype(int), ld[m4_pf_co]),
                "C_near_vs_C_obscure": auroc_exact((cls[m4_cn_co] == "C_famous_near").astype(int), ld[m4_cn_co]),
            },
            "p_integer_zshot_qsurf": {
                "P_famous_vs_C_near_pair_win": d4_pair_g,
                "P_famous_vs_C_obscure": auroc_exact((cls[m4_pf_co] == "P_famous").astype(int), geo_qsurf_all[m4_pf_co]),
                "C_near_vs_C_obscure": auroc_exact((cls[m4_cn_co] == "C_famous_near").astype(int), geo_qsurf_all[m4_cn_co]),
            },
        }

    h_fam = {k: holm_bonferroni(v) for k, v in p6_fam.items()}
    for mi, tag in enumerate(MODEL_ORDER):
        d56_famous[tag]["p_prime_q_logit"]["P_famous_vs_C_near_paired"]["p_holm6"] = h_fam["log_pair"][mi]
        d56_famous[tag]["p_prime_q_logit"]["P_famous_vs_C_obscure_strat"]["p_holm6"] = h_fam["log_pf_co"][mi]
        d56_famous[tag]["p_prime_q_logit"]["C_near_vs_C_obscure_strat"]["p_holm6"] = h_fam["log_cn_co"][mi]
        d56_famous[tag]["p_integer_zshot_qsurf"]["P_famous_vs_C_near_paired"]["p_holm6"] = h_fam["geo_pair"][mi]
        d56_famous[tag]["p_integer_zshot_qsurf"]["P_famous_vs_C_obscure_strat"]["p_holm6"] = h_fam["geo_pf_co"][mi]
        d56_famous[tag]["p_integer_zshot_qsurf"]["C_near_vs_C_obscure_strat"]["p_holm6"] = h_fam["geo_cn_co"][mi]

    # Cross-model O(16) Procrustes shared residual structure across all 15 pairs at D = 3, 4, 5, 6
    # PLUS exploratory Q_surf + lead2 prefix-pair ablation at D = 4, 5, 6 (Codex R1 P2-8)!
    cross_model_qsurf: Dict[str, object] = {}
    cross_model_lead2: Dict[str, object] = {}
    for D in (3, 4, 5, 6):
        mD = scale_masks[D]
        X_by_m = {t: models_data[t]["H_p_integer"][PRIMARY_INT_DEPTH_SLOT, mD].astype(np.float64) for t in MODEL_ORDER}
        cross_model_qsurf[f"D{D}"] = cross_model_scale_alignment(
            X_by_m, Q_scale[D], rng=np.random.default_rng(32000 + D), k=16, n_perm=n_perm
        )
        if D >= 4:
            cross_model_lead2[f"D{D}"] = cross_model_scale_alignment(
                X_by_m, Q_scale_lead2[D], rng=np.random.default_rng(32500 + D), k=16, n_perm=n_perm
            )

    gate4 = {
        "d56_famous": d56_famous,
        "d4_famous_descriptive": d4_famous,
        "cross_model_alignment_qsurf": cross_model_qsurf,
        "cross_model_alignment_qsurf_plus_lead2_ablation": cross_model_lead2,
    }

    raw = {
        "experiment": "R-J4",
        "title": "The Memorization Horizon of Prime Geometry Across Six Frozen Language Models",
        "n_perm": int(n_perm),
        "gate1": gate1,
        "gate2": gate2,
        "gate3": gate3,
        "gate4": gate4,
    }
    return raw, saved_arrays


def write_outputs(out_dir: Path, raw: Dict[str, object], verdict: Dict[str, object], arrays: Dict[str, np.ndarray], manifest: Dict[str, object]) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    files_to_hash = []
    for name, obj in (
        ("raw_results.json", raw),
        ("verdict.json", verdict),
        ("manifest.json", manifest),
    ):
        (out_dir / name).write_text(json.dumps(obj, indent=2, sort_keys=True) + "\n")
        files_to_hash.append(name)

    summary = {
        "experiment": "R-J4",
        "overall_pass": verdict["overall_pass"],
        "diagnostic_regime": verdict["diagnostic_regime"],
        "gates_passed": verdict["gates_passed"],
        "gates_total": verdict["gates_total"],
        "checks_passed": verdict["checks_passed"],
        "checks_total": verdict["checks_total"],
        "highlights": verdict["highlights"],
        "scale_table": {
            t: {
                "D3_geo_cv": round(raw["gate2"]["models"][t]["D3"]["p_integer_cv"]["auroc"], 4),
                "D3_logit": round(raw["gate2"]["models"][t]["D3"]["p_prime_q_logit"]["auroc"], 4),
                "D4_Q1_geo": round(raw["gate2"]["models"][t]["D4_quartiles"]["p_integer_zshot"]["Q1"], 4),
                "D4_Q2_geo": round(raw["gate2"]["models"][t]["D4_quartiles"]["p_integer_zshot"]["Q2"], 4),
                "D4_Q3_geo": round(raw["gate2"]["models"][t]["D4_quartiles"]["p_integer_zshot"]["Q3"], 4),
                "D4_Q4_geo": round(raw["gate2"]["models"][t]["D4_quartiles"]["p_integer_zshot"]["Q4"], 4),
                "D4_cliff_geo": round(raw["gate2"]["models"][t]["D4_cliff"]["p_integer_zshot"]["diff_q1_minus_q4"], 4),
                "D4_cliff_geo_p_holm6": round(raw["gate2"]["models"][t]["D4_cliff"]["p_integer_zshot"]["p_holm6"], 6),
                "D4_Q1_logit": round(raw["gate2"]["models"][t]["D4_quartiles"]["p_prime_q_logit"]["Q1"], 4),
                "D4_Q4_logit": round(raw["gate2"]["models"][t]["D4_quartiles"]["p_prime_q_logit"]["Q4"], 4),
                "D4_cliff_logit": round(raw["gate2"]["models"][t]["D4_cliff"]["p_prime_q_logit"]["diff_q1_minus_q4"], 4),
                "D4_cliff_logit_p_holm6": round(raw["gate2"]["models"][t]["D4_cliff"]["p_prime_q_logit"]["p_holm6"], 6),
                "D5_geo_zshot": round(raw["gate2"]["models"][t]["D5"]["p_integer_zshot"]["auroc"], 4),
                "D5_logit": round(raw["gate2"]["models"][t]["D5"]["p_prime_q_logit"]["auroc"], 4),
                "D6_geo_zshot": round(raw["gate2"]["models"][t]["D6"]["p_integer_zshot"]["auroc"], 4),
                "D6_logit": round(raw["gate2"]["models"][t]["D6"]["p_prime_q_logit"]["auroc"], 4),
                "D56_fam_vs_near_pair_logit": round(raw["gate4"]["d56_famous"][t]["p_prime_q_logit"]["P_famous_vs_C_near_paired"]["pair_win_rate"], 4),
                "D56_fam_vs_obs_strat_logit": round(raw["gate4"]["d56_famous"][t]["p_prime_q_logit"]["P_famous_vs_C_obscure_strat"]["auroc"], 4),
                "D56_near_vs_obs_strat_logit": round(raw["gate4"]["d56_famous"][t]["p_prime_q_logit"]["C_near_vs_C_obscure_strat"]["auroc"], 4),
                "D56_fam_vs_near_pair_geo": round(raw["gate4"]["d56_famous"][t]["p_integer_zshot_qsurf"]["P_famous_vs_C_near_paired"]["pair_win_rate"], 4),
            }
            for t in MODEL_ORDER
        },
        "cross_model_mean_cos": {
            f"D{D}": {
                "qsurf_mean_cos": round(raw["gate4"]["cross_model_alignment_qsurf"][f"D{D}"]["mean_held_cos"], 4),
                "qsurf_n_sig": raw["gate4"]["cross_model_alignment_qsurf"][f"D{D}"]["n_sig_holm15"],
                **(
                    {
                        "qsurf_lead2_mean_cos": round(raw["gate4"]["cross_model_alignment_qsurf_plus_lead2_ablation"][f"D{D}"]["mean_held_cos"], 4),
                        "qsurf_lead2_n_sig": raw["gate4"]["cross_model_alignment_qsurf_plus_lead2_ablation"][f"D{D}"]["n_sig_holm15"],
                    }
                    if D >= 4
                    else {}
                ),
            }
            for D in (3, 4, 5, 6)
        },
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    files_to_hash.append("summary.json")

    np.savez(out_dir / "raw_arrays.npz", **arrays)
    files_to_hash.append("raw_arrays.npz")

    lines = [f"{sha256_file(out_dir / fn)}  {fn}" for fn in sorted(files_to_hash)]
    (out_dir / "receipts.sha256").write_text("\n".join(lines) + "\n")


def main():
    ap = argparse.ArgumentParser(description="R-J4 deterministic production driver & bit-exact replay verifier.")
    ap.add_argument("--cache-dir", required=True, help="Directory holding the 6 extracted R-J4 .npz archives.")
    ap.add_argument("--out-dir", required=True, help="Output results directory.")
    ap.add_argument(
        "--foundation",
        type=Path,
        default=REPO_ROOT.parent / "wt-foundation-faithful-capital",
        help="Path to clean Foundation worktree.",
    )
    ap.add_argument("--n-perm", type=int, default=B_PERM)
    ap.add_argument("--verify-replay", action="store_true", help="Compare bit-exact against archived out-dir receipts.")
    args = ap.parse_args()

    t0 = time.time()
    bundle_sha, bundle_files = compute_bundle_sha256()
    git_head = subprocess.check_output(["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"]).decode().strip()
    git_dirty = bool(subprocess.check_output(["git", "-C", str(REPO_ROOT), "status", "--porcelain"]).decode().strip())

    raw, arrays = run_experiment(
        cache_dir=Path(args.cache_dir).resolve(),
        foundation_dir=args.foundation.resolve(),
        n_perm=args.n_perm,
    )
    verdict = score_experiment(raw)
    manifest = {
        "experiment": "R-J4",
        "git_head": git_head,
        "git_dirty_at_run": git_dirty,
        "pre_run_bundle_sha256": bundle_sha,
        "bundle_files": bundle_files,
        "n_perm": int(args.n_perm),
        "dataset_sha256": raw["gate1"]["dataset"]["dataset_sha256"],
        "model_npz_sha256": raw["gate1"]["extraction"]["npz_sha256"],
        "lean_proof_sha256": raw["gate1"]["lean"]["proof_sha256"],
    }

    out_dir = Path(args.out_dir).resolve()
    if args.verify_replay:
        # 1. Verify original archived receipts.sha256 matches all 5 archived files on disk (Codex R1 P2-10)
        rcpt_lines = [l.strip() for l in (out_dir / "receipts.sha256").read_text().splitlines() if l.strip()]
        for line in rcpt_lines:
            expected_sha, fn = line.split()
            actual_sha = sha256_file(out_dir / fn)
            if actual_sha != expected_sha:
                raise RuntimeError(f"ARCHIVED RECEIPT MISMATCH in {fn}: {actual_sha} != {expected_sha}")
        # 2. Write fresh replay to tmp dir and verify byte-for-byte identity of all data/result artifacts
        #    and all reproducible provenance fields of manifest.json (preserving post-ARCHIVE compatibility!)
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            write_outputs(tmp_dir, raw, verdict, arrays, manifest)
            for fn in ("raw_results.json", "summary.json", "verdict.json", "raw_arrays.npz"):
                if (out_dir / fn).read_bytes() != (tmp_dir / fn).read_bytes():
                    raise RuntimeError(f"REPLAY BYTE MISMATCH in {fn}!")
            ma = json.loads((out_dir / "manifest.json").read_text())
            mb = json.loads((tmp_dir / "manifest.json").read_text())
            for k in ("pre_run_bundle_sha256", "bundle_files", "n_perm", "dataset_sha256", "model_npz_sha256", "lean_proof_sha256"):
                if ma[k] != mb[k]:
                    raise RuntimeError(f"REPLAY MISMATCH in manifest.{k}")
        print(f"REPLAY 100% BIT-EXACT in {time.time() - t0:.2f}s | 5/5 archived receipts + 4/4 byte-exact artifacts + manifest provenance verified", flush=True)
    else:
        if git_dirty:
            raise RuntimeError("Refusing confirmatory production write on dirty git tree! Commit clean PIN first.")
        write_outputs(out_dir, raw, verdict, arrays, manifest)
        print(
            f"Wrote R-J4 receipts in {time.time() - t0:.2f}s | overall_pass={verdict['overall_pass']} | "
            f"regime={verdict['diagnostic_regime']} | gates={verdict['gates_passed']}/4 | "
            f"checks={verdict['checks_passed']}/{verdict['checks_total']}",
            flush=True,
        )


if __name__ == "__main__":
    main()
