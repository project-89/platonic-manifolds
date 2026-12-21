"""Comprehensive unit & mathematical invariant test suite for M3D-23 (ring3d01).

Passes under both `-B` and `-B -O` (uses explicit `require`, never bare `assert`).
"""
from __future__ import annotations

import json
import math
import py_compile
from pathlib import Path
import tempfile

import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem

from .adapter import HERE, digest, require
from .ring3d_cohort import (
    _dev_shard_strengthened_chunk,
    _match_distractor_pair,
    _validate_conformer_stereo_m3d23,
    _worker_pair_m3d23,
    classify_smiles_m3d23,
    compile_ecfp4_fps,
    embed_and_extract_m3d23,
    max_ecfp4_against_ref,
    verify_ring3d_amendment_sources,
    verify_ring3d_sources,
)
from .ring3d_physics import (
    LIVING_CHANNELS_M3D23,
    METRIC_RATIO_DIM,
    NB_TAU,
    apply_unlabeled_anchor_alignment,
    bernoulli_kl_upper_pvalue,
    build_stereo_blind_graph,
    build_stereo_blind_graph_2d,
    compute_metric_ratio_3d2d,
    compute_normal_bundle_conformer,
    extract_m3d23_molecule_features,
    extract_stereo_blind_cores,
    fit_zero_intercept_scalar_ridge,
    integrate_shadow_predictive_gradient_clr,
    matched_null_centered_bootstrap_pvalue,
    score_normal_bundle_tuple,
)
from .stereo3d_cohort import align_partner_mols
from .stereo3d_physics import LAM_RIDGE, _rbf_kernel, calibrate_and_score_binary


def _embed_one(smi: str, seed: int = 17) -> Chem.Mol:
    m = Chem.AddHs(Chem.MolFromSmiles(smi))
    params = AllChem.ETKDGv3()
    params.randomSeed = seed
    cid = AllChem.EmbedMolecule(m, params)
    require(cid >= 0, f"Embed failed for {smi}")
    rc = AllChem.MMFFOptimizeMolecule(m, confId=cid, maxIters=300)
    require(rc == 0, f"MMFF failed for {smi}")
    return m


def _apply_rigid(mol_h: Chem.Mol, R: np.ndarray, t: np.ndarray) -> Chem.Mol:
    m2 = Chem.Mol(mol_h)
    conf = m2.GetConformer(0)
    for i in range(m2.GetNumAtoms()):
        p = np.array(list(conf.GetAtomPosition(i)), dtype=np.float64)
        q = R @ p + t
        conf.SetAtomPosition(i, (float(q[0]), float(q[1]), float(q[2])))
    return m2


def test_compile_and_sources_integrity() -> None:
    sources = verify_ring3d_sources()
    require(len(sources["untouched_shards"]) == 25, f"Expected 25 untouched shards, got {len(sources['untouched_shards'])}")
    require(len(sources["m3d22_scanned_shards_excluded"]) == 25, "Expected 25 excluded M3D-22 shards")
    require(
        set(sources["untouched_shards"].keys()).isdisjoint(set(sources["m3d22_scanned_shards_excluded"].keys())),
        "Untouched shards overlap with M3D-22 scanned shards!",
    )
    for fname in (
        "ring3d_oracle_screen.py",
        "ring3d_physics.py",
        "ring3d_cohort.py",
        "ring3d_gpu.py",
        "ring3d_analyze.py",
        "ring3d_view.py",
        "test_ring3d.py",
    ):
        py_compile.compile(str(HERE / fname), doraise=True)
    if (HERE / "ring3d_prompts.py").exists():
        py_compile.compile(str(HERE / "ring3d_prompts.py"), doraise=True)


def test_stereo_blind_graph_immutability_and_e3_permutation_invariance() -> None:
    test_cases = [
        ("CCC/C=C/CC(=O)OC", +1.0, "alkene_E"),
        ("CCC/C=C\\CC(=O)OC", -1.0, "alkene_Z"),
        ("C[C@H]1CC[C@@H](O)CC1", -1.0, "ring6_14_cis_check"),
        ("C[C@H]1CC[C@H](O)CC1", +1.0, "ring6_14_trans_check"),
        ("C[C@H]1CC[C@@H](F)C1", +1.0, "ring5_13"),
        ("C[C@H]1CC[C@@H](CC)CO1", +1.0, "heterocycle_pyran"),
    ]
    ang = 0.876
    R_rot = np.array([[math.cos(ang), -math.sin(ang), 0.0], [math.sin(ang), math.cos(ang), 0.0], [0.0, 0.0, 1.0]])
    R_imp = np.diag([-1.0, 1.0, 1.0]) @ R_rot  # improper reflection det = -1
    require(abs(np.linalg.det(R_imp) + 1.0) < 1e-12, "Expected improper orthogonal det=-1")

    for smi, _hint, tag in test_cases:
        mh = _embed_one(smi, seed=42)
        g0 = build_stereo_blind_graph(mh, 0)
        # Immutability check
        require(not g0.coords.flags.writeable, "coords must be read-only")
        require(not g0.adj_2d.flags.writeable, "adj_2d must be read-only")
        require(not g0.dist_2d.flags.writeable, "dist_2d must be read-only")

        mr0 = compute_metric_ratio_3d2d(g0)
        require(mr0.shape == (METRIC_RATIO_DIM,) and np.all(np.isfinite(mr0)), f"Bad metric_ratio on {tag}")
        nb0 = compute_normal_bundle_conformer(g0, tau=NB_TAU)
        require(nb0["n_tuples"] == 1, f"Expected 1 tuple on {tag}, got {nb0['n_tuples']}")

        # Improper E(3) reflection + translation invariance!
        mh_imp = _apply_rigid(mh, R_imp, np.array([-5.2, 8.9, 1.3]))
        g_imp = build_stereo_blind_graph(mh_imp, 0)
        mr_imp = compute_metric_ratio_3d2d(g_imp)
        nb_imp = compute_normal_bundle_conformer(g_imp, tau=NB_TAU)
        require(float(np.max(np.abs(mr0 - mr_imp))) < 1e-12, f"E(3) metric_ratio drift on {tag}")
        require(abs(nb0["x_score"] - nb_imp["x_score"]) < 1e-12, f"E(3) normal_bundle drift on {tag}")

        # Random heavy-atom renumbering (permutation invariance!)
        m_nh = Chem.RemoveHs(mh)
        n = m_nh.GetNumAtoms()
        perm = list(np.random.default_rng(123).permutation(n))
        m_perm = Chem.RenumberAtoms(m_nh, [int(i) for i in perm])
        g_perm = build_stereo_blind_graph(m_perm, 0)
        mr_perm = compute_metric_ratio_3d2d(g_perm)
        nb_perm = compute_normal_bundle_conformer(g_perm, tau=NB_TAU)
        require(float(np.max(np.abs(mr0 - mr_perm))) < 1e-12, f"Permutation metric_ratio drift on {tag}")
        require(abs(nb0["x_score"] - nb_perm["x_score"]) < 1e-12, f"Permutation normal_bundle drift on {tag}")


def test_unified_alkene_and_ring_sign_convention_and_norbornane_guard() -> None:
    # Verify exact trans/E = +1, cis/Z = -1 across BOTH alkenes AND saturated rings
    pairs = [
        ("CCC/C=C/CC(=O)OC", "CCC/C=C\\CC(=O)OC", "A"),
        ("C[C@H]1CCC[C@H]1C", "C[C@H]1CCC[C@@H]1C", "B_single"),
        ("C[C@H]1CC[C@@H](F)C1", "C[C@H]1CC[C@H](F)C1", "B_single"),
        ("C[C@H]1CC[C@@H](CC)CO1", "C[C@H]1CC[C@H](CC)CO1", "B_single"),
    ]
    for s1, s2, exp_coh in pairs:
        c1 = classify_smiles_m3d23(s1)
        c2 = classify_smiles_m3d23(s2)
        require(c1 is not None and c2 is not None, f"Classification failed on {s1} / {s2}")
        require(c1[0] == exp_coh and c2[0] == exp_coh, f"Wrong cohort: {c1[0]}, {c2[0]}")
        pos_s = s1 if c1[1] in ("E", "trans") else s2
        neg_s = s2 if pos_s == s1 else s1
        m_pos = _embed_one(pos_s, seed=11)
        m_neg = _embed_one(neg_s, seed=11)
        xp = compute_normal_bundle_conformer(build_stereo_blind_graph(m_pos, 0))["x_score"]
        xn = compute_normal_bundle_conformer(build_stereo_blind_graph(m_neg, 0))["x_score"]
        require(xp > 0.15 and xn < -0.15, f"Wrong normal_bundle signs on {pos_s} ({xp:.3f}) vs {neg_s} ({xn:.3f})")

    # Norbornane bridged bicyclic guard: every ring atom sits in >= 2 chordless cycles -> 0 eligible tuples!
    m_norb = Chem.MolFromSmiles("C[C@H]1C[C@H]2CC[C@@H]1C2")
    g_norb = build_stereo_blind_graph_2d(m_norb)
    ci_norb = extract_stereo_blind_cores(g_norb)
    require(ci_norb["n_tuples"] == 0, f"Norbornane bridged ring must yield 0 eligible tuples, got {ci_norb}")


def test_cremer_pople_rejection_removed_and_distractor_matching() -> None:
    # 1. Verify _validate_conformer_stereo_m3d23 accepts a valid trans-1,2-dimethylcyclopentane conformer
    #    even when we compress the methyl bonds near the ring plane so Cremer-Pople min|f_i| < 0.15
    #    (which M3D-22's CP_PROJ_MIN=0.15 rule would have rejected, while 3D tetrahedral parity stays valid!).
    from .stereo3d_cohort import _validate_conformer_stereo as m3d22_validate

    smi_trans = "C[C@H]1CCC[C@@H]1C"
    cls = classify_smiles_m3d23(smi_trans)
    require(cls is not None and cls[0] == "B_single" and cls[1] == "trans", f"Bad cls: {cls}")
    mh = _embed_one(smi_trans, seed=7)
    ok, proj = _validate_conformer_stereo_m3d23(mh, 0, "B_single", "trans")
    require(ok and proj is not None, "Standard conformer must pass validation")

    # Compress z-height of exocyclic methyls toward ring plane so min|f_i| < 0.12 while preserving tetrahedral sign!
    m_flat = Chem.Mol(mh)
    conf = m_flat.GetConformer(0)
    ring_atoms = set(list(m_flat.GetRingInfo().AtomRings()[0]))
    pts = np.array([list(conf.GetAtomPosition(i)) for i in sorted(ring_atoms)], dtype=np.float64)
    c_mean = pts.mean(axis=0)
    _, _, vh = np.linalg.svd(pts - c_mean)
    n_hat = vh[-1]
    for a in m_flat.GetAtoms():
        if a.GetAtomicNum() == 6 and a.GetIdx() not in ring_atoms:
            nbr_ring = [nb.GetIdx() for nb in a.GetNeighbors() if nb.GetIdx() in ring_atoms][0]
            p_r = np.array(list(conf.GetAtomPosition(nbr_ring)), dtype=np.float64)
            p_m = np.array(list(conf.GetAtomPosition(a.GetIdx())), dtype=np.float64)
            v = p_m - p_r
            vz = float(np.dot(v, n_hat))
            v_in = v - vz * n_hat
            v_new = v_in / max(float(np.linalg.norm(v_in)), 1e-8) * 1.52 + (0.08 if vz >= 0 else -0.08) * n_hat
            p_new = p_r + v_new
            conf.SetAtomPosition(a.GetIdx(), (float(p_new[0]), float(p_new[1]), float(p_new[2])))
    ok_m23, proj_flat = _validate_conformer_stereo_m3d23(m_flat, 0, "B_single", "trans")
    ok_m22, _ = m3d22_validate(m_flat, 0, "B", "trans")
    require(
        ok_m23 and proj_flat is not None and min(abs(proj_flat[0]), abs(proj_flat[1])) < 0.15 and (not ok_m22),
        f"Expected M3D-23 accept & M3D-22 reject on low-CP conformer: m23={ok_m23}, m22={ok_m22}, proj={proj_flat}",
    )

    # 2. Multi-core distractor pair: ring + acyclic E/Z alkene where ONLY the ring flips cis <-> trans
    #    while the acyclic E alkene stays identically E!
    d_trans = "C/C=C/C[C@H]1CC[C@H](C)CC1"
    d_cis = "C/C=C/C[C@H]1CC[C@@H](C)CC1"
    c_dt = classify_smiles_m3d23(d_trans)
    c_dc = classify_smiles_m3d23(d_cis)
    require(c_dt is not None and c_dt[0] == "B_distractor", f"Expected B_distractor for {d_trans}, got {c_dt}")
    require(c_dc is not None and c_dc[0] == "B_distractor", f"Expected B_distractor for {d_cis}, got {c_dc}")
    flat = Chem.MolToSmiles(Chem.MolFromSmiles(d_trans), isomericSmiles=False, canonical=True)
    matched = _match_distractor_pair([c_dt[2], c_dc[2]], flat)
    require(matched is not None and matched["n_tuples"] == 2, f"Distractor pair match failed: {matched}")
    _, status, fdict = _worker_pair_m3d23(
        (flat, matched["pos_smi"], matched["neg_smi"], "B_distractor", "trans", "cis", "M3D-23/test/dist")
    )
    require(status == "ok" and fdict is not None, f"Distractor worker failed: {status}")
    # Addressed normal bundle must strongly separate trans (+1) vs cis (-1)!
    ap = float(fdict["pos"]["addressed_normal_bundle"][0])
    an = float(fdict["neg"]["addressed_normal_bundle"][0])
    require(ap > 0.50 and an < -0.50, f"Addressed normal bundle failed on distractor: pos={ap:.3f}, neg={an:.3f}")
    # Also verify symmetric 1,4-cyclohexanol carbocycle classifies cleanly as B_single (r6_d3, carbocycle)!
    c_14 = classify_smiles_m3d23("C[C@H]1CC[C@H](O)CC1")
    require(
        c_14 is not None and c_14[0] == "B_single" and c_14[3]["ring_size"] == 6 and c_14[3]["ring_dist"] == 3 and (not c_14[3]["is_heterocycle"]),
        f"1,4-cyclohexanol carbocycle classification failed: {c_14}",
    )


def test_algebraic_identity_alignment_and_finite_sample_stats() -> None:
    # 1. Exact ALGEBRAIC IDENTITY (NormalBundleTransport.lean Thm 15):
    #    Mean-only target translation preserves raw within-pair score differences to <= 1e-12!
    rng = np.random.default_rng(99)
    X_A_anc = rng.normal(loc=0.0, scale=1.0, size=(80, 12))
    X_B_anc = rng.normal(loc=2.5, scale=1.3, size=(40, 12))
    Xp_cal = rng.normal(loc=0.4, scale=1.0, size=(30, 12))
    Xn_cal = Xp_cal - rng.normal(loc=0.6, scale=0.2, size=(30, 12))
    Xp_B = rng.normal(loc=2.8, scale=1.0, size=(25, 12))
    Xn_B = Xp_B - rng.normal(loc=0.5, scale=0.2, size=(25, 12))
    Xp_B_al = apply_unlabeled_anchor_alignment(Xp_B, X_B_anc, X_A_anc)
    Xn_B_al = apply_unlabeled_anchor_alignment(Xn_B, X_B_anc, X_A_anc)
    grps = np.arange(30)
    res_raw = calibrate_and_score_binary(Xp_cal, Xn_cal, grps, {"B": (Xp_B, Xn_B)}, lam=LAM_RIDGE)
    res_al = calibrate_and_score_binary(Xp_cal, Xn_cal, grps, {"B": (Xp_B_al, Xn_B_al)}, lam=LAM_RIDGE)
    d_raw = res_raw["queries"]["B"]["s_pos"] - res_raw["queries"]["B"]["s_neg"]
    d_al = res_al["queries"]["B"]["s_pos"] - res_al["queries"]["B"]["s_neg"]
    require(float(np.max(np.abs(d_raw - d_al))) <= 1e-12, "Mean translation altered within-pair difference!")

    # 2. Finite-sample Bernoulli-KL bound at 100% saturation must equal exactly m^G > 0!
    p_sat = bernoulli_kl_upper_pvalue(1.0, 0.80, 50)
    expected_p = 0.80 ** 50
    require(abs(p_sat - expected_p) < 1e-14, f"Bernoulli-KL saturation mismatch: {p_sat} vs {expected_p}")
    require(bernoulli_kl_upper_pvalue(0.50, 0.55, 100) == 1.0, "Mean below threshold must return p=1.0")

    # 3. Null-centered matched component bootstrap on exact constant null == 0.0 -> p = 1.0!
    diffs_zero = np.zeros(40, dtype=np.float64)
    boot_res = matched_null_centered_bootstrap_pvalue(diffs_zero, np.arange(40), threshold_delta=0.0, n_boot=499, seed=7)
    require(boot_res["p_value"] == 1.0, f"Expected p=1.0 on exact null, got {boot_res}")

    # 4. Shadow predictive-gradient CLR integrator simplex & refinement certification
    X_syn = rng.normal(size=(32, 6))
    y_syn = np.concatenate([np.ones(16), -np.ones(16)])
    g_syn = np.concatenate([np.arange(16), np.arange(16)])
    K_list = [
        _rbf_kernel(X_syn[:, :2], X_syn[:, :2], 2.0),
        _rbf_kernel(X_syn[:, 2:4], X_syn[:, 2:4], 2.0),
        _rbf_kernel(X_syn[:, 4:6], X_syn[:, 4:6], 2.0),
    ]
    sh_pred = integrate_shadow_predictive_gradient_clr(K_list, y_syn, g_syn, lam=LAM_RIDGE, steps=64, dt=0.5, refine=True)
    require(sh_pred["certified"], f"Shadow predictive-gradient trajectory failed certification: {sh_pred}")
    require(sh_pred["max_simplex_err"] <= 1e-12, f"Simplex drift: {sh_pred['max_simplex_err']}")


def test_prompt_integrity_locked() -> None:
    from .ring3d_prompts import build_prompt_payload, verify_prompt_integrity

    counts = verify_prompt_integrity()
    require(counts["n_generic_ring_clauses"] == 8, f"Expected 8 ring atlas clauses: {counts}")
    require(counts["n_shared"] == 6 and counts["n_ring"] == 8, f"Expected 6 shared & 8 ring: {counts}")
    require(counts["n_chiral"] == 6 and counts["n_chiral_rev"] == 4, f"Expected 6 chiral & 4 rev: {counts}")
    payload = build_prompt_payload()
    require(len(payload["shared_sets"]) == 6 and len(payload["ring_sets"]) == 8, "Bad prompt payload")


def test_amendment_v1_dev_exclusions_and_historical_ecfp4() -> None:
    # 1. Amendment extension shard pin integrity & disjointness
    sources = verify_ring3d_sources()
    amend, _ = verify_ring3d_amendment_sources(sources)
    require(len(amend["untouched_extension_shards"]) == 31, "Expected 31 extension shards")

    # 2. P0-2 & P1-1 regression guard: neutral bicyclic molecule with valid InChI MUST be parsed
    #    unconditionally from raw SMILES AND emit its nonempty multiring (>=2 rings) Murcko scaffold!
    naph_smi = "Cc1ccc2ccccc2c1"  # 2-methylnaphthalene (neutral, 2 rings)
    naph_mol = Chem.MolFromSmiles(naph_smi)
    naph_inchi = Chem.MolToInchi(naph_mol)
    # Also test a deliberately mismatched (SMILES, InChI) pair -> must emit extra raw-SMILES ik14!
    eth_inchi = Chem.MolToInchi(Chem.MolFromSmiles("CCO"))
    base_k, extra_k, mr_k, ni, nf, nsp, nsu, ne, npa = _dev_shard_strengthened_chunk([
        (naph_smi, naph_inchi),
        ("CCC(C)O", eth_inchi),
    ])
    require(ni == 2 and nf == 0, f"Unexpected InChI counts: ni={ni}, nf={nf}")
    require(nsp == 2 and nsu == 0, f"Unconditional raw-SMILES parse failed: nsp={nsp}, nsu={nsu}")
    require(ne == 1 and len(extra_k) == 1, f"Expected 1 extra mismatched raw-SMILES ik14, got ne={ne}, extra={extra_k}")
    require("c1ccc2ccccc2c1" in mr_k, f"Missing dev-shard multiring Murcko scaffold for naphthalene: {mr_k}")

    # 3. P0-1 regression guard: stereo-blind ECFP4 < 0.40 filter
    ref_fps, gen = compile_ecfp4_fps(["CCC/C=C/CC(=O)OC", "C1CCC2CCCCC2C1"])
    sim_same = max_ecfp4_against_ref("CCCC=CCC(=O)OC", ref_fps, gen)
    sim_close = max_ecfp4_against_ref("CCC=CCC(=O)OC", ref_fps, gen)
    sim_far = max_ecfp4_against_ref("FC(F)(F)S(=O)(=O)N", ref_fps, gen)
    require(sim_same >= 0.999, f"Expected stereo-blind exact match sim ~1.0, got {sim_same}")
    require(sim_close >= 0.40, f"Expected close homolog sim >= 0.40, got {sim_close}")
    require(sim_far < 0.40, f"Expected distant molecule sim < 0.40, got {sim_far}")


def run_all() -> None:
    tests = [
        test_compile_and_sources_integrity,
        test_prompt_integrity_locked,
        test_amendment_v1_dev_exclusions_and_historical_ecfp4,
        test_stereo_blind_graph_immutability_and_e3_permutation_invariance,
        test_unified_alkene_and_ring_sign_convention_and_norbornane_guard,
        test_cremer_pople_rejection_removed_and_distractor_matching,
        test_algebraic_identity_alignment_and_finite_sample_stats,
    ]
    for fn in tests:
        fn()
        print(f"PASS: {fn.__name__}", flush=True)
    print(f"ALL {len(tests)} M3D-23 UNIT TESTS PASSED!", flush=True)


if __name__ == "__main__":
    run_all()
