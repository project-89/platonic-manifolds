"""M3D-19 Cohorts. Outcome-blind derivation, deterministic MMFF94s 3D D1 extraction & split sealing."""

from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import gzip
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import sys
import numpy as np

from .adapter import HERE, INPUTS, RESULTS, ROOT, FormFactors, debye_density, digest, require
from .schur3d_physics import signed_log

ALLOWED_Z = frozenset({1, 6, 7, 8, 9, 15, 16, 17, 35, 53})
SEED = 20261214
FOLDS = 5
DRAWS = 3
N_B2_REFS = 768
B1_MIN_CLASS = 10
CONFORMER_SEED = 42
N_CONFS = 24
WATER_EPS = 78.4
EMBED_WORKERS = max(1, min(8, (os.cpu_count() or 4) - 2))

MANIFEST = HERE / "fullfield_inputs.sha256"
CHEMBL_PAGES = (
    ROOT / "experiments/zero_nn_platonic_plm/cache/chembl_drugs_p0.json",
    ROOT / "experiments/zero_nn_platonic_plm/cache/chembl_drugs_p1.json",
    ROOT / "experiments/r3d_zero_nn_electron_density/cache/chembl_drugs_p2.json",
    ROOT / "experiments/r3d_zero_nn_electron_density/cache/chembl_drugs_p3.json",
)
HIST_COHORT = ROOT / "experiments/r3d_v1_molecular_resonance/cache/r3d_v1_1_cohort_dataset.json"
ORI_DIR = ROOT / "results/molecular_2d_orientation"
ORI_PANEL = ORI_DIR / "panel/panel.json"
ORI_QWEN = ORI_DIR / "qwen.npz"
ORI_FEATURES = ORI_DIR / "features/features.npz"


def verify_inputs():
    """Verify all 19 SHA-256 digests in fullfield_inputs.sha256 before any work."""
    entries = {}
    for line in MANIFEST.read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        expected, rel = line.split()
        path = ROOT / rel
        actual = digest(path)
        require(actual == expected, f"M3D-19 input SHA-256 mismatch for {rel}: {actual} != {expected}")
        entries[rel] = actual
    require(len(entries) == 19, f"Expected 19 manifest entries, found {len(entries)}")
    return entries


def _import_v11():
    v1_dir = str(ROOT / "experiments/r3d_v1_molecular_resonance")
    if v1_dir not in sys.path:
        sys.path.insert(0, v1_dir)
    import protonation_engine_v1_1 as pe11
    import r3d_v1_1_physics as v11
    import r3d_v1_physics as v1
    return pe11, v11, v1


def _grouped_folds(groups, n_folds=FOLDS, seed=SEED):
    """Exact historical grouped_folds: largest groups first with seeded tie-breaking."""
    rng = np.random.default_rng(int(seed))
    sizes = Counter(groups)
    loads = np.zeros(n_folds, dtype=int)
    assignment = {}
    for g in sorted(rng.permutation(sorted(sizes)), key=lambda x: -sizes[x]):
        f = int(loads.argmin())
        assignment[int(g)] = f
        loads[f] += sizes[g]
    return np.array([assignment[int(g)] for g in groups], dtype=int)


def _union_find_groups(smiles_list, ik14_list):
    """Exact historical union-find components: same ik14, shared >=2-ring Murcko, or ECFP4 >= 0.40."""
    from rdkit import Chem, DataStructs
    from rdkit.Chem import AllChem
    from rdkit.Chem.Scaffolds import MurckoScaffold

    n = len(smiles_list)
    mols = [Chem.MolFromSmiles(s) for s in smiles_list]
    require(all(m is not None for m in mols), "Invalid SMILES in union-find grouping")
    fps = [AllChem.GetMorganFingerprintAsBitVect(m, 2, nBits=2048) for m in mols]
    bm_scaf = []
    bm_rings = []
    gen_scaf = []
    for m in mols:
        sc = MurckoScaffold.GetScaffoldForMol(m)
        if sc.GetNumAtoms() > 0:
            bm_scaf.append(Chem.MolToSmiles(sc))
            bm_rings.append(int(sc.GetRingInfo().NumRings()))
            gen_scaf.append(Chem.MolToSmiles(MurckoScaffold.MakeScaffoldGeneric(sc)))
        else:
            bm_scaf.append("")
            bm_rings.append(0)
            gen_scaf.append("")

    parent = list(range(n))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for i in range(n):
        sims = DataStructs.BulkTanimotoSimilarity(fps[i], fps[i + 1:])
        for off, s in enumerate(sims):
            j = i + 1 + off
            same_ik = ik14_list[i] == ik14_list[j]
            same_bm2 = (bm_rings[i] >= 2) and (bm_scaf[i] == bm_scaf[j])
            if same_ik or same_bm2 or (s >= 0.40):
                ra, rb = find(i), find(j)
                if ra != rb:
                    parent[rb] = ra

    roots = [find(i) for i in range(n)]
    uniq = {r: cid for cid, r in enumerate(sorted(set(roots)))}
    groups = np.array([uniq[r] for r in roots], dtype=int)
    return groups, bm_scaf, bm_rings, gen_scaf


def _embed_single_worker(args):
    """Deterministic single-molecule pH 7.4 + ETKDGv3 + MMFF94s conformer & pure 24D D1 extractor."""
    idx, smiles, ff_living = args
    from rdkit import Chem, RDLogger
    from rdkit.Chem import AllChem, Descriptors
    from scipy.spatial.distance import cdist

    RDLogger.DisableLog("rdApp.*")
    pe11, v11, v1 = _import_v11()

    try:
        mol_prot, prot_log = pe11.protonate_molecule_zero_nn(smiles, target_ph=7.4)
        if mol_prot is None:
            return idx, None, "protonation_none"
        prot_fallback = bool((prot_log or {}).get("fallback_used", False))
        isomers, _, _, _, _ = v11.enumerate_explicit_stereoisomers_v1_1(mol_prot, max_isomers=4)
        if not isomers:
            return idx, None, "no_isomers"
        mol_iso = isomers[0]
        mol_h = Chem.AddHs(mol_iso)
        n_atoms = mol_h.GetNumAtoms()
        zs = np.array([a.GetAtomicNum() for a in mol_h.GetAtoms()], dtype=np.int64)
        if not set(int(z) for z in zs).issubset(ALLOWED_Z):
            return idx, None, "elem_out_post_prot"
        q_formal = int(Chem.GetFormalCharge(mol_iso))

        # Check MMFF94s properties & strict charge conservation before conformer generation
        mmff_props = AllChem.MMFFGetMoleculeProperties(mol_h, mmffVariant="MMFF94s")
        if mmff_props is None:
            return idx, None, "mmff_unavailable"
        mmff_props.SetMMFFDielectricConstant(WATER_EPS)
        charges_raw = np.array([mmff_props.GetMMFFPartialCharge(i) for i in range(n_atoms)], dtype=np.float64)
        if not np.isfinite(charges_raw).all() or abs(float(np.sum(charges_raw)) - q_formal) > 1e-2:
            return idx, None, "mmff_charge_conservation"
        charges = v11.symmetrize_enolate_charges(mol_h, charges_raw)

        # Strictly deterministic iteration-budget embedding (zero wall-clock timeouts, zero OpenBabel)
        params = AllChem.ETKDGv3()
        params.randomSeed = CONFORMER_SEED
        params.numThreads = 1
        params.useSmallRingTorsions = True
        params.useMacrocycleTorsions = True
        params.maxIterations = 120
        params.pruneRmsThresh = -1.0

        embed_path = "etkdgv3_standard"
        cids = [int(c) for c in AllChem.EmbedMultipleConfs(mol_h, numConfs=N_CONFS, params=params) if int(c) >= 0]
        if not cids:
            embed_path = "etkdgv3_random_coords"
            params.useRandomCoords = True
            cids = [int(c) for c in AllChem.EmbedMultipleConfs(mol_h, numConfs=N_CONFS, params=params) if int(c) >= 0]
        if not cids:
            embed_path = "dg_basic_fallback"
            for k_try in range(min(N_CONFS, 12)):
                p1 = AllChem.ETKDGv3()
                p1.randomSeed = CONFORMER_SEED + 1009 * k_try
                p1.numThreads = 1
                p1.useRandomCoords = True
                p1.useExpTorsionAnglePrefs = False
                p1.useSmallRingTorsions = False
                p1.useMacrocycleTorsions = False
                p1.maxIterations = 80
                p1.clearConfs = False
                cid = AllChem.EmbedMolecule(mol_h, p1)
                if cid >= 0:
                    cids.append(int(cid))
                    if len(cids) >= 8:
                        break
        if not cids:
            return idx, None, "embed_failed"

        # Strictly converged MMFF94s conformers only (zero unconverged rescue)
        conv = []
        for cid in cids:
            ff = AllChem.MMFFGetMoleculeForceField(mol_h, mmff_props, confId=cid)
            if ff is None:
                continue
            ret = ff.Minimize(maxIts=600)
            if ret == 1:
                ret = ff.Minimize(maxIts=600)
            if ret == 0:
                energy = float(ff.CalcEnergy())
                if math.isfinite(energy):
                    conv.append((energy, cid))
        if not conv:
            return idx, None, "mmff_unconverged"

        conv.sort(key=lambda pair: (pair[0], pair[1]))
        best_e, best_cid = conv[0]
        conf = mol_h.GetConformer(best_cid)
        xyz = np.array([list(conf.GetAtomPosition(i)) for i in range(n_atoms)], dtype=np.float64)
        if not np.isfinite(xyz).all():
            return idx, None, "nonfinite_xyz"

        dist = cdist(xyz, xyz)
        _, graph = v1.build_bond_length_graph_matrix(mol_h)
        if not (np.isfinite(dist).all() and np.isfinite(graph).all()):
            return idx, None, "nonfinite_dist"

        fk = np.stack([ff_living[int(z)][0] for z in zs])
        f0 = np.asarray([ff_living[int(z)][1] for z in zs], dtype=np.float64)
        z_tot = float(np.sum(f0))
        p_3d = debye_density(dist, fk, f0)["P_rho_raw"]
        p_gr = debye_density(graph, fk, f0)["P_rho_raw"]
        d1_3d = signed_log(p_3d, z_tot)
        d1_gr = signed_log(p_gr, z_tot)
        if not (np.isfinite(d1_3d).all() and np.isfinite(d1_gr).all()):
            return idx, None, "nonfinite_d1"

        formal = [a.GetFormalCharge() for a in mol_h.GetAtoms()]
        nuis = np.array([
            float(Descriptors.MolWt(mol_h)),
            float(mol_h.GetNumHeavyAtoms()),
            float(mol_h.GetNumAtoms()),
            float(Descriptors.RingCount(mol_h)),
            float(Chem.GetFormalCharge(mol_h)),
            float(sum(c > 0 for c in formal)),
            float(sum(c < 0 for c in formal)),
            float(np.sqrt(np.mean(charges * charges))),
            float(np.ptp(charges)),
        ], dtype=np.float64)
        if not np.isfinite(nuis).all():
            return idx, None, "nonfinite_nuisance"

        payload = dict(
            d1_3d=d1_3d.tolist(),
            d1_graph=d1_gr.tolist(),
            nuisance=nuis.tolist(),
            embed_path=embed_path,
            n_embedded=len(cids),
            n_converged=len(conv),
            best_energy=float(best_e),
            best_cid=int(best_cid),
            n_atoms_h=int(n_atoms),
            min_raw_p_3d=float(p_3d.min()),
            min_raw_p_graph=float(p_gr.min()),
            protonation_fallback=prot_fallback,
        )
        return idx, payload, "ok"
    except Exception as exc:
        return idx, None, f"exception:{type(exc).__name__}"


def _extract_d1_batch(smiles_list, ff_table, workers=EMBED_WORKERS):
    """Run deterministic parallel conformer & D1 extraction across a list of SMILES."""
    ff_living = {int(z): (np.asarray(v[0], dtype=np.float64), float(v[1]))
                 for z, v in ff_table._tables["living"].items()}
    jobs = [(i, sm, ff_living) for i, sm in enumerate(smiles_list)]
    results = [None] * len(jobs)
    if workers <= 1 or len(jobs) <= 4:
        for job in jobs:
            idx, payload, status = _embed_single_worker(job)
            results[idx] = (payload, status)
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            for idx, payload, status in pool.map(_embed_single_worker, jobs, chunksize=4):
                results[idx] = (payload, status)
    return results


def build_2d_e7c_inputs(smiles_list):
    """Compute exact M2D-02 / E7c 2D fingerprint similarity matrices and descriptor table."""
    from rdkit import DataStructs
    from experiments.zero_nn_e7_frontier.build_e7_frozen_artifacts import compute_rdkit_physics

    phys = [compute_rdkit_physics(sm) for sm in smiles_list]

    def sim_mat(fps):
        m = np.array([DataStructs.BulkTanimotoSimilarity(f, fps) for f in fps], dtype=np.float64)
        return 0.5 * (m + m.T)

    fp4 = sim_mat([p["fp4"] for p in phys])
    fp6 = sim_mat([p["fp6"] for p in phys])
    maccs = sim_mat([p["maccs"] for p in phys])
    desc = np.stack([p["desc"] for p in phys]).astype(np.float64)
    e7c = 0.45 * fp4 + 0.25 * fp6 + 0.20 * maccs
    e7c = 0.5 * (e7c + e7c.T)
    return dict(e7c=e7c, desc=desc)


def split_manifest_digest(rows, groups, folds):
    """Canonical UTF-8 digest matching Astra Stage-1 feasibility format."""
    lines = [
        f"{r['chembl_id']}\t{r['ik14']}\t{int(g)}\t{int(f)}\n"
        for r, g, f in zip(rows, groups, folds)
    ]
    return sha256("".join(lines).encode("utf-8")).hexdigest()


def derive_b1_cohort(ff_table, workers=EMBED_WORKERS):
    """Strictly outcome-blind derivation of Part B1 (fresh ChEMBL single-ATC2 pharmacology)."""
    from rdkit import Chem

    pe11, _, _ = _import_v11()
    hist_items = json.loads(HIST_COHORT.read_bytes())["items"]
    hist_ids = {x["chembl_id"] for x in hist_items}
    hist_ik14 = {x["ik14"] for x in hist_items}
    for x in hist_items:
        m = pe11.standardize_for_protonation(x["smiles"])
        if m is not None:
            hist_ik14.add(Chem.MolToInchiKey(m)[:14])

    ori_rows = json.loads(ORI_PANEL.read_bytes())["rows"]
    ori_ik14 = {r["ik14"] for r in ori_rows}
    for r in ori_rows:
        m = pe11.standardize_for_protonation(r["smiles"])
        if m is not None:
            ori_ik14.add(Chem.MolToInchiKey(m)[:14])

    # Load all ChEMBL drug records deterministically
    records = {}
    for page in CHEMBL_PAGES:
        data = json.loads(page.read_bytes())
        mols = data["molecules"] if isinstance(data, dict) and "molecules" in data else data
        for m in mols:
            cid = m.get("molecule_chembl_id")
            if cid and cid not in records:
                records[cid] = m

    # Group all eligible records by standardized ik14 and union ALL ATC-2 codes per parent
    filter_counts = Counter()
    by_ik14 = {}
    for cid, m in sorted(records.items()):
        raw_sm = (m.get("molecule_structures") or {}).get("canonical_smiles")
        atcs = m.get("atc_classifications") or []
        if not raw_sm or not atcs:
            filter_counts["no_smiles_or_atc"] += 1
            continue
        if cid in hist_ids:
            filter_counts["hist_chembl_id"] += 1
            continue
        mol = pe11.standardize_for_protonation(raw_sm)
        if mol is None:
            filter_counts["std_failed"] += 1
            continue
        ha = mol.GetNumHeavyAtoms()
        zs = {a.GetAtomicNum() for a in mol.GetAtoms()}
        if 6 not in zs:
            filter_counts["no_carbon"] += 1
            continue
        if not zs.issubset(ALLOWED_Z):
            filter_counts["elem_out"] += 1
            continue
        if ha < 4 or ha > 50:
            filter_counts["size_out"] += 1
            continue
        ik14 = Chem.MolToInchiKey(mol)[:14]
        if ik14 in hist_ik14:
            filter_counts["hist_ik14"] += 1
            continue
        if ik14 in ori_ik14:
            filter_counts["ori_ik14"] += 1
            continue
        c2s = {a[:3] for a in atcs if isinstance(a, str) and len(a) >= 3}
        if not c2s:
            filter_counts["no_atc2"] += 1
            continue
        std_sm = Chem.MolToSmiles(mol, canonical=True)
        entry = by_ik14.setdefault(ik14, dict(atc2=set(), candidates=[]))
        entry["atc2"].update(c2s)
        num_id = int(cid[6:]) if cid.startswith("CHEMBL") and cid[6:].isdigit() else 10**12
        entry["candidates"].append((1 if "." in raw_sm else 0, num_id, cid, std_sm, m.get("pref_name") or ""))

    pre_embed = []
    for ik14 in sorted(by_ik14):
        entry = by_ik14[ik14]
        if len(entry["atc2"]) != 1:
            filter_counts["multi_or_conflict_atc2"] += 1
            continue
        entry["candidates"].sort()
        _, _, cid, std_sm, pref_name = entry["candidates"][0]
        pre_embed.append(dict(
            chembl_id=cid,
            ik14=ik14,
            atc2=next(iter(entry["atc2"])),
            smiles=std_sm,
            subject=pref_name,
        ))

    # Deterministic pH 7.4 + MMFF94s + pure D1 conformer extraction BEFORE class-count filter
    embed_res = _extract_d1_batch([r["smiles"] for r in pre_embed], ff_table, workers=workers)
    converged_rows = []
    embed_excluded = []
    for r, (payload, status) in zip(pre_embed, embed_res):
        if payload is None:
            filter_counts[f"embed_{status}"] += 1
            embed_excluded.append(dict(chembl_id=r["chembl_id"], ik14=r["ik14"], atc2=r["atc2"], reason=status))
        else:
            row = dict(r)
            row["embed"] = payload
            converged_rows.append(row)

    # Retain ATC-2 classes with >= B1_MIN_CLASS converged eligible molecules
    cls_counts = Counter(r["atc2"] for r in converged_rows)
    kept_classes = sorted(c for c, cnt in cls_counts.items() if cnt >= B1_MIN_CLASS)
    dropped_classes = {c: cnt for c, cnt in sorted(cls_counts.items()) if cnt < B1_MIN_CLASS}
    rows = sorted([r for r in converged_rows if r["atc2"] in kept_classes], key=lambda r: r["ik14"])
    cls_to_idx = {c: i for i, c in enumerate(kept_classes)}
    labels = np.array([cls_to_idx[r["atc2"]] for r in rows], dtype=int)

    smiles_list = [r["smiles"] for r in rows]
    ik14_list = [r["ik14"] for r in rows]
    groups, bm_scaf, bm_rings, gen_scaf = _union_find_groups(smiles_list, ik14_list)
    folds = _grouped_folds(groups)

    # Fail-closed fold & class coverage verification
    require(len(set(ik14_list) & hist_ik14) == 0, "B1 overlaps historical ik14")
    require(len(set(ik14_list) & ori_ik14) == 0, "B1 overlaps orientation ik14")
    for f in range(FOLDS):
        tr_idx = np.flatnonzero(folds != f)
        require(len(tr_idx) > 256, f"B1 fold {f} reference count {len(tr_idx)} <= 256")
        present = set(int(labels[i]) for i in tr_idx)
        require(len(present) == len(kept_classes),
                f"B1 fold {f} missing class(es): {set(range(len(kept_classes))) - present}")

    d1_3d = np.array([r["embed"]["d1_3d"] for r in rows], dtype=np.float64)
    d1_graph = np.array([r["embed"]["d1_graph"] for r in rows], dtype=np.float64)
    nuisance = np.array([r["embed"]["nuisance"] for r in rows], dtype=np.float64)

    # Strip heavy vectors from metadata rows
    meta_rows = []
    for i, r in enumerate(rows):
        em = r["embed"]
        meta_rows.append(dict(
            id=i,
            chembl_id=r["chembl_id"],
            ik14=r["ik14"],
            atc2=r["atc2"],
            label=int(labels[i]),
            subject=r["subject"],
            smiles=r["smiles"],
            group=int(groups[i]),
            fold=int(folds[i]),
            bm_scaffold=bm_scaf[i],
            bm_rings=int(bm_rings[i]),
            gen_scaffold=gen_scaf[i],
            embed_path=em["embed_path"],
            n_embedded=em["n_embedded"],
            n_converged=em["n_converged"],
            best_energy=em["best_energy"],
            best_cid=em["best_cid"],
            min_raw_p_3d=em["min_raw_p_3d"],
            min_raw_p_graph=em["min_raw_p_graph"],
            protonation_fallback=bool(em["protonation_fallback"]),
        ))

    hist_scafs = {x["bm_scaffold"] for x in hist_items if x["bm_scaffold_n_rings"] >= 2}
    shared_hist_scaf_rows = sum(1 for r in meta_rows if r["bm_rings"] >= 2 and r["bm_scaffold"] in hist_scafs)

    return dict(
        cohort="B1",
        n=len(meta_rows),
        classes=kept_classes,
        class_counts={c: int(cls_counts[c]) for c in kept_classes},
        dropped_small_classes=dropped_classes,
        n_groups=int(len(set(groups.tolist()))),
        largest_group=int(max(Counter(groups.tolist()).values())),
        fold_sizes=[int(np.sum(folds == f)) for f in range(FOLDS)],
        ref_sizes=[int(np.sum(folds != f)) for f in range(FOLDS)],
        min_ref_class_count=int(min(
            min(Counter(labels[folds != f].tolist()).values()) for f in range(FOLDS)
        )),
        n_protonation_fallback=int(sum(1 for r in meta_rows if r["protonation_fallback"])),
        split_digest=split_manifest_digest(meta_rows, groups, folds),
        filter_counts=dict(sorted(filter_counts.items())),
        embed_excluded=embed_excluded,
        shared_hist_multiring_rows=int(shared_hist_scaf_rows),
        rows=meta_rows,
        labels=labels.tolist(),
        groups=groups.tolist(),
        folds=folds.tolist(),
        d1_3d=d1_3d.tolist(),
        d1_graph=d1_graph.tolist(),
        nuisance=nuisance.tolist(),
    )


def derive_b2_cohort(ff_table, workers=EMBED_WORKERS):
    """Strictly outcome-blind derivation of Part B2 (fresh orientation Qwen2.5-7B + ZeroNN drugs)."""
    from rdkit import Chem

    pe11, _, _ = _import_v11()
    hist_items = json.loads(HIST_COHORT.read_bytes())["items"]
    hist_ik14 = {x["ik14"] for x in hist_items}
    ori_rows = json.loads(ORI_PANEL.read_bytes())["rows"]

    filter_counts = Counter()
    pre_embed = []
    excluded = []
    for orig_idx, r in enumerate(ori_rows):
        mol = pe11.standardize_for_protonation(r["smiles"])
        if mol is None:
            filter_counts["std_failed"] += 1
            excluded.append(dict(orig_idx=orig_idx, chembl_id=r["chembl_id"], ik14=r["ik14"], reason="std_failed"))
            continue
        ha = mol.GetNumHeavyAtoms()
        zs = {a.GetAtomicNum() for a in mol.GetAtoms()}
        if 6 not in zs:
            filter_counts["no_carbon"] += 1
            excluded.append(dict(orig_idx=orig_idx, chembl_id=r["chembl_id"], ik14=r["ik14"], reason="no_carbon"))
            continue
        if not zs.issubset(ALLOWED_Z):
            filter_counts["elem_out"] += 1
            excluded.append(dict(orig_idx=orig_idx, chembl_id=r["chembl_id"], ik14=r["ik14"], reason="elem_out"))
            continue
        if ha < 4 or ha > 50:
            filter_counts["size_out"] += 1
            excluded.append(dict(orig_idx=orig_idx, chembl_id=r["chembl_id"], ik14=r["ik14"], reason="size_out"))
            continue
        std_ik14 = Chem.MolToInchiKey(mol)[:14]
        if std_ik14 != r["ik14"]:
            filter_counts["ik14_shift"] += 1
            excluded.append(dict(orig_idx=orig_idx, chembl_id=r["chembl_id"], ik14=r["ik14"],
                                 std_ik14=std_ik14, reason="ik14_shift"))
            continue
        require(std_ik14 not in hist_ik14, f"B2 row {orig_idx} overlaps historical ik14")
        pre_embed.append(dict(
            orig_idx=orig_idx,
            chembl_id=r["chembl_id"],
            ik14=r["ik14"],
            subject=r["subject"],
            stem=r["stem"],
            smiles=Chem.MolToSmiles(mol, canonical=True),
            raw_smiles=r["smiles"],
        ))

    # Preserve exact panel row order during deterministic pH 7.4 + MMFF94s extraction
    embed_res = _extract_d1_batch([r["smiles"] for r in pre_embed], ff_table, workers=workers)
    rows = []
    for r, (payload, status) in zip(pre_embed, embed_res):
        if payload is None:
            filter_counts[f"embed_{status}"] += 1
            excluded.append(dict(orig_idx=r["orig_idx"], chembl_id=r["chembl_id"], ik14=r["ik14"], reason=status))
        else:
            row = dict(r)
            row["embed"] = payload
            rows.append(row)

    smiles_list = [r["smiles"] for r in rows]
    ik14_list = [r["ik14"] for r in rows]
    groups, bm_scaf, bm_rings, gen_scaf = _union_find_groups(smiles_list, ik14_list)
    folds = _grouped_folds(groups)

    for f in range(FOLDS):
        avail = int(np.sum(folds != f))
        require(avail >= N_B2_REFS, f"B2 fold {f} has only {avail} < {N_B2_REFS} available references")

    # Strict stem-disjoint mask (zero same-stem member anywhere in complementary reference fold)
    # and descriptive generic-scaffold + stem-disjoint mask
    stems = [r["stem"] for r in rows]
    strict_mask = []
    gen_strict_mask = []
    for i in range(len(rows)):
        f_i = int(folds[i])
        ref_stems = {stems[j] for j in range(len(rows)) if folds[j] != f_i}
        ref_gen = {gen_scaf[j] for j in range(len(rows)) if folds[j] != f_i and gen_scaf[j]}
        is_st = bool(stems[i]) and (stems[i] not in ref_stems)
        is_gs = is_st and (not gen_scaf[i] or gen_scaf[i] not in ref_gen)
        strict_mask.append(is_st)
        gen_strict_mask.append(is_gs)

    d1_3d = np.array([r["embed"]["d1_3d"] for r in rows], dtype=np.float64)
    d1_graph = np.array([r["embed"]["d1_graph"] for r in rows], dtype=np.float64)
    nuisance = np.array([r["embed"]["nuisance"] for r in rows], dtype=np.float64)

    meta_rows = []
    for i, r in enumerate(rows):
        em = r["embed"]
        meta_rows.append(dict(
            id=i,
            orig_idx=int(r["orig_idx"]),
            chembl_id=r["chembl_id"],
            ik14=r["ik14"],
            subject=r["subject"],
            stem=r["stem"],
            smiles=r["smiles"],
            group=int(groups[i]),
            fold=int(folds[i]),
            bm_scaffold=bm_scaf[i],
            bm_rings=int(bm_rings[i]),
            gen_scaffold=gen_scaf[i],
            strict_stem=bool(strict_mask[i]),
            strict_gen_stem=bool(gen_strict_mask[i]),
            embed_path=em["embed_path"],
            n_embedded=em["n_embedded"],
            n_converged=em["n_converged"],
            best_energy=em["best_energy"],
            best_cid=em["best_cid"],
            min_raw_p_3d=em["min_raw_p_3d"],
            min_raw_p_graph=em["min_raw_p_graph"],
            protonation_fallback=bool(em["protonation_fallback"]),
        ))

    return dict(
        cohort="B2",
        n=len(meta_rows),
        n_groups=int(len(set(groups.tolist()))),
        largest_group=int(max(Counter(groups.tolist()).values())),
        n_stems=int(len(set(stems))),
        n_strict_stem=int(sum(strict_mask)),
        n_strict_gen_stem=int(sum(gen_strict_mask)),
        n_protonation_fallback=int(sum(1 for r in meta_rows if r["protonation_fallback"])),
        fold_sizes=[int(np.sum(folds == f)) for f in range(FOLDS)],
        ref_avail=[int(np.sum(folds != f)) for f in range(FOLDS)],
        n_refs_drawn=N_B2_REFS,
        split_digest=split_manifest_digest(meta_rows, groups, folds),
        filter_counts=dict(sorted(filter_counts.items())),
        excluded=excluded,
        rows=meta_rows,
        orig_indices=[int(r["orig_idx"]) for r in meta_rows],
        groups=groups.tolist(),
        folds=folds.tolist(),
        strict_mask=strict_mask,
        gen_strict_mask=gen_strict_mask,
        d1_3d=d1_3d.tolist(),
        d1_graph=d1_graph.tolist(),
        nuisance=nuisance.tolist(),
    )


def load_b2_targets(orig_indices):
    """Load fresh B2 Qwen2.5-7B flattened states (excluding 0..767) and ZeroNN 1024D states."""
    idx = np.asarray(orig_indices, dtype=int)
    q_states = np.load(ORI_QWEN)["states"]
    require(q_states.shape == (1930, 6, 3584), f"Unexpected orientation qwen.npz shape: {q_states.shape}")
    # Strictly exclude historical reference rows 0..767
    q_fresh = q_states[768:][idx].reshape(len(idx), -1).astype(np.float64)
    z_atlas = np.load(ORI_FEATURES)["atlas"]
    require(z_atlas.shape == (1162, 1024), f"Unexpected orientation features.npz atlas shape: {z_atlas.shape}")
    z_fresh = z_atlas[idx].astype(np.float64)
    require(np.isfinite(q_fresh).all() and np.isfinite(z_fresh).all(), "Nonfinite B2 targets")
    return dict(qwen=q_fresh, zeronn=z_fresh)


def save_cohort_cache(path, payload):
    """Save deterministic compressed JSON cohort & D1 cache."""
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    Path(path).write_bytes(gzip.compress(raw, mtime=0))


def load_cohort_cache(path):
    """Load compressed JSON cohort & D1 cache."""
    return json.loads(gzip.decompress(Path(path).read_bytes()))


def verify_conformer_audit_subset(cohort_data, ff_table, n_check=12):
    """Deterministic replay check on a stratified subset of conformers & pure D1 vectors."""
    n = cohort_data["n"]
    step = max(1, n // n_check)
    idxs = list(range(0, n, step))[:n_check]
    smiles = [cohort_data["rows"][i]["smiles"] for i in idxs]
    res = _extract_d1_batch(smiles, ff_table, workers=min(4, EMBED_WORKERS))
    max_d1_err = 0.0
    max_nuis_err = 0.0
    for local_k, row_i in enumerate(idxs):
        payload, status = res[local_k]
        require(payload is not None and status == "ok", f"Replay conformer failed at row {row_i}: {status}")
        e3 = float(np.max(np.abs(np.asarray(payload["d1_3d"]) - np.asarray(cohort_data["d1_3d"][row_i]))))
        eg = float(np.max(np.abs(np.asarray(payload["d1_graph"]) - np.asarray(cohort_data["d1_graph"][row_i]))))
        en = float(np.max(np.abs(np.asarray(payload["nuisance"]) - np.asarray(cohort_data["nuisance"][row_i]))))
        max_d1_err = max(max_d1_err, e3, eg)
        max_nuis_err = max(max_nuis_err, en)
    require(max_d1_err < 1e-12 and max_nuis_err < 1e-12,
            f"Conformer deterministic replay drift: d1={max_d1_err}, nuis={max_nuis_err}")
    return dict(n_checked=len(idxs), max_d1_err=max_d1_err, max_nuis_err=max_nuis_err)
